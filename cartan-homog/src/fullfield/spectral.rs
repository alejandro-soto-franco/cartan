//! Moulinec–Suquet spectral homogenisation through Plancherel.
//!
//! Alternative cell-problem solver to the FEM path in
//! [`crate::fullfield::FullField`]. For periodic media this is the classical
//! Lippmann-Schwinger fixed-point iteration: at each step the polarisation
//! field is FFTd, multiplied by a Green's operator in frequency space, and
//! inverse-FFTd; iteration converges to the periodic gradient correctors.
//!
//! Only Order2 (scalar conductivity) is implemented here. The same scheme
//! extends to Order4 (elasticity) with a 4th-order Green's operator and
//! six fields per direction. That extension is follow-up work.
//!
//! Numerics:
//! - Reference medium is the midpoint of the minimum and maximum positive κ.
//! - The correct contrast polarisation is (κ/κ₀ − 1) ε.
//! - Use the periodic forward-difference gradient symbol and its adjoint,
//!   including even-grid Nyquist modes. This is a discrete lattice model.
//! - Convergence: relative RMS change of the ε field, default tolerance 1e-5.
//! - DC (ξ=0) coefficient pins the macroscopic mean to `e_i` exactly.
//!
//! Homogeneous and layered discrete analytic controls are in spectral_smoke.rs.

use alloc::format;
use alloc::vec::Vec;

use nalgebra::Matrix3;
use num_complex::Complex32;
use plancherel::{
    BufferOps, C2cPlanOps, Device, Direction, PlanDesc, Shape,
    vulkan::{DeviceOptions, VulkanBackend, VulkanDevice},
};

use crate::error::HomogError;
use crate::fullfield::voxelize::{NO_PHASE, VoxelGrid};
use crate::schemes::Effective;
use crate::tensor::Order2;

/// Spectral full-field homogenisation engine.
pub struct SpectralFullField {
    /// Cubic-grid resolution. cuFFT and VkFFT both accept arbitrary sizes;
    /// performance peaks at powers of two and smooth composites.
    pub resolution: usize,
    pub max_iters: usize,
    pub tol: f32,
}

impl SpectralFullField {
    pub fn new(resolution: usize) -> Self {
        Self {
            resolution,
            max_iters: 500,
            tol: 1e-5,
        }
    }

    /// Homogenise a periodic voxelised cube with strictly positive scalar
    /// conductivities. The result reports total directional iterations and
    /// the worst relative fixed-point change. Nonconvergence returns an error.
    /// Grid side length is bounded to 128 and iterations to 10,000.
    pub fn homogenize_voxel(
        &self,
        voxels: &VoxelGrid,
        conductivities: &[f32],
    ) -> Result<Effective<Order2>, HomogError> {
        let n = self.resolution;
        let nvox = n
            .checked_mul(n)
            .and_then(|v| v.checked_mul(n))
            .ok_or_else(|| HomogError::Mesh("spectral voxel count overflow".into()))?;
        if !(2..=128).contains(&n) || voxels.resolution != n || voxels.phase_ids.len() != nvox {
            return Err(HomogError::Mesh("spectral grid must be cubic, match the requested resolution, and have side 2..=128".into()));
        }
        if self.max_iters == 0
            || self.max_iters > 10_000
            || !self.tol.is_finite()
            || self.tol <= 0.0
        {
            return Err(HomogError::Solver(
                "invalid iteration limit or tolerance".into(),
            ));
        }
        if conductivities.is_empty() || conductivities.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err(HomogError::Mesh(
                "strictly positive finite phase conductivities required".into(),
            ));
        }

        // Materialise κ(x) once. Layout: kappa[i + j*N + k*N²], matching
        // VkFFT's 3D buffer convention (x fastest, then y, then z).
        let mut kappa: Vec<f32> = Vec::with_capacity(nvox);
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    let pid = voxels.get(i, j, k);
                    let idx = if pid == NO_PHASE { 0 } else { pid as usize };
                    if idx >= conductivities.len() {
                        return Err(HomogError::Mesh(format!(
                            "voxel phase id {idx} out of range for {} conductivities",
                            conductivities.len()
                        )));
                    }
                    kappa.push(conductivities[idx]);
                }
            }
        }

        let kmin = kappa.iter().copied().fold(f32::INFINITY, f32::min) as f64;
        let kmax = kappa.iter().copied().fold(0.0, f32::max) as f64;
        let kappa0 = 0.5 * (kmin + kmax);
        let contrast: Vec<f32> = kappa
            .iter()
            .map(|&k| (f64::from(k) / kappa0 - 1.0) as f32)
            .collect();
        // The exact periodic projector has norm one; the midpoint reference
        // gives contraction factor max |κ/κ₀ − 1| < 1 in exact arithmetic.
        // Reject contrast numerically rounded to one rather than suggesting an
        // unresolved single-precision iteration is a trustworthy solution.
        if contrast.iter().any(|c| !c.is_finite() || c.abs() >= 1.0) {
            return Err(HomogError::Solver(
                "conductivity contrast unresolved in f32".into(),
            ));
        }

        let dev = VulkanBackend::new_device(DeviceOptions::default())
            .map_err(|e| HomogError::Mesh(format!("VulkanBackend: {e}")))?;

        let mut k_eff = Matrix3::<f64>::zeros();
        let mut total_iters = 0usize;
        let mut worst_res = 0.0f64;
        for i_dir in 0..3 {
            let (col, iters, res) = self.run_direction(&dev, &kappa, &contrast, i_dir, n)?;
            for r in 0..3 {
                k_eff[(r, i_dir)] = col[r];
            }
            total_iters += iters;
            worst_res = worst_res.max(res as f64);
        }

        let scale = k_eff.norm();
        if !scale.is_finite()
            || scale == 0.0
            || (k_eff - k_eff.transpose()).norm() > (10.0 * f64::from(self.tol)).max(1e-4) * scale
        {
            return Err(HomogError::Solver(
                "nonfinite or excessively asymmetric effective tensor".into(),
            ));
        }
        let symmetric = (k_eff + k_eff.transpose()) * 0.5;
        if symmetric.cholesky().is_none() {
            return Err(HomogError::NotPositiveDefinite);
        }
        Ok(Effective {
            tensor: symmetric,
            concentration: None,
            iterations: Some(total_iters),
            residual: Some(worst_res),
        })
    }

    /// Run Moulinec–Suquet for a single direction `dir ∈ {0, 1, 2}` and
    /// return the column of `κ_eff` corresponding to applied macroscopic
    /// gradient `e_dir`, along with iteration count and final residual.
    fn run_direction(
        &self,
        dev: &VulkanDevice,
        kappa: &[f32],
        contrast: &[f32],
        dir: usize,
        n: usize,
    ) -> Result<([f64; 3], usize, f32), HomogError> {
        let nvox = n * n * n;
        let plan_desc = PlanDesc {
            shape: Shape::D3([n as u32, n as u32, n as u32]),
            batch: 1,
            normalize: true,
        };

        // One plan, reused for all forward and inverse FFTs in this direction.
        let mut plan = dev
            .plan_c2c::<Complex32>(&plan_desc)
            .map_err(|e| HomogError::Mesh(format!("plan_c2c: {e}")))?;

        // ε_α(x) at iteration 0: constant field e_dir.
        let mut eps: [Vec<Complex32>; 3] =
            core::array::from_fn(|_| vec![Complex32::new(0.0, 0.0); nvox]);
        for x in eps[dir].iter_mut() {
            *x = Complex32::new(1.0, 0.0);
        }

        // Fourier symbol of the periodic forward difference. Its adjoint is
        // the matching backward divergence (up to the sign convention).
        let symbols: Vec<Complex32> = (0..n).map(|k| gradient_symbol(k, n)).collect();

        let mut last_res = f32::INFINITY;
        for iter in 0..self.max_iters {
            // ---- (1) τ_α(x)/κ₀ = (κ(x)/κ₀ − 1) ε_α(x). ----
            let mut sigma: [Vec<Complex32>; 3] =
                core::array::from_fn(|_| vec![Complex32::new(0.0, 0.0); nvox]);
            for (x_idx, &c) in contrast.iter().enumerate() {
                for a in 0..3 {
                    let e = eps[a][x_idx];
                    sigma[a][x_idx] = Complex32::new(c * e.re, c * e.im);
                }
            }

            // ---- (2) Forward FFT each σ_α on the GPU. ----
            let mut sigma_hat: [Vec<Complex32>; 3] =
                core::array::from_fn(|_| vec![Complex32::default(); nvox]);
            for a in 0..3 {
                let mut buf = dev
                    .alloc::<Complex32>(nvox)
                    .map_err(|e| HomogError::Mesh(format!("σ alloc: {e}")))?;
                buf.write(&sigma[a])
                    .map_err(|e| HomogError::Mesh(format!("σ write: {e}")))?;
                plan.execute(&mut buf, Direction::Forward)
                    .map_err(|e| HomogError::Mesh(format!("σ fft: {e}")))?;
                buf.read(&mut sigma_hat[a])
                    .map_err(|e| HomogError::Mesh(format!("σ read: {e}")))?;
            }

            // ---- (3) Apply Green's operator in frequency space on the host. ----
            //
            //   ε̂_α = -g_α (Σ_β conj(g_β) τ̂_β/κ₀) / |g|²       for nonzero modes
            //   ε̂_α(0) = N³ · e_{dir,α}                            for ξ = 0
            //
            // The DC value compensates for our unnormalized forward FFT so
            // that after the normalized inverse the constant component of ε
            // is exactly e_dir.
            let mut eps_hat: [Vec<Complex32>; 3] =
                core::array::from_fn(|_| vec![Complex32::new(0.0, 0.0); nvox]);
            let n_total = nvox as f32;
            for kz in 0..n {
                for ky in 0..n {
                    for kx in 0..n {
                        let idx = kx + ky * n + kz * n * n;
                        let g = [symbols[kx], symbols[ky], symbols[kz]];
                        let norm = g.iter().map(Complex32::norm_sqr).sum::<f32>();
                        if norm == 0.0 {
                            for (a, hat) in eps_hat.iter_mut().enumerate() {
                                hat[idx] = if a == dir {
                                    Complex32::new(n_total, 0.0)
                                } else {
                                    Complex32::new(0.0, 0.0)
                                };
                            }
                        } else {
                            let dot: Complex32 =
                                (0..3).map(|a| g[a].conj() * sigma_hat[a][idx]).sum();
                            for a in 0..3 {
                                eps_hat[a][idx] = -g[a] * dot / norm;
                            }
                        }
                    }
                }
            }

            // ---- (4) Inverse FFT each ε̂_α on the GPU. ----
            let mut new_eps: [Vec<Complex32>; 3] =
                core::array::from_fn(|_| vec![Complex32::default(); nvox]);
            for a in 0..3 {
                let mut buf = dev
                    .alloc::<Complex32>(nvox)
                    .map_err(|e| HomogError::Mesh(format!("ε̂ alloc: {e}")))?;
                buf.write(&eps_hat[a])
                    .map_err(|e| HomogError::Mesh(format!("ε̂ write: {e}")))?;
                plan.execute(&mut buf, Direction::Inverse)
                    .map_err(|e| HomogError::Mesh(format!("ε̂ ifft: {e}")))?;
                buf.read(&mut new_eps[a])
                    .map_err(|e| HomogError::Mesh(format!("ε̂ read: {e}")))?;
            }

            // The adjoint gradient symbol preserves Hermitian symmetry, so
            // inverse results represent real fields. Reject material imaginary
            // leakage; discard only residual FFT roundoff.
            let mut max_real = 0.0_f32;
            let mut max_imag = 0.0_f32;
            for e in new_eps.iter().flatten() {
                if !e.re.is_finite() || !e.im.is_finite() {
                    return Err(HomogError::Solver("nonfinite spectral field".into()));
                }
                max_real = max_real.max(e.re.abs());
                max_imag = max_imag.max(e.im.abs());
            }
            if max_imag > 1e-4 * (1.0 + max_real) {
                return Err(HomogError::Solver(
                    "spectral field lost Hermitian symmetry".into(),
                ));
            }
            for e in new_eps.iter_mut().flatten() {
                e.im = 0.0;
            }

            // ---- (5) Convergence: relative RMS change in ε. ----
            let mut delta_sq = 0.0f64;
            let mut norm_sq = 0.0f64;
            for x_idx in 0..nvox {
                for a in 0..3 {
                    let d = (new_eps[a][x_idx].re - eps[a][x_idx].re) as f64;
                    delta_sq += d * d;
                    norm_sq += (new_eps[a][x_idx].re as f64).powi(2);
                }
            }
            let res = ((delta_sq / norm_sq.max(1e-30)).sqrt()) as f32;
            if !res.is_finite() {
                return Err(HomogError::Solver("nonfinite spectral residual".into()));
            }
            last_res = res;

            eps = new_eps;

            if res < self.tol {
                return Ok((volume_average_column(kappa, &eps, nvox), iter + 1, res));
            }
        }

        Err(HomogError::DidNotConverge {
            iters: self.max_iters,
            residual: f64::from(last_res),
        })
    }
}

fn gradient_symbol(index: usize, n: usize) -> Complex32 {
    if index == 0 {
        return Complex32::new(0.0, 0.0);
    }
    if n.is_multiple_of(2) && index == n / 2 {
        return Complex32::new(-2.0, 0.0);
    }
    let signed = if index < n.div_ceil(2) {
        index as i32
    } else {
        index as i32 - n as i32
    };
    let theta = core::f64::consts::TAU * f64::from(signed) / n as f64;
    Complex32::new((theta.cos() - 1.0) as f32, theta.sin() as f32)
}

fn volume_average_column(kappa: &[f32], eps: &[Vec<Complex32>; 3], nvox: usize) -> [f64; 3] {
    let mut col = [0.0f64; 3];
    for (x_idx, &kappa_x) in kappa.iter().enumerate() {
        let k = kappa_x as f64;
        for (a, c) in col.iter_mut().enumerate() {
            *c += k * (eps[a][x_idx].re as f64);
        }
    }
    let inv = 1.0 / (nvox as f64);
    [col[0] * inv, col[1] * inv, col[2] * inv]
}
