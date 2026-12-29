//! Smoke test for the Moulinec–Suquet spectral solver.
//!
//! Validation: homogeneous medium round-trips to `κ * I` exactly (the
//! Green's operator zeroes everything but DC on a constant polarisation
//! field, so iteration converges in a few steps to numerical zero
//! residual).
//!
//! Both scenarios (single phase + NO_PHASE-fallback-to-phase-0) run inside
//! one test because creating two VkFFT plan instances in the same process
//! is safe: each plan is independent. Tests across other Vulkan-using
//! crates run in separate processes via cargo test's per-test binary isolation.

#![cfg(feature = "gpu-fft")]

use plancherel::vulkan::{DeviceOptions, VulkanBackend, VulkanError};

use cartan_homog::HomogError;
use cartan_homog::fullfield::SpectralFullField;
use cartan_homog::fullfield::voxelize::{NO_PHASE, VoxelGrid};

#[test]
fn spectral_homogeneous_medium_converges_to_kappa_identity() {
    // Skip cleanly if no Vulkan adapter or loader.
    match VulkanBackend::new_device(DeviceOptions::default()) {
        Ok(_) => {}
        Err(VulkanError::NoDevice) | Err(VulkanError::LoaderLoad(_)) => {
            if std::env::var_os("CARTAN_REQUIRE_VULKAN").is_some() {
                panic!("qualification requires an actual Vulkan device");
            }
            eprintln!("spectral test skipped: no Vulkan adapter");
            return;
        }
        Err(e) => panic!("Vulkan device init failed: {e}"),
    }

    let mut solver = SpectralFullField::new(8);
    solver.max_iters = 50;
    solver.tol = 1e-6;

    // ----- Scenario A: single phase, all voxels tagged 0 -----
    let n = 8usize;
    let mut grid = VoxelGrid::new(n);
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                grid.set(i, j, k, 0);
            }
        }
    }
    let kappa_a = [2.5_f32];
    let eff_a = solver
        .homogenize_voxel(&grid, &kappa_a)
        .expect("spectral homogenisation");

    eprintln!("κ_eff (κ=2.5, all-tagged) =\n{:.6}", eff_a.tensor);
    eprintln!(
        "  iterations: {:?}, residual: {:?}",
        eff_a.iterations, eff_a.residual
    );

    let identity = nalgebra::Matrix3::<f64>::identity();
    let frob_a = (eff_a.tensor - identity * 2.5).norm();
    assert!(
        frob_a < 1e-3,
        "homogeneous case κ_eff deviated from κ·I by {frob_a}"
    );

    // ----- Scenario B: NO_PHASE everywhere should fall back to index 0 -----
    let grid_b = VoxelGrid::new(n);
    assert_eq!(grid_b.get(0, 0, 0), NO_PHASE);
    let kappa_b = [1.5_f32];
    let eff_b = solver
        .homogenize_voxel(&grid_b, &kappa_b)
        .expect("NO_PHASE fallback");
    let frob_b = (eff_b.tensor - identity * 1.5).norm();
    assert!(
        frob_b < 1e-3,
        "NO_PHASE-fallback case κ_eff deviated from κ·I by {frob_b}"
    );
}

#[test]
fn invalid_spectral_inputs_rejected_before_device_admission() {
    let grid = VoxelGrid::new(4);
    assert!(
        SpectralFullField::new(usize::MAX)
            .homogenize_voxel(&grid, &[1.0])
            .is_err()
    );
    assert!(
        SpectralFullField::new(8)
            .homogenize_voxel(&grid, &[1.0])
            .is_err()
    );
    let solver = SpectralFullField::new(4);
    for invalid in [&[][..], &[0.0], &[f32::NAN], &[f32::INFINITY], &[-1.0]] {
        assert!(solver.homogenize_voxel(&grid, invalid).is_err());
    }
    let malformed = VoxelGrid {
        resolution: 4,
        phase_ids: vec![0; 1],
    };
    assert!(solver.homogenize_voxel(&malformed, &[1.0]).is_err());
    let mut bad = SpectralFullField::new(4);
    bad.max_iters = 0;
    assert!(matches!(
        bad.homogenize_voxel(&grid, &[1.0]),
        Err(HomogError::Solver(_))
    ));
    bad.max_iters = 10;
    bad.tol = f32::NAN;
    assert!(matches!(
        bad.homogenize_voxel(&grid, &[1.0]),
        Err(HomogError::Solver(_))
    ));
    let mut extreme = VoxelGrid::new(4);
    extreme.set(0, 0, 0, 1);
    assert!(matches!(
        solver.homogenize_voxel(&extreme, &[f32::MIN_POSITIVE, f32::MAX]),
        Err(HomogError::Solver(_))
    ));
}

#[test]
fn layered_periodic_discrete_reference_all_axes_odd_and_even() {
    match VulkanBackend::new_device(DeviceOptions::default()) {
        Ok(_) => {}
        Err(VulkanError::NoDevice) | Err(VulkanError::LoaderLoad(_)) => {
            if std::env::var_os("CARTAN_REQUIRE_VULKAN").is_some() {
                panic!("qualification requires an actual Vulkan device");
            }
            eprintln!("spectral test skipped: no Vulkan adapter");
            return;
        }
        Err(e) => panic!("Vulkan device init failed: {e}"),
    }
    for n in [4, 5] {
        for axis in 0..3 {
            let mut grid = VoxelGrid::new(n);
            for k in 0..n {
                for j in 0..n {
                    for i in 0..n {
                        grid.set(i, j, k, if [i, j, k][axis] < n / 2 { 0 } else { 1 });
                    }
                }
            }
            let f = (n / 2) as f64 / n as f64;
            let harmonic = 1.0 / (f + (1.0 - f) / 4.0);
            let arithmetic = f + 4.0 * (1.0 - f);
            let mut expected = nalgebra::Matrix3::identity() * arithmetic;
            expected[(axis, axis)] = harmonic;
            let mut solver = SpectralFullField::new(n);
            solver.tol = 2e-6;
            let result = solver
                .homogenize_voxel(&grid, &[1.0, 4.0])
                .expect("layered discrete solve");
            let error = (result.tensor - expected).norm();
            assert!(error < 5e-5, "n={n}, axis={axis}: {error}");
            assert!(result.residual.unwrap() < f64::from(solver.tol));
            eprintln!(
                "LAYERS n={n} axis={axis} harmonic={:.12} arithmetic={:.12} got={:?} residual={:.9} error={:.9}",
                harmonic,
                arithmetic,
                result.tensor.as_slice(),
                result.residual.unwrap(),
                error
            );
        }
    }
    let mut nonconvergent = VoxelGrid::new(4);
    for k in 0..4 {
        for j in 0..4 {
            for i in 0..4 {
                nonconvergent.set(i, j, k, if i < 2 { 0 } else { 1 });
            }
        }
    }
    let mut solver = SpectralFullField::new(4);
    solver.max_iters = 1;
    solver.tol = 1e-7;
    assert!(matches!(
        solver.homogenize_voxel(&nonconvergent, &[1.0, 4.0]),
        Err(HomogError::DidNotConverge { .. })
    ));
}

#[test]
fn off_axis_and_reflected_discrete_graph_references() {
    match VulkanBackend::new_device(DeviceOptions::default()) {
        Ok(_) => {}
        Err(VulkanError::NoDevice) | Err(VulkanError::LoaderLoad(_)) => {
            if std::env::var_os("CARTAN_REQUIRE_VULKAN").is_some() {
                panic!("qualification requires an actual Vulkan device");
            }
            return;
        }
        Err(e) => panic!("Vulkan device init failed: {e}"),
    }
    // Independent rational graph reference: minimize positive outgoing-edge
    // energy and average the flux. These are the discrete tensors, not
    // continuum laminate estimates. See verify/offaxis_reference.py.
    let a4 = nalgebra::Matrix3::new(
        91.0 / 40.0,
        -9.0 / 40.0,
        -9.0 / 40.0,
        -9.0 / 40.0,
        91.0 / 40.0,
        -9.0 / 40.0,
        -9.0 / 40.0,
        -9.0 / 40.0,
        3281.0 / 1640.0,
    );
    let a5 = nalgebra::Matrix3::new(
        21937.0, -1989.0, -2169.0, -1989.0, 21937.0, -2169.0, -2169.0, -2169.0, 19264.0,
    ) / 8545.0;
    let plus = nalgebra::Matrix3::new(
        41.0 / 20.0,
        -9.0 / 20.0,
        0.0,
        -9.0 / 20.0,
        41.0 / 20.0,
        0.0,
        0.0,
        0.0,
        2.5,
    );
    let reflected = nalgebra::Matrix3::new(
        3281.0 / 1640.0,
        81.0 / 1640.0,
        0.0,
        81.0 / 1640.0,
        3281.0 / 1640.0,
        0.0,
        0.0,
        0.0,
        2.5,
    );
    let cases = [
        (4usize, [1isize, 1, 2], 0isize, a4),
        (5, [1, 1, 2], 0, a5),
        (5, [1, 1, 2], 2, a5),
        (
            5,
            [2, 1, 1],
            0,
            nalgebra::Matrix3::from_fn(|i, j| a5[((i + 2) % 3, (j + 2) % 3)]),
        ),
        (4, [1, 1, 0], 0, plus),
        (4, [1, -1, 0], 0, reflected),
    ];
    for (n, shift, translation, expected) in cases {
        let mut grid = VoxelGrid::new(n);
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    let t = (shift[0] * i as isize
                        + shift[1] * j as isize
                        + shift[2] * k as isize
                        + translation)
                        .rem_euclid(n as isize) as usize;
                    grid.set(i, j, k, if t < n / 2 { 0 } else { 1 });
                }
            }
        }
        let mut solver = SpectralFullField::new(n);
        solver.tol = 2e-6;
        let result = solver
            .homogenize_voxel(&grid, &[1.0, 4.0])
            .expect("off-axis solve");
        let error = (result.tensor - expected).norm();
        eprintln!(
            "OFFAXIS n={n} shift={shift:?} translation={translation} tensor={:?} residual={} error={error}",
            result.tensor.as_slice(),
            result.residual.unwrap()
        );
        assert!(error < 5e-5, "off-axis n={n}, shift={shift:?}: {error}");
        assert!(result.residual.unwrap() < f64::from(solver.tol));
    }
}
