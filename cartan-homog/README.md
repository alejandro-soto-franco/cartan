# cartan-homog

Mean-field and full-field homogenisation of random media on SPD manifolds, generic over tensor order.

[![crates.io](https://img.shields.io/crates/v/cartan-homog.svg)](https://crates.io/crates/cartan-homog)
[![docs.rs](https://docs.rs/cartan-homog/badge.svg)](https://docs.rs/cartan-homog)

## Overview

`cartan-homog` implements the microscopic-to-macroscopic pipeline described in [From RVE to Mesh: A Pipeline for Heterogeneous Continua](https://sotofranco.dev/blog/posts/rve-to-mesh-pipeline). An RVE (representative volume element) is given by phase volume fractions, inclusion shapes and material properties. The crate computes its effective (homogenised) tensors by mean-field or full-field methods.

The `TensorOrder` trait makes the crate generic over tensor order:
- `Order2` (3x3 Kelvin–Mandel): conductivity, permeability, thermal transport
- `Order4` (6x6 Kelvin–Mandel): elasticity, stiffness, compliance

Effective tensors are points on the `Spd<N>` manifold from `cartan-manifolds`. Self-consistent schemes iterate along affine-invariant geodesics and stochastic ensembles aggregate by the Karcher mean.

## Schemes

| scheme | type | reference medium |
|---|---|---|
| `VoigtBound` / `ReussBound` | Bounds | n/a |
| `Dilute` / `DiluteStress` | Non-interacting | Matrix |
| `MoriTanaka` | Matrix-inclusion | Matrix |
| `SelfConsistent` | Fully disordered | Effective (SPD-geodesic iteration) |
| `AsymmetricSc` | Matrix-inclusion, SC-like | Matrix + effective |
| `Maxwell` / `PonteCastanedaWillis` | Distribution ellipsoid | Matrix |
| `Differential` | ODE (Roscoe–Brinkman) | Evolving |
| `DifferentialCompliance` | ODE dual (Norris–Davies) | Evolving (compliance) |

## Shapes

`Sphere`, `Spheroid` (oblate/prolate), `PennyCrack` (Budiansky–O'Connell), `Ellipsoid` (Carlson RD), `SphereNLayers` (Herve–Zaoui), `UserInclusion` (trait object).

Lebedev quadrature (degree 14) for Sphere Hill tensor in anisotropic reference media.

## Full-field solver (`--features full-field`)

3D cell-problem solver on periodic tetrahedral meshes:
- Kuhn-triangulated cube mesh builder with periodic face matching
- P1-FEM stiffness assembly with per-tet conductivity
- Four solvers, tried in this order: Jacobi-PCG, ILU(0)-PCG, AMG-PCG (two-level aggregation) and a dense LU fallback
- Adaptive refinement via `cartan-remesh` (barycentric or red 1-to-8)
- Voxel import (`load_voxel_raw_u8`) for micro-CT data
- Macroscale slab Darcy solver with anisotropic per-tet permeability
- Hausdorff-distance check of refinement against the analytic solution

## Spectral full-field solver (`--features gpu-fft`)

Moulinec–Suquet fixed-point iteration on the periodic gradient field, as an
alternative to the FEM full-field path. It uses `cartan-gpu`'s FFT backend
(VkFFT on Vulkan, or cuFFT through the same trait):

- `SpectralFullField::new(resolution).homogenize_voxel(&grid, &k_per_phase)`
  accepts any `VoxelGrid` the FEM path produces.
- Each iteration runs three forward and three inverse FFTs (one per
  polarisation component) through the `cartan_gpu::Fft` trait.
- The reference medium κ⁰ defaults to the arithmetic mean of κ over the
  voxels. Convergence is the relative RMS change of the strain field.
- The DC coefficient is pinned so that the macroscopic mean of ε equals the
  applied unit gradient after each inverse FFT. This corrects for VkFFT's
  unnormalised-forward and normalised-inverse convention.
- Order2 only. Order4 (elasticity) needs a 4th-order Green's operator and six
  polarisation components per direction.

Validation covers the homogeneous-medium invariant (`κ_eff = κ·I` to numerical
zero). Cross-validation against the FEM path on heterogeneous media is in
progress.

## Stochastic ensembles (`--features stochastic`)

`WishartRveEnsemble`: perturb one phase's property along a Wishart SDE trajectory (via `cartan-stochastic`), sample N realisations through any scheme and aggregate with the Karcher (Fréchet) mean on `Spd<N>`.

## Validation

Cross-validated against an independent reference implementation:
- 84 cases pass at d_AI < 3e-15 (affine-invariant SPD distance)
- 42 cases skip (Spheroid Order4 anisotropic-reference Hill tensor, which needs Lebedev 4D quadrature)
- 0 failures on the 126-case extended matrix
- All interaction-corrected schemes respect Hashin–Shtrikman bounds (0 violations on 60 checked cases)
- 200x median speedup over the reference per homogenisation call

Real-data benchmark: Berea sandstone (Zimmerman 1991 mineral moduli, Andra et al. 2013 porosity) matches the reference to machine precision on all schemes and was cross-checked against Hart 1995 laboratory measurements and Arns 2002 FEM.

## Quick start

```rust
use cartan_homog::prelude::*;  // or individual imports
use std::sync::Arc;

let mut rve = Rve::<Order2>::new();
rve.add_phase(Phase {
    name: "MATRIX".into(),
    shape: Arc::new(Sphere),
    property: Order2::scalar(1.0),   // k = 1
    fraction: 0.8,
});
rve.add_phase(Phase {
    name: "INCLUSION".into(),
    shape: Arc::new(Sphere),
    property: Order2::scalar(5.0),   // k = 5
    fraction: 0.2,
});
rve.set_matrix("MATRIX");

let k_eff = MoriTanaka.homogenize(&rve, &SchemeOpts::default()).unwrap();
println!("k_eff = {:?}", k_eff.tensor);
```

## Licence

[MIT](LICENSE-MIT)
