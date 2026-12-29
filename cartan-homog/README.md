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

Hosted docs.rs builds cover the CPU features. With a Vulkan SDK installed, use
`cargo doc -p cartan-homog --features gpu-fft --no-deps` for the spectral API.

Moulinec–Suquet fixed-point iteration on a periodic discrete gradient field,
as an alternative to the FEM full-field path. The `gpu-fft` feature uses
[Plancherel](https://github.com/alejandro-soto-franco/plancherel) 1.0.1 with VkFFT on Vulkan;
the current spectral solver itself uses single-precision complex transforms.

- `SpectralFullField::new(resolution).homogenize_voxel(&grid, &k_per_phase)`
  accepts cubic grids with strictly positive finite conductivities, side 2 to 128.
- Use the contrast field `(κ/κ₀ − 1) ε` with the forward-difference
  gradient symbol and adjoint projector. This ensures real-field
  Hermitian symmetry at even-grid Nyquist modes.
- The reference medium is the midpoint of the minimum and maximum used
  conductivities. In exact arithmetic the resulting periodic gradient-map
  contraction factor is `(κ_max − κ_min)/(κ_max + κ_min)`. Unresolved
  single-precision contrast, malformed voxel data and nonconvergence
  return errors.
- The zero mode is pinned to the macroscopic applied gradient; convergence
  is measured by the relative fixed-point field change, not a certified
  continuum error bound. Excessively asymmetric or non-positive tensors
  are rejected.
- Order2 scalar conductivity only; no elastic or general anisotropic
  spectral solver is claimed.

The homogeneous and layered periodic discrete reference tests compare the
effective conductivity to exact arithmetic and harmonic layer means for
odd and even grids. Off-axis tests compare every tensor entry with exact
rational weighted-graph solves, including translation and cyclic-axis controls.
They require an actual Vulkan adapter when `CARTAN_REQUIRE_VULKAN=1`.

The discretization assigns a voxel's scalar conductivity to its outgoing
forward-difference edges. Consequently, reflecting a voxel array need not
reflect the *weighted edge graph*. For example, the two-phase periodic
4×4×4 patterns defined by `(i+j) mod 4` and `(i-j) mod 4`, with conductivities
1 and 4, give xy coefficients −9/20 and +81/1640 respectively. The discrepancy
in this fixture decreases as O(1/n) for even grids, rather than being floating
point roundoff. These are exact properties of the discrete operator, not a
continuum material prediction or an error in the FFT. See
[`verify/offaxis_reference.py`](../verify/offaxis_reference.py) for the reference
and convergence controls.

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
use cartan_homog::{MoriTanaka, Order2, Phase, Rve, Scheme, SchemeOpts, Sphere, TensorOrder};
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
