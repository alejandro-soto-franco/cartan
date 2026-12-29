# cartan

Riemannian geometry, manifold optimisation, and geodesic computation in Rust.

[![crates.io](https://img.shields.io/crates/v/cartan.svg)](https://crates.io/crates/cartan)
[![PyPI](https://img.shields.io/pypi/v/cartan.svg)](https://pypi.org/project/cartan/)
[![docs.rs](https://docs.rs/cartan/badge.svg)](https://docs.rs/cartan)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE-MIT)
[![Tests](https://github.com/alejandro-soto-franco/cartan/actions/workflows/ci.yml/badge.svg)](https://github.com/alejandro-soto-franco/cartan/actions)
[![MSRV](https://img.shields.io/badge/MSRV-1.89-blue.svg)](Cargo.toml)
[![no_std](https://img.shields.io/badge/no__std-bare--metal%20tested-brightgreen.svg)](#embedded-and-no_std)

cartan is one trait system for geometry at points, on fields and along paths.
Manifolds are const-generic zero-sized types. The compiler catches dimension
errors and the abstraction adds no runtime overhead.

Documentation: [cartan.sotofranco.dev](https://cartan.sotofranco.dev) ·
[docs.rs](https://docs.rs/cartan)

## Install

```toml
[dependencies]
cartan = "0.12"
nalgebra = "0.35"
```

```rust
use cartan::prelude::*;
use cartan::manifolds::Sphere;
use nalgebra::SVector;

let s2 = Sphere::<3>;
let p = SVector::<f64, 3>::new(0., 0., 1.);
let v = SVector::<f64, 3>::new(1.2, 0., 0.);
let q = s2.exp(&p, &v);
let v_back = s2.log(&p, &q).unwrap(); // v lies inside the injectivity radius
let d = s2.dist(&p, &q).unwrap();

assert!((v - v_back).norm() < 1e-10);
assert!((d - s2.norm(&p, &v)).abs() < 1e-10);
```

Every example in the [guide](https://docs.rs/cartan/latest/cartan/guide/) is a
doctest compiled and run against the current API.

## Three regimes

| regime | crates | contents |
|---|---|---|
| points | `manifolds`, `optim`, `geo` | `exp`, `log`, transport, curvature, optimisation, Fréchet means |
| fields | `dec`, `remesh`, `homog`, `io`, `matfree` | discrete exterior calculus, line bundles, homogenisation, VTK export, matrix-free FEEC solvers |
| paths | `stochastic` | orthonormal frame bundle, horizontal lift, Stratonovich development |

Manopt, Manifolds.jl and geomstats cover points. FEniCS and Firedrake cover
fields on flat domains. cartan adds the bundle layer: a field with an internal
symmetry needs a connection to compare neighbouring values.

Two concrete first-party consumers: [Volterra](https://github.com/alejandro-soto-franco/volterra)
uses the geometric field operators, and [Kunita](https://github.com/alejandro-soto-franco/kunita)
uses Cartan manifold operations for stochastic paths. For spectral periodic
conductivity homogenisation, the optional `cartan-homog/gpu-fft` solver uses
[Plancherel](https://github.com/alejandro-soto-franco/plancherel) 1.0.0 on Vulkan.

## Features

The default features are `std` and `dec`. Every other feature is opt-in. Computing a
geodesic compiles no sparse solver.

| feature | enables | requires |
|---|---|---|
| `alloc` | core, manifolds, optim, geo | no_std with an allocator |
| `std` | the above, with std | std |
| `dec` *(default)* | `cartan-dec` | std |
| `remesh` | `cartan-remesh` | `dec` |
| `stochastic` | `cartan-stochastic` | std |
| `homog` | `cartan-homog` mean-field schemes | alloc |
| `full-field` | `cartan-homog` cell-problem solver | `homog`, `remesh`, std |
| `io` | `cartan-io` VTK and Blender export | `dec` |
| `matfree` | `cartan-matfree` matrix-free Hodge mass and CG | std |
| `maxwell` | `cartan-maxwell` | `io`, `matfree` |
| `full` | everything above | std |

docs.rs builds with all features. Each feature-dependent item has a badge naming
its flag. The whole API is visible whatever features your build enables.

## Crates

| crate | what it is |
|---|---|
| [`cartan`](https://docs.rs/cartan) | facade; depend on this one |
| [`cartan-core`](https://docs.rs/cartan-core) | trait system: `Manifold`, `Fiber`, `DiscreteConnection`, `Curvature` |
| [`cartan-manifolds`](https://docs.rs/cartan-manifolds) | Sphere, SO(N), SE(N), SPD, Grassmann, Corr, Q-tensor |
| [`cartan-optim`](https://docs.rs/cartan-optim) | RGD, RCG, trust region, Fréchet mean |
| [`cartan-geo`](https://docs.rs/cartan-geo) | geodesic curves, Jacobi fields, holonomy, Chern-Simons |
| [`cartan-dec`](https://docs.rs/cartan-dec) | discrete exterior calculus, line bundles, Stokes solver |
| [`cartan-remesh`](https://docs.rs/cartan-remesh) | adaptive remeshing, 2D and 3D |
| [`cartan-stochastic`](https://docs.rs/cartan-stochastic) | frame bundle, horizontal lift, Wishart SDE |
| [`cartan-homog`](https://docs.rs/cartan-homog) | mean-field and full-field homogenisation on SPD |
| [`cartan-io`](https://docs.rs/cartan-io) | VTK, ParaView and Blender export |
| [`cartan-matfree`](https://docs.rs/cartan-matfree) | matrix-free Galerkin Hodge mass, Jacobi-preconditioned CG |
| [`cartan-maxwell`](https://docs.rs/cartan-maxwell) | Maxwell evolution on an evolving Regge background |
| [`cartan-complex`](https://docs.rs/cartan-complex) | Abstract complexes and graph Hodge decomposition |
| [`cartan-mimetic`](https://docs.rs/cartan-mimetic) | Mimetic discrete operators |
| [`cartan-patic`](https://docs.rs/cartan-patic) | p-atic order parameters and dynamics |
| [`cartan-cuda`](cartan-cuda) | double-precision CUDA kernels: batched manifold ops, Hodge mass; unpublished, see its README |
| [`cartan-gpu`](https://docs.rs/cartan-gpu) | retired at 0.9.0; WGSL has no `f64`, see its README |
| [`cartan-py`](https://pypi.org/project/cartan/) | Python bindings (PyO3) and numpy interop |

The FEEC layer depends on the upstream [`formoniq`](https://crates.io/crates/formoniq)
crates from crates.io.

## Embedded and no_std

```toml
cartan = { version = "0.12", default-features = false, features = ["alloc"] }
```

This builds the point-geometry stack. The `homog` feature adds the
mean-field homogenisation schemes. CI builds both configurations for
`thumbv7em-none-eabihf` on every run.

`cartan-core` also builds without an allocator. Each crate's documentation
states its feature tiers.

## Documentation

- [Guide](https://docs.rs/cartan/latest/cartan/guide/): doctested chapters on all three regimes
- [docs.rs](https://docs.rs/cartan): per-crate API reference
- [cartan.sotofranco.dev](https://cartan.sotofranco.dev): long-form articles

## Licence

MIT. See [LICENSE-MIT](LICENSE-MIT).
