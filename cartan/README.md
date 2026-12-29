# cartan

Facade crate for the [cartan](https://github.com/alejandro-soto-franco/cartan)
workspace: Riemannian geometry, manifold optimisation and geodesic computation
in Rust.

[![crates.io](https://img.shields.io/crates/v/cartan.svg)](https://crates.io/crates/cartan)
[![docs.rs](https://docs.rs/cartan/badge.svg)](https://docs.rs/cartan)

## Overview

`cartan` re-exports the commonly used items of the subcrates under one
namespace. Add `cartan = "0.12"` to track a single version for all of them.

To control dependencies more finely, for example `cartan-core` without
`cartan-manifolds` on an embedded target, depend on the subcrates directly.

## Workspace layout

| subcrate | contents |
|---|---|
| [`cartan-core`](../cartan-core) | Abstract trait system: `Manifold`, `Retraction`, `ParallelTransport`, `Connection`, `Curvature` |
| [`cartan-manifolds`](../cartan-manifolds) | Manifold implementations: `Sphere<N>`, `Grassmann<N,K>`, `Spd<N>`, `SO(N)`, `SE(N)`, `Stiefel<N,K>` |
| [`cartan-optim`](../cartan-optim) | Optimisation: RGD, RCG, RTR, Fréchet mean |
| [`cartan-geo`](../cartan-geo) | Geodesics, curvature queries, Jacobi field integration |
| [`cartan-dec`](../cartan-dec) | Discrete exterior calculus on simplicial meshes, k-atic line bundles, Stokes solver |
| [`cartan-remesh`](../cartan-remesh) | 2D and 3D adaptive remeshing (split, collapse, flip, red refinement) |
| [`cartan-stochastic`](../cartan-stochastic) | Frame bundle, horizontal lift, Stratonovich development, Wishart SDE on SPD |
| [`cartan-homog`](../cartan-homog) | Mean-field and full-field homogenisation; periodic spectral solver via Plancherel 1.0 (direct `gpu-fft` feature) |
| [`cartan-homog-valid`](../cartan-homog-valid) | Numerical cross-validation harness |
| [`cartan-gpu`](../cartan-gpu) | wgpu compute primitives; retired at 0.9.0, see its README |
| [`cartan-py`](../cartan-py) | PyO3 and numpy bindings |

## Quick start

```rust,no_run
use cartan::prelude::*;
use cartan::manifolds::Sphere;

let s2 = Sphere::<3>;
let mut rng = rand::rng();
let p = s2.random_point(&mut rng);
let v = s2.random_tangent(&p, &mut rng).normalize() * 1.2;

let q = s2.exp(&p, &v);
let v_back = s2.log(&p, &q).unwrap();
let d = s2.dist(&p, &q).unwrap();
```

The [top-level README](../README.md) lists the features and no_std support.
Documentation is at [cartan.sotofranco.dev](https://cartan.sotofranco.dev).

## Licence

[MIT](LICENSE-MIT)
