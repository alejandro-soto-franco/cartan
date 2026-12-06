# cartan-core

Core trait definitions for Riemannian geometry.

[![crates.io](https://img.shields.io/crates/v/cartan-core.svg)](https://crates.io/crates/cartan-core)
[![docs.rs](https://docs.rs/cartan-core/badge.svg)](https://docs.rs/cartan-core)

Part of the [cartan](https://crates.io/crates/cartan) workspace.

## Overview

`cartan-core` defines the trait hierarchy that every cartan manifold depends on. Its only dependency is `rand`, for
RNG trait bounds. Downstream crates can implement custom manifolds against
the traits without any other cartan crate.

The trait hierarchy is:

```text
Manifold (exp, log, inner, project, validate)
  |
  +-- Retraction (cheaper exp approximation)
  +-- ParallelTransport -> VectorTransport (blanket impl)
  +-- Connection (Riemannian Hessian)
  |     |
  |     +-- Curvature (Riemann tensor, Ricci, scalar)
  +-- GeodesicInterpolation (gamma(t) sampling)
```

All floating-point computation uses the `Real` type alias (currently `f64`).
`CartanError` is the structured error type shared across the workspace.

## Fibre bundles and rotors

`cartan-core` defines associated fibre bundles over simplicial meshes:
the `Fiber` trait (with `U1Spin2`, `TangentFiber`, `NematicFiber3D`), discrete
connections (`DiscreteConnection`, `EdgeTransport2D/3D`) and the covariant
Laplacian `CovLaplacian`.

Parallel transport is stored as SO(d) matrices or as geometric-algebra rotors
(`Rotor2`, `Rotor3`, `RotorConnection`, `CovLaplacian::apply_rotor`). A rotor
stores the same rotation in fewer floats and inverts by conjugation. The two
paths agree to floating-point tolerance.

## Example

```rust,no_run
use cartan_core::{Manifold, Real};

/// Check that a point lies on the manifold and compute a tangent norm.
fn tangent_norm<M: Manifold>(m: &M, p: &M::Point, v: &M::Tangent) -> Real {
    assert!(m.check(p).is_ok());
    m.inner(p, v, v).sqrt()
}
```

## no_std

For embedded targets, disable default features and enable `alloc`:

```toml
cartan-core = { version = "0.9", default-features = false, features = ["alloc"] }
```

## Licence

[MIT](LICENSE-MIT)
