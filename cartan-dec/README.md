# cartan-dec

Discrete exterior calculus on Riemannian manifolds.

[![crates.io](https://img.shields.io/crates/v/cartan-dec.svg)](https://crates.io/crates/cartan-dec)
[![docs.rs](https://docs.rs/cartan-dec/badge.svg)](https://docs.rs/cartan-dec)

Part of the [cartan](https://crates.io/crates/cartan) workspace.

## Overview

`cartan-dec` builds discrete differential operators on simplicial meshes from
the geometry in `cartan-core`, for use in PDE solvers. All metric information enters through the Hodge star. The exterior derivative
is metric-free and encodes the topology.

Contents:

- `Mesh<M, K, B>`: a simplicial complex over manifold `M` with simplex
  dimension `K` and boundary dimension `B`.
- `ExteriorDerivative`: sparse boundary operators d0 and d1 (via `nalgebra-sparse`).
- `HodgeStar`: diagonal Hodge star operators (barycentric vertex areas by default, circumcentric edge weights). On right-triangle grids some edge weights can vanish. The legacy `star_k_inv` returns a thresholded reciprocal; use `try_star_k_inv(k, abs_tol, rel_tol)` to reject singular or numerically near-singular diagonals rather than regularize them.
- `Operators`: assembled Laplace–Beltrami, Bochner and Lichnerowicz Laplacians.
- `mesh_quality`: Delaunay and well-centred predicates, intrinsic edge flips,
  and Lloyd/CVT smoothing.
- `mesh_gen`: icosphere and torus builders, with optional well-centred output.
- `line_bundle`: `Section<K>` for k-atic fields, `ConnectionAngles`,
  `BochnerLaplacian<K>` and exact discrete defect charges (Poincaré–Hopf).
- `extrinsic`: tangent-plane projection, FEM gradients, the Killing operator,
  DIV, GRAD and a viscosity Laplacian for surfaces in R^3 (after Zhu,
  Saintillan and Chern 2025).
- `stokes`: an augmented Lagrangian solver for incompressible viscous flow on
  triangle meshes.
- Upwind covariant advection and discrete divergence for scalar, vector and
  tensor fields.

Operators are generic over `M: Manifold` and the const generics `K` and `B`.
The same code runs on flat meshes and curved Riemannian surfaces.

## Example

```rust,no_run
use cartan_dec::{FlatMesh, Operators};
use cartan_manifolds::Euclidean;
use nalgebra::DVector;

// Build a 4x4 uniform triangular grid on [0,1]^2.
let mesh = FlatMesh::unit_square_grid(4);
let ops = Operators::from_mesh(&mesh, &Euclidean::<2>);

// Apply the scalar Laplacian to a vertex field.
let f = DVector::from_element(mesh.n_vertices(), 1.0);
let lf = ops.apply_laplace_beltrami(&f);
```

## Licence

[MIT](LICENSE-MIT)
