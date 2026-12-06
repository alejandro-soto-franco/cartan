# cartan-stochastic

Stochastic analysis primitives on Riemannian manifolds.

[![crates.io](https://img.shields.io/crates/v/cartan-stochastic.svg)](https://crates.io/crates/cartan-stochastic)
[![docs.rs](https://docs.rs/cartan-stochastic/badge.svg)](https://docs.rs/cartan-stochastic)

Part of the [cartan](https://crates.io/crates/cartan) workspace.

## Overview

`cartan-stochastic` implements probability, SDE integration and pathwise
derivatives on any manifold implementing `cartan-core`'s
`Manifold + ParallelTransport + Retraction`.

Horizontal lift, the orthonormal frame bundle `O(M)`, Stratonovich development
and Euler–Maruyama stochastic development are defined once here for the
Hsu, Bismut, Elworthy and Malliavin constructions.

## Contents

- Orthonormal frame bundle `O(M)`: the total space of orthonormal bases of the
  tangent spaces of `M`. A point is `(p, r)` with `r = (e_1, …, e_n)` an
  orthonormal basis of `T_p M`.
- Horizontal lift: for `u ∈ T_p M`, a curve in `O(M)` whose velocity projects
  to `u` and whose frame evolves by parallel transport. The lift is a right action
  of `R^n` on the frame bundle.
- Stochastic development (Eells–Elworthy–Malliavin): the solution of the SDE on
  `O(M)` driven by Euclidean Brownian motion `W_t` with Stratonovich
  differential `∂_t (p, r) = H_i(p, r) ∘ dW^i_t`. Its projection to `M` is
  Brownian motion in the Riemannian sense.
- Wishart SPD diffusion: a closed-form SDE on the SPD manifold. `cartan-homog`
  uses it in its stochastic ensembles to perturb phase properties.

## Downstream use

`cartan-homog`'s `WishartRveEnsemble` (stochastic feature) perturbs one phase's
property along a Wishart trajectory and aggregates the effective tensors with
the Karcher (Fréchet) mean on `Spd<N>`.

## Example

```rust,no_run
use cartan_manifolds::Spd;
use cartan_stochastic::WishartSpdDiffusion;
use rand::SeedableRng;

let manifold = Spd::<3>::new();
let mut rng = rand::rngs::StdRng::seed_from_u64(0);

let p0 = manifold.identity();
let diff = WishartSpdDiffusion::new(/* parameters */);
// step the SDE forward in time
```

## Licence

[MIT](LICENSE-MIT)
