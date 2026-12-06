# cartan-maxwell

Maxwell evolution on a prescribed evolving simplicial-Riemannian background.

[![crates.io](https://img.shields.io/crates/v/cartan-maxwell.svg)](https://crates.io/crates/cartan-maxwell)
[![docs.rs](https://docs.rs/cartan-maxwell/badge.svg)](https://docs.rs/cartan-maxwell)

Part of the [cartan](https://crates.io/crates/cartan) workspace.

## Overview

`cartan-maxwell` evolves the electromagnetic field on a background whose
geometry changes with time. The background is prescribed and not solved
for: this is Maxwell on a given spacetime.

Geometry is stored as squared edge lengths (`MeshLengthsSq`), the Regge
primitive. The per-cell metric is linear in them. A prescribed metric evolution
enters polynomially with no square roots and indefinite signatures stay
representable.

The FEEC layer uses the upstream
[`formoniq`](https://crates.io/crates/formoniq) crates.

## Structure

| module | role |
|---|---|
| `driver` | prescribes the background: a metric as a function of time |
| `evolver` | leapfrog Ampere and Faraday updates on that background |
| `state` | field state as cochains |

`FlrwDriver` supplies a Friedmann–Lemaître–Robertson–Walker background. It
scales its stored data by `a(t)^2` because the data is squared lengths.

## Ampere solve

The metric changes every step and the grade-1 Hodge mass changes with it. The
evolver applies that mass in element form through
[`cartan-matfree`](https://crates.io/crates/cartan-matfree) and solves with
Jacobi-preconditioned conjugate gradients. No sparse matrix or factorisation is
rebuilt.

A mass matrix is spectrally equivalent to its diagonal with a mesh-independent
constant. The iteration count stops growing once past the pre-asymptotic
regime, at 31 iterations at both 10,836 and 17,486 interior degrees of freedom.

A dense Cholesky factorisation rebuilt on every step was cubic in the interior
degree-of-freedom count and capped the reachable mesh. Timings for one Ampere
solve on a unit cube:

| interior dofs | dense | matrix-free | speedup |
|---:|---:|---:|---:|
| 3,032 | 934 ms | 8.9 ms | 105x |
| 6,130 | 18.6 s | 18.0 ms | 1,035x |
| 10,836 | 100.4 s | 31.1 ms | 3,228x |
| 17,486 | over the memory cap | 47.3 ms | n/a |

`with_cg` sets the relative residual and the iteration ceiling. The default is
`1e-12` in at most 500 iterations, tight enough to stay out of the energy drift
and reached in about 31 iterations.

## Example

`examples/maxwell_record.rs` evolves a field on an expanding background and
records it through `cartan-io` for ParaView.

```bash
cargo run -p cartan-maxwell --example maxwell_record
```

## Licence

[MIT](LICENSE-MIT)
