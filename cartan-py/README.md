# cartan-py

Python bindings for the cartan ecosystem.

[![PyPI](https://img.shields.io/pypi/v/cartan.svg)](https://pypi.org/project/cartan/)

Part of the [cartan](https://crates.io/crates/cartan) workspace. Built
with [PyO3](https://pyo3.rs/) and [maturin](https://www.maturin.rs/).

## Overview

`cartan-py` exposes the cartan Rust library to Python: the same manifolds,
optimisers and homogenisation schemes, with numpy interop.

The crate is a separate Cargo build target outside the parent workspace. The
Python-only dependencies (PyO3, abi3 selection) stay out of the pure-Rust
crates.

## Build

```bash
pip install maturin
cd cartan-py
maturin develop --release   # install into the current virtualenv
# or
maturin build --release     # produce a wheel
```

The PyPI distribution uses `abi3-py310`, so a single wheel works for
Python 3.10 and newer. Free-threaded CPython 3.14t has no stable ABI and gets
a `cp314t` wheel of its own. The module declares itself free-thread safe, so
importing it leaves the GIL off.

## Selected API

- Manifolds: `Sphere`, `Stiefel`, `Grassmann`, `Spd`, `SO3`, `SE3`.
- Optimisation: `frechet_mean`, `RGD`, `RCG`, `RTR`.
- Homogenisation: `MoriTanaka`, `SelfConsistent`, `Differential`,
  `Maxwell`, `PonteCastanedaWillis`, and the `FullField` voxel path.
- numpy interop: manifold points and tangent vectors are `numpy.ndarray`.

## Licence

[MIT](../LICENSE-MIT)
