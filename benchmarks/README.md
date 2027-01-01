# cartan benchmarks

[Parallel transport and accuracy near the antipode, 1 January 2027](TRANSPORT.md)

This directory has two comparisons.

The cross-language comparison ([CROSSLANG.md](CROSSLANG.md)) measures cartan
against Manifolds.jl, geomstats and geoopt. A speed ratio between
implementations that disagree is meaningless, so a timing row is reported only
when the corresponding values matched.

The homogenisation comparison ([HOMOG.md](HOMOG.md), [BEREA.md](BEREA.md))
measures `cartan-homog` against an independent reference implementation.

## Cross-language comparison

All four libraries read one fixture file, so agreement is measured on identical
inputs.

### Setup

Python, via uv, with the environment pinned by `requirements.txt`.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

numba caps numpy below 2.5, so the environment uses numpy 2.4.x.

`geomstats` is pinned to a main-branch commit because release 2.8.0 imports
`numpy.trapz`, removed in numpy 2.0. Its PyTorch backend imports the numpy
backend, so switching backends does not avoid the import. The fix is upstream
and unreleased.

Julia, with the depot at a path of your choice:

```bash
export JULIA_DEPOT_PATH=/path/to/julia/depot
julia --project=julia -e 'using Pkg; Pkg.instantiate()'
```

### Running

```bash
# 1. Generate the shared fixtures. Every harness reads these.
.venv/bin/python python/make_fixtures.py

# 2. Each language, in any order.
cargo run --release -p cartan-bench --bin cartan-bench-crosslang
julia --project=julia julia/bench_geometry.jl
.venv/bin/python python/bench_crosslang.py
.venv/bin/python python/bench_numba.py

# 3. Compare and write the report.
.venv/bin/python python/compare_crosslang.py --date "$(date +%F)"
```

Each harness writes `results/*_geometry.jsonl` with the computed values and
timings. The comparison reads all of them.

## Criterion benchmarks

These detect regressions in cartan itself and report confidence intervals,
which a hand-rolled timing loop cannot.

```bash
cargo bench -p cartan-manifolds
```

Criterion's output suits regression tracking. The JSON-lines harness suits
cross-language tables.

## Native timing binaries

```bash
cargo run --release -p cartan-bench --bin cartan-bench -- --all
cargo run --release -p cartan-bench --bin cartan-bench-homog
cargo run --release -p cartan-bench --bin cartan-bench-pipeline
cargo run --release -p cartan-bench --bin cartan-bench-berea
```

## Figures

```bash
.venv/bin/python figures/plot_geometry.py
.venv/bin/python figures/plot_optimization.py
.venv/bin/python figures/plot_accuracy.py
```

Output lands in `figures/out/`.

## Notes

- Absolute timings depend on the hardware, so compare ratios. The provenance
  table at the foot of each report records the machine and every library
  version.
- Fixtures use seed 42 and are committed, so a rerun uses the same inputs.
- A comparator that cannot express a case is reported and skipped. A missing
  row therefore means nobody tried the case.
