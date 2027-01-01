#!/usr/bin/env bash
# Run from the workspace root. Keep the raw measurements for each implementation.
set -euo pipefail
out=${1:?provide an output directory}
mkdir -p "$out"
python3 - <<'PY' > "$out/inputs.txt"
import json
with open('benchmarks/fixtures/geometry_cases.json') as f:
    for c in json.load(f)['cases']:
        if c['manifold'] == 'sphere':
            print(c['dim'], *c['p'], *c['q'], *c['v'])
PY
cargo build --release -j2 --locked -p cartan-manifolds --example transport_bench
target/release/examples/transport_bench < "$out/inputs.txt" > "$out/rust.txt"
julia --startup-file=no -t1 --project=benchmarks/julia benchmarks/julia/transport.jl < "$out/inputs.txt" > "$out/julia.txt"
python3 benchmarks/python/transport_summary.py "$out"
