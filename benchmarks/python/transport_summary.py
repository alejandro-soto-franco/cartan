"""Check the sphere measurements and print the values used in the comparison."""

import json
import math
from pathlib import Path
import re
from statistics import median
import sys


def read(path):
    """Require five ordered rounds and both transport results for each fixture."""
    runs = {n: [] for n in (3, 10, 50)}
    values = {}
    gaps = {}
    for line in path.read_text().splitlines():
        kind, key, *fields = line.split()
        if kind == "gap":
            # Match nominal powers of ten despite rounding in powi and ^.
            raw = float(key)
            gap = 10.0 ** round(math.log10(raw))
            if not math.isclose(raw, gap, rel_tol=1e-15) or not 1e-8 <= gap <= 1:
                raise ValueError(f"Unexpected angle {raw}")
            assert gap not in gaps
            if fields == ["rejected"]:
                gaps[gap] = None
            else:
                assert len(fields) == 2
                gaps[gap] = tuple(map(float, fields))
                assert all(math.isfinite(v) and v >= 0 for v in gaps[gap])
            continue
        n = int(key)
        first, second = map(json.loads, re.findall(r"\[[^\]]+\]", line))
        if kind == "timing":
            assert int(fields[0]) == len(runs[n])
            for lo, mid, hi in (first, second):
                assert 0 < lo <= mid <= hi and math.isfinite(hi)
            runs[n].append((first[1], second[1]))
        else:
            assert kind == "values" and n not in values
            assert len(first) == len(second) == n
            assert all(math.isfinite(x) for x in first + second)
            values[n] = (first, second)
    assert all(len(v) == 5 for v in runs.values()) and runs.keys() == values.keys()
    assert len(gaps) == 9
    return runs, values, gaps


def compare(root):
    """Report ratios only for outputs that agree componentwise to 1e-12."""
    rust, rv, rg = read(root / "rust.txt")
    julia, jv, jg = read(root / "julia.txt")
    for n in rust:
        for i, mode in enumerate(("return", "output buffer")):
            delta = max(abs(a - b) for a, b in zip(rv[n][i], jv[n][i], strict=True))
            if delta >= 1e-12:
                raise ValueError(f"Results disagree for dimension {n}, {mode}")
            a, b = [median(row[i] for row in runs[n]) for runs in (rust, julia)]
            print(f"S^{n-1} {mode}: {a:.2f} ns, {b:.2f} ns, {b/a:.2f}x, {delta:.2e}")
    assert rg.keys() == jg.keys()
    for gap in rg:
        print(gap, rg[gap], jg[gap])


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
