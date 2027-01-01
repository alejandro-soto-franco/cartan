# Parallel transport on spheres

On 1 January 2027, a single transport on the unit sphere took **9.74 ns in Cartan and 65.06 ns in Manifolds.jl**. That gives a factor of **6.68** for the functions that return a vector. When the caller supplied the output buffer, the factor was **5.87**. On the largest sphere tested, Manifolds.jl was faster.

## Timings

Each row uses one pair of points and one tangent vector. The ratio divides the Julia time by the Rust time before rounding. The last column gives the largest absolute difference between corresponding output components.

| Sphere | Output | Cartan (ns) | Manifolds.jl (ns) | Ratio | Difference |
|---|---|---:|---:|---:|---:|
| $S^2$ | Return value | 9.74 | 65.06 | 6.68× | 1.39e-17 |
| $S^2$ | Buffer | 10.72 | 62.94 | 5.87× | 2.78e-17 |
| $S^9$ | Return value | 44.49 | 94.00 | 2.11× | 5.55e-17 |
| $S^9$ | Buffer | 39.62 | 84.15 | 2.12× | 5.55e-17 |
| $S^{49}$ | Return value | 195.66 | 172.89 | 0.88× | 3.12e-17 |
| $S^{49}$ | Buffer | 144.47 | 123.24 | 0.85× | 2.78e-17 |

Cartan uses fixed-size vectors. Julia uses ordinary Float64 arrays. Supplying an output buffer still allows the library to allocate intermediate arrays. The timings include these storage choices. They do not predict throughput for batches of vectors or for other Julia array types.

## Accuracy near the antipode

On the equator, start at $p=(1,0,0)$ with unit tangent $v=(0,0.6,0.8)$. Stop an angle $h$ short of the antipode at $q=(-\cos h,\sin h,0)$. Parallel transport rotates the equatorial component and leaves the vertical component fixed. The exact result is $(-0.6\sin h,-0.6\cos h,0.8)$.

The table gives the Euclidean distance from that vector for the functions that return a vector. Each implementation evaluates the trigonometric functions in double precision.

| Gap in radians | Cartan error | Manifolds.jl error |
|---:|---:|---:|
| 1e-2 | 3.46e-13 | 1.73e-15 |
| 1e-4 | 6.29e-9 | 3.15e-13 |
| 1e-5 | 9.93e-8 | 4.96e-13 |
| 1e-6 | 1.07e-4 | 5.33e-11 |
| 1e-7 | Rejected | 4.80e-11 |
| 1e-8 | Rejected | 6.00e-9 |

At one microradian, Cartan's normal component was only $1.06\times10^{-22}$. The error lay almost entirely in the tangent plane. The [implementation](../cartan-manifolds/src/sphere.rs) divides by $1+p^\top q$, which approaches zero quadratically in $h$. Projecting the result back onto the tangent plane cannot recover accuracy lost in that division. At the antipode itself there is no unique shortest geodesic.

## Reproduction

I ran Cartan 0.12.0 at `c9def87` with rustc 1.98.1 in release mode, then Manifolds.jl 0.11.28 with Julia 1.12.7 on the same AMD Ryzen 9 8940HX. Each time is the median of five rounds. Each round takes the median of 201 batches of 32,768 calls. The programs ran sequentially on a shared workstation, so the timings can vary with CPU frequency and other activity.

From the repository root, after [setting up Julia](README.md#setup), run the following commands. The first repeats the experiment. The second checks the recorded values without rerunning the benchmark.

```sh
bash benchmarks/transport.sh /tmp/cartan-transport
python3 benchmarks/python/transport_summary.py benchmarks/results/transport-2027-01-01
```

[Inputs](results/transport-2027-01-01/inputs.txt) · [Rust measurements](results/transport-2027-01-01/rust.txt) · [Julia measurements](results/transport-2027-01-01/julia.txt)

[Rust harness](../cartan-manifolds/examples/transport_bench.rs) · [Julia harness](julia/transport.jl) · [July 2026 comparison](CROSSLANG.md)
