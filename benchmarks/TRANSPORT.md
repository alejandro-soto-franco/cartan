# Parallel transport on spheres

On 1 January 2027, Cartan 0.12.2 took **6.81 ns** to transport a vector on the unit sphere. Manifolds.jl took **65.68 ns** on the same input. The ratio was **9.64×** for functions returning a vector and **8.57×** with an output buffer. On the largest sphere, Julia was faster when returning a vector.

## Timings

Each row uses one pair of points and one tangent vector. The ratio divides the Julia time by the Rust time before rounding. The last column gives the largest absolute difference between corresponding output components.

| Sphere | Output | Cartan (ns) | Manifolds.jl (ns) | Ratio | Difference |
|---|---|---:|---:|---:|---:|
| $S^2$ | Return value | 6.81 | 65.68 | 9.64× | 2.08e-17 |
| $S^2$ | Buffer | 7.52 | 64.47 | 8.57× | 2.08e-17 |
| $S^9$ | Return value | 34.08 | 94.38 | 2.77× | 5.55e-17 |
| $S^9$ | Buffer | 31.83 | 85.95 | 2.70× | 5.55e-17 |
| $S^{49}$ | Return value | 164.56 | 154.79 | 0.94× | 2.78e-17 |
| $S^{49}$ | Buffer | 125.26 | 124.87 | 1.00× | 2.78e-17 |

Cartan uses fixed-size vectors. Julia uses ordinary Float64 arrays. Supplying an output buffer still allows the library to allocate intermediate arrays. The timings include these storage choices. They do not predict throughput for batches of vectors or for other Julia array types.

## Accuracy near the antipode

On the equator, start at $p=(1,0,0)$ with unit tangent $v=(0,0.6,0.8)$. Stop an angle $h$ short of the antipode at $q=(-\cos h,\sin h,0)$. Parallel transport rotates the equatorial component and leaves the vertical component fixed. The exact result is $(-0.6\sin h,-0.6\cos h,0.8)$.

The table gives the Euclidean distance from that vector for the functions that return a vector. Each implementation evaluates the trigonometric functions in double precision.

| Gap in radians | Before the fix | Cartan 0.12.2 | Manifolds.jl |
|---:|---:|---:|---:|
| 1e-2 | 3.46e-13 | 0 | 1.73e-15 |
| 1e-4 | 6.29e-9 | 6.78e-21 | 3.15e-13 |
| 1e-5 | 9.93e-8 | 2.22e-16 | 4.96e-13 |
| 1e-6 | 1.07e-4 | 2.22e-16 | 5.33e-11 |
| 1e-7 | Rejected | Rejected | 4.80e-11 |
| 1e-8 | Rejected | Rejected | 6.00e-9 |

At one microradian, the [previous implementation](results/transport-2027-01-01/rust.txt) produced a vector whose normal component was only $1.06\times10^{-22}$. Almost all the error lay in the tangent plane.

For unit endpoints, $1+p^\top q=\frac12\lVert p+q\rVert^2$. As the endpoints approach antipodes, the left side loses precision through cancellation. Cartan now forms the chord $p+q$ directly and reflects the tangent vector across its orthogonal hyperplane. Both [transport methods](../cartan-manifolds/src/sphere.rs) reject a chord length at or below $10^{-7}$. At the antipode there is no unique shortest geodesic.

These errors concern the equatorial path above. For arbitrary endpoints, small changes in their coordinates can change the direction of a nearly antipodal geodesic appreciably.

## Reproduction

I ran Cartan 0.12.2 (fix `a09046f`) with rustc 1.98.1 in release mode, then Manifolds.jl 0.11.28 with Julia 1.12.7 on the same AMD Ryzen 9 8940HX. Each time is the median of five rounds. Each round takes the median of 201 batches of 32,768 calls. The programs ran sequentially on a shared workstation, so the timings can vary with CPU frequency and other activity.

From the repository root, after [setting up Julia](README.md#setup), run the following commands. The first repeats the experiment. The second checks the recorded values without rerunning the benchmark.

```sh
bash benchmarks/transport.sh /tmp/cartan-transport
python3 benchmarks/python/transport_summary.py benchmarks/results/transport-0.12.2
```

[Inputs](results/transport-0.12.2/inputs.txt) · [Rust measurements](results/transport-0.12.2/rust.txt) · [Julia measurements](results/transport-0.12.2/julia.txt)

[Rust harness](../cartan-manifolds/examples/transport_bench.rs) · [Julia harness](julia/transport.jl) · [July 2026 comparison](CROSSLANG.md)
