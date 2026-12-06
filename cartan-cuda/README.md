# cartan-cuda

Batched double-precision manifold operations on CUDA, via
[cuda-oxide](https://github.com/NVIDIA/cuda-rust/tree/main/cuda-oxide).

Part of the [cartan](https://crates.io/crates/cartan) workspace. It is unpublished and sits outside the workspace. See [Status](#status).

## Using it

`Device` owns a context, its stream and the compiled module. Methods take
batches as slices:

```rust
use cartan_cuda::Device;

let dev = Device::new(0)?;

// n * dim doubles each, row-major with stride dim.
let exp = dev.sphere_exp(&p, &v, dim)?;
let log = dev.sphere_log(&p, &q, dim)?;

// n * 9 doubles each, row-major 3x3.
let dist = dev.spd3_dist(&a, &b)?;
```

Construction dominates the run time, so keep one `Device` while there is work for
it. Shapes are checked on the host before anything reaches the device. A ragged
batch returns `CudaError::Shape`.

The `harness` feature is on by default and adds `cartan-core` and
`cartan-manifolds` for the accuracy binary. Without it the library depends only
on the cuda-oxide crates.

## Purpose

Double precision. `cartan-gpu` targets wgpu and WGSL has no `f64`, so
everything through it is single precision while the rest of cartan is double.
CUDA has `f64` natively and these kernels meet the tolerance of the CPU code.

Measured against the CPU implementation on an RTX 5060 Laptop:

| dim | points | `exp` max error | `log` max error |
|---|---|---|---|
| 3 | 4096 | 3.22e-15 | 3.33e-16 |
| 10 | 4096 | 3.33e-16 | 3.89e-16 |
| 50 | 2048 | 1.67e-16 | 2.71e-16 |

The affine-invariant distance on SPD(3), 4096 pairs, agrees to 9.58e-15
relative. All figures are at machine precision, which an f32 path cannot reach
(it stops near 1e-6).

## Kernels

Kernels are written in Rust and `rustc-codegen-cuda` compiles them to PTX, so
there is no separate shader language or embedded source string:

```rust
#[kernel]
pub fn sphere_tangent_norm(v: &[f64], dim: u32, mut out: DisjointSlice<f64>) {
    let idx = thread::index_1d();
    let i = idx.get();
    let mut sum_sq = 0.0f64;
    for k in 0..dim as usize {
        let x = v[i * dim as usize + k];
        sum_sq += x * x;
    }
    if let Some(slot) = out.get_mut(idx) {
        *slot = sum_sq.sqrt();
    }
}
```

## SPD(3) distance

Distance is one scalar per pair and fits the one-element-per-thread shape. Each
thread computes the Cholesky factor of `P`, the spectrum of `L^-1 Q L^-T` by
cyclic Jacobi, and `sqrt(sum log^2(lambda))`. As in the CPU path, the matrix
logarithm is never formed.

Cyclic Jacobi needs few branches and no pivoting and works entirely in
registers on a 3x3 matrix. Eigenvectors are not accumulated because only the
spectrum enters the result.

## Sphere operations as two kernels

`DisjointSlice` gives each thread exactly one output element, so the writes are
provably non-overlapping. A batched `exp` produces `dim` elements per point and
does not fit that shape.

Two kernels do. The first runs per point, performs the O(dim) reduction and
writes one scalar. The second runs per output element and reads that scalar. The
reduction then runs once per point and not once per component.

## Running

```bash
cargo oxide run cartan-cuda
```

Needs Rust 1.99.1 as pinned in `rust-toolchain.toml`, a CUDA toolkit with
libNVVM, and `cargo-oxide`. Check with `cargo oxide doctor`.

Name the backend explicitly to bypass the global cache:

```bash
export CUDA_OXIDE_BACKEND=~/cuda-rust/cuda-oxide/crates/rustc-codegen-cuda/target/debug/librustc_codegen_cuda.so
```

`cargo-oxide` resolves the backend in this order: `CUDA_OXIDE_BACKEND`, project
`.cargo/cuda-oxide.toml`, local repo build, cached build at
`~/.cargo/cuda-oxide/`, then auto-fetch from git. A build run from outside the
cuda-oxide checkout falls through to the cache, and `cargo oxide setup`
rebuilds the in-repo backend without refreshing the cache, so the cache can be
arbitrarily old. A cache two months stale rejected `acos` with
`FORBIDDEN CRATE IN DEVICE CODE` while the in-repo examples using the same call
compiled.

`rm -rf ~/.cargo/cuda-oxide` clears the cache. The environment variable above
bypasses it.

A run that stops at `DriverError(803)` has a userspace driver newer than the
loaded kernel module, as after a driver upgrade without a reboot. `nvidia-smi`
reports the same fault as an NVML version mismatch. Compilation is unaffected
because PTX generation goes through libNVVM and never opens the device.

## Host-side checks

Compilation to PTX needs the backend, but the host half of the crate builds
under the pinned toolchain alone:

```bash
cargo test          # shape checking and the error type
cargo clippy --all-targets --all-features -- -D warnings
```

The `cartan-cuda` job in CI runs these. The runner has no GPU and no libNVVM, so
it neither compiles nor launches a kernel. It checks the batched API and the
signatures the kernels are called through.

## Device-code constraints

Device code may use only the local crate, `cuda_device` and `core`. `f64`
transcendentals live in `std`, so they reach the GPU through an allowlist that
lowers them to libdevice (`acos` becomes `__nv_acos`). A function outside the
allowlist is rejected at compile time.

The same backend compiles the host-side code of this crate, so it admits fewer
dependencies than an ordinary crate.

## Status

The crate is unpublished for three independent reasons:

1. Six of the crates this one reaches remain unpublished, and cargo rejects git
   dependencies at publish time.
2. It pins Rust 1.99.1 with `rustc-dev` and `llvm-tools` and sets
   `RUSTC_BOOTSTRAP=1` in `.cargo/config.toml`, as a rustc backend requires. cartan is on stable with an MSRV of 1.89.
3. It builds through `cargo oxide`, not `cargo build`.

Only the first can change. `cuda-core` and `cuda-bindings` are on
crates.io at 0.3.1, published from cutile-rs, and `oxide-artifacts` at 0.2.1
from cuda-oxide itself. Absent as of 2026-09-05 are `cuda-device`, `cuda-host`,
`cuda-macros`, `reserved-oxide-symbols`, `cuda-artifact-finalizer`,
`libnvvm-sys` and `nvjitlink-sys`. Once those are published, the three git dependencies
in `Cargo.toml` become version requirements and the crate publishes with no
other change.

The rest of cartan is unaffected. This crate has its own workspace and is in the
root `exclude` list, so the stable build and the workspace jobs never see it.

## Pinned revision

The three cuda-oxide dependencies name an exact `rev` in `Cargo.toml`.
`Cargo.lock` is gitignored across this repository, so a floating git dependency
resolves to `main` at clone time, and the NVIDIA/cuda-rust layout still changes.

All three must use one revision. Mixed revisions give two crate instances and a
type mismatch at the pliron `Context` boundary, even with identical content.

To move the pin: change the revision on all three, run `cargo oxide build --
--release`, then run both harnesses below and check each exits zero.

## Harnesses

```bash
cargo oxide run                                                  # manifold ops
cargo oxide run --bin hodge-mass-check --features matfree-harness  # Hodge mass
```

Both compare against the CPU implementation and exit non-zero on disagreement.
`cargo oxide run <EXAMPLE>` ignores the name in a standalone project and runs
the default binary, so the second harness is a `[[bin]]` selected by `--bin`.

## Galerkin Hodge mass

`DeviceHodgeMass` applies `M_k` in element form, for the operator
`cartan-matfree` builds. One thread owns one degree of freedom and gathers every
element-matrix row feeding it, so each write is single and needs no atomic. The
scatter form loops over cells and accumulates into shared degrees of freedom.
It needs an atomic floating-point add, which reorders the summation between
runs and prevents comparison with the host path at 1e-13.

Operator data is uploaded once. A Krylov iteration applies the same operator
tens of times and a per-application upload would measure the bus.

Measured on an RTX 5060 Laptop, sm_120, against the host path on the same
gather ordering:

| interior dofs | CPU us/apply | GPU us/apply | speedup | agreement |
|---:|---:|---:|---:|---:|
| 316 | 6.2 | 12.4 | 0.50x | 2.0e-16 |
| 3,032 | 65.3 | 13.4 | 4.89x | 3.5e-16 |
| 26,416 | 616.2 | 38.3 | 16.1x | 3.0e-16 |
| 220,256 | 14,159.2 | 383.4 | 36.9x | 4.6e-16 |

Agreement is the relative error against the infinity norm of the result.
Dividing by each component instead reports up to 1e-11, which is cancellation
in the denominator.

The GPU is slower below about a thousand degrees of freedom. `f64` runs at 1/71
of `f32` on consumer Blackwell, so the device wins on memory traffic and loses
on arithmetic. A small problem also stays inside the host cache and never
reaches the bandwidth at which the device is faster.

Only the operator application runs on the device. The Krylov iteration runs on
the host, so the device path is verified and not yet wired into
`cartan-maxwell`. It still needs the device-resident `dot`, `axpy` and `aypx`
named by `cartan_matfree::MassBackend`. Without them every iterate crosses PCIe
twice per step and take longer than the operator saves.

## Licence

[MIT](LICENSE-MIT)
