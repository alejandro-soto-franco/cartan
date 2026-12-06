# cartan-gpu

> **Retired, frozen at 0.9.0.** WGSL has no `f64`, so this crate cannot express
> the numerics the rest of cartan is built for, and nothing in the workspace
> depends on it. The double-precision device path is `cartan-cuda`. This crate
> is no longer a workspace member and will not track the workspace version.

wgpu compute primitives for cartan.

[![crates.io](https://img.shields.io/crates/v/cartan-gpu.svg)](https://crates.io/crates/cartan-gpu)
[![docs.rs](https://docs.rs/cartan-gpu/badge.svg)](https://docs.rs/cartan-gpu)

Part of the [cartan](https://crates.io/crates/cartan) workspace. It is a
detached Cargo workspace, which isolates its wgpu build dependencies.

## Precision

WGSL has no `f64`; it offers `f32`, `i32`, `u32` and `f16`. Everything computed
through this crate is single precision, and the rest of cartan is `f64`.

Single precision suits embeddings and visualisation. It does not reach the 1e-14
agreement of the library's scientific results, which need the CPU path.

## API

- `Device`: a `wgpu` 29 adapter, device and queue on the Vulkan backend.
- `GpuBuffer<T>`: a typed storage buffer with upload (`from_slice`) and
  synchronous readback (`to_vec`).
- `Kernel`: a compute-pipeline scaffold with a single storage buffer at group 0,
  binding 0.

FFT lives in `gpufft`. With the `fft` feature it is re-exported as
`cartan_gpu::gpufft`. The `vulkan`, `cuda` and `shared` features enable the
corresponding gpufft backends.

## Quick start (wgpu compute)

```rust,no_run
use cartan_gpu::{Device, GpuBuffer, Kernel};

let dev = Device::new().unwrap();

let n = 512_usize;
let host: Vec<f32> = (0..n).map(|i| i as f32).collect();
let buf = GpuBuffer::<f32>::from_slice(
    &dev,
    &host,
    wgpu::BufferUsages::STORAGE
        | wgpu::BufferUsages::COPY_SRC
        | wgpu::BufferUsages::COPY_DST,
)
.unwrap();

let kernel = Kernel::from_wgsl(&dev, "hello", include_str!("shaders/hello.wgsl"), "main").unwrap();
kernel.dispatch(&dev, &buf, (n as u32).div_ceil(64), 1, 1);

let out = buf.to_vec(&dev).unwrap();
```

## FFT (via gpufft)

FFT moved to the standalone [`gpufft`](https://crates.io/crates/gpufft) crate in
v0.6. Enable the `fft`, `vulkan`, `cuda` or `shared` feature to use it as
`cartan_gpu::gpufft`:

```toml
[dependencies]
cartan-gpu = { version = "0.9", features = ["vulkan"] }
```

```rust,no_run
use cartan_gpu::gpufft::{Direction, PlanDesc, vulkan::VulkanC2cPlan};
use num_complex::Complex32;

// gpufft creates its own device for FFT work; cartan_gpu::Device is for wgpu compute.
let fft_dev = cartan_gpu::gpufft::vulkan::VulkanDevice::new().unwrap();
let plan = VulkanC2cPlan::new(&fft_dev, PlanDesc { len: 1024, batch: 1 }).unwrap();
// ... execute plan ...
```

### Migrating from cartan-gpu 0.5

| v0.5 (cartan-gpu) | v0.6 (gpufft) |
|---|---|
| `cartan_gpu::Fft` | `gpufft::Fft` |
| `cartan_gpu::FftDirection` | `gpufft::Direction` |
| `cartan_gpu::VkFftBackend` | `gpufft::vulkan::VulkanBackend` |
| `cartan_gpu::CuFftBackend` | `gpufft::cuda::CudaBackend` |
| `cartan_gpu::UniBuffer` | `gpufft::UniBuffer` |
| `cartan_gpu::UniFftBackend` | `gpufft::UniFftBackend` |
| `cartan_gpu::SharedMemory` | `gpufft::shared::SharedMemory` |
| `cartan_gpu::SharedFftBuffer` | `gpufft::shared::SharedFftBuffer` |

Replace `device.plan_*` calls with `gpufft::{vulkan,cuda}::*Plan::new(&fft_dev, PlanDesc { ... })`.

## Features

| feature | enables | notes |
|---|---|---|
| `fft` | `gpufft` (no backends) | Re-exports gpufft |
| `vulkan` | `fft` + `gpufft/vulkan` | Vulkan FFT backend |
| `cuda` | `fft` + `gpufft/cuda` | CUDA FFT backend |
| `shared` | `vulkan` + `cuda` + `gpufft/shared` | Zero-copy Vk↔CUDA (Linux) |

## Tests

```
cargo test --no-default-features --tests
```

The three integration tests (`device_smoke`, `hello_shader`,
`buffer_roundtrip`) exercise the wgpu compute layer. FFT tests live in
`gpufft/tests/`.

## Licence

[MIT](LICENSE-MIT)
