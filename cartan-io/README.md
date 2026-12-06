# cartan-io

VTK, ParaView and Blender export for cartan.

[![crates.io](https://img.shields.io/crates/v/cartan-io.svg)](https://crates.io/crates/cartan-io)
[![docs.rs](https://docs.rs/cartan-io/badge.svg)](https://docs.rs/cartan-io)

Part of the [cartan](https://crates.io/crates/cartan) workspace.

## Overview

`cartan-io` writes meshes and fields in formats that existing tools read. A simulation
can be inspected without a bespoke viewer.

| What | Format |
|---|---|
| Meshes and fields | VTK `UnstructuredGrid` and `PolyData` |
| Time series | ParaView `.pvd` collections |
| Vertex animation | Blender MDD |
| FEEC fields | reconstruction from cochains for export |

The writer is dimension-generic. The same call handles a triangle mesh in R^3
and a tetrahedral mesh in R^4.

## Example

```rust,no_run
use cartan_io::Field;

// Fields have their own name and arity, so the writer needs no schema.
let temperature = Field::Scalar {
    name: "temperature".into(),
    values: vec![1.0, 2.0, 3.0],
};

// A director has no head or tail. Marking it nematic tells the renderer to
// draw it double-ended.
let director = Field::Vector {
    name: "director".into(),
    values: vec![1.0, 0.0, 0.0],
    nematic: true,
};
```

## Frames

Interpolated field values are written in the ambient frame. VTK has no notion
of a chart and draws a vector correctly only in the embedding space. Convert
after reading to obtain intrinsic components.

## Recording a run

`cartan_io::run` writes a directory of timesteps and a `.pvd` index. ParaView opens the
index as a single time series. See
`cartan-maxwell/examples/maxwell_record.rs` for a worked use.

## Licence

[MIT](LICENSE-MIT)
