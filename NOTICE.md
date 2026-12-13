# Third-party material

This project is under the MIT licence (`LICENSE`), except for the following.

- `crates/doors-d3d12/src/tessellator_tables.bin` is the data of Apple's
  `ir_tessellator_tables.h` (Metal shader converter runtime), written out by
  `scripts/extract-tessellator-tables.c`. Copyright 2023-2025 Apple Inc., Apache License 2.0:
  see `third_party/LICENSE-Apache-2.0.txt`.
- `wine/winemac-doors-metal-layer.patch` is a change to Wine's `winemac.drv`, and is under Wine's
  licence, the GNU LGPL 2.1 or later.
- `pe/d3d12/generated/` and `crates/doors-d3d12-unix/src/generated.rs` are generated from the
  interface declarations in llvm-mingw's headers.

Not included, and needed to build or run: Apple's Metal shader converter, llvm-mingw, and (for
the gallery) Microsoft's DXC. Each has its own licence.
