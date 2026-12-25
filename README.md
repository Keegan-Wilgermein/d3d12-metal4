# d3d12-metal4

Direct3D 12 on Metal 4, in Rust. It provides `d3d12.dll` and `dxgi.dll` for Windows games running
under Wine on an Apple silicon Mac, and calls Metal directly, with no Vulkan layer between.

**Status: early, but it runs real games.** Horizon Zero Dawn and Satisfactory have both been
played on it, on an M3. Feature level 12_1 is reported, with gaps. Read
[what's missing](docs/d3d12-coverage.md) before you rely on it. Ray tracing, mesh shaders,
geometry shaders and tessellation work. Variable-rate shading and sampler feedback don't.

## How it works

```
game (x64 under FEX, or arm64)
  └─ d3d12.dll / dxgi.dll      ARM64X, generated trampolines     pe/d3d12
       └─ doors_d3d12.so       COM objects, D3D12 semantics      crates/doors-d3d12-unix
            └─ renderer        Metal 4 queues, passes, shaders   crates/doors-d3d12
```

- **Shaders:** DXIL goes through Apple's Metal shader converter. Shader model 5 (DXBC) shaders
  go through this project's own translator.
- **Low overhead:** recording a draw costs 3–5 ns more than hand-written Metal 4 (M3, release build).
- **Cheap calls:** a D3D12 call from x86-64 code under FEX costs about 15 ns.
- **Descriptor heaps** are plain GPU memory, so `CopyDescriptors` is a `memcpy`.

## Requirements

- An Apple silicon Mac with Metal 4. Developed and tested only on an M3 with macOS 27.
- Apple's [Metal shader converter](https://developer.apple.com/metal/shader-converter/) 4.0,
  installed in `/usr/local`.
- Rust 1.100 or later, Python 3, and [llvm-mingw](https://github.com/mstorsjo/llvm-mingw) with
  ARM64EC support (20261117 is the version used here).
- **An arm64 Wine that can load a Unix library by path.**
  [Mach9](https://github.com/athei/mach9) 0.4.0 does, and it's the only one tested.
- **A patch to Wine's Mac driver**, for anything that draws to a window:
  [`wine/winemac-doors-metal-layer.patch`](wine/winemac-doors-metal-layer.patch). It exports the
  window's Metal layer. Without it, device creation and offscreen rendering work but swapchains
  can't be created.
- For the gallery only: [DXC](https://github.com/microsoft/DirectXShaderCompiler/releases),
  unpacked.

## Build

```bash
LLVM_MINGW=/path/to/llvm-mingw DXC_DIR=/path/to/dxc scripts/build-d3d12-pe.sh
```

The results are in `target/d3d12/`: `d3d12.dll`, `dxgi.dll` and `doors_d3d12.so`.

## Use

1. Copy those three files into the Wine prefix's `drive_c/windows/system32`, keeping a copy of
   the files they replace. `doors_d3d12.so` must sit beside the DLLs (or set
   `DOORS_D3D12_UNIXLIB` to its path).
2. Start the game with `WINEDLLOVERRIDES="d3d12,dxgi=n"`.
3. If something's wrong, set `DOORS_D3D12_LOG=warn` and `DOORS_D3D12_LOG_FILE=/some/file.log`.
   Every D3D12 feature the game uses that isn't supported is named there.

The renderer makes D3D12 devices only. Direct3D 10 and 11 games need another layer, such as
[DXMT](https://github.com/3Shain/dxmt).

## Test

```bash
cargo test --release -p doors-d3d12 -p doors-d3d12-unix
```

The tests draw on the GPU and check the pixels. The [gallery](docs/gallery.md) does the same
through the real Windows API: run `target/d3d12/gallery/doors_gallery.exe --check` under Wine.

## Documents

| | |
|---|---|
| [Coverage](docs/d3d12-coverage.md) | Every D3D12 feature, Microsoft's spec for it, its status here, and how it could be done on Metal |
| [Methods](docs/d3d12-methods.md) | The same, method by method, generated from Microsoft's header |
| [Design notes](docs/d3d12-metal4.md) | How D3D12 maps to Metal 4, measurements, and the bugs found along the way |
| [Gallery](docs/gallery.md) | One self-checking scene per technique |

"Doors" in the names and documents is the private launcher this is developed with. You don't need
it: where a document says `doors run x.exe`, run the program under your own Wine.

## Licence

[MIT](LICENSE), except the third-party material listed in [NOTICE.md](NOTICE.md): Apple's
tessellator tables (Apache 2.0) and the Wine patch (LGPL 2.1 or later).
