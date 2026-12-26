# Doors' own D3D12 on Metal 4

`crates/doors-d3d12` is the start of a Direct3D 12 implementation written directly against
Metal 4, as an alternative to the two paths Mach9 ships today: vkd3d-proton → Vulkan →
KosmicKrisp → Metal (two translation layers), and Apple's closed D3DMetal (not redistributable).

## Why it can be fast

D3D12 and Metal 4 were designed around the same ideas, so the hot path is mostly renaming. There's
no hazard tracking or state shadowing beyond the cheap filters below.

| D3D12 | Metal 4 | Cost on the hot path |
|---|---|---|
| `ID3D12CommandQueue` | `MTL4CommandQueue` | — |
| command allocator + list | `MTL4CommandAllocator` + `MTL4CommandBuffer` | allocator memory reused each frame |
| `ExecuteCommandLists(n)` | one `commit:count:` | ~3 µs per submit (measured) |
| `ID3D12Fence` Signal / Wait / GetCompletedValue | `MTLSharedEvent` signal / GPU-side wait / `signaledValue` | 14 µs CPU↔GPU round trip (measured) |
| root CBV/SRV/UAV (GPU VA) | argument-table `setAddress:atIndex:` | one call, filtered when unchanged |
| descriptor heap (CBV/SRV/UAV, sampler) | GPU buffer of `MTLResourceID`s / sampler IDs, read bindlessly by converted shaders | **zero** per-draw CPU work; `CopyDescriptors` is a memcpy |
| `ResourceBarrier` (UAV / aliasing) | encoder or queue barriers by stage | only where the app asks |
| transition barriers | mostly nothing: Apple GPUs have no layout transitions | free |
| `MakeResident` / heaps | one queue-wide `MTLResidencySet`, committed only on change | no per-encoder `useResource` |
| UPLOAD / READBACK heaps | shared (unified) memory, write-combined for upload | **no staging copies** |
| DEFAULT heap | private storage (lossless compression on render targets) | — |
| placed resources / aliasing | `MTLHeap` placement + `MTL4VisibilityOptions::ResourceAlias` | — |
| PSO creation | async `MTL4Compiler` + `MTL4Archive` / pipeline-dataset cache | no in-game compile stutter after the first run |
| `ExecuteIndirect` | indirect command buffers / `dispatchThreadgroupsWithIndirectBuffer` | GPU-driven |
| tiled resources | sparse textures + `updateTextureMappings` on the queue | — |

### Measured on this M3 (`cargo run --release -p doors-d3d12 --example overhead`)

- Recording a dispatch with a root-descriptor change: **~107 ns**. With redundant state (the
  common game pattern) it's **~66 ns**, so a 10 000-draw frame costs about 0.7–1.1 ms of CPU.
- `ExecuteCommandLists` + `Signal`: **2–4 µs**.
- Empty submit to the CPU seeing the fence: **~14 µs median**.

### Unified memory, exploited

- A discrete-GPU D3D12 game uploads like this: write UPLOAD → `CopyBufferRegion` → DEFAULT. On
  Apple silicon the UPLOAD buffer is already GPU memory. When a DEFAULT buffer is only ever
  filled by copies from UPLOAD, the copy can be dropped and the DEFAULT resource aliased to
  shared memory (decided per resource, from what the game actually does in its first frames).
- READBACK maps cost nothing: the CPU reads the GPU's memory directly.

## Shaders

DXIL goes to `metallib` via Apple's Metal Shader Converter (`libmetalirconverter`, which Apple
lets apps redistribute). It turns D3D12 root signatures into top-level argument buffers that
match the argument-table and descriptor-heap layout above. Compiled pipelines are cached per
game (`MTL4Archive`) and are pre-built from Steam's shader cache when a game installs, so the
first launch doesn't stutter.

## How it plugs in

- A PE `d3d12.dll` (+ `d3d12core.dll`) built for **ARM64X**: Mach9 requires every 64-bit Direct3D
  module to be ARM64X, so the native arm64 half runs at full speed for x64 games under
  ARM64EC. It talks to this crate's unix half through Wine's unixlib calls, as DXMT's
  `winemetal.so` does.
- It's selected per game with a compatdb `dll_overrides` rule (`d3d12,d3d12core=n`) and a DLL in
  the prefix. Later, it could become a Mach9 `dxgi` tree upstream.
- It ships behind `doors config <game> d3d12_backend=doors` and stays opt-in until it beats
  vkd3d-proton on the test games.

What's implemented and what a complete D3D12 still needs: [d3d12-coverage.md](d3d12-coverage.md).

## Milestones

1. ✅ Metal 4 core: device, queue, residency, fences, allocator reuse, root addresses, UAV
   barriers, GPU-side waits (`metal4.rs`, tested on the GPU), DXGI format and state tables.
2. ✅ Resources (`resource.rs`, tested on the GPU): textures from `D3D12_RESOURCE_DESC` values
   (typeless formats get pixel-format views), placement heaps and placed buffers/textures with
   `GetResourceAllocationInfo` sizes, argument-buffer samplers, and shader-visible descriptor
   heaps in Metal Shader Converter's 24-byte entry layout. A compute shader reads textures and
   samples through them bindlessly; `CopyDescriptors` is a memcpy; sampler heaps keep their
   samplers alive, since D3D12 gives the app no sampler object to hold.
3. Shaders (in progress, `shader.rs`, `root_signature.rs`): ✅ Metal Shader Converter loaded at
   runtime, DXIL → metallib with reflection, compute pipelines from converted shaders.
   ✅ `CreateRootSignature`: serialized 1.0/1.1 blobs (DXBC `RTS0`) parsed and handed to the
   converter, which reports each parameter's offset in the top-level argument buffer; static
   samplers become a sampler table the converter expects in an extra entry after the
   parameters. ✅ Root arguments: command lists keep them on the CPU and snapshot them into a
   per-list GPU ring only when changed, so every dispatch sees its own values. Tested on the
   GPU with DXC-compiled shaders: root constants, a root UAV, an SRV descriptor table and a
   static sampler. Next: vertex/pixel stages and render pipelines, then the PSO cache.
4. Graphics (in progress, `graphics.rs`): ✅ graphics pipelines from
   `D3D12_GRAPHICS_PIPELINE_STATE_DESC` values (vertex and pixel shaders, input layouts through
   Metal vertex fetch with draw-time strides, render-target formats, blending, depth format,
   topology class; cull, winding and fill as encoder state), render passes from
   `OMSetRenderTargets` with clears folded into load actions, separate graphics root arguments,
   vertex buffers, viewport, scissor and `DrawInstanced`. ✅ `DrawIndexedInstanced` (16- and
   32-bit indices, start index, base vertex), depth-stencil state from `D3D12_DEPTH_STENCIL_DESC`,
   depth and stencil targets with clears as load actions, `OMSetStencilRef`, `OMSetBlendFactor`,
   depth bias and depth clip, up to 16 viewports and scissor rectangles, and the draw parameters
   converted vertex shaders read. GPU tests check the pixels: a triangle, depth-tested indexed
   quads, a stencil mask, and D3D12's SV_VertexID / SV_InstanceID rule (neither includes the
   draw's start or base location). ✅ Render passes open lazily at the first draw after
   `OMSetRenderTargets`; `ClearRenderTargetView` / `ClearDepthStencilView` wait and become that
   pass's load actions (free on tile-based GPUs), or a pass of their own if nothing draws to the
   target before a dispatch or `Close`. A clear between draws closes the pass so it lands in
   order. Pipeline, viewports, scissors, stencil ref and blend factor are shadowed and replayed
   on each new encoder, as D3D12 keeps them across target changes. `SetGraphicsRootSignature`
   with static samplers. ✅ `ResourceBarrier` (`barrier.rs`): transitions map each
   `D3D12_RESOURCE_STATES` to the Metal stages that touch it, and the next encoder waits on a
   queue barrier for them. Transitions end an open render pass, as vkd3d-proton does. UAV
   barriers stay inside the open encoder when that orders enough. Each list starts with a full
   queue barrier, and consecutive passes are ordered fragment to fragment. A GPU test draws to
   a GPU-only target, transitions it, and samples it from a compute shader. ✅ Copies
   (`copy.rs`): `CopyBufferRegion`, `CopyTextureRegion` both ways with D3D12 placed footprints
   (row pitch, block rows for BC formats, depth or stencil plane), texture to texture, and
   `CopyResource`, all on the compute encoder as Metal 4 has it. Tested as games stream:
   staging buffer, GPU-only texture, readback of a sub-box. Footprint boxes with a non-zero
   `left` and 24-bit depth data aren't handled yet (logged). ✅ `ExecuteIndirect`
   (`indirect.rs`): D3D12's draw, indexed-draw and dispatch arguments have Metal's layouts, so
   plain signatures run straight from the app's buffer. A GPU count buffer, or per-command root
   constants and root CBV/SRV/UAV addresses, go through a small Doors kernel first. It zeroes
   commands past the count and writes each command its own root arguments. The kernel runs
   before the pass opens, so the usual cull → barrier → ExecuteIndirect flow splits nothing.
   Per-command vertex or index buffer views (they need Metal indirect command buffers) are
   logged and skipped. Tested on the GPU: patched dispatches with a count of 2 of 3, and
   counted draws. The compute PSO now survives the hidden encoder switches, as D3D12 state does.
   ✅ `ResolveSubresource` as a short resolve pass, tested at 4x MSAA. Folding it into the pass
   that drew would save loading the samples again, but Metal fixes a pass's resolve texture
   when the pass begins. ✅ Rectangle clears (`clear.rs`): scissored full-screen triangles
   with Doors' own pipelines (float, uint, sint, depth/stencil), cached per list and bound
   through an argument table of their own. Doors' internal shaders compile on a background
   thread from device creation: the first command list costs about 0.1 ms, not the 35 ms
   compile. ✅ PSO cache (`shader_cache.rs`): Metal already keeps its GPU compiles across
   launches (0.8 ms cold, 0.05–0.2 ms after), so the cache covers what Metal doesn't, the
   DXIL-to-Metal conversion. Conversions are kept in memory (capped at 64 MB, oldest out) and
   on disk in `~/Library/Caches/Doors/d3d12-shaders` (written atomically, pruned past 1 GB).
   The key is a SHA-256 of the DXIL, entry, stage, root signature and converter version.
   Measured on the test compute shader: 0.9 ms to convert, 26 µs from disk, 8 µs from
   memory. **Milestone 4 is complete.**

   Diagnostics: `DOORS_D3D12_LOG=warn` logs each unsupported feature, fallback or invalid call
   the first time it happens and writes a count summary at exit; `trace` adds a line per
   recorded command. `DOORS_D3D12_LOG_FILE` sends it to a file (Wine often loses stderr). While the
   game runs, writing `trace N` (frames) or `skip a,b` to `<that file>.ctl` takes effect live. Off,
   it costs nothing measurable.

   Speed (M3, release, `cargo test --release -p doors-d3d12 -- --ignored --nocapture perf`):
   recording an indexed draw with a changed root constant costs about 105 ns, 3–5 ns more than
   a native Metal 4 app making the same calls by hand. A dispatch costs about 112 ns, no more
   than the native path. A compute PSO takes about 2 ms to create (1.2 ms DXIL conversion,
   0.8 ms Metal). `ExecuteIndirect` costs about 22 ns per command, the same as Metal's own
   indirect loop. Root arguments and draw parameters go into a per-list ring of 1 MB chunks
   that grows for long lists and is reused after `Reset`. Shader libraries load from memory.
5. The PE/unixlib split and the ARM64X build; DXGI swapchain → `CAMetalLayer` with MetalFX
   upscaling. In progress:
   ✅ Plumbing (`pe/d3d12/`, `crates/doors-d3d12-unix`, `scripts/build-d3d12-pe.sh`). The PE
   side is C built with llvm-mingw as ARM64X (`-marm64x`). The Unix side is a Rust cdylib that
   exports Wine's `__wine_unix_call_funcs`, built with an unwinding profile (`unixlib`) so a
   panic fails the call instead of the game. Mach9's Wine loads a Unix library by path for any
   DLL (`NtQueryVirtualMemory(MemoryWineLoadUnixLibByName)`), so `d3d12.dll` needn't be a Wine
   builtin. It finds `doors_d3d12.so` beside itself, or at `DOORS_D3D12_UNIXLIB`. Proven under
   `doors run` with an x86-64 test program: it loads the ARM64X DLL, which reaches Metal 4
   through the Unix side.
   **Measured: a D3D12 call from x86-64 code costs about 15 ns** (`GetGPUVirtualAddress`,
   `pe/d3d12/tests/crossing.c`), so each method can call straight through, with no
   command-stream batching layer between the two sides. It cost about 250 ns until 2026-12-25:
   the dispatcher Wine gives an ARM64EC DLL is a wrapper in the emulator, which switches the
   CPU's x86 memory ordering off for the call and on again after it, with a system call each
   way. The DLL now finds what that wrapper jumps to and calls it directly, leaving the ordering
   on, which is only ever stricter than Arm code needs. The Unix side checks the address is in
   Wine's ntdll.so first; if anything looks different, calls go through the wrapper as before
   (`DOORS_D3D12_SKIP=directcalls` forces that). The probe that first measured 4 ns looped
   inside the DLL, so it never crossed back to x86-64 code.
   ✅ COM layer: `scripts/gen-d3d12-thunks.py` reads llvm-mingw's `d3d12.h` and generates both
   sides. The PE side is one trampoline per method plus the vtables (17 interfaces, 201 distinct
   methods, vtable order straight from the header). The Unix side is a matching table, a
   constant per method, and 119 IIDs. Every object lives in Rust (`crates/doors-d3d12-unix/src/
   com.rs`): a `#[repr(C)]` header holding the PE vtable, an atomic refcount, the interfaces
   QueryInterface answers, private data and names, and its device. Unimplemented methods log
   their name under `DOORS_D3D12_LOG` and return `E_NOTIMPL`. The renderer's types are now
   thread-safe (compile-time checked), and each D3D12 queue gets its own Metal 4 queue.
   `pe/d3d12/tests/smoke.c` passes under `doors run` as an x86-64 program: device, debug
   layer, QueryInterface across versions, a GPU fence round trip on a queue, GetDevice, names,
   private data and release.
   ✅ **First triangle through the real API** (`pe/d3d12/tests/triangle.c`). An x86-64
   program uses D3D12 as a game does, under `doors run`. It creates a root signature from a
   blob and a PSO from DXC-compiled DXIL, puts vertices in an upload heap, then clears and draws
   a render target through an RTV heap. A barrier, a copy into a readback heap via
   `GetCopyableFootprints`, and a fence with a Windows event follow. Two frames are checked
   pixel by pixel, the second after `ID3D12CommandAllocator::Reset`; a third is saved as an
   image. Implemented so far: committed resources, Map, descriptor heaps, all view types,
   samplers (cached by description), descriptor copies, `CheckFeatureSupport` (conservative),
   root signatures, graphics and compute PSOs, allocators, and most of the command list.
   `SetEventOnCompletion` with an event is the one method hand-written on the PE side: a
   waiter thread signals Windows events as fences reach their values. Every D3D12 struct the
   Unix side reads has its layout asserted in Rust and, with the same numbers, in C against
   mingw's headers for both x86-64 and ARM64EC.
   ✅ **DXGI and a swapchain in a real window** (`pe/d3d12/dxgi.c`, `crates/doors-d3d12-unix/
   src/swapchain.rs`, `crates/doors-d3d12/src/present.rs`). Doors' own `dxgi.dll`:
   - The factory, adapter (Apple M3, Metal's working-set budget) and outputs are hand-written
     C. Outputs answer from Win32's monitor and display-mode queries, so they report what Wine
     and the render scale present.
   - Swapchains are in Rust. The window's `CAMetalLayer` comes from Doors' build of Wine's Mac
     driver (`wine/patches/winemac-doors-metal-layer.patch` exports
     `doors_macdrv_metal_layer`, the layer a Vulkan surface would get).
   - Present draws the back buffer into the layer's drawable on the D3D12 queue's Metal queue
     with a full-screen triangle (any format, sRGB, scaling). The layer's residency set is
     attached to the queue; Metal 4's `waitForDrawable`/`signalDrawable` order it.
   - The frame-latency semaphore is released by the shared PE waiter as presents finish.
   `pe/d3d12/tests/window.c` (x86-64, under `doors run`) spins a triangle in a Win32 window
   at about 122 fps with vsync on a 120 Hz display, resizes mid-run with `ResizeBuffers`, and
   waits on the latency object each frame.
   ✅ What engines need before their first frame:
   - `D3D12SerializeRootSignature`/`…Versioned…` (1.0, 1.1, 1.2) to `ID3DBlob`s; the
     serializer round-trips DXC's blobs.
   - Heaps and placed resources (`CreateHeap`, `CreatePlacedResource`, the Device4 variants).
   - Command signatures for `ExecuteIndirect`.
   - Query heaps (`query.rs`): timestamps into Metal 4 counter heaps, resolved in the device's
     tick rate (which `GetTimestampFrequency` now reports); occlusion and binary occlusion
     through the pass's visibility-result buffer; pipeline statistics as zeros. GPU-tested.
   ✅ Pipeline state streams (`ID3D12Device2::CreatePipelineState`).
6. **Satisfactory on Doors' D3D12** (`doors config 526870 d3d12_backend=doors args=-dx12`). In
   progress. With `DOORS_D3D12_LOG=trace` logging every call, Unreal's D3D12 RHI now:
   - finds the adapter ("Apple M3", feature level 12_1, shader model 6.6, binding tier 3,
     wave ops, 64-bit atomics);
   - picks its SM6 path, with DXIL shaders that Metal Shader Converter takes;
   - creates the device, queues, heaps, placed resources, descriptors, query heaps and many
     PSOs.
   Fixes found on the way: Windows' export ordinals (Unreal delay-imports
   `D3D12GetDebugInterface` by ordinal 102), real descriptor-heap limits in `OPTIONS19`,
   texture atomics only on integer formats, `GetClockCalibration`, timestamp heaps above 4096,
   typed buffer views, and unread input-layout slots.
   ✅ Geometry shaders, emulated as Metal Shader Converter does it (VS in the object stage with
   a synthesized stage-in function, GS as the mesh stage), and layered rendering to array and
   3D render targets (`SV_RenderTargetArrayIndex`).
   ✅ `ClearUnorderedAccessViewUint/Float` (without it, Unreal's indirect-argument buffers held
   garbage and the GPU hung at frame 3).
   **Now: the main menu renders correctly**, then the GPU times out after ~500 frames
   (`MTL4CommandQueueErrorDomain` error 1, timeout), and a green glow flashes around lights.
   Ruled out: misaligned typed UAVs (none hit), ExecuteIndirect draws or dispatches alone.
   Next: run with `DOORS_D3D12_BREADCRUMBS=1` and `DOORS_D3D12_DUMP_DXIL=<dir>`; the log names
   the command that never finished and its shaders' hashes (disassemble with `dxc -dumpbin`).
   Debug switches: `DOORS_D3D12_SKIP=gs,indirect,indirect-draw,indirect-dispatch,indirect-count`.
   Metal allows only 32 counter heaps per process: breadcrumbs share 8, with one timestamp
   per encoder (one per draw split every pass and slowed the game to a crawl).
   2026-11-29: **the main menu renders correctly**: the
   green glow was uninitialized memory. Fixed along the way:
   - D3D12 zero-fills new committed resources and heaps (games rely on it): CPU-visible memory
     at creation (a later GPU fill wiped what the game uploaded), GPU-only memory before the
     next submission (fills on the device queue, which game queues wait for).
   - Null views (`Create*View` with no resource) point at zero-filled stand-ins.
   - Residency guards: freed allocations leave the residency set (which would keep them
     alive) once at least 1 s and 3 presents have passed and every queue has finished what it
     had submitted by then. The hang this once seemed to cause was the typeless-depth fault.
     Satisfactory's menu over 4 minutes: GPU memory flat at ~890 MB, against ~1.15 GB growing
     30 MB/min when nothing is freed. `DOORS_D3D12_KEEP_RESIDENT=1` keeps everything.
   - Autorelease pools: Metal returns encoders, pass descriptors and drawables autoreleased,
     and Wine's threads have no pool, so they piled up (native heap +40 MB/min). Each calling
     thread now gets a pool drained every 64 calls. Footprint growth went from ~70 MB/min to
     ~11 MB/min and flattening. `DOORS_D3D12_AUTORELEASE=0` turns the pools off;
     `DOORS_D3D12_COUNT_OBJECTS=1` logs live COM objects by kind every 30 s.
   **2026-11-29, the fix: typeless depth buffers.** Games create depth buffers typeless
   (`R16_TYPELESS`, `R32_TYPELESS`, `R24G8_TYPELESS`) with `ALLOW_DEPTH_STENCIL`; Doors made
   them colour textures (R16Float, R32Float), so a depth pass attached a colour texture as its
   depth buffer: a GPU address fault (`kIOGPUCommandBufferCallbackErrorPageFault`, found by
   unwrapping the commit error's underlying errors), after which macOS ignores the process's
   submissions ("SubmissionsIgnored") — the "timeouts", the magenta frames and the green glow.
   Now such textures get Metal depth formats, and colour views of them keep the depth format.
   Satisfactory's menu then ran with no glow, no artifacts and no crash.
   **Testing hazard found 2026-11-29:** killing a game whose GPU work is hung leaves its
   process stuck exiting (state `E`, unkillable) with the GPU at 100% until a logout or
   restart (`ioreg -r -c IOAccelerator` shows Device Utilization 100 and a rising
   recoveryCount). Every later run then shares a busy GPU and times out more: check
   utilisation before trusting a run. Copies measured 0.5 GB/s in that state.
   Unreal's startup GPU benchmark (`MainBenchmarkVS`) grows its workload until its timed
   draws (timestamp queries, verified accurate against wall time) reach a target.
   Still open: sporadic GPU timeouts (about half of 90 s runs), work that stalls without any
   slow encoder. Debug switches: `DOORS_D3D12_SKIP=gs,indirect,indirect-draw,indirect-dispatch,
   indirect-count,nullviews,zerofill,timestamps`, `DOORS_D3D12_KEEP_RESIDENT=2`,
   `DOORS_D3D12_LOG_FREES=1`; breadcrumbs also log encoders over 250 ms.
   **Gameplay start (2026-11-29).** Loading a save crashed on `FFXD3D12Backend.cpp:711`
   (`FFXD3D12Backend::UpdateSwapChain`, an `ffxConfigure` of frame generation, called from the
   plugin's custom present; found with the plugin's shipped PDBs and `lldb image lookup`). The
   cause was a test override, not Doors: `r.FidelityFX.FI.OverrideSwapChainDX12=0` in the
   user's `Engine.ini` stopped the plugin building its frame-generation swapchain, but the
   in-game Frame Generation setting still switched interpolation on at world load, and the
   plugin's QueryInterface for its own swapchain wrapper (51a371da-…) reached a plain one.
   With the override gone, FSR 3 frame generation runs on Doors' swapchain and gameplay holds.
   Every failed HRESULT a game sees is now logged (`… failed: 0x…`).
   The occasional "silent exit" after Unreal's D3D12 check was Unreal finding no adapter
   ("Failed to choose a D3D12 Adapter", then "DirectX 12 is not supported"), seen right after
   a crashed run. Metal 4 device creation for the adapter and for `D3D12CreateDevice` is now
   retried for up to ~4 s, the adapter no longer caches a failure for the life of the process,
   and failures always go to `C:\users\Public\doors-d3d12-errors.txt` in the prefix
   (`DOORS_D3D12_SKIP=device` fails the first attempt, to test that path).
   **Memory growth found (2026-11-29).** The remaining ~11 MB/min at Satisfactory's menu had
   two causes, both found with `heap` snapshots minutes apart (and `MallocStackLogging=lite`
   for allocation sites): typed buffer views kept for the life of their buffer, one per new
   offset (about 32 a second; now counted per descriptor slot and released when unnamed, see
   `typed_views.rs`), and Metal keeping a progress marker in a command buffer for every
   timestamp written into it for the object's whole life, reused or not (400 KB blocks in
   `AGX::CommandBuffer`; lists now take a fresh command buffer every 1,024 timestamps). The
   footprint now holds flat after warm-up.
   **Typed buffers off a 16-byte boundary (2026-12-03, was a known gap).** Metal needs 16-byte
   aligned texture-buffer views, D3D12 allows any element, and the converter ignores the
   descriptor's element offset. Views now start on the boundary below, the descriptor's metadata
   holds how many elements to skip, and `dxil_patch.rs` rewrites each shader's DXIL before
   conversion: it adds a raw-buffer range over the same register, reads the skip through the raw
   `GetDimensions` (which the converter takes from the metadata), adds it to every typed load,
   store and atomic, and subtracts it from the shader's own `GetDimensions`. Shaders translated
   from DXBC add the skip themselves. Horizon Zero Dawn made 735 such views in one session, and
   its models flashed in and out (GPU culling reads typed buffers); with this they no longer do.
   `dxil_patch::VERSION` is part of the shader cache key.
   **Build hologram and water (2026-11-30).** Satisfactory (UE 5.6.1) colours its build
   hologram from custom stencil (`FGHologram::SetMaterialState` writes a stencil value per
   placement state), read back through stencil SRVs as `.g`: D3D12's X24_TYPELESS_G8_UINT and
   X32_TYPELESS_G8X24_UINT views hold the stencil in green, Metal's X32_Stencil8 in red, so
   every read was 0 and the colour never showed. SRVs now get a swizzled view
   (`format::view_swizzle`), which also honours `Shader4ComponentMapping` (it was ignored).
   Draws with no render or depth target (UAV-only rasterization, here distance-field
   `ShadowObjectCullVS/PS` at 256x256, ~27,000 skipped a session) now run in a Metal pass
   with no attachments, sized by the viewports and scissors, at the pipeline's sample count
   (`ForcedSampleCount` when set); `DOORS_D3D12_SKIP=uavonly` skips them again. The water
   (Single Layer Water: `WaterRefractionCopyPS`, tile classification, `WaterTileVS` +
   `SingleLayerWaterCompositePS`) renders. With FSR 3 frame generation on, interpolated frames
   near water smear into horizontal streaks converging on the screen centre (gone with it off).
   **Shader model 5, DXBC (2026-12-03).** The converter takes only DXIL, so `dxbc.rs` translates
   vertex, pixel and compute DXBC (SM 4.0 to 5.1) to Metal source that follows the converter's
   binding rules: the same top-level argument buffer, descriptors, `[[user(texcoord0)]]` names
   and attribute numbers. Translated and converted stages mix in one pipeline. Every register
   is a `uint4` of bits. The source sits in `Converted::metallib` behind a `DOORSMSL` prefix and
   is compiled when the pipeline is made (relaxed math, which keeps NaN and infinity). It isn't
   put in the shader cache: translating is faster than a cache read. All 66 of Horizon Zero
   Dawn's DXBC shaders build (`DOORS_DXBC_DIR=<vkd3d dump> cargo test --release -p doors-d3d12
   translates_a_dump -- --ignored`), and the gallery's `--sm5` mode runs the other scenes' shaders
   as DXBC. Not done: subroutines, double precision. (Geometry, hull and domain shaders followed,
   and append/consume counters.)
   **Horizon Zero Dawn (2026-12-03)** renders its main menu on this renderer. Its depth-only
   tessellation pipelines have no pixel shader; Metal aborts on a mesh pipeline without a fragment
   function, so those get an empty one. One launch in three hung at a white window before the
   first frame, every thread waiting; cause unknown.
   **Streaming stalls (2026-12-25).** A residency commit costs about 0.1 ms for each megabyte
   it adds, whatever the size of the set: that memory is mapped for the GPU then and there.
   Horizon Zero Dawn's took 5 to 162 ms while streaming. A thread now makes each new allocation
   of 1 MB or more resident through a set of its own first, and the commit then takes
   microseconds (8 ms down to 9 µs for 128 MB).
   **Compressed render targets (2026-12-25).** Metal doesn't compress a texture that may be
   written by shaders or viewed in another format, and an uncompressed one costs up to twice the
   GPU time to draw and sample (4096x4096 RGBA8 on an M3, smooth content: 0.57 against 1.13 ms,
   and 1.24 against 2.52). Depth buffers stay compressed either way. Castable resources now ask
   for format views only if a listed format differs by more than sRGB. Typeless targets still
   do, as nothing says how they'll be viewed; `DOORS_D3D12_COMPRESS_TYPELESS=1` leaves it out,
   and logs any view that breaks.
   **Running out of memory (2026-12-26).** After an hour of Horizon Zero Dawn on a 16 GB Mac the
   game held 12 GB (7.7 GB of it graphics), macOS had 117 MB free and 5 GB swapped out, and the
   GPU sat idle for nearly half of each 168 ms frame while Metal's submission thread waited in the
   kernel. Causes, and what changed:
   - Every pipeline a game makes was kept: 26,000 here, about 1.5 GB of Metal objects. One that
     isn't bound is now let go of once 256 newer ones exist, and made again from the shader cache
     when it's bound (`spare.rs`; about 2 ms each while loading, 13 ms at most). 845 are left, and a
     fresh start takes 7.9 GB instead of 8.9. `DOORS_D3D12_SPARE_PIPELINES` is how many unbound
     ones to keep; `DOORS_D3D12_SKIP=sparepipelines` keeps them all.
   - DXGI said the adapter had as much memory as Metal recommends (11 GB of 16), dedicated and
     again shared. It now says three eighths of the Mac's memory, or all but 10 GB on larger ones,
     and none shared. Horizon's pool follows the figure (2.5 GB gave 1.3 GB less), but 6 GB and 11
     start out the same. `DOORS_D3D12_VIDEO_MEMORY` (MB) overrides it.
   - A typed buffer view kept its buffer, and the heap that was placed in, for as long as any
     descriptor slot named it. Games don't clear the slots of what they release. Views now go
     with their buffer.
   - The last batch of zero-filled allocations was held until the next one, and memory freed
     while the window was hidden waited for presents that never came.

   Whether an hour's play stays clear of swapping now hasn't been measured.
   **Targets that allow unordered access but never use it (2026-12-25).** Horizon Zero Dawn
   gives every render target `ALLOW_UNORDERED_ACCESS`, so none were compressed.
   `crates/doors-d3d12/src/targets.rs` learns which kinds of large target a game never puts in
   the UNORDERED_ACCESS state (after 1200 frames, kept per game in
   `~/Library/Caches/Doors/d3d12-targets/`) and makes those compressed from the next run. If
   one is written by a shader after all, it moves to a writable twin for that state and back.
   In Horizon this saves 11% of the GPU cycles in a frame (35.7 down to 31.6 million, two runs
   each way). `DOORS_D3D12_COMPRESS_WRITABLE=0` turns it off; `1` does it to every target.
   **Measure GPU cycles, not milliseconds, on a fanless Mac.** The M3 MacBook Air runs its GPU
   at 1338 MHz when cool and about 620 MHz during Horizon once warm, as the CPU and GPU share
   one heat budget. That halves the frame rate with no change in the work, and hid the 11%
   above in a comparison of times. Work saved on the CPU also leaves the GPU more to run on.
6. Samples (HelloTriangle, Bundles, ExecuteIndirect), then one real DX12 game against
   vkd3d-proton for frame time.

## Risks

- Metal Shader Converter coverage: some SM 6.6+ features need workarounds.
- Geometry shaders and tessellation have no direct Metal equivalent. They need mesh-shader or
  compute emulation, as every Metal D3D layer does.
- Sheer surface area: D3D12 is big. Milestones 2–5 come before any game runs.
