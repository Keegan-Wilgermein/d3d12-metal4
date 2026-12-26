# D3D12 gallery

`doors_gallery.exe` (source in `pe/gallery/`) is a Windows program with one scene per Direct3D 12
rendering technique. Each scene draws something it can predict and checks the pixels (or
buffers) the GPU produced, so it runs as an automated test as well as something to look at.

- **On screen:** the **D3D12 Gallery** button in Doors.app's toolbar, or `doors gallery`. All
  scenes appear as tiles with a coloured border: green passed, red failed, magenta couldn't be
  set up, grey means the device reports the feature missing. Click a tile for a large view with
  what it tests and the result. Esc or a click goes back; Left/Right step through the scenes;
  Space pauses the animation; R re-runs the checks.
- **As a test:** `doors gallery --check` runs every check with no window. It prints one line per
  scene, writes `results.txt` beside the program, and exits with the number of failures.
  `--only "name,name"` limits the run (pass it through `doors run`), and `--scene NAME` opens
  on one scene.
- **As shader model 5:** `--sm5` compiles every vertex, pixel and compute shader it can to DXBC
  with `d3dcompiler_47` in place of DXC (the rest stay DXIL and are listed). The arm64 program
  uses Wine's compiler. To use Microsoft's, build `pe/gallery` for x86_64 and put a
  `d3dcompiler_47.dll` beside it. 2026-12-03, Microsoft's compiler: 117 shaders as DXBC, 34 ok,
  0 failed; 3 errors (DXBC geometry and tessellation, stream output).
- **Build:** `scripts/build-d3d12-pe.sh --install` also builds and installs the gallery (into
  `<doors home>/d3d12/gallery`, beside Doors' D3D12 DLLs and DXC). It is an arm64 program that
  compiles its shaders at startup with DXC. `DOORS_GALLERY_DUMP=<windows dir>` saves every
  compiled shader.

Scenes are set up and checked one at a time. A shader that crashes Metal's compiler then only
spoils the scenes after it, and those show up as failed.

## Scenes

Status on an M3, 2026-12-26, the whole gallery: 71 ok, 0 failed, 0 errors, 3 unsupported.

### Basics

| Scene | What it tests | Status |
|---|---|---|
| clear | `ClearRenderTargetView` of the whole target, then two rectangles (one moving) | ok |
| vertex formats | Two vertex buffers: positions (R32G32_FLOAT) in slot 0; colour (R8G8B8A8_UNORM) and tint (R10G10B10A2_UNORM) interleaved in slot 1 | ok |
| indexed + instanced | `DrawIndexedInstanced` with 16-bit indices, then 32-bit with StartIndexLocation 6, BaseVertexLocation 4, StartInstanceLocation 2; per-instance data from a second buffer | ok |
| topologies | Triangle strip with a strip cut (0xFFFF), a line list along one pixel row, a one-pixel point list | ok |
| depth | LESS test with writes, drawn back-to-front and front-to-back; a quad in front of the near plane with DepthClipEnable off (clamped) | ok |
| stencil | REPLACE with colour writes off; INCR_SAT only on back faces (separate front/back ops); EQUAL and NOT_EQUAL with stencil refs 1 and 2 | ok |
| stencil SRV | Stencil 1-4 per quadrant read through an X32_TYPELESS_G8X24_UINT SRV (plane 1) as `.g`, as Unreal reads custom stencil | ok |
| depth SRV | Depths 0.25/0.5/0.75/1.0 read through an R32_FLOAT_X8X24_TYPELESS SRV (plane 0) | ok |
| viewports | Four viewports and scissors in one draw; the vertex shader picks the viewport with SV_ViewportArrayIndex | ok |
| system values | SV_PrimitiveID across a strip; SV_IsFrontFace on clockwise and counter-clockwise quads | ok |
| discard + clip | `discard` cutting a checkerboard; SV_ClipDistance clipping half a quad | ok |

### Output merger

| Scene | What it tests | Status |
|---|---|---|
| blend | Alpha, additive, MIN, MAX, REV_SUBTRACT, blend factor, red-only write mask, separate alpha blend | ok |
| dual-source blend | SV_Target0 + destination × SV_Target1 (DestBlend SRC1_COLOR) | ok (was an error: the converter now enables dual-source output for such pipelines) |
| multiple render targets | One draw into RGBA8, RGBA16F, R32F and RG8 targets, each shown | ok |
| MSAA resolve | 4x MSAA draw, ResolveSubresource, partly covered edge pixels | ok |
| alpha to coverage | Alpha 0.5 into 4x MSAA with AlphaToCoverageEnable: about 50% grey after the resolve | ok (was ignored) |
| logic ops | XOR on an R8G8B8A8_UINT target | ok |
| every logic op | All sixteen, on several formats | ok |
| rasterizer-ordered views | Overlapping draws that read and write one UAV in order | ok |
| stencil reference from the shader | SV_StencilRef, a value a pixel, written with REPLACE | ok |
| render passes | `BeginRenderPass` with its load and store operations and resolves | ok |
| conservative raster | A sub-pixel quad missing every pixel centre must still shade its pixel | ok |
| conservative triangles | Slivers, clipping and attributes, with and without a geometry shader | ok |

### Resources

| Scene | What it tests | Status |
|---|---|---|
| texture formats | 16 formats sampled: RGBA8, sRGB, BGRA8, RGB10A2, R11G11B10F, RGBA16F, RGBA32F, R16, R8, RG8, B5G6R5, BC1, BC3, BC4, BC5, BC7 | ok |
| samplers | WRAP, MIRROR, CLAMP, BORDER (white border), LINEAR, sampler MinLOD; a static sampler; SampleCmp on R32_FLOAT | ok. Arbitrary border colours can't be: Metal has transparent black, opaque black and opaque white only; others snap to the nearest and are logged |
| min/max filters, min/max sampling | MINIMUM and MAXIMUM sampler filters: heap and static samplers, every way to sample, arrays and 3D textures | ok (in the shader before the M5; not yet run on an M5) |
| samplers in texels | `CreateSampler2` with unnormalized coordinates | ok |
| UAV counters | Append and consume, `IncrementCounter`, views without a counter | ok |
| tiled resources | Mapping, remapping and copying tiles; reads of unmapped ones | ok |
| UAV barriers in a pass | Draws in one pass whose pixel shaders read what the last draw's wrote elsewhere | ok (every pixel was wrong: the pass now ends at such a barrier) |
| freed memory | Heaps whose placed buffers and textures were read through views, released with the descriptors left as they are: `CurrentUsage` goes back down, in a hidden window too. `DOORS_D3D12_SPARE_PIPELINES=0` runs the whole gallery with every pipeline made again when it's bound | ok |
| targets shaders write to | Targets that allow unordered access, compressed until first written that way, through every kind of barrier and copy (`DOORS_D3D12_COMPRESS_WRITABLE=1` forces it on all) | ok |
| enhanced barriers | `Barrier()` with global, buffer and texture barriers | ok |
| mapped status | `CheckAccessFullyMapped` | ok |
| device methods | The newer interfaces of the device, its resources and queues | ok |
| texture types | 2D array, cube, 3D, mip by SampleLevel, SRV ResourceMinLODClamp, array SRV from slice 1, 1D texture, SRV MostDetailedMip | ok (MinLOD clamp and 1D textures were wrong) |
| copies | Buffer to texture region, texture box copies, CopyBufferRegion then a footprint at an offset, CopyResource | ok |
| root arguments | Root constants, root CBV, root SRV, root UAV, a descriptor table of CBV + SRV | ok |
| bindless | SM 6.6 `ResourceDescriptorHeap[]` and an unbounded range with NonUniformResourceIndex | ok |
| aliasing | Two placed render targets at one heap offset with aliasing barriers | ok |
| bundles | A bundle executed twice, inheriting different root constants | ok (`ExecuteBundle` was missing) |

### Shaders

| Scene | What it tests | Status |
|---|---|---|
| geometry shader | Points expanded to quads; SV_RenderTargetArrayIndex into a 2-slice array | ok |
| tessellation | Hull + domain shaders (quad domain, factor 6) colouring by SV_DomainLocation, probing the outer ring, over a depth-only pass with no pixel shader | ok (emulated with mesh shaders; patches lost their outer ring until Doors bound the converter's tessellator lookup tables) |
| shader model 5 | About 130 operations in one compute shader, compiled as cs_5_1 (DXBC) and cs_6_0 (DXIL), must give the same numbers; a square per result | ok (Wine's compiler lacks a few functions, which are then left out) |
| stream output | VS output captured to a stream-output buffer, with the filled-size counter | ok |
| stream output of vertex shaders, of geometry shaders | Topologies, instances, several buffers and streams, overflow | ok |
| 16-bit shader math, 16-bit types in memory | float16_t, int16_t, uint16_t arithmetic and buffers (SM 6.2, `-enable-16bit-types`) | ok |
| barycentrics | SV_Barycentrics and `GetAttributeAtVertex` | ok |
| sample positions in shaders | `GetSamplePosition`, `GetRenderTargetSamplePosition` | ok |
| shader model 5 geometry, shader model 5 tessellation | The same shaders as DXBC and DXIL must draw the same picture | ok |
| pipeline libraries | Storing, loading and serializing pipelines | ok |

### Compute

| Scene | What it tests | Status |
|---|---|---|
| compute | Dispatch writing a UAV texture; InterlockedAdd; groupshared sums per group | ok |
| UAV-only draws | Draws with no render or depth target, counting pixels in an R32_UINT UAV (Unreal's distance-field shadow culling) | ok |
| typed UAV loads | Read-modify-write of RG16F, R11G11B10F and RGBA8 UAVs after ClearUnorderedAccessViewFloat | ok |
| ExecuteIndirect | Root constants + draws with a GPU count buffer; an indirect dispatch | ok |
| ExecuteIndirect of buffers | Commands that change vertex and index buffers; draws through geometry shaders and tessellation | ok |
| mip generation | Compute-built mip chain, one dispatch per mip, with per-mip UAVs/SRVs and subresource barriers | ok |
| wave intrinsics | WaveGetLaneCount, WaveActiveSum, WavePrefixSum, WaveReadLaneFirst, WaveActiveBallot, QuadReadAcrossX, WaveIsFirstLane, WaveGetLaneIndex checked on the CPU | ok |
| async queues | Compute and copy queues feeding the direct queue through fences and queue waits | ok |
| queries + predication | Occlusion and binary occlusion queries, ResolveQueryData, SetPredication, timestamps | ok (`SetPredication` was missing) |
| pipeline statistics | Vertices, primitives and invocations | ok |

### Advanced

| Scene | What it tests | Status |
|---|---|---|
| mesh shaders, amplification shaders | DispatchMesh of two groups, pipeline built from a pipeline state stream; payloads | ok |
| view instancing | SV_ViewID, viewport and array offsets, masks; vertex, geometry and mesh shaders, indexed and indirect draws | ok |
| variable-rate shading | RSSetShadingRate(2x2) cutting pixel shader invocations | unsupported (tier 0) |
| inline ray tracing, ray tracing pipelines | `RayQuery`; `DispatchRays` with hit groups, any-hit, intersection and callable shaders | ok |
| 64-bit atomics | InterlockedMax on uint64 in a structured buffer and an R32G32_UINT texture (SM 6.6) | ok |
| 64-bit groupshared atomics | InterlockedMax on a groupshared uint64 | unsupported: Metal has no 64-bit threadgroup atomics, and the converter's output for them crashed Metal's compiler; Doors no longer reports the feature |

## Gaps found, and what became of them

1. **64-bit groupshared atomics crashed Metal's compiler** while Doors advertised them: no
   longer advertised (typed and buffer 64-bit atomics work).
2. **SetPredication**: implemented (predicated work runs as one-command indirect work whose
   counts the GPU zeroes from the predicate).
3. **Bundles**: implemented (recorded calls replayed into the executing list).
4. **Hull/domain shaders**: implemented through the converter's mesh-shader emulation. The
   tessellator reads Apple's lookup tables at argument index 7, which the app must supply
   (`IRRuntimeLoadTessellatorTables`); without them patches lose their outer ring of
   triangles. (An earlier note here blamed the converter: a test harness of mine had left the
   tables out too.)
5. **ResourceMinLODClamp** and **1D textures**: fixed.
6. **Alpha-to-coverage**: fixed.
7. **Dual-source blending**: fixed.
8. **Custom border colours**: a Metal limit; snapped and logged.
9. **Stream output**: implemented.

Along the way: ExecuteIndirect with a count buffer (or a predicate) and no per-command root
arguments drew with the previous draw's root arguments; fixed.

Not reported at all: variable-rate shading, sampler feedback, 64-bit groupshared atomics.
