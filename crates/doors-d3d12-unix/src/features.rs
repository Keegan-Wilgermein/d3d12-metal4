//! `CheckFeatureSupport`: what Doors tells games the GPU can do.
//!
//! Answers are conservative. A feature reported as missing makes a game take a fallback path.
//! A feature reported as present that Doors can't do breaks the game. Zero-filled option
//! structs mean "not supported" for everything they cover, which is the safe answer for the
//! newer ones.

use doors_d3d12::format;

use crate::com::hr;

/// D3D12_RESOURCE_BINDING_TIER_3: Metal Shader Converter's descriptor tables are bindless.
const BINDING_TIER: u32 = 3;
/// D3D12_RESOURCE_HEAP_TIER_2: buffers and textures share heaps.
const HEAP_TIER: u32 = 2;
/// D3D_SHADER_MODEL_6_6, the highest Metal Shader Converter takes.
const SHADER_MODEL: u32 = 0x66;
/// D3D_FEATURE_LEVEL_12_1.
const FEATURE_LEVEL: u32 = 0xc100;

/// What depends on the GPU and the macOS it runs on.
#[derive(Debug, Clone, Copy)]
pub struct Gpu {
    pub depth_bounds: bool,
    pub sample_positions: bool,
    pub tiled: bool,
    pub rays: bool,
    pub ordered_views: bool,
}

/// The option structs answered with zeros (every capability absent), with their sizes.
const ZEROED: &[(u32, usize)] = &[
    (10, 8),  // PROTECTED_RESOURCE_SESSION_SUPPORT
    (25, 8),  // CROSS_NODE
    (30, 20), // D3D12_OPTIONS6
    (36, 4),  // D3D12_OPTIONS8
    (39, 8),  // D3D12_OPTIONS10
    (47, 4),  // D3D12_OPTIONS18
    (49, 8),  // D3D12_OPTIONS20
    (53, 16), // D3D12_OPTIONS21 (no work graphs, ExecuteIndirect tier 1.0)
    (54, 4),  // TIGHT_ALIGNMENT
];

fn put_u32(data: *mut u8, at: usize, v: u32) {
    // SAFETY: callers check `at + 4` against the caller's size first.
    unsafe { data.add(at).cast::<u32>().write_unaligned(v) };
}

fn get_u32(data: *const u8, at: usize) -> u32 {
    // SAFETY: as above.
    unsafe { data.add(at).cast::<u32>().read_unaligned() }
}

/// `CheckFeatureSupport(feature, data, size)` with the device's sample-count support.
pub fn check(feature: u32, data: u64, size: usize, gpu: Gpu, samples: impl Fn(u32) -> bool) -> u64 {
    let p = data as *mut u8;
    if p.is_null() {
        return hr::E_INVALIDARG;
    }
    let need = |n: usize| size >= n;
    let zero = |n: usize| {
        // SAFETY: `size` bytes are writable; `n <= size`.
        unsafe { std::ptr::write_bytes(p, 0, n) };
    };
    // Writes BOOLs and enums from the start of the struct, `n` bytes long.
    let answer = |n: usize, values: &[u32]| {
        if !need(n) {
            return false;
        }
        zero(n);
        for (i, v) in values.iter().enumerate() {
            put_u32(p, 4 * i, *v);
        }
        true
    };
    match feature {
        // D3D12_OPTIONS2: depth bounds, sample positions tier (1: one pattern for all pixels)
        18 if answer(8, &[u32::from(gpu.depth_bounds), u32::from(gpu.sample_positions)]) => {}
        // SHADER_CACHE: SINGLE_PSO, LIBRARY, AUTOMATIC_INPROC_CACHE, AUTOMATIC_DISK_CACHE,
        // SHADER_SESSION_DELETE
        19 if answer(4, &[0x1 | 0x2 | 0x4 | 0x8 | 0x40]) => {}
        // D3D12_OPTIONS3: copy queue timestamps, not reported; casting fully typed formats;
        // WriteBufferImmediate in direct, compute and copy lists; view instancing: tier 1, a draw
        // for each view; barycentrics
        21 if answer(20, &[0, 1, 0x1 | 0x4 | 0x8, 1, 1]) => {}
        // EXISTING_HEAPS
        22 if answer(4, &[1]) => {}
        // D3D12_OPTIONS4: no 64 KB aligned MSAA, no sharing, native 16-bit shader types
        23 if answer(12, &[0, 0, 1]) => {}
        // D3D12_OPTIONS5: SRV-only tiled 3D no, render passes tier 2, ray tracing tier 1.1
        27 if answer(12, &[0, 2, if gpu.rays { 11 } else { 0 }]) => {}
        // D3D12_OPTIONS7: mesh shaders tier 1, no sampler feedback
        32 if answer(8, &[10, 0]) => {}
        // D3D12_OPTIONS12: MSPrimitivesPipelineStatisticIncludesCulledPrimitives unknown,
        // enhanced barriers, relaxed format casting
        41 if answer(12, &[0, 1, 1]) => {}
        // D3D12_OPTIONS13: copies at any pitch no (Metal wants whole texels), vertex elements at
        // any alignment no, flipped viewports: Y yes, Z no; copies between 1D, 2D and 3D; alpha
        // blend factor
        42 if answer(24, &[0, 0, 1, 0, 1, 1]) => {}
        // D3D12_OPTIONS14: independent front and back stencil reference and masks
        43 if answer(12, &[0, 0, 1]) => {}
        // D3D12_OPTIONS15: triangle fans no, dynamic strip cut value yes
        44 if answer(8, &[0, 1]) => {}
        // D3D12_OPTIONS16: dynamic depth bias, GPU upload heaps (all memory is both)
        45 if answer(8, &[1, 1]) => {}
        // D3D12_OPTIONS17: samplers of unnormalized coordinates, no manual write tracking
        46 if answer(8, &[1, 0]) => {}
        46 | 18 | 19 | 21 | 22 | 23 | 27 | 32 | 41 | 42 | 43 | 44 | 45 => return hr::E_INVALIDARG,
        0 => {
            // D3D12_OPTIONS
            if !need(60) {
                return hr::E_INVALIDARG;
            }
            zero(60);
            put_u32(p, 4, 1); // OutputMergerLogicOp
            put_u32(p, 32, 1); // ConservativeRasterizationTier
            put_u32(p, 12, if gpu.tiled { 2 } else { 0 }); // TiledResourcesTier
            put_u32(p, 16, BINDING_TIER);
            put_u32(p, 20, 1); // PSSpecifiedStencilRefSupported
            put_u32(p, 24, 1); // TypedUAVLoadAdditionalFormats
            put_u32(p, 28, u32::from(gpu.ordered_views)); // ROVsSupported
            put_u32(p, 36, 40); // MaxGPUVirtualAddressBitsPerResource
            // VPAndRTArrayIndexFromAnyShaderFeedingRasterizer: Metal's vertex shaders can pick the
            // layer and viewport, so engines needn't fall back to geometry shaders for it.
            put_u32(p, 52, 1);
            put_u32(p, 56, HEAP_TIER);
        }
        1 | 16 => {
            // ARCHITECTURE(1): node, tile-based, UMA, cache-coherent UMA (+ isolated MMU)
            let n = if feature == 1 { 16 } else { 20 };
            if !need(n) {
                return hr::E_INVALIDARG;
            }
            put_u32(p, 4, 1);
            put_u32(p, 8, 1);
            put_u32(p, 12, 1);
            if feature == 16 {
                put_u32(p, 16, 1);
            }
        }
        2 => {
            // FEATURE_LEVELS: the highest requested level that's supported.
            if !need(24) {
                return hr::E_INVALIDARG;
            }
            let count = get_u32(p, 0) as usize;
            // SAFETY: a pointer at offset 8 to `count` D3D_FEATURE_LEVELs.
            let levels = unsafe { p.add(8).cast::<*const u32>().read_unaligned() };
            let mut best = 0;
            for i in 0..count {
                // SAFETY: as above.
                let l = unsafe { *levels.add(i) };
                if l <= FEATURE_LEVEL && l > best {
                    best = l;
                }
            }
            put_u32(p, 16, best);
        }
        3 => {
            // FORMAT_SUPPORT: what each format can be used for.
            if !need(12) {
                return hr::E_INVALIDARG;
            }
            let fmt = get_u32(p, 0);
            let (mut one, mut two) = format::support(fmt).unwrap_or_default();
            if doors_d3d12::graphics::vertex_format(fmt).is_some() {
                one |= format::support::BUFFER | format::support::IA_VERTEX_BUFFER;
            }
            if doors_d3d12::logic::limits(fmt).is_some() {
                two |= format::support::OUTPUT_MERGER_LOGIC_OP;
            }
            put_u32(p, 4, one);
            put_u32(p, 8, two);
            if one == 0 {
                return hr::E_FAIL;
            }
        }
        4 => {
            // MULTISAMPLE_QUALITY_LEVELS
            if !need(16) {
                return hr::E_INVALIDARG;
            }
            // UNKNOWN asks about the sample count alone (a pass with no targets).
            let (fmt, count) = (get_u32(p, 0), get_u32(p, 4));
            let msaa = fmt == 0 || format::support(fmt).is_some_and(|(s, _)| s & format::support::MULTISAMPLE_RENDERTARGET != 0);
            put_u32(p, 12, u32::from((count == 1 || msaa) && samples(count)));
        }
        5 => {
            // FORMAT_INFO: depth-stencil formats have two planes.
            if !need(5) {
                return hr::E_INVALIDARG;
            }
            let planes = matches!(get_u32(p, 0), 19 | 20 | 44 | 45) as u8 + 1;
            // SAFETY: byte 4 is in range.
            unsafe { *p.add(4) = planes };
        }
        6 => {
            // GPU_VIRTUAL_ADDRESS_SUPPORT
            if !need(8) {
                return hr::E_INVALIDARG;
            }
            put_u32(p, 0, 40);
            put_u32(p, 4, 40);
        }
        7 => {
            // SHADER_MODEL: the requested model, capped.
            if !need(4) {
                return hr::E_INVALIDARG;
            }
            let want = get_u32(p, 0);
            put_u32(p, 0, want.min(SHADER_MODEL));
        }
        8 => {
            // D3D12_OPTIONS1: wave ops with 32 lanes (Apple's SIMD width).
            if !need(24) {
                return hr::E_INVALIDARG;
            }
            zero(24);
            put_u32(p, 0, 1);
            put_u32(p, 4, 32);
            put_u32(p, 8, 32);
            put_u32(p, 12, 32 * 1024);
            put_u32(p, 16, 1);
            put_u32(p, 20, 1);
        }
        12 => {
            // ROOT_SIGNATURE: up to 1.2.
            if !need(4) {
                return hr::E_INVALIDARG;
            }
            let want = get_u32(p, 0);
            put_u32(p, 0, want.min(3));
        }
        37 => {
            // D3D12_OPTIONS9: 64-bit atomics on typed resources (Apple GPUs from M2 have them in
            // device memory). Not in group-shared memory: Metal has no 64-bit threadgroup atomics,
            // and Metal Shader Converter's output for them crashes Metal's compiler (gallery
            // scene "64-bit groupshared atomics"). No mesh-shader extras, no wave matrices.
            if !need(24) {
                return hr::E_INVALIDARG;
            }
            zero(24);
            put_u32(p, 8, 1);
        }
        40 => {
            // D3D12_OPTIONS11: 64-bit atomics on descriptor-heap resources.
            if !need(4) {
                return hr::E_INVALIDARG;
            }
            put_u32(p, 0, 1);
        }
        48 => {
            // D3D12_OPTIONS19: capability flags off, but real descriptor heap limits (engines
            // size their bindless heaps from these, and zero breaks them).
            if !need(40) {
                return hr::E_INVALIDARG;
            }
            zero(40);
            put_u32(p, 4, 1); // SupportedSampleCountsWithNoOutputs: 1x
            put_u32(p, 24, 2048); // MaxSamplerDescriptorHeapSize
            put_u32(p, 28, 2048); // MaxSamplerDescriptorHeapSizeWithStaticSamplers
            put_u32(p, 32, 1_000_000); // MaxViewDescriptorHeapSize (tier 3)
        }
        20 => {
            // COMMAND_QUEUE_PRIORITY: normal and high, not global realtime.
            if !need(12) {
                return hr::E_INVALIDARG;
            }
            put_u32(p, 8, u32::from(get_u32(p, 4) <= 100));
        }
        f => match ZEROED.iter().find(|(id, _)| *id == f) {
            Some(&(_, n)) => {
                if !need(n) {
                    return hr::E_INVALIDARG;
                }
                zero(n);
            }
            None => {
                doors_d3d12::unsupported!("CheckFeatureSupport({f})");
                return hr::E_INVALIDARG;
            }
        },
    }
    doors_d3d12::trace!("CheckFeatureSupport({feature})");
    hr::S_OK
}
