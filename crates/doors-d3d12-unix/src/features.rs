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

/// The option structs answered with zeros (every capability absent), with their sizes.
const ZEROED: &[(u32, usize)] = &[
    (10, 4),  // PROTECTED_RESOURCE_SESSION_SUPPORT
    (18, 8),  // D3D12_OPTIONS2
    (19, 4),  // SHADER_CACHE
    (21, 20), // D3D12_OPTIONS3
    (22, 4),  // EXISTING_HEAPS
    (23, 12), // D3D12_OPTIONS4
    (25, 8),  // CROSS_NODE
    (27, 12), // D3D12_OPTIONS5 (no ray tracing, no render passes tier)
    (30, 20), // D3D12_OPTIONS6
    (32, 8),  // D3D12_OPTIONS7 (no mesh shaders, no sampler feedback)
    (36, 4),  // D3D12_OPTIONS8
    (39, 8),  // D3D12_OPTIONS10
    (41, 12), // D3D12_OPTIONS12 (no enhanced barriers)
    (42, 16), // D3D12_OPTIONS13
    (43, 12), // D3D12_OPTIONS14
    (44, 8),  // D3D12_OPTIONS15
    (45, 8),  // D3D12_OPTIONS16
    (46, 12), // D3D12_OPTIONS17
    (47, 4),  // D3D12_OPTIONS18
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
pub fn check(feature: u32, data: u64, size: usize, samples: impl Fn(u32) -> bool) -> u64 {
    let p = data as *mut u8;
    if p.is_null() {
        return hr::E_INVALIDARG;
    }
    let need = |n: usize| size >= n;
    let zero = |n: usize| {
        // SAFETY: `size` bytes are writable; `n <= size`.
        unsafe { std::ptr::write_bytes(p, 0, n) };
    };
    match feature {
        0 => {
            // D3D12_OPTIONS
            if !need(60) {
                return hr::E_INVALIDARG;
            }
            zero(60);
            put_u32(p, 16, BINDING_TIER);
            put_u32(p, 24, 1); // TypedUAVLoadAdditionalFormats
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
            // FORMAT_SUPPORT: broad support for every format Metal has.
            if !need(12) {
                return hr::E_INVALIDARG;
            }
            let fmt = get_u32(p, 0);
            if format::translate(fmt).is_none() {
                put_u32(p, 4, 0);
                put_u32(p, 8, 0);
                return hr::E_FAIL;
            }
            put_u32(p, 4, 0x7fff_ffff);
            put_u32(p, 8, 0x0000_7fff);
        }
        4 => {
            // MULTISAMPLE_QUALITY_LEVELS
            if !need(16) {
                return hr::E_INVALIDARG;
            }
            put_u32(p, 12, u32::from(samples(get_u32(p, 4))));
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
            // ROOT_SIGNATURE: up to 1.1.
            if !need(4) {
                return hr::E_INVALIDARG;
            }
            let want = get_u32(p, 0);
            put_u32(p, 0, want.min(2));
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
