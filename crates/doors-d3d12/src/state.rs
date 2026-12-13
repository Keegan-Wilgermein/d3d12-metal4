//! D3D12 pipeline-state enums (by numeric value) to Metal, and D3D12 heap types to Metal storage.
//!
//! Done once, when a pipeline state object or sampler is created; nothing here runs per draw.

/// Where a D3D12 heap's memory lives on Apple silicon.
///
/// Apple GPUs share memory with the CPU, so UPLOAD and READBACK heaps are plain shared memory
/// the GPU reads and writes directly: the staging copies a discrete GPU needs (and that D3D12
/// games issue for it) can be skipped wherever the destination is only read afterwards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Storage {
    /// GPU-only (`MTLStorageModePrivate`): render targets, DEFAULT-heap textures; enables
    /// lossless framebuffer compression.
    Private,
    /// CPU-visible, write-combined (`Shared` + `WriteCombined`): UPLOAD, GPU_UPLOAD. Fast
    /// streaming CPU writes, GPU reads at full speed.
    SharedWriteCombined,
    /// CPU-visible, cached (`Shared`): READBACK, so CPU reads stay fast.
    Shared,
}

/// `D3D12_HEAP_TYPE`: 1 DEFAULT, 2 UPLOAD, 3 READBACK, 4 CUSTOM, 5 GPU_UPLOAD.
pub const fn heap_storage(heap_type: u32) -> Option<Storage> {
    match heap_type {
        1 => Some(Storage::Private),
        2 | 5 => Some(Storage::SharedWriteCombined),
        3 => Some(Storage::Shared),
        4 => Some(Storage::Shared), // CUSTOM: CPU-visible unless its page property says otherwise
        _ => None,
    }
}

macro_rules! table {
    ($(#[$m:meta])* $name:ident -> $metal:ident { $($d3d:literal => $variant:ident),+ $(,)? }) => {
        $(#[$m])*
        #[cfg(target_os = "macos")]
        pub fn $name(value: u32) -> Option<objc2_metal::$metal> {
            match value {
                $($d3d => Some(objc2_metal::$metal::$variant),)+
                _ => None,
            }
        }
    };
}

table! {
    /// `D3D12_COMPARISON_FUNC`; 0 (NONE: comparison disabled) behaves as ALWAYS.
    compare -> MTLCompareFunction {
        0 => Always, 1 => Never, 2 => Less, 3 => Equal, 4 => LessEqual,
        5 => Greater, 6 => NotEqual, 7 => GreaterEqual, 8 => Always,
    }
}

table! {
    /// `D3D12_BLEND`.
    blend_factor -> MTLBlendFactor {
        1 => Zero, 2 => One, 3 => SourceColor, 4 => OneMinusSourceColor,
        5 => SourceAlpha, 6 => OneMinusSourceAlpha, 7 => DestinationAlpha, 8 => OneMinusDestinationAlpha,
        9 => DestinationColor, 10 => OneMinusDestinationColor, 11 => SourceAlphaSaturated,
        14 => BlendColor, 15 => OneMinusBlendColor, 16 => Source1Color, 17 => OneMinusSource1Color,
        18 => Source1Alpha, 19 => OneMinusSource1Alpha, 20 => BlendAlpha, 21 => OneMinusBlendAlpha,
    }
}

table! {
    /// `D3D12_BLEND_OP`.
    blend_op -> MTLBlendOperation {
        1 => Add, 2 => Subtract, 3 => ReverseSubtract, 4 => Min, 5 => Max,
    }
}

table! {
    /// `D3D12_CULL_MODE`.
    cull -> MTLCullMode { 1 => None, 2 => Front, 3 => Back }
}

table! {
    /// `D3D12_FILL_MODE`.
    fill -> MTLTriangleFillMode { 2 => Lines, 3 => Fill }
}

table! {
    /// `D3D_PRIMITIVE_TOPOLOGY` (list and strip forms; adjacency and patch lists need emulation).
    topology -> MTLPrimitiveType {
        1 => Point, 2 => Line, 3 => LineStrip, 4 => Triangle, 5 => TriangleStrip,
    }
}

table! {
    /// `D3D12_TEXTURE_ADDRESS_MODE`.
    address -> MTLSamplerAddressMode {
        1 => Repeat, 2 => MirrorRepeat, 3 => ClampToEdge, 4 => ClampToBorderColor, 5 => MirrorClampToEdge,
    }
}

table! {
    /// `D3D12_STENCIL_OP`.
    stencil_op -> MTLStencilOperation {
        1 => Keep, 2 => Zero, 3 => Replace, 4 => IncrementClamp,
        5 => DecrementClamp, 6 => Invert, 7 => IncrementWrap, 8 => DecrementWrap,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heaps_use_unified_memory() {
        assert_eq!(heap_storage(1), Some(Storage::Private));
        assert_eq!(heap_storage(2), Some(Storage::SharedWriteCombined));
        assert_eq!(heap_storage(3), Some(Storage::Shared));
        assert_eq!(heap_storage(5), Some(Storage::SharedWriteCombined));
        assert_eq!(heap_storage(0), None);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn state_tables() {
        use objc2_metal::*;
        assert_eq!(compare(4), Some(MTLCompareFunction::LessEqual));
        assert_eq!(compare(0), Some(MTLCompareFunction::Always));
        assert_eq!(blend_factor(6), Some(MTLBlendFactor::OneMinusSourceAlpha));
        assert_eq!(blend_factor(12), None, "12/13 are unused in D3D12_BLEND");
        assert_eq!(blend_op(3), Some(MTLBlendOperation::ReverseSubtract));
        assert_eq!(cull(3), Some(MTLCullMode::Back));
        assert_eq!(fill(2), Some(MTLTriangleFillMode::Lines));
        assert_eq!(topology(4), Some(MTLPrimitiveType::Triangle));
        assert_eq!(topology(12), None, "adjacency needs emulation");
        assert_eq!(address(4), Some(MTLSamplerAddressMode::ClampToBorderColor));
        assert_eq!(stencil_op(7), Some(MTLStencilOperation::IncrementWrap));
    }
}
