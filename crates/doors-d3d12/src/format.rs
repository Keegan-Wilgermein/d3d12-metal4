//! `DXGI_FORMAT` (by its numeric value) to Metal pixel formats.
//!
//! Every format a D3D12 game commonly creates maps to a native Apple-GPU format, BC (DXT)
//! compressed textures included, so textures are uploaded as-is with no CPU conversion.
//! The one substitution is 24-bit depth, which Apple GPUs don't have.

/// A Metal pixel format, by name, so this table also builds and tests off macOS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mtl {
    R8Unorm, R8Snorm, R8Uint, R8Sint, A8Unorm,
    R16Unorm, R16Snorm, R16Uint, R16Sint, R16Float,
    RG8Unorm, RG8Snorm, RG8Uint, RG8Sint,
    B5G6R5Unorm, BGR5A1Unorm, ABGR4Unorm,
    R32Uint, R32Sint, R32Float,
    RG16Unorm, RG16Snorm, RG16Uint, RG16Sint, RG16Float,
    RGBA8Unorm, RGBA8UnormSrgb, RGBA8Snorm, RGBA8Uint, RGBA8Sint,
    BGRA8Unorm, BGRA8UnormSrgb,
    RGB10A2Unorm, RGB10A2Uint, RG11B10Float, RGB9E5Float,
    RG32Uint, RG32Sint, RG32Float,
    RGBA16Unorm, RGBA16Snorm, RGBA16Uint, RGBA16Sint, RGBA16Float,
    RGBA32Uint, RGBA32Sint, RGBA32Float,
    BC1, BC1Srgb, BC2, BC2Srgb, BC3, BC3Srgb, BC4Unorm, BC4Snorm, BC5Unorm, BC5Snorm,
    BC6HUfloat, BC6HSfloat, BC7, BC7Srgb,
    Depth16Unorm, Depth32Float, Depth32FloatStencil8, X32Stencil8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FormatInfo {
    pub metal: Mtl,
    /// A `_TYPELESS` format: the texture must allow pixel-format views (`MTLTextureUsagePixelFormatView`)
    /// so typed views can reinterpret it.
    pub typeless: bool,
    /// Stored in a different format than the game asked for; the reason is noted.
    pub substituted: Option<&'static str>,
}

const fn f(metal: Mtl) -> Option<FormatInfo> {
    Some(FormatInfo { metal, typeless: false, substituted: None })
}

const fn typeless(metal: Mtl) -> Option<FormatInfo> {
    Some(FormatInfo { metal, typeless: true, substituted: None })
}

const NO_D24: &str = "Apple GPUs have no 24-bit depth; stored as 32-bit float depth";

/// Maps a `DXGI_FORMAT` value. `None` for formats with no Metal equivalent (unknown, R1, packed
/// 4:2:2 video formats); callers reject those at resource creation, as a D3D12 driver would.
pub const fn translate(dxgi: u32) -> Option<FormatInfo> {
    use Mtl::*;
    match dxgi {
        1 => typeless(RGBA32Float),
        2 => f(RGBA32Float),
        3 => f(RGBA32Uint),
        4 => f(RGBA32Sint),
        9 => typeless(RGBA16Float),
        10 => f(RGBA16Float),
        11 => f(RGBA16Unorm),
        12 => f(RGBA16Uint),
        13 => f(RGBA16Snorm),
        14 => f(RGBA16Sint),
        15 => typeless(RG32Float),
        16 => f(RG32Float),
        17 => f(RG32Uint),
        18 => f(RG32Sint),
        19 => typeless(Depth32FloatStencil8),
        20 => f(Depth32FloatStencil8),
        21 => typeless(Depth32FloatStencil8), // depth-plane view
        22 => typeless(X32Stencil8),          // stencil-plane view
        23 => typeless(RGB10A2Unorm),
        24 => f(RGB10A2Unorm),
        25 => f(RGB10A2Uint),
        26 => f(RG11B10Float),
        27 => typeless(RGBA8Unorm),
        28 => f(RGBA8Unorm),
        29 => f(RGBA8UnormSrgb),
        30 => f(RGBA8Uint),
        31 => f(RGBA8Snorm),
        32 => f(RGBA8Sint),
        33 => typeless(RG16Float),
        34 => f(RG16Float),
        35 => f(RG16Unorm),
        36 => f(RG16Uint),
        37 => f(RG16Snorm),
        38 => f(RG16Sint),
        39 => typeless(R32Float),
        40 => f(Depth32Float),
        41 => f(R32Float),
        42 => f(R32Uint),
        43 => f(R32Sint),
        44..=47 => Some(FormatInfo {
            metal: match dxgi {
                47 => X32Stencil8,
                _ => Depth32FloatStencil8,
            },
            typeless: dxgi != 45,
            substituted: Some(NO_D24),
        }),
        48 => typeless(RG8Unorm),
        49 => f(RG8Unorm),
        50 => f(RG8Uint),
        51 => f(RG8Snorm),
        52 => f(RG8Sint),
        53 => typeless(R16Float),
        54 => f(R16Float),
        55 => f(Depth16Unorm),
        56 => f(R16Unorm),
        57 => f(R16Uint),
        58 => f(R16Snorm),
        59 => f(R16Sint),
        60 => typeless(R8Unorm),
        61 => f(R8Unorm),
        62 => f(R8Uint),
        63 => f(R8Snorm),
        64 => f(R8Sint),
        65 => f(A8Unorm),
        67 => f(RGB9E5Float),
        70 => typeless(BC1),
        71 => f(BC1),
        72 => f(BC1Srgb),
        73 => typeless(BC2),
        74 => f(BC2),
        75 => f(BC2Srgb),
        76 => typeless(BC3),
        77 => f(BC3),
        78 => f(BC3Srgb),
        79 => typeless(BC4Unorm),
        80 => f(BC4Unorm),
        81 => f(BC4Snorm),
        82 => typeless(BC5Unorm),
        83 => f(BC5Unorm),
        84 => f(BC5Snorm),
        85 => f(B5G6R5Unorm),
        86 => f(BGR5A1Unorm),
        87 => f(BGRA8Unorm),
        88 => f(BGRA8Unorm), // X8: alpha ignored by the view's swizzle
        90 => typeless(BGRA8Unorm),
        91 => f(BGRA8UnormSrgb),
        92 => typeless(BGRA8Unorm),
        93 => f(BGRA8UnormSrgb),
        94 => typeless(BC6HUfloat),
        95 => f(BC6HUfloat),
        96 => f(BC6HSfloat),
        97 => typeless(BC7),
        98 => f(BC7),
        99 => f(BC7Srgb),
        115 => f(ABGR4Unorm),
        _ => None,
    }
}

/// Bytes per element and the block edge (1, or 4 for BC formats, or 2 wide for the packed
/// 4:2:2 formats) of a `DXGI_FORMAT`: what `GetCopyableFootprints` lays buffers out by.
pub const fn element_size(dxgi: u32) -> Option<(u32, u32, u32)> {
    Some(match dxgi {
        1..=4 => (16, 1, 1),
        5..=8 => (12, 1, 1),
        9..=22 => (8, 1, 1),
        23..=47 | 67 | 87..=93 => (4, 1, 1),
        48..=59 | 85 | 86 | 115 => (2, 1, 1),
        60..=65 => (1, 1, 1),
        68 | 69 => (4, 2, 1),
        70..=72 | 79..=81 => (8, 4, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4, 4),
        _ => return None,
    })
}

/// `D3D12_FORMAT_SUPPORT1` bits.
pub mod support {
    pub const BUFFER: u32 = 0x1;
    pub const IA_VERTEX_BUFFER: u32 = 0x2;
    pub const IA_INDEX_BUFFER: u32 = 0x4;
    pub const TEXTURE1D: u32 = 0x10;
    pub const TEXTURE2D: u32 = 0x20;
    pub const TEXTURE3D: u32 = 0x40;
    pub const TEXTURECUBE: u32 = 0x80;
    pub const SHADER_LOAD: u32 = 0x100;
    pub const SHADER_SAMPLE: u32 = 0x200;
    pub const SHADER_SAMPLE_COMPARISON: u32 = 0x400;
    pub const MIP: u32 = 0x1000;
    pub const RENDER_TARGET: u32 = 0x4000;
    pub const BLENDABLE: u32 = 0x8000;
    pub const DEPTH_STENCIL: u32 = 0x1_0000;
    pub const MULTISAMPLE_RESOLVE: u32 = 0x4_0000;
    pub const DISPLAY: u32 = 0x8_0000;
    pub const CAST_WITHIN_BIT_LAYOUT: u32 = 0x10_0000;
    pub const MULTISAMPLE_RENDERTARGET: u32 = 0x20_0000;
    pub const MULTISAMPLE_LOAD: u32 = 0x40_0000;
    pub const SHADER_GATHER: u32 = 0x80_0000;
    pub const BACK_BUFFER_CAST: u32 = 0x100_0000;
    pub const TYPED_UNORDERED_ACCESS_VIEW: u32 = 0x200_0000;
    pub const SHADER_GATHER_COMPARISON: u32 = 0x400_0000;

    /// `D3D12_FORMAT_SUPPORT2`: add, bitwise, compare-store, exchange.
    pub const ATOMICS: u32 = 0xf;
    pub const ATOMIC_SIGNED_MIN_MAX: u32 = 0x10;
    pub const ATOMIC_UNSIGNED_MIN_MAX: u32 = 0x20;
    pub const UAV_TYPED_LOAD: u32 = 0x40;
    pub const UAV_TYPED_STORE: u32 = 0x80;
    pub const OUTPUT_MERGER_LOGIC_OP: u32 = 0x100;
}

/// What a `DXGI_FORMAT` can be used for: `D3D12_FORMAT_SUPPORT1` and `2`, without the vertex
/// buffer bit (which [`crate::graphics::vertex_format`] knows). `None` for formats nothing here
/// takes.
///
/// From Apple's feature set tables, except typed UAV loads: Apple lists `read_write` access for
/// fewer formats than the GPU does it for. An M3 reads and writes every format below in one
/// kernel, tested one by one.
pub const fn support(dxgi: u32) -> Option<(u32, u32)> {
    use support::*;
    const TEXTURES: u32 = TEXTURE1D | TEXTURE2D | TEXTURE3D | TEXTURECUBE | MIP;
    const READ: u32 = SHADER_LOAD | MULTISAMPLE_LOAD | CAST_WITHIN_BIT_LAYOUT;
    const FILTER: u32 = SHADER_SAMPLE | SHADER_GATHER;
    const TARGET: u32 = RENDER_TARGET | MULTISAMPLE_RENDERTARGET;
    // Normalized and float colour; integer colour.
    const COLOR: u32 = TEXTURES | READ | FILTER | TARGET | BLENDABLE | MULTISAMPLE_RESOLVE;
    const INT: u32 = TEXTURES | READ | TARGET | SHADER_GATHER;
    const UAV: u32 = BUFFER | TYPED_UNORDERED_ACCESS_VIEW;
    const RW: u32 = UAV_TYPED_LOAD | UAV_TYPED_STORE;
    const BC: u32 = TEXTURE2D | TEXTURE3D | TEXTURECUBE | MIP | SHADER_LOAD | FILTER | CAST_WITHIN_BIT_LAYOUT;
    const DEPTH: u32 = TEXTURE1D | TEXTURE2D | TEXTURECUBE | MIP;
    const COMPARE: u32 = SHADER_SAMPLE_COMPARISON | SHADER_GATHER_COMPARISON;
    if let 5..=8 = dxgi {
        return Some((if dxgi == 5 { 0 } else { BUFFER }, 0)); // three 32-bit channels: vertices only
    }
    let Some(info) = translate(dxgi) else { return None };
    Some(match dxgi {
        42 => (INT | UAV | IA_INDEX_BUFFER, RW | ATOMICS | ATOMIC_UNSIGNED_MIN_MAX),
        43 => (INT | UAV, RW | ATOMICS | ATOMIC_SIGNED_MIN_MAX),
        57 => (INT | UAV | IA_INDEX_BUFFER, RW),
        20 | 40 | 45 | 55 => (DEPTH | DEPTH_STENCIL | MULTISAMPLE_RENDERTARGET, 0),
        // The depth and stencil planes of depth-stencil textures.
        21 | 46 => (DEPTH | SHADER_LOAD | MULTISAMPLE_LOAD | FILTER | COMPARE, 0),
        22 | 47 => (DEPTH | SHADER_LOAD | MULTISAMPLE_LOAD, 0),
        41 | 56 => (COLOR | UAV | COMPARE, RW),
        10 | 24 | 28 | 87 => (COLOR | UAV | DISPLAY | BACK_BUFFER_CAST, RW),
        29 | 91 => (COLOR | DISPLAY | BACK_BUFFER_CAST, 0), // sRGB: no typed UAVs in D3D12
        88 => (COLOR, 0),
        93 => (COLOR, 0),
        67 => (TEXTURES | SHADER_LOAD | FILTER, 0), // shared exponent: read only in D3D12
        85 | 86 | 115 => (COLOR, 0),
        71 | 72 | 74 | 75 | 77 | 78 | 80 | 81 | 83 | 84 | 95 | 96 | 98 | 99 => (BC, 0),
        70 | 73 | 76 | 79 | 82 | 94 | 97 => (TEXTURE2D | TEXTURE3D | TEXTURECUBE | MIP | CAST_WITHIN_BIT_LAYOUT, 0),
        _ if info.typeless => (TEXTURES | CAST_WITHIN_BIT_LAYOUT, 0),
        3 | 4 | 12 | 14 | 17 | 18 | 25 | 30 | 32 | 36 | 38 | 50 | 52 | 59 | 62 | 64 => (INT | UAV, RW),
        _ => (COLOR | UAV, RW),
    })
}

#[cfg(target_os = "macos")]
impl Mtl {
    /// The same format without sRGB conversion.
    pub fn without_srgb(self) -> Self {
        match self {
            Mtl::RGBA8UnormSrgb => Mtl::RGBA8Unorm,
            Mtl::BGRA8UnormSrgb => Mtl::BGRA8Unorm,
            Mtl::BC1Srgb => Mtl::BC1,
            Mtl::BC2Srgb => Mtl::BC2,
            Mtl::BC3Srgb => Mtl::BC3,
            Mtl::BC7Srgb => Mtl::BC7,
            other => other,
        }
    }

    pub fn to_metal(self) -> objc2_metal::MTLPixelFormat {
        use objc2_metal::MTLPixelFormat as P;
        match self {
            Mtl::R8Unorm => P::R8Unorm,
            Mtl::R8Snorm => P::R8Snorm,
            Mtl::R8Uint => P::R8Uint,
            Mtl::R8Sint => P::R8Sint,
            Mtl::A8Unorm => P::A8Unorm,
            Mtl::R16Unorm => P::R16Unorm,
            Mtl::R16Snorm => P::R16Snorm,
            Mtl::R16Uint => P::R16Uint,
            Mtl::R16Sint => P::R16Sint,
            Mtl::R16Float => P::R16Float,
            Mtl::RG8Unorm => P::RG8Unorm,
            Mtl::RG8Snorm => P::RG8Snorm,
            Mtl::RG8Uint => P::RG8Uint,
            Mtl::RG8Sint => P::RG8Sint,
            Mtl::B5G6R5Unorm => P::B5G6R5Unorm,
            Mtl::BGR5A1Unorm => P::BGR5A1Unorm,
            Mtl::ABGR4Unorm => P::ABGR4Unorm,
            Mtl::R32Uint => P::R32Uint,
            Mtl::R32Sint => P::R32Sint,
            Mtl::R32Float => P::R32Float,
            Mtl::RG16Unorm => P::RG16Unorm,
            Mtl::RG16Snorm => P::RG16Snorm,
            Mtl::RG16Uint => P::RG16Uint,
            Mtl::RG16Sint => P::RG16Sint,
            Mtl::RG16Float => P::RG16Float,
            Mtl::RGBA8Unorm => P::RGBA8Unorm,
            Mtl::RGBA8UnormSrgb => P::RGBA8Unorm_sRGB,
            Mtl::RGBA8Snorm => P::RGBA8Snorm,
            Mtl::RGBA8Uint => P::RGBA8Uint,
            Mtl::RGBA8Sint => P::RGBA8Sint,
            Mtl::BGRA8Unorm => P::BGRA8Unorm,
            Mtl::BGRA8UnormSrgb => P::BGRA8Unorm_sRGB,
            Mtl::RGB10A2Unorm => P::RGB10A2Unorm,
            Mtl::RGB10A2Uint => P::RGB10A2Uint,
            Mtl::RG11B10Float => P::RG11B10Float,
            Mtl::RGB9E5Float => P::RGB9E5Float,
            Mtl::RG32Uint => P::RG32Uint,
            Mtl::RG32Sint => P::RG32Sint,
            Mtl::RG32Float => P::RG32Float,
            Mtl::RGBA16Unorm => P::RGBA16Unorm,
            Mtl::RGBA16Snorm => P::RGBA16Snorm,
            Mtl::RGBA16Uint => P::RGBA16Uint,
            Mtl::RGBA16Sint => P::RGBA16Sint,
            Mtl::RGBA16Float => P::RGBA16Float,
            Mtl::RGBA32Uint => P::RGBA32Uint,
            Mtl::RGBA32Sint => P::RGBA32Sint,
            Mtl::RGBA32Float => P::RGBA32Float,
            Mtl::BC1 => P::BC1_RGBA,
            Mtl::BC1Srgb => P::BC1_RGBA_sRGB,
            Mtl::BC2 => P::BC2_RGBA,
            Mtl::BC2Srgb => P::BC2_RGBA_sRGB,
            Mtl::BC3 => P::BC3_RGBA,
            Mtl::BC3Srgb => P::BC3_RGBA_sRGB,
            Mtl::BC4Unorm => P::BC4_RUnorm,
            Mtl::BC4Snorm => P::BC4_RSnorm,
            Mtl::BC5Unorm => P::BC5_RGUnorm,
            Mtl::BC5Snorm => P::BC5_RGSnorm,
            Mtl::BC6HUfloat => P::BC6H_RGBUfloat,
            Mtl::BC6HSfloat => P::BC6H_RGBFloat,
            Mtl::BC7 => P::BC7_RGBAUnorm,
            Mtl::BC7Srgb => P::BC7_RGBAUnorm_sRGB,
            Mtl::Depth16Unorm => P::Depth16Unorm,
            Mtl::Depth32Float => P::Depth32Float,
            Mtl::Depth32FloatStencil8 => P::Depth32Float_Stencil8,
            Mtl::X32Stencil8 => P::X32_Stencil8,
        }
    }
}

/// Metal `MTLTextureSwizzle` values, for [`view_swizzle`].
pub mod swizzle {
    pub const ZERO: u8 = 0;
    pub const ONE: u8 = 1;
    pub const RED: u8 = 2;
    pub const GREEN: u8 = 3;
    pub const BLUE: u8 = 4;
    pub const ALPHA: u8 = 5;
    pub const IDENTITY: [u8; 4] = [RED, GREEN, BLUE, ALPHA];
}

/// `D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING`: each component from itself.
pub const DEFAULT_MAPPING: u32 = 0x1688;

/// The Metal swizzle an SRV in `dxgi` with `Shader4ComponentMapping` `mapping` needs, or `None`
/// when Metal's channels already read as D3D12's.
///
/// D3D12's stencil views (X32_TYPELESS_G8X24_UINT, X24_TYPELESS_G8_UINT) hold the stencil in
/// green, with red and blue 0 and alpha 1; Metal's X32_Stencil8 holds it in red. Unreal reads
/// custom stencil as `.g`, so without this every stencil read is 0. X8 formats read alpha as 1.
/// The mapping then picks, per component, one of the view's components (0-3) or 0 (4) or 1 (5).
pub const fn view_swizzle(dxgi: u32, mapping: u32) -> Option<[u8; 4]> {
    use swizzle::*;
    let base = match dxgi {
        22 | 47 => [ZERO, RED, ZERO, ONE],
        88 | 92 | 93 => [RED, GREEN, BLUE, ONE],
        _ => IDENTITY,
    };
    // The mapping always has bit 12 set; a zeroed one is a game's mistake, taken as the default.
    let mapping = if mapping & 0x1000 == 0 { DEFAULT_MAPPING } else { mapping };
    let mut out = [0u8; 4];
    let mut i = 0;
    while i < 4 {
        out[i] = match (mapping >> (3 * i)) & 7 {
            c @ 0..=3 => base[c as usize],
            4 => ZERO,
            5 => ONE,
            _ => base[i],
        };
        i += 1;
    }
    let mut same = true;
    let mut i = 0;
    while i < 4 {
        same &= out[i] == IDENTITY[i];
        i += 1;
    }
    if same { None } else { Some(out) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn common_game_formats() {
        assert_eq!(translate(28).unwrap().metal, Mtl::RGBA8Unorm); // R8G8B8A8_UNORM
        assert_eq!(translate(91).unwrap().metal, Mtl::BGRA8UnormSrgb); // swapchains
        assert_eq!(translate(91).unwrap().metal.without_srgb(), translate(87).unwrap().metal);
        assert_eq!(translate(10).unwrap().metal, Mtl::RGBA16Float); // HDR targets
        assert_eq!(translate(98).unwrap().metal, Mtl::BC7); // compressed textures
        assert_eq!(translate(40).unwrap().metal, Mtl::Depth32Float);
        assert!(translate(27).unwrap().typeless);
        assert!(!translate(28).unwrap().typeless);
    }

    #[test]
    fn d24_is_substituted() {
        let d24 = translate(45).unwrap(); // D24_UNORM_S8_UINT
        assert_eq!(d24.metal, Mtl::Depth32FloatStencil8);
        assert!(d24.substituted.is_some() && !d24.typeless);
        assert_eq!(translate(47).unwrap().metal, Mtl::X32Stencil8); // stencil view of it
    }

    #[test]
    fn stencil_views_read_stencil_in_green() {
        use swizzle::*;
        assert_eq!(view_swizzle(47, DEFAULT_MAPPING), Some([ZERO, RED, ZERO, ONE])); // X24_TYPELESS_G8_UINT
        assert_eq!(view_swizzle(22, DEFAULT_MAPPING), Some([ZERO, RED, ZERO, ONE])); // X32_TYPELESS_G8X24_UINT
        assert_eq!(view_swizzle(28, DEFAULT_MAPPING), None);
        assert_eq!(view_swizzle(28, 0), None);
        assert_eq!(view_swizzle(88, DEFAULT_MAPPING), Some([RED, GREEN, BLUE, ONE]));
    }

    #[test]
    fn component_mappings_pick_components_or_constants() {
        use swizzle::*;
        // D3D12_ENCODE_SHADER_4_COMPONENT_MAPPING(2, 1, 0, 3): R and B swapped.
        let swap = 2 | (1 << 3) | (0 << 6) | (3 << 9) | 0x1000;
        assert_eq!(view_swizzle(28, swap), Some([BLUE, GREEN, RED, ALPHA]));
        // (0, 0, 0, FORCE_1): red everywhere, alpha 1.
        let splat = 0 | (0 << 3) | (0 << 6) | (5 << 9) | 0x1000;
        assert_eq!(view_swizzle(28, splat), Some([RED, RED, RED, ONE]));
        // A stencil view's green (its stencil) splatted, as some engines read it.
        let green = 1 | (1 << 3) | (1 << 6) | (1 << 9) | 0x1000;
        assert_eq!(view_swizzle(47, green), Some([RED, RED, RED, RED]));
    }

    #[test]
    fn support_is_per_format() {
        use support::*;
        let has = |dxgi: u32, bits: u32| support(dxgi).is_some_and(|(a, _)| a & bits == bits);
        assert!(has(28, RENDER_TARGET | BLENDABLE | SHADER_SAMPLE | TYPED_UNORDERED_ACCESS_VIEW));
        assert!(has(42, IA_INDEX_BUFFER) && !has(42, BLENDABLE) && !has(42, SHADER_SAMPLE), "integers don't blend or filter");
        assert!(!has(71, RENDER_TARGET) && has(71, SHADER_SAMPLE), "BC1 is for sampling");
        assert!(has(40, DEPTH_STENCIL) && !has(40, RENDER_TARGET) && !has(28, DEPTH_STENCIL));
        assert!(!has(29, TYPED_UNORDERED_ACCESS_VIEW), "no sRGB UAVs");
        assert_eq!(support(42).unwrap().1 & ATOMICS, ATOMICS);
        assert_eq!(support(28).unwrap().1 & ATOMICS, 0);
        assert!(support(103).is_none(), "NV12");
    }

    #[test]
    fn unsupported_formats_are_rejected() {
        for dxgi in [0, 66, 68, 69, 89, 100, 9999] {
            assert!(translate(dxgi).is_none(), "{dxgi}");
        }
    }

    #[test]
    fn every_known_format_has_a_metal_format() {
        let mapped = (0..=200).filter_map(translate).count();
        assert!(mapped >= 90, "{mapped}");
        #[cfg(target_os = "macos")]
        for info in (0..=200).filter_map(translate) {
            let _ = info.metal.to_metal();
        }
    }
}
