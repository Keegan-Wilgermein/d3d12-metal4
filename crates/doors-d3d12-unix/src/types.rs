//! D3D12 structures as the game passes them (`#[repr(C)]`, Windows layout: on arm64 macOS the
//! same sizes and alignments as on Windows x64 for these plain-data types). Each one's size is
//! checked against the C headers in `pe/d3d12/layout_check.c`.

#![allow(non_snake_case, dead_code)]

/// `D3D12_COMMAND_QUEUE_DESC`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CommandQueueDesc {
    pub Type: u32,
    pub Priority: i32,
    pub Flags: u32,
    pub NodeMask: u32,
}

/// `LUID`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Luid {
    pub LowPart: u32,
    pub HighPart: i32,
}

/// `D3D12_HEAP_PROPERTIES`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct HeapProperties {
    pub Type: u32,
    pub CPUPageProperty: u32,
    pub MemoryPoolPreference: u32,
    pub CreationNodeMask: u32,
    pub VisibleNodeMask: u32,
}

/// `DXGI_SAMPLE_DESC`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SampleDesc {
    pub Count: u32,
    pub Quality: u32,
}

/// `D3D12_RESOURCE_DESC`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ResourceDesc {
    pub Dimension: u32,
    pub Alignment: u64,
    pub Width: u64,
    pub Height: u32,
    pub DepthOrArraySize: u16,
    pub MipLevels: u16,
    pub Format: u32,
    pub SampleDesc: SampleDesc,
    pub Layout: u32,
    pub Flags: u32,
}

/// `D3D12_DESCRIPTOR_HEAP_DESC`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DescriptorHeapDesc {
    pub Type: u32,
    pub NumDescriptors: u32,
    pub Flags: u32,
    pub NodeMask: u32,
}

/// `D3D12_RANGE`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Range {
    pub Begin: usize,
    pub End: usize,
}

/// `D3D12_RENDER_TARGET_VIEW_DESC`: format, dimension, then a 16-byte union.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RenderTargetViewDesc {
    pub Format: u32,
    pub ViewDimension: u32,
    pub u: [u32; 4],
}

/// `D3D12_DEPTH_STENCIL_VIEW_DESC`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DepthStencilViewDesc {
    pub Format: u32,
    pub ViewDimension: u32,
    pub Flags: u32,
    pub u: [u32; 3],
}

/// `D3D12_SHADER_RESOURCE_VIEW_DESC`: 24-byte union after the mapping (8-aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ShaderResourceViewDesc {
    pub Format: u32,
    pub ViewDimension: u32,
    pub Shader4ComponentMapping: u32,
    pub _pad: u32,
    pub u: [u32; 6],
}

/// `D3D12_UNORDERED_ACCESS_VIEW_DESC`: 32-byte union.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct UnorderedAccessViewDesc {
    pub Format: u32,
    pub ViewDimension: u32,
    pub u: [u32; 8],
}

/// `D3D12_CONSTANT_BUFFER_VIEW_DESC`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ConstantBufferViewDesc {
    pub BufferLocation: u64,
    pub SizeInBytes: u32,
}

/// `D3D12_SAMPLER_DESC`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SamplerDesc {
    pub Filter: u32,
    pub AddressU: u32,
    pub AddressV: u32,
    pub AddressW: u32,
    pub MipLODBias: f32,
    pub MaxAnisotropy: u32,
    pub ComparisonFunc: u32,
    pub BorderColor: [f32; 4],
    pub MinLOD: f32,
    pub MaxLOD: f32,
}

/// `D3D12_SUBRESOURCE_FOOTPRINT`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SubresourceFootprint {
    pub Format: u32,
    pub Width: u32,
    pub Height: u32,
    pub Depth: u32,
    pub RowPitch: u32,
}

/// `D3D12_PLACED_SUBRESOURCE_FOOTPRINT`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PlacedFootprint {
    pub Offset: u64,
    pub Footprint: SubresourceFootprint,
}

/// `D3D12_CLEAR_VALUE`: a format and a colour, or depth (f32) and stencil (u8).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ClearValue {
    pub Format: u32,
    pub Color: [f32; 4],
}

/// `D3D12_HEAP_DESC`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HeapDesc {
    pub SizeInBytes: u64,
    pub Properties: HeapProperties,
    pub Alignment: u64,
    pub Flags: u32,
}

/// `D3D12_RESOURCE_ALLOCATION_INFO`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AllocationInfo {
    pub SizeInBytes: u64,
    pub Alignment: u64,
}

/// `D3D12_SHADER_BYTECODE`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ShaderBytecode {
    pub pShaderBytecode: u64,
    pub BytecodeLength: usize,
}

impl ShaderBytecode {
    /// The bytecode, if any.
    ///
    /// # Safety
    /// The pointer and length are the game's, valid for the call.
    pub unsafe fn bytes<'a>(&self) -> Option<&'a [u8]> {
        if self.pShaderBytecode == 0 || self.BytecodeLength == 0 {
            return None;
        }
        // SAFETY: see above.
        Some(unsafe { std::slice::from_raw_parts(self.pShaderBytecode as *const u8, self.BytecodeLength) })
    }
}

/// `D3D12_INPUT_ELEMENT_DESC`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct InputElementDesc {
    pub SemanticName: u64,
    pub SemanticIndex: u32,
    pub Format: u32,
    pub InputSlot: u32,
    pub AlignedByteOffset: u32,
    pub InputSlotClass: u32,
    pub InstanceDataStepRate: u32,
}

/// `D3D12_RENDER_TARGET_BLEND_DESC`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RenderTargetBlendDesc {
    pub BlendEnable: u32,
    pub LogicOpEnable: u32,
    pub SrcBlend: u32,
    pub DestBlend: u32,
    pub BlendOp: u32,
    pub SrcBlendAlpha: u32,
    pub DestBlendAlpha: u32,
    pub BlendOpAlpha: u32,
    pub LogicOp: u32,
    pub RenderTargetWriteMask: u8,
    pub _pad: [u8; 3],
}

/// `D3D12_RASTERIZER_DESC`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RasterizerDesc {
    pub FillMode: u32,
    pub CullMode: u32,
    pub FrontCounterClockwise: u32,
    pub DepthBias: i32,
    pub DepthBiasClamp: f32,
    pub SlopeScaledDepthBias: f32,
    pub DepthClipEnable: u32,
    pub MultisampleEnable: u32,
    pub AntialiasedLineEnable: u32,
    pub ForcedSampleCount: u32,
    pub ConservativeRaster: u32,
}

/// `D3D12_DEPTH_STENCILOP_DESC`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StencilOpDesc {
    pub StencilFailOp: u32,
    pub StencilDepthFailOp: u32,
    pub StencilPassOp: u32,
    pub StencilFunc: u32,
}

/// `D3D12_DEPTH_STENCIL_DESC`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DepthStencilDesc {
    pub DepthEnable: u32,
    pub DepthWriteMask: u32,
    pub DepthFunc: u32,
    pub StencilEnable: u32,
    pub StencilReadMask: u8,
    pub StencilWriteMask: u8,
    pub _pad: [u8; 2],
    pub FrontFace: StencilOpDesc,
    pub BackFace: StencilOpDesc,
}

/// `D3D12_GRAPHICS_PIPELINE_STATE_DESC`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GraphicsPipelineStateDesc {
    pub pRootSignature: u64,
    pub VS: ShaderBytecode,
    pub PS: ShaderBytecode,
    pub DS: ShaderBytecode,
    pub HS: ShaderBytecode,
    pub GS: ShaderBytecode,
    /// `D3D12_STREAM_OUTPUT_DESC`: declarations pointer, count, strides pointer, count, stream.
    pub StreamOutput: [u64; 4],
    pub AlphaToCoverageEnable: u32,
    pub IndependentBlendEnable: u32,
    pub RenderTarget: [RenderTargetBlendDesc; 8],
    pub SampleMask: u32,
    pub RasterizerState: RasterizerDesc,
    pub DepthStencilState: DepthStencilDesc,
    /// `D3D12_INPUT_LAYOUT_DESC`, padded to 16 bytes as in C.
    pub pInputElementDescs: u64,
    pub NumElements: u32,
    pub _pad_input_layout: u32,
    pub IBStripCutValue: u32,
    pub PrimitiveTopologyType: u32,
    pub NumRenderTargets: u32,
    pub RTVFormats: [u32; 8],
    pub DSVFormat: u32,
    pub SampleDesc: SampleDesc,
    pub NodeMask: u32,
    pub CachedPSO: [u64; 2],
    pub Flags: u32,
}

/// `D3D12_COMPUTE_PIPELINE_STATE_DESC`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ComputePipelineStateDesc {
    pub pRootSignature: u64,
    pub CS: ShaderBytecode,
    pub NodeMask: u32,
    pub CachedPSO: [u64; 2],
    pub Flags: u32,
}

/// `D3D12_RESOURCE_BARRIER`: type, flags, then (resource, subresource, before, after) for a
/// transition, (before, after) for aliasing, or (resource) for UAV.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ResourceBarrier {
    pub Type: u32,
    pub Flags: u32,
    pub pResource: u64,
    pub Subresource: u32,
    pub StateBefore: u32,
    pub StateAfter: u32,
    pub _pad: u32,
}

/// `D3D12_VIEWPORT`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Viewport {
    pub TopLeftX: f32,
    pub TopLeftY: f32,
    pub Width: f32,
    pub Height: f32,
    pub MinDepth: f32,
    pub MaxDepth: f32,
}

/// `D3D12_RECT`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

/// `D3D12_VERTEX_BUFFER_VIEW`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VertexBufferView {
    pub BufferLocation: u64,
    pub SizeInBytes: u32,
    pub StrideInBytes: u32,
}

/// `D3D12_INDEX_BUFFER_VIEW`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct IndexBufferView {
    pub BufferLocation: u64,
    pub SizeInBytes: u32,
    pub Format: u32,
}

/// `D3D12_TEXTURE_COPY_LOCATION`: a placed footprint (type 1) or a subresource index (type 0,
/// in the footprint's first four bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TextureCopyLocation {
    pub pResource: u64,
    pub Type: u32,
    pub _pad: u32,
    pub PlacedFootprint: PlacedFootprint,
}

/// `D3D12_BOX`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Box3 {
    pub left: u32,
    pub top: u32,
    pub front: u32,
    pub right: u32,
    pub bottom: u32,
    pub back: u32,
}

/// Sizes, checked against the C headers by `pe/d3d12/layout_check.c` (same numbers).
const _: () = {
    assert!(size_of::<CommandQueueDesc>() == 16);
    assert!(size_of::<HeapProperties>() == 20);
    assert!(size_of::<ResourceDesc>() == 56);
    assert!(std::mem::offset_of!(ResourceDesc, Format) == 32);
    assert!(std::mem::offset_of!(ResourceDesc, Flags) == 48);
    assert!(size_of::<DescriptorHeapDesc>() == 16);
    assert!(size_of::<Range>() == 16);
    assert!(size_of::<RenderTargetViewDesc>() == 24);
    assert!(size_of::<DepthStencilViewDesc>() == 24);
    assert!(size_of::<ShaderResourceViewDesc>() == 40);
    assert!(size_of::<UnorderedAccessViewDesc>() == 40);
    assert!(size_of::<ConstantBufferViewDesc>() == 16);
    assert!(size_of::<SamplerDesc>() == 52);
    assert!(size_of::<PlacedFootprint>() == 32);
    assert!(size_of::<ClearValue>() == 20);
    assert!(size_of::<AllocationInfo>() == 16);
    assert!(size_of::<ShaderBytecode>() == 16);
    assert!(size_of::<InputElementDesc>() == 32);
    assert!(size_of::<RenderTargetBlendDesc>() == 40);
    assert!(size_of::<RasterizerDesc>() == 44);
    assert!(size_of::<DepthStencilDesc>() == 52);
    assert!(size_of::<GraphicsPipelineStateDesc>() == 656);
    assert!(std::mem::offset_of!(GraphicsPipelineStateDesc, VS) == 8);
    assert!(std::mem::offset_of!(GraphicsPipelineStateDesc, PS) == 24);
    assert!(std::mem::offset_of!(GraphicsPipelineStateDesc, AlphaToCoverageEnable) == 120);
    assert!(std::mem::offset_of!(GraphicsPipelineStateDesc, SampleMask) == 448);
    assert!(std::mem::offset_of!(GraphicsPipelineStateDesc, RasterizerState) == 452);
    assert!(std::mem::offset_of!(GraphicsPipelineStateDesc, DepthStencilState) == 496);
    assert!(std::mem::offset_of!(GraphicsPipelineStateDesc, pInputElementDescs) == 552);
    assert!(std::mem::offset_of!(GraphicsPipelineStateDesc, PrimitiveTopologyType) == 572);
    assert!(std::mem::offset_of!(GraphicsPipelineStateDesc, NumRenderTargets) == 576);
    assert!(std::mem::offset_of!(GraphicsPipelineStateDesc, RTVFormats) == 580);
    assert!(std::mem::offset_of!(GraphicsPipelineStateDesc, DSVFormat) == 612);
    assert!(std::mem::offset_of!(GraphicsPipelineStateDesc, SampleDesc) == 616);
    assert!(size_of::<ComputePipelineStateDesc>() == 56);
    assert!(size_of::<ResourceBarrier>() == 32);
    assert!(size_of::<Viewport>() == 24);
    assert!(size_of::<Rect>() == 16);
    assert!(size_of::<VertexBufferView>() == 16);
    assert!(size_of::<IndexBufferView>() == 16);
    assert!(size_of::<TextureCopyLocation>() == 48);
    assert!(std::mem::offset_of!(TextureCopyLocation, PlacedFootprint) == 16);
    assert!(size_of::<Box3>() == 24);
    assert!(size_of::<HeapDesc>() == 48);
    assert!(std::mem::offset_of!(HeapDesc, Alignment) == 32);
};

/// Reads a `T` the game passed by pointer.
///
/// # Safety
/// `ptr` must be null or point to a valid `T`.
pub unsafe fn read<T: Copy>(ptr: u64) -> Option<T> {
    // SAFETY: see above.
    unsafe { (ptr as *const T).as_ref().copied() }
}

/// A `UINT` at `off` in a struct the game passed (0 for a null struct).
pub fn u32_at(p: u64, off: u64) -> u32 {
    if p == 0 {
        return 0;
    }
    // SAFETY: callers read inside structs the game passed, at offsets checked against the C
    // headers (pe/d3d12/layout_check.c).
    unsafe { ((p + off) as *const u32).read_unaligned() }
}

/// A `UINT64` or pointer likewise.
pub fn u64_at(p: u64, off: u64) -> u64 {
    if p == 0 {
        return 0;
    }
    // SAFETY: as above.
    unsafe { ((p + off) as *const u64).read_unaligned() }
}

/// Writes a `T` through a pointer the game passed.
///
/// # Safety
/// `ptr` must be null or point to writable memory for a `T`.
pub unsafe fn write<T>(ptr: u64, value: T) -> bool {
    let p = ptr as *mut T;
    if p.is_null() {
        return false;
    }
    // SAFETY: see above.
    unsafe { p.write_unaligned(value) };
    true
}
