//! Graphics: pipeline states from `D3D12_GRAPHICS_PIPELINE_STATE_DESC`, render passes, viewports,
//! vertex buffers and draws.
//!
//! | D3D12                                    | Metal 4 here                                          |
//! |------------------------------------------|-------------------------------------------------------|
//! | `CreateGraphicsPipelineState`            | [`Device::graphics_pipeline`]: render pipeline + vertex descriptor |
//! | input layout (`D3D12_INPUT_ELEMENT_DESC`)| Metal vertex fetch: attributes the converted VS declares, strides dynamic |
//! | `OMSetRenderTargets` + `ClearRenderTargetView` | [`CommandList::begin_render_pass`] (clears become load actions) |
//! | `IASetVertexBuffers`                     | argument-table address + stride at slot 6 + input slot |
//! | `SetGraphicsRoot*`                       | the graphics root arguments ([`crate::metal4::Bind::Graphics`]) |
//! | `RSSetViewports` / `RSSetScissorRects`   | encoder viewport and scissor                          |
//! | `DrawInstanced`                          | `drawPrimitives` with base instance                   |
//!
//! Cull mode, winding and fill are dynamic state in Metal; they come from the pipeline and are
//! set when it is bound. The primitive topology comes from `IASetPrimitiveTopology`.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTL4ArgumentTable, MTL4CommandBuffer, MTL4CommandEncoder, MTL4RenderCommandEncoder, MTL4RenderPassDescriptor,
    MTLClearColor, MTLColorWriteMask, MTLCompareFunction, MTLCullMode, MTLDepthClipMode, MTLDepthStencilDescriptor,
    MTLDepthStencilState, MTLDevice, MTLIndexType, MTLPixelFormat, MTLStencilDescriptor, MTLTexture, MTLFunction, MTLLibrary, MTLLoadAction,
    MTLPrimitiveTopologyClass, MTLPrimitiveType, MTLRenderPipelineDescriptor,
    MTLRenderPipelineState, MTLRenderStages, MTLScissorRect, MTLStoreAction, MTLTriangleFillMode, MTLVertexDescriptor,
    MTLVertexFormat, MTLVertexStepFunction, MTLViewport, MTLWinding, MTLDataType, MTLFunctionConstantValues,
    MTLLinkedFunctions, MTLMeshRenderPipelineDescriptor, MTLSize, MTLTextureType, MTLPipelineOption, MTLRenderPipelineColorAttachmentDescriptorArray,
};

use crate::format;
use crate::metal4::{Bind, CommandList, Device, Error, Result};
use crate::resource::Texture;
use crate::shader::{self, Converted};
use crate::state;

/// The argument-table slot of input slot 0's vertex buffer (`kIRVertexBufferBindPoint`).
pub const VERTEX_BUFFER_SLOT: usize = 6;
/// The argument-table slot of the top-level argument buffer.
const TOP_LEVEL_SLOT: usize = shader::TOP_LEVEL_SLOT;
/// `MTLBufferLayoutStrideDynamic`: the stride comes with the buffer's address at draw time.
const STRIDE_DYNAMIC: usize = usize::MAX;
/// `D3D12_APPEND_ALIGNED_ELEMENT`.
pub const APPEND_ALIGNED: u32 = u32::MAX;

/// A `D3D12_INPUT_ELEMENT_DESC`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputElement {
    pub semantic: String,
    pub semantic_index: u32,
    /// `DXGI_FORMAT`.
    pub format: u32,
    pub slot: u32,
    /// Byte offset in the vertex, or [`APPEND_ALIGNED`].
    pub offset: u32,
    pub per_instance: bool,
    pub step_rate: u32,
}

/// One render target's `D3D12_RENDER_TARGET_BLEND_DESC`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Blend {
    pub enable: bool,
    /// `D3D12_BLEND` / `D3D12_BLEND_OP` values.
    pub src: u32,
    pub dst: u32,
    pub op: u32,
    pub src_alpha: u32,
    pub dst_alpha: u32,
    pub op_alpha: u32,
    /// `D3D12_COLOR_WRITE_ENABLE` bits: R 1, G 2, B 4, A 8.
    pub write_mask: u8,
}

impl Default for Blend {
    fn default() -> Self {
        Self { enable: false, src: 2, dst: 1, op: 1, src_alpha: 2, dst_alpha: 1, op_alpha: 1, write_mask: 0xf }
    }
}

/// One face of `D3D12_DEPTH_STENCILOP_DESC`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StencilFace {
    /// `D3D12_STENCIL_OP` values.
    pub fail: u32,
    pub depth_fail: u32,
    pub pass: u32,
    /// `D3D12_COMPARISON_FUNC`.
    pub func: u32,
}

impl Default for StencilFace {
    fn default() -> Self {
        Self { fail: 1, depth_fail: 1, pass: 1, func: 8 } // KEEP, KEEP, KEEP, ALWAYS
    }
}

/// `D3D12_DEPTH_STENCIL_DESC` (the `DESC1` depth-bounds test isn't supported).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthStencil {
    pub depth_enable: bool,
    /// `D3D12_DEPTH_WRITE_MASK_ALL`.
    pub depth_write: bool,
    /// `D3D12_COMPARISON_FUNC`.
    pub depth_func: u32,
    pub stencil_enable: bool,
    pub stencil_read_mask: u8,
    pub stencil_write_mask: u8,
    pub front: StencilFace,
    pub back: StencilFace,
}

impl Default for DepthStencil {
    /// `CD3DX12_DEPTH_STENCIL_DESC(D3D12_DEFAULT)`.
    fn default() -> Self {
        Self {
            depth_enable: true,
            depth_write: true,
            depth_func: 2, // LESS
            stencil_enable: false,
            stencil_read_mask: 0xff,
            stencil_write_mask: 0xff,
            front: StencilFace::default(),
            back: StencilFace::default(),
        }
    }
}

/// `D3D12_RASTERIZER_DESC`. Metal makes all of it encoder state, set when the pipeline is bound.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rasterizer {
    /// `D3D12_FILL_MODE`: 2 wireframe, 3 solid.
    pub fill: u32,
    /// `D3D12_CULL_MODE`: 1 none, 2 front, 3 back.
    pub cull: u32,
    pub front_counter_clockwise: bool,
    pub depth_bias: i32,
    pub depth_bias_clamp: f32,
    pub slope_scaled_depth_bias: f32,
    pub depth_clip: bool,
    /// `AlphaToCoverageEnable` (D3D12 keeps it in the blend state; it shapes sample coverage).
    pub alpha_to_coverage: bool,
}

impl Default for Rasterizer {
    /// `CD3DX12_RASTERIZER_DESC(D3D12_DEFAULT)`.
    fn default() -> Self {
        Self {
            fill: 3,
            cull: 3,
            front_counter_clockwise: false,
            depth_bias: 0,
            depth_bias_clamp: 0.0,
            slope_scaled_depth_bias: 0.0,
            depth_clip: true,
            alpha_to_coverage: false,
        }
    }
}

/// The parts of `D3D12_GRAPHICS_PIPELINE_STATE_DESC` Metal bakes into a pipeline.
pub struct GraphicsPipelineDesc<'a> {
    /// With `geometry`, its vertex shader.
    pub vs: &'a Converted,
    /// A geometry shader pipeline: emulated with a mesh pipeline.
    pub geometry: Option<&'a shader::GeometryShaders>,
    pub ps: Option<&'a Converted>,
    pub input_layout: Vec<InputElement>,
    /// `DXGI_FORMAT` per render target.
    pub render_targets: Vec<u32>,
    pub blend: Vec<Blend>,
    /// `DXGI_FORMAT` of the depth-stencil view, if any.
    pub depth_format: Option<u32>,
    pub sample_count: u32,
    /// Used only when `depth_format` is set, as in D3D12.
    pub depth_stencil: DepthStencil,
    /// `D3D12_PRIMITIVE_TOPOLOGY_TYPE`: 1 point, 2 line, 3 triangle.
    pub topology_type: u32,
    pub rasterizer: Rasterizer,
}

/// `ID3D12PipelineState` for graphics. Cloning shares the Metal objects.
#[derive(Clone)]
pub struct GraphicsPipeline {
    state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    depth_stencil: Option<Retained<ProtocolObject<dyn MTLDepthStencilState>>>,
    cull: MTLCullMode,
    winding: MTLWinding,
    fill: MTLTriangleFillMode,
    depth_bias: [f32; 3],
    clip: MTLDepthClipMode,
    draw_params: bool,
    /// Emulated geometry pipelines draw with mesh threadgroups.
    pub(crate) geometry: Option<GeometryDraw>,
    /// Its raster sample count, which a pass with no attachments takes.
    samples: usize,
    /// What breadcrumbs call it ([`crate::breadcrumbs`]): which shaders it runs.
    pub label: Option<std::sync::Arc<str>>,
}

/// How an emulated geometry pipeline draws (`IRRuntimeGeometryPipelineConfig`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct GeometryDraw {
    pub vertex_size: u32,
    pub max_input_primitives: u32,
    /// The geometry shader's own instances (`[instance(n)]`).
    pub gs_instances: u32,
    /// An emulated tessellation pipeline: patches instead of primitives.
    pub tessellation: Option<TessellationDraw>,
}

/// How an emulated tessellation pipeline draws (`IRRuntimeTessellationPipelineConfig`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct TessellationDraw {
    /// `IRRuntimeTessellatorOutputPrimitive`: 1 point, 2 line, 3 and 4 triangles.
    pub output_primitive: u32,
    pub patches_per_object_threadgroup: u32,
    pub control_points: u32,
    pub threads_per_patch: u32,
    /// GPU address of the tessellator lookup tables ([`Device::tessellator_tables`]).
    pub tables: u64,
}

/// `DXGI_FORMAT` to the vertex formats input layouts use.
pub fn vertex_format(dxgi: u32) -> Option<MTLVertexFormat> {
    use MTLVertexFormat as V;
    Some(match dxgi {
        2 => V::Float4,
        3 => V::UInt4,
        4 => V::Int4,
        6 => V::Float3,
        7 => V::UInt3,
        8 => V::Int3,
        10 => V::Half4,
        11 => V::UShort4Normalized,
        12 => V::UShort4,
        13 => V::Short4Normalized,
        14 => V::Short4,
        16 => V::Float2,
        17 => V::UInt2,
        18 => V::Int2,
        24 => V::UInt1010102Normalized,
        28 => V::UChar4Normalized,
        30 => V::UChar4,
        31 => V::Char4Normalized,
        32 => V::Char4,
        34 => V::Half2,
        35 => V::UShort2Normalized,
        36 => V::UShort2,
        37 => V::Short2Normalized,
        38 => V::Short2,
        41 => V::Float,
        42 => V::UInt,
        43 => V::Int,
        49 => V::UChar2Normalized,
        50 => V::UChar2,
        54 => V::Half,
        56 => V::UShortNormalized,
        57 => V::UShort,
        61 => V::UCharNormalized,
        62 => V::UChar,
        87 => V::UChar4Normalized_BGRA,
        _ => return None,
    })
}

/// Bytes per vertex element, for `D3D12_APPEND_ALIGNED_ELEMENT` offsets.
pub(crate) fn vertex_size(format: MTLVertexFormat) -> u32 {
    use MTLVertexFormat as V;
    match format {
        V::Float4 | V::UInt4 | V::Int4 => 16,
        V::Float3 | V::UInt3 | V::Int3 => 12,
        V::Float2 | V::UInt2 | V::Int2 | V::Half4 | V::UShort4Normalized | V::UShort4 | V::Short4Normalized
        | V::Short4 => 8,
        V::UChar2Normalized | V::UChar2 | V::Half | V::UShortNormalized | V::UShort => 2,
        V::UCharNormalized | V::UChar => 1,
        _ => 4,
    }
}

/// D3D12 write-mask bits (R 1, G 2, B 4, A 8) to Metal's (R 8, G 4, B 2, A 1).
fn write_mask(d3d: u8) -> MTLColorWriteMask {
    let mut m = MTLColorWriteMask::empty();
    if d3d & 1 != 0 {
        m |= MTLColorWriteMask::Red;
    }
    if d3d & 2 != 0 {
        m |= MTLColorWriteMask::Green;
    }
    if d3d & 4 != 0 {
        m |= MTLColorWriteMask::Blue;
    }
    if d3d & 8 != 0 {
        m |= MTLColorWriteMask::Alpha;
    }
    m
}

fn stencil_face(face: &StencilFace, read: u8, write: u8) -> Result<Retained<MTLStencilDescriptor>> {
    let op = |v| state::stencil_op(v).ok_or(Error::Create("pipeline with this stencil op"));
    let d = MTLStencilDescriptor::new();
    d.setStencilFailureOperation(op(face.fail)?);
    d.setDepthFailureOperation(op(face.depth_fail)?);
    d.setDepthStencilPassOperation(op(face.pass)?);
    d.setStencilCompareFunction(state::compare(face.func).ok_or(Error::Create("pipeline with this stencil func"))?);
    d.setReadMask(u32::from(read));
    d.setWriteMask(u32::from(write));
    Ok(d)
}

fn depth_stencil_state(
    device: &ProtocolObject<dyn MTLDevice>,
    ds: &DepthStencil,
) -> Result<Retained<ProtocolObject<dyn MTLDepthStencilState>>> {
    let d = MTLDepthStencilDescriptor::new();
    if ds.depth_enable {
        d.setDepthCompareFunction(state::compare(ds.depth_func).ok_or(Error::Create("pipeline with this depth func"))?);
        d.setDepthWriteEnabled(ds.depth_write);
    } else {
        // D3D12: with the depth test off, depth isn't written either.
        d.setDepthCompareFunction(MTLCompareFunction::Always);
        d.setDepthWriteEnabled(false);
    }
    if ds.stencil_enable {
        let (r, w) = (ds.stencil_read_mask, ds.stencil_write_mask);
        d.setFrontFaceStencil(Some(&*stencil_face(&ds.front, r, w)?));
        d.setBackFaceStencil(Some(&*stencil_face(&ds.back, r, w)?));
    }
    device.newDepthStencilStateWithDescriptor(&d).ok_or(Error::Create("depth-stencil state"))
}

fn function(device: &ProtocolObject<dyn MTLDevice>, shader: &Converted) -> Result<Retained<ProtocolObject<dyn MTLFunction>>> {
    let library = shader::load_library(device, &shader.metallib)?;
    library.newFunctionWithName(&NSString::from_str(&shader.entry)).ok_or(Error::Create("shader function"))
}

/// A mesh pipeline's fragment function: Metal aborts on one without, so depth-only pipelines get
/// one that does nothing.
fn mesh_fragment(device: &ProtocolObject<dyn MTLDevice>, ps: Option<&Converted>) -> Result<Retained<ProtocolObject<dyn MTLFunction>>> {
    match ps {
        Some(ps) => function(device, ps),
        None => shader::compile_source(device, b"fragment void doors_nothing() {}")?
            .newFunctionWithName(&NSString::from_str("doors_nothing"))
            .ok_or(Error::Create("empty fragment function")),
    }
}

impl Device {
    /// `CreateGraphicsPipelineState`.
    pub fn graphics_pipeline(&self, desc: &GraphicsPipelineDesc) -> Result<GraphicsPipeline> {
        if let Some(gs) = desc.geometry {
            return self.geometry_pipeline(desc, gs);
        }
        let vs = function(self.mtl(), desc.vs)?;
        let pd = MTLRenderPipelineDescriptor::new();
        pd.setVertexFunction(Some(&vs));
        if let Some(ps) = desc.ps {
            let ps = function(self.mtl(), ps)?;
            pd.setFragmentFunction(Some(&ps));
        }
        pd.setVertexDescriptor(Some(&*vertex_descriptor(&vs, &desc.input_layout)?));
        color_attachments(&pd.colorAttachments(), desc)?;
        if let Some(format) = depth_format(desc)? {
            pd.setDepthAttachmentPixelFormat(format);
            if has_stencil_format(format) {
                pd.setStencilAttachmentPixelFormat(format);
            }
        }
        pd.setRasterSampleCount(desc.sample_count.max(1) as usize);
        if desc.rasterizer.alpha_to_coverage {
            pd.setAlphaToCoverageEnabled(true);
        }
        let class = match desc.topology_type {
            1 => MTLPrimitiveTopologyClass::Point,
            2 => MTLPrimitiveTopologyClass::Line,
            _ => MTLPrimitiveTopologyClass::Triangle,
        };
        // SAFETY: a valid enum value.
        unsafe { pd.setInputPrimitiveTopology(class) };

        let state = self.mtl().newRenderPipelineStateWithDescriptor_error(&pd).map_err(|e| Error::Metal {
            what: "graphics pipeline",
            message: e.localizedDescription().to_string(),
        })?;
        self.finish_pipeline(desc, state, None)
    }

    /// A geometry shader pipeline, emulated as Metal Shader Converter does it: the vertex shader
    /// in the object stage with the stage-in function linked to it, the geometry shader as the
    /// mesh stage.
    fn geometry_pipeline(&self, desc: &GraphicsPipelineDesc, gs: &shader::GeometryShaders) -> Result<GraphicsPipeline> {
        let fail = |what: &'static str| {
            move |e: Retained<objc2_foundation::NSError>| {
                unsupported!("geometry pipeline: {what}: {}", e.localizedDescription());
                Error::Metal { what, message: e.localizedDescription().to_string() }
            }
        };
        let device = self.mtl();
        let constants = MTLFunctionConstantValues::new();
        let tessellation = objc2::runtime::Bool::NO;
        let size = gs.vertex_output_size as i32;
        // SAFETY: each value lives through the calls below and has the type named.
        unsafe {
            constants.setConstantValue_type_withName(
                std::ptr::NonNull::from(&tessellation).cast(),
                MTLDataType::Bool,
                &NSString::from_str("tessellationEnabled"),
            );
            constants.setConstantValue_type_withName(
                std::ptr::NonNull::from(&size).cast(),
                MTLDataType::Int,
                &NSString::from_str("vertex_shader_output_size_fc"),
            );
        }
        let vertex_lib = shader::load_library(device, &gs.vertex.metallib)?;
        // Named after the shader's own DXIL entry point, which D3D12 never names.
        let names = vertex_lib.functionNames();
        let name = names
            .iter()
            .find(|n| n.to_string().ends_with(".dxil_irconverter_object_shader"))
            .ok_or(Error::Create("object function"))?;
        let object = vertex_lib.newFunctionWithName_constantValues_error(&name, &constants).map_err(fail("object function"))?;
        let geometry_lib = shader::load_library(device, &gs.geometry.metallib)?;
        let mesh = geometry_lib
            .newFunctionWithName_constantValues_error(&NSString::from_str(&gs.geometry.entry), &constants)
            .map_err(fail("mesh function"))?;
        let stage_in_lib = shader::load_library(device, &gs.stage_in)?;
        let name = stage_in_lib.functionNames().firstObject().ok_or(Error::Create("stage-in function"))?;
        let stage_in = stage_in_lib.newFunctionWithName(&name).ok_or(Error::Create("stage-in function"))?;

        let md = MTLMeshRenderPipelineDescriptor::new();
        let fragment = mesh_fragment(device, desc.ps)?;
        // SAFETY: functions from the converter's libraries, of the stages they're set as.
        unsafe {
            md.setObjectFunction(Some(&object));
            md.setMeshFunction(Some(&mesh));
            md.setFragmentFunction(Some(&fragment));
            md.setRasterSampleCount(desc.sample_count.max(1) as usize);
            if desc.rasterizer.alpha_to_coverage {
                md.setAlphaToCoverageEnabled(true);
            }
        }
        let linked = MTLLinkedFunctions::new();
        linked.setFunctions(Some(&objc2_foundation::NSArray::from_retained_slice(&[stage_in])));
        md.setObjectLinkedFunctions(Some(&linked));
        color_attachments(&md.colorAttachments(), desc)?;
        if let Some(format) = depth_format(desc)? {
            md.setDepthAttachmentPixelFormat(format);
            if has_stencil_format(format) {
                md.setStencilAttachmentPixelFormat(format);
            }
        }
        let state = device
            .newRenderPipelineStateWithMeshDescriptor_options_reflection_error(&md, MTLPipelineOption::None, None)
            .map_err(fail("geometry pipeline"))?;
        let draw = GeometryDraw { vertex_size: gs.vertex_output_size, max_input_primitives: gs.max_input_primitives, gs_instances: gs.instances, tessellation: None };
        self.finish_pipeline(desc, state, Some(draw))
    }

    /// A pipeline with hull and domain shaders, emulated as `IRRuntimeNewGeometryTessellationEmulationPipeline`
    /// builds one: the vertex shader in the object stage, with the stage-in function and the
    /// hull shader linked into it; the converter's pass-through mesh function, with the
    /// tessellator and the domain shader linked into it; the pixel shader as usual.
    pub fn tessellation_pipeline(&self, desc: &GraphicsPipelineDesc, ts: &shader::TessellationShaders) -> Result<GraphicsPipeline> {
        let fail = |what: &'static str| {
            move |e: Retained<objc2_foundation::NSError>| {
                unsupported!("tessellation pipeline: {what}: {}", e.localizedDescription());
                Error::Metal { what, message: e.localizedDescription().to_string() }
            }
        };
        let device = self.mtl();
        let named = |lib: &ProtocolObject<dyn objc2_metal::MTLLibrary>, want: &str| {
            let names = lib.functionNames();
            names.iter().find(|n| n.to_string() == want || n.to_string().ends_with(want)).map(|n| n.to_string())
        };
        let stage_in_lib = shader::load_library(device, &ts.stage_in)?;
        let name = stage_in_lib.functionNames().firstObject().ok_or(Error::Create("stage-in function"))?;
        let stage_in = stage_in_lib.newFunctionWithName(&name).ok_or(Error::Create("stage-in function"))?;

        // The vertex shader, told a tessellation stage follows.
        let enabled = objc2::runtime::Bool::YES;
        let vertex_constants = MTLFunctionConstantValues::new();
        // SAFETY: the value lives through the call and is the type named.
        unsafe {
            vertex_constants.setConstantValue_type_withName(
                std::ptr::NonNull::from(&enabled).cast(),
                MTLDataType::Bool,
                &NSString::from_str("tessellationEnabled"),
            );
        }
        let vertex_lib = shader::load_library(device, &ts.vertex.metallib)?;
        let name = named(&vertex_lib, ".dxil_irconverter_object_shader").ok_or(Error::Create("object function"))?;
        let object =
            vertex_lib.newFunctionWithName_constantValues_error(&NSString::from_str(&name), &vertex_constants).map_err(fail("object function"))?;

        // The hull library holds the hull shader (both phases) and the tessellator.
        let size = ts.vertex_output_size as i32;
        let max_factor = ts.max_tessellation_factor;
        let hull_constants = MTLFunctionConstantValues::new();
        // SAFETY: as above.
        unsafe {
            hull_constants.setConstantValue_type_withName(
                std::ptr::NonNull::from(&size).cast(),
                MTLDataType::Int,
                &NSString::from_str("vertex_shader_output_size_fc"),
            );
            hull_constants.setConstantValue_type_withName(
                std::ptr::NonNull::from(&max_factor).cast(),
                MTLDataType::Float,
                &NSString::from_str("max_tessellation_factor_fc"),
            );
        }
        let hull_lib = shader::load_library(device, &ts.hull)?;
        let hull = hull_lib
            .newFunctionWithName_constantValues_error(&NSString::from_str("irconverter_hull_shader"), &hull_constants)
            .map_err(fail("hull function"))?;
        let tessellator = hull_lib
            .newFunctionWithName_constantValues_error(&NSString::from_str("irconverter_tessellator"), &hull_constants)
            .map_err(fail("tessellator function"))?;

        let domain_lib = shader::load_library(device, &ts.domain)?;
        let domain = domain_lib.newFunctionWithName(&NSString::from_str("irconverter_dxil_domain_shader")).ok_or(Error::Create("domain function"))?;
        let passthrough = match ts.output_primitive {
            1 => "irconverter_domain_shader_point_passthrough",
            2 => "irconverter_domain_shader_line_passthrough",
            _ => "irconverter_domain_shader_triangle_passthrough",
        };
        let mesh = domain_lib.newFunctionWithName(&NSString::from_str(passthrough)).ok_or(Error::Create("pass-through mesh function"))?;

        let md = MTLMeshRenderPipelineDescriptor::new();
        let fragment = mesh_fragment(device, desc.ps)?;
        // SAFETY: functions from the converter's libraries, of the stages they're set as.
        unsafe {
            md.setObjectFunction(Some(&object));
            md.setMeshFunction(Some(&mesh));
            md.setFragmentFunction(Some(&fragment));
            md.setRasterSampleCount(desc.sample_count.max(1) as usize);
            if desc.rasterizer.alpha_to_coverage {
                md.setAlphaToCoverageEnabled(true);
            }
        }
        let object_linked = MTLLinkedFunctions::new();
        object_linked.setFunctions(Some(&objc2_foundation::NSArray::from_retained_slice(&[stage_in, hull])));
        md.setObjectLinkedFunctions(Some(&object_linked));
        let mesh_linked = MTLLinkedFunctions::new();
        mesh_linked.setFunctions(Some(&objc2_foundation::NSArray::from_retained_slice(&[tessellator, domain])));
        md.setMeshLinkedFunctions(Some(&mesh_linked));
        color_attachments(&md.colorAttachments(), desc)?;
        if let Some(format) = depth_format(desc)? {
            md.setDepthAttachmentPixelFormat(format);
            if has_stencil_format(format) {
                md.setStencilAttachmentPixelFormat(format);
            }
        }
        let state = device
            .newRenderPipelineStateWithMeshDescriptor_options_reflection_error(&md, MTLPipelineOption::None, None)
            .map_err(fail("tessellation pipeline"))?;
        let draw = GeometryDraw {
            vertex_size: ts.vertex_output_size,
            max_input_primitives: ts.max_input_primitives_per_mesh_threadgroup,
            gs_instances: 1,
            tessellation: Some(TessellationDraw {
                output_primitive: ts.output_primitive,
                patches_per_object_threadgroup: ts.max_patches_per_object_threadgroup,
                control_points: ts.input_control_points,
                threads_per_patch: ts.object_threads_per_patch,
                tables: self.tessellator_tables().ok_or(Error::Create("tessellator tables"))?,
            }),
        };
        self.finish_pipeline(desc, state, Some(draw))
    }

    fn finish_pipeline(
        &self,
        desc: &GraphicsPipelineDesc,
        state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
        geometry: Option<GeometryDraw>,
    ) -> Result<GraphicsPipeline> {
        let depth_stencil = match desc.depth_format {
            Some(_) => Some(depth_stencil_state(self.mtl(), &desc.depth_stencil)?),
            None => None,
        };
        let r = &desc.rasterizer;
        Ok(GraphicsPipeline {
            state,
            depth_stencil,
            cull: state::cull(r.cull).unwrap_or_else(|| {
                invalid!("cull mode {}: culling nothing", r.cull);
                MTLCullMode::None
            }),
            winding: if r.front_counter_clockwise { MTLWinding::CounterClockwise } else { MTLWinding::Clockwise },
            fill: state::fill(r.fill).unwrap_or_else(|| {
                invalid!("fill mode {}: filling solid", r.fill);
                MTLTriangleFillMode::Fill
            }),
            depth_bias: [r.depth_bias as f32, r.slope_scaled_depth_bias, r.depth_bias_clamp],
            clip: if r.depth_clip { MTLDepthClipMode::Clip } else { MTLDepthClipMode::Clamp },
            draw_params: desc.vs.needs_draw_params,
            geometry,
            samples: desc.sample_count.max(1) as usize,
            label: None,
        })
    }
}

impl GraphicsState {
    /// The size and sample count a pass with no attachments needs for the current viewports,
    /// scissors and pipeline.
    fn empty_pass_size(&self) -> (usize, usize, usize) {
        let mut size = (0usize, 0usize);
        for v in &self.viewports {
            size.0 = size.0.max((v.originX + v.width).ceil().max(0.0) as usize);
            size.1 = size.1.max((v.originY + v.height).ceil().max(0.0) as usize);
        }
        for r in &self.scissors {
            size.0 = size.0.max(r.x + r.width);
            size.1 = size.1.max(r.y + r.height);
        }
        // Metal's largest render target.
        let (w, h) = (size.0.min(16384), size.1.min(16384));
        (w, h, self.pipeline.as_ref().map_or(1, |p| p.samples))
    }
}

fn has_stencil_format(format: MTLPixelFormat) -> bool {
    matches!(format, MTLPixelFormat::Depth32Float_Stencil8 | MTLPixelFormat::X32_Stencil8 | MTLPixelFormat::Depth24Unorm_Stencil8)
}

fn depth_format(desc: &GraphicsPipelineDesc) -> Result<Option<MTLPixelFormat>> {
    let Some(depth) = desc.depth_format else { return Ok(None) };
    let Some(info) = format::translate(depth) else {
        unsupported!("depth target format DXGI {depth}");
        return Err(Error::Create("depth target in this DXGI format"));
    };
    Ok(Some(info.metal.to_metal()))
}

/// Render target formats and blending, the same for both kinds of render pipeline.
fn color_attachments(list: &MTLRenderPipelineColorAttachmentDescriptorArray, desc: &GraphicsPipelineDesc) -> Result<()> {
    if desc.render_targets.len() > 8 {
        invalid!("pipeline with {} render targets (D3D12 allows 8)", desc.render_targets.len());
        return Err(Error::Create("pipeline with more than 8 render targets"));
    }
    for (i, &rt) in desc.render_targets.iter().enumerate() {
        // An unused slot between used ones.
        if rt == 0 {
            continue;
        }
        let Some(info) = format::translate(rt) else {
            unsupported!("render target format DXGI {rt}");
            return Err(Error::Create("render target in this DXGI format"));
        };
        // SAFETY: at most 8, checked above.
        let ca = unsafe { list.objectAtIndexedSubscript(i) };
        ca.setPixelFormat(info.metal.to_metal());
        let b = desc.blend.get(i).copied().unwrap_or_default();
        ca.setWriteMask(write_mask(b.write_mask));
        if b.enable {
            let factor = |v| state::blend_factor(v).ok_or(Error::Create("pipeline with this blend factor"));
            let op = |v| state::blend_op(v).ok_or(Error::Create("pipeline with this blend op"));
            ca.setBlendingEnabled(true);
            ca.setSourceRGBBlendFactor(factor(b.src)?);
            ca.setDestinationRGBBlendFactor(factor(b.dst)?);
            ca.setRgbBlendOperation(op(b.op)?);
            ca.setSourceAlphaBlendFactor(factor(b.src_alpha)?);
            ca.setDestinationAlphaBlendFactor(factor(b.dst_alpha)?);
            ca.setAlphaBlendOperation(op(b.op_alpha)?);
        }
    }
    Ok(())
}

/// The vertex descriptor for an input layout: the attributes the converted vertex function
/// declares, from buffers at their input slots, with strides given at draw time.
fn vertex_descriptor(vs: &ProtocolObject<dyn MTLFunction>, input_layout: &[InputElement]) -> Result<Retained<MTLVertexDescriptor>> {
    // The converted vertex shader declares one stage-in attribute per input semantic.
    let mut attributes = std::collections::HashMap::new();
    if let Some(list) = vs.vertexAttributes() {
        for a in list.iter() {
            attributes.insert(a.name().to_string().to_lowercase(), a.attributeIndex());
        }
    }
    let vd = MTLVertexDescriptor::new();
    let mut next_offset = [0u32; 32];
    let mut used_slots = [None::<(bool, u32)>; 32];
    for e in input_layout {
        let Some(format) = vertex_format(e.format) else {
            unsupported!("input layout: vertex format DXGI {} ({}{})", e.format, e.semantic, e.semantic_index);
            return Err(Error::Create("input layout with this vertex format"));
        };
        let slot = e.slot as usize;
        // Metal has 31 buffer slots and vertex buffers start at slot 6.
        if VERTEX_BUFFER_SLOT + slot >= 31 {
            return Err(Error::Create("input layout with an input slot past 24"));
        }
        let offset = if e.offset == APPEND_ALIGNED { next_offset[slot].next_multiple_of(4) } else { e.offset };
        next_offset[slot] = offset + vertex_size(format);
        let name = format!("{}{}", e.semantic.to_lowercase(), e.semantic_index);
        // Elements the shader doesn't read are legal in D3D12 and simply skipped, and so is
        // their buffer when nothing else reads from it (Metal rejects a layout no attribute uses).
        let Some(&index) = attributes.get(&name) else { continue };
        used_slots[slot] = Some((e.per_instance, e.step_rate));
        // SAFETY: the index is one the vertex function declares, so it's within Metal's 31.
        let attr = unsafe { vd.attributes().objectAtIndexedSubscript(index) };
        attr.setFormat(format);
        // SAFETY: plain property setters with values validated above.
        unsafe {
            attr.setOffset(offset as usize);
            attr.setBufferIndex(VERTEX_BUFFER_SLOT + slot);
        }
    }
    for (slot, used) in used_slots.iter().enumerate() {
        let Some((per_instance, step_rate)) = *used else { continue };
        // SAFETY: checked against Metal's 31 buffer slots above.
        let layout = unsafe { vd.layouts().objectAtIndexedSubscript(VERTEX_BUFFER_SLOT + slot) };
        // SAFETY: plain property setters.
        unsafe {
            layout.setStride(STRIDE_DYNAMIC);
            if per_instance {
                layout.setStepFunction(MTLVertexStepFunction::PerInstance);
                layout.setStepRate(step_rate.max(1) as usize);
            } else {
                layout.setStepFunction(MTLVertexStepFunction::PerVertex);
            }
        }
    }
    Ok(vd)
}

/// A render target for [`CommandList::begin_render_pass`]: cleared to `clear`, or loaded.
pub struct RenderTarget<'a> {
    pub texture: &'a Texture,
    pub clear: Option<[f64; 4]>,
}

/// A depth-stencil view for [`CommandList::begin_render_pass`] (`ClearDepthStencilView` folded
/// into its load actions).
pub struct DepthTarget<'a> {
    pub texture: &'a Texture,
    pub clear_depth: Option<f64>,
    pub clear_stencil: Option<u8>,
}

/// A `D3D12_VIEWPORT`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Viewport {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
    pub min_depth: f64,
    pub max_depth: f64,
}

/// A `D3D12_RECT` scissor (left, top, right, bottom).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

/// `kIRArgumentBufferDrawArgumentsBindPoint` / `kIRArgumentBufferUniformsBindPoint`: where
/// converted vertex shaders read SV_VertexID / SV_InstanceID bases and the index type.
const DRAW_ARGUMENTS_SLOT: usize = 4;
const DRAW_UNIFORMS_SLOT: usize = 5;
/// `kIRRuntimeTessellatorTablesBindPoint`: input slot 1's vertex buffer for plain pipelines.
const TESSELLATOR_TABLES_SLOT: usize = 7;

type Tex = Retained<ProtocolObject<dyn MTLTexture>>;

/// A clear waiting to become a load action.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Clear {
    Color([f64; 4]),
    DepthStencil { depth: Option<f64>, stencil: Option<u8> },
}

/// Graphics state D3D12 keeps across `OMSetRenderTargets`, which Metal resets with every render
/// encoder: kept here and replayed when a pass opens.
///
/// Passes open lazily, at the first draw after the render targets change. Clears wait in
/// `pending` until then and become the pass's load actions. That's free on Apple's tile-based
/// GPUs, where a clear as a separate pass would cost a full write and read of the target.
#[derive(Default)]
pub(crate) struct GraphicsState {
    /// By slot; `None` where `OMSetRenderTargets` had a null view.
    targets: Vec<Option<Tex>>,
    /// Each target's 3D slices ([`Texture::with_planes`]).
    planes: Vec<(u32, u32)>,
    depth: Option<Tex>,
    pending: Vec<(Tex, Clear)>,
    /// `DiscardResource`s for the next pass: a texture's address and the D3D12 subresources
    /// discarded (first, count; `u32::MAX` count for all). That pass doesn't load them.
    pub(crate) discards: Vec<(usize, u32, u32)>,
    /// The next draw needs a new pass: targets changed, or a clear hit an attached target.
    pub(crate) pass_dirty: bool,
    pub(crate) pipeline: Option<GraphicsPipeline>,
    viewports: Vec<MTLViewport>,
    scissors: Vec<MTLScissorRect>,
    /// The open pass has no attachments (D3D12 UAV-only rasterization): its width, height and
    /// sample count, which the viewports, scissors and pipeline must fit.
    empty_pass: Option<(usize, usize, usize)>,
    stencil_ref: u32,
    blend_factor: [f32; 4],
    /// An occlusion query heap's results buffer, attached when a pass opens.
    pub(crate) visibility: Option<Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>>,
    /// The running occlusion query: mode and offset in `visibility`.
    pub(crate) visibility_mode: Option<(objc2_metal::MTLVisibilityResultMode, u64)>,
    /// `IASetPrimitiveTopology`'s `D3D_PRIMITIVE_TOPOLOGY`, which emulated geometry draws need
    /// in full (adjacency included).
    topology: u32,
    /// `IASetVertexBuffers`, as emulated geometry pipelines read them: their stage-in function
    /// takes every input slot's address, size and stride from one table at slot 6
    /// (`IRRuntimeVertexBuffers`), where other pipelines take input slot 0's buffer.
    vertex_buffers: [VertexBuffer; 31],
    /// Input slots up to the highest bound.
    vertex_buffer_count: usize,
    /// Slot 6 of the argument table holds that table, not input slot 0's buffer.
    slot0_replaced: bool,
    /// Slot 7 (input slot 1's buffer) holds the tessellator tables instead.
    slot1_replaced: bool,
    /// The bound root signature's parameters, for the debugging probe.
    pub(crate) root_description: Option<std::sync::Arc<str>>,
}

/// `IRRuntimeVertexBuffer`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct VertexBuffer {
    address: u64,
    length: u32,
    stride: u32,
}

/// Layers a render target has for layered rendering (1 when it isn't layered).
/// Whether every subresource of attachment `t` (its depth slices `planes`) in D3D12 plane
/// `plane` is covered by one of `discards`.
fn discarded(discards: &[(usize, u32, u32)], t: &ProtocolObject<dyn MTLTexture>, planes: (u32, u32), plane: u32) -> bool {
    if discards.is_empty() {
        return false;
    }
    let addr = |t: &ProtocolObject<dyn MTLTexture>| t as *const _ as *const () as usize;
    let (base, level, first_slice, slices) = match t.parentTexture() {
        Some(p) => (p, t.parentRelativeLevel(), t.parentRelativeSlice(), t.arrayLength().max(1)),
        None => (objc2::Message::retain(t), 0, 0, t.arrayLength().max(1)),
    };
    let root = addr(&base);
    let mips = base.mipmapLevelCount().max(1);
    let total = match base.textureType() {
        MTLTextureType::TypeCube | MTLTextureType::TypeCubeArray => base.arrayLength().max(1) * 6,
        MTLTextureType::Type3D => 1,
        _ => base.arrayLength().max(1),
    };
    let _ = planes;
    let slices = if base.textureType() == MTLTextureType::Type3D { 0..1 } else { first_slice..first_slice + slices };
    let mut subs = slices.map(|s| (level + s * mips + plane as usize * mips * total) as u64);
    subs.all(|sub| {
        discards.iter().any(|&(r, first, count)| r == root && (count == u32::MAX || (u64::from(first)..u64::from(first) + u64::from(count)).contains(&sub)))
    })
}

/// Whether attachment `t` (a texture or a view of one; `planes` its 3D depth slices) is, or
/// covers, D3D12 subresource `sub` (`u32::MAX`: any) of the texture at `root`.
fn attachment_covers(t: &ProtocolObject<dyn MTLTexture>, planes: (u32, u32), root: usize, sub: u32) -> bool {
    let addr = |t: &ProtocolObject<dyn MTLTexture>| t as *const _ as *const () as usize;
    let (base, level, first_slice, slices) = match t.parentTexture() {
        Some(p) => (p, t.parentRelativeLevel(), t.parentRelativeSlice(), t.arrayLength().max(1)),
        None => (objc2::Message::retain(t), 0, 0, 1),
    };
    if addr(&base) != root {
        return false;
    }
    if sub == u32::MAX {
        return true;
    }
    let mips = base.mipmapLevelCount().max(1);
    let total = match base.textureType() {
        MTLTextureType::TypeCube | MTLTextureType::TypeCubeArray => base.arrayLength().max(1) * 6,
        MTLTextureType::Type3D => 1,
        _ => base.arrayLength().max(1),
    };
    let sub = sub as usize;
    let (mip, slice) = (sub % mips, (sub / mips) % total);
    if base.textureType() == MTLTextureType::Type3D {
        // A 3D texture's subresources are its mips; the attachment's depth slices are all in one.
        let _ = planes;
        return mip == level;
    }
    mip == level && (first_slice..first_slice + slices).contains(&slice)
}

fn target_layers(tex: &ProtocolObject<dyn MTLTexture>, planes: u32) -> usize {
    match tex.textureType() {
        MTLTextureType::Type2DArray | MTLTextureType::Type2DMultisampleArray => tex.arrayLength(),
        MTLTextureType::TypeCube => 6,
        MTLTextureType::TypeCubeArray => 6 * tex.arrayLength(),
        MTLTextureType::Type3D => (planes as usize).min(tex.depth()),
        _ => 1,
    }
}

fn has_stencil(tex: &ProtocolObject<dyn MTLTexture>) -> bool {
    matches!(tex.pixelFormat(), MTLPixelFormat::Depth32Float_Stencil8 | MTLPixelFormat::X32_Stencil8)
}

fn same(a: &Tex, b: &ProtocolObject<dyn MTLTexture>) -> bool {
    std::ptr::eq(&**a, b)
}

impl CommandList {
    fn render(&self) -> &ProtocolObject<dyn MTL4RenderCommandEncoder> {
        self.render.as_deref().expect("a draw outside a render pass")
    }

    /// `OMSetRenderTargets` with `ClearRenderTargetView` / `ClearDepthStencilView` for any
    /// targets given a clear value, and the pass opened now rather than at the next draw.
    pub fn begin_render_pass(&mut self, targets: &[RenderTarget], depth: Option<&DepthTarget>) {
        let rts: Vec<&Texture> = targets.iter().map(|t| t.texture).collect();
        self.set_render_targets(&rts, depth.map(|d| d.texture));
        for t in targets {
            if let Some([r, g, b, a]) = t.clear {
                self.clear_render_target(t.texture, [r as f32, g as f32, b as f32, a as f32]);
            }
        }
        if let Some(d) = depth
            && (d.clear_depth.is_some() || d.clear_stencil.is_some())
        {
            self.clear_depth_stencil(d.texture, d.clear_depth.map(|v| v as f32), d.clear_stencil);
        }
        self.ensure_pass();
    }

    /// `OMSetRenderTargets`.
    pub fn set_render_targets(&mut self, targets: &[&Texture], depth: Option<&Texture>) {
        let slots: Vec<_> = targets.iter().map(|t| Some(*t)).collect();
        self.set_render_target_slots(&slots, depth);
    }

    /// `OMSetRenderTargets` where slots may be empty (null views): later targets keep their
    /// slots, which is where the pipeline's shader writes them.
    pub fn set_render_target_slots(&mut self, targets: &[Option<&Texture>], depth: Option<&Texture>) {
        let used = targets.iter().rposition(Option::is_some).map_or(0, |i| i + 1);
        let targets = &targets[..used];
        let g = &mut self.graphics;
        let unchanged = g.targets.len() == targets.len()
            && g.targets.iter().zip(targets).all(|(a, b)| match (a, b) {
                (Some(a), Some(b)) => same(a, b.metal()),
                (None, None) => true,
                _ => false,
            })
            && g.planes.iter().zip(targets).all(|(a, b)| b.is_none_or(|b| *a == b.planes))
            && match (&g.depth, depth) {
                (None, None) => true,
                (Some(a), Some(b)) => same(a, b.metal()),
                _ => false,
            };
        if unchanged {
            return;
        }
        if targets.len() > 8 {
            invalid!("OMSetRenderTargets with {} targets (D3D12 allows 8): the rest ignored", targets.len());
        }
        g.targets = targets.iter().take(8).map(|t| t.map(|t| t.texture.clone())).collect();
        g.planes = targets.iter().take(8).map(|t| t.map_or((0, 1), |t| t.planes)).collect();
        g.depth = depth.map(|d| d.texture.clone());
        g.pass_dirty = true;
    }

    /// `DiscardResource(resource, region)`: subresources `first..first + count` (`u32::MAX`
    /// count: all) of `texture` hold nothing worth keeping, so the next render pass doesn't
    /// load them from memory (games discard transient targets before drawing into them). Only
    /// the very next pass benefits; compute, copies and resolves in between cancel it, as they
    /// may write the texture. A discard of a target the open pass draws to is ignored.
    pub fn discard_resource(&mut self, texture: &Texture, first: u32, count: u32) {
        let root = texture.metal() as *const _ as *const () as usize;
        if self.render.is_some() && !self.graphics.pass_dirty && self.attached_subresource(root, u32::MAX) {
            return;
        }
        self.graphics.discards.push((root, first, count));
    }

    /// Whether any attachment of the open pass lives in bytes `start..end` of the Metal heap at
    /// address `heap`.
    pub(crate) fn attachments_overlap(&self, heap: usize, start: u64, end: u64) -> bool {
        let g = &self.graphics;
        use objc2_metal::MTLResource;
        g.targets.iter().flatten().chain(g.depth.iter()).any(|t| {
            let root = t.parentTexture().unwrap_or_else(|| objc2::Message::retain(&**t));
            root.heap().is_some_and(|h| {
                let (s, n) = (root.heapOffset() as u64, root.allocatedSize() as u64);
                &*h as *const _ as *const () as usize == heap && s < end && start < s + n
            })
        })
    }

    /// Whether D3D12 subresource `sub` (`u32::MAX`: all) of the texture at `root` (a Metal
    /// texture's address) is attached to the open pass, directly or through a view of it.
    pub(crate) fn attached_subresource(&self, root: usize, sub: u32) -> bool {
        let g = &self.graphics;
        let mut attachments = g.targets.iter().zip(g.planes.iter().copied()).filter_map(|(t, p)| Some((t.as_ref()?, p))).collect::<Vec<_>>();
        if let Some(d) = &g.depth {
            attachments.push((d, (0, 1)));
        }
        attachments.into_iter().any(|(t, planes)| attachment_covers(t, planes, root, sub))
    }

    fn attached(&self, tex: &ProtocolObject<dyn MTLTexture>) -> bool {
        let g = &self.graphics;
        g.targets.iter().flatten().any(|t| same(t, tex)) || g.depth.as_ref().is_some_and(|d| same(d, tex))
    }

    fn add_clear(&mut self, texture: &Texture, clear: Clear) {
        let tex = texture.metal();
        // A clear of a target the open pass draws to must land between draws: close the pass,
        // and the next draw opens one that starts with the clear.
        if self.render.is_some() && self.attached(tex) {
            self.end_render_pass();
            self.graphics.pass_dirty = true;
        }
        let pending = &mut self.graphics.pending;
        match pending.iter_mut().find(|(t, _)| same(t, tex)) {
            // Depth and stencil may be cleared by separate calls; both apply.
            Some((_, Clear::DepthStencil { depth, stencil })) if matches!(clear, Clear::DepthStencil { .. }) => {
                let Clear::DepthStencil { depth: d, stencil: s } = clear else { unreachable!() };
                *depth = d.or(*depth);
                *stencil = s.or(*stencil);
            }
            Some((_, old)) => *old = clear,
            None => pending.push((texture.texture.clone(), clear)),
        }
    }

    /// `ClearRenderTargetView` (whole view).
    pub fn clear_render_target(&mut self, texture: &Texture, [r, g, b, a]: [f32; 4]) {
        let color = [f64::from(r), f64::from(g), f64::from(b), f64::from(a)];
        self.add_clear(texture, Clear::Color(color));
    }

    /// `ClearDepthStencilView` (whole view): `None` leaves that plane alone.
    pub fn clear_depth_stencil(&mut self, texture: &Texture, depth: Option<f32>, stencil: Option<u8>) {
        let stencil = stencil.filter(|_| has_stencil(texture.metal()));
        self.add_clear(texture, Clear::DepthStencil { depth: depth.map(f64::from), stencil });
    }

    /// Clears no pass picked up, done as passes of their own. Runs before anything that may
    /// read the targets: compute work, `Close`, and resource barriers.
    #[track_caller]
    pub(crate) fn flush_clears(&mut self) {
        if self.graphics.pending.is_empty() {
            return;
        }
        self.end_render_pass();
        self.end_compute();
        for (tex, clear) in std::mem::take(&mut self.graphics.pending) {
            trace!("clear pass of its own (no draw picked it up): {clear:?}");
            let pass = MTL4RenderPassDescriptor::new();
            match clear {
                Clear::Color(c) => {
                    // SAFETY: attachment 0 always exists.
                    let ca = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
                    ca.setTexture(Some(&tex));
                    ca.setLoadAction(MTLLoadAction::Clear);
                    ca.setClearColor(MTLClearColor { red: c[0], green: c[1], blue: c[2], alpha: c[3] });
                    ca.setStoreAction(MTLStoreAction::Store);
                }
                Clear::DepthStencil { depth, stencil } => Self::depth_attachments(&pass, &tex, depth, stencil, (false, false)),
            }
            let enc = self.command_buffer().renderCommandEncoderWithDescriptor(&pass).expect("clear encoder");
        if crate::pass_stats::enabled() {
            crate::pass_stats::opened();
        }
            self.barrier.begin(&*enc, true);
            enc.endEncoding();
        }
        self.barrier.after_clears();
        self.graphics.pass_dirty = true;
    }

    fn depth_attachments(pass: &MTL4RenderPassDescriptor, tex: &Tex, depth: Option<f64>, stencil: Option<u8>, discarded: (bool, bool)) {
        let load = |discarded: bool| if discarded { MTLLoadAction::DontCare } else { MTLLoadAction::Load };
        let da = pass.depthAttachment();
        da.setTexture(Some(tex));
        match depth {
            Some(v) => {
                da.setLoadAction(MTLLoadAction::Clear);
                da.setClearDepth(v);
            }
            None => da.setLoadAction(load(discarded.0)),
        }
        da.setStoreAction(MTLStoreAction::Store);
        if has_stencil(tex) {
            let sa = pass.stencilAttachment();
            sa.setTexture(Some(tex));
            match stencil {
                Some(v) => {
                    sa.setLoadAction(MTLLoadAction::Clear);
                    sa.setClearStencil(u32::from(v));
                }
                None => sa.setLoadAction(load(discarded.1)),
            }
            sa.setStoreAction(MTLStoreAction::Store);
        }
    }

    /// Opens a pass for the current render targets if the next draw needs one. False when
    /// there are no targets at all (Metal can't draw then; D3D12 would rasterize to nothing).
    pub(crate) fn ensure_pass(&mut self) -> bool {
        let g = &self.graphics;
        let empty = (g.targets.is_empty() && g.depth.is_none()).then(|| g.empty_pass_size());
        if self.render.is_some() && !g.pass_dirty {
            match (g.empty_pass, empty) {
                (Some((w, h, n)), Some((want_w, want_h, want_n))) if want_w > w || want_h > h || want_n != n => {}
                _ => return true,
            }
        }
        if let Some((w, h, n)) = empty {
            if w == 0 || h == 0 {
                unsupported!("draw with no render target or depth target and no viewport: skipped");
                return false;
            }
            if crate::log::skipped("uavonly") {
                return false;
            }
            let label = g.pipeline.as_ref().and_then(|p| p.label.clone());
            unsupported!("debug: UAV-only pass {w}x{h}, {n} sample(s), pipeline {}", label.as_deref().unwrap_or("(unnamed)"));
        }
        self.end_render_pass();
        self.end_compute();
        let pass = MTL4RenderPassDescriptor::new();
        let take_clear = |pending: &mut Vec<(Tex, Clear)>, tex: &Tex| {
            let i = pending.iter().position(|(t, _)| same(t, tex))?;
            Some(pending.swap_remove(i).1)
        };
        let g = &mut self.graphics;
        // Layered rendering (SV_RenderTargetArrayIndex) to array and 3D targets: as many
        // layers as the smallest target has.
        let mut layers = usize::MAX;
        for (i, tex) in g.targets.iter().enumerate() {
            let Some(tex) = tex else { continue };
            // SAFETY: at most eight, as Metal allows.
            let ca = unsafe { pass.colorAttachments().objectAtIndexedSubscript(i) };
            ca.setTexture(Some(tex));
            let (first, count) = g.planes[i];
            layers = layers.min(target_layers(tex, count));
            if tex.textureType() == MTLTextureType::Type3D {
                if count == 1 {
                    ca.setDepthPlane(first as usize);
                } else if first != 0 {
                    unsupported!("layered rendering to 3D slices from {first}: from 0");
                }
            }
            match take_clear(&mut g.pending, tex) {
                Some(Clear::Color(c)) => {
                    ca.setLoadAction(MTLLoadAction::Clear);
                    ca.setClearColor(MTLClearColor { red: c[0], green: c[1], blue: c[2], alpha: c[3] });
                }
                // Discarded: its contents don't matter, so don't read them in.
                _ if discarded(&g.discards, tex, (first, count), 0) => ca.setLoadAction(MTLLoadAction::DontCare),
                _ => ca.setLoadAction(MTLLoadAction::Load),
            }
            ca.setStoreAction(MTLStoreAction::Store);
        }
        if let Some(tex) = &g.depth {
            let (depth, stencil) = match take_clear(&mut g.pending, tex) {
                Some(Clear::DepthStencil { depth, stencil }) => (depth, stencil),
                _ => (None, None),
            };
            let gone = (discarded(&g.discards, tex, (0, 1), 0), discarded(&g.discards, tex, (0, 1), 1));
            Self::depth_attachments(&pass, tex, depth, stencil, gone);
            layers = layers.min(target_layers(tex, 1));
        }
        if layers > 1 && layers != usize::MAX {
            pass.setRenderTargetArrayLength(layers);
        }
        // UAV-only rasterization: a pass with no attachments, as large as the viewports and
        // scissors reach, at the pipeline's sample count.
        g.empty_pass = empty;
        if let Some((w, h, n)) = empty {
            pass.setRenderTargetWidth(w);
            pass.setRenderTargetHeight(h);
            // SAFETY: a sample count the pipeline was made with (1, 2, 4 or 8).
            unsafe { pass.setDefaultRasterSampleCount(n) };
        }
        // Discards are for the pass right after them only.
        g.discards.clear();
        if let Some(v) = &g.visibility {
            // SAFETY: an occlusion heap's buffer, resident.
            unsafe { pass.setVisibilityResultBuffer(Some(v)) };
        }
        g.pass_dirty = false;
        trace!("render pass: {} target(s), depth {}", g.targets.len(), g.depth.is_some());
        let enc = self.command_buffer().renderCommandEncoderWithDescriptor(&pass).expect("render encoder");
        if crate::pass_stats::enabled() {
            crate::pass_stats::opened();
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            for t in &self.graphics.targets {
                let Some(t) = t else {
                    0usize.hash(&mut h);
                    continue;
                };
                (&**t as *const _ as *const () as usize).hash(&mut h);
            }
            self.graphics.planes.hash(&mut h);
            self.graphics.depth.as_ref().map(|d| &**d as *const _ as *const () as usize).hash(&mut h);
            self.pass_key = h.finish();
            if let Some((key, at)) = self.last_end.take()
                && key == self.pass_key
            {
                crate::pass_stats::reopened(at);
            }
        }
        // Object and mesh too, for emulated geometry pipelines.
        enc.setArgumentTable_atStages(
            &self.render_table,
            MTLRenderStages::Vertex | MTLRenderStages::Fragment | MTLRenderStages::Object | MTLRenderStages::Mesh,
        );
        self.barrier.begin(&*enc, true);
        // Replay the state D3D12 keeps and a new encoder lacks.
        let g = &self.graphics;
        if let Some(p) = &g.pipeline {
            Self::apply_pipeline(&enc, p);
        }
        if !g.viewports.is_empty() {
            Self::apply_viewports(&enc, &g.viewports);
        }
        if !g.scissors.is_empty() {
            Self::apply_scissors(&enc, &g.scissors);
        }
        enc.setStencilReferenceValue(g.stencil_ref);
        if let Some((mode, offset)) = g.visibility_mode {
            // SAFETY: inside the pass's visibility buffer.
            unsafe { enc.setVisibilityResultMode_offset(mode, offset as usize) };
        }
        let [r, gr, b, a] = g.blend_factor;
        enc.setBlendColorRed_green_blue_alpha(r, gr, b, a);
        self.render = Some(enc);
        true
    }

    fn apply_pipeline(enc: &ProtocolObject<dyn MTL4RenderCommandEncoder>, pipeline: &GraphicsPipeline) {
        enc.setRenderPipelineState(&pipeline.state);
        enc.setCullMode(pipeline.cull);
        enc.setFrontFacingWinding(pipeline.winding);
        enc.setTriangleFillMode(pipeline.fill);
        enc.setDepthClipMode(pipeline.clip);
        let [bias, slope, clamp] = pipeline.depth_bias;
        enc.setDepthBias_slopeScale_clamp(bias, slope, clamp);
        if let Some(ds) = &pipeline.depth_stencil {
            enc.setDepthStencilState(Some(ds));
        }
    }

    fn apply_viewports(enc: &ProtocolObject<dyn MTL4RenderCommandEncoder>, list: &[MTLViewport]) {
        let first = std::ptr::NonNull::new(list.as_ptr().cast_mut()).expect("non-empty");
        // SAFETY: `list` holds `list.len()` viewports and outlives the call.
        unsafe { enc.setViewports_count(first, list.len()) };
    }

    fn apply_scissors(enc: &ProtocolObject<dyn MTL4RenderCommandEncoder>, list: &[MTLScissorRect]) {
        let first = std::ptr::NonNull::new(list.as_ptr().cast_mut()).expect("non-empty");
        // SAFETY: as above. Metal clamps rectangles to the render target itself.
        unsafe { enc.setScissorRects_count(first, list.len()) };
    }

    /// `ResolveSubresource` for colour: averages `src`'s samples into `dst`.
    ///
    /// A short pass of its own: it loads the samples and stores them resolved. Folding the
    /// resolve into the pass that drew them would save that load. But Metal fixes a pass's
    /// resolve texture when the pass begins, before the resolve call is seen.
    pub fn resolve_subresource(&mut self, dst: &crate::copy::Subresource, src: &crate::copy::Subresource) {
        if src.texture.metal().sampleCount() <= 1 {
            invalid!("ResolveSubresource from a texture that isn't multisampled: skipped");
            return;
        }
        trace!("ResolveSubresource(level {} slice {})", dst.level, dst.slice);
        self.flush_clears();
        self.end_render_pass();
        self.end_compute();
        self.graphics.discards.clear();
        let pass = MTL4RenderPassDescriptor::new();
        // SAFETY: attachment 0 always exists.
        let ca = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        ca.setTexture(Some(src.texture.metal()));
        ca.setLevel(src.level as usize);
        ca.setSlice(src.slice as usize);
        ca.setLoadAction(MTLLoadAction::Load);
        ca.setStoreAction(MTLStoreAction::MultisampleResolve);
        ca.setResolveTexture(Some(dst.texture.metal()));
        ca.setResolveLevel(dst.level as usize);
        ca.setResolveSlice(dst.slice as usize);
        let enc = self.command_buffer().renderCommandEncoderWithDescriptor(&pass).expect("resolve encoder");
        if crate::pass_stats::enabled() {
            crate::pass_stats::opened();
        }
        self.barrier.begin(&*enc, true);
        enc.endEncoding();
        self.graphics.pass_dirty = true;
    }

    /// `SetPipelineState` for a graphics pipeline.
    pub fn set_graphics_pipeline(&mut self, pipeline: &GraphicsPipeline) {
        if let Some(enc) = self.render.as_deref() {
            // A pass with no attachments has the sample count of the pipeline it opened for.
            if self.graphics.empty_pass.is_some_and(|(_, _, n)| n != pipeline.samples) {
                self.graphics.pass_dirty = true;
            } else {
                Self::apply_pipeline(enc, pipeline);
            }
        }
        trace!("SetPipelineState({})", pipeline.label.as_deref().unwrap_or("graphics"));
        self.draw_params = pipeline.draw_params;
        self.graphics.pipeline = Some(pipeline.clone());
    }

    /// `SetGraphicsRootSignature`: graphics root arguments start over in `rs`'s layout, with
    /// its static samplers in place.
    pub fn set_graphics_root_signature(&mut self, rs: &shader::RootSignatureObject) {
        if crate::probe::target().is_some() {
            self.graphics.root_description = Some(rs.description.clone());
        }
        let layout = rs.layout();
        self.set_root_layout_for(Bind::Graphics, layout.size as usize);
        if let (Some(offset), Some(address)) = (layout.static_samplers, rs.static_sampler_table()) {
            self.set_root_argument_address_for(Bind::Graphics, offset, address);
        }
    }

    /// `OMSetStencilRef`.
    pub fn set_stencil_ref(&mut self, value: u32) {
        self.graphics.stencil_ref = value;
        if let Some(enc) = self.render.as_deref() {
            enc.setStencilReferenceValue(value);
        }
    }

    /// `OMSetBlendFactor`.
    pub fn set_blend_factor(&mut self, factor: [f32; 4]) {
        self.graphics.blend_factor = factor;
        if let Some(enc) = self.render.as_deref() {
            let [r, g, b, a] = factor;
            enc.setBlendColorRed_green_blue_alpha(r, g, b, a);
        }
    }

    /// `IASetIndexBuffer` (`DXGI_FORMAT_R16_UINT` 57 or `R32_UINT` 42).
    pub fn set_index_buffer(&mut self, gpu_address: u64, len: usize, format: u32) {
        let ty = match format {
            57 => MTLIndexType::UInt16,
            42 => MTLIndexType::UInt32,
            other => {
                invalid!("index buffer format DXGI {other}: read as 32-bit");
                MTLIndexType::UInt32
            }
        };
        self.index = Some((gpu_address, len, ty));
    }

    /// Puts input slots 0 and 1's vertex buffers back where an emulated geometry or tessellation
    /// draw put its own tables, before a plain pipeline draws.
    pub(crate) fn restore_vertex_slots(&mut self) {
        for (slot, replaced) in [(0, &mut self.graphics.slot0_replaced), (1, &mut self.graphics.slot1_replaced)] {
            if std::mem::take(replaced) {
                let vb = self.graphics.vertex_buffers[slot];
                // SAFETY: the input slot's buffer, as `set_vertex_buffer_view` bound it.
                unsafe { self.render_table.setAddress_attributeStride_atIndex(vb.address, vb.stride as usize, VERTEX_BUFFER_SLOT + slot) };
            }
        }
    }

    /// `IASetPrimitiveTopology` (`D3D_PRIMITIVE_TOPOLOGY`).
    pub fn set_primitive_topology(&mut self, topology: u32) {
        self.graphics.topology = topology;
        self.primitive = state::topology(topology).unwrap_or_else(|| {
            // Patch lists (33-64) draw through tessellation pipelines, adjacency through
            // geometry pipelines; only plain pipelines fall back to triangles.
            if !(33..=64).contains(&topology) {
                unsupported!("primitive topology {topology} (adjacency): drawn as a triangle list without a geometry shader");
            }
            MTLPrimitiveType::Triangle
        });
    }

    /// `IASetVertexBuffers` for one input slot, with no size limit.
    pub fn set_vertex_buffer(&mut self, slot: usize, gpu_address: u64, stride: usize) {
        self.set_vertex_buffer_view(slot, gpu_address, u32::MAX, stride);
    }

    /// `IASetVertexBuffers` for one input slot (a `D3D12_VERTEX_BUFFER_VIEW`).
    pub fn set_vertex_buffer_view(&mut self, slot: usize, gpu_address: u64, size: u32, stride: usize) {
        if slot >= 31 - VERTEX_BUFFER_SLOT {
            invalid!("vertex buffer in input slot {slot}: ignored");
            return;
        }
        let g = &mut self.graphics;
        g.vertex_buffers[slot] = VertexBuffer { address: gpu_address, length: size, stride: stride as u32 };
        g.vertex_buffer_count = g.vertex_buffer_count.max(slot + 1);
        if slot == 0 {
            g.slot0_replaced = false;
        }
        if slot == 1 {
            g.slot1_replaced = false;
        }
        // SAFETY: the address comes from a resident buffer; D3D12 makes the app keep it alive.
        unsafe { self.render_table.setAddress_attributeStride_atIndex(gpu_address, stride, VERTEX_BUFFER_SLOT + slot) };
    }

    /// `RSSetViewports` (up to 16; shaders pick one with `SV_ViewportArrayIndex`).
    pub fn set_viewports(&mut self, viewports: &[Viewport]) {
        if viewports.len() > 16 {
            invalid!("{} viewports (D3D12 allows 16): the rest ignored", viewports.len());
        }
        let list: Vec<MTLViewport> = viewports
            .iter()
            .take(16)
            .map(|v| MTLViewport {
                originX: v.x,
                originY: v.y,
                width: v.width,
                height: v.height,
                znear: v.min_depth,
                zfar: v.max_depth,
            })
            .collect();
        if list.is_empty() {
            return;
        }
        if let Some(enc) = self.render.as_deref() {
            Self::apply_viewports(enc, &list);
        }
        self.graphics.viewports = list;
    }

    /// `RSSetScissorRects`. D3D12 rectangles are edges; negative or inverted ones clip everything.
    pub fn set_scissors(&mut self, rects: &[Rect]) {
        let list: Vec<MTLScissorRect> = rects
            .iter()
            .take(16)
            .map(|r| {
                let (left, top) = (r.left.max(0), r.top.max(0));
                MTLScissorRect {
                    x: left as usize,
                    y: top as usize,
                    width: (r.right - left).max(0) as usize,
                    height: (r.bottom - top).max(0) as usize,
                }
            })
            .collect();
        if list.is_empty() {
            return;
        }
        if let Some(enc) = self.render.as_deref() {
            Self::apply_scissors(enc, &list);
        }
        self.graphics.scissors = list;
    }

    /// Before each draw: this draw's root arguments, and the draw parameters a converted vertex
    /// shader reads when it uses SV_VertexID or SV_InstanceID.
    fn prepare_draw(&mut self, params: Option<(&[u32; 5], u16)>) -> bool {
        if !self.ensure_pass() {
            return false;
        }
        if let Some(address) = self.snapshot_root_arguments(Bind::Graphics) {
            // SAFETY: the snapshot lives in this list's resident ring.
            unsafe { self.render_table.setAddress_atIndex(address, TOP_LEVEL_SLOT) };
        }
        self.restore_vertex_slots();
        if let (true, Some((args, index_type))) = (self.draw_params, params) {
            let mut bytes = [0u8; 24];
            for (i, v) in args.iter().enumerate() {
                bytes[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
            }
            bytes[20..22].copy_from_slice(&index_type.to_le_bytes());
            let at = crate::metal4::ring(&mut self.ring).push(&bytes, 16);
            // SAFETY: both live in the resident ring.
            unsafe {
                self.render_table.setAddress_atIndex(at, DRAW_ARGUMENTS_SLOT);
                self.render_table.setAddress_atIndex(at + 20, DRAW_UNIFORMS_SLOT);
            }
        }
        true
    }

    /// `DrawInstanced`.
    pub fn draw(&mut self, vertices: usize, instances: usize, first_vertex: usize, first_instance: usize) {
        trace!("DrawInstanced({vertices}, {instances}, {first_vertex}, {first_instance})");
        let args = [vertices as u32, instances as u32, first_vertex as u32, first_instance as u32, 0];
        if self.predicate.is_some() && self.predicated(crate::indirect::IndirectArgument::Draw, &args[..4]) {
            return;
        }
        if let Some(g) = self.graphics.pipeline.as_ref().and_then(|p| p.geometry) {
            self.draw_geometry(g, &args, None);
            return;
        }
        if !self.prepare_draw(Some((&args, 0))) {
            return;
        }
        let primitive = self.primitive;
        // SAFETY: counts come from the app; Metal validates them against the bound buffers.
        unsafe {
            self.render().drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                primitive,
                first_vertex,
                vertices,
                instances,
                first_instance,
            )
        };
        self.crumb_draw("DrawInstanced", &args);
    }

    /// `DrawIndexedInstanced`.
    pub fn draw_indexed(&mut self, indices: usize, instances: usize, first_index: usize, base_vertex: i32, first_instance: usize) {
        if self.predicate.is_some()
            && self.index.is_some()
            && self.predicated(
                crate::indirect::IndirectArgument::DrawIndexed,
                &[indices as u32, instances as u32, first_index as u32, base_vertex as u32, first_instance as u32],
            )
        {
            return;
        }
        let (address, len, ty) = self.index.expect("DrawIndexedInstanced without an index buffer");
        let size = if ty == MTLIndexType::UInt16 { 2 } else { 4 };
        let offset = first_index * size;
        if offset + indices * size > len {
            // D3D12 reads zeros past the view; skipping the draw is the safe subset.
            invalid!("indexed draw reads past its index buffer view: skipped");
            return;
        }
        trace!("DrawIndexedInstanced({indices}, {instances}, {first_index}, {base_vertex}, {first_instance}) indices at {address:#x} predicated {}", self.predicate.is_some());
        let args = [indices as u32, instances as u32, first_index as u32, base_vertex as u32, first_instance as u32];
        if let Some(g) = self.graphics.pipeline.as_ref().and_then(|p| p.geometry) {
            self.draw_geometry(g, &args, Some((address, ty)));
            return;
        }
        // The IR index type is Metal's plus one (`IRMetalIndexToIRIndex`).
        if !self.prepare_draw(Some((&args, ty.0 as u16 + 1))) {
            return;
        }
        let primitive = self.primitive;
        // SAFETY: the range was checked against the index buffer view above.
        unsafe {
            self.render().drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferLength_instanceCount_baseVertex_baseInstance(
                primitive,
                indices,
                ty,
                address + offset as u64,
                len - offset,
                instances,
                base_vertex as isize,
                first_instance,
            )
        };
        self.crumb_draw("DrawIndexedInstanced", &args);
    }

    /// A breadcrumb for a draw: its arguments and pipeline.
    pub(crate) fn crumb_draw(&mut self, what: &str, args: &[u32; 5]) {
        if self.crumbs.is_none() {
            return;
        }
        let label = self.graphics.pipeline.as_ref().and_then(|p| p.label.clone());
        if let (Some(t), Some(l)) = (crate::probe::target(), label.as_deref())
            && l.contains(t)
        {
            if let Some(d) = &self.graphics.root_description {
                crate::unsupported!("probe: root signature {}", d.chars().take(1500).collect::<String>());
            }
            crate::probe::probe(l, self.root_bytes(Bind::Graphics));
        }
        let g = &self.graphics;
        let target = g.targets.iter().flatten().next().or(g.depth.as_ref()).map(|t| (t.width(), t.height()));
        let formats: Vec<String> =
            g.targets.iter().flatten().chain(g.depth.iter()).map(|t| format!("{:?}/{:?}", t.pixelFormat(), t.textureType())).collect();
        let viewport = g.viewports.first().map(|v| (v.width, v.height));
        let scissor = g.scissors.first().map(|r| (r.width, r.height));
        self.crumb(|| {
            format!(
                "{what}({args:?}) into {target:?} {formats:?} viewport {viewport:?} scissor {scissor:?} of {}",
                label.as_deref().unwrap_or("?")
            )
        });
    }
}

/// `IRRuntimeDrawInfo`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct DrawInfo {
    index_type: u16,
    primitive_topology: u8,
    threads_per_patch: u8,
    max_input_primitives_per_mesh_threadgroup: u16,
    object_threadgroup_vertex_stride: u16,
    mesh_threadgroup_primitive_stride: u16,
    gs_instance_count: u16,
    patches_per_object_threadgroup: u16,
    input_control_points_per_patch: u16,
    index_buffer: u64,
}

const _: () = assert!(size_of::<DrawInfo>() == 24 && size_of::<VertexBuffer>() == 16);

/// `D3D_PRIMITIVE_TOPOLOGY` to `IRRuntimePrimitiveType`, with its vertices per primitive and
/// the vertices consecutive primitives share (strips).
fn ir_primitive(topology: u32) -> Option<(u8, u32, u32)> {
    Some(match topology {
        1 => (0, 1, 0),  // point list
        2 => (1, 2, 0),  // line list
        3 => (2, 2, 1),  // line strip
        4 => (3, 3, 0),  // triangle list
        5 => (4, 3, 2),  // triangle strip
        10 => (5, 4, 0), // line list with adjacency
        11 => (7, 4, 3), // line strip with adjacency
        12 => (6, 6, 0), // triangle list with adjacency
        _ => return None,
    })
}

impl CommandList {
    /// A draw through an emulated geometry pipeline, as `IRRuntime4Draw(Indexed)PrimitivesGeometryEmulation`
    /// does it: object threadgroups run the vertex shader over batches of primitives, each
    /// handing its vertices to mesh threadgroups that run the geometry shader.
    ///
    /// `args` are D3D12's draw arguments (`IRRuntimeDrawParams`), `indexed` the index buffer.
    fn draw_geometry(&mut self, g: GeometryDraw, args: &[u32; 5], indexed: Option<(u64, MTLIndexType)>) {
        if let Some(t) = g.tessellation {
            self.draw_patches(g, t, args, indexed);
            return;
        }
        let (count, instances) = (args[0], args[1]);
        let Some((primitive, per_primitive, overlap)) = ir_primitive(self.graphics.topology) else {
            unsupported!("geometry shader draw with primitive topology {}: skipped", self.graphics.topology);
            return;
        };
        if count <= overlap || instances == 0 || crate::log::skipped("gs") || !self.ensure_pass() {
            return;
        }
        // Bound whether or not they changed: an earlier snapshot (for an indirect kernel, say)
        // can leave them clean but unbound.
        if let Some((address, _)) = self.current_root_arguments(Bind::Graphics) {
            // SAFETY: the snapshot lives in this list's resident ring.
            unsafe { self.render_table.setAddress_atIndex(address, TOP_LEVEL_SLOT) };
        }

        // The draw's batches, from the payload an object threadgroup can pass to its mesh
        // threadgroups (16 KB, 32 of it metadata) and Metal's limits.
        let max_in = g.max_input_primitives.max(1);
        let by_payload = ((16384 - 32) / g.vertex_size.max(1)) / per_primitive * per_primitive;
        let batch = (by_payload / per_primitive).min(1024 * max_in).min(256 / per_primitive).max(1);
        let stride = batch * per_primitive;
        let info = DrawInfo {
            // The IR index type is Metal's plus one; 0 is a draw without indices.
            index_type: indexed.map_or(0, |(_, ty)| ty.0 as u16 + 1),
            primitive_topology: primitive,
            threads_per_patch: per_primitive as u8,
            max_input_primitives_per_mesh_threadgroup: max_in as u16,
            object_threadgroup_vertex_stride: stride as u16,
            mesh_threadgroup_primitive_stride: max_in as u16,
            // Not the draw's instances, as Apple's runtime header has it: the object shader runs
            // for each of those, and multiplies by this, so N instances would draw N times each.
            gs_instance_count: g.gs_instances as u16,
            patches_per_object_threadgroup: batch as u16,
            input_control_points_per_patch: per_primitive as u16,
            index_buffer: indexed.map_or(0, |(address, _)| address),
        };
        let mut bytes = [0u8; 48];
        for (i, v) in args.iter().enumerate() {
            bytes[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        // SAFETY: plain old data, 24 bytes.
        bytes[24..].copy_from_slice(unsafe { std::slice::from_raw_parts((&raw const info).cast::<u8>(), 24) });
        let ring = crate::metal4::ring(&mut self.ring);
        let at = ring.push(&bytes, 16);
        let n = self.graphics.vertex_buffer_count.max(1);
        // SAFETY: plain old data.
        let table = unsafe { std::slice::from_raw_parts(self.graphics.vertex_buffers.as_ptr().cast::<u8>(), n * 16) };
        let buffers = ring.push(table, 16);
        // SAFETY: all three live in the resident ring.
        unsafe {
            self.render_table.setAddress_atIndex(at, DRAW_ARGUMENTS_SLOT);
            self.render_table.setAddress_atIndex(at + 24, DRAW_UNIFORMS_SLOT);
            self.render_table.setAddress_atIndex(buffers, VERTEX_BUFFER_SLOT);
        }
        self.graphics.slot0_replaced = true;
        let groups = MTLSize { width: (count - overlap).div_ceil(stride) as usize, height: instances as usize, depth: 1 };
        let object = MTLSize { width: (stride + overlap) as usize, height: 1, depth: 1 };
        let mesh = MTLSize { width: max_in as usize, height: 1, depth: 1 };
        self.render().drawMeshThreadgroups_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(groups, object, mesh);
        self.crumb_draw("geometry draw", args);
    }
}

impl CommandList {
    /// A draw of patches through an emulated tessellation pipeline, as
    /// `IRRuntimeDraw(Indexed)PatchesTessellationEmulation` does it: object threadgroups run the
    /// vertex and hull shaders over batches of patches, mesh threadgroups the tessellator and
    /// domain shader.
    fn draw_patches(&mut self, g: GeometryDraw, t: TessellationDraw, args: &[u32; 5], indexed: Option<(u64, MTLIndexType)>) {
        let (count, instances) = (args[0], args[1]);
        let points = t.control_points.max(1);
        // D3D_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST is 33.
        if self.graphics.topology != 32 + points {
            unsupported!("tessellation draw with topology {} for {points}-point patches: skipped", self.graphics.topology);
            return;
        }
        if count < points || instances == 0 || !self.ensure_pass() {
            return;
        }
        if let Some((address, _)) = self.current_root_arguments(Bind::Graphics) {
            // SAFETY: the snapshot lives in this list's resident ring.
            unsafe { self.render_table.setAddress_atIndex(address, TOP_LEVEL_SLOT) };
        }
        let patches = t.patches_per_object_threadgroup.max(1);
        let max_in = g.max_input_primitives.max(1);
        let overlap = match t.output_primitive {
            1 => 0,
            2 => 1,
            _ => 2,
        };
        let stride = patches * points;
        let info = DrawInfo {
            index_type: indexed.map_or(0, |(_, ty)| ty.0 as u16 + 1),
            // Every patch list is IRRuntimePrimitiveTypeTriangle to the runtime.
            primitive_topology: 3,
            threads_per_patch: t.threads_per_patch as u8,
            max_input_primitives_per_mesh_threadgroup: max_in as u16,
            object_threadgroup_vertex_stride: stride as u16,
            mesh_threadgroup_primitive_stride: max_in.saturating_sub(overlap) as u16,
            gs_instance_count: 1,
            patches_per_object_threadgroup: patches as u16,
            input_control_points_per_patch: points as u16,
            index_buffer: indexed.map_or(0, |(address, _)| address),
        };
        let mut bytes = [0u8; 48];
        for (i, v) in args.iter().enumerate() {
            bytes[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        // SAFETY: plain old data, 24 bytes.
        bytes[24..].copy_from_slice(unsafe { std::slice::from_raw_parts((&raw const info).cast::<u8>(), 24) });
        let ring = crate::metal4::ring(&mut self.ring);
        let at = ring.push(&bytes, 16);
        let n = self.graphics.vertex_buffer_count.max(1);
        // SAFETY: plain old data.
        let table = unsafe { std::slice::from_raw_parts(self.graphics.vertex_buffers.as_ptr().cast::<u8>(), n * 16) };
        let buffers = ring.push(table, 16);
        // SAFETY: all three live in the resident ring.
        unsafe {
            self.render_table.setAddress_atIndex(at, DRAW_ARGUMENTS_SLOT);
            self.render_table.setAddress_atIndex(at + 24, DRAW_UNIFORMS_SLOT);
            self.render_table.setAddress_atIndex(buffers, VERTEX_BUFFER_SLOT);
            self.render_table.setAddress_atIndex(t.tables, TESSELLATOR_TABLES_SLOT);
        }
        self.graphics.slot0_replaced = true;
        self.graphics.slot1_replaced = true;
        let groups = MTLSize { width: count.div_ceil(stride) as usize, height: instances as usize, depth: 1 };
        let object = MTLSize { width: (patches * t.threads_per_patch.max(1)) as usize, height: 1, depth: 1 };
        let mesh = MTLSize { width: max_in as usize, height: 1, depth: 1 };
        let enc = self.render();
        // SAFETY: the converter's hull shader uses this much object threadgroup memory.
        unsafe { enc.setObjectThreadgroupMemoryLength_atIndex(15360, 0) };
        enc.drawMeshThreadgroups_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(groups, object, mesh);
        self.crumb_draw("tessellation draw", args);
    }
}

#[cfg(test)]
mod discard_tests {
    use objc2_metal::{MTLPixelFormat, MTLTextureType};

    use crate::metal4::{Device, Error};
    use crate::resource::{TextureDesc, flags};
    use crate::state::Storage;

    /// A discard covers an attachment only when it names every subresource the attachment
    /// draws to: the whole texture, or a range including the view's mip and slices.
    #[test]
    fn discards_cover_only_the_subresources_they_name() {
        let dev = match Device::new() {
            Ok(d) => d,
            Err(Error::NoDevice | Error::NoMetal4) => return,
            Err(e) => panic!("{e}"),
        };
        // 4 slices of 2 mips: subresource = mip + slice * 2.
        let desc = TextureDesc { flags: flags::ALLOW_RENDER_TARGET, depth_or_array_size: 4, mip_levels: 2, ..TextureDesc::tex2d(28, 32, 32) };
        let tex = dev.texture(&desc, Storage::Private).unwrap();
        let root = tex.metal() as *const _ as *const () as usize;
        let slice2_mip1 = tex.view(MTLPixelFormat::RGBA8Unorm, MTLTextureType::Type2DArray, 1..2, 2..3).unwrap();
        let covers = |d: &[(usize, u32, u32)]| super::discarded(d, slice2_mip1.metal(), (0, 1), 0);
        assert!(covers(&[(root, 0, u32::MAX)]), "the whole texture");
        assert!(covers(&[(root, 5, 1)]), "exactly its subresource (1 + 2 * 2)");
        assert!(!covers(&[(root, 0, 5)]), "subresources before it");
        assert!(!covers(&[(root + 1, 0, u32::MAX)]), "another texture");
        assert!(!covers(&[]), "nothing discarded");
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use objc2_metal::{MTLOrigin, MTLRegion, MTLSize, MTLTexture};

    use super::*;
    use crate::resource::{TextureDesc, flags};
    use crate::shader::{RootSignatureObject, Stage, convert_with};
    use crate::state::Storage;

    /// tests/shaders/tri.hlsl: POSITION (float2) and COLOR (float4) in, colour out.
    const TRI_VS: &[u8] = include_bytes!("../tests/shaders/tri_vs.dxil");
    const TRI_PS: &[u8] = include_bytes!("../tests/shaders/tri_ps.dxil");
    /// tests/shaders/depth.hlsl: POSITION (float3) and COLOR.
    const DEPTH_VS: &[u8] = include_bytes!("../tests/shaders/depth_vs.dxil");
    const DEPTH_PS: &[u8] = include_bytes!("../tests/shaders/depth_ps.dxil");
    /// tests/shaders/vid.hlsl: positions from SV_VertexID (on screen only for IDs 0-2), green when
    /// SV_InstanceID is 0.
    const VID_VS: &[u8] = include_bytes!("../tests/shaders/vid_vs.dxil");
    const VID_PS: &[u8] = include_bytes!("../tests/shaders/vid_ps.dxil");
    /// RootFlags(ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT).
    const TRI_RS: &[u8] = include_bytes!("../tests/shaders/tri.rs.bin");

    const SIZE: u32 = 64;
    const GREEN: [u8; 4] = [0, 255, 0, 255];
    const BLUE: [u8; 4] = [0, 0, 255, 255];

    fn device() -> Option<(Device, RootSignatureObject)> {
        if !shader::available() {
            return None;
        }
        let dev = match Device::new() {
            Ok(d) => d,
            Err(Error::NoDevice | Error::NoMetal4) => return None,
            Err(e) => panic!("{e}"),
        };
        let rs = dev.root_signature(TRI_RS).unwrap();
        Some((dev, rs))
    }

    fn element(semantic: &str, format: u32) -> InputElement {
        InputElement {
            semantic: semantic.into(),
            semantic_index: 0,
            format,
            slot: 0,
            offset: APPEND_ALIGNED,
            per_instance: false,
            step_rate: 0,
        }
    }

    struct Pso<'a> {
        vs: &'a [u8],
        ps: &'a [u8],
        input_layout: Vec<InputElement>,
        depth_format: Option<u32>,
        depth_stencil: DepthStencil,
    }

    fn pipeline(dev: &Device, rs: &RootSignatureObject, p: Pso) -> GraphicsPipeline {
        let vs = convert_with(p.vs, "vs_main", Stage::Vertex, Some(&rs.converter)).unwrap();
        let ps = convert_with(p.ps, "ps_main", Stage::Fragment, Some(&rs.converter)).unwrap();
        dev.graphics_pipeline(&GraphicsPipelineDesc {
            vs: &vs,
            geometry: None,
            ps: Some(&ps),
            input_layout: p.input_layout,
            render_targets: vec![28], // R8G8B8A8_UNORM
            blend: vec![Blend::default()],
            depth_format: p.depth_format,
            depth_stencil: p.depth_stencil,
            sample_count: 1,
            topology_type: 3,
            rasterizer: Rasterizer { cull: 1, ..Rasterizer::default() },
        })
        .unwrap()
    }

    fn upload<T: Copy>(dev: &Device, data: &[T]) -> crate::metal4::Buffer {
        let b = dev.buffer(size_of_val(data), Storage::SharedWriteCombined).unwrap();
        // SAFETY: the GPU isn't using it yet.
        unsafe { b.map::<T>() }.unwrap().copy_from_slice(data);
        b
    }

    fn target(dev: &Device, format: u32, flag: u32) -> Texture {
        dev.texture(&TextureDesc { flags: flag, ..TextureDesc::tex2d(format, SIZE, SIZE) }, Storage::Shared).unwrap()
    }

    fn full_viewport(list: &mut CommandList) {
        let s = f64::from(SIZE);
        list.set_viewports(&[Viewport { x: 0.0, y: 0.0, width: s, height: s, min_depth: 0.0, max_depth: 1.0 }]);
        list.set_scissors(&[Rect { left: 0, top: 0, right: SIZE as i32, bottom: SIZE as i32 }]);
    }

    fn run(dev: &Device, list: &mut CommandList) {
        let fence = dev.fence(0).unwrap();
        list.close();
        dev.execute(&[list]);
        dev.signal(&fence, 1);
        assert!(fence.wait(1, Duration::from_secs(5)), "GPU didn't finish");
    }

    /// tests/shaders/gs.hlsl: a vertex shader like tri.hlsl's, geometry shaders that swap each
    /// colour's channels (`gs_main`) and also send it to array slice 1 (`gs_layer`).
    const GS_VS: &[u8] = include_bytes!("../tests/shaders/gs_vs.dxil");
    const GS_GS: &[u8] = include_bytes!("../tests/shaders/gs_gs.dxil");
    const GS_LAYER: &[u8] = include_bytes!("../tests/shaders/gs_layer.dxil");
    const GS_PS: &[u8] = include_bytes!("../tests/shaders/gs_ps.dxil");

    fn geometry_pipeline(dev: &Device, rs: &RootSignatureObject, gs: &[u8]) -> GraphicsPipeline {
        let layout = vec![element("POSITION", 16), element("COLOR", 2)];
        let shaders = shader::convert_geometry(GS_VS, gs, &layout, Some(&rs.converter)).unwrap();
        let ps = convert_with(GS_PS, "ps_main", Stage::Fragment, Some(&rs.converter)).unwrap();
        dev.graphics_pipeline(&GraphicsPipelineDesc {
            vs: &shaders.vertex,
            geometry: Some(&shaders),
            ps: Some(&ps),
            input_layout: layout,
            render_targets: vec![28],
            blend: vec![Blend::default()],
            depth_format: None,
            depth_stencil: DepthStencil::default(),
            sample_count: 1,
            topology_type: 3,
            rasterizer: Rasterizer { cull: 1, ..Rasterizer::default() },
        })
        .unwrap()
    }

    /// Red triangles, x, y, r, g, b, a per vertex: the lower-left half, then the top right corner.
    #[rustfmt::skip]
    const RED_TRIANGLES: [f32; 36] = [
        -1.0, -1.0, 1.0, 0.0, 0.0, 1.0,
         1.0, -1.0, 1.0, 0.0, 0.0, 1.0,
        -1.0,  1.0, 1.0, 0.0, 0.0, 1.0,
         1.0,  1.0, 1.0, 0.0, 0.0, 1.0,
         1.0,  0.0, 1.0, 0.0, 0.0, 1.0,
         0.0,  1.0, 1.0, 0.0, 0.0, 1.0,
    ];
    const RED: [u8; 4] = [255, 0, 0, 255];

    #[test]
    fn geometry_shaders_run_emulated() {
        let Some((dev, rs)) = device() else { return };
        let pipeline = geometry_pipeline(&dev, &rs, GS_GS);
        let vb = upload(&dev, &RED_TRIANGLES);
        let ib = upload(&dev, &[0u16, 1, 2]);
        let plain = pipeline_for_tri(&dev, &rs);
        for indexed in [false, true] {
            let rt = target(&dev, 28, flags::ALLOW_RENDER_TARGET);
            let mut list = dev.command_list().unwrap();
            list.begin_render_pass(&[RenderTarget { texture: &rt, clear: Some([0.0, 1.0, 0.0, 1.0]) }], None);
            list.set_graphics_pipeline(&pipeline);
            list.set_root_layout_for(Bind::Graphics, rs.layout().size as usize);
            list.set_primitive_topology(4);
            list.set_vertex_buffer_view(0, vb.gpu_address(), 144, 24);
            full_viewport(&mut list);
            if indexed {
                list.set_index_buffer(ib.gpu_address(), 6, 57);
                list.draw_indexed(3, 1, 0, 0, 0);
            } else {
                list.draw(3, 1, 0, 0);
            }
            // A plain pipeline after it still finds input slot 0's buffer: a red triangle
            // covering the top right corner.
            list.set_graphics_pipeline(&plain);
            list.draw(3, 1, 3, 0);
            run(&dev, &mut list);
            let px = pixels(&rt);
            assert_eq!(at(&px, 4, SIZE - 4), BLUE, "the geometry shader swapped red to blue (indexed: {indexed})");
            assert_eq!(at(&px, SIZE / 2 + 4, SIZE / 2 - 4), GREEN, "outside both triangles");
            assert_eq!(at(&px, SIZE - 4, 4), RED, "the plain pipeline drew after it");
        }
    }

    /// Each instance of an instanced draw through a geometry shader draws once, and a geometry
    /// shader's own instances (`[instance(3)]`) once each. Blending adds up what's drawn.
    #[test]
    fn geometry_shader_instances_draw_once() {
        let Some((dev, rs)) = device() else { return };
        for (gs, own) in [(GS_GS, 1), (include_bytes!("../tests/shaders/gs_inst.dxil").as_slice(), 3)] {
            let layout = vec![element("POSITION", 16), element("COLOR", 2)];
            let shaders = shader::convert_geometry(GS_VS, gs, &layout, Some(&rs.converter)).unwrap();
            let ps = convert_with(GS_PS, "ps_main", Stage::Fragment, Some(&rs.converter)).unwrap();
            let add = Blend { enable: true, src: 2, dst: 2, op: 1, src_alpha: 2, dst_alpha: 2, op_alpha: 1, ..Blend::default() };
            let pipeline = dev
                .graphics_pipeline(&GraphicsPipelineDesc {
                    vs: &shaders.vertex,
                    geometry: Some(&shaders),
                    ps: Some(&ps),
                    input_layout: layout,
                    render_targets: vec![28],
                    blend: vec![add],
                    depth_format: None,
                    depth_stencil: DepthStencil::default(),
                    sample_count: 1,
                    topology_type: 3,
                    rasterizer: Rasterizer { cull: 1, ..Rasterizer::default() },
                })
                .unwrap();
            let dim: Vec<f32> = RED_TRIANGLES.iter().enumerate().map(|(i, v)| if i % 6 == 2 { 10.0 / 255.0 } else { *v }).collect();
            let vb = upload(&dev, &dim);
            let rt = target(&dev, 28, flags::ALLOW_RENDER_TARGET);
            let mut list = dev.command_list().unwrap();
            list.begin_render_pass(&[RenderTarget { texture: &rt, clear: Some([0.0; 4]) }], None);
            list.set_graphics_pipeline(&pipeline);
            list.set_root_layout_for(Bind::Graphics, rs.layout().size as usize);
            list.set_primitive_topology(4);
            list.set_vertex_buffer_view(0, vb.gpu_address(), 144, 24);
            full_viewport(&mut list);
            list.draw(3, 4, 0, 0);
            run(&dev, &mut list);
            let px = pixels(&rt);
            // gs_main swaps red and blue; gs_inst gives each of its instances a triangle.
            assert_eq!(at(&px, 4, SIZE - 4)[2], 40 * own, "4 instances of 10, [instance({own})]");
        }
    }

    /// `OMSetRenderTargets` with null views: the target after them keeps its slot.
    #[test]
    fn targets_after_null_views_keep_their_slots() {
        let Some((dev, rs)) = device() else { return };
        let vs = convert_with(GS_VS, "vs_main", Stage::Vertex, Some(&rs.converter)).unwrap();
        let ps = convert_with(include_bytes!("../tests/shaders/slots_ps.dxil"), "ps_main", Stage::Fragment, Some(&rs.converter)).unwrap();
        let pipeline = dev
            .graphics_pipeline(&GraphicsPipelineDesc {
                vs: &vs,
                geometry: None,
                ps: Some(&ps),
                input_layout: vec![element("POSITION", 16), element("COLOR", 2)],
                render_targets: vec![0, 0, 0, 28],
                blend: vec![Blend::default(); 4],
                depth_format: None,
                depth_stencil: DepthStencil::default(),
                sample_count: 1,
                topology_type: 3,
                rasterizer: Rasterizer { cull: 1, ..Rasterizer::default() },
            })
            .unwrap();
        let vb = upload(&dev, &RED_TRIANGLES);
        let rt = target(&dev, 28, flags::ALLOW_RENDER_TARGET);
        let mut list = dev.command_list().unwrap();
        list.set_render_target_slots(&[None, None, None, Some(&rt)], None);
        list.clear_render_target(&rt, [0.0, 1.0, 0.0, 1.0]);
        list.set_graphics_pipeline(&pipeline);
        list.set_root_layout_for(Bind::Graphics, rs.layout().size as usize);
        list.set_primitive_topology(4);
        list.set_vertex_buffer_view(0, vb.gpu_address(), 144, 24);
        full_viewport(&mut list);
        list.draw(3, 1, 0, 0);
        run(&dev, &mut list);
        let px = pixels(&rt);
        assert_eq!(at(&px, 4, SIZE - 4), RED, "drawn into slot 3's target");
        assert_eq!(at(&px, SIZE - 4, 4), GREEN, "cleared");
    }

    /// Layered rendering: the geometry shader picks slice 1 with SV_RenderTargetArrayIndex, of
    /// a 2D array and of a 3D texture.
    #[test]
    fn geometry_shaders_pick_render_target_slices() {
        use crate::resource::Dimension;
        let Some((dev, rs)) = device() else { return };
        let pipeline = geometry_pipeline(&dev, &rs, GS_LAYER);
        let vb = upload(&dev, &RED_TRIANGLES);
        for dimension in [Dimension::Texture2D, Dimension::Texture3D] {
            let desc = TextureDesc {
                dimension,
                depth_or_array_size: 3,
                mip_levels: 1,
                flags: flags::ALLOW_RENDER_TARGET,
                ..TextureDesc::tex2d(28, SIZE, SIZE)
            };
            let tex = dev.texture(&desc, Storage::Shared).unwrap();
            let format = tex.metal().pixelFormat();
            let rtv = if dimension == Dimension::Texture3D {
                tex.view(format, MTLTextureType::Type3D, 0..1, 0..1).unwrap().with_planes(0, 3)
            } else {
                tex.view(format, MTLTextureType::Type2DArray, 0..1, 0..3).unwrap()
            };
            let mut list = dev.command_list().unwrap();
            list.begin_render_pass(&[RenderTarget { texture: &rtv, clear: Some([0.0, 1.0, 0.0, 1.0]) }], None);
            list.set_graphics_pipeline(&pipeline);
            list.set_root_layout_for(Bind::Graphics, rs.layout().size as usize);
            list.set_primitive_topology(4);
            list.set_vertex_buffer(0, vb.gpu_address(), 24);
            full_viewport(&mut list);
            list.draw(3, 1, 0, 0);
            run(&dev, &mut list);
            for slice in 0..3 {
                let mut px = [0u8; 4];
                let (z, array_slice) = if dimension == Dimension::Texture3D { (slice, 0) } else { (0, slice) };
                let region = MTLRegion { origin: MTLOrigin { x: 4, y: (SIZE - 4) as usize, z }, size: MTLSize { width: 1, height: 1, depth: 1 } };
                // SAFETY: one pixel into a 4-byte buffer.
                unsafe {
                    tex.metal().getBytes_bytesPerRow_bytesPerImage_fromRegion_mipmapLevel_slice(
                        std::ptr::NonNull::from(&mut px).cast(),
                        4,
                        4,
                        region,
                        0,
                        array_slice,
                    )
                };
                let want = if slice == 1 { BLUE } else { GREEN };
                assert_eq!(px, want, "{dimension:?} slice {slice}");
            }
        }
    }

    fn pipeline_for_tri(dev: &Device, rs: &RootSignatureObject) -> GraphicsPipeline {
        pipeline(dev, rs, Pso {
            vs: TRI_VS,
            ps: TRI_PS,
            input_layout: vec![element("POSITION", 16), element("COLOR", 2)],
            depth_format: None,
            depth_stencil: DepthStencil::default(),
        })
    }

    /// RGBA8 pixels of a SIZE x SIZE target, row-major from the top.
    fn pixels(texture: &Texture) -> Vec<[u8; 4]> {
        let mut px = vec![[0u8; 4]; (SIZE * SIZE) as usize];
        let region = MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize { width: SIZE as usize, height: SIZE as usize, depth: 1 },
        };
        // SAFETY: `px` holds the whole texture at 4 bytes per pixel.
        unsafe {
            texture.metal().getBytes_bytesPerRow_fromRegion_mipmapLevel(
                std::ptr::NonNull::new(px.as_mut_ptr()).unwrap().cast(),
                (SIZE * 4) as usize,
                region,
                0,
            )
        };
        px
    }

    fn at(px: &[[u8; 4]], x: u32, y: u32) -> [u8; 4] {
        px[(y * SIZE + x) as usize]
    }

    #[test]
    fn draws_a_triangle_from_d3d12_shaders() {
        let Some((dev, rs)) = device() else { return };
        let pipeline = pipeline(&dev, &rs, Pso {
            vs: TRI_VS,
            ps: TRI_PS,
            // R32G32_FLOAT position, then R32G32B32A32_FLOAT colour appended after it.
            input_layout: vec![element("POSITION", 16), element("COLOR", 2)],
            depth_format: None,
            depth_stencil: DepthStencil::default(),
        });
        // Lower-left half of the screen in green: x, y, r, g, b, a per vertex.
        #[rustfmt::skip]
        let vb = upload(&dev, &[
            -1.0f32, -1.0, 0.0, 1.0, 0.0, 1.0,
             1.0, -1.0, 0.0, 1.0, 0.0, 1.0,
            -1.0,  1.0, 0.0, 1.0, 0.0, 1.0,
        ]);
        let rt = target(&dev, 28, flags::ALLOW_RENDER_TARGET);

        let mut list = dev.command_list().unwrap();
        list.begin_render_pass(&[RenderTarget { texture: &rt, clear: Some([0.0, 0.0, 1.0, 1.0]) }], None);
        list.set_graphics_pipeline(&pipeline);
        list.set_root_layout_for(Bind::Graphics, rs.layout().size as usize);
        list.set_primitive_topology(4); // D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST
        list.set_vertex_buffer(0, vb.gpu_address(), 24);
        full_viewport(&mut list);
        list.draw(3, 1, 0, 0);
        run(&dev, &mut list);

        let px = pixels(&rt);
        assert_eq!(at(&px, 4, SIZE - 4), GREEN, "lower left is inside the triangle");
        assert_eq!(at(&px, SIZE - 4, 4), BLUE, "upper right keeps the clear colour");
        let green = px.iter().filter(|p| p[1] == 255).count();
        let half = (SIZE * SIZE / 2) as usize;
        assert!(green.abs_diff(half) <= SIZE as usize, "about half the pixels are green: {green}");
    }

    /// A clear between draws lands between them: once with no later draw (its own pass at
    /// `Close`), once folded into the reopened pass's load action. The second draw relies on
    /// the pipeline, viewport and scissor carrying over to the new Metal encoder.
    #[test]
    fn clears_between_draws_and_state_carries_over() {
        let Some((dev, rs)) = device() else { return };
        let pipeline = pipeline(&dev, &rs, Pso {
            vs: TRI_VS,
            ps: TRI_PS,
            input_layout: vec![element("POSITION", 16), element("COLOR", 2)],
            depth_format: None,
            depth_stencil: DepthStencil::default(),
        });
        #[rustfmt::skip]
        let vb = upload(&dev, &[
            -1.0f32, -1.0, 0.0, 1.0, 0.0, 1.0,
             1.0, -1.0, 0.0, 1.0, 0.0, 1.0,
            -1.0,  1.0, 0.0, 1.0, 0.0, 1.0,
        ]);
        const RED: [u8; 4] = [255, 0, 0, 255];
        for redraw in [false, true] {
            let rt = target(&dev, 28, flags::ALLOW_RENDER_TARGET);
            let mut list = dev.command_list().unwrap();
            list.set_render_targets(&[&rt], None);
            list.clear_render_target(&rt, [0.0, 0.0, 1.0, 1.0]);
            list.set_graphics_pipeline(&pipeline);
            list.set_graphics_root_signature(&rs);
            list.set_primitive_topology(4);
            list.set_vertex_buffer(0, vb.gpu_address(), 24);
            full_viewport(&mut list);
            list.draw(3, 1, 0, 0);
            list.clear_render_target(&rt, [1.0, 0.0, 0.0, 1.0]);
            if redraw {
                list.draw(3, 1, 0, 0);
            }
            run(&dev, &mut list);
            let px = pixels(&rt);
            let (lower_left, upper_right) = (at(&px, 4, SIZE - 4), at(&px, SIZE - 4, 4));
            assert_eq!(upper_right, RED, "redraw {redraw}: the clear covers the first draw's background");
            assert_eq!(lower_left, if redraw { GREEN } else { RED }, "redraw {redraw}");
        }
    }

    /// Rectangle clears: colour, a 32-bit uint target, and depth. The depth one clears the
    /// left half to 0, so a draw at z = 0.5 shows only on the right.
    #[test]
    fn clears_limited_to_rectangles() {
        let Some((dev, rs)) = device() else { return };
        const RED: [u8; 4] = [255, 0, 0, 255];
        let rt = target(&dev, 28, flags::ALLOW_RENDER_TARGET);
        let ids = target(&dev, 42, flags::ALLOW_RENDER_TARGET); // R32_UINT
        let mut list = dev.command_list().unwrap();
        list.clear_render_target(&rt, [0.0, 0.0, 1.0, 1.0]);
        list.clear_render_target_rects(&rt, [1.0, 0.0, 0.0, 1.0], &[Rect { left: 8, top: 8, right: 24, bottom: 24 }, Rect { left: 40, top: 0, right: 200, bottom: 4 }]);
        list.clear_render_target(&ids, [0.0; 4]);
        list.clear_render_target_rects(&ids, [7.0, 0.0, 0.0, 0.0], &[Rect { left: 0, top: 0, right: 2, bottom: 2 }]);
        run(&dev, &mut list);
        let px = pixels(&rt);
        assert_eq!(at(&px, 10, 10), RED, "inside the first rectangle");
        assert_eq!(at(&px, 30, 30), BLUE, "outside both");
        assert_eq!(at(&px, SIZE - 1, 2), RED, "the second rectangle, clipped to the target");
        let id = pixels(&ids);
        assert_eq!(u32::from_le_bytes(at(&id, 1, 1)), 7, "uint clear inside");
        assert_eq!(u32::from_le_bytes(at(&id, 3, 3)), 0, "uint clear outside");

        let pipeline = pipeline(&dev, &rs, Pso {
            vs: DEPTH_VS,
            ps: DEPTH_PS,
            input_layout: vec![element("POSITION", 6), element("COLOR", 2)],
            depth_format: Some(40),
            depth_stencil: DepthStencil::default(),
        });
        #[rustfmt::skip]
        let vb = upload(&dev, &[
            -1.0f32, -1.0, 0.5, 0.0, 1.0, 0.0, 1.0,
             3.0, -1.0, 0.5, 0.0, 1.0, 0.0, 1.0,
            -1.0,  3.0, 0.5, 0.0, 1.0, 0.0, 1.0,
        ]);
        let rt = target(&dev, 28, flags::ALLOW_RENDER_TARGET);
        let depth = target(&dev, 40, flags::ALLOW_DEPTH_STENCIL);
        let mut list = dev.command_list().unwrap();
        list.clear_depth_stencil(&depth, Some(1.0), None);
        list.clear_depth_stencil_rects(&depth, Some(0.0), None, &[Rect { left: 0, top: 0, right: (SIZE / 2) as i32, bottom: SIZE as i32 }]);
        list.set_render_targets(&[&rt], Some(&depth));
        list.clear_render_target(&rt, [0.0, 0.0, 1.0, 1.0]);
        list.set_graphics_pipeline(&pipeline);
        list.set_graphics_root_signature(&rs);
        list.set_primitive_topology(4);
        list.set_vertex_buffer(0, vb.gpu_address(), 28);
        full_viewport(&mut list);
        list.draw(3, 1, 0, 0);
        run(&dev, &mut list);
        let px = pixels(&rt);
        assert_eq!(at(&px, 2, 2), BLUE, "left: depth 0 rejects z = 0.5");
        assert_eq!(at(&px, SIZE - 2, 2), GREEN, "right: depth 1 lets it through");
    }

    /// Occlusion queries count the samples a draw passes: a triangle over half the target.
    #[test]
    fn occlusion_queries_count_samples() {
        use crate::query::QueryHeapKind;
        let Some((dev, rs)) = device() else { return };
        let pipeline = pipeline(&dev, &rs, Pso {
            vs: TRI_VS,
            ps: TRI_PS,
            input_layout: vec![element("POSITION", 16), element("COLOR", 2)],
            depth_format: None,
            depth_stencil: DepthStencil::default(),
        });
        #[rustfmt::skip]
        let vb = upload(&dev, &[
            -1.0f32, -1.0, 0.0, 1.0, 0.0, 1.0,
             1.0, -1.0, 0.0, 1.0, 0.0, 1.0,
            -1.0,  1.0, 0.0, 1.0, 0.0, 1.0,
        ]);
        let rt = target(&dev, 28, flags::ALLOW_RENDER_TARGET);
        let heap = dev.query_heap(QueryHeapKind::Occlusion, 2).unwrap();
        let out = dev.buffer(16, Storage::Shared).unwrap();
        let mut list = dev.command_list().unwrap();
        list.set_render_targets(&[&rt], None);
        list.clear_render_target(&rt, [0.0; 4]);
        list.set_graphics_pipeline(&pipeline);
        list.set_graphics_root_signature(&rs);
        list.set_primitive_topology(4);
        list.set_vertex_buffer(0, vb.gpu_address(), 24);
        full_viewport(&mut list);
        list.begin_query(&heap, 0, 0);
        list.draw(3, 1, 0, 0);
        list.end_query(&heap, 0, 0);
        list.begin_query(&heap, 1, 1);
        list.draw(3, 1, 0, 0);
        list.end_query(&heap, 1, 1);
        list.resolve_query_data(&heap, 0, 2, &out, 0);
        run(&dev, &mut list);
        // SAFETY: the GPU is done.
        let r = unsafe { out.map::<u64>() }.unwrap();
        let half = u64::from(SIZE * SIZE / 2);
        assert!(r[0].abs_diff(half) <= u64::from(SIZE), "about half the samples pass: {}", r[0]);
        assert_eq!(r[1], 1, "binary occlusion");
    }

    /// A triangle drawn at 4x MSAA and resolved: inside is green, outside blue, and pixels on
    /// its diagonal edge are partly covered, so they come out a mix.
    #[test]
    fn msaa_draws_resolve() {
        let Some((dev, rs)) = device() else { return };
        let vs = convert_with(TRI_VS, "vs_main", Stage::Vertex, Some(&rs.converter)).unwrap();
        let ps = convert_with(TRI_PS, "ps_main", Stage::Fragment, Some(&rs.converter)).unwrap();
        let pipeline = dev
            .graphics_pipeline(&GraphicsPipelineDesc {
                vs: &vs,
                geometry: None,
                ps: Some(&ps),
                input_layout: vec![element("POSITION", 16), element("COLOR", 2)],
                render_targets: vec![28],
                blend: vec![Blend::default()],
                depth_format: None,
                depth_stencil: DepthStencil::default(),
                sample_count: 4,
                topology_type: 3,
                rasterizer: Rasterizer { cull: 1, ..Rasterizer::default() },
            })
            .unwrap();
        #[rustfmt::skip]
        let vb = upload(&dev, &[
            -1.0f32, -1.0, 0.0, 1.0, 0.0, 1.0,
             1.0, -1.0, 0.0, 1.0, 0.0, 1.0,
            -1.0,  1.0, 0.0, 1.0, 0.0, 1.0,
        ]);
        let msaa_desc = TextureDesc { flags: flags::ALLOW_RENDER_TARGET, sample_count: 4, ..TextureDesc::tex2d(28, SIZE, SIZE) };
        let msaa = dev.texture(&msaa_desc, Storage::Private).unwrap();
        let resolved = target(&dev, 28, 0);

        let mut list = dev.command_list().unwrap();
        list.set_render_targets(&[&msaa], None);
        list.clear_render_target(&msaa, [0.0, 0.0, 1.0, 1.0]);
        list.set_graphics_pipeline(&pipeline);
        list.set_graphics_root_signature(&rs);
        list.set_primitive_topology(4);
        list.set_vertex_buffer(0, vb.gpu_address(), 24);
        full_viewport(&mut list);
        list.draw(3, 1, 0, 0);
        list.resource_barrier(&[crate::barrier::Barrier::Transition { before: 0x4, after: 0x2000, subject: crate::barrier::Subject::Unknown }]);
        let (dst, src) = (crate::copy::Subresource::from_index(&resolved, 0), crate::copy::Subresource::from_index(&msaa, 0));
        list.resolve_subresource(&dst, &src);
        run(&dev, &mut list);

        let px = pixels(&resolved);
        assert_eq!(at(&px, 4, SIZE - 4), GREEN);
        assert_eq!(at(&px, SIZE - 4, 4), BLUE);
        let mixed = px.iter().filter(|p| p[1] > 20 && p[1] < 235 && p[2] > 20 && p[2] < 235).count();
        assert!(mixed >= SIZE as usize / 2, "edge pixels blend green and blue: {mixed}");
    }

    /// An input layout naming a semantic the shader doesn't read, alone in its slot: legal in
    /// D3D12, and the pipeline must still build (Metal rejects a buffer layout no attribute uses).
    #[test]
    fn unread_input_elements_are_skipped() {
        let Some((dev, rs)) = device() else { return };
        let mut extra = element("TEXCOORD", 16);
        extra.slot = 5;
        let _ = pipeline(&dev, &rs, Pso {
            vs: TRI_VS,
            ps: TRI_PS,
            input_layout: vec![element("POSITION", 16), element("COLOR", 2), extra],
            depth_format: None,
            depth_stencil: DepthStencil::default(),
        });
    }

    /// Two full-screen quads from one vertex buffer, the second through BaseVertexLocation: the
    /// near green one is drawn first, so only the depth test keeps the far red one out.
    #[test]
    fn indexed_draws_with_depth_testing() {
        let Some((dev, rs)) = device() else { return };
        let pipeline = pipeline(&dev, &rs, Pso {
            vs: DEPTH_VS,
            ps: DEPTH_PS,
            input_layout: vec![element("POSITION", 6), element("COLOR", 2)],
            depth_format: Some(40), // D32_FLOAT
            depth_stencil: DepthStencil::default(),
        });
        let quad = |z: f32, [r, g, b]: [f32; 3]| {
            [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]].map(|[x, y]| [x, y, z, r, g, b, 1.0])
        };
        let mut vertices = quad(0.2, [0.0, 1.0, 0.0]).to_vec();
        vertices.extend(quad(0.8, [1.0, 0.0, 0.0]));
        let vb = upload(&dev, vertices.as_flattened());
        // Padding first, so StartIndexLocation is exercised too.
        let ib = upload(&dev, &[9u16, 9, 0, 1, 2, 2, 1, 3]);
        let rt = target(&dev, 28, flags::ALLOW_RENDER_TARGET);
        let depth = target(&dev, 40, flags::ALLOW_DEPTH_STENCIL);

        let mut list = dev.command_list().unwrap();
        list.begin_render_pass(
            &[RenderTarget { texture: &rt, clear: Some([0.0, 0.0, 1.0, 1.0]) }],
            Some(&DepthTarget { texture: &depth, clear_depth: Some(1.0), clear_stencil: None }),
        );
        list.set_graphics_pipeline(&pipeline);
        list.set_root_layout_for(Bind::Graphics, rs.layout().size as usize);
        list.set_primitive_topology(4);
        list.set_vertex_buffer(0, vb.gpu_address(), 28);
        list.set_index_buffer(ib.gpu_address(), 16, 57); // R16_UINT
        full_viewport(&mut list);
        list.draw_indexed(6, 1, 2, 0, 0); // near green
        list.draw_indexed(6, 1, 2, 4, 0); // far red, behind it
        run(&dev, &mut list);

        let px = pixels(&rt);
        assert!(px.iter().all(|&p| p == GREEN), "every pixel is the near quad: {:?}", at(&px, 0, 0));
    }

    /// Stencil: the first draw (left half, by scissor) writes 1; the second, full-screen, passes
    /// only where the stencil equals OMSetStencilRef's 1.
    #[test]
    fn stencil_test_with_scissors() {
        let Some((dev, rs)) = device() else { return };
        let write = DepthStencil {
            depth_enable: false,
            stencil_enable: true,
            front: StencilFace { pass: 3, ..StencilFace::default() }, // REPLACE
            back: StencilFace { pass: 3, ..StencilFace::default() },
            ..DepthStencil::default()
        };
        let test = DepthStencil {
            depth_enable: false,
            stencil_enable: true,
            front: StencilFace { func: 3, ..StencilFace::default() }, // EQUAL
            back: StencilFace { func: 3, ..StencilFace::default() },
            ..DepthStencil::default()
        };
        let layout = || vec![element("POSITION", 6), element("COLOR", 2)];
        let writer = pipeline(&dev, &rs, Pso { vs: DEPTH_VS, ps: DEPTH_PS, input_layout: layout(), depth_format: Some(20), depth_stencil: write });
        let tester = pipeline(&dev, &rs, Pso { vs: DEPTH_VS, ps: DEPTH_PS, input_layout: layout(), depth_format: Some(20), depth_stencil: test });
        #[rustfmt::skip]
        let red = upload(&dev, &[
            -1.0f32, -1.0, 0.5, 1.0, 0.0, 0.0, 1.0,
             3.0, -1.0, 0.5, 1.0, 0.0, 0.0, 1.0,
            -1.0,  3.0, 0.5, 1.0, 0.0, 0.0, 1.0,
        ]);
        #[rustfmt::skip]
        let green = upload(&dev, &[
            -1.0f32, -1.0, 0.5, 0.0, 1.0, 0.0, 1.0,
             3.0, -1.0, 0.5, 0.0, 1.0, 0.0, 1.0,
            -1.0,  3.0, 0.5, 0.0, 1.0, 0.0, 1.0,
        ]);
        let rt = target(&dev, 28, flags::ALLOW_RENDER_TARGET);
        let ds = target(&dev, 20, flags::ALLOW_DEPTH_STENCIL); // D32_FLOAT_S8X24_UINT

        let mut list = dev.command_list().unwrap();
        list.begin_render_pass(
            &[RenderTarget { texture: &rt, clear: Some([0.0, 0.0, 1.0, 1.0]) }],
            Some(&DepthTarget { texture: &ds, clear_depth: Some(1.0), clear_stencil: Some(0) }),
        );
        list.set_root_layout_for(Bind::Graphics, rs.layout().size as usize);
        list.set_primitive_topology(4);
        full_viewport(&mut list);
        list.set_stencil_ref(1);
        list.set_graphics_pipeline(&writer);
        list.set_scissors(&[Rect { left: 0, top: 0, right: (SIZE / 2) as i32, bottom: SIZE as i32 }]);
        list.set_vertex_buffer(0, red.gpu_address(), 28);
        list.draw(3, 1, 0, 0);
        list.set_graphics_pipeline(&tester);
        list.set_scissors(&[Rect { left: 0, top: 0, right: SIZE as i32, bottom: SIZE as i32 }]);
        list.set_vertex_buffer(0, green.gpu_address(), 28);
        list.draw(3, 1, 0, 0);
        run(&dev, &mut list);

        let px = pixels(&rt);
        assert_eq!(at(&px, 2, 2), GREEN, "left half: stencil 1, the second draw passes");
        assert_eq!(at(&px, SIZE - 2, 2), BLUE, "right half: never written, stencil 0 fails EQUAL 1");
    }

    /// Unreal reads custom stencil (the build hologram's colour in Satisfactory) through stencil
    /// SRVs as `.g`, where D3D12 puts the stencil; Metal's stencil views hold it in `.r`.
    #[test]
    fn stencil_srvs_read_stencil_in_green() {
        use crate::format::{DEFAULT_MAPPING, translate, view_swizzle};
        use crate::resource::{DescriptorHeap, DescriptorKind};
        let Some((dev, rs)) = device() else { return };
        let write = DepthStencil {
            depth_enable: false,
            stencil_enable: true,
            front: StencilFace { pass: 3, ..StencilFace::default() }, // REPLACE
            back: StencilFace { pass: 3, ..StencilFace::default() },
            ..DepthStencil::default()
        };
        let layout = vec![element("POSITION", 6), element("COLOR", 2)];
        #[rustfmt::skip]
        let tri = upload(&dev, &[
            -1.0f32, -1.0, 0.5, 1.0, 0.0, 0.0, 1.0,
             3.0, -1.0, 0.5, 1.0, 0.0, 0.0, 1.0,
            -1.0,  3.0, 0.5, 1.0, 0.0, 0.0, 1.0,
        ]);
        let read_rs = dev.root_signature(include_bytes!("../tests/shaders/sample.rs.bin")).unwrap();
        let cs = convert_with(include_bytes!("../tests/shaders/stencil.dxil"), "main", Stage::Compute, Some(&read_rs.converter)).unwrap();
        let reader = dev.converted_compute_pipeline(&cs).unwrap();
        // (typeless resource, DSV format, stencil SRV format): D32_S8 and D24_S8 (stored as D32_S8).
        for (resource, dsv, srv) in [(19, 20, 22), (44, 45, 47)] {
            let writer = pipeline(&dev, &rs, Pso { vs: DEPTH_VS, ps: DEPTH_PS, input_layout: layout.clone(), depth_format: Some(dsv), depth_stencil: write });
            let rt = target(&dev, 28, flags::ALLOW_RENDER_TARGET);
            let ds = target(&dev, resource, flags::ALLOW_DEPTH_STENCIL);
            let mut list = dev.command_list().unwrap();
            list.begin_render_pass(
                &[RenderTarget { texture: &rt, clear: Some([0.0; 4]) }],
                Some(&DepthTarget { texture: &ds, clear_depth: Some(1.0), clear_stencil: Some(0) }),
            );
            list.set_root_layout_for(Bind::Graphics, rs.layout().size as usize);
            list.set_primitive_topology(4);
            full_viewport(&mut list);
            list.set_stencil_ref(7);
            list.set_graphics_pipeline(&writer);
            list.set_scissors(&[Rect { left: 0, top: 0, right: (SIZE / 2) as i32, bottom: SIZE as i32 }]);
            list.set_vertex_buffer(0, tri.gpu_address(), 28);
            list.draw(3, 1, 0, 0);
            run(&dev, &mut list);

            let format = translate(srv).unwrap().metal.to_metal();
            let view = ds.view_swizzled(format, MTLTextureType::Type2D, 0..1, 0..1, view_swizzle(srv, DEFAULT_MAPPING)).unwrap();
            let views = DescriptorHeap::new(&dev, DescriptorKind::CbvSrvUav, 1).unwrap();
            views.set_texture(0, &view, 0.0);
            let output = dev.buffer(32, Storage::Shared).unwrap();
            let mut list = dev.command_list().unwrap();
            list.set_pipeline(&reader);
            list.set_compute_root_signature(&read_rs);
            list.set_root_argument_address(read_rs.layout().offsets[0], output.gpu_address());
            list.set_root_argument_address(read_rs.layout().offsets[1], views.gpu_address(0));
            list.dispatch([1, 1, 1], [1, 1, 1]);
            run(&dev, &mut list);
            // SAFETY: the GPU is done.
            let got = unsafe { output.map::<[u32; 4]>() }.unwrap();
            assert_eq!(got[0], [0, 7, 0, 1], "SRV {srv}: written stencil, D3D12 reads it in green");
            assert_eq!(got[1], [0, 0, 0, 1], "SRV {srv}: cleared stencil");
        }
    }

    /// D3D12 rasterizes with no render or depth target when pixel shaders only write UAVs:
    /// Metal draws that as a pass with no attachments, sized by the viewport.
    #[test]
    fn uav_only_draws_rasterize_without_targets() {
        use crate::root_signature::{ParameterKind, RootParameter, RootSignature, View};
        let Some((dev, _)) = device() else { return };
        let uav = RootParameter { kind: ParameterKind::Descriptor { view: View::Uav, register: 0, space: 0, flags: 0 }, visibility: 0 };
        let desc = RootSignature { version: 2, parameters: vec![uav], static_samplers: vec![], flags: 0 };
        let rs = dev.root_signature(&desc.serialize()).unwrap();
        let vs = convert_with(VID_VS, "vs_main", Stage::Vertex, Some(&rs.converter)).unwrap();
        let ps = convert_with(include_bytes!("../tests/shaders/uavonly_ps.dxil"), "ps_main", Stage::Fragment, Some(&rs.converter)).unwrap();
        let pipeline = dev
            .graphics_pipeline(&GraphicsPipelineDesc {
                vs: &vs,
                geometry: None,
                ps: Some(&ps),
                input_layout: vec![],
                render_targets: vec![],
                blend: vec![],
                depth_format: None,
                depth_stencil: DepthStencil { depth_enable: false, ..DepthStencil::default() },
                sample_count: 1,
                topology_type: 3,
                rasterizer: Rasterizer { cull: 1, ..Rasterizer::default() },
            })
            .unwrap();
        let counter = dev.buffer(16, Storage::Shared).unwrap();
        // SAFETY: the GPU isn't using it yet.
        unsafe { counter.map::<u32>() }.unwrap().fill(0);
        let mut list = dev.command_list().unwrap();
        list.begin_render_pass(&[], None);
        list.set_graphics_pipeline(&pipeline);
        list.set_graphics_root_signature(&rs);
        list.set_root_argument_address_for(Bind::Graphics, rs.layout().offsets[0], counter.gpu_address());
        list.set_primitive_topology(4);
        full_viewport(&mut list);
        list.draw(3, 1, 0, 0);
        // A larger viewport needs a larger pass.
        let s = f64::from(2 * SIZE);
        list.set_viewports(&[Viewport { x: 0.0, y: 0.0, width: s, height: s, min_depth: 0.0, max_depth: 1.0 }]);
        list.set_scissors(&[Rect { left: 0, top: 0, right: 2 * SIZE as i32, bottom: 2 * SIZE as i32 }]);
        list.draw(3, 1, 0, 0);
        run(&dev, &mut list);
        // SAFETY: the GPU is done.
        let got = unsafe { counter.map::<u32>() }.unwrap()[0];
        assert_eq!(got, SIZE * SIZE * 5, "pixels shaded: one 64x64 draw, then one 128x128");
    }

    /// SV_VertexID leaves out StartVertexLocation and BaseVertexLocation, and SV_InstanceID leaves
    /// out StartInstanceLocation (HLSL spec, proposal 0015). Metal's own IDs include the bases.
    #[test]
    fn vertex_and_instance_ids_follow_d3d12() {
        let Some((dev, rs)) = device() else { return };
        let pipeline = pipeline(&dev, &rs, Pso {
            vs: VID_VS,
            ps: VID_PS,
            input_layout: vec![],
            depth_format: None,
            depth_stencil: DepthStencil::default(),
        });
        let ib = upload(&dev, &[0u32, 1, 2]);
        for indexed in [false, true] {
            let rt = target(&dev, 28, flags::ALLOW_RENDER_TARGET);
            let mut list = dev.command_list().unwrap();
            list.begin_render_pass(&[RenderTarget { texture: &rt, clear: Some([0.0, 0.0, 1.0, 1.0]) }], None);
            list.set_graphics_pipeline(&pipeline);
            list.set_root_layout_for(Bind::Graphics, rs.layout().size as usize);
            list.set_primitive_topology(4);
            full_viewport(&mut list);
            if indexed {
                list.set_index_buffer(ib.gpu_address(), 12, 42); // R32_UINT
                list.draw_indexed(3, 1, 0, 3, 7);
            } else {
                list.draw(3, 1, 3, 5);
            }
            run(&dev, &mut list);
            let px = pixels(&rt);
            assert!(px.iter().all(|&p| p == GREEN), "indexed {indexed}: {:?}", at(&px, 0, 0));
        }
    }

    /// Root signatures may declare one register twice, told apart by shader visibility (Unreal
    /// gives each stage its own b0-b4): each shader must read its own. Here the vertex shader's
    /// b0 holds red and the pixel shader's green.
    #[test]
    fn root_cbvs_follow_shader_visibility() {
        use crate::root_signature::{ParameterKind, RootParameter, RootSignature, View};
        let Some((dev, _)) = device() else { return };
        let cbv = |visibility| RootParameter { kind: ParameterKind::Descriptor { view: View::Cbv, register: 0, space: 0, flags: 0 }, visibility };
        for order in [[1, 5], [5, 1]] {
            let desc = RootSignature { version: 2, parameters: vec![cbv(order[0]), cbv(order[1])], static_samplers: vec![], flags: 0 };
            let rs = dev.root_signature(&desc.serialize()).unwrap();
            let vs = convert_with(VID_VS, "vs_main", Stage::Vertex, Some(&rs.converter)).unwrap();
            let ps = convert_with(include_bytes!("../tests/shaders/cbvis_ps.dxil"), "ps_main", Stage::Fragment, Some(&rs.converter)).unwrap();
            let pipeline = dev
                .graphics_pipeline(&GraphicsPipelineDesc {
                    vs: &vs,
                    geometry: None,
                    ps: Some(&ps),
                    input_layout: vec![],
                    render_targets: vec![28],
                    blend: vec![Blend::default()],
                    depth_format: None,
                    depth_stencil: DepthStencil::default(),
                    sample_count: 1,
                    topology_type: 3,
                    rasterizer: Rasterizer { cull: 1, ..Rasterizer::default() },
                })
                .unwrap();
            let red = upload(&dev, &[1.0f32, 0.0, 0.0, 1.0]);
            let green = upload(&dev, &[0.0f32, 1.0, 0.0, 1.0]);
            let rt = target(&dev, 28, flags::ALLOW_RENDER_TARGET);
            let mut list = dev.command_list().unwrap();
            list.begin_render_pass(&[RenderTarget { texture: &rt, clear: Some([0.0, 0.0, 1.0, 1.0]) }], None);
            list.set_graphics_pipeline(&pipeline);
            list.set_graphics_root_signature(&rs);
            for (i, &visibility) in order.iter().enumerate() {
                let buffer = if visibility == 5 { &green } else { &red };
                list.set_root_argument_address_for(Bind::Graphics, rs.layout().offsets[i], buffer.gpu_address());
            }
            list.set_primitive_topology(4);
            full_viewport(&mut list);
            list.draw(3, 1, 0, 0);
            run(&dev, &mut list);
            let px = pixels(&rt);
            assert_eq!(at(&px, SIZE / 2, SIZE / 2), GREEN, "visibilities {order:?}: the pixel shader read the vertex shader's b0");
        }
    }

    /// CPU cost of recording draws through this layer, against a native Metal 4 app doing the
    /// same work by hand (write the draw's constants, bind them, draw): the overhead D3D12
    /// translation adds per draw. Run with
    /// `cargo test --release -p doors-d3d12 -- --ignored --nocapture perf`.
    #[test]
    #[ignore = "benchmark"]
    fn perf_draw_recording_overhead() {
        let Some((dev, rs)) = device() else { return };
        let pipeline = pipeline(&dev, &rs, Pso {
            vs: DEPTH_VS,
            ps: DEPTH_PS,
            input_layout: vec![element("POSITION", 6), element("COLOR", 2)],
            depth_format: Some(40),
            depth_stencil: DepthStencil::default(),
        });
        let vb = upload(&dev, &[[0.0f32; 7]; 3].concat());
        let ib = upload(&dev, &[0u16, 1, 2]);
        let rt = target(&dev, 28, flags::ALLOW_RENDER_TARGET);
        let depth = target(&dev, 40, flags::ALLOW_DEPTH_STENCIL);
        let draws = 20_000;
        let mut list = dev.command_list().unwrap();
        let begin = |list: &mut CommandList| {
            list.begin_render_pass(
                &[RenderTarget { texture: &rt, clear: Some([0.0; 4]) }],
                Some(&DepthTarget { texture: &depth, clear_depth: Some(1.0), clear_stencil: None }),
            );
            list.set_graphics_pipeline(&pipeline);
            list.set_root_layout_for(Bind::Graphics, 16.max(rs.layout().size as usize));
            list.set_primitive_topology(4);
            list.set_vertex_buffer(0, vb.gpu_address(), 28);
            list.set_index_buffer(ib.gpu_address(), 6, 57);
            full_viewport(list);
        };

        let mut best = [f64::MAX; 2];
        for _ in 0..5 {
            // Through Doors: a root constant changes every draw, as with per-object constants.
            list.reset();
            begin(&mut list);
            let t = Instant::now();
            for i in 0..draws {
                list.set_root_constants_for(Bind::Graphics, 0, 0, &[i as u32]);
                list.draw_indexed(3, 1, 0, 0, 0);
            }
            best[0] = best[0].min(t.elapsed().as_secs_f64());
            run(&dev, &mut list);

            // Raw Metal 4: the same encoder calls with no translation.
            list.reset();
            begin(&mut list);
            let ring = upload(&dev, &vec![0u8; draws * 64]);
            let enc = list.render.clone().unwrap();
            let table = list.render_table.clone();
            // SAFETY: the GPU isn't reading it yet.
            let cpu = unsafe { ring.map::<u32>() }.unwrap();
            let t = Instant::now();
            for i in 0..draws {
                // A native Metal app writes its per-draw constants too.
                cpu[16 * i] = i as u32;
                // SAFETY: resident buffers; same calls the layer makes.
                unsafe {
                    table.setAddress_atIndex(ring.gpu_address() + 64 * i as u64, TOP_LEVEL_SLOT);
                    enc.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferLength_instanceCount_baseVertex_baseInstance(
                        MTLPrimitiveType::Triangle, 3, MTLIndexType::UInt16, ib.gpu_address(), 6, 1, 0, 0,
                    );
                }
            }
            best[1] = best[1].min(t.elapsed().as_secs_f64());
            run(&dev, &mut list);
        }
        // ExecuteIndirect: the same draws from one argument buffer, against Metal's own indirect
        // draw loop.
        let sig = crate::indirect::CommandSignature::new(&[crate::indirect::IndirectArgument::DrawIndexed], 20).unwrap();
        let args = upload(&dev, &[[3u32, 1, 0, 0, 0]; 1].repeat(draws).concat());
        let mut indirect = [f64::MAX; 2];
        for _ in 0..5 {
            list.reset();
            begin(&mut list);
            let t = Instant::now();
            list.execute_indirect(&sig, draws as u32, &args, 0, None);
            indirect[0] = indirect[0].min(t.elapsed().as_secs_f64());
            run(&dev, &mut list);
            list.reset();
            begin(&mut list);
            let enc = list.render.clone().unwrap();
            let t = Instant::now();
            for i in 0..draws as u64 {
                // SAFETY: resident buffers.
                unsafe {
                    enc.drawIndexedPrimitives_indexType_indexBuffer_indexBufferLength_indirectBuffer(
                        MTLPrimitiveType::Triangle, MTLIndexType::UInt16, ib.gpu_address(), 6, args.gpu_address() + 20 * i,
                    )
                };
            }
            indirect[1] = indirect[1].min(t.elapsed().as_secs_f64());
            run(&dev, &mut list);
        }
        let per = |s: f64| s * 1e9 / draws as f64;
        let (ei, ei_raw) = (per(indirect[0]), per(indirect[1]));
        eprintln!("ExecuteIndirect: doors {ei:.0} ns/command, raw Metal {ei_raw:.0} ns/command");
        assert!(ei < ei_raw * 1.3 + 10.0, "ExecuteIndirect costs too much per command: {ei:.0} vs {ei_raw:.0} ns");
        let (doors, raw) = (per(best[0]), per(best[1]));
        eprintln!("draw recording: doors {doors:.0} ns/draw, raw Metal {raw:.0} ns/draw, overhead {:.0} ns", doors - raw);
        assert!(doors < raw * 1.5 + 30.0, "translation costs too much per draw: {doors:.0} vs {raw:.0} ns");
    }
}
