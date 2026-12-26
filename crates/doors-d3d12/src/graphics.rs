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
    MTLLinkedFunctions, MTLMeshRenderPipelineDescriptor, MTLSamplePosition, MTLSize, MTLTextureType, MTLPipelineOption, MTLRenderPipelineColorAttachmentDescriptorArray,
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

/// `D3D12_DEPTH_STENCIL_DESC`, with what `DESC1` and `DESC2` add.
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
    /// The back face's own read and write masks (`DESC2`); the front's otherwise.
    pub back_masks: Option<(u8, u8)>,
    /// `DepthBoundsTestEnable` (`DESC1`), on GPUs that have the test
    /// ([`Device::supports_depth_bounds`]).
    pub depth_bounds: bool,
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
            back_masks: None,
            depth_bounds: false,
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
    /// In the integer units of `D3D12_RASTERIZER_DESC`; `DESC1` allows fractions.
    pub depth_bias: f32,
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
            depth_bias: 0.0,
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
    /// One view of a pipeline with view instancing: Metal moves its draws to other viewports and
    /// target array slices only in pipelines made for vertex amplification.
    pub view: bool,
    pub rasterizer: Rasterizer,
}

/// `ID3D12PipelineState` for graphics. Cloning shares the Metal objects.
#[derive(Clone)]
pub struct GraphicsPipeline {
    state: crate::spare::State,
    depth_stencil: Option<Retained<ProtocolObject<dyn MTLDepthStencilState>>>,
    cull: MTLCullMode,
    winding: MTLWinding,
    fill: MTLTriangleFillMode,
    depth_bias: [f32; 3],
    clip: MTLDepthClipMode,
    draw_params: bool,
    /// Whether it tests depth bounds; `None` on GPUs without the test.
    depth_bounds: Option<bool>,
    /// Emulated geometry pipelines draw with mesh threadgroups.
    pub(crate) geometry: Option<GeometryDraw>,
    /// Mesh pipelines draw with `DispatchMesh`: threads per amplification (object) threadgroup,
    /// and per mesh threadgroup.
    pub(crate) mesh: Option<[MTLSize; 2]>,
    /// Its pixel shader has rasterizer-ordered views ([`crate::shader::feature::ORDERED_VIEWS`]).
    pub ordered: bool,
    /// Its pixel shader may write to memory ([`crate::shader::writes_memory`]): a barrier on that
    /// ends the pass, as a tile-based GPU can't wait for a pass's own pixel shaders inside it.
    pub writes: bool,
    /// Its mesh function needs the viewports' sizes ([`crate::conservative`]).
    conservative: bool,
    /// Stream output.
    pub(crate) capture: Option<crate::stream_out::SharedCapture>,
    /// Its raster sample count, which a pass with no attachments takes.
    samples: usize,
    /// The same pipeline with vertices fetched by its shaders, for indirect draws that change
    /// buffers.
    pub fetching: Option<std::sync::Arc<Fetching>>,
    /// View instancing: draws go once for each.
    pub views: Option<std::sync::Arc<Views>>,
    /// What breadcrumbs call it ([`crate::breadcrumbs`]): which shaders it runs.
    pub label: Option<std::sync::Arc<str>>,
}

/// The views of a pipeline with view instancing (`D3D12_VIEW_INSTANCING_DESC`).
pub struct Views {
    /// Each view's own pipeline, which knows its `SV_ViewID`, and what it adds to the viewport
    /// and render target array indices.
    pub each: Vec<(GraphicsPipeline, [u32; 2])>,
    /// `SetViewInstanceMask` picks which are drawn.
    pub masked: bool,
}

/// A pipeline made when it's first needed.
pub struct Fetching {
    make: Box<dyn Fn() -> Result<GraphicsPipeline> + Send + Sync>,
    made: std::sync::OnceLock<Option<Box<GraphicsPipeline>>>,
}

impl Fetching {
    pub fn new(make: impl Fn() -> Result<GraphicsPipeline> + Send + Sync + 'static) -> Self {
        Self { make: Box::new(make), made: std::sync::OnceLock::new() }
    }

    pub(crate) fn get(&self) -> Option<&GraphicsPipeline> {
        let made = self.made.get_or_init(|| match (self.make)() {
            Ok(p) => Some(Box::new(p)),
            Err(e) => {
                unsupported!("a pipeline for indirect draws that change buffers: {e}");
                None
            }
        });
        made.as_deref()
    }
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
        let (r, w) = ds.back_masks.unwrap_or((r, w));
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

/// The object function of an emulated pipeline's vertex shader, and what to link with it.
fn object_vertex(
    device: &ProtocolObject<dyn MTLDevice>,
    vertex: &[u8],
    stage_in: &[u8],
    constants: &MTLFunctionConstantValues,
) -> Result<(Retained<ProtocolObject<dyn MTLFunction>>, Retained<MTLLinkedFunctions>)> {
    let library = shader::load_library(device, vertex)?;
    if stage_in.is_empty() {
        // Ours ([`crate::dxbc_mesh`]), which fetches its inputs itself.
        let object = library.newFunctionWithName(&NSString::from_str("doors_object")).ok_or(Error::Create("object function"))?;
        return Ok((object, MTLLinkedFunctions::new()));
    }
    // Named after the shader's own DXIL entry point, which D3D12 never names.
    let names = library.functionNames();
    let name = names.iter().find(|n| n.to_string().ends_with(".dxil_irconverter_object_shader")).ok_or(Error::Create("object function"))?;
    let object = library.newFunctionWithName_constantValues_error(&name, constants).map_err(|e| {
        unsupported!("object function: {}", e.localizedDescription());
        Error::Metal { what: "object function", message: e.localizedDescription().to_string() }
    })?;
    let stage_in_lib = shader::load_library(device, stage_in)?;
    let name = stage_in_lib.functionNames().firstObject().ok_or(Error::Create("stage-in function"))?;
    let stage_in = stage_in_lib.newFunctionWithName(&name).ok_or(Error::Create("stage-in function"))?;
    let linked = MTLLinkedFunctions::new();
    linked.setFunctions(Some(&objc2_foundation::NSArray::from_retained_slice(&[stage_in])));
    Ok((object, linked))
}

/// A mesh pipeline's attachments and sampling.
fn mesh_targets(md: &MTLMeshRenderPipelineDescriptor, desc: &GraphicsPipelineDesc) -> Result<()> {
    // SAFETY: a sample count; Metal checks it at the pipeline's creation.
    unsafe { md.setRasterSampleCount(desc.sample_count.max(1) as usize) };
    if desc.view {
        // SAFETY: every Metal 4 GPU has two.
        unsafe { md.setMaxVertexAmplificationCount(2) };
    }
    if desc.rasterizer.alpha_to_coverage {
        md.setAlphaToCoverageEnabled(true);
    }
    color_attachments(&md.colorAttachments(), desc)?;
    if let Some(format) = depth_format(desc)? {
        md.setDepthAttachmentPixelFormat(format);
        if has_stencil_format(format) {
            md.setStencilAttachmentPixelFormat(format);
        }
    }
    Ok(())
}

fn size3(v: [u32; 3]) -> MTLSize {
    MTLSize { width: v[0] as usize, height: v[1] as usize, depth: v[2] as usize }
}

impl Device {
    /// A pipeline of a mesh shader (`desc.vs`, converted for [`Stage::Mesh`]) and maybe an
    /// amplification shader.
    ///
    /// [`Stage::Mesh`]: shader::Stage::Mesh
    pub fn mesh_pipeline(&self, desc: &GraphicsPipelineDesc, amplification: Option<&Converted>) -> Result<GraphicsPipeline> {
        let device = self.mtl();
        let threads = |s: &Converted| s.threadgroup.map(size3).ok_or(Error::Create("mesh pipeline of unknown [numthreads]"));
        let one = MTLSize { width: 1, height: 1, depth: 1 };
        let sizes = [amplification.map(threads).transpose()?.unwrap_or(one), threads(desc.vs)?];
        let object = amplification.map(|a| function(device, a)).transpose()?;
        let mesh = function(device, desc.vs)?;
        let fragment = mesh_fragment(device, desc.ps)?;
        let md = MTLMeshRenderPipelineDescriptor::new();
        // SAFETY: functions from the converter's libraries, of the stages they're set as.
        unsafe {
            md.setObjectFunction(object.as_deref());
            md.setMeshFunction(Some(&mesh));
            md.setFragmentFunction(Some(&fragment));
        }
        mesh_targets(&md, desc)?;
        let state = device
            .newRenderPipelineStateWithMeshDescriptor_options_reflection_error(&md, MTLPipelineOption::None, None)
            .map_err(|e| Error::Metal { what: "mesh pipeline", message: e.localizedDescription().to_string() })?;
        let mut p = self.finish_pipeline(desc, state, None)?;
        p.mesh = Some(sizes);
        Ok(p)
    }

    /// `CreateGraphicsPipelineState`.
    pub fn graphics_pipeline(&self, desc: &GraphicsPipelineDesc) -> Result<GraphicsPipeline> {
        if let Some(gs) = desc.geometry {
            return self.geometry_pipeline(desc, gs);
        }
        let state = plain_state(self.mtl(), desc, true)?;
        let state = match self.make_again(desc) {
            Some(make) => crate::spare::State::spare(state, make),
            None => state.into(),
        };
        self.finish_pipeline(desc, state, None)
    }

    /// How to make a pipeline's Metal state again from the shader cache, if its shaders are there.
    fn make_again(&self, desc: &GraphicsPipelineDesc) -> Option<impl Fn() -> crate::spare::Metal + Send + Sync + 'static> {
        use crate::shader_cache;
        let stored = |s: &Converted| s.cached.filter(shader_cache::stored);
        if crate::log::skipped("sparepipelines") {
            return None;
        }
        let vs = stored(desc.vs)?;
        let ps = match desc.ps {
            Some(ps) => Some(stored(ps)?),
            None => None,
        };
        let device = Shared(self.device_retained());
        let (input_layout, render_targets, blend) = (desc.input_layout.clone(), desc.render_targets.clone(), desc.blend.clone());
        let (depth_format, sample_count, depth_stencil) = (desc.depth_format, desc.sample_count, desc.depth_stencil);
        let (topology_type, view, rasterizer) = (desc.topology_type, desc.view, desc.rasterizer);
        Some(move || {
            let device = &device;
            let made = |vs: &Converted, ps: Option<&Converted>, input_layout: Vec<InputElement>, rasterize| {
                let desc = GraphicsPipelineDesc {
                    vs,
                    geometry: None,
                    ps,
                    input_layout,
                    render_targets: render_targets.clone(),
                    blend: blend.clone(),
                    depth_format,
                    sample_count,
                    depth_stencil,
                    topology_type,
                    view,
                    rasterizer,
                };
                plain_state(&device.0, &desc, rasterize)
            };
            let again = || {
                let missing = || Error::Create("pipeline again: its shader left the cache");
                let vs = shader_cache::get(&vs).ok_or_else(missing)?;
                let ps = ps.map(|k| shader_cache::get(&k).ok_or_else(missing)).transpose()?;
                made(&vs, ps.as_ref(), input_layout.clone(), true)
            };
            again().unwrap_or_else(|e| {
                // Someone deleted the cache while the game ran. Draws with it draw nothing.
                unsupported!("{e}");
                let nothing = Converted::source("vertex void doors_nowhere() {}", "doors_nowhere", shader::Stage::Vertex);
                made(&nothing, None, Vec::new(), false).expect("a pipeline that draws nothing")
            })
        })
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
        let (object, linked) = object_vertex(device, &gs.vertex.metallib, &gs.stage_in, &constants)?;
        let geometry_lib = shader::load_library(device, &gs.geometry.metallib)?;
        let mesh = geometry_lib
            .newFunctionWithName_constantValues_error(&NSString::from_str(&gs.geometry.entry), &constants)
            .map_err(fail("mesh function"))?;

        let md = MTLMeshRenderPipelineDescriptor::new();
        let fragment = mesh_fragment(device, desc.ps)?;
        // SAFETY: functions from the converter's libraries, of the stages they're set as.
        unsafe {
            md.setObjectFunction(Some(&object));
            md.setMeshFunction(Some(&mesh));
            md.setFragmentFunction(Some(&fragment).filter(|_| !gs.hidden).map(|f| &**f));
        }
        md.setRasterizationEnabled(!gs.hidden);
        md.setObjectLinkedFunctions(Some(&linked));
        mesh_targets(&md, desc)?;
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
        let mesh = match &ts.geometry {
            Some((gs, _)) => {
                let constants = MTLFunctionConstantValues::new();
                // SAFETY: as above.
                unsafe {
                    constants.setConstantValue_type_withName(
                        std::ptr::NonNull::from(&enabled).cast(),
                        MTLDataType::Bool,
                        &NSString::from_str("tessellationEnabled"),
                    );
                    constants.setConstantValue_type_withName(
                        std::ptr::NonNull::from(&size).cast(),
                        MTLDataType::Int,
                        &NSString::from_str("vertex_shader_output_size_fc"),
                    );
                }
                shader::load_library(device, &gs.metallib)?
                    .newFunctionWithName_constantValues_error(&NSString::from_str(&gs.entry), &constants)
                    .map_err(fail("geometry function"))?
            }
            None => domain_lib.newFunctionWithName(&NSString::from_str(passthrough)).ok_or(Error::Create("pass-through mesh function"))?,
        };

        let md = MTLMeshRenderPipelineDescriptor::new();
        let fragment = mesh_fragment(device, desc.ps)?;
        // SAFETY: functions from the converter's libraries, of the stages they're set as.
        unsafe {
            md.setObjectFunction(Some(&object));
            md.setMeshFunction(Some(&mesh));
            md.setFragmentFunction(Some(&fragment));
        }
        let object_linked = MTLLinkedFunctions::new();
        object_linked.setFunctions(Some(&objc2_foundation::NSArray::from_retained_slice(&[stage_in, hull])));
        md.setObjectLinkedFunctions(Some(&object_linked));
        let mesh_linked = MTLLinkedFunctions::new();
        mesh_linked.setFunctions(Some(&objc2_foundation::NSArray::from_retained_slice(&[tessellator, domain])));
        md.setMeshLinkedFunctions(Some(&mesh_linked));
        mesh_targets(&md, desc)?;
        let state = device
            .newRenderPipelineStateWithMeshDescriptor_options_reflection_error(&md, MTLPipelineOption::None, None)
            .map_err(fail("tessellation pipeline"))?;
        let draw = GeometryDraw {
            vertex_size: ts.vertex_output_size,
            max_input_primitives: ts.max_input_primitives_per_mesh_threadgroup,
            gs_instances: ts.geometry.as_ref().map_or(1, |(_, instances)| *instances),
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

    /// A tessellation pipeline of shader model 5 shaders.
    pub fn mesh_tessellation_pipeline(&self, desc: &GraphicsPipelineDesc, t: &shader::MeshTessellation) -> Result<GraphicsPipeline> {
        let device = self.mtl();
        let (object, mesh, fragment) = (function(device, &t.object)?, function(device, &t.mesh)?, mesh_fragment(device, desc.ps)?);
        let md = MTLMeshRenderPipelineDescriptor::new();
        // SAFETY: functions of the stages they're set as.
        unsafe {
            md.setObjectFunction(Some(&object));
            md.setMeshFunction(Some(&mesh));
            md.setFragmentFunction(Some(&fragment));
        }
        mesh_targets(&md, desc)?;
        let state = device
            .newRenderPipelineStateWithMeshDescriptor_options_reflection_error(&md, MTLPipelineOption::None, None)
            .map_err(|e| Error::Metal { what: "DXBC tessellation pipeline", message: e.localizedDescription().to_string() })?;
        let tessellation = TessellationDraw {
            output_primitive: t.output_primitive,
            patches_per_object_threadgroup: 1,
            control_points: t.control_points,
            threads_per_patch: t.threads,
            tables: 0,
        };
        let draw = GeometryDraw { vertex_size: 16, max_input_primitives: crate::dxbc_mesh::LANES, gs_instances: 1, tessellation: Some(tessellation) };
        self.finish_pipeline(desc, state, Some(draw))
    }

    /// Makes `pipeline`, of `desc`, stream out what its vertex shader outputs: `vs`, whose DXIL
    /// container is `container`.
    pub fn stream_vertices_out(
        &self,
        pipeline: &mut GraphicsPipeline,
        desc: &GraphicsPipelineDesc,
        vs: &shader::ObjectVertex,
        container: &[u8],
        so: &crate::stream_out::StreamOutput,
    ) -> Result<()> {
        use crate::stream_out::Capture;
        let fail = |message: String| Error::Metal { what: "stream output", message };
        let (outputs, size) = crate::stream_out::output_layout(container).map_err(fail)?;
        if size != vs.output_size {
            return Err(fail(format!("vertices of {} bytes, not {size}", vs.output_size)));
        }
        let vertices = desc.topology_type.clamp(1, 3);
        let source = crate::stream_out::vertices_source(&so.copies(0, &outputs).map_err(fail)?, size, vertices);
        let device = self.mtl();
        let library = shader::compile_source(device, source.as_bytes())?;
        let mesh = library.newFunctionWithName(&NSString::from_str("doors_stream_out")).ok_or(Error::Create("stream output function"))?;
        let constants = MTLFunctionConstantValues::new();
        let no = objc2::runtime::Bool::NO;
        // SAFETY: a bool that lives through the call.
        unsafe { constants.setConstantValue_type_withName(std::ptr::NonNull::from(&no).cast(), MTLDataType::Bool, &NSString::from_str("tessellationEnabled")) };
        let (object, linked) = object_vertex(device, &vs.vertex.metallib, &vs.stage_in, &constants)?;
        let md = MTLMeshRenderPipelineDescriptor::new();
        // SAFETY: functions of the stages they're set as.
        unsafe {
            md.setObjectFunction(Some(&object));
            md.setMeshFunction(Some(&mesh));
        }
        md.setObjectLinkedFunctions(Some(&linked));
        md.setRasterizationEnabled(false);
        mesh_targets(&md, desc)?;
        let state = device
            .newRenderPipelineStateWithMeshDescriptor_options_reflection_error(&md, MTLPipelineOption::None, None)
            .map_err(|e| fail(e.localizedDescription().to_string()))?;
        pipeline.capture = Some(std::sync::Arc::new(Capture::Vertices {
            state,
            advance: Capture::kernel(device, &library, "doors_stream_out_advance").map_err(fail)?,
            draw: GeometryDraw { vertex_size: size, max_input_primitives: 32, gs_instances: 1, tessellation: None },
            strides: so.strides(0),
            vertices,
            rasterizes: so.rasterized == Some(0),
        }));
        Ok(())
    }

    /// Makes `pipeline`, whose shaders came with `recording`, stream out what its geometry shader
    /// emits.
    pub fn stream_geometry_out(
        &self,
        pipeline: &mut GraphicsPipeline,
        recording: crate::stream_out::Recording,
        so: &crate::stream_out::StreamOutput,
    ) -> Result<()> {
        use crate::stream_out::Capture;
        let fail = |message: String| Error::Metal { what: "stream output", message };
        let device = self.mtl();
        let library = shader::compile_source(device, crate::stream_out::geometry_source(&recording).as_bytes())?;
        let kernel = |name: &str| Capture::kernel(device, &library, name).map_err(fail);
        let copies = (0..crate::stream_out::SLOTS)
            .filter(|s| recording.streams(*s))
            .map(|s| Ok((s, kernel(&format!("doors_stream_copy{s}"))?, so.strides(s as u32))))
            .collect::<Result<_>>()?;
        pipeline.capture = Some(std::sync::Arc::new(Capture::Geometry {
            draw: pipeline.geometry.ok_or(Error::Create("stream output of a geometry pipeline"))?,
            count: kernel("doors_stream_count")?,
            scan: kernel("doors_stream_scan")?,
            advance: kernel("doors_stream_advance")?,
            copies,
            recording,
        }));
        Ok(())
    }

    /// A pipeline that rasterizes conservatively: `vs` is its vertex shader, and `container` and
    /// `ps` the DXIL it and the pixel shader came from.
    pub fn conservative_pipeline(
        &self,
        desc: &GraphicsPipelineDesc,
        vs: &shader::ObjectVertex,
        container: &[u8],
        ps: Option<&[u8]>,
        corners: &[crate::dxil_corners::Corner],
        grow: bool,
    ) -> Result<GraphicsPipeline> {
        vertices_by_mesh((self.mtl(), self.supports_depth_bounds()), desc, vs, container, (ps, corners), grow)
    }

    /// Makes `pipeline`, whose geometry shader is recorded, rasterize what it emits
    /// conservatively. `gs` and `ps` are the DXIL its shaders came from.
    pub fn rasterize_recorded(
        &self,
        pipeline: &mut GraphicsPipeline,
        desc: &GraphicsPipelineDesc,
        recording: crate::stream_out::Recording,
        gs: &[u8],
        ps: Option<&[u8]>,
        corners: &[crate::dxil_corners::Corner],
    ) -> Result<()> {
        let everything = crate::dxil_stream::everything(gs).map_err(|message| Error::Metal { what: "conservative rasterization", message })?;
        let outputs = crate::dxil_stream::recorded_outputs(&everything);
        let state = mesh_state(self.mtl(), desc, None, &outputs, (ps, corners), &crate::conservative::From::Recording(&recording), true)?;
        let draw = pipeline.geometry.ok_or(Error::Create("conservative geometry pipeline"))?;
        pipeline.make_conservative();
        pipeline.capture = Some(std::sync::Arc::new(crate::stream_out::Capture::Conservative { state, draw, recording }));
        Ok(())
    }

    /// Whether pixel shaders can have rasterizer-ordered views.
    pub fn supports_ordered_views(&self) -> bool {
        self.mtl().areRasterOrderGroupsSupported()
    }

    fn finish_pipeline(
        &self,
        desc: &GraphicsPipelineDesc,
        state: impl Into<crate::spare::State>,
        geometry: Option<GeometryDraw>,
    ) -> Result<GraphicsPipeline> {
        finish(self.mtl(), self.supports_depth_bounds(), desc, state, geometry)
    }

    /// The variant of a pipeline of triangles whose vertex shader fetches from memory, made when
    /// it's needed: `vs` and `ps` are what its shaders came from.
    pub fn fetching(&self, desc: &GraphicsPipelineDesc, rs: std::sync::Arc<shader::RootSignatureObject>, vs: &[u8], ps: Option<&[u8]>) -> Fetching {
        let (device, depth_bounds) = (Shared(self.device_retained()), self.supports_depth_bounds());
        let (vs, ps) = (vs.to_vec(), ps.map(<[u8]>::to_vec));
        let fragment = desc.ps.cloned();
        let (input_layout, render_targets, blend) = (desc.input_layout.clone(), desc.render_targets.clone(), desc.blend.clone());
        let (depth_format, sample_count, depth_stencil) = (desc.depth_format, desc.sample_count, desc.depth_stencil);
        let (topology_type, view, rasterizer) = (desc.topology_type, desc.view, desc.rasterizer);
        Fetching::new(move || {
            let vertex = shader::convert_object_vertex(&vs, &input_layout, Some(&rs.converter))?;
            let desc = GraphicsPipelineDesc {
                vs: &vertex.vertex,
                geometry: None,
                ps: fragment.as_ref(),
                input_layout: input_layout.clone(),
                render_targets: render_targets.clone(),
                blend: blend.clone(),
                depth_format,
                sample_count,
                depth_stencil,
                topology_type,
                view,
                rasterizer,
            };
            let device = &device;
            vertices_by_mesh((&device.0, depth_bounds), &desc, &vertex, &vs, (ps.as_deref(), &[]), false)
        })
    }
}

/// The Metal state of a pipeline of a vertex and maybe a pixel shader.
fn plain_state(device: &ProtocolObject<dyn MTLDevice>, desc: &GraphicsPipelineDesc, rasterize: bool) -> Result<crate::spare::Metal> {
    let vs = function(device, desc.vs)?;
    let pd = MTLRenderPipelineDescriptor::new();
    pd.setVertexFunction(Some(&vs));
    pd.setRasterizationEnabled(rasterize);
    if let Some(ps) = desc.ps {
        let ps = function(device, ps)?;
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
    if desc.view {
        // SAFETY: every Metal 4 GPU has two.
        unsafe { pd.setMaxVertexAmplificationCount(2) };
    }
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

    device.newRenderPipelineStateWithDescriptor_error(&pd).map_err(|e| Error::Metal {
        what: "graphics pipeline",
        message: e.localizedDescription().to_string(),
    })
}

/// A Metal device to share between threads, as Metal says it may be.
struct Shared(Retained<ProtocolObject<dyn MTLDevice>>);
// SAFETY: MTLDevice is thread-safe.
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

/// Vertices of a vertex shader in the object stage, as triangles from a mesh function, grown
/// or as they are.
fn vertices_by_mesh(
    (device, depth_bounds): (&ProtocolObject<dyn MTLDevice>, bool),
    desc: &GraphicsPipelineDesc,
    vs: &shader::ObjectVertex,
    container: &[u8],
    (ps, corners): (Option<&[u8]>, &[crate::dxil_corners::Corner]),
    grow: bool,
) -> Result<GraphicsPipeline> {
    use crate::conservative::{From, TRIANGLES};
    let fail = |message: String| Error::Metal { what: "conservative rasterization", message };
    let (outputs, size) = crate::stream_out::output_layout(container).map_err(fail)?;
    if size != vs.output_size {
        return Err(fail(format!("vertices of {} bytes, not {size}", vs.output_size)));
    }
    let constants = MTLFunctionConstantValues::new();
    let no = objc2::runtime::Bool::NO;
    // SAFETY: a bool that lives through the call.
    unsafe { constants.setConstantValue_type_withName(std::ptr::NonNull::from(&no).cast(), MTLDataType::Bool, &NSString::from_str("tessellationEnabled")) };
    let object = object_vertex(device, &vs.vertex.metallib, &vs.stage_in, &constants)?;
    let state = mesh_state(device, desc, Some(object), &outputs, (ps, corners), &From::Payload { size }, grow)?;
    let draw = GeometryDraw { vertex_size: size, max_input_primitives: TRIANGLES, gs_instances: 1, tessellation: None };
    let mut pipeline = finish(device, depth_bounds, desc, state, Some(draw))?;
    if grow {
        pipeline.make_conservative();
    }
    Ok(pipeline)
}

fn mesh_state(
    device: &ProtocolObject<dyn MTLDevice>,
    desc: &GraphicsPipelineDesc,
    object: Option<(Retained<ProtocolObject<dyn MTLFunction>>, Retained<MTLLinkedFunctions>)>,
    outputs: &[crate::stream_out::Output],
    (ps, corners): (Option<&[u8]>, &[crate::dxil_corners::Corner]),
    from: &crate::conservative::From,
    grow: bool,
) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    let fail = |message: String| Error::Metal { what: "conservative rasterization", message };
    let inputs = ps.map(crate::conservative::inputs).transpose().map_err(fail)?.unwrap_or_default();
    let source = crate::conservative::source(outputs, (&inputs, corners), from, desc.rasterizer.depth_clip, desc.sample_count, grow).map_err(fail)?;
    let library = shader::compile_source(device, source.as_bytes())?;
    let mesh = library.newFunctionWithName(&NSString::from_str("doors_conservative")).ok_or(Error::Create("conservative rasterization function"))?;
    let fragment = mesh_fragment(device, desc.ps)?;
    let md = MTLMeshRenderPipelineDescriptor::new();
    // SAFETY: functions of the stages they're set as.
    unsafe {
        md.setObjectFunction(object.as_ref().map(|(o, _)| &**o));
        md.setMeshFunction(Some(&mesh));
        md.setFragmentFunction(Some(&fragment));
    }
    if let Some((_, linked)) = &object {
        md.setObjectLinkedFunctions(Some(linked));
    }
    mesh_targets(&md, desc)?;
    device
        .newRenderPipelineStateWithMeshDescriptor_options_reflection_error(&md, MTLPipelineOption::None, None)
        .map_err(|e| fail(e.localizedDescription().to_string()))
}

fn finish(
    device: &ProtocolObject<dyn MTLDevice>,
    depth_bounds: bool,
    desc: &GraphicsPipelineDesc,
    state: impl Into<crate::spare::State>,
    geometry: Option<GeometryDraw>,
) -> Result<GraphicsPipeline> {
    let depth_stencil = match desc.depth_format {
        Some(_) => Some(depth_stencil_state(device, &desc.depth_stencil)?),
        None => None,
    };
    let r = &desc.rasterizer;
    Ok(GraphicsPipeline {
        state: state.into(),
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
        depth_bias: [r.depth_bias, r.slope_scaled_depth_bias, r.depth_bias_clamp],
        clip: if r.depth_clip { MTLDepthClipMode::Clip } else { MTLDepthClipMode::Clamp },
        draw_params: desc.vs.needs_draw_params,
        depth_bounds: {
            let supported = depth_bounds;
            if desc.depth_stencil.depth_bounds && !supported {
                unsupported!("depth bounds test: this GPU has none");
            }
            supported.then_some(desc.depth_stencil.depth_bounds)
        },
        geometry,
        mesh: None,
        ordered: false,
        writes: false,
        conservative: false,
        capture: None,
        fetching: None,
        views: None,
        samples: desc.sample_count.max(1) as usize,
        label: None,
    })
}

impl GraphicsPipeline {
    /// Its mesh function clips to the depth planes itself: what's past the triangle isn't cut off.
    fn make_conservative(&mut self) {
        self.conservative = true;
        self.clip = MTLDepthClipMode::Clamp;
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
        let (mut w, mut h) = (size.0.min(16384), size.1.min(16384));
        // Stream output needs a pass to draw in, not one to draw on.
        if self.pipeline.as_ref().is_some_and(|p| p.capture.is_some()) {
            (w, h) = (w.max(1), h.max(1));
        }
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

/// `D3D12_RENDER_PASS_BEGINNING_ACCESS` for a colour target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PassBegin {
    Preserve,
    Discard,
    Clear([f32; 4]),
}

/// `D3D12_RENDER_PASS_ENDING_ACCESS` for a colour target.
#[derive(Clone)]
pub enum PassEnd {
    Preserve,
    Discard,
    /// The whole target averaged into one subresource of `into`, keeping the samples or not.
    Resolve { into: Texture, level: u32, slice: u32, keep: bool },
}

/// One of `BeginRenderPass`'s render targets.
pub struct PassTarget<'a> {
    pub texture: Option<&'a Texture>,
    pub begin: PassBegin,
    pub end: PassEnd,
}

/// `BeginRenderPass`'s depth-stencil target.
pub struct PassDepth<'a> {
    pub texture: &'a Texture,
    pub clear_depth: Option<f32>,
    pub clear_stencil: Option<u8>,
    /// Neither plane's contents matter at the start.
    pub discard: bool,
    /// Which planes don't matter after the end: depth, stencil.
    pub drop: (bool, bool),
}

/// What a D3D12 render pass said about its targets.
#[derive(Default)]
struct PassState {
    /// Contents that don't matter at the start; emptied when the pass opens.
    unneeded: Vec<Tex>,
    ends: Vec<(Tex, PassEnd)>,
    drop_depth: (bool, bool),
    opened: bool,
    ending: bool,
}

impl PassState {
    /// As Metal's pass opens with `t` attached: whether its contents don't matter, and what
    /// happens to it at the end when that isn't being kept.
    fn opening(&mut self, t: &Tex) -> (bool, Option<PassEnd>) {
        self.opened = true;
        let unneeded = self.unneeded.iter().position(|u| same(u, t)).map(|i| self.unneeded.swap_remove(i)).is_some();
        (unneeded, self.end_of(t).cloned())
    }

    fn end_of(&self, t: &Tex) -> Option<&PassEnd> {
        self.ends.iter().find(|(e, _)| same(e, t)).map(|(_, e)| e)
    }
}

/// `kIRArgumentBufferDrawArgumentsBindPoint` / `kIRArgumentBufferUniformsBindPoint`: where
/// converted vertex shaders read SV_VertexID / SV_InstanceID bases and the index type.
const DRAW_ARGUMENTS_SLOT: usize = 4;
pub(crate) const DRAW_UNIFORMS_SLOT: usize = 5;
/// `kIRRuntimeTessellatorTablesBindPoint`: input slot 1's vertex buffer for plain pipelines.
const TESSELLATOR_TABLES_SLOT: usize = 7;
/// `kIRArgumentBufferHullDomainBindPoint`.
const HULL_DOMAIN_SLOT: usize = 3;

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
    /// The open pass has drawn, or may have, with a pixel shader that writes to memory.
    pub(crate) pass_writes: bool,
    /// The open pass's size, which scissor rectangles mustn't pass.
    pass_size: (usize, usize),
    /// The open pass's fragment stage has the table for rasterizer-ordered views.
    fragments_ordered: bool,
    pub(crate) pipeline: Option<GraphicsPipeline>,
    viewports: Vec<MTLViewport>,
    scissors: Vec<MTLScissorRect>,
    /// The open pass has no attachments (D3D12 UAV-only rasterization): its width, height and
    /// sample count, which the viewports, scissors and pipeline must fit.
    empty_pass: Option<(usize, usize, usize)>,
    /// Front and back faces' stencil references (`OMSetStencilRef` sets both).
    stencil_ref: (u32, u32),
    blend_factor: [f32; 4],
    /// `RSSetDepthBias` since the pipeline was set: bias, slope scale, clamp.
    depth_bias: Option<[f32; 3]>,
    /// `OMSetDepthBounds`; `None` is D3D12's initial 0 to 1.
    depth_bounds: Option<(f32, f32)>,
    /// `SetSamplePositions`, in Metal's 0 to 1 across the pixel. Empty: the standard pattern.
    sample_positions: Vec<MTLSamplePosition>,
    /// The D3D12 render pass being recorded ([`CommandList::begin_d3d12_render_pass`]).
    pass: Option<PassState>,
    /// An occlusion query heap's results buffer, attached when a pass opens.
    pub(crate) visibility: Option<Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>>,
    /// The running occlusion query: mode and offset in `visibility`.
    pub(crate) visibility_mode: Option<(objc2_metal::MTLVisibilityResultMode, u64)>,
    /// `IASetPrimitiveTopology`'s `D3D_PRIMITIVE_TOPOLOGY`, which emulated geometry draws need
    /// in full (adjacency included).
    topology: u32,
    /// `SetViewInstanceMask`: no views until it's called.
    pub(crate) view_mask: u32,
    /// What the view being drawn adds to the viewport and render target array indices.
    view: Option<[u32; 2]>,
    /// `IASetVertexBuffers`, as emulated geometry pipelines read them: their stage-in function
    /// takes every input slot's address, size and stride from one table at slot 6
    /// (`IRRuntimeVertexBuffers`), where other pipelines take input slot 0's buffer.
    vertex_buffers: [VertexBuffer; 31],
    /// Input slots up to the highest bound.
    vertex_buffer_count: usize,
    /// Slot 6 of the argument table holds that table, not input slot 0's buffer.
    slot0_replaced: bool,
    /// Slot 7 (input slot 1's buffer) holds the tessellator tables instead.
    pub(crate) slot1_replaced: bool,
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
    pub(crate) fn render(&self) -> &ProtocolObject<dyn MTL4RenderCommandEncoder> {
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
            trace!("pass of no targets: {w}x{h}, {n} sample(s)");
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
            let (unneeded, end) = g.pass.as_mut().map_or((false, None), |p| p.opening(tex));
            match take_clear(&mut g.pending, tex) {
                Some(Clear::Color(c)) => {
                    ca.setLoadAction(MTLLoadAction::Clear);
                    ca.setClearColor(MTLClearColor { red: c[0], green: c[1], blue: c[2], alpha: c[3] });
                }
                // Discarded: its contents don't matter, so don't read them in.
                _ if unneeded || discarded(&g.discards, tex, (first, count), 0) => ca.setLoadAction(MTLLoadAction::DontCare),
                _ => ca.setLoadAction(MTLLoadAction::Load),
            }
            // A D3D12 render pass says what becomes of the target: settled when it ends.
            ca.setStoreAction(if end.is_some() { MTLStoreAction::Unknown } else { MTLStoreAction::Store });
            if let Some(PassEnd::Resolve { into, level, slice, .. }) = end {
                ca.setResolveTexture(Some(into.metal()));
                ca.setResolveLevel(level as usize);
                ca.setResolveSlice(slice as usize);
            }
        }
        if let Some(tex) = &g.depth {
            let (depth, stencil) = match take_clear(&mut g.pending, tex) {
                Some(Clear::DepthStencil { depth, stencil }) => (depth, stencil),
                _ => (None, None),
            };
            let unneeded = g.pass.as_mut().is_some_and(|p| p.opening(tex).0);
            let gone = (unneeded || discarded(&g.discards, tex, (0, 1), 0), unneeded || discarded(&g.discards, tex, (0, 1), 1));
            Self::depth_attachments(&pass, tex, depth, stencil, gone);
            // Dropped planes are settled at the end, like the colour targets'.
            let drop = g.pass.as_ref().map_or((false, false), |p| p.drop_depth);
            if drop.0 {
                pass.depthAttachment().setStoreAction(MTLStoreAction::Unknown);
            }
            if drop.1 && has_stencil(tex) {
                pass.stencilAttachment().setStoreAction(MTLStoreAction::Unknown);
            }
            layers = layers.min(target_layers(tex, 1));
        }
        if layers > 1 && layers != usize::MAX {
            pass.setRenderTargetArrayLength(layers);
        }
        // UAV-only rasterization: a pass with no attachments, as large as the viewports and
        // scissors reach, at the pipeline's sample count.
        g.empty_pass = empty;
        g.pass_size = empty.map(|(w, h, _)| (w, h)).unwrap_or_else(|| {
            let sizes = g.targets.iter().flatten().chain(g.depth.iter()).map(|t| (t.width(), t.height()));
            sizes.reduce(|a, b| (a.0.min(b.0), a.1.min(b.1))).unwrap_or_default()
        });
        g.pass_writes = g.pipeline.as_ref().is_some_and(|p| p.writes);
        if let Some((w, h, n)) = empty {
            pass.setRenderTargetWidth(w);
            pass.setRenderTargetHeight(h);
            // SAFETY: a sample count the pipeline was made with (1, 2, 4 or 8).
            unsafe { pass.setDefaultRasterSampleCount(n) };
        }
        let samples = g.targets.iter().flatten().chain(g.depth.iter()).map(|t| t.sampleCount()).next();
        if !g.sample_positions.is_empty() && samples == Some(g.sample_positions.len()) {
            // SAFETY: that many positions, copied by the call.
            unsafe { pass.setSamplePositions_count(g.sample_positions.as_ptr(), g.sample_positions.len()) };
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
            Self::apply_pipeline(&enc, p, g.depth_bounds);
        }
        if let Some([bias, slope, clamp]) = g.depth_bias {
            enc.setDepthBias_slopeScale_clamp(bias, slope, clamp);
        }
        if !g.viewports.is_empty() {
            Self::apply_viewports(&enc, &g.viewports);
        }
        if !g.scissors.is_empty() {
            Self::apply_scissors(&enc, &g.scissors, g.pass_size);
        }
        if let Some(view) = g.view {
            Self::apply_view(&enc, view);
        }
        enc.setStencilFrontReferenceValue_backReferenceValue(g.stencil_ref.0, g.stencil_ref.1);
        if let Some((mode, offset)) = g.visibility_mode {
            // SAFETY: inside the pass's visibility buffer.
            unsafe { enc.setVisibilityResultMode_offset(mode, offset as usize) };
        }
        let [r, gr, b, a] = g.blend_factor;
        enc.setBlendColorRed_green_blue_alpha(r, gr, b, a);
        let ordered = g.pipeline.as_ref().is_some_and(|p| p.ordered);
        self.render = Some(enc);
        self.graphics.fragments_ordered = false;
        self.order_fragments(ordered);
        true
    }

    fn apply_pipeline(enc: &ProtocolObject<dyn MTL4RenderCommandEncoder>, pipeline: &GraphicsPipeline, bounds: Option<(f32, f32)>) {
        enc.setRenderPipelineState(pipeline.state.get());
        enc.setCullMode(pipeline.cull);
        enc.setFrontFacingWinding(pipeline.winding);
        enc.setTriangleFillMode(pipeline.fill);
        enc.setDepthClipMode(pipeline.clip);
        let [bias, slope, clamp] = pipeline.depth_bias;
        enc.setDepthBias_slopeScale_clamp(bias, slope, clamp);
        if let Some(ds) = &pipeline.depth_stencil {
            enc.setDepthStencilState(Some(ds));
        }
        if let Some(on) = pipeline.depth_bounds {
            let (min, max) = bounds.filter(|_| on).unwrap_or((0.0, 1.0));
            enc.setDepthTestMinBound_maxBound(min, max);
        }
    }

    fn apply_viewports(enc: &ProtocolObject<dyn MTL4RenderCommandEncoder>, list: &[MTLViewport]) {
        let first = std::ptr::NonNull::new(list.as_ptr().cast_mut()).expect("non-empty");
        // SAFETY: `list` holds `list.len()` viewports and outlives the call.
        unsafe { enc.setViewports_count(first, list.len()) };
    }

    fn apply_scissors(enc: &ProtocolObject<dyn MTL4RenderCommandEncoder>, list: &[MTLScissorRect], (width, height): (usize, usize)) {
        let list: Vec<_> = list
            .iter()
            .map(|r| {
                let (x, y) = (r.x.min(width), r.y.min(height));
                MTLScissorRect { x, y, width: r.width.min(width - x), height: r.height.min(height - y) }
            })
            .collect();
        let first = std::ptr::NonNull::new(list.as_ptr().cast_mut()).expect("non-empty");
        // SAFETY: as above; they fit the pass.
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
        self.order_fragments(pipeline.ordered);
        self.graphics.pass_writes |= pipeline.writes;
        if let Some(enc) = self.render.as_deref() {
            // A pass with no attachments has the sample count of the pipeline it opened for.
            if self.graphics.empty_pass.is_some_and(|(_, _, n)| n != pipeline.samples) {
                self.graphics.pass_dirty = true;
            } else {
                Self::apply_pipeline(enc, pipeline, self.graphics.depth_bounds);
            }
        }
        trace!("SetPipelineState({})", pipeline.label.as_deref().unwrap_or("graphics"));
        self.draw_params = pipeline.draw_params;
        self.graphics.depth_bias = None; // the pipeline's own again
        self.graphics.pipeline = Some(pipeline.clone());
    }

    fn apply_view(enc: &ProtocolObject<dyn MTL4RenderCommandEncoder>, [viewport, target]: [u32; 2]) {
        let mapping = objc2_metal::MTLVertexAmplificationViewMapping { viewportArrayIndexOffset: viewport, renderTargetArrayIndexOffset: target };
        // SAFETY: one mapping, which outlives the call.
        unsafe { enc.setVertexAmplificationCount_viewMappings(1, &raw const mapping) };
    }

    /// `SetViewInstanceMask`; gives back what it was.
    pub fn set_view_instance_mask(&mut self, mask: u32) -> u32 {
        std::mem::replace(&mut self.graphics.view_mask, mask)
    }

    /// Draws with each view of a pipeline with view instancing. `false` for any other, which
    /// draws once, itself.
    pub(crate) fn each_view(&mut self, mut draw: impl FnMut(&mut Self)) -> bool {
        let Some(own) = self.graphics.pipeline.as_ref().filter(|p| p.views.is_some()).cloned() else { return false };
        let views = own.views.clone().expect("just checked");
        let mask = if views.masked { self.graphics.view_mask } else { u32::MAX };
        for (_, (pipeline, view)) in views.each.iter().enumerate().filter(|(i, _)| mask >> i & 1 != 0) {
            self.swap_graphics_pipeline(pipeline);
            self.graphics.view = Some(*view);
            if let Some(enc) = self.render.as_deref() {
                Self::apply_view(enc, *view);
            }
            draw(self);
        }
        self.graphics.view = None;
        if let Some(enc) = self.render.as_deref() {
            Self::apply_view(enc, [0, 0]);
        }
        self.swap_graphics_pipeline(&own);
        true
    }

    /// Another pipeline without what `SetPipelineState` resets.
    pub(crate) fn swap_graphics_pipeline(&mut self, pipeline: &GraphicsPipeline) {
        let bias = self.graphics.depth_bias;
        self.set_graphics_pipeline(pipeline);
        if let Some([bias, slope, clamp]) = bias {
            self.set_depth_bias(bias, clamp, slope);
        }
    }

    /// `SetGraphicsRootSignature`: graphics root arguments start over in `rs`'s layout, with
    /// its static samplers in place.
    pub fn set_graphics_root_signature(&mut self, rs: &shader::RootSignatureObject) {
        if crate::probe::target().is_some() {
            self.graphics.root_description = Some(rs.description.clone());
        }
        let layout = rs.layout();
        self.set_root_layout_for(Bind::Graphics, layout.size as usize);
        self.set_root_twins(Bind::Graphics, layout);
        if let (Some(offset), Some(address)) = (layout.static_samplers, rs.static_sampler_table()) {
            self.set_root_argument_address_for(Bind::Graphics, offset, address);
        }
    }

    /// `OMSetStencilRef`.
    pub fn set_stencil_ref(&mut self, value: u32) {
        self.set_stencil_refs(value, value);
    }

    /// `OMSetFrontAndBackStencilRef`.
    pub fn set_stencil_refs(&mut self, front: u32, back: u32) {
        self.graphics.stencil_ref = (front, back);
        if let Some(enc) = self.render.as_deref() {
            enc.setStencilFrontReferenceValue_backReferenceValue(front, back);
        }
    }

    /// `RSSetDepthBias`: in place of the bound pipeline's, until another is set.
    pub fn set_depth_bias(&mut self, bias: f32, clamp: f32, slope: f32) {
        self.graphics.depth_bias = Some([bias, slope, clamp]);
        if let Some(enc) = self.render.as_deref() {
            enc.setDepthBias_slopeScale_clamp(bias, slope, clamp);
        }
    }

    /// `OMSetDepthBounds`, for pipelines that test them.
    pub fn set_depth_bounds(&mut self, min: f32, max: f32) {
        self.graphics.depth_bounds = Some((min, max));
        if let (Some(enc), Some(true)) = (self.render.as_deref(), self.graphics.pipeline.as_ref().and_then(|p| p.depth_bounds)) {
            enc.setDepthTestMinBound_maxBound(min, max);
        }
    }

    /// `SetSamplePositions` with one pixel's pattern (tier 1): sixteenths of a pixel from its
    /// centre. Empty: the standard pattern again.
    pub fn set_sample_positions(&mut self, positions: &[(i8, i8)]) {
        let at = |v: i8| (f32::from(v) / 16.0 + 0.5).clamp(0.0, 15.0 / 16.0);
        let new: Vec<MTLSamplePosition> = positions.iter().map(|&(x, y)| MTLSamplePosition { x: at(x), y: at(y) }).collect();
        let g = &mut self.graphics;
        if g.sample_positions.iter().map(|p| (p.x, p.y)).ne(new.iter().map(|p| (p.x, p.y))) {
            g.sample_positions = new;
            g.pass_dirty = true; // fixed per pass in Metal
        }
    }

    /// `BeginRenderPass`. Clears and discards become load actions as with any pass; what the
    /// app says becomes of each target at the end (dropped, resolved) becomes its store action.
    pub fn begin_d3d12_render_pass(&mut self, targets: &[PassTarget], depth: Option<&PassDepth>) {
        let slots: Vec<Option<&Texture>> = targets.iter().map(|t| t.texture).collect();
        self.set_render_target_slots(&slots, depth.map(|d| d.texture));
        let mut state = PassState::default();
        for t in targets {
            let Some(tex) = t.texture else { continue };
            match t.begin {
                PassBegin::Clear(c) => self.clear_render_target(tex, c),
                PassBegin::Discard => state.unneeded.push(tex.texture.clone()),
                PassBegin::Preserve => {}
            }
            if !matches!(t.end, PassEnd::Preserve) {
                state.ends.push((tex.texture.clone(), t.end.clone()));
            }
        }
        if let Some(d) = depth {
            if d.clear_depth.is_some() || d.clear_stencil.is_some() {
                self.clear_depth_stencil(d.texture, d.clear_depth, d.clear_stencil);
            } else if d.discard {
                state.unneeded.push(d.texture.texture.clone());
            }
            state.drop_depth = d.drop;
        }
        // Its own Metal pass, even over targets an earlier one drew to: the actions differ.
        self.graphics.pass_dirty = true;
        self.graphics.pass = Some(state);
    }

    /// `EndRenderPass`.
    pub fn end_d3d12_render_pass(&mut self) {
        let Some(pass) = &self.graphics.pass else { return };
        let (resolves, opened) = (pass.ends.iter().any(|(_, e)| matches!(e, PassEnd::Resolve { .. })), pass.opened);
        // A pass with no draws still clears and resolves.
        if resolves || (!opened && !self.graphics.pending.is_empty()) {
            self.ensure_pass();
        }
        if let Some(p) = &mut self.graphics.pass {
            p.ending = true;
        }
        self.end_render_pass();
        self.graphics.pass = None;
        self.graphics.pass_dirty = true;
    }

    /// Settles the store actions the open pass left for its end. Between the pieces of a D3D12
    /// render pass (a barrier or query split it) everything is stored.
    pub(crate) fn settle_stores(&mut self) {
        let (Some(enc), Some(pass)) = (self.render.as_deref(), &self.graphics.pass) else { return };
        for (i, t) in self.graphics.targets.iter().enumerate() {
            let Some(end) = t.as_ref().and_then(|t| pass.end_of(t)) else { continue };
            let action = match end {
                _ if !pass.ending => MTLStoreAction::Store,
                PassEnd::Preserve => MTLStoreAction::Store,
                PassEnd::Discard => MTLStoreAction::DontCare,
                PassEnd::Resolve { keep: true, .. } => MTLStoreAction::StoreAndMultisampleResolve,
                PassEnd::Resolve { .. } => MTLStoreAction::MultisampleResolve,
            };
            // SAFETY: an attachment of this pass, made with an unknown store action.
            unsafe { enc.setColorStoreAction_atIndex(action, i) };
        }
        let action = if pass.ending { MTLStoreAction::DontCare } else { MTLStoreAction::Store };
        if let Some(d) = &self.graphics.depth {
            if pass.drop_depth.0 {
                enc.setDepthStoreAction(action);
            }
            if pass.drop_depth.1 && has_stencil(d) {
                enc.setStencilStoreAction(action);
            }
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
            Self::apply_scissors(enc, &list, self.graphics.pass_size);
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
            self.bind_graphics_roots(address);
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

    /// Graphics root arguments for the draws that follow.
    pub(crate) fn bind_graphics_roots(&self, address: u64) {
        for table in [Some(&self.render_table), self.ordered.as_ref()].into_iter().flatten() {
            // SAFETY: the snapshot lives in this list's resident ring.
            unsafe { table.setAddress_atIndex(address, TOP_LEVEL_SLOT) };
        }
    }

    /// Gives the fragment stage of the open pass its own argument table, or the common one back.
    ///
    /// Converted shaders order their accesses to rasterizer-ordered views by writing to a buffer
    /// in a raster order group, whose address they find where vertex shaders look for the draw's
    /// index type.
    fn order_fragments(&mut self, ordered: bool) {
        if self.graphics.fragments_ordered == ordered {
            return;
        }
        let Some(enc) = self.render.clone() else { return }; // opening one asks again
        if ordered && self.ordered.is_none() {
            let desc = objc2_metal::MTL4ArgumentTableDescriptor::new();
            desc.setMaxBufferBindCount(DRAW_UNIFORMS_SLOT + 1);
            let Ok(table) = self.metal_device().newArgumentTableWithDescriptor_error(&desc) else {
                invalid!("no argument table for rasterizer-ordered views: they go unordered");
                return;
            };
            let ring = crate::metal4::ring(&mut self.ring);
            let written = ring.push(&[0; 16], 16);
            let pointer = ring.push(&written.to_le_bytes(), 16);
            let slots = [
                (shader::VIEW_HEAP_SLOT, self.root_address(shader::VIEW_HEAP_SLOT)),
                (shader::SAMPLER_HEAP_SLOT, self.root_address(shader::SAMPLER_HEAP_SLOT)),
                (DRAW_UNIFORMS_SLOT, pointer),
            ];
            for (slot, address) in slots.into_iter().filter(|(_, address)| *address != 0) {
                // SAFETY: this list's resident ring, and heaps, which are resident.
                unsafe { table.setAddress_atIndex(address, slot) };
            }
            self.ordered = Some(table);
            if let Some((roots, _)) = self.current_root_arguments(Bind::Graphics) {
                self.bind_graphics_roots(roots);
            }
        }
        let table = self.ordered.as_ref().filter(|_| ordered).unwrap_or(&self.render_table);
        enc.setArgumentTable_atStages(table, MTLRenderStages::Fragment);
        self.graphics.fragments_ordered = ordered;
    }

    /// The pipeline's threadgroup sizes, if it's a mesh pipeline.
    pub(crate) fn mesh_sizes(&self) -> Option<[MTLSize; 2]> {
        self.graphics.pipeline.as_ref().and_then(|p| p.mesh)
    }

    /// `DispatchMesh`.
    pub fn dispatch_mesh(&mut self, groups: [u32; 3]) {
        if self.each_view(|l| l.dispatch_mesh(groups)) {
            return;
        }
        trace!("DispatchMesh({groups:?})");
        let Some([object, mesh]) = self.mesh_sizes() else {
            invalid!("DispatchMesh with no mesh shader pipeline: skipped");
            return;
        };
        if self.predicate.is_some() && self.predicated(crate::indirect::IndirectArgument::DispatchMesh, &groups) {
            return;
        }
        if groups.contains(&0) || !self.prepare_draw(None) {
            return;
        }
        self.render().drawMeshThreadgroups_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(size3(groups), object, mesh);
        self.crumb_draw("DispatchMesh", &[groups[0], groups[1], groups[2], 0, 0]);
    }

    /// Whether the pipeline can't take a plain draw (logged).
    fn needs_dispatch_mesh(&self) -> bool {
        let mesh = self.mesh_sizes().is_some();
        if mesh {
            invalid!("a draw with a mesh shader pipeline: skipped");
        }
        mesh
    }

    /// Streams a draw out, if the pipeline does. Whether to draw it as well.
    fn stream_out(&mut self, args: &[u32; 5], indexed: Option<(u64, MTLIndexType)>) -> bool {
        let Some(capture) = self.graphics.pipeline.as_ref().and_then(|p| p.capture.clone()) else { return true };
        match &*capture {
            crate::stream_out::Capture::Vertices { rasterizes, .. } => {
                self.stream_vertices(&capture, args, indexed);
                *rasterizes
            }
            crate::stream_out::Capture::Geometry { .. } | crate::stream_out::Capture::Conservative { .. } => {
                self.stream_geometry(&capture, args, indexed);
                false
            }
        }
    }

    /// The size of each viewport, for [`crate::conservative`]'s mesh functions.
    pub(crate) fn bind_viewport_sizes(&mut self) {
        let mut sizes = [0u8; 16 * 8];
        for i in 0..16 {
            // Shaders that don't pick a viewport use the first; without one, nothing's drawn.
            let (w, h) = self.graphics.viewports.get(i).map_or((1.0, 1.0), |v| (v.width as f32, v.height as f32));
            sizes[8 * i..8 * i + 4].copy_from_slice(&w.to_le_bytes());
            sizes[8 * i + 4..8 * i + 8].copy_from_slice(&h.to_le_bytes());
        }
        let at = crate::metal4::ring(&mut self.ring).push(&sizes, 16);
        // SAFETY: the resident ring.
        unsafe { self.render_table.setAddress_atIndex(at, crate::conservative::VIEWPORTS_SLOT) };
        self.graphics.slot1_replaced = true;
    }

    /// The bound primitive topology, as [`ir_primitive`] has it.
    pub(crate) fn ir_topology(&self) -> Option<(u8, u32, u32)> {
        ir_primitive(self.graphics.topology)
    }

    /// `DrawInstanced`.
    pub fn draw(&mut self, vertices: usize, instances: usize, first_vertex: usize, first_instance: usize) {
        if self.each_view(|l| l.draw(vertices, instances, first_vertex, first_instance)) {
            return;
        }
        trace!("DrawInstanced({vertices}, {instances}, {first_vertex}, {first_instance})");
        let args = [vertices as u32, instances as u32, first_vertex as u32, first_instance as u32, 0];
        if self.needs_dispatch_mesh() {
            return;
        }
        self.count_draw(&args);
        if !self.stream_out(&args, None) {
            return;
        }
        if self.predicate.is_some() && self.predicated(crate::indirect::IndirectArgument::Draw, &args[..4]) {
            return;
        }
        if let Some(g) = self.graphics.pipeline.as_ref().and_then(|p| p.geometry) {
            self.draw_geometry(g, &args, None, None);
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
        if self.each_view(|l| l.draw_indexed(indices, instances, first_index, base_vertex, first_instance)) {
            return;
        }
        if self.needs_dispatch_mesh() {
            return;
        }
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
        self.count_draw(&args);
        if !self.stream_out(&args, Some((address, ty))) {
            return;
        }
        if let Some(g) = self.graphics.pipeline.as_ref().and_then(|p| p.geometry) {
            self.draw_geometry(g, &args, Some((address, ty)), None);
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
pub(crate) struct DrawInfo {
    pub(crate) index_type: u16,
    primitive_topology: u8,
    threads_per_patch: u8,
    max_input_primitives_per_mesh_threadgroup: u16,
    object_threadgroup_vertex_stride: u16,
    mesh_threadgroup_primitive_stride: u16,
    gs_instance_count: u16,
    patches_per_object_threadgroup: u16,
    input_control_points_per_patch: u16,
    pub(crate) index_buffer: u64,
}

impl DrawInfo {
    pub(crate) fn bytes(&self) -> &[u8] {
        // SAFETY: plain old data without padding.
        unsafe { std::slice::from_raw_parts((self as *const Self).cast::<u8>(), size_of::<Self>()) }
    }
}

/// How an emulated pipeline's draws go.
pub(crate) struct Emulation {
    /// Without the index buffer.
    pub info: DrawInfo,
    /// Vertices or indices an object threadgroup takes, and those it shares with the next.
    pub vertices: u32,
    pub overlap: u32,
    /// The fewest that draw anything.
    pub least: u32,
    pub object: MTLSize,
    pub mesh: MTLSize,
    /// The tessellator's tables (0: it has none), if this is tessellation.
    tables: Option<u64>,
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
    /// How to draw through an emulated pipeline with the bound topology; `None` if it can't.
    pub(crate) fn emulation(&self, g: GeometryDraw) -> Option<Emulation> {
        let max_in = g.max_input_primitives.max(1);
        let mesh = MTLSize { width: max_in as usize, height: 1, depth: 1 };
        if let Some(t) = g.tessellation {
            let points = t.control_points.max(1);
            // D3D_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST is 33.
            if self.graphics.topology != 32 + points {
                unsupported!("tessellation draw with topology {} for {points}-point patches: skipped", self.graphics.topology);
                return None;
            }
            let patches = t.patches_per_object_threadgroup.max(1);
            // Vertices that primitives of a mesh threadgroup share with the next one's.
            let shared = match t.output_primitive {
                1 => 0,
                2 => 1,
                _ => 2,
            };
            let vertices = patches * points;
            let info = DrawInfo {
                index_type: 0,
                // Every patch list is IRRuntimePrimitiveTypeTriangle to the runtime.
                primitive_topology: 3,
                threads_per_patch: t.threads_per_patch as u8,
                max_input_primitives_per_mesh_threadgroup: max_in as u16,
                object_threadgroup_vertex_stride: vertices as u16,
                mesh_threadgroup_primitive_stride: max_in.saturating_sub(shared) as u16,
                gs_instance_count: g.gs_instances as u16,
                patches_per_object_threadgroup: patches as u16,
                input_control_points_per_patch: points as u16,
                index_buffer: 0,
            };
            let object = MTLSize { width: (patches * t.threads_per_patch.max(1)) as usize, height: 1, depth: 1 };
            return Some(Emulation { info, vertices, overlap: 0, least: points, object, mesh, tables: Some(t.tables) });
        }
        let Some((primitive, per_primitive, overlap)) = ir_primitive(self.graphics.topology) else {
            unsupported!("geometry shader draw with primitive topology {}: skipped", self.graphics.topology);
            return None;
        };
        // The draw's batches, from the payload an object threadgroup can pass to its mesh
        // threadgroups (16 KB, 32 of it metadata) and Metal's limits.
        // A strip's batch has the vertices it shares with the next one too.
        let by_payload = (16236 / g.vertex_size.max(1)).saturating_sub(overlap) / per_primitive * per_primitive;
        let batch = (by_payload / per_primitive).min(1024 * max_in).min(256 / per_primitive).max(1);
        let vertices = batch * per_primitive;
        let info = DrawInfo {
            index_type: 0,
            primitive_topology: primitive,
            threads_per_patch: per_primitive as u8,
            max_input_primitives_per_mesh_threadgroup: max_in as u16,
            object_threadgroup_vertex_stride: vertices as u16,
            mesh_threadgroup_primitive_stride: max_in as u16,
            // Not the draw's instances, as Apple's runtime header has it: the object shader runs
            // for each of those, and multiplies by this, so N instances would draw N times each.
            gs_instance_count: g.gs_instances as u16,
            patches_per_object_threadgroup: batch as u16,
            input_control_points_per_patch: per_primitive as u16,
            index_buffer: 0,
        };
        let object = MTLSize { width: (vertices + overlap) as usize, height: 1, depth: 1 };
        Some(Emulation { info, vertices, overlap, least: overlap + 1, object, mesh, tables: None })
    }

    /// Binds what all of an emulated pipeline's draws share, but for root arguments, in the open
    /// pass.
    pub(crate) fn bind_emulation(&mut self, e: &Emulation) {
        if self.graphics.pipeline.as_ref().is_some_and(|p| p.conservative) {
            self.bind_viewport_sizes();
        }
        self.graphics.slot0_replaced = true;
        if let Some(tables) = e.tables {
            self.graphics.slot1_replaced = true;
            // SAFETY: the device's tables, which are resident; the converter's hull shader uses
            // this much object threadgroup memory.
            unsafe {
                if tables != 0 {
                    self.render_table.setAddress_atIndex(tables, TESSELLATOR_TABLES_SLOT);
                }
                self.render().setObjectThreadgroupMemoryLength_atIndex(15360, 0);
            }
        }
    }

    /// Root arguments for the draws that follow through an emulated pipeline.
    pub(crate) fn bind_emulated_roots(&self, e: &Emulation, address: u64) {
        self.bind_graphics_roots(address);
        if e.tables.is_some() {
            // The converter's hull and domain shaders have the same root arguments elsewhere.
            // SAFETY: the snapshot lives in this list's resident ring.
            unsafe { self.render_table.setAddress_atIndex(address, HULL_DOMAIN_SLOT) };
        }
    }

    /// Where an emulated draw's shaders find its arguments, `DrawInfo` and vertex buffers.
    pub(crate) fn bind_emulated_draw(&self, args: u64, info: u64, buffers: u64) {
        // SAFETY: all three live in the resident ring.
        unsafe {
            self.render_table.setAddress_atIndex(args, DRAW_ARGUMENTS_SLOT);
            self.render_table.setAddress_atIndex(info, DRAW_UNIFORMS_SLOT);
            self.render_table.setAddress_atIndex(buffers, VERTEX_BUFFER_SLOT);
        }
    }

    /// The bound vertex buffers, as emulated pipelines read them.
    pub(crate) fn vertex_buffer_table(&self, least: usize) -> &[u8] {
        let n = self.graphics.vertex_buffer_count.max(1).max(least).min(31);
        // SAFETY: plain old data.
        unsafe { std::slice::from_raw_parts(self.graphics.vertex_buffers.as_ptr().cast::<u8>(), n * 16) }
    }

    /// A draw through an emulated pipeline: with a geometry shader, as
    /// `IRRuntime4Draw(Indexed)PrimitivesGeometryEmulation` does it, object threadgroups run the
    /// vertex shader over batches of primitives, each handing its vertices to mesh threadgroups
    /// that run the geometry shader. With tessellation, as
    /// `IRRuntimeDraw(Indexed)PatchesTessellationEmulation` does it, object threadgroups run the
    /// vertex and hull shaders over batches of patches, and mesh threadgroups the tessellator,
    /// domain shader and any geometry shader.
    ///
    /// `args` are D3D12's draw arguments (`IRRuntimeDrawParams`), `indexed` the index buffer.
    ///
    /// `roots`: root arguments other than the app's.
    pub(crate) fn draw_geometry(&mut self, g: GeometryDraw, args: &[u32; 5], indexed: Option<(u64, MTLIndexType)>, roots: Option<u64>) {
        let (count, instances) = (args[0], args[1]);
        let Some(e) = self.emulation(g) else { return };
        if count < e.least || instances == 0 || crate::log::skipped("gs") || !self.ensure_pass() {
            return;
        }
        // Bound whether or not they changed: an earlier snapshot (for an indirect kernel, say)
        // can leave them clean but unbound.
        if let Some(address) = roots.or_else(|| self.current_root_arguments(Bind::Graphics).map(|(address, _)| address)) {
            self.bind_emulated_roots(&e, address);
        }
        self.bind_emulation(&e);
        let info = DrawInfo {
            // The IR index type is Metal's plus one; 0 is a draw without indices.
            index_type: indexed.map_or(0, |(_, ty)| ty.0 as u16 + 1),
            index_buffer: indexed.map_or(0, |(address, _)| address),
            ..e.info
        };
        let mut bytes = [0u8; 48];
        for (i, v) in args.iter().enumerate() {
            bytes[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        bytes[24..].copy_from_slice(info.bytes());
        let table = self.vertex_buffer_table(0).to_vec();
        let ring = crate::metal4::ring(&mut self.ring);
        let (at, buffers) = (ring.push(&bytes, 16), ring.push(&table, 16));
        self.bind_emulated_draw(at, at + 24, buffers);
        let groups = MTLSize { width: (count - e.overlap).div_ceil(e.vertices) as usize, height: instances as usize, depth: 1 };
        self.render().drawMeshThreadgroups_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(groups, e.object, e.mesh);
        self.crumb_draw(if e.tables.is_some() { "tessellation draw" } else { "geometry draw" }, args);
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
            view: false,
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
            view: false,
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

    /// Saves what the converter makes of a vertex and geometry shader: `GS_OUT` is a directory.
    #[test]
    #[ignore = "a tool"]
    fn saves_a_geometry_pair() {
        let Some((_dev, rs)) = device() else { return };
        let layout = match std::env::var("GS_INPUT") {
            Ok(name) => vec![element(&name, 41)],
            Err(_) => vec![element("POSITION", 16), element("COLOR", 2)],
        };
        let read = |name: &str, or: &[u8]| std::env::var(name).map_or(or.to_vec(), |p| std::fs::read(p).unwrap());
        let alone = shader::convert_object_vertex(&read("GS_VS", GS_VS), &layout, Some(&rs.converter)).unwrap();
        let out = std::path::PathBuf::from(std::env::var("GS_OUT").unwrap());
        std::fs::write(out.join("object.metallib"), &alone.vertex.metallib).unwrap();
        std::fs::write(out.join("stage_in.metallib"), &alone.stage_in).unwrap();
        if std::env::var_os("GS_VS").is_some() {
            return;
        }
        let shaders = shader::convert_geometry(&read("GS_VS", GS_VS), &read("GS_GS", GS_GS), &layout, Some(&rs.converter)).unwrap();
        std::fs::write(out.join("vs.metallib"), &shaders.vertex.metallib).unwrap();
        std::fs::write(out.join("gs.metallib"), &shaders.geometry.metallib).unwrap();
        println!("{} bytes per vertex, {} primitives", shaders.vertex_output_size, shaders.max_input_primitives);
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
                    view: false,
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
                view: false,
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

    /// A pipeline that was let go of is made again when it's bound, and draws the same; without
    /// its shaders in the cache it draws nothing.
    #[test]
    fn spare_pipelines_come_back_when_bound() {
        let Some((dev, rs)) = device() else { return };
        let _turn = crate::shader_cache::TEST_TURN.lock().unwrap_or_else(|e| e.into_inner());
        #[rustfmt::skip]
        let vb = upload(&dev, &[
            -1.0f32, -1.0, 0.0, 1.0, 0.0, 1.0,
             1.0, -1.0, 0.0, 1.0, 0.0, 1.0,
            -1.0,  1.0, 0.0, 1.0, 0.0, 1.0,
        ]);
        let draw = |lose: bool, cache: bool| {
            let p = pipeline_for_tri(&dev, &rs);
            assert!(p.state.is_held(), "kept while it's new");
            if lose {
                p.state.let_go();
                assert!(!p.state.is_held(), "let go of");
            }
            if !cache {
                crate::shader_cache::set_dir(Some(None));
                crate::shader_cache::clear_memory();
            }
            let rt = target(&dev, 28, flags::ALLOW_RENDER_TARGET);
            let mut list = dev.command_list().unwrap();
            list.set_render_targets(&[&rt], None);
            list.clear_render_target(&rt, [0.0, 0.0, 1.0, 1.0]);
            list.set_graphics_pipeline(&p);
            list.set_graphics_root_signature(&rs);
            list.set_primitive_topology(4);
            list.set_vertex_buffer(0, vb.gpu_address(), 24);
            full_viewport(&mut list);
            list.draw(3, 1, 0, 0);
            run(&dev, &mut list);
            crate::shader_cache::set_dir(None);
            assert!(p.state.is_held(), "kept once it's bound");
            p.state.let_go();
            assert!(p.state.is_held(), "for good");
            let px = pixels(&rt);
            (at(&px, 4, SIZE - 4), at(&px, SIZE - 4, 4))
        };
        const BLUE: [u8; 4] = [0, 0, 255, 255];
        assert_eq!(draw(false, true), (GREEN, BLUE));
        assert_eq!(draw(true, true), (GREEN, BLUE), "the same once made again");
        assert_eq!(draw(true, false), (BLUE, BLUE), "its shaders are gone: draws nothing");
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
                view: false,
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
                view: false,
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
                    view: false,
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
