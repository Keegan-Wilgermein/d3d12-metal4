//! Shaders: DXIL to Metal through Apple's Metal Shader Converter (`libmetalirconverter`).
//!
//! Games hand D3D12 compiled DXIL. The converter turns it into a metallib whose resources come
//! from the bindings D3D12 uses, laid out as Doors already binds them:
//!
//! | buffer slot | holds                                                              |
//! |-------------|--------------------------------------------------------------------|
//! | 0           | the CBV/SRV/UAV descriptor heap ([`crate::resource::DescriptorHeap`]) |
//! | 1           | the sampler descriptor heap                                        |
//! | 2           | the top-level argument buffer: the root signature's values, e.g. a root UAV's GPU address |
//!
//! So `SetComputeRootUnorderedAccessView` is an 8-byte store into the top-level argument buffer
//! and `SetComputeRootDescriptorTable` a store of a heap address: nothing is translated per
//! descriptor.
//!
//! The converter is loaded at runtime (Apple lets apps redistribute it), from `DOORS_IRCONVERTER`
//! or where its installer puts it, so Doors builds and runs without it and only D3D12 needs it.

use std::ffi::{CStr, CString, c_char, c_void};
use std::path::PathBuf;
use std::sync::OnceLock;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{MTLDevice, MTLLibrary};

use crate::logic::Outputs;
use crate::metal4::{Device, Error, Pipeline, Result};

/// The argument-table slot of the top-level argument buffer (`kIRArgumentBufferBindPoint`).
pub const TOP_LEVEL_SLOT: usize = 2;
/// The slot of the CBV/SRV/UAV descriptor heap (`kIRDescriptorHeapBindPoint`).
pub const VIEW_HEAP_SLOT: usize = 0;
/// The slot of the sampler descriptor heap (`kIRSamplerHeapBindPoint`).
pub const SAMPLER_HEAP_SLOT: usize = 1;

const DEFAULT_PATH: &str = "/usr/local/lib/libmetalirconverter.dylib";

/// Shader stages (`IRShaderStage`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Stage {
    Vertex = 1,
    Fragment = 2,
    /// Hull and domain shaders, run in the object and mesh stages of an emulated tessellation
    /// pipeline ([`convert_tessellation`]).
    Hull = 3,
    Domain = 4,
    Mesh = 5,
    Amplification = 6,
    /// Geometry shaders, run as the mesh stage of an emulated geometry pipeline
    /// ([`convert_geometry`]).
    Geometry = 7,
    Compute = 8,
    /// The stages of ray tracing pipelines ([`crate::rays`]).
    ClosestHit = 9,
    Intersection = 10,
    AnyHit = 11,
    Miss = 12,
    RayGeneration = 13,
    Callable = 14,
}

#[repr(C)]
struct CsInfo {
    version: i32,
    tg_size: [u32; 3],
}

/// `IRVersionedMSInfo` (version 1).
#[repr(C)]
#[derive(Default)]
struct MsInfo {
    version: i32,
    max_vertices: u32,
    max_primitives: u32,
    primitive_topology: u32,
    max_payload_size: u32,
    num_threads: [u32; 3],
}

/// `IRVersionedASInfo` (version 1).
#[repr(C)]
#[derive(Default)]
struct AsInfo {
    version: i32,
    num_threads: [u32; 3],
    max_payload_size: u32,
}

/// `IRVertexInputInfo_1_0`.
#[repr(C)]
struct VertexInputInfo {
    name: *const c_char,
    attribute_index: u8,
}

/// `IRVersionedVSInfo` with its 1.0 payload.
#[repr(C)]
struct VsInfo {
    version: i32,
    /// The payload is a union with pointers in it, so 8-byte aligned.
    _pad: u32,
    instance_id_index: i32,
    vertex_id_index: i32,
    vertex_output_size: u32,
    needs_draw_params: bool,
    vertex_inputs: *mut VertexInputInfo,
    num_vertex_inputs: usize,
}

/// `IRVertexOutputInfo_1_0`.
#[repr(C)]
struct VertexOutputInfo {
    name: *const c_char,
    attribute_index: u8,
}

/// `IRVersionedGSInfo` with its 1.0 payload.
#[repr(C)]
struct GsInfo {
    version: i32,
    vertex_outputs: *mut VertexOutputInfo,
    num_vertex_outputs: usize,
    is_passthrough: bool,
    rt_array_index_record_id: i32,
    viewport_array_index_record_id: i32,
    input_primitive: u32,
    max_input_primitives_per_mesh_threadgroup: u32,
    max_payload_size_in_bytes: u32,
    instance_count: u32,
}

/// `IRVersionedHSInfo` (version 1).
#[repr(C)]
struct HsInfo {
    version: i32,
    _pad: u32,
    max_patches_per_object_threadgroup: u32,
    max_object_threads_per_patch: u32,
    patch_constants_size: u32,
    patch_constant_function: *const c_char,
    static_payload_size: u32,
    payload_size_per_patch: u32,
    input_control_point_count: u32,
    output_control_point_count: u32,
    output_control_point_size: u32,
    tessellator_domain: i32,
    tessellator_partitioning: i32,
    tessellator_output_primitive: i32,
    tessellation_type_half: bool,
    max_tessellation_factor: f32,
}

/// `IRVersionedDSInfo` (version 1).
#[repr(C)]
struct DsInfo {
    version: i32,
    tessellator_domain: i32,
    max_input_prims_per_mesh_threadgroup: u32,
    input_control_point_count: u32,
    input_control_point_size: u32,
    patch_constants_size: u32,
    tessellation_type_half: bool,
}

/// `IRInputElementDescriptor1`: a `D3D12_INPUT_ELEMENT_DESC` without its name.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct InputElementDesc {
    semantic_index: u32,
    /// `IRFormat`, which is `DXGI_FORMAT`.
    format: u32,
    input_slot: u32,
    aligned_byte_offset: u32,
    instance_data_step_rate: u32,
    /// `IRInputClassification`: 0 per vertex, 1 per instance.
    input_slot_class: u32,
}

/// `IRVersionedInputLayoutDescriptor` with its version 1 payload.
#[repr(C)]
struct InputLayout {
    version: u32,
    semantic_names: [*const c_char; 31],
    elements: [InputElementDesc; 31],
    num_elements: u32,
}

const _: () = assert!(size_of::<VsInfo>() == 40 && size_of::<GsInfo>() == 56 && size_of::<InputLayout>() == 8 + 31 * 8 + 31 * 24 + 8);

type Opaque = c_void;

/// The converter's C entry points.
struct Api {
    compiler_create: unsafe extern "C" fn() -> *mut Opaque,
    compiler_destroy: unsafe extern "C" fn(*mut Opaque),
    set_entry_point: unsafe extern "C" fn(*mut Opaque, *const c_char),
    object_from_dxil: unsafe extern "C" fn(*const u8, usize, i32) -> *mut Opaque,
    object_destroy: unsafe extern "C" fn(*mut Opaque),
    compile: unsafe extern "C" fn(*mut Opaque, *const c_char, *const Opaque, *mut *mut Opaque) -> *mut Opaque,
    error_code: unsafe extern "C" fn(*const Opaque) -> u32,
    error_payload: unsafe extern "C" fn(*const Opaque) -> *const c_void,
    error_destroy: unsafe extern "C" fn(*mut Opaque),
    metallib_create: unsafe extern "C" fn() -> *mut Opaque,
    metallib_destroy: unsafe extern "C" fn(*mut Opaque),
    object_metallib: unsafe extern "C" fn(*const Opaque, i32, *mut Opaque) -> bool,
    metallib_size: unsafe extern "C" fn(*const Opaque) -> usize,
    metallib_bytes: unsafe extern "C" fn(*const Opaque, *mut u8) -> usize,
    reflection_create: unsafe extern "C" fn() -> *mut Opaque,
    reflection_destroy: unsafe extern "C" fn(*mut Opaque),
    object_reflection: unsafe extern "C" fn(*const Opaque, i32, *mut Opaque) -> bool,
    compute_info: unsafe extern "C" fn(*const Opaque, i32, *mut CsInfo) -> bool,
    vertex_info: unsafe extern "C" fn(*const Opaque, i32, *mut VsInfo) -> bool,
    vertex_info_release: unsafe extern "C" fn(*mut VsInfo) -> bool,
    geometry_info: unsafe extern "C" fn(*const Opaque, i32, *mut GsInfo) -> bool,
    geometry_info_release: unsafe extern "C" fn(*mut GsInfo) -> bool,
    mesh_info: unsafe extern "C" fn(*const Opaque, i32, *mut MsInfo) -> bool,
    mesh_info_release: unsafe extern "C" fn(*mut MsInfo) -> bool,
    amplification_info: unsafe extern "C" fn(*const Opaque, i32, *mut AsInfo) -> bool,
    amplification_info_release: unsafe extern "C" fn(*mut AsInfo) -> bool,
    hull_info: unsafe extern "C" fn(*const Opaque, i32, *mut HsInfo) -> bool,
    hull_info_release: unsafe extern "C" fn(*mut HsInfo) -> bool,
    domain_info: unsafe extern "C" fn(*const Opaque, i32, *mut DsInfo) -> bool,
    domain_info_release: unsafe extern "C" fn(*mut DsInfo) -> bool,
    enable_emulation: unsafe extern "C" fn(*mut Opaque, bool),
    set_stage_in_mode: unsafe extern "C" fn(*mut Opaque, i32),
    synthesize_stage_in: unsafe extern "C" fn(*const Opaque, *const Opaque, *const InputLayout, *mut Opaque) -> bool,
    root_signature_create: unsafe extern "C" fn(*const ir::VersionedDesc, *mut *mut Opaque) -> *mut Opaque,
    root_signature_destroy: unsafe extern "C" fn(*mut Opaque),
    set_global_root_signature: unsafe extern "C" fn(*mut Opaque, *const Opaque),
    resource_count: unsafe extern "C" fn(*const Opaque) -> usize,
    resource_locations: unsafe extern "C" fn(*const Opaque, *mut ir::ResourceLocation),
    set_compatibility_flags: unsafe extern "C" fn(*mut Opaque, u32),
    set_dual_source_blending: unsafe extern "C" fn(*mut Opaque, i32),
    set_validation_flags: unsafe extern "C" fn(*mut Opaque, i32),
    set_framebuffer_fetch_space: unsafe extern "C" fn(*mut Opaque, u32),
    set_minimum_gpu_family: unsafe extern "C" fn(*mut Opaque, i32),
    set_minimum_deployment: unsafe extern "C" fn(*mut Opaque, i32, *const c_char),
    set_local_root_signature: unsafe extern "C" fn(*mut Opaque, *const Opaque),
    set_hit_group_type: unsafe extern "C" fn(*mut Opaque, i32),
    combine: unsafe extern "C" fn(*mut Opaque, *const c_char, *const Opaque, *const c_char, *const Opaque, *mut *mut Opaque) -> *mut Opaque,
    gather_intrinsics: unsafe extern "C" fn(*mut Opaque, *const c_char) -> u64,
    ray_config_create: unsafe extern "C" fn() -> *mut Opaque,
    ray_config_destroy: unsafe extern "C" fn(*mut Opaque),
    ray_config_attributes: unsafe extern "C" fn(*mut Opaque, u32),
    ray_config_flags: unsafe extern "C" fn(*mut Opaque, i32),
    ray_config_masks: unsafe extern "C" fn(*mut Opaque, u64, u64, u64, u64),
    ray_config_recursion: unsafe extern "C" fn(*mut Opaque, i32),
    ray_config_raygen_mode: unsafe extern "C" fn(*mut Opaque, i32),
    ray_config_intersection_mode: unsafe extern "C" fn(*mut Opaque, i32),
    set_ray_config: unsafe extern "C" fn(*mut Opaque, *const Opaque),
    synthesize_ray_dispatch: unsafe extern "C" fn(*const Opaque, *mut Opaque) -> bool,
}

// SAFETY: plain function pointers into a library that stays loaded for the process's life.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

pub(crate) fn library_path() -> PathBuf {
    std::env::var_os("DOORS_IRCONVERTER").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(DEFAULT_PATH))
}

// Each `sym!` is transmuted to the type of the `Api` field it fills, which names it in full.
#[allow(clippy::missing_transmute_annotations)]
fn load() -> std::result::Result<Api, String> {
    let path = library_path();
    let cpath = CString::new(path.as_os_str().as_encoded_bytes()).map_err(|e| e.to_string())?;
    // SAFETY: dlopen with a valid C string; the handle is never closed.
    let handle = unsafe { libc::dlopen(cpath.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if handle.is_null() {
        return Err(format!("Metal Shader Converter not found at {}", path.display()));
    }
    macro_rules! sym {
        ($name:literal) => {{
            // SAFETY: looking up a symbol in the open handle.
            let f = unsafe { libc::dlsym(handle, concat!($name, "\0").as_ptr().cast()) };
            if f.is_null() {
                return Err(format!("Metal Shader Converter lacks {}", $name));
            }
            // SAFETY: the symbol has the C signature of the field it is assigned to.
            unsafe { std::mem::transmute::<*mut c_void, _>(f) }
        }};
    }
    Ok(Api {
        compiler_create: sym!("IRCompilerCreate"),
        compiler_destroy: sym!("IRCompilerDestroy"),
        set_entry_point: sym!("IRCompilerSetEntryPointName"),
        object_from_dxil: sym!("IRObjectCreateFromDXIL"),
        object_destroy: sym!("IRObjectDestroy"),
        compile: sym!("IRCompilerAllocCompileAndLink"),
        error_code: sym!("IRErrorGetCode"),
        error_payload: sym!("IRErrorGetPayload"),
        error_destroy: sym!("IRErrorDestroy"),
        metallib_create: sym!("IRMetalLibBinaryCreate"),
        metallib_destroy: sym!("IRMetalLibBinaryDestroy"),
        object_metallib: sym!("IRObjectGetMetalLibBinary"),
        metallib_size: sym!("IRMetalLibGetBytecodeSize"),
        metallib_bytes: sym!("IRMetalLibGetBytecode"),
        reflection_create: sym!("IRShaderReflectionCreate"),
        reflection_destroy: sym!("IRShaderReflectionDestroy"),
        object_reflection: sym!("IRObjectGetReflection"),
        compute_info: sym!("IRShaderReflectionCopyComputeInfo"),
        vertex_info: sym!("IRShaderReflectionCopyVertexInfo"),
        vertex_info_release: sym!("IRShaderReflectionReleaseVertexInfo"),
        geometry_info: sym!("IRShaderReflectionCopyGeometryInfo"),
        geometry_info_release: sym!("IRShaderReflectionReleaseGeometryInfo"),
        mesh_info: sym!("IRShaderReflectionCopyMeshInfo"),
        mesh_info_release: sym!("IRShaderReflectionReleaseMeshInfo"),
        amplification_info: sym!("IRShaderReflectionCopyAmplificationInfo"),
        amplification_info_release: sym!("IRShaderReflectionReleaseAmplificationInfo"),
        hull_info: sym!("IRShaderReflectionCopyHullInfo"),
        hull_info_release: sym!("IRShaderReflectionReleaseHullInfo"),
        domain_info: sym!("IRShaderReflectionCopyDomainInfo"),
        domain_info_release: sym!("IRShaderReflectionReleaseDomainInfo"),
        enable_emulation: sym!("IRCompilerEnableGeometryAndTessellationEmulation"),
        set_stage_in_mode: sym!("IRCompilerSetStageInGenerationMode"),
        synthesize_stage_in: sym!("IRMetalLibSynthesizeStageInFunction"),
        root_signature_create: sym!("IRRootSignatureCreateFromDescriptor"),
        root_signature_destroy: sym!("IRRootSignatureDestroy"),
        set_global_root_signature: sym!("IRCompilerSetGlobalRootSignature"),
        resource_count: sym!("IRRootSignatureGetResourceCount"),
        resource_locations: sym!("IRRootSignatureGetResourceLocations"),
        set_compatibility_flags: sym!("IRCompilerSetCompatibilityFlags"),
        set_dual_source_blending: sym!("IRCompilerSetDualSourceBlendingConfiguration"),
        set_validation_flags: sym!("IRCompilerSetValidationFlags"),
        set_framebuffer_fetch_space: sym!("IRCompilerSetFramebufferFetchResourceSpace"),
        set_minimum_gpu_family: sym!("IRCompilerSetMinimumGPUFamily"),
        set_minimum_deployment: sym!("IRCompilerSetMinimumDeploymentTarget"),
        set_local_root_signature: sym!("IRCompilerSetLocalRootSignature"),
        set_hit_group_type: sym!("IRCompilerSetHitgroupType"),
        combine: sym!("IRCompilerAllocCombineCompileAndLink"),
        gather_intrinsics: sym!("IRObjectGatherRaytracingIntrinsics"),
        ray_config_create: sym!("IRRayTracingPipelineConfigurationCreate"),
        ray_config_destroy: sym!("IRRayTracingPipelineConfigurationDestroy"),
        ray_config_attributes: sym!("IRRayTracingPipelineConfigurationSetMaxAttributeSizeInBytes"),
        ray_config_flags: sym!("IRRayTracingPipelineConfigurationSetPipelineFlags"),
        ray_config_masks: sym!("IRRayTracingPipelineConfigurationSetIntrinsicMasks"),
        ray_config_recursion: sym!("IRRayTracingPipelineConfigurationSetMaxRecursiveDepth"),
        ray_config_raygen_mode: sym!("IRRayTracingPipelineConfigurationSetRayGenerationCompilationMode"),
        ray_config_intersection_mode: sym!("IRRayTracingPipelineConfigurationSetIntersectionFunctionCompilationMode"),
        set_ray_config: sym!("IRCompilerSetRayTracingPipelineConfiguration"),
        synthesize_ray_dispatch: sym!("IRMetalLibSynthesizeIndirectRayDispatchFunction"),
    })
}

fn api() -> Result<&'static Api> {
    static API: OnceLock<std::result::Result<Api, String>> = OnceLock::new();
    API.get_or_init(load).as_ref().map_err(|message| Error::Metal { what: "shader converter", message: message.clone() })
}

/// Whether the shader converter can be loaded.
pub fn available() -> bool {
    api().is_ok()
}


/// The converter's root signature structures (`metal_irconverter.h`), which mirror D3D12's 1.1
/// structures field for field.
mod ir {
    use std::ffi::c_char;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct DescriptorRange1 {
        pub range_type: u32,
        pub count: u32,
        pub base_register: u32,
        pub space: u32,
        pub flags: u32,
        pub offset: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Table1 {
        pub count: u32,
        pub ranges: *const DescriptorRange1,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Constants {
        pub register: u32,
        pub space: u32,
        pub count: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Descriptor1 {
        pub register: u32,
        pub space: u32,
        pub flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub union ParameterData {
        pub table: Table1,
        pub constants: Constants,
        pub descriptor: Descriptor1,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Parameter1 {
        pub kind: u32,
        pub data: ParameterData,
        pub visibility: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct StaticSampler {
        pub filter: u32,
        pub address: [u32; 3],
        pub mip_lod_bias: f32,
        pub max_anisotropy: u32,
        pub comparison: u32,
        pub border_color: u32,
        pub min_lod: f32,
        pub max_lod: f32,
        pub register: u32,
        pub space: u32,
        pub visibility: u32,
    }

    #[repr(C)]
    pub struct Desc1 {
        pub parameter_count: u32,
        pub parameters: *const Parameter1,
        pub sampler_count: u32,
        pub samplers: *const StaticSampler,
        pub flags: u32,
    }

    #[repr(C)]
    pub struct VersionedDesc {
        pub version: u32,
        pub desc: Desc1,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct ResourceLocation {
        pub resource_type: u32,
        pub space: u32,
        pub slot: u32,
        pub top_level_offset: u32,
        pub size: u64,
        pub name: *const c_char,
    }

    /// `IRResourceTypeSampler`: static samplers, which live in the shader, not the buffer.
    pub const RESOURCE_SAMPLER: u32 = 5;

    const _: () = assert!(size_of::<Parameter1>() == 32 && size_of::<DescriptorRange1>() == 24);
    const _: () = assert!(size_of::<StaticSampler>() == 52 && size_of::<ResourceLocation>() == 32);
}

/// Where each root parameter lives in the top-level argument buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RootLayout {
    /// Byte offset of each root parameter, in root-signature order.
    pub offsets: Vec<u32>,
    /// Where the address of the static samplers' table goes, if the signature has any. The
    /// converter appends this entry after the parameters; the table holds one sampler descriptor
    /// per static sampler, in declaration order.
    pub static_samplers: Option<u32>,
    /// Sampler tables bound again, as raw buffers ([`crate::dxil_filter`]): the parameter's
    /// offset, and where its address goes too.
    pub twins: Vec<(u32, u32)>,
    /// Where the whole sampler heap's address goes, for shaders that index it.
    pub heap_twin: Option<u32>,
    /// Where the address of [`crate::dxil_stream`]'s scratch memory goes, if there's room for it.
    /// What's after it is that much later than in the root signature the app binds.
    pub stream_scratch: Option<u32>,
    /// Size of the whole top-level argument buffer.
    pub size: u32,
}

/// A root signature (`ID3D12RootSignature`) prepared for the converter, with its layout.
pub struct ConverterRootSignature {
    raw: *mut Opaque,
    pub layout: RootLayout,
    /// What it was made from, for shaders translated here rather than converted.
    description: crate::root_signature::RootSignature,
    /// Identifies the signature in [`crate::shader_cache`] keys.
    pub(crate) key: crate::shader_cache::Key,
    /// Its shaders may use min/max samplers from heaps.
    twinned: bool,
}

/// Whether any root signature was made with sampler tables that aren't bound again.
static SAMPLER_TABLES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn sampler_tables_made() -> bool {
    SAMPLER_TABLES.load(std::sync::atomic::Ordering::Relaxed)
}

/// `D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED`.
const SAMPLER_HEAP_INDEXED: u32 = 0x800;

// SAFETY: the converter's root signature is immutable after creation.
unsafe impl Send for ConverterRootSignature {}
unsafe impl Sync for ConverterRootSignature {}

impl Drop for ConverterRootSignature {
    fn drop(&mut self) {
        if let Ok(api) = api() {
            // SAFETY: created by IRRootSignatureCreateFromDescriptor, destroyed once.
            unsafe { (api.root_signature_destroy)(self.raw) };
        }
    }
}

impl ConverterRootSignature {
    pub fn new(rs: &crate::root_signature::RootSignature) -> Result<Self> {
        Self::with(rs, false)
    }

    /// The same, with room after its parameters for the address of [`crate::dxil_stream`]'s
    /// scratch memory ([`RootLayout::stream_scratch`]).
    pub fn recording(&self) -> Result<Self> {
        Self::with(&self.description, true)
    }

    fn with(rs: &crate::root_signature::RootSignature, streams: bool) -> Result<Self> {
        use crate::root_signature::{ParameterKind, View};
        let api = api()?;
        let range_type = |v: View| match v {
            View::Srv => 0,
            View::Uav => 1,
            View::Cbv => 2,
            View::Sampler => 3,
        };
        // The converter reads pointers into these vectors; they live until it returns.
        let sampler_tables: Vec<usize> = (0..rs.parameters.len())
            .filter(|i| matches!(&rs.parameters[*i].kind, ParameterKind::Table(r) if r.iter().any(|r| r.view == View::Sampler)))
            .collect();
        let indexed = rs.flags & SAMPLER_HEAP_INDEXED != 0;
        // `D3D12_ROOT_SIGNATURE_FLAG_LOCAL_ROOT_SIGNATURE`: the app lays its arguments out itself.
        let local = rs.flags & 0x80 != 0;
        let twinned = !local && crate::resource::min_max_in_heaps() && (indexed || !sampler_tables.is_empty());
        if !twinned && (indexed || !sampler_tables.is_empty()) {
            SAMPLER_TABLES.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let mut tables: Vec<Vec<ir::DescriptorRange1>> = rs
            .parameters
            .iter()
            .map(|p| match &p.kind {
                ParameterKind::Table(ranges) => ranges
                    .iter()
                    .map(|r| ir::DescriptorRange1 {
                        range_type: range_type(r.view),
                        count: r.count,
                        base_register: r.base_register,
                        space: r.space,
                        flags: r.flags,
                        offset: r.offset,
                    })
                    .collect(),
                _ => Vec::new(),
            })
            .collect();
        if twinned {
            use crate::dxil_filter::{HEAP_SPACE, twin_space};
            // DESCRIPTORS_VOLATILE | DATA_VOLATILE
            let raw = |r: ir::DescriptorRange1| ir::DescriptorRange1 { range_type: 0, space: twin_space(r.space), flags: 3, ..r };
            let twins: Vec<_> = sampler_tables.iter().map(|i| tables[*i].iter().map(|r| raw(*r)).collect()).collect();
            tables.extend(twins);
            if indexed {
                let whole = ir::DescriptorRange1 { range_type: 0, count: u32::MAX, base_register: 0, space: HEAP_SPACE, flags: 3, offset: 0 };
                tables.push(vec![whole]);
            }
        }
        let mut parameters: Vec<ir::Parameter1> = rs
            .parameters
            .iter()
            .zip(&tables)
            .map(|(p, table)| {
                let (kind, data) = match &p.kind {
                    ParameterKind::Table(_) => {
                        (0, ir::ParameterData { table: ir::Table1 { count: table.len() as u32, ranges: table.as_ptr() } })
                    }
                    ParameterKind::Constants { register, space, count } => (
                        1,
                        ir::ParameterData {
                            constants: ir::Constants { register: *register, space: *space, count: *count },
                        },
                    ),
                    ParameterKind::Descriptor { view, register, space, flags } => (
                        match view {
                            View::Cbv => 2,
                            View::Srv => 3,
                            _ => 4,
                        },
                        ir::ParameterData {
                            descriptor: ir::Descriptor1 { register: *register, space: *space, flags: *flags },
                        },
                    ),
                };
                ir::Parameter1 { kind, data, visibility: p.visibility }
            })
            .collect();
        for (i, table) in tables.iter().enumerate().skip(rs.parameters.len()) {
            let visibility = sampler_tables.get(i - rs.parameters.len()).map_or(0, |of| rs.parameters[*of].visibility);
            let data = ir::ParameterData { table: ir::Table1 { count: table.len() as u32, ranges: table.as_ptr() } };
            parameters.push(ir::Parameter1 { kind: 0, data, visibility });
        }
        if streams {
            let descriptor = ir::Descriptor1 { register: 0, space: crate::dxil_stream::SCRATCH_SPACE, flags: 0 };
            parameters.push(ir::Parameter1 { kind: 4, data: ir::ParameterData { descriptor }, visibility: 0 });
        }
        let samplers: Vec<ir::StaticSampler> = rs
            .static_samplers
            .iter()
            .map(|s| ir::StaticSampler {
                filter: s.filter,
                address: s.address,
                mip_lod_bias: s.mip_lod_bias,
                max_anisotropy: s.max_anisotropy,
                comparison: s.comparison,
                border_color: s.border_color,
                min_lod: s.min_lod,
                max_lod: s.max_lod,
                register: s.register,
                space: s.space,
                visibility: s.visibility,
            })
            .collect();
        let desc = ir::VersionedDesc {
            version: 2, // always handed over as 1.1; 1.0 maps onto it with zero flags
            desc: ir::Desc1 {
                parameter_count: parameters.len() as u32,
                parameters: parameters.as_ptr(),
                sampler_count: samplers.len() as u32,
                samplers: samplers.as_ptr(),
                flags: rs.flags,
            },
        };
        let mut error: *mut Opaque = std::ptr::null_mut();
        // SAFETY: `desc` and everything it points to outlive the call.
        let raw = unsafe { (api.root_signature_create)(&desc, &mut error) };
        if raw.is_null() {
            if !error.is_null() {
                // SAFETY: an error object the converter handed us.
                unsafe { (api.error_destroy)(error) };
            }
            return Err(Error::Metal { what: "root signature", message: "the converter rejected it".into() });
        }
        // SAFETY: `raw` is a valid root signature; the array has room for every location.
        let locations = unsafe {
            let mut v = vec![std::mem::zeroed::<ir::ResourceLocation>(); (api.resource_count)(raw)];
            (api.resource_locations)(raw, v.as_mut_ptr());
            v
        };
        let entries: Vec<&ir::ResourceLocation> =
            locations.iter().filter(|l| l.resource_type != ir::RESOURCE_SAMPLER).collect();
        let expected = parameters.len() + usize::from(!rs.static_samplers.is_empty());
        if entries.len() != expected {
            drop(ConverterRootSignature {
                raw,
                layout: RootLayout { offsets: Vec::new(), static_samplers: None, twins: Vec::new(), heap_twin: None, stream_scratch: None, size: 0 },
                description: rs.clone(),
                key: [0; 32],
                twinned: false,
            });
            return Err(Error::Metal {
                what: "root signature",
                message: format!("{} layout entries for {} parameters", entries.len(), rs.parameters.len()),
            });
        }
        let layout = RootLayout {
            offsets: entries[..rs.parameters.len()].iter().map(|l| l.top_level_offset).collect(),
            static_samplers: entries.get(parameters.len()).map(|l| l.top_level_offset),
            twins: if twinned {
                let twin = |i: usize| entries[rs.parameters.len() + i].top_level_offset;
                sampler_tables.iter().enumerate().map(|(i, of)| (entries[*of].top_level_offset, twin(i))).collect()
            } else {
                Vec::new()
            },
            heap_twin: (twinned && indexed).then(|| entries[tables.len() - 1].top_level_offset),
            stream_scratch: streams.then(|| entries[parameters.len() - 1].top_level_offset),
            size: entries.iter().map(|l| l.top_level_offset + l.size as u32).max().unwrap_or(0),
        };
        let mut key = crate::shader_cache::root_signature_key(rs);
        if twinned {
            key[0] ^= 1; // another layout, and other shaders
        }
        if streams {
            key[0] ^= 2;
        }
        Ok(Self { raw, layout, description: rs.clone(), key, twinned })
    }

    /// The min/max samplers a shader of this stage must work out itself.
    fn bindings(&self) -> crate::dxbc_mesh::Bindings<'_> {
        crate::dxbc_mesh::Bindings { rs: &self.description, offsets: &self.layout.offsets, static_samplers: self.layout.static_samplers }
    }

    fn filters(&self, stage: Stage) -> crate::dxil_filter::Filters {
        // D3D12_SHADER_VISIBILITY.
        let own = match stage {
            Stage::Vertex => 1,
            Stage::Hull => 2,
            Stage::Domain => 3,
            Stage::Geometry => 4,
            Stage::Fragment => 5,
            Stage::Amplification => 6,
            Stage::Mesh => 7,
            // Compute, and rays.
            _ => 0,
        };
        let native = crate::resource::native_min_max();
        let statics = self.description.static_samplers.iter().filter(|s| s.visibility == 0 || s.visibility == own).map(|s| {
            let both = s.filter & 0x40 != 0 || s.filter & 0x14 == 0x14;
            let word = crate::dxil_filter::word(s.filter, s.mip_lod_bias).filter(|_| !(native && both));
            (s.register, s.space, word.unwrap_or(0))
        });
        crate::dxil_filter::Filters { statics: statics.collect(), heaps: self.twinned }
    }
}

/// `ID3D12RootSignature`: a parsed root signature ready for the converter, plus its static
/// samplers built into a sampler table that bindings point the shader at.
pub struct RootSignatureObject {
    pub converter: ConverterRootSignature,
    static_samplers: Option<crate::resource::DescriptorHeap>,
    /// Its parameters, for the debugging probe ([`crate::probe`]).
    pub(crate) description: std::sync::Arc<str>,
}

impl RootSignatureObject {
    pub fn layout(&self) -> &RootLayout {
        &self.converter.layout
    }

    /// GPU address of the static samplers' descriptor table, if the signature has any.
    pub(crate) fn static_sampler_table(&self) -> Option<u64> {
        self.static_samplers.as_ref().map(|heap| heap.gpu_address(0))
    }
}

impl Device {
    /// `CreateRootSignature` from a serialized blob (or a shader carrying one).
    pub fn root_signature(&self, blob: &[u8]) -> Result<RootSignatureObject> {
        use crate::resource::{DescriptorHeap, DescriptorKind, SamplerDesc};
        let rs = crate::root_signature::RootSignature::parse(blob)
            .map_err(|e| Error::Metal { what: "root signature", message: e.to_string() })?;
        let converter = ConverterRootSignature::new(&rs)?;
        // Registers declared by more than one parameter (D3D12 tells them apart by visibility).
        let mut seen: Vec<(View3, u32, u32, u32)> = Vec::new();
        for p in &rs.parameters {
            if let crate::root_signature::ParameterKind::Descriptor { view, register, space, .. } = &p.kind {
                let key = (View3::from(*view), *register, *space);
                if let Some(other) = seen.iter().find(|s| (s.0, s.1, s.2) == key) {
                    unsupported!(
                        "root signature declares {:?} register {} space {} for visibility {} and {}",
                        key.0, register, space, other.3, p.visibility
                    );
                }
                seen.push((key.0, key.1, key.2, p.visibility));
            }
        }
        let static_samplers = if rs.static_samplers.is_empty() {
            None
        } else {
            let heap = DescriptorHeap::new(self, DescriptorKind::Sampler, rs.static_samplers.len())?;
            for (i, s) in rs.static_samplers.iter().enumerate() {
                // D3D12_STATIC_BORDER_COLOR: transparent black, opaque black, opaque white.
                let border_color = match s.border_color {
                    0 => [0.0; 4],
                    1 => [0.0, 0.0, 0.0, 1.0],
                    _ => [1.0; 4],
                };
                let desc = SamplerDesc {
                    filter: s.filter,
                    address: s.address,
                    mip_lod_bias: s.mip_lod_bias,
                    max_anisotropy: s.max_anisotropy,
                    comparison: s.comparison,
                    border_color,
                    min_lod: s.min_lod,
                    max_lod: s.max_lod,
                    unnormalized: s.flags & 2 != 0,
                };
                heap.set_static_sampler(i, &self.sampler(&desc)?);
            }
            Some(heap)
        };
        let description = rs
            .parameters
            .iter()
            .zip(&converter.layout.offsets)
            .map(|(p, o)| format!("@{o} {:?} vis {}", p.kind, p.visibility))
            .collect::<Vec<_>>()
            .join("; ")
            .into();
        Ok(RootSignatureObject { converter, static_samplers, description })
    }
}

impl crate::metal4::CommandList {
    /// `SetComputeRootSignature`: root arguments start over in `rs`'s layout, with its static
    /// samplers in place.
    pub fn set_compute_root_signature(&mut self, rs: &RootSignatureObject) {
        let layout = rs.layout();
        self.set_root_layout(layout.size as usize);
        self.set_root_twins(crate::metal4::Bind::Compute, layout);
        if let (Some(offset), Some(address)) = (layout.static_samplers, rs.static_sampler_table()) {
            self.set_root_argument_address(offset, address);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum View3 {
    Srv,
    Uav,
    Cbv,
    Sampler,
}

impl From<crate::root_signature::View> for View3 {
    fn from(v: crate::root_signature::View) -> Self {
        use crate::root_signature::View;
        match v {
            View::Srv => View3::Srv,
            View::Uav => View3::Uav,
            View::Cbv => View3::Cbv,
            View::Sampler => View3::Sampler,
        }
    }
}

/// A shader converted to Metal.
#[derive(Debug, Clone)]
pub struct Converted {
    /// A complete metallib.
    pub metallib: Vec<u8>,
    pub entry: String,
    pub stage: Stage,
    /// Compute, mesh and amplification shaders: `[numthreads]`.
    pub threadgroup: Option<[u32; 3]>,
    /// Vertex shaders: each input's semantic (lowercase name and index, e.g. `position0`) and
    /// the vertex attribute it reads, for building a vertex descriptor from an input layout.
    pub vertex_inputs: Vec<(String, u32)>,
    /// Vertex shaders that read SV_VertexID / SV_InstanceID need draw parameters bound.
    pub needs_draw_params: bool,
    /// Its key in the shader cache, if it's been there.
    pub(crate) cached: Option<crate::shader_cache::Key>,
}

impl Converted {
    /// A shader that's Metal source.
    pub(crate) fn source(source: &str, entry: &str, stage: Stage) -> Self {
        let metallib = [SOURCE_MAGIC, source.as_bytes()].concat();
        Self { metallib, entry: entry.to_owned(), stage, threadgroup: None, vertex_inputs: Vec::new(), needs_draw_params: false, cached: None }
    }
}

/// Converts DXIL (a `D3D12_SHADER_BYTECODE`) for `stage`, using the root signature embedded in
/// it.
pub fn convert(dxil: &[u8], entry: &str, stage: Stage) -> Result<Converted> {
    convert_with(dxil, entry, stage, None)
}

/// `IRCompatibilityFlagTextureMinLODClamp | IRCompatibilityFlagSamplerLODBias`.
const COMPATIBILITY: u32 = (1 << 2) | (1 << 3);

/// Converts DXIL for `stage` against `root_signature`, as `Create*PipelineState` does with the
/// pipeline's root signature (falling back to one embedded in the shader when `None`).
///
/// Results are cached in memory and on disk ([`crate::shader_cache`]).
pub fn convert_with(
    dxil: &[u8],
    entry: &str,
    stage: Stage,
    root_signature: Option<&ConverterRootSignature>,
) -> Result<Converted> {
    convert_with_options(dxil, entry, stage, root_signature, &Outputs::default())
}

/// [`convert_with`] for a pixel shader whose pipeline does more with its outputs than blend them.
pub fn convert_with_options(
    dxil: &[u8],
    entry: &str,
    stage: Stage,
    root_signature: Option<&ConverterRootSignature>,
    outputs: &Outputs,
) -> Result<Converted> {
    if crate::dxbc::is_dxbc(dxil) {
        // Not cached: translating takes less time than reading a cache entry.
        return translate_dxbc(dxil, entry, stage, root_signature, outputs).inspect_err(|e| unsupported!("{e}"));
    }
    let mut keyed = if outputs.dual_source { format!("{entry}\0dual-source") } else { entry.to_owned() };
    if let Some(logic) = &outputs.logic {
        keyed += &format!("\0logic {} {logic:?}", crate::logic::VERSION);
    }
    if root_signature.is_some_and(|rs| !rs.filters(stage).is_empty()) {
        keyed += &format!("\0min-max {}", crate::dxil_filter::VERSION);
    }
    let key = crate::shader_cache::key(dxil, &keyed, stage, root_signature.map(|rs| &rs.key));
    if let Some(hit) = crate::shader_cache::get(&key) {
        trace!("shader cache hit: {entry} ({stage:?})");
        return Ok(hit);
    }
    let mut converted = convert_options(dxil, entry, stage, root_signature, outputs)?;
    converted.cached = Some(key);
    crate::shader_cache::put(&key, &converted);
    Ok(converted)
}

/// [`convert_with_options`] without the cache.
fn convert_options(
    dxil: &[u8],
    entry: &str,
    stage: Stage,
    root_signature: Option<&ConverterRootSignature>,
    outputs: &Outputs,
) -> Result<Converted> {
    let api = api()?;
    let compiler = Compiler::new(api, root_signature, false)?;
    let combined = outputs.logic.as_ref().and_then(|logic| {
        // SAFETY: a configured compiler.
        unsafe { (api.set_framebuffer_fetch_space)(compiler.raw, crate::logic::TARGET_SPACE) };
        crate::dxil_patch::patch_with(dxil, "a logic op left out", |b| crate::logic::rewrite(b, logic))
    });
    let dxil = combined.as_deref().unwrap_or(dxil);
    if outputs.dual_source {
        // SAFETY: a configured compiler before its compile (the setting lasts one compile).
        // `IRDualSourceBlendingConfigurationForceEnabled`.
        unsafe { (api.set_dual_source_blending)(compiler.raw, 1) };
    }
    // SAFETY: the converter's documented call sequence; `Obj` and `Compiler` destroy what they
    // hold, and `dxil` outlives the input object made without copying it.
    unsafe {
        let (_input, output) = compiler.compile(dxil, entry, stage)?;
        let mut metallib = output.metallib(stage).ok_or_else(|| compiler.fail(entry, stage, format!("no {stage:?} stage")))?;
        if stage == Stage::Fragment
            && let Err(e) = crate::air_edit::mend_stencil(&mut metallib)
        {
            crate::unsupported!("SV_StencilRef: {e}");
        }
        let mut threadgroup = None;
        let mut vertex_inputs = Vec::new();
        let mut needs_draw_params = false;
        let refl = Reflection::of(api, &output, stage);
        if let Some(refl) = &refl {
            match stage {
                Stage::Mesh => {
                    let mut info = MsInfo { version: 1, ..MsInfo::default() };
                    if (api.mesh_info)(refl.0, 1, &mut info) {
                        threadgroup = Some(info.num_threads);
                        (api.mesh_info_release)(&mut info);
                    }
                }
                Stage::Amplification => {
                    let mut info = AsInfo { version: 1, ..AsInfo::default() };
                    if (api.amplification_info)(refl.0, 1, &mut info) {
                        threadgroup = Some(info.num_threads);
                        (api.amplification_info_release)(&mut info);
                    }
                }
                Stage::Compute => {
                    let mut info = CsInfo { version: 1, tg_size: [0; 3] };
                    if (api.compute_info)(refl.0, 1, &mut info) {
                        threadgroup = Some(info.tg_size);
                    }
                }
                Stage::Vertex => {
                    if let Some(info) = refl.vertex_info(api) {
                        needs_draw_params = info.needs_draw_params;
                        vertex_inputs = info.inputs;
                    }
                }
                _ => {}
            }
        }
        Ok(Converted { metallib, entry: entry.to_owned(), stage, threadgroup, vertex_inputs, needs_draw_params, cached: None })
    }
}

/// The shaders of an emulated geometry pipeline ([`convert_geometry`]).
///
/// Metal has no geometry stage, so the converter builds one from a mesh pipeline: the vertex
/// shader runs in the object stage (as `<entry>.dxil_irconverter_object_shader`), fetching its
/// inputs through a synthesized stage-in function linked into it, and hands the vertices to the
/// geometry shader, which runs as the mesh stage and emits the primitives.
#[derive(Debug, Clone)]
pub struct GeometryShaders {
    pub vertex: Converted,
    /// A metallib with the stage-in function for the pipeline's input layout.
    pub stage_in: Vec<u8>,
    pub geometry: Converted,
    /// Bytes of each vertex the vertex shader outputs (`gsVertexSizeInBytes`).
    pub vertex_output_size: u32,
    /// `gsMaxInputPrimitivesPerMeshThreadgroup`.
    pub max_input_primitives: u32,
    /// The geometry shader's input primitive (`IRInputPrimitive`: 1 point, 2 line, 3 triangle,
    /// 6 line with adjacency, 7 triangle with adjacency).
    pub input_primitive: u32,
    /// The geometry shader's own instances (`[instance(n)]`), at least 1.
    pub instances: u32,
    /// What it emits is only streamed out.
    pub hidden: bool,
}

/// [`convert_geometry`] for a pipeline that streams out what its geometry shader emits, with a
/// [`ConverterRootSignature::recording`].
pub fn convert_streaming_geometry(
    vs: &[u8],
    gs: &[u8],
    input_layout: &[crate::graphics::InputElement],
    root_signature: &ConverterRootSignature,
    so: &crate::stream_out::StreamOutput,
) -> Result<(GeometryShaders, crate::stream_out::Recording)> {
    use crate::{dxil_patch::patch_with, dxil_stream};
    let fail = |message: String| Error::Metal { what: "stream output", message };
    let scratch = root_signature.layout.stream_scratch.ok_or_else(|| fail("a root signature with no room for it".to_owned()))?;
    let layout = dxil_stream::layout(gs, so).map_err(fail)?;
    let gs = patch_with(gs, "stream output of a geometry shader", |b| dxil_stream::record(b, &layout, so.rasterized))
        .ok_or_else(|| fail("a geometry shader it can't follow".to_owned()))?;
    let numbered = patch_with(vs, "instances of a draw with stream output", dxil_stream::number_instances);
    let mut shaders = convert_geometry(numbered.as_deref().unwrap_or(vs), &gs, input_layout, Some(root_signature))?;
    shaders.hidden = so.rasterized.is_none();
    Ok((shaders, crate::stream_out::Recording { layout, scratch }))
}

/// The vertex shader of an emulated (geometry or tessellation) pipeline, compiled for the object
/// stage, with a stage-in function synthesized for `input_layout`, and its output size.
unsafe fn emulated_vertex(
    api: &'static Api,
    compiler: &Compiler,
    vs: &[u8],
    input_layout: &[crate::graphics::InputElement],
) -> Result<(Converted, Vec<u8>, u32)> {
    let vs_entry = "doors_vs";
    if input_layout.len() > 31 {
        return Err(compiler.fail(vs_entry, Stage::Vertex, format!("{} input elements (31 at most)", input_layout.len())));
    }
    // SAFETY: the layout's name pointers outlive the synthesis.
    unsafe {
        let (_vs_input, vs_out) = compiler.compile(vs, vs_entry, Stage::Vertex)?;
        let vertex_lib = vs_out.metallib(Stage::Vertex).ok_or_else(|| compiler.fail(vs_entry, Stage::Vertex, "no vertex stage".into()))?;
        let refl = Reflection::of(api, &vs_out, Stage::Vertex)
            .ok_or_else(|| compiler.fail(vs_entry, Stage::Vertex, "no reflection".into()))?;
        let info = refl.vertex_info(api).ok_or_else(|| compiler.fail(vs_entry, Stage::Vertex, "no vertex info".into()))?;

        let names: Vec<CString> =
            input_layout.iter().map(|e| CString::new(e.semantic.as_str()).unwrap_or_default()).collect();
        let mut layout = InputLayout {
            version: 1,
            semantic_names: [std::ptr::null(); 31],
            elements: [InputElementDesc::default(); 31],
            num_elements: input_layout.len() as u32,
        };
        let mut next_offset = [0u32; 32];
        for (i, e) in input_layout.iter().enumerate() {
            let slot = (e.slot as usize).min(31);
            let size = crate::graphics::vertex_format(e.format).map_or(4, crate::graphics::vertex_size);
            let offset =
                if e.offset == crate::graphics::APPEND_ALIGNED { next_offset[slot].next_multiple_of(4) } else { e.offset };
            next_offset[slot] = offset + size;
            layout.semantic_names[i] = names[i].as_ptr();
            layout.elements[i] = InputElementDesc {
                semantic_index: e.semantic_index,
                format: e.format,
                input_slot: e.slot,
                aligned_byte_offset: offset,
                instance_data_step_rate: e.step_rate,
                input_slot_class: u32::from(e.per_instance),
            };
        }
        let lib = (api.metallib_create)();
        let stage_in = if (api.synthesize_stage_in)(compiler.raw, refl.0, &layout, lib) { Some(lib_bytes(api, lib)) } else { None };
        (api.metallib_destroy)(lib);
        let stage_in = stage_in.ok_or_else(|| compiler.fail(vs_entry, Stage::Vertex, "stage-in synthesis failed".into()))?;
        let vertex = Converted {
            metallib: vertex_lib,
            entry: vs_entry.to_owned(),
            stage: Stage::Vertex,
            threadgroup: None,
            vertex_inputs: info.inputs,
            needs_draw_params: false,
            cached: None,
        };
        Ok((vertex, stage_in, info.output_size))
    }
}


/// [`convert_geometry`] for a pipeline that rasterizes what its geometry shader emits
/// conservatively: it's all recorded, to be drawn after. `None` if it emits points or lines.
pub fn convert_recorded_geometry(
    vs: &[u8],
    gs: &[u8],
    input_layout: &[crate::graphics::InputElement],
    root_signature: &ConverterRootSignature,
) -> Result<Option<(GeometryShaders, crate::stream_out::Recording)>> {
    let fail = |message: String| Error::Metal { what: "conservative rasterization", message };
    let everything = crate::dxil_stream::everything(gs).map_err(fail)?;
    let (shaders, recording) = convert_streaming_geometry(vs, gs, input_layout, root_signature, &everything)?;
    Ok((recording.layout.emits.vertices == 3).then_some((shaders, recording)))
}

/// A vertex shader converted for the object stage of an emulated pipeline.
#[derive(Debug, Clone)]
pub struct ObjectVertex {
    pub vertex: Converted,
    /// A metallib with the stage-in function for the pipeline's input layout.
    pub stage_in: Vec<u8>,
    /// Bytes of each vertex it outputs.
    pub output_size: u32,
}

/// Converts a vertex shader for the object stage alone.
pub fn convert_object_vertex(
    vs: &[u8],
    input_layout: &[crate::graphics::InputElement],
    root_signature: Option<&ConverterRootSignature>,
) -> Result<ObjectVertex> {
    if crate::dxbc::is_dxbc(vs) {
        let fail = |message: String| Error::Metal { what: "DXBC vertex shader", message };
        let rs = root_signature.ok_or_else(|| fail("no root signature".into()))?;
        let (object, output_size) =
            crate::dxbc_mesh::object(vs, input_layout, &rs.bindings(), &rs.filters(Stage::Vertex), 1).map_err(fail)?;
        return Ok(ObjectVertex { vertex: Converted::source(&object, "doors_object", Stage::Vertex), stage_in: Vec::new(), output_size });
    }
    let api = api()?;
    let compiler = Compiler::new(api, root_signature, true)?;
    // SAFETY: as in `convert_options`.
    let (vertex, stage_in, output_size) = unsafe { emulated_vertex(api, &compiler, vs, input_layout)? };
    Ok(ObjectVertex { vertex, stage_in, output_size })
}

/// Converts a vertex and geometry shader pair, with the pipeline's input layout, for an
/// emulated geometry pipeline.
pub fn convert_geometry(
    vs: &[u8],
    gs: &[u8],
    input_layout: &[crate::graphics::InputElement],
    root_signature: Option<&ConverterRootSignature>,
) -> Result<GeometryShaders> {
    if crate::dxbc::is_dxbc(vs) || crate::dxbc::is_dxbc(gs) {
        let fail = |message: String| Error::Metal { what: "DXBC geometry pipeline", message };
        let rs = one_model(&[vs, gs], root_signature).map_err(fail)?;
        let s = crate::dxbc_mesh::geometry(vs, gs, input_layout, &rs.bindings(), [&rs.filters(Stage::Vertex), &rs.filters(Stage::Geometry)])
            .map_err(fail)?;
        return Ok(GeometryShaders {
            vertex: Converted::source(&s.object, "doors_object", Stage::Vertex),
            stage_in: Vec::new(),
            geometry: Converted::source(&s.mesh, "doors_mesh", Stage::Geometry),
            vertex_output_size: s.vertex_size,
            max_input_primitives: s.primitives,
            input_primitive: s.shape.input_primitive,
            instances: s.instances,
            hidden: false,
        });
    }
    let api = api()?;
    let compiler = Compiler::new(api, root_signature, true)?;
    // SAFETY: as in `convert_options`.
    let (vertex, stage_in, output_size) = unsafe { emulated_vertex(api, &compiler, vs, input_layout)? };
    let (geometry, max_input_primitives, input_primitive, instances) = emulated_geometry(api, &compiler, gs)?;
    trace!(
        "geometry pipeline shaders: {output_size} vertex output bytes, {max_input_primitives} primitives per mesh threadgroup, input primitive {input_primitive}"
    );
    Ok(GeometryShaders {
        vertex,
        stage_in,
        geometry,
        vertex_output_size: output_size,
        max_input_primitives,
        input_primitive,
        instances,
        hidden: false,
    })
}

/// A geometry shader for an emulated pipeline's mesh stage, the most primitives a mesh
/// threadgroup of it takes, what it takes, and its instances.
fn emulated_geometry(api: &'static Api, compiler: &Compiler<'_>, gs: &[u8]) -> Result<(Converted, u32, u32, u32)> {
    let gs_entry = "doors_gs";
    // SAFETY: as in `convert_options`.
    unsafe {
        let (_gs_input, gs_out) = compiler.compile(gs, gs_entry, Stage::Geometry)?;
        let geometry_lib =
            gs_out.metallib(Stage::Geometry).ok_or_else(|| compiler.fail(gs_entry, Stage::Geometry, "no geometry stage".into()))?;
        let grefl = Reflection::of(api, &gs_out, Stage::Geometry)
            .ok_or_else(|| compiler.fail(gs_entry, Stage::Geometry, "no reflection".into()))?;
        let mut g: GsInfo = std::mem::zeroed();
        g.version = 1;
        if !(api.geometry_info)(grefl.0, 1, &mut g) {
            return Err(compiler.fail(gs_entry, Stage::Geometry, "no geometry info".into()));
        }
        let (max_input_primitives, input_primitive, instances) =
            (g.max_input_primitives_per_mesh_threadgroup, g.input_primitive, g.instance_count);
        (api.geometry_info_release)(&mut g);
        let geometry = Converted {
            metallib: geometry_lib,
            entry: gs_entry.to_owned(),
            stage: Stage::Geometry,
            threadgroup: None,
            vertex_inputs: Vec::new(),
            needs_draw_params: false,
            cached: None,
        };
        Ok((geometry, max_input_primitives, input_primitive, instances.max(1)))
    }
}

/// The root signature of shaders that are all shader model 5.
fn one_model<'a>(
    shaders: &[&[u8]],
    root_signature: Option<&'a ConverterRootSignature>,
) -> std::result::Result<&'a ConverterRootSignature, String> {
    if !shaders.iter().all(|s| crate::dxbc::is_dxbc(s)) {
        return Err("shader models 5 and 6 in one pipeline's stages before the rasterizer".into());
    }
    root_signature.ok_or("no root signature".into())
}

/// A tessellation pipeline of shader model 5 shaders ([`crate::dxbc_mesh`]).
#[derive(Clone)]
pub struct MeshTessellation {
    pub object: Converted,
    pub mesh: Converted,
    pub control_points: u32,
    pub(crate) threads: u32,
    pub(crate) output_primitive: u32,
}

/// Translates a shader model 5 tessellation pipeline's shaders, maybe with a geometry shader.
pub fn translate_tessellation(
    stages: [&[u8]; 3],
    gs: Option<&[u8]>,
    input_layout: &[crate::graphics::InputElement],
    root_signature: Option<&ConverterRootSignature>,
) -> Result<MeshTessellation> {
    let fail = |message: String| Error::Metal { what: "DXBC tessellation pipeline", message };
    let all: Vec<&[u8]> = stages.iter().copied().chain(gs).collect();
    let rs = one_model(&all, root_signature).map_err(fail)?;
    let filters = [Stage::Vertex, Stage::Hull, Stage::Domain, Stage::Geometry].map(|s| rs.filters(s));
    let s = crate::dxbc_mesh::tessellation(stages, gs, input_layout, &rs.bindings(), filters.each_ref()).map_err(fail)?;
    Ok(MeshTessellation {
        object: Converted::source(&s.object, "doors_object", Stage::Vertex),
        mesh: Converted::source(&s.mesh, "doors_mesh", Stage::Mesh),
        control_points: s.shape.input_points.max(1),
        threads: s.shape.input_points.max(s.shape.output_points).max(1),
        output_primitive: s.shape.output_primitive,
    })
}

/// A tessellation pipeline's shaders, converted for emulation: the vertex and hull shaders run
/// in object threadgroups, the tessellator and domain shader in mesh threadgroups
/// (`IRRuntimeNewGeometryTessellationEmulationPipeline`).
#[derive(Clone)]
pub struct TessellationShaders {
    pub vertex: Converted,
    pub stage_in: Vec<u8>,
    /// Holds `irconverter_hull_shader` and `irconverter_tessellator`.
    pub hull: Vec<u8>,
    /// Holds `irconverter_dxil_domain_shader` and the pass-through mesh functions.
    pub domain: Vec<u8>,
    pub vertex_output_size: u32,
    /// `IRRuntimeTessellationPipelineConfig`'s other fields.
    pub output_primitive: u32,
    pub max_patches_per_object_threadgroup: u32,
    pub input_control_points: u32,
    pub object_threads_per_patch: u32,
    pub max_tessellation_factor: f32,
    pub max_input_primitives_per_mesh_threadgroup: u32,
    /// A geometry shader in place of the pass-through mesh function, and its instances.
    pub geometry: Option<(Converted, u32)>,
}

/// Converts a vertex, hull and domain shader set, with the pipeline's input layout, for an
/// emulated tessellation pipeline. Without a geometry shader the domain shader's output goes
/// through the converter's pass-through mesh function.
pub fn convert_tessellation(
    vs: &[u8],
    hs: &[u8],
    ds: &[u8],
    gs: Option<&[u8]>,
    input_layout: &[crate::graphics::InputElement],
    root_signature: Option<&ConverterRootSignature>,
) -> Result<TessellationShaders> {
    let api = api()?;
    let compiler = Compiler::new(api, root_signature, true)?;
    let (hs_entry, ds_entry) = ("doors_hs", "doors_ds");
    // SAFETY: as in `convert_options`.
    unsafe {
        let (vertex, stage_in, vertex_output_size) = emulated_vertex(api, &compiler, vs, input_layout)?;
        let (_hs_input, hs_out) = compiler.compile(hs, hs_entry, Stage::Hull)?;
        let hull = hs_out.metallib(Stage::Hull).ok_or_else(|| compiler.fail(hs_entry, Stage::Hull, "no hull stage".into()))?;
        let hrefl = Reflection::of(api, &hs_out, Stage::Hull).ok_or_else(|| compiler.fail(hs_entry, Stage::Hull, "no reflection".into()))?;
        let mut h: HsInfo = std::mem::zeroed();
        h.version = 1;
        if !(api.hull_info)(hrefl.0, 1, &mut h) {
            return Err(compiler.fail(hs_entry, Stage::Hull, "no hull info".into()));
        }
        let hull_info = (
            h.tessellator_output_primitive as u32,
            h.max_patches_per_object_threadgroup,
            h.input_control_point_count,
            h.max_object_threads_per_patch,
            h.max_tessellation_factor,
            h.output_control_point_count,
            h.output_control_point_size,
            h.patch_constants_size,
        );
        (api.hull_info_release)(&mut h);

        let (_ds_input, ds_out) = compiler.compile(ds, ds_entry, Stage::Domain)?;
        let domain = ds_out.metallib(Stage::Domain).ok_or_else(|| compiler.fail(ds_entry, Stage::Domain, "no domain stage".into()))?;
        let drefl =
            Reflection::of(api, &ds_out, Stage::Domain).ok_or_else(|| compiler.fail(ds_entry, Stage::Domain, "no reflection".into()))?;
        let mut d: DsInfo = std::mem::zeroed();
        d.version = 1;
        if !(api.domain_info)(drefl.0, 1, &mut d) {
            return Err(compiler.fail(ds_entry, Stage::Domain, "no domain info".into()));
        }
        let (max_input_primitives, ds_points, ds_point_size, ds_constants) =
            (d.max_input_prims_per_mesh_threadgroup, d.input_control_point_count, d.input_control_point_size, d.patch_constants_size);
        (api.domain_info_release)(&mut d);
        let (output_primitive, max_patches, input_points, threads, max_factor, hs_points, hs_point_size, hs_constants) = hull_info;
        // `IRRuntimeValidateTessellationPipeline`: the hull's outputs are the domain's inputs.
        if (hs_points, hs_point_size, hs_constants) != (ds_points, ds_point_size, ds_constants) {
            return Err(compiler.fail(
                ds_entry,
                Stage::Domain,
                format!(
                    "hull outputs ({hs_points} points of {hs_point_size} bytes, {hs_constants} bytes of constants) don't match the domain's inputs ({ds_points}, {ds_point_size}, {ds_constants})"
                ),
            ));
        }
        trace!(
            "tessellation shaders: {vertex_output_size} vertex output bytes, {input_points} control points in, {max_patches} patches per object threadgroup, {threads} threads per patch, output primitive {output_primitive}, max factor {max_factor}, {max_input_primitives} primitives per mesh threadgroup"
        );
        let (geometry, max_input_primitives) = match gs {
            Some(gs) => {
                let (geometry, most, _, instances) = emulated_geometry(api, &compiler, gs)?;
                (Some((geometry, instances)), most)
            }
            None => (None, max_input_primitives),
        };
        Ok(TessellationShaders {
            vertex,
            stage_in,
            hull,
            domain,
            vertex_output_size,
            output_primitive,
            max_patches_per_object_threadgroup: max_patches,
            input_control_points: input_points,
            object_threads_per_patch: threads,
            max_tessellation_factor: max_factor,
            max_input_primitives_per_mesh_threadgroup: max_input_primitives,
            geometry,
        })
    }
}

/// A converter compiler, destroyed on drop.
struct Compiler<'a> {
    api: &'static Api,
    raw: *mut Opaque,
    root_signature: Option<&'a ConverterRootSignature>,
}

impl<'a> Compiler<'a> {
    fn new(api: &'static Api, root_signature: Option<&'a ConverterRootSignature>, emulation: bool) -> Result<Self> {
        // SAFETY: a new compiler, configured before any compile; the root signature outlives it
        // (it's borrowed for the compiler's whole life here).
        unsafe {
            let raw = (api.compiler_create)();
            if raw.is_null() {
                return Err(Error::Create("shader compiler"));
            }
            if let Some(rs) = root_signature {
                (api.set_global_root_signature)(raw, rs.raw);
            }
            // D3D12 semantics the converter leaves out unless asked: an SRV's ResourceMinLODClamp
            // and a sampler's MipLODBias, both carried in descriptors (gallery: "texture types").
            (api.set_compatibility_flags)(raw, COMPATIBILITY);
            if emulation {
                (api.enable_emulation)(raw, true);
                // `IRStageInCodeGenerationModeUseSeparateStageInFunction`.
                (api.set_stage_in_mode)(raw, 1);
            }
            Ok(Self { api, raw, root_signature })
        }
    }

    fn fail(&self, entry: &str, stage: Stage, message: String) -> Error {
        unsupported!("shader conversion of {entry} ({stage:?}) failed: {message}");
        Error::Metal { what: "shader conversion", message }
    }

    /// Compiles `dxil`, naming the Metal function `entry`: the input object (which must outlive
    /// the output) and the output.
    unsafe fn compile(&self, dxil: &[u8], entry: &str, stage: Stage) -> Result<(Obj, Obj)> {
        let api = self.api;
        let entry_c = CString::new(entry).map_err(|e| self.fail(entry, stage, e.to_string()))?;
        let patched = crate::dxil_patch::patch(dxil, &self.root_signature.map(|rs| rs.filters(stage)).unwrap_or_default());
        // SAFETY: the caller keeps `dxil` alive as long as the input object.
        unsafe {
            (api.set_entry_point)(self.raw, entry_c.as_ptr());
            let input = Obj(api, match &patched {
                // `IRBytecodeOwnershipCopy`, or `IRBytecodeOwnershipNone`.
                Some(p) => (api.object_from_dxil)(p.as_ptr(), p.len(), 1),
                None => (api.object_from_dxil)(dxil.as_ptr(), dxil.len(), 0),
            });
            let mut error: *mut Opaque = std::ptr::null_mut();
            // No input name: D3D12 pipeline shaders have one entry point, and their descs don't
            // name it. `entry` is only what the Metal function is called.
            let output = (api.compile)(self.raw, std::ptr::null(), input.1, &mut error);
            if output.is_null() {
                return Err(self.fail(entry, stage, take_error(api, error)));
            }
            Ok((input, Obj(api, output)))
        }
    }

    /// Compiles a ray tracing shader: the function `from.1` of the library `from.0`, or an
    /// intersection shader and an any-hit shader made into one function. The Metal function is
    /// called `name`.
    unsafe fn compile_ray(&self, name: &str, stage: Stage, from: RayFunction<'_>, any_hit: Option<RayFunction<'_>>) -> Result<Vec<u8>> {
        let api = self.api;
        let c = |s: &str| CString::new(s).map_err(|e| self.fail(name, stage, e.to_string()));
        let name_c = c(name)?;
        let filters = self.root_signature.map(|rs| rs.filters(stage)).unwrap_or_default();
        let load = |dxil: &[u8]| {
            let patched = crate::dxil_patch::patch(dxil, &filters);
            let bytes = patched.as_deref().unwrap_or(dxil);
            // SAFETY: `IRBytecodeOwnershipCopy`: the converter keeps its own.
            Obj(api, unsafe { (api.object_from_dxil)(bytes.as_ptr(), bytes.len(), 1) })
        };
        let (input, entry) = (load(from.library), c(from.entry)?);
        // SAFETY: the converter's documented call sequence, on objects that live through it.
        unsafe {
            (api.set_entry_point)(self.raw, name_c.as_ptr());
            let mut error: *mut Opaque = std::ptr::null_mut();
            let output = match any_hit {
                Some(second) => {
                    let (other, second_entry) = (load(second.library), c(second.entry)?);
                    (api.combine)(self.raw, entry.as_ptr(), input.1, second_entry.as_ptr(), other.1, &mut error)
                }
                None => (api.compile)(self.raw, entry.as_ptr(), input.1, &mut error),
            };
            if output.is_null() {
                return Err(self.fail(name, stage, take_error(api, error)));
            }
            let output = Obj(api, output);
            // Which stage a combined function counts as isn't documented.
            [stage, Stage::Intersection, Stage::AnyHit]
                .into_iter()
                .find_map(|s| output.metallib(s).filter(|l| !l.is_empty()))
                .ok_or_else(|| self.fail(name, stage, format!("no {stage:?} stage")))
        }
    }
}

/// What a shader says it needs (`D3D_SHADER_REQUIRES_…`), as [`features`] returns it.
pub mod feature {
    pub const STENCIL_REF: u64 = 0x200;
    pub const INNER_COVERAGE: u64 = 0x400;
    /// Rasterizer-ordered views.
    pub const ORDERED_VIEWS: u64 = 0x1000;
}

/// The features a DXIL container's shader needs, by its `SFI0` part.
pub fn features(container: &[u8]) -> u64 {
    crate::dxil_library::part(container, b"SFI0").and_then(|p| p.first_chunk()).map_or(0, |b| u64::from_le_bytes(*b))
}

/// Whether a shader may write to buffers or textures: it has unordered access views, or can pick
/// them from the descriptor heap. When in doubt, it may.
pub fn writes_memory(container: &[u8]) -> bool {
    /// `D3D_SHADER_REQUIRES_RESOURCE_DESCRIPTOR_HEAP_INDEXING`.
    const HEAP_INDEXING: u64 = 0x200_0000;
    if features(container) & HEAP_INDEXING != 0 {
        return true;
    }
    let part = |name| crate::dxil_library::part(container, name);
    let word = |p: &[u8], at: usize| p.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().expect("four bytes")));
    if let Some(code) = part(b"SHEX").or_else(|| part(b"SHDR")) {
        // Version and length, then instructions, each with its length.
        let mut at = 8;
        while let Some(token) = word(code, at) {
            let len = match token & 0x7ff {
                156..=158 => return true, // dcl_uav_typed, _raw, _structured
                53 => word(code, at + 4).unwrap_or(0), // custom data: its length follows
                _ => token >> 24 & 0x7f,
            };
            if len == 0 {
                return true;
            }
            at += 4 * len as usize;
        }
        return false;
    }
    // Pipeline state validation: runtime info after its size, then the resources: how many, the
    // size of each, and each with its `PSVResourceType` first.
    let listed = |p: &[u8]| {
        let at = 4 + word(p, 0)? as usize;
        let n = word(p, at)? as usize;
        if n == 0 {
            return Some(false);
        }
        let size = word(p, at + 4)? as usize;
        (0..n).try_fold(false, |any, i| Some(any || word(p, at + 8 + size * i)? >= 6)) // UAVTyped and up
    };
    part(b"PSV0").and_then(listed).unwrap_or(true)
}

/// A function of a DXIL library, by its HLSL name: the converter finds nothing by a mangled one.
#[derive(Clone, Copy)]
pub(crate) struct RayFunction<'a> {
    pub library: &'a [u8],
    pub entry: &'a str,
}

/// What every shader of a ray tracing pipeline is compiled with, the same for all of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct RayOptions {
    pub attribute_bytes: u32,
    /// `IRRaytracingPipelineFlags`, which are D3D12's.
    pub flags: u32,
    pub recursion: u32,
    /// Ray generation shaders become functions that a kernel calls, not kernels.
    pub indirect: bool,
    /// The intrinsics closest-hit, miss, any-hit and callable shaders use, for a tighter calling
    /// convention. None: any of them.
    pub masks: Option<[u64; 4]>,
}

/// A compiler's ray tracing settings, destroyed on drop.
struct RayConfig(&'static Api, *mut Opaque);

impl RayConfig {
    fn new(api: &'static Api, o: &RayOptions) -> Self {
        // SAFETY: a new configuration, set up before anything uses it.
        unsafe {
            let c = (api.ray_config_create)();
            (api.ray_config_attributes)(c, o.attribute_bytes);
            (api.ray_config_flags)(c, (o.flags & 0x300) as i32);
            (api.ray_config_recursion)(c, o.recursion as i32);
            // `IRRayGenerationCompilationKernel`, or `…VisibleFunction`.
            (api.ray_config_raygen_mode)(c, i32::from(o.indirect));
            // `IRIntersectionFunctionCompilationIntersectionFunctionBufferFunction`.
            (api.ray_config_intersection_mode)(c, 2);
            if let Some([closest, miss, any, callable]) = o.masks {
                (api.ray_config_masks)(c, closest, miss, any, callable);
            }
            Self(api, c)
        }
    }
}

impl Drop for RayConfig {
    fn drop(&mut self) {
        // SAFETY: created in `new`, destroyed once.
        unsafe { (self.0.ray_config_destroy)(self.1) }
    }
}

/// The ray tracing intrinsics a shader uses, for [`RayOptions::masks`].
pub(crate) fn ray_intrinsics(from: RayFunction<'_>) -> Result<u64> {
    let api = api()?;
    let entry = CString::new(from.entry).map_err(|_| Error::Create("shader entry point"))?;
    // SAFETY: an object that lives through the call.
    unsafe {
        let object = Obj(api, (api.object_from_dxil)(from.library.as_ptr(), from.library.len(), 0));
        Ok((api.gather_intrinsics)(object.1, entry.as_ptr()))
    }
}

/// A compiler for ray tracing shaders, and its settings, which must outlive its compiles.
fn ray_compiler<'a>(api: &'static Api, global: Option<&'a ConverterRootSignature>, options: &RayOptions) -> Result<(Compiler<'a>, RayConfig)> {
    let compiler = Compiler::new(api, global, false)?;
    let config = RayConfig::new(api, options);
    // SAFETY: a new compiler. `IRGPUFamilyApple9` and macOS 26 (`IROperatingSystem_macOS`) are
    // what intersection function buffers need.
    unsafe {
        (api.set_minimum_gpu_family)(compiler.raw, 1009);
        (api.set_minimum_deployment)(compiler.raw, 0, c"26.0.0".as_ptr());
        (api.set_ray_config)(compiler.raw, config.1);
        // `IRCompilerValidationFlagNone`: by default every resource in the library must be in the
        // root signatures, though other shaders of it may have others.
        (api.set_validation_flags)(compiler.raw, 0);
    }
    Ok((compiler, config))
}

/// Converts one shader of a ray tracing pipeline, or an intersection and an any-hit shader
/// together (`any_hit`). `procedural`: what a hit group's geometry is. Cached like the rest.
pub(crate) fn convert_ray(
    stage: Stage,
    from: RayFunction<'_>,
    any_hit: Option<RayFunction<'_>>,
    procedural: bool,
    global: Option<&ConverterRootSignature>,
    local: Option<&ConverterRootSignature>,
    options: &RayOptions,
) -> Result<Converted> {
    use sha2::{Digest, Sha256};
    let mut keyed = format!("{}\0ray {} {procedural} {options:?} {:?}", from.entry, crate::dxil_handles::VERSION, local.map(|l| l.key));
    if let Some(second) = any_hit {
        keyed += &format!("\0{} {:?}", second.entry, Sha256::digest(second.library));
    }
    if global.is_some_and(|rs| !rs.filters(stage).is_empty()) {
        keyed += &format!("\0min-max {}", crate::dxil_filter::VERSION);
    }
    let key = crate::shader_cache::key(from.library, &keyed, stage, global.map(|rs| &rs.key));
    if let Some(hit) = crate::shader_cache::get(&key) {
        return Ok(hit);
    }
    let api = api()?;
    // Unique in a pipeline, where every function is linked by its name.
    let name = key[..12].iter().fold("doors_rt_".to_owned(), |s, b| s + &format!("{b:02x}"));
    let (compiler, _config) = ray_compiler(api, global, options)?;
    // SAFETY: a configured compiler, and root signatures and settings that outlive it.
    let metallib = unsafe {
        if let Some(local) = local {
            (api.set_local_root_signature)(compiler.raw, local.raw);
        }
        (api.set_hit_group_type)(compiler.raw, i32::from(procedural));
        compiler.compile_ray(&name, stage, from, any_hit)?
    };
    let converted = Converted { metallib, entry: name, stage, threadgroup: None, vertex_inputs: Vec::new(), needs_draw_params: false, cached: None };
    crate::shader_cache::put(&key, &converted);
    Ok(converted)
}

/// The kernel (`RaygenIndirection`) that calls the ray generation function a shader table names.
pub(crate) fn ray_dispatch_kernel(global: Option<&ConverterRootSignature>, options: &RayOptions) -> Result<Vec<u8>> {
    let api = api()?;
    let (compiler, _config) = ray_compiler(api, global, options)?;
    // SAFETY: as above; the binary is destroyed after its bytes are taken.
    unsafe {
        let lib = (api.metallib_create)();
        let bytes = (api.synthesize_ray_dispatch)(compiler.raw, lib).then(|| lib_bytes(api, lib));
        (api.metallib_destroy)(lib);
        bytes.ok_or_else(|| compiler.fail("RaygenIndirection", Stage::RayGeneration, "synthesis failed".into()))
    }
}

/// An error object's code and message; it's destroyed.
unsafe fn take_error(api: &Api, error: *mut Opaque) -> String {
    if error.is_null() {
        return "unknown error".to_owned();
    }
    // SAFETY: an error the converter just handed out.
    unsafe {
        let code = (api.error_code)(error);
        let payload = (api.error_payload)(error).cast::<c_char>();
        let text = if payload.is_null() { String::new() } else { CStr::from_ptr(payload).to_string_lossy().into_owned() };
        (api.error_destroy)(error);
        format!("error {code} {text}").trim().to_owned()
    }
}

impl Drop for Compiler<'_> {
    fn drop(&mut self) {
        // SAFETY: created in `new`, destroyed once.
        unsafe { (self.api.compiler_destroy)(self.raw) }
    }
}

/// A converter object (`IRObject`), destroyed on drop.
struct Obj(&'static Api, *mut Opaque);

impl Obj {
    /// The metallib for `stage`, if the object has that stage.
    unsafe fn metallib(&self, stage: Stage) -> Option<Vec<u8>> {
        let api = self.0;
        // SAFETY: a valid output object and a fresh binary, destroyed below.
        unsafe {
            let lib = (api.metallib_create)();
            let bytes = (api.object_metallib)(self.1, stage as i32, lib).then(|| lib_bytes(api, lib));
            (api.metallib_destroy)(lib);
            bytes
        }
    }
}

impl Drop for Obj {
    fn drop(&mut self) {
        // SAFETY: created by the converter, destroyed once.
        unsafe { (self.0.object_destroy)(self.1) }
    }
}

/// A metallib binary's bytes.
unsafe fn lib_bytes(api: &Api, lib: *mut Opaque) -> Vec<u8> {
    // SAFETY: a valid binary; the buffer is sized as the converter reports.
    unsafe {
        let mut bytes = vec![0u8; (api.metallib_size)(lib)];
        (api.metallib_bytes)(lib, bytes.as_mut_ptr());
        bytes
    }
}

/// A shader's reflection (`IRShaderReflection`), destroyed on drop.
struct Reflection(*mut Opaque, &'static Api);

/// What vertex shader reflection tells.
struct VertexInfo {
    needs_draw_params: bool,
    inputs: Vec<(String, u32)>,
    output_size: u32,
}

impl Reflection {
    unsafe fn of(api: &'static Api, obj: &Obj, stage: Stage) -> Option<Self> {
        // SAFETY: a fresh reflection object, owned by the result or destroyed.
        unsafe {
            let refl = Self((api.reflection_create)(), api);
            (api.object_reflection)(obj.1, stage as i32, refl.0).then_some(refl)
        }
    }

    unsafe fn vertex_info(&self, api: &Api) -> Option<VertexInfo> {
        // SAFETY: the converter fills and later frees the info's arrays.
        unsafe {
            let mut info: VsInfo = std::mem::zeroed();
            info.version = 1;
            if !(api.vertex_info)(self.0, 1, &mut info) {
                return None;
            }
            let mut inputs = Vec::new();
            if !info.vertex_inputs.is_null() {
                for input in std::slice::from_raw_parts(info.vertex_inputs, info.num_vertex_inputs) {
                    let name = CStr::from_ptr(input.name).to_string_lossy().to_lowercase();
                    inputs.push((name, u32::from(input.attribute_index)));
                }
            }
            let out = VertexInfo { needs_draw_params: info.needs_draw_params, inputs, output_size: info.vertex_output_size };
            (api.vertex_info_release)(&mut info);
            Some(out)
        }
    }
}

impl Drop for Reflection {
    fn drop(&mut self) {
        // SAFETY: created in `of`, destroyed once.
        unsafe { (self.1.reflection_destroy)(self.0) }
    }
}


/// What a [`Converted::metallib`] starts with when it's Metal source, not a metallib.
const SOURCE_MAGIC: &[u8; 8] = b"DOORSMSL";

/// Translates a DXBC (shader model 5) shader: Metal source in the place of a metallib.
fn translate_dxbc(
    dxbc: &[u8],
    entry: &str,
    stage: Stage,
    root_signature: Option<&ConverterRootSignature>,
    outputs: &Outputs,
) -> Result<Converted> {
    use crate::dxbc::{Kind, translate};
    let fail = |message: String| Error::Metal { what: "DXBC shader", message: format!("{entry} ({stage:?}): {message}") };
    let rs = root_signature.ok_or_else(|| fail("no root signature".into()))?;
    let t = translate(dxbc, entry, &rs.description, &rs.layout.offsets, rs.layout.static_samplers, &rs.filters(stage), outputs)
        .map_err(fail)?;
    let is = match t.kind {
        Kind::Vertex => Stage::Vertex,
        Kind::Pixel => Stage::Fragment,
        Kind::Compute => Stage::Compute,
        Kind::Geometry => Stage::Geometry,
        Kind::Hull => Stage::Hull,
        Kind::Domain => Stage::Domain,
    };
    if is != stage {
        return Err(fail(format!("it's a {is:?} shader")));
    }
    let mut metallib = SOURCE_MAGIC.to_vec();
    metallib.extend(t.source.as_bytes());
    Ok(Converted {
        metallib,
        entry: entry.to_owned(),
        stage,
        threadgroup: t.threadgroup,
        vertex_inputs: t.vertex_inputs,
        needs_draw_params: false,
        cached: None,
    })
}

pub(crate) fn compile_source(device: &ProtocolObject<dyn MTLDevice>, source: &[u8]) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>> {
    use objc2_metal::{MTLCompileOptions, MTLLanguageVersion, MTLMathMode};
    let source = NSString::from_str(&String::from_utf8_lossy(source));
    let options = MTLCompileOptions::new();
    options.setLanguageVersion(MTLLanguageVersion::Version3_2);
    // D3D lets a compiler reassociate, but not lose infinities and NaNs.
    options.setMathMode(MTLMathMode::Relaxed);
    options.setPreserveInvariance(true);
    device
        .newLibraryWithSource_options_error(&source, Some(&options))
        .map_err(|e| Error::Metal { what: "Metal source", message: e.localizedDescription().to_string() })
}

pub(crate) fn load_library(device: &ProtocolObject<dyn MTLDevice>, metallib: &[u8]) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>> {
    if let Some(source) = metallib.strip_prefix(SOURCE_MAGIC) {
        return compile_source(device, source);
    }
    // From memory: dispatch data copies the bytes once, no file round trip.
    let data = dispatch2::DispatchData::from_bytes(metallib);
    device.newLibraryWithData_error(&data).map_err(|e| Error::Metal { what: "metallib", message: e.localizedDescription().to_string() })
}

impl Device {
    /// A compute pipeline (`CreateComputePipelineState`) from a converted shader.
    pub fn converted_compute_pipeline(&self, shader: &Converted) -> Result<Pipeline> {
        let library = load_library(self.mtl(), &shader.metallib)?;
        let function =
            library.newFunctionWithName(&NSString::from_str(&shader.entry)).ok_or(Error::Create("shader function"))?;
        let state =
            self.mtl().newComputePipelineStateWithFunction_error(&function).map_err(|e| Error::Metal {
                what: "pipeline",
                message: e.localizedDescription().to_string(),
            })?;
        Ok(Pipeline::from_state(state, shader.threadgroup))
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::state::Storage;

    /// tests/shaders/scale.hlsl compiled by DXC (`-T cs_6_0`): `data[i] = data[i] * 3 + 1`, with
    /// the root signature `UAV(u0)`.
    const SCALE_DXIL: &[u8] = include_bytes!("../tests/shaders/scale.dxil");

    /// Converts every shader of a ray tracing library: `RAY_LIB`, `RAY_RS` and `RAY_LOCAL` name
    /// files of its DXIL and serialized root signatures.
    #[test]
    #[ignore = "needs a dumped library"]
    fn converts_a_ray_library() {
        use crate::dxil_library::{Kind, Library};
        let file = |name: &str| std::env::var_os(name).map(|p| std::fs::read(p).unwrap());
        let signature = |name: &str| file(name).map(|b| ConverterRootSignature::new(&crate::root_signature::RootSignature::parse(&b).unwrap()).unwrap());
        let (library, global, local) = (file("RAY_LIB").unwrap(), signature("RAY_RS"), signature("RAY_LOCAL"));
        let options = RayOptions { attribute_bytes: std::env::var("RAY_ATTR").map_or(8, |v| v.parse().unwrap()), flags: 0, recursion: 2, indirect: true, masks: None };
        for f in Library::parse(&library).unwrap().functions {
            let (stage, procedural) = match f.kind {
                Kind::RayGeneration => (Stage::RayGeneration, false),
                Kind::Miss => (Stage::Miss, false),
                Kind::Callable => (Stage::Callable, false),
                Kind::ClosestHit => (Stage::ClosestHit, std::env::var_os("RAY_BOXES").is_some()),
                Kind::AnyHit => (Stage::AnyHit, false),
                Kind::Intersection => (Stage::Intersection, true),
                Kind::Other => continue,
            };
            eprintln!("{} ...", f.name);
            let from = RayFunction { library: &library, entry: &f.name };
            match convert_ray(stage, from, None, procedural, global.as_ref(), local.as_ref(), &options) {
                Ok(c) => {
                    eprintln!("  {} bytes", c.metallib.len());
                    if let Some(to) = std::env::var_os("RAY_OUT") {
                        std::fs::write(std::path::Path::new(&to).join(format!("{}.metallib", f.name)), &c.metallib).unwrap();
                    }
                }
                Err(e) => eprintln!("  {e}"),
            }
        }
    }

    #[test]
    fn runs_a_converted_d3d12_compute_shader() {
        if !available() {
            eprintln!("skipping: Metal Shader Converter isn't installed");
            return;
        }
        let shader = convert(SCALE_DXIL, "main", Stage::Compute).unwrap();
        assert_eq!(shader.threadgroup, Some([64, 1, 1]));
        assert!(shader.metallib.starts_with(b"MTLB"), "a metallib");

        let dev = match Device::new() {
            Ok(d) => d,
            Err(Error::NoDevice | Error::NoMetal4) => return,
            Err(e) => panic!("{e}"),
        };
        let pipeline = dev.converted_compute_pipeline(&shader).unwrap();
        let n = 4096usize;
        let data = dev.buffer(n * 4, Storage::Shared).unwrap();
        // SAFETY: the GPU isn't using the buffers yet.
        let values = unsafe { data.map::<f32>() }.unwrap();
        for (i, v) in values.iter_mut().enumerate() {
            *v = i as f32;
        }
        // The root signature's one parameter, a root UAV: its address in the top-level buffer.
        let top_level = dev.buffer(64, Storage::Shared).unwrap();
        // SAFETY: as above.
        unsafe { top_level.map::<u64>() }.unwrap()[0] = data.gpu_address();

        let fence = dev.fence(0).unwrap();
        let mut list = dev.command_list().unwrap();
        list.set_pipeline(&pipeline);
        list.set_root_address(TOP_LEVEL_SLOT, top_level.gpu_address());
        list.dispatch([n, 1, 1], [64, 1, 1]);
        list.close();
        dev.execute(&[&list]);
        dev.signal(&fence, 1);
        assert!(fence.wait(1, Duration::from_secs(5)), "GPU didn't finish");
        assert!(values.iter().enumerate().all(|(i, &v)| v == i as f32 * 3.0 + 1.0), "wrong results: {:?}", &values[..4]);
    }

    /// tests/shaders/affine.hlsl (no embedded root signature) and the separately serialized
    /// root signature from affine_rs.hlsl.
    const AFFINE_DXIL: &[u8] = include_bytes!("../tests/shaders/affine.dxil");
    const AFFINE_RS: &[u8] = include_bytes!("../tests/shaders/affine.rs.bin");

    #[test]
    fn runs_a_shader_against_a_separate_root_signature() {
        use crate::resource::{DescriptorHeap, DescriptorKind};
        use crate::root_signature::RootSignature;
        if !available() {
            return;
        }
        let layout_only = ConverterRootSignature::new(&RootSignature::parse(AFFINE_RS).unwrap()).unwrap();
        // RootConstants(2), UAV, DescriptorTable, then the static samplers' table.
        assert_eq!(layout_only.layout.offsets, [0, 8, 16]);
        assert_eq!(layout_only.layout.static_samplers, Some(24));

        let dev = match Device::new() {
            Ok(d) => d,
            Err(Error::NoDevice | Error::NoMetal4) => return,
            Err(e) => panic!("{e}"),
        };
        let rs_object = dev.root_signature(AFFINE_RS).unwrap();
        let rs = &rs_object.converter;
        let shader = convert_with(AFFINE_DXIL, "main", Stage::Compute, Some(rs)).unwrap();
        let pipeline = dev.converted_compute_pipeline(&shader).unwrap();
        let n = 1024usize;
        let input = dev.buffer(n * 4, Storage::Shared).unwrap();
        let output = dev.buffer(n * 4, Storage::Shared).unwrap();
        // SAFETY: the GPU isn't using the buffers yet.
        for (i, v) in unsafe { input.map::<f32>() }.unwrap().iter_mut().enumerate() {
            *v = i as f32;
        }
        let views = DescriptorHeap::new(&dev, DescriptorKind::CbvSrvUav, 4).unwrap();
        views.set_buffer(0, input.gpu_address(), (n * 4) as u64);

        let fence = dev.fence(0).unwrap();
        let mut list = dev.command_list().unwrap();
        list.set_pipeline(&pipeline);
        list.set_compute_root_signature(&rs_object);
        list.set_root_argument_address(rs.layout.offsets[1], output.gpu_address());
        list.set_root_argument_address(rs.layout.offsets[2], views.gpu_address(0));
        list.set_root_constants(rs.layout.offsets[0], 0, &[2.5f32.to_bits(), (-1.0f32).to_bits()]);
        list.dispatch([n / 2, 1, 1], [64, 1, 1]);
        // Both dispatches write `output`: D3D12 needs a UAV barrier between them, or they race.
        list.uav_barrier();
        // New constants for the second dispatch must not reach the first.
        list.set_root_constants(rs.layout.offsets[0], 0, &[10f32.to_bits(), 0f32.to_bits()]);
        list.dispatch([n, 1, 1], [64, 1, 1]);
        list.close();
        dev.execute(&[&list]);
        dev.signal(&fence, 1);
        assert!(fence.wait(1, Duration::from_secs(5)), "GPU didn't finish");
        // SAFETY: the GPU is done.
        let out = unsafe { output.map::<f32>() }.unwrap();
        // The second dispatch ran after the first and covers everything.
        assert!(out.iter().enumerate().all(|(i, &v)| v == i as f32 * 10.0), "got {:?}", &out[..4]);

        list.reset();
        list.set_pipeline(&pipeline);
        list.set_compute_root_signature(&rs_object);
        list.set_root_argument_address(rs.layout.offsets[1], output.gpu_address());
        list.set_root_argument_address(rs.layout.offsets[2], views.gpu_address(0));
        list.set_root_constants(rs.layout.offsets[0], 0, &[2.5f32.to_bits(), (-1.0f32).to_bits()]);
        list.dispatch([n / 2, 1, 1], [64, 1, 1]);
        list.set_root_constants(rs.layout.offsets[0], 1, &[100f32.to_bits()]); // offset only
        list.close();
        dev.execute(&[&list]);
        dev.signal(&fence, 2);
        assert!(fence.wait(2, Duration::from_secs(5)));
        assert!(out[..n / 2].iter().enumerate().all(|(i, &v)| v == i as f32 * 2.5 - 1.0), "got {:?}", &out[..4]);
        assert_eq!(out[n / 2], (n / 2) as f32 * 10.0, "the second half is untouched");
    }

    /// Dispatch recording through this layer against a native Metal 4 app doing the same work
    /// (write the constants, bind them, dispatch). Run with
    /// `cargo test --release -p doors-d3d12 -- --ignored --nocapture perf`.
    #[test]
    #[ignore = "benchmark"]
    fn perf_dispatch_recording_overhead() {
        use objc2_metal::{MTL4ArgumentTable, MTL4ComputeCommandEncoder, MTLSize};
        use std::time::Instant;
        if !available() {
            return;
        }
        let Ok(dev) = Device::new() else { return };
        let rs_object = dev.root_signature(AFFINE_RS).unwrap();
        let rs = &rs_object.converter;
        let shader = convert_with(AFFINE_DXIL, "main", Stage::Compute, Some(rs)).unwrap();
        let pipeline = dev.converted_compute_pipeline(&shader).unwrap();
        let output = dev.buffer(64 * 4, Storage::Private).unwrap();
        let fence = dev.fence(0).unwrap();
        let mut value = 0;
        let mut run = |list: &mut crate::metal4::CommandList| {
            list.close();
            dev.execute(&[list]);
            value += 1;
            dev.signal(&fence, value);
            assert!(fence.wait(value, Duration::from_secs(10)));
        };
        let n = 20_000;
        let size = rs.layout.size as usize;
        let mut list = dev.command_list().unwrap();
        let mut best = [f64::MAX; 2];
        for _ in 0..5 {
            list.reset();
            list.set_pipeline(&pipeline);
            list.set_compute_root_signature(&rs_object);
            list.set_root_argument_address(rs.layout.offsets[1], output.gpu_address());
            let t = Instant::now();
            for i in 0..n {
                list.set_root_constants(rs.layout.offsets[0], 0, &[i as u32, 0]);
                list.dispatch([64, 1, 1], [64, 1, 1]);
            }
            best[0] = best[0].min(t.elapsed().as_secs_f64());
            run(&mut list);

            list.reset();
            list.set_pipeline(&pipeline);
            let ring = dev.buffer(n * 64, Storage::SharedWriteCombined).unwrap();
            // SAFETY: the GPU isn't reading it yet.
            let cpu = unsafe { ring.map::<u8>() }.unwrap();
            let table = list.table.clone();
            let enc = list.compute() as *const ProtocolObject<dyn MTL4ComputeCommandEncoder>;
            // SAFETY: the encoder lives in `list` until `run` ends it, after the loop.
            let enc = unsafe { &*enc };
            let mut args = vec![0u8; size];
            args[8..16].copy_from_slice(&output.gpu_address().to_le_bytes());
            let t = Instant::now();
            for i in 0..n {
                args[..4].copy_from_slice(&(i as u32).to_le_bytes());
                cpu[64 * i..64 * i + size].copy_from_slice(&args);
                // SAFETY: resident buffers; the same calls the layer makes.
                unsafe { table.setAddress_atIndex(ring.gpu_address() + 64 * i as u64, TOP_LEVEL_SLOT) };
                let one = MTLSize { width: 64, height: 1, depth: 1 };
                enc.dispatchThreads_threadsPerThreadgroup(one, one);
            }
            best[1] = best[1].min(t.elapsed().as_secs_f64());
            run(&mut list);
        }
        let per = |s: f64| s * 1e9 / n as f64;
        let (doors, raw) = (per(best[0]), per(best[1]));
        eprintln!("dispatch recording: doors {doors:.0} ns, raw Metal {raw:.0} ns, overhead {:.0} ns", doors - raw);
        assert!(doors < raw * 1.5 + 30.0, "translation costs too much per dispatch: {doors:.0} vs {raw:.0} ns");
    }

    /// `CreateComputePipelineState` / `CreateGraphicsPipelineState` cost: DXIL conversion plus
    /// Metal's compile. This is what causes first-use hitches in games, so it's watched here.
    #[test]
    #[ignore = "benchmark"]
    fn perf_pipeline_creation() {
        use std::time::Instant;
        if !available() {
            return;
        }
        let Ok(dev) = Device::new() else { return };
        let t = Instant::now();
        let _first = dev.command_list().unwrap();
        let first_list = t.elapsed();
        let t = Instant::now();
        let _second = dev.command_list().unwrap();
        let next_list = t.elapsed();
        eprintln!("command lists: first {first_list:?}, then {next_list:?} (internal shaders compile in the background)");
        let rs_object = dev.root_signature(AFFINE_RS).unwrap();
        let t = Instant::now();
        let shader = super::convert_options(AFFINE_DXIL, "main", Stage::Compute, Some(&rs_object.converter), &Outputs::default()).unwrap();
        let convert = t.elapsed();
        let _ = convert_with(AFFINE_DXIL, "main", Stage::Compute, Some(&rs_object.converter)).unwrap();
        let _turn = crate::shader_cache::TEST_TURN.lock().unwrap_or_else(|e| e.into_inner());
        crate::shader_cache::clear_memory();
        let t = Instant::now();
        let _ = convert_with(AFFINE_DXIL, "main", Stage::Compute, Some(&rs_object.converter)).unwrap();
        let disk = t.elapsed();
        let t = Instant::now();
        let _ = convert_with(AFFINE_DXIL, "main", Stage::Compute, Some(&rs_object.converter)).unwrap();
        let memory = t.elapsed();
        eprintln!("shader conversion: uncached {convert:?}, disk cache {disk:?}, memory cache {memory:?}");
        assert!(disk < convert && memory < disk, "the cache must be faster than converting");
        let t = Instant::now();
        let _pipeline = dev.converted_compute_pipeline(&shader).unwrap();
        let compile = t.elapsed();
        eprintln!("compute pipeline: DXIL conversion {convert:?}, Metal pipeline {compile:?}");
        assert!(convert + compile < Duration::from_millis(500), "pipeline creation is slow: {convert:?} + {compile:?}");
    }

    /// Typed buffer views: `Buffer<float4>` read and `RWBuffer<float>` written through a
    /// descriptor table, both starting partway into their buffers, on and off 16-byte boundaries.
    #[test]
    fn typed_buffer_views_read_and_write() {
        use crate::resource::{Descriptor, DescriptorHeap, DescriptorKind};
        if !available() {
            return;
        }
        let Ok(dev) = Device::new() else { return };
        let rs = dev.root_signature(include_bytes!("../tests/shaders/typed.rs.bin")).unwrap();
        let shader = convert_with(include_bytes!("../tests/shaders/typed.dxil"), "main", Stage::Compute, Some(&rs.converter)).unwrap();
        let pipeline = dev.converted_compute_pipeline(&shader).unwrap();
        let n = 64usize;
        // R32_FLOAT views on both sides: the shader's `v.x + v.w` is the element plus one.
        for (first_in, first_out) in [(4usize, 4usize), (3, 4), (4, 5), (1, 6), (2, 7)] {
            let input = dev.buffer((n + 8) * 4, Storage::Shared).unwrap();
            let output = dev.buffer((n + 12) * 4, Storage::Shared).unwrap();
            // SAFETY: the GPU isn't using them yet.
            unsafe {
                input.map::<f32>().unwrap().iter_mut().enumerate().for_each(|(i, v)| *v = i as f32);
                output.map::<f32>().unwrap().fill(-1.0);
            }
            let (srv, srv_skip) = dev.typed_buffer_view(&input, 41, first_in as u64 * 4, n as u64, false).unwrap();
            let (uav, uav_skip) = dev.typed_buffer_view(&output, 41, first_out as u64 * 4, n as u64, true).unwrap();
            let views = DescriptorHeap::new(&dev, DescriptorKind::CbvSrvUav, 2).unwrap();
            views.set(0, Descriptor::typed_buffer(input.gpu_address() + first_in as u64 * 4, &srv, srv_skip));
            views.set(1, Descriptor::typed_buffer(output.gpu_address() + first_out as u64 * 4, &uav, uav_skip));
            let mut list = dev.command_list().unwrap();
            list.set_pipeline(&pipeline);
            list.set_compute_root_signature(&rs);
            list.set_root_argument_address(rs.layout().offsets[0], views.gpu_address(0));
            list.dispatch_groups([1, 1, 1]);
            list.close();
            let fence = dev.fence(0).unwrap();
            dev.execute(&[&list]);
            dev.signal(&fence, 1);
            assert!(fence.wait(1, Duration::from_secs(5)), "GPU didn't finish");
            // SAFETY: the GPU is done.
            let out = unsafe { output.map::<f32>() }.unwrap();
            for (i, v) in out.iter().enumerate() {
                let want = if (first_out..first_out + n).contains(&i) { (i - first_out + first_in) as f32 + 1.0 } else { -1.0 };
                assert_eq!(*v, want, "element {i} of a view from {first_out}, read from {first_in}");
            }
        }
    }

    #[test]
    fn print_locations_for_an_unreal_like_signature() {
        use crate::root_signature::{DescriptorRange, ParameterKind, RootParameter, RootSignature, StaticSampler, View};
        if !available() {
            return;
        }
        let range = |view, count, base_register| DescriptorRange { view, count, base_register, space: 0, flags: 0, offset: u32::MAX };
        let p = |kind, visibility| RootParameter { kind, visibility };
        let rs = RootSignature {
            version: 2,
            parameters: vec![
                p(ParameterKind::Table(vec![range(View::Srv, 16, 0)]), 5),
                p(ParameterKind::Table(vec![range(View::Sampler, 16, 0)]), 5),
                p(ParameterKind::Descriptor { view: View::Cbv, register: 0, space: 0, flags: 0 }, 5),
                p(ParameterKind::Descriptor { view: View::Cbv, register: 1, space: 0, flags: 0 }, 5),
                p(ParameterKind::Table(vec![range(View::Uav, 8, 0)]), 0),
                p(ParameterKind::Constants { register: 2, space: 0, count: 4 }, 0),
            ],
            static_samplers: vec![StaticSampler { filter: 0x15, address: [1, 1, 1], mip_lod_bias: 0.0, max_anisotropy: 1, comparison: 0, border_color: 0, min_lod: 0.0, max_lod: 1000.0, register: 0, space: 1000, visibility: 0, flags: 0 }],
            flags: 0,
        };
        let api = api().unwrap();
        let c = ConverterRootSignature::new(&rs).unwrap();
        // SAFETY: a valid root signature.
        let locations = unsafe {
            let mut v = vec![std::mem::zeroed::<ir::ResourceLocation>(); (api.resource_count)(c.raw)];
            (api.resource_locations)(c.raw, v.as_mut_ptr());
            v
        };
        for l in &locations {
            eprintln!("type {} space {} slot {} offset {} size {}", l.resource_type, l.space, l.slot, l.top_level_offset, l.size);
        }
        eprintln!("layout {:?}", c.layout);
    }

    /// FidelityFX SPD (FSR 3 frame generation's pyramids) hands results between thread groups:
    /// each writes through a globallycoherent UAV and bumps an atomic counter, and the group
    /// that counts last reads them all. Those writes must be visible to it.
    #[test]
    fn globallycoherent_writes_reach_the_last_group() {
        use crate::resource::{DescriptorHeap, DescriptorKind, TextureDesc, flags};
        const COHERENT: &[u8] = include_bytes!("../tests/shaders/coherent.dxil");
        if !available() {
            return;
        }
        let dev = match Device::new() {
            Ok(d) => d,
            Err(Error::NoDevice | Error::NoMetal4) => return,
            Err(e) => panic!("{e}"),
        };
        let rs = dev.root_signature(COHERENT).unwrap();
        let shader = convert_with(COHERENT, "main", Stage::Compute, Some(&rs.converter)).unwrap();
        let pipeline = dev.converted_compute_pipeline(&shader).unwrap();
        let mid = dev.texture(&TextureDesc { flags: flags::ALLOW_UNORDERED_ACCESS, ..TextureDesc::tex2d(41, 32, 32) }, Storage::Private).unwrap();
        let views = DescriptorHeap::new(&dev, DescriptorKind::CbvSrvUav, 1).unwrap();
        views.set_texture(0, &mid, 0.0);
        let counter = dev.buffer(16, Storage::Shared).unwrap();
        let output = dev.buffer(16, Storage::Shared).unwrap();
        let want = (1024 * 1025 / 2) as f32;
        let mut wrong = Vec::new();
        for run in 0..20 {
            // SAFETY: the GPU isn't using them between runs.
            unsafe { counter.map::<u32>() }.unwrap().fill(0);
            unsafe { output.map::<f32>() }.unwrap().fill(-1.0);
            let fence = dev.fence(0).unwrap();
            let mut list = dev.command_list().unwrap();
            list.set_pipeline(&pipeline);
            list.set_compute_root_signature(&rs);
            list.set_root_argument_address(rs.layout().offsets[0], views.gpu_address(0));
            list.set_root_argument_address(rs.layout().offsets[1], counter.gpu_address());
            list.set_root_argument_address(rs.layout().offsets[2], output.gpu_address());
            list.dispatch_groups([1024, 1, 1]);
            list.close();
            dev.execute(&[&list]);
            dev.signal(&fence, 1);
            assert!(fence.wait(1, Duration::from_secs(5)), "GPU didn't finish");
            // SAFETY: the GPU is done.
            let got = unsafe { output.map::<f32>() }.unwrap()[0];
            if got != want {
                wrong.push((run, got));
            }
        }
        assert!(wrong.is_empty(), "the last group saw stale results (want {want}): {wrong:?}");
    }

    /// Typed UAV loads (FSR 3's frame generation reads and writes the same textures): a
    /// texture read and written through one UAV must read what it holds, in every format Doors
    /// reports typed UAV loads for. Every channel starts at 1.0 and should become 0.75.
    #[test]
    fn typed_uav_loads_read_back_each_format() {
        use crate::resource::{DescriptorHeap, DescriptorKind, TextureDesc, flags};
        use objc2_metal::{MTLOrigin, MTLRegion, MTLSize, MTLTexture};
        const UAVLOAD: &[u8] = include_bytes!("../tests/shaders/uavload.dxil");
        if !available() {
            return;
        }
        let dev = match Device::new() {
            Ok(d) => d,
            Err(Error::NoDevice | Error::NoMetal4) => return,
            Err(e) => panic!("{e}"),
        };
        let rs = dev.root_signature(UAVLOAD).unwrap();
        let shader = convert_with(UAVLOAD, "main", Stage::Compute, Some(&rs.converter)).unwrap();
        let pipeline = dev.converted_compute_pipeline(&shader).unwrap();
        // (DXGI format, one channel's bytes at 1.0, at 0.75, channels)
        let half = |v: u16| v.to_le_bytes().to_vec();
        let formats: Vec<(u32, &str, Vec<u8>, Vec<u8>, usize)> = vec![
            (2, "R32G32B32A32_FLOAT", 1.0f32.to_le_bytes().to_vec(), 0.75f32.to_le_bytes().to_vec(), 4),
            (10, "R16G16B16A16_FLOAT", half(0x3c00), half(0x3a00), 4),
            (11, "R16G16B16A16_UNORM", half(0xffff), half(49151), 4),
            (16, "R32G32_FLOAT", 1.0f32.to_le_bytes().to_vec(), 0.75f32.to_le_bytes().to_vec(), 2),
            (28, "R8G8B8A8_UNORM", vec![255], vec![191], 4),
            (34, "R16G16_FLOAT", half(0x3c00), half(0x3a00), 2),
            (35, "R16G16_UNORM", half(0xffff), half(49151), 2),
            (41, "R32_FLOAT", 1.0f32.to_le_bytes().to_vec(), 0.75f32.to_le_bytes().to_vec(), 1),
            (49, "R8G8_UNORM", vec![255], vec![191], 2),
            (54, "R16_FLOAT", half(0x3c00), half(0x3a00), 1),
            (56, "R16_UNORM", half(0xffff), half(49151), 1),
            (61, "R8_UNORM", vec![255], vec![191], 1),
        ];
        let mut wrong = Vec::new();
        for (dxgi, name, one, want, channels) in formats {
            let texel: Vec<u8> = one.repeat(channels);
            let bpp = texel.len();
            let tex = dev.texture(&TextureDesc { flags: flags::ALLOW_UNORDERED_ACCESS, ..TextureDesc::tex2d(dxgi, 4, 4) }, Storage::Shared).unwrap();
            let region = MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: MTLSize { width: 4, height: 4, depth: 1 } };
            let data = texel.repeat(16);
            // SAFETY: four rows of 4 * bpp bytes.
            unsafe { tex.metal().replaceRegion_mipmapLevel_withBytes_bytesPerRow(region, 0, std::ptr::NonNull::from(&data[..]).cast(), 4 * bpp) };
            let views = DescriptorHeap::new(&dev, DescriptorKind::CbvSrvUav, 1).unwrap();
            views.set_texture(0, &tex, 0.0);
            let fence = dev.fence(0).unwrap();
            let mut list = dev.command_list().unwrap();
            list.set_pipeline(&pipeline);
            list.set_compute_root_signature(&rs);
            list.set_root_argument_address(rs.layout().offsets[0], views.gpu_address(0));
            list.dispatch_groups([1, 1, 1]);
            list.close();
            dev.execute(&[&list]);
            dev.signal(&fence, 1);
            assert!(fence.wait(1, Duration::from_secs(5)), "GPU didn't finish");
            let mut out = vec![0u8; 16 * bpp];
            // SAFETY: as above, and the GPU is done.
            unsafe { tex.metal().getBytes_bytesPerRow_fromRegion_mipmapLevel(std::ptr::NonNull::from(&mut out[..]).cast(), 4 * bpp, region, 0) };
            if out[..bpp] != want.repeat(channels)[..] {
                wrong.push(format!("{name}: {:?}", &out[..bpp]));
            }
        }
        assert!(wrong.is_empty(), "typed UAV loads read the wrong values: {wrong:?}");
    }

    const SAMPLE_DXIL: &[u8] = include_bytes!("../tests/shaders/sample.dxil");
    const SAMPLE_RS: &[u8] = include_bytes!("../tests/shaders/sample.rs.bin");

    #[test]
    fn static_samplers_come_from_the_root_signature() {
        use crate::resource::{DescriptorHeap, DescriptorKind, TextureDesc};
        use objc2_metal::{MTLOrigin, MTLRegion, MTLSize, MTLTexture};
        if !available() {
            return;
        }
        let dev = match Device::new() {
            Ok(d) => d,
            Err(Error::NoDevice | Error::NoMetal4) => return,
            Err(e) => panic!("{e}"),
        };
        let rs = dev.root_signature(SAMPLE_RS).unwrap();
        let shader = convert_with(SAMPLE_DXIL, "main", Stage::Compute, Some(&rs.converter)).unwrap();
        let pipeline = dev.converted_compute_pipeline(&shader).unwrap();

        let texture = dev.texture(&TextureDesc::tex2d(28, 2, 2), Storage::Shared).unwrap();
        let pixels: [u8; 16] = [255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255];
        let region = MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: MTLSize { width: 2, height: 2, depth: 1 } };
        // SAFETY: two rows of 8 bytes.
        unsafe {
            texture.metal().replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                region,
                0,
                std::ptr::NonNull::from(&pixels).cast(),
                8,
            )
        };
        let views = DescriptorHeap::new(&dev, DescriptorKind::CbvSrvUav, 1).unwrap();
        views.set_texture(0, &texture, 0.0);
        let output = dev.buffer(64, Storage::Shared).unwrap();

        let fence = dev.fence(0).unwrap();
        let mut list = dev.command_list().unwrap();
        list.set_pipeline(&pipeline);
        list.set_compute_root_signature(&rs);
        list.set_root_argument_address(rs.layout().offsets[0], output.gpu_address());
        list.set_root_argument_address(rs.layout().offsets[1], views.gpu_address(0));
        list.dispatch([1, 1, 1], [1, 1, 1]);
        list.close();
        dev.execute(&[&list]);
        dev.signal(&fence, 1);
        assert!(fence.wait(1, Duration::from_secs(5)), "GPU didn't finish");
        // SAFETY: the GPU is done.
        let got = unsafe { output.map::<[f32; 4]>() }.unwrap();
        for (c, want) in got[0].iter().zip([0.5, 0.5, 0.5, 1.0]) {
            assert!((c - want).abs() < 0.01, "bilinear centre {:?}", got[0]);
        }
        assert_eq!(got[1], [1.0, 0.0, 0.0, 1.0], "texel (0,0)");
    }

    #[test]
    fn shaders_that_write_are_told_apart() {
        assert!(writes_memory(include_bytes!("../tests/shaders/sm5.dxbc")));
        assert!(writes_memory(include_bytes!("../tests/shaders/sm5.dxil")));
        let ends: &[&[u32]] = &[&TEMPS, &[62]];
        assert!(!writes_memory(&assemble(ends)));
        assert!(writes_memory(&assemble(&[&[158, 0x11_e000, 0, 4], &[62]])));
        assert!(writes_memory(b"not a shader"), "in doubt");
    }

    #[test]
    fn bad_dxil_is_an_error() {
        if !available() {
            return;
        }
        assert!(convert(b"not dxil", "main", Stage::Compute).is_err());
    }

    /// DXBC translated here and DXIL converted by Apple compute the same numbers (the gallery's
    /// "shader model 5" scene runs both; this only builds them, so a Metal compile error shows).
    #[test]
    fn dxbc_builds_into_a_pipeline() {
        if !available() {
            return;
        }
        let Ok(dev) = Device::new() else { return };
        let rs = dev.root_signature(include_bytes!("../tests/shaders/sm5.rs.bin")).unwrap();
        let shader = convert_with(include_bytes!("../tests/shaders/sm5.dxbc"), "doors_cs", Stage::Compute, Some(&rs.converter)).unwrap();
        assert_eq!(shader.threadgroup, Some([8, 8, 1]));
        dev.converted_compute_pipeline(&shader).unwrap();
        let wrong = convert_with(include_bytes!("../tests/shaders/sm5.dxbc"), "doors_vs", Stage::Vertex, Some(&rs.converter));
        assert!(wrong.is_err(), "a compute shader as a vertex shader");
    }

    /// A compute shader of these instructions (each without its length), as DXBC.
    fn assemble(code: &[&[u32]]) -> Vec<u8> {
        let mut tokens = vec![5 << 16 | 0x50, 0];
        for inst in code {
            tokens.push(inst[0] | (inst.len() as u32) << 24);
            tokens.extend(&inst[1..]);
        }
        tokens[1] = tokens.len() as u32;
        let mut words = vec![0x4342_5844, 0, 0, 0, 0, 1, 0, 1, 36, u32::from_le_bytes(*b"SHEX"), tokens.len() as u32 * 4];
        words.extend(tokens);
        words[6] = words.len() as u32 * 4;
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// Runs `code` with a table of `views`, first UAVs, then one SRV.
    fn run_assembled(dev: &Device, code: &[&[u32]], uavs: u32, views: &[crate::resource::Descriptor]) {
        use crate::resource::{DescriptorHeap, DescriptorKind};
        use crate::root_signature::{DescriptorRange, ParameterKind, RootParameter, RootSignature, View};
        let range = |view, count, offset| DescriptorRange { view, count, base_register: 0, space: 0, flags: 0, offset };
        let kind = ParameterKind::Table(vec![range(View::Uav, uavs, 0), range(View::Srv, 1, uavs)]);
        let blob = RootSignature { version: 1, parameters: vec![RootParameter { kind, visibility: 0 }], static_samplers: Vec::new(), flags: 0 }.serialize_container();
        let rs = dev.root_signature(&blob).unwrap();
        let shader = convert_with(&assemble(code), "doors_cs", Stage::Compute, Some(&rs.converter)).unwrap();
        let pipeline = dev.converted_compute_pipeline(&shader).unwrap();
        let heap = DescriptorHeap::new(dev, DescriptorKind::CbvSrvUav, views.len()).unwrap();
        views.iter().enumerate().for_each(|(i, v)| heap.set(i, *v));
        let fence = dev.fence(0).unwrap();
        let mut list = dev.command_list().unwrap();
        list.set_pipeline(&pipeline);
        list.set_compute_root_signature(&rs);
        list.set_root_argument_address(rs.layout().offsets[0], heap.gpu_address(0));
        let group = shader.threadgroup.unwrap().map(|n| n as usize);
        list.dispatch(group, group);
        list.close();
        dev.execute(&[&list]);
        dev.signal(&fence, 1);
        assert!(fence.wait(1, Duration::from_secs(5)), "GPU didn't finish");
    }

    const STORE: u32 = 168;
    const TEMPS: [u32; 2] = [104, 1];

    /// `imm_atomic_alloc` and `imm_atomic_consume`: 64 threads each move a value from one buffer's
    /// end to the other's.
    #[test]
    fn dxbc_appends_and_consumes() {
        use crate::resource::Descriptor;
        let (true, Ok(dev)) = (available(), Device::new()) else { return };
        let code: [&[u32]; 8] = [
            &[158, 0x11_e000, 0, 4], // dcl_uav_structured u0, 4
            &[158, 0x11_e000, 1, 4],
            &TEMPS,
            &[155, 64, 1, 1],                          // dcl_thread_group
            &[178, 0x10_0012, 0, 0x11_e000, 0],        // imm_atomic_alloc r0.x, u0
            &[179, 0x10_0022, 0, 0x11_e000, 1],        // imm_atomic_consume r0.y, u1
            &[STORE, 0x11_e012, 0, 0x10_000a, 0, 0x4001, 0, 0x10_001a, 0], // u0[r0.x] = r0.y
            &[62],
        ];
        let data = [(); 2].map(|()| dev.buffer(512, Storage::Shared).unwrap());
        let counters = dev.buffer(512, Storage::Shared).unwrap();
        // SAFETY: shared memory the GPU isn't using yet.
        let words = |b: &crate::metal4::Buffer| unsafe { b.map::<u32>() }.unwrap().as_mut_ptr();
        // SAFETY: as above, inside the buffers.
        unsafe {
            for i in 0..128 {
                words(&data[0]).add(i).write(u32::MAX);
                words(&counters).add(i).write(0);
            }
            words(&counters).add(1).write(3); // four bytes in: not where a texture buffer may start
            words(&counters).add(64).write(64);
        }
        let views = [(0, 4), (1, 256)].map(|(i, at): (usize, u64)| {
            let (view, skip) = dev.typed_buffer_view(&counters, 42, at, 1, true).unwrap();
            // The heap names the view, so it has to live on.
            let view = Box::leak(Box::new(view));
            Descriptor::counted_buffer(data[i].gpu_address(), 512, view, skip)
        });
        run_assembled(&dev, &code, 2, &views);
        // SAFETY: the GPU is done.
        let (counts, moved) = unsafe { (counters.map::<u32>().unwrap(), data[0].map::<u32>().unwrap()) };
        assert_eq!((counts[1], counts[64]), (67, 0), "the counters");
        let mut got = moved[3..67].to_vec();
        got.sort_unstable();
        assert_eq!(got, (0..64).collect::<Vec<u32>>(), "each index consumed once and appended once");
        assert_eq!((moved[2], moved[67]), (u32::MAX, u32::MAX), "nothing outside them");
    }

    /// `sample_pos` of a texture.
    #[test]
    fn dxbc_knows_sample_positions() {
        use crate::resource::{Descriptor, TextureDesc, flags};
        let (true, Ok(dev)) = (available(), Device::new()) else { return };
        let output = dev.buffer(64, Storage::Shared).unwrap();
        let desc = TextureDesc { sample_count: 4, flags: flags::ALLOW_RENDER_TARGET, ..TextureDesc::tex2d(28, 8, 8) };
        let texture = dev.texture(&desc, Storage::Private).unwrap();
        let mut code: Vec<Vec<u32>> = vec![vec![158, 0x11_e000, 0, 8], vec![88 | 4 << 11, 0x10_7000, 0, 0x5555], TEMPS.to_vec(), vec![155, 1, 1, 1]];
        for i in 0..4 {
            code.push(vec![110, 0x10_0032, 0, 0x10_7e46, 0, 0x4001, i]); // sample_pos r0.xy, t0, l(i)
            code.push(vec![STORE, 0x11_e032, 0, 0x4001, i, 0x4001, 0, 0x10_0e46, 0]);
        }
        code.push(vec![62]);
        let code: Vec<&[u32]> = code.iter().map(Vec::as_slice).collect();
        run_assembled(&dev, &code, 1, &[Descriptor::buffer(output.gpu_address(), 64), Descriptor::texture(&texture, 0.0)]);
        // SAFETY: the GPU is done.
        let got = unsafe { output.map::<[f32; 2]>() }.unwrap();
        for (i, (x, y)) in crate::dxil_samples::PATTERNS[2].iter().enumerate() {
            assert_eq!(got[i], [*x as f32 / 16.0, *y as f32 / 16.0], "sample {i}");
        }
    }

    /// Every DXBC shader in `DOORS_DXBC_DIR` (vkd3d's dump: `.dxbc` shaders and `.rs` root
    /// signatures), translated against the first root signature that binds it and compiled.
    #[test]
    #[ignore = "needs DOORS_DXBC_DIR"]
    fn translates_a_dump() {
        let dir = std::env::var("DOORS_DXBC_DIR").expect("DOORS_DXBC_DIR");
        let out = std::env::var_os("DOORS_DXBC_OUT").map(PathBuf::from);
        let device = Device::new().unwrap();
        let mut files: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap().filter_map(|e| Some(e.ok()?.path())).collect();
        files.sort();
        let of = |ext: &str| files.iter().filter(|f| f.extension().is_some_and(|e| e == ext)).cloned().collect::<Vec<_>>();
        let signatures: Vec<ConverterRootSignature> = of("rs")
            .iter()
            .filter_map(|f| crate::root_signature::RootSignature::parse(&std::fs::read(f).ok()?).ok())
            .filter_map(|rs| ConverterRootSignature::new(&rs).ok())
            .collect();
        println!("{} root signatures", signatures.len());
        let mut seen = std::collections::HashSet::new();
        let (mut ok, mut bad) = (0, 0);
        for f in of("dxbc") {
            let bytes = std::fs::read(&f).unwrap();
            if !crate::dxbc::is_dxbc(&bytes) || !seen.insert(bytes.clone()) {
                continue;
            }
            let name = f.file_stem().unwrap().to_string_lossy().into_owned();
            let stages = [Stage::Vertex, Stage::Fragment, Stage::Compute];
            let mut reasons = std::collections::BTreeSet::new();
            let done = signatures.iter().find_map(|rs| {
                stages.iter().find_map(|&s| translate_dxbc(&bytes, "doors_main", s, Some(rs), &Outputs::default()).map_err(|e| reasons.insert(e.to_string())).ok())
            });
            let Some(c) = done else {
                bad += 1;
                println!("{name}: not translated: {:?}", reasons.iter().filter(|r| !r.contains("it's a")).take(4).collect::<Vec<_>>());
                continue;
            };
            if let Some(out) = &out {
                std::fs::write(out.join(format!("{name}.metal")), &c.metallib[8..]).unwrap();
            }
            let built = load_library(device.mtl(), &c.metallib).and_then(|_| match c.stage {
                Stage::Compute => device.converted_compute_pipeline(&c).map(|_| ()),
                _ => Ok(()),
            });
            match built {
                Ok(()) => ok += 1,
                Err(e) => {
                    bad += 1;
                    println!("{name}: {}", e.to_string().lines().take(12).collect::<Vec<_>>().join("\n  "));
                }
            }
        }
        println!("{ok} ok, {bad} bad");
        assert_eq!(bad, 0);
    }
}
