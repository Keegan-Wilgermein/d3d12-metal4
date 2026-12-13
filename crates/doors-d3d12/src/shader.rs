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
    /// Geometry shaders, run as the mesh stage of an emulated geometry pipeline
    /// ([`convert_geometry`]).
    Geometry = 7,
    Compute = 8,
}

#[repr(C)]
struct CsInfo {
    version: i32,
    tg_size: [u32; 3],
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
}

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
        use crate::root_signature::{ParameterKind, View};
        let api = api()?;
        let range_type = |v: View| match v {
            View::Srv => 0,
            View::Uav => 1,
            View::Cbv => 2,
            View::Sampler => 3,
        };
        // The converter reads pointers into these vectors; they live until it returns.
        let tables: Vec<Vec<ir::DescriptorRange1>> = rs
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
        let parameters: Vec<ir::Parameter1> = rs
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
        let expected = rs.parameters.len() + usize::from(!rs.static_samplers.is_empty());
        if entries.len() != expected {
            drop(ConverterRootSignature {
                raw,
                layout: RootLayout { offsets: Vec::new(), static_samplers: None, size: 0 },
                description: rs.clone(),
                key: [0; 32],
            });
            return Err(Error::Metal {
                what: "root signature",
                message: format!("{} layout entries for {} parameters", entries.len(), rs.parameters.len()),
            });
        }
        let layout = RootLayout {
            offsets: entries[..rs.parameters.len()].iter().map(|l| l.top_level_offset).collect(),
            static_samplers: entries.get(rs.parameters.len()).map(|l| l.top_level_offset),
            size: entries.iter().map(|l| l.top_level_offset + l.size as u32).max().unwrap_or(0),
        };
        Ok(Self { raw, layout, description: rs.clone(), key: crate::shader_cache::root_signature_key(rs) })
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
                };
                heap.set_sampler(i, &self.sampler(&desc)?);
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
    /// Compute shaders: `[numthreads]`.
    pub threadgroup: Option<[u32; 3]>,
    /// Vertex shaders: each input's semantic (lowercase name and index, e.g. `position0`) and
    /// the vertex attribute it reads, for building a vertex descriptor from an input layout.
    pub vertex_inputs: Vec<(String, u32)>,
    /// Vertex shaders that read SV_VertexID / SV_InstanceID need draw parameters bound.
    pub needs_draw_params: bool,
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
    convert_with_options(dxil, entry, stage, root_signature, false)
}

/// [`convert_with`] for a pixel shader whose second output feeds dual-source blending
/// (`dual_source`: the pipeline blends with SRC1 factors).
pub fn convert_with_options(
    dxil: &[u8],
    entry: &str,
    stage: Stage,
    root_signature: Option<&ConverterRootSignature>,
    dual_source: bool,
) -> Result<Converted> {
    if crate::dxbc::is_dxbc(dxil) {
        // Not cached: translating takes less time than reading a cache entry.
        return translate_dxbc(dxil, entry, stage, root_signature, dual_source).inspect_err(|e| unsupported!("{e}"));
    }
    let keyed = if dual_source { format!("{entry}\0dual-source") } else { entry.to_owned() };
    let key = crate::shader_cache::key(dxil, &keyed, stage, root_signature.map(|rs| &rs.key));
    if let Some(hit) = crate::shader_cache::get(&key) {
        trace!("shader cache hit: {entry} ({stage:?})");
        return Ok(hit);
    }
    let converted = convert_options(dxil, entry, stage, root_signature, dual_source)?;
    crate::shader_cache::put(&key, &converted);
    Ok(converted)
}

/// [`convert_with_options`] without the cache.
fn convert_options(
    dxil: &[u8],
    entry: &str,
    stage: Stage,
    root_signature: Option<&ConverterRootSignature>,
    dual_source: bool,
) -> Result<Converted> {
    let api = api()?;
    let compiler = Compiler::new(api, root_signature, false)?;
    if dual_source {
        // SAFETY: a configured compiler before its compile (the setting lasts one compile).
        // `IRDualSourceBlendingConfigurationForceEnabled`.
        unsafe { (api.set_dual_source_blending)(compiler.raw, 1) };
    }
    // SAFETY: the converter's documented call sequence; `Obj` and `Compiler` destroy what they
    // hold, and `dxil` outlives the input object made without copying it.
    unsafe {
        let (_input, output) = compiler.compile(dxil, entry, stage)?;
        let metallib = output.metallib(stage).ok_or_else(|| compiler.fail(entry, stage, format!("no {stage:?} stage")))?;
        let mut threadgroup = None;
        let mut vertex_inputs = Vec::new();
        let mut needs_draw_params = false;
        let refl = Reflection::of(api, &output, stage);
        if let Some(refl) = &refl {
            match stage {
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
                Stage::Fragment | Stage::Geometry | Stage::Hull | Stage::Domain => {}
            }
        }
        Ok(Converted { metallib, entry: entry.to_owned(), stage, threadgroup, vertex_inputs, needs_draw_params })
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
        };
        Ok((vertex, stage_in, info.output_size))
    }
}


/// Converts a vertex and geometry shader pair, with the pipeline's input layout, for an
/// emulated geometry pipeline.
pub fn convert_geometry(
    vs: &[u8],
    gs: &[u8],
    input_layout: &[crate::graphics::InputElement],
    root_signature: Option<&ConverterRootSignature>,
) -> Result<GeometryShaders> {
    let api = api()?;
    let compiler = Compiler::new(api, root_signature, true)?;
    let gs_entry = "doors_gs";
    // SAFETY: as in `convert_options`.
    unsafe {
        let (vertex, stage_in, output_size) = emulated_vertex(api, &compiler, vs, input_layout)?;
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
        let converted = |metallib, entry: &str, stage| Converted {
            metallib,
            entry: entry.to_owned(),
            stage,
            threadgroup: None,
            vertex_inputs: Vec::new(),
            needs_draw_params: false,
        };
        trace!(
            "geometry pipeline shaders: {output_size} vertex output bytes, {max_input_primitives} primitives per mesh threadgroup, input primitive {input_primitive}"
        );
        Ok(GeometryShaders {
            vertex,
            stage_in,
            geometry: converted(geometry_lib, gs_entry, Stage::Geometry),
            vertex_output_size: output_size,
            max_input_primitives,
            input_primitive,
            instances: instances.max(1),
        })
    }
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
}

/// Converts a vertex, hull and domain shader set, with the pipeline's input layout, for an
/// emulated tessellation pipeline (no geometry shader: the domain shader's output goes through
/// the converter's pass-through mesh function).
pub fn convert_tessellation(
    vs: &[u8],
    hs: &[u8],
    ds: &[u8],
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
        })
    }
}

/// A converter compiler, destroyed on drop.
struct Compiler {
    api: &'static Api,
    raw: *mut Opaque,
}

impl Compiler {
    fn new(api: &'static Api, root_signature: Option<&ConverterRootSignature>, emulation: bool) -> Result<Self> {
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
            Ok(Self { api, raw })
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
        let patched = crate::dxil_patch::patch(dxil);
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
                let message = if error.is_null() {
                    "unknown error".to_owned()
                } else {
                    let code = (api.error_code)(error);
                    let payload = (api.error_payload)(error).cast::<c_char>();
                    let text =
                        if payload.is_null() { String::new() } else { CStr::from_ptr(payload).to_string_lossy().into_owned() };
                    (api.error_destroy)(error);
                    format!("error {code} {text}").trim().to_owned()
                };
                return Err(self.fail(entry, stage, message));
            }
            Ok((input, Obj(api, output)))
        }
    }
}

impl Drop for Compiler {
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
    dual_source: bool,
) -> Result<Converted> {
    use crate::dxbc::{Kind, translate};
    let fail = |message: String| Error::Metal { what: "DXBC shader", message: format!("{entry} ({stage:?}): {message}") };
    let rs = root_signature.ok_or_else(|| fail("no root signature".into()))?;
    let t = translate(dxbc, entry, &rs.description, &rs.layout.offsets, rs.layout.static_samplers, dual_source)
        .map_err(fail)?;
    let is = match t.kind {
        Kind::Vertex => Stage::Vertex,
        Kind::Pixel => Stage::Fragment,
        Kind::Compute => Stage::Compute,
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
        let shader = super::convert_options(AFFINE_DXIL, "main", Stage::Compute, Some(&rs_object.converter), false).unwrap();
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
            static_samplers: vec![StaticSampler { filter: 0x15, address: [1, 1, 1], mip_lod_bias: 0.0, max_anisotropy: 1, comparison: 0, border_color: 0, min_lod: 0.0, max_lod: 1000.0, register: 0, space: 1000, visibility: 0 }],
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
                stages.iter().find_map(|&s| translate_dxbc(&bytes, "doors_main", s, Some(rs), false).map_err(|e| reasons.insert(e.to_string())).ok())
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
