//! The translation core of Doors' own Direct3D 12 implementation, built directly on Metal 4.
//!
//! D3D12 and Metal 4 share a model: explicit command allocators, explicit residency, GPU
//! addresses for root descriptors, bindless resource tables, and timeline fences. So the hot path
//! here is mostly a renaming, with no per-draw state tracking or hazard analysis on the CPU. See
//! `docs/d3d12-metal4.md` for the full mapping and what is still to do.
//!
//! - [`format`]: `DXGI_FORMAT` to `MTLPixelFormat`.
//! - [`log`]: `DOORS_D3D12_LOG` diagnostics: what a game uses that isn't handled yet.
//! - [`state`]: D3D12 pipeline-state enums to Metal's, and heap types to storage modes.
//! - [`root_signature`]: serialized root signatures (`CreateRootSignature` blobs).
//! - [`metal4`] (macOS): the device, queue, residency, fences and command recording.
//! - [`resource`] (macOS): textures, heaps and placed resources, samplers and descriptor heaps.
//! - [`shader`] (macOS): DXIL to Metal through Apple's Metal Shader Converter.
//! - [`shader_cache`] (macOS): converted shaders kept in memory and on disk.
//! - [`barrier`] (macOS): `ResourceBarrier` as Metal 4 stage barriers.
//! - [`clear`] (macOS): clears limited to rectangles, drawn with Doors' own pipelines.
//! - [`copy`] (macOS): buffer and texture copies with D3D12 placed footprints.
//! - [`graphics`] (macOS): graphics pipelines, render passes, vertex buffers and draws.
//! - [`tiled`] (macOS): reserved resources, tile mappings and `CopyTiles`.
//! - [`resolve`] (macOS): `ResolveSubresourceRegion`, and values written straight to buffers.
//! - [`acceleration`] (macOS): raytracing acceleration structures.
//! - [`rays`] (macOS): ray tracing pipelines and `DispatchRays`.
//! - [`indirect`] (macOS): `ExecuteIndirect` and command signatures.

#[cfg(target_os = "macos")]
pub mod acceleration;
#[cfg(target_os = "macos")]
pub mod barrier;
#[cfg(target_os = "macos")]
pub mod breadcrumbs;
#[cfg(target_os = "macos")]
pub mod clear;
mod conservative;
#[cfg(target_os = "macos")]
pub(crate) mod watchdog;
#[cfg(target_os = "macos")]
pub(crate) mod probe;
#[cfg(target_os = "macos")]
pub mod copy;
pub mod dxbc;
mod dxil_edit;
pub mod logic;
mod dxil_handles;
pub mod dxil_library;
pub mod dxil_filter;
pub mod dxil_patch;
mod dxbc_mesh;
mod air_edit;
pub mod dxil_corners;
mod dxil_isoline;
pub mod dxil_primitive;
pub mod dxil_samples;
pub mod dxil_views;
mod dxil_status;
mod dxil_stream;
pub mod format;
#[macro_use]
pub mod log;
pub mod later;
pub mod pass_stats;
#[cfg(target_os = "macos")]
pub mod graphics;
#[cfg(target_os = "macos")]
mod spare;
#[cfg(target_os = "macos")]
pub mod indirect;
pub mod root_signature;
pub mod state;

#[cfg(target_os = "macos")]
pub mod metal4;
#[cfg(target_os = "macos")]
pub mod resource;
#[cfg(target_os = "macos")]
pub mod present;
#[cfg(target_os = "macos")]
pub mod query;
#[cfg(target_os = "macos")]
pub mod rays;
#[cfg(target_os = "macos")]
pub mod resolve;
#[cfg(target_os = "macos")]
pub mod tiled;
pub mod targets;
#[cfg(target_os = "macos")]
pub mod shader;
pub mod stream_out;
#[cfg(target_os = "macos")]
pub mod shader_cache;

/// D3D12 objects are used from any thread: devices, resources, heaps and pipelines are shared,
/// and command lists move between threads. Checked here so a change can't quietly break it.
#[cfg(target_os = "macos")]
const _: () = {
    const fn shared<T: Send + Sync>() {}
    const fn movable<T: Send>() {}
    shared::<metal4::Device>();
    shared::<metal4::Queue>();
    shared::<metal4::Buffer>();
    shared::<metal4::Fence>();
    shared::<metal4::Pipeline>();
    shared::<resource::Texture>();
    shared::<resource::Heap>();
    shared::<resource::DescriptorHeap>();
    shared::<resource::Sampler>();
    shared::<graphics::GraphicsPipeline>();
    shared::<rays::RayPipeline>();
    shared::<shader::RootSignatureObject>();
    shared::<indirect::CommandSignature>();
    movable::<metal4::CommandList>();
};
