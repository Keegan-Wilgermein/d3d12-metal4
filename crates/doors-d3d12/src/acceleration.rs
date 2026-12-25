//! Raytracing acceleration structures: prebuild sizes, builds, updates, copies and compaction.
//!
//! In D3D12 an acceleration structure is bytes at a GPU address in a buffer the app made for it.
//! In Metal it's an object. The object is placed in the memory the app gave: buffers for
//! acceleration structures lie in Metal heaps ([`Device::acceleration_buffer`]), and heaps can
//! hold both. What the app's address holds, in order:
//!
//! - a 64-byte header the converter's shaders read (`IRRaytracingAccelerationStructureGPUHeader`):
//!   Metal's ID for the object, and where the next part is;
//! - for a top level, each instance's `InstanceContributionToHitGroupIndex`;
//! - the Metal object, at the next 16 KB of the heap (Metal's alignment for them).
//!
//! The GPU writes the header, so work that runs later finds whichever structure was built there
//! last, as in D3D12. The CPU's record of what's where ([`Structures`]) names the objects for
//! later builds and copies.
//!
//! `D3D12_RAYTRACING_INSTANCE_DESC` holds the address of a bottom level. A kernel turns each into
//! Metal's descriptor by reading the ID in that address's header, into the end of the app's
//! scratch buffer.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSString};
use objc2_metal::*;

use crate::metal4::{Allocation, Buffer, CommandList, Device, Error, Pipeline, Resident, Result};
use crate::state::Storage;
use crate::{invalid, trace, unsupported};

/// Metal's alignment for acceleration structures in heaps.
const OBJECT_ALIGN: u64 = 16384;
/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT`.
const ALIGN: u64 = 256;
const HEADER: u64 = 64;
/// `MTLIndirectAccelerationStructureInstanceDescriptor`'s size.
const INSTANCE: u64 = 72;

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS`.
pub mod flags {
    pub const ALLOW_UPDATE: u32 = 0x1;
    pub const ALLOW_COMPACTION: u32 = 0x2;
    pub const PREFER_FAST_TRACE: u32 = 0x4;
    pub const PREFER_FAST_BUILD: u32 = 0x8;
    pub const MINIMIZE_MEMORY: u32 = 0x10;
    pub const PERFORM_UPDATE: u32 = 0x20;
}

/// Set once an app asks about acceleration structures: barriers then cover their builds too.
static IN_USE: AtomicBool = AtomicBool::new(false);

/// The build stage, for barriers, once an app traces rays.
pub(crate) fn build_stage() -> MTLStages {
    if IN_USE.load(Ordering::Relaxed) { MTLStages::AccelerationStructure } else { MTLStages::empty() }
}

/// `D3D12_RAYTRACING_GEOMETRY_DESC`.
#[derive(Debug, Clone, Copy)]
pub struct Geometry {
    /// `D3D12_RAYTRACING_GEOMETRY_FLAGS`: 1 opaque, 2 no duplicate any-hit invocations.
    pub flags: u32,
    pub shape: Shape,
}

#[derive(Debug, Clone, Copy)]
pub enum Shape {
    Triangles {
        /// A 3x4 row-major matrix's address, or 0.
        transform: u64,
        /// `DXGI_FORMAT`s; no index format means no indices.
        index_format: u32,
        vertex_format: u32,
        index_count: u32,
        vertex_count: u32,
        indices: u64,
        vertices: u64,
        stride: u64,
    },
    Boxes { count: u64, address: u64, stride: u64 },
}

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS`.
#[derive(Debug, Clone)]
pub enum Inputs {
    /// A top level: instance descs at `address`, or pointers to them.
    Instances { count: u32, address: u64, pointers: bool },
    /// A bottom level.
    Geometry(Vec<Geometry>),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Prebuild {
    pub result: u64,
    pub scratch: u64,
    pub update_scratch: u64,
}

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_TYPE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Postbuild {
    CompactedSize,
    CurrentSize,
    /// Tools' data: always zero bytes of it.
    None,
}

/// A Metal acceleration structure, let go once the GPU can't be using it.
struct Object {
    metal: Retained<ProtocolObject<dyn MTLAccelerationStructure>>,
    _resident: Arc<Resident>,
}

#[derive(Clone)]
struct Structure {
    object: Arc<Object>,
    /// Where the object is in its heap; none for one with memory of its own.
    offset: Option<u64>,
    /// Bytes of the app's memory it takes.
    len: u64,
    instances: u32,
}

/// A buffer made to hold acceleration structures.
struct Region {
    len: u64,
    heap: Option<(Retained<ProtocolObject<dyn MTLHeap>>, u64)>,
    structures: BTreeMap<u64, Structure>,
}

/// What each address holds, as the CPU has recorded it.
#[derive(Default)]
pub(crate) struct Structures {
    /// By the buffer's address. Address 0 is everything outside the known buffers.
    regions: Mutex<BTreeMap<u64, Region>>,
    kernels: OnceLock<Option<Kernels>>,
}

// SAFETY: Metal objects usable from any thread, behind a mutex.
unsafe impl Send for Structures {}
unsafe impl Sync for Structures {}

struct Kernels {
    header: Pipeline,
    instances: Pipeline,
    copy: Pipeline,
    size: Pipeline,
}

impl Structures {
    /// The region `va` is in: its address and itself.
    fn region(regions: &mut BTreeMap<u64, Region>, va: u64) -> (u64, &mut Region) {
        let base = regions.range(..=va).next_back().filter(|(b, r)| va < *b + r.len).map_or(0, |(b, _)| *b);
        let r = regions.entry(base).or_insert_with(|| Region { len: u64::MAX, heap: None, structures: BTreeMap::new() });
        (base, r)
    }

    fn get(&self, va: u64) -> Option<Structure> {
        let mut regions = self.regions.lock().unwrap_or_else(|e| e.into_inner());
        Self::region(&mut regions, va).1.structures.get(&va).cloned()
    }

    /// The structure to build at `va`: the one there if it still fits, else a new object after
    /// `meta` bytes. `len` is what it takes of the app's memory.
    fn place(&self, list: &CommandList, va: u64, meta: u64, size: u64, len: u64, instances: u32) -> Result<Structure> {
        let mut regions = self.regions.lock().unwrap_or_else(|e| e.into_inner());
        let (base, region) = Self::region(&mut regions, va);
        let offset = region.heap.as_ref().and_then(|(_, start)| {
            let at = (start + (va - base) + meta).next_multiple_of(OBJECT_ALIGN);
            (at + size <= start + region.len).then_some(at)
        });
        // Whatever this overlaps is gone.
        let kept = region.structures.get(&va).filter(|s| s.offset == offset && s.object.metal.size() as u64 >= size).cloned();
        let over: Vec<u64> = region
            .structures
            .range(..va.saturating_add(len.max(1)))
            .rev()
            .take_while(|(at, s)| *at + s.len > va || **at >= va)
            .map(|(at, _)| *at)
            .collect();
        for at in over {
            region.structures.remove(&at);
        }
        let object = match (kept, &region.heap, offset) {
            (Some(s), ..) => s.object,
            (None, Some((heap, _)), Some(at)) => {
                // SAFETY: inside the heap and aligned as Metal asks.
                let metal = unsafe { heap.newAccelerationStructureWithSize_offset(size as usize, at as usize) }
                    .ok_or(Error::Create("placed acceleration structure"))?;
                let resident = list.placed(Allocation::Placed(metal.clone()));
                Arc::new(Object { metal, _resident: resident })
            }
            _ => {
                let metal =
                    list.metal_device().newAccelerationStructureWithSize(size as usize).ok_or(Error::Create("acceleration structure"))?;
                let resident = list.placed(Allocation::Structure(metal.clone()));
                Arc::new(Object { metal, _resident: resident })
            }
        };
        let s = Structure { object, offset, len, instances };
        region.structures.insert(va, s.clone());
        Ok(s)
    }

    fn kernels(&self, list: &CommandList) -> Option<&Kernels> {
        let made = self.kernels.get_or_init(|| {
            let library = list.internal()?.library.clone();
            let make = |name: &str| {
                let f = library.newFunctionWithName(&NSString::from_str(name))?;
                let state = list.metal_device().newComputePipelineStateWithFunction_error(&f).ok()?;
                Some(Pipeline::from_state(state, None))
            };
            Some(Kernels {
                header: make("doors_as_header")?,
                instances: make("doors_as_instances")?,
                copy: make("doors_as_copy")?,
                size: make("doors_as_size")?,
            })
        });
        if made.is_none() {
            unsupported!("acceleration structure kernels failed to compile");
        }
        made.as_ref()
    }
}

/// Bytes before the object: the header, and an instance contribution each.
fn meta(instances: u32) -> u64 {
    (HEADER + 4 * u64::from(instances)).next_multiple_of(ALIGN)
}

/// All a structure takes of the app's memory beyond its object, wherever it starts.
fn overhead(instances: u32) -> u64 {
    meta(instances) + OBJECT_ALIGN - ALIGN
}

fn range(address: u64, length: u64) -> MTL4BufferRange {
    MTL4BufferRange { bufferAddress: address, length }
}

/// The vertex formats a geometry may have (its fourth component is ignored).
fn attribute_format(dxgi: u32) -> Option<MTLAttributeFormat> {
    use MTLAttributeFormat as A;
    Some(match dxgi {
        6 => A::Float3,
        16 => A::Float2,
        10 => A::Half3,
        34 => A::Half2,
        13 => A::Short3Normalized,
        37 => A::Short2Normalized,
        11 => A::UShort3Normalized,
        35 => A::UShort2Normalized,
        24 => A::UInt1010102Normalized,
        28 => A::UChar3Normalized,
        49 => A::UChar2Normalized,
        31 => A::Char3Normalized,
        51 => A::Char2Normalized,
        // Not in D3D12's list, but its drivers take it.
        2 => A::Float4,
        _ => return None,
    })
}

fn usage(flags: u32) -> MTLAccelerationStructureUsage {
    use MTLAccelerationStructureUsage as U;
    let mut u = U::None;
    if flags & flags::ALLOW_UPDATE != 0 {
        u |= U::Refit;
    }
    if flags & flags::PREFER_FAST_BUILD != 0 {
        u |= U::PreferFastBuild;
    }
    if flags & flags::PREFER_FAST_TRACE != 0 {
        u |= U::PreferFastIntersection;
    }
    if flags & flags::MINIMIZE_MEMORY != 0 {
        u |= U::MinimizeMemory;
    }
    u
}

impl Geometry {
    /// Metal's descriptor for the `index`th geometry of a structure.
    fn metal(&self, index: usize) -> Option<Retained<MTL4AccelerationStructureGeometryDescriptor>> {
        let d: Retained<MTL4AccelerationStructureGeometryDescriptor> = match self.shape {
            Shape::Triangles { transform, index_format, vertex_format, index_count, vertex_count, indices, vertices, stride } => {
                let g = MTL4AccelerationStructureTriangleGeometryDescriptor::new();
                let Some(format) = attribute_format(vertex_format) else {
                    unsupported!("acceleration structure vertices in DXGI format {vertex_format}");
                    return None;
                };
                g.setVertexFormat(format);
                // SAFETY: addresses and counts are the app's to get right, as in D3D12.
                unsafe {
                    g.setVertexBuffer(range(vertices, u64::from(vertex_count) * stride));
                    g.setVertexStride(stride as usize);
                    let corners = match index_format {
                        42 | 57 => {
                            let (ty, size) = if index_format == 42 { (MTLIndexType::UInt32, 4) } else { (MTLIndexType::UInt16, 2) };
                            g.setIndexBuffer(range(indices, u64::from(index_count) * size));
                            g.setIndexType(ty);
                            index_count
                        }
                        _ => vertex_count,
                    };
                    g.setTriangleCount(corners as usize / 3);
                }
                if transform != 0 {
                    g.setTransformationMatrixBuffer(range(transform, 48));
                    g.setTransformationMatrixLayout(MTLMatrixLayout::RowMajor);
                }
                Retained::into_super(g)
            }
            Shape::Boxes { count, address, stride } => {
                let g = MTL4AccelerationStructureBoundingBoxGeometryDescriptor::new();
                let stride = if stride == 0 { 24 } else { stride };
                g.setBoundingBoxBuffer(range(address, count * stride));
                // SAFETY: as above.
                unsafe {
                    g.setBoundingBoxStride(stride as usize);
                    g.setBoundingBoxCount(count as usize);
                }
                Retained::into_super(g)
            }
        };
        d.setOpaque(self.flags & 1 != 0);
        // Hit groups count up by geometry, times what TraceRay says; Metal multiplies this instead.
        // SAFETY: any number is fine: it's an app's shader table that has to have the entry.
        unsafe { d.setIntersectionFunctionTableOffset(index) };
        d.setAllowDuplicateIntersectionFunctionInvocation(self.flags & 2 == 0);
        Some(d)
    }
}

/// The Metal descriptor for `inputs`, its instance descriptors at `instances`.
fn descriptor(inputs: &Inputs, flags: u32, instances: u64) -> Option<Retained<MTL4AccelerationStructureDescriptor>> {
    let d: Retained<MTL4AccelerationStructureDescriptor> = match inputs {
        Inputs::Instances { count, .. } => {
            let d = MTL4InstanceAccelerationStructureDescriptor::new();
            d.setInstanceDescriptorType(MTLAccelerationStructureInstanceDescriptorType::Indirect);
            // SAFETY: the kernel fills this many before the build runs.
            unsafe {
                d.setInstanceDescriptorBuffer(range(instances, u64::from(*count) * INSTANCE));
                d.setInstanceDescriptorStride(INSTANCE as usize);
                d.setInstanceCount(*count as usize);
            }
            Retained::into_super(d)
        }
        Inputs::Geometry(list) => {
            let d = MTL4PrimitiveAccelerationStructureDescriptor::new();
            let list = list.iter().enumerate().map(|(i, g)| g.metal(i)).collect::<Option<Vec<_>>>()?;
            d.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&list)));
            Retained::into_super(d)
        }
    };
    d.setUsage(usage(flags));
    Some(d)
}

fn instance_count(inputs: &Inputs) -> u32 {
    match inputs {
        Inputs::Instances { count, .. } => *count,
        Inputs::Geometry(_) => 0,
    }
}

/// Metal's sizes: the object, and scratch for a build and for an update (without the instance
/// descriptors that follow it).
fn sizes(device: &ProtocolObject<dyn MTLDevice>, d: &MTL4AccelerationStructureDescriptor) -> (u64, u64, u64) {
    let s = device.accelerationStructureSizesWithDescriptor(d);
    let up = |v: usize| (v as u64).next_multiple_of(ALIGN);
    (up(s.accelerationStructureSize), up(s.buildScratchBufferSize), up(s.refitScratchBufferSize))
}

impl Device {
    /// Whether this GPU runs D3D12's ray tracing: shader tables that Metal reads as they are
    /// (intersection function buffers), from M3 on.
    pub fn supports_ray_tracing(&self) -> bool {
        self.mtl().supportsRaytracing() && self.mtl().supportsFamily(MTLGPUFamily::Apple9)
    }

    /// `GetRaytracingAccelerationStructurePrebuildInfo`.
    pub fn acceleration_prebuild(&self, inputs: &Inputs, flags: u32) -> Prebuild {
        IN_USE.store(true, Ordering::Relaxed);
        let Some(d) = descriptor(inputs, flags, 0) else { return Prebuild::default() };
        let (size, build, refit) = sizes(self.mtl(), &d);
        let n = instance_count(inputs);
        let instances = (u64::from(n) * INSTANCE).next_multiple_of(ALIGN);
        Prebuild {
            result: overhead(n) + size,
            scratch: (build + instances).max(ALIGN),
            update_scratch: if flags & flags::ALLOW_UPDATE != 0 { (refit + instances).max(ALIGN) } else { 0 },
        }
    }

    /// A buffer to hold acceleration structures (made in `RAYTRACING_ACCELERATION_STRUCTURE`
    /// state), in a heap of its own that they can be placed in.
    pub fn acceleration_buffer(&self, len: usize) -> Result<Buffer> {
        let (size, align) = self.buffer_allocation(len, Storage::Private);
        self.heap(size.next_multiple_of(align.max(OBJECT_ALIGN as usize)), Storage::Private)?.buffer(0, len)
    }

    /// Acceleration structures may be built in `buffer`, for as long as the guard lives.
    pub fn acceleration_memory(&self, buffer: &Buffer) -> Memory {
        IN_USE.store(true, Ordering::Relaxed);
        let heap = buffer
            .buffer
            .heap()
            .filter(|h| h.r#type() == MTLHeapType::Placement && h.storageMode() == MTLStorageMode::Private)
            .map(|h| (h, buffer.buffer.heapOffset() as u64));
        let region = Region { len: buffer.len() as u64, heap, structures: BTreeMap::new() };
        self.structures.regions.lock().unwrap_or_else(|e| e.into_inner()).insert(buffer.gpu_address(), region);
        Memory { structures: self.structures.clone(), address: buffer.gpu_address() }
    }
}

/// A buffer's place in the record of acceleration structures. Whatever is in it goes with it.
pub struct Memory {
    structures: Arc<Structures>,
    address: u64,
}

impl Drop for Memory {
    fn drop(&mut self) {
        // Taken out first: letting go of the objects takes other locks.
        let gone = self.structures.regions.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.address);
        drop(gone);
    }
}

/// The kernels' parameters, as [`KERNELS`] declares them.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Params {
    id: u64,
    /// The header to write.
    header: u64,
    source: u64,
    contributions: u64,
    /// Metal's instance descriptors.
    out: u64,
    count: u32,
    pointers: u32,
}

/// MSL for the four kernels, part of Doors' internal library.
pub(crate) const KERNELS: &str = r"
struct AsParams { ulong id; ulong header; ulong source; ulong contributions; ulong out; uint count; uint pointers; };

static void doors_write_header(constant AsParams &p)
{
    device ulong *h = reinterpret_cast<device ulong *>(p.header);
    h[0] = p.id;
    h[1] = p.contributions;
    for (int i = 2; i < 8; i++) h[i] = 0;
}
kernel void doors_as_header(constant AsParams &p [[buffer(24)]]) { doors_write_header(p); }

// D3D12's 64-byte instance descs to Metal's 72-byte indirect ones, and the contributions apart.
kernel void doors_as_instances(constant AsParams &p [[buffer(24)]], uint i [[thread_position_in_grid]])
{
    if (i == 0) doors_write_header(p);
    if (i >= p.count) return;
    ulong at = p.pointers != 0 ? reinterpret_cast<device const ulong *>(p.source)[i] : p.source + 64ul * i;
    device const uint *in = reinterpret_cast<device const uint *>(at);
    device uint *out = reinterpret_cast<device uint *>(p.out + 72ul * i);
    for (uint column = 0; column < 4; column++)
        for (uint row = 0; row < 3; row++) out[column * 3 + row] = in[row * 4 + column];
    ulong bottom = ulong(in[14]) | ulong(in[15]) << 32;
    ulong id = bottom != 0 ? *reinterpret_cast<device const ulong *>(bottom) : 0ul;
    uint contribution = in[13] & 0xffffff;
    out[12] = in[13] >> 24;                     // flags: the same bits
    out[13] = id != 0 ? in[12] >> 24 : 0;       // mask: none for an instance of nothing
    out[14] = contribution;
    out[15] = in[12] & 0xffffff;                // InstanceID
    out[16] = uint(id);
    out[17] = uint(id >> 32);
    reinterpret_cast<device uint *>(p.contributions)[i] = contribution;
}
// The header of a copy, and the contributions of what it copies.
kernel void doors_as_copy(constant AsParams &p [[buffer(24)]], uint i [[thread_position_in_grid]])
{
    if (i == 0) doors_write_header(p);
    if (i >= p.count) return;
    ulong from = reinterpret_cast<device const ulong *>(p.source)[1];
    reinterpret_cast<device uint *>(p.contributions)[i] = reinterpret_cast<device const uint *>(from)[i];
}
// Metal's compacted size (or 0) plus what goes before the object.
kernel void doors_as_size(constant AsParams &p [[buffer(24)]])
{
    ulong size = p.source != 0 ? *reinterpret_cast<device const ulong *>(p.source) : 0ul;
    *reinterpret_cast<device ulong *>(p.out) = (size + 255) / 256 * 256 + p.id;
}
";

const PARAMS_SLOT: usize = 24;

impl CommandList {
    /// An encoder barrier inside the open compute encoder.
    fn order(&mut self, after: MTLStages, before: MTLStages) {
        self.compute().barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(after, before, MTL4VisibilityOptions::Device);
    }

    /// Runs one of the kernels over `threads`, the app's pipeline put back after.
    fn structure_kernel(&mut self, kernel: &Pipeline, params: &Params, threads: u32) {
        // SAFETY: plain integers with no padding.
        let bytes = unsafe { std::slice::from_raw_parts((params as *const Params).cast::<u8>(), size_of::<Params>()) };
        let at = crate::metal4::ring(&mut self.ring).push(bytes, 16);
        self.set_root_address(PARAMS_SLOT, at);
        let app = self.pipeline.as_ref().map(|p| p.state.clone());
        let enc = self.compute();
        enc.setComputePipelineState(&kernel.state);
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize { width: threads.max(1) as usize, height: 1, depth: 1 },
            MTLSize { width: 64, height: 1, depth: 1 },
        );
        if let Some(app) = app {
            enc.setComputePipelineState(&app);
        }
    }

    /// `BuildRaytracingAccelerationStructure`: `source` is what an update starts from.
    pub fn build_acceleration_structure(&mut self, inputs: &Inputs, flags: u32, dest: u64, source: u64, scratch: u64) {
        let n = instance_count(inputs);
        let device = self.metal_device().clone();
        // Metal's scratch, then the instance descriptors.
        let Some(d) = descriptor(inputs, flags, 0) else { return };
        let (size, build, refit) = sizes(&device, &d);
        let structures = self.structures.clone();
        let from = (flags & flags::PERFORM_UPDATE != 0).then(|| structures.get(if source == 0 { dest } else { source })).flatten();
        if from.is_none() && flags & flags::PERFORM_UPDATE != 0 {
            invalid!("acceleration structure update of one that wasn't built: built anew");
        }
        let work = if from.is_some() { refit } else { build };
        let descs = scratch + work;
        let d = if n > 0 { descriptor(inputs, flags, descs).expect("made above") } else { d };
        trace!("BuildRaytracingAccelerationStructure({inputs:?}, flags {flags:#x}) at {dest:#x} from {source:#x}: {size} bytes");
        // An update of a compacted structure in place keeps the object, however small.
        let in_place = from.as_ref().filter(|_| source == 0 || source == dest).cloned();
        let to = match in_place {
            Some(s) => s,
            None => match structures.place(self, dest, meta(n), size, overhead(n) + size, n) {
                Ok(s) => s,
                Err(e) => {
                    unsupported!("acceleration structure of {size} bytes: {e}");
                    return;
                }
            },
        };
        let Some(kernels) = structures.kernels(self) else { return };
        let params = Params {
            id: resource_id(&to),
            header: dest,
            contributions: dest + HEADER,
            out: descs,
            count: n,
            ..Params::default()
        };
        match inputs {
            Inputs::Instances { address, pointers, .. } => {
                self.structure_kernel(&kernels.instances, &Params { source: *address, pointers: u32::from(*pointers), ..params }, n);
                self.order(MTLStages::Dispatch, MTLStages::AccelerationStructure);
            }
            Inputs::Geometry(_) => self.structure_kernel(&kernels.header, &params, 1),
        }
        let scratch = range(scratch, work);
        let enc = self.compute();
        // SAFETY: the objects are kept by the record; the app keeps the buffers alive, and gave
        // as much scratch as the prebuild info said.
        unsafe {
            match &from {
                Some(from) => {
                    let into = (!Arc::ptr_eq(&from.object, &to.object)).then_some(&*to.object.metal);
                    enc.refitAccelerationStructure_descriptor_destination_scratchBuffer(&from.object.metal, &d, into, scratch);
                }
                None => enc.buildAccelerationStructure_descriptor_scratchBuffer(&to.object.metal, &d, scratch),
            }
        }
        self.crumb(|| format!("BuildRaytracingAccelerationStructure at {dest:#x}"));
    }

    /// `EmitRaytracingAccelerationStructurePostbuildInfo` for one structure: a 64-bit size at
    /// `dest`. `built_here`: its build was just recorded, with no barrier between.
    pub fn acceleration_postbuild(&mut self, what: Postbuild, source: u64, dest: u64, built_here: bool) {
        let structures = self.structures.clone();
        let (Some(s), Some(kernels)) = (structures.get(source), structures.kernels(self)) else {
            invalid!("postbuild info of an acceleration structure that wasn't built");
            return;
        };
        let mut params = Params { id: overhead(s.instances), out: dest, ..Params::default() };
        match what {
            Postbuild::CompactedSize => {
                let at = crate::metal4::ring(&mut self.ring).alloc(16, 16);
                if built_here {
                    self.order(MTLStages::AccelerationStructure, MTLStages::AccelerationStructure);
                }
                // SAFETY: the structure is kept by the record; the ring is resident.
                unsafe { self.compute().writeCompactedAccelerationStructureSize_toBuffer(&s.object.metal, range(at, 8)) };
                self.order(MTLStages::AccelerationStructure, MTLStages::Dispatch);
                params.source = at;
            }
            Postbuild::CurrentSize => params.id = s.len,
            Postbuild::None => params.id = 0,
        }
        self.structure_kernel(&kernels.size, &params, 1);
    }

    /// `CopyRaytracingAccelerationStructure`, as it is or compacted.
    pub fn copy_acceleration_structure(&mut self, dest: u64, source: u64, compact: bool) {
        let structures = self.structures.clone();
        let (Some(from), Some(kernels)) = (structures.get(source), structures.kernels(self)) else {
            invalid!("copy of an acceleration structure that wasn't built");
            return;
        };
        let (n, size) = (from.instances, from.object.metal.size() as u64);
        // Only the GPU knows the compacted size, and the app has made room for that. The object
        // may reach past it, over memory Metal won't touch.
        let place = |len, size| structures.place(self, dest, meta(n), size, len, n);
        let placed = if compact {
            let room = structures.room(dest, meta(n)).unwrap_or(size).min(size);
            place(meta(n), room)
        } else {
            place(from.len, size)
        };
        let to = match placed {
            Ok(s) => s,
            Err(e) => {
                unsupported!("copy of an acceleration structure of {size} bytes: {e}");
                return;
            }
        };
        trace!("CopyRaytracingAccelerationStructure({source:#x} -> {dest:#x}, compact {compact})");
        let params = Params { id: resource_id(&to), header: dest, source, contributions: dest + HEADER, count: n, ..Params::default() };
        self.structure_kernel(&kernels.copy, &params, n);
        let enc = self.compute();
        // SAFETY: both kept by the record.
        unsafe {
            if compact {
                enc.copyAndCompactAccelerationStructure_toAccelerationStructure(&from.object.metal, &to.object.metal);
            } else {
                enc.copyAccelerationStructure_toAccelerationStructure(&from.object.metal, &to.object.metal);
            }
        }
        self.crumb(|| format!("CopyRaytracingAccelerationStructure to {dest:#x}"));
    }
}

impl Structures {
    /// Bytes an object placed after `meta` bytes at `va` may take, to the end of the buffer.
    fn room(&self, va: u64, meta: u64) -> Option<u64> {
        let mut regions = self.regions.lock().unwrap_or_else(|e| e.into_inner());
        let (base, region) = Self::region(&mut regions, va);
        let (_, start) = region.heap.as_ref()?;
        let at = (start + (va - base) + meta).next_multiple_of(OBJECT_ALIGN);
        (start + region.len).checked_sub(at).map(|r| r / ALIGN * ALIGN).filter(|r| *r > 0)
    }
}

fn resource_id(s: &Structure) -> u64 {
    // SAFETY: `MTLResourceID` is one 64-bit integer.
    unsafe { std::mem::transmute::<MTLResourceID, u64>(s.object.metal.gpuResourceID()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal4::{Bind, Device};
    use std::time::Duration;

    /// Traces a ray down each pixel of an 8x8 grid over [0, 8)², through the header at an
    /// address: the hit's instance ID and contribution, or 0xffff.
    const TRACE: &str = r"
#include <metal_stdlib>
using namespace metal;
using namespace raytracing;
struct Header { instance_acceleration_structure top; device const uint *contributions; };
kernel void trace(constant Header &h [[buffer(0)]], device uint *out [[buffer(1)]], uint2 at [[thread_position_in_grid]])
{
    intersector<triangle_data, instancing> i;
    ray r(float3(float2(at) + 0.5, -10), float3(0, 0, 1), 0, 100);
    auto hit = i.intersect(r, h.top);
    out[at.y * 8 + at.x] = hit.type == intersection_type::none ? 0xffff : hit.user_instance_id * 16 + h.contributions[hit.instance_id];
}
";

    fn words(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn filled(dev: &Device, bytes: &[u8]) -> Buffer {
        let b = dev.buffer(bytes.len(), Storage::Shared).unwrap();
        // SAFETY: a new buffer the GPU hasn't seen.
        unsafe { b.map::<u8>() }.unwrap().copy_from_slice(bytes);
        b
    }

    /// `D3D12_RAYTRACING_INSTANCE_DESC`, moved by (x, y).
    fn instance(x: f32, y: f32, id: u32, contribution: u32, bottom: u64) -> Vec<u32> {
        let mut w: Vec<u32> = [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, y, 0.0, 0.0, 1.0, 0.0].map(f32::to_bits).to_vec();
        w.extend([id | 0xff << 24, contribution, bottom as u32, (bottom >> 32) as u32]);
        w
    }

    /// Builds, instances, updates, copies and compacts, in memory an app would suballocate.
    #[test]
    fn structures_are_built_where_the_app_says() {
        let Ok(dev) = Device::new() else { return };
        if !dev.supports_ray_tracing() {
            return;
        }
        // A 2x2 square of two triangles, indexed, and an empty geometry.
        let square: Vec<u8> = [[0.0f32, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [2.0, 2.0, 0.0]].iter().flatten().flat_map(|f| f.to_le_bytes()).collect();
        let (vertices, indices) = (filled(&dev, &square), filled(&dev, &words(&[0 | 1 << 16, 2 | 1 << 16, 3 | 2 << 16])));
        let triangles = |vertices: u64| Geometry {
            flags: 1,
            shape: Shape::Triangles {
                transform: 0,
                index_format: 57,
                vertex_format: 6,
                index_count: 6,
                vertex_count: 4,
                indices: indices.gpu_address(),
                vertices,
                stride: 12,
            },
        };
        let bottom = Inputs::Geometry(vec![triangles(vertices.gpu_address())]);
        let f = flags::ALLOW_UPDATE | flags::ALLOW_COMPACTION | flags::PREFER_FAST_TRACE;
        let info = dev.acceleration_prebuild(&bottom, f);
        assert!(info.result > 0 && info.result.is_multiple_of(ALIGN) && info.scratch > 0 && info.update_scratch > 0, "{info:?}");
        let top = |address| Inputs::Instances { count: 3, address, pointers: false };
        let top_info = dev.acceleration_prebuild(&top(0), f);

        let memory = dev.acceleration_buffer(1 << 20).unwrap();
        let _guard = dev.acceleration_memory(&memory);
        // An odd start, as a suballocator would give.
        let a = memory.gpu_address() + 256;
        let (b, c, t) = (a + info.result, a + 2 * info.result, a + 3 * info.result);
        let copy = t + top_info.result;
        assert!(copy + top_info.result < memory.gpu_address() + (1 << 20));
        let scratch = dev.buffer(1 << 20, Storage::Private).unwrap();
        let s = scratch.gpu_address();
        let sizes = dev.buffer(64, Storage::Shared).unwrap();
        let (o1, o2, o3) = (dev.buffer(256, Storage::Shared).unwrap(), dev.buffer(256, Storage::Shared).unwrap(), dev.buffer(256, Storage::Shared).unwrap());
        let descs = filled(&dev, &words(&[instance(0.0, 0.0, 1, 2, a), instance(4.0, 0.0, 2, 3, a), instance(0.0, 4.0, 3, 4, 0)].concat()));
        // The second square is moved by an update, and the third instance gets the compacted copy.
        let moved: Vec<u8> = [[2.0f32, 2.0, 0.0], [4.0, 2.0, 0.0], [2.0, 4.0, 0.0], [4.0, 4.0, 0.0]].iter().flatten().flat_map(|f| f.to_le_bytes()).collect();
        let moved = filled(&dev, &moved);
        let descs2 = filled(&dev, &words(&[instance(0.0, 0.0, 1, 2, b), instance(4.0, 0.0, 2, 3, c), instance(0.0, 4.0, 3, 4, a)].concat()));
        let trace = dev.compute_pipeline(TRACE, "trace").unwrap();
        let fence = dev.fence(0).unwrap();

        let mut list = dev.command_list().unwrap();
        list.set_root_layout_for(Bind::Compute, 0);
        list.build_acceleration_structure(&bottom, f, a, 0, s);
        list.acceleration_postbuild(Postbuild::CompactedSize, a, sizes.gpu_address(), true);
        list.uav_barrier();
        list.build_acceleration_structure(&top(descs.gpu_address()), f, t, 0, s);
        list.uav_barrier();
        list.set_pipeline(&trace);
        list.set_root_address(0, t);
        list.set_root_address(1, o1.gpu_address());
        list.dispatch([8, 8, 1], [8, 8, 1]);
        // Update into another place, compact into a third; then trace a copy of the top level.
        list.build_acceleration_structure(&Inputs::Geometry(vec![triangles(moved.gpu_address())]), f | flags::PERFORM_UPDATE, b, a, s);
        list.copy_acceleration_structure(c, a, true);
        list.uav_barrier();
        list.build_acceleration_structure(&top(descs2.gpu_address()), f, t, 0, s + (1 << 19));
        list.uav_barrier();
        list.copy_acceleration_structure(copy, t, false);
        list.acceleration_postbuild(Postbuild::CurrentSize, t, sizes.gpu_address() + 8, false);
        list.uav_barrier();
        list.set_root_address(0, copy);
        list.set_root_address(1, o2.gpu_address());
        list.dispatch([8, 8, 1], [8, 8, 1]);
        // Then an update of the top level in place.
        list.uav_barrier();
        list.build_acceleration_structure(&top(descs.gpu_address()), f | flags::PERFORM_UPDATE, t, t, s);
        list.uav_barrier();
        list.set_root_address(0, t);
        list.set_root_address(1, o3.gpu_address());
        list.dispatch([8, 8, 1], [8, 8, 1]);
        list.close();
        dev.execute(&[&list]);
        dev.signal(&fence, 1);
        assert!(fence.wait(1, Duration::from_secs(10)));

        // SAFETY: the GPU is done.
        let (size, one, two, three) = unsafe {
            (sizes.map::<u64>().unwrap().to_vec(), o1.map::<u32>().unwrap().to_vec(), o2.map::<u32>().unwrap().to_vec(), o3.map::<u32>().unwrap().to_vec())
        };
        assert!(size[0] > overhead(0) && size[0] <= info.result, "compacted {} of {}", size[0], info.result);
        assert_eq!(size[1], top_info.result);
        let picture = |squares: &[(usize, usize, u32)]| {
            let mut p = [0xffffu32; 64];
            for (x, y, v) in squares {
                for i in 0..4 {
                    p[(y + i / 2) * 8 + x + i % 2] = *v;
                }
            }
            p.to_vec()
        };
        assert_eq!(one, picture(&[(0, 0, 0x12), (4, 0, 0x23)]), "built");
        assert_eq!(two, picture(&[(2, 2, 0x12), (4, 0, 0x23), (0, 4, 0x34)]), "updated, compacted and copied");
        assert_eq!(three[..32], picture(&[(0, 0, 0x12), (4, 0, 0x23)])[..32], "updated in place");
    }
}
