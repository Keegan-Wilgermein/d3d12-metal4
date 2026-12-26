//! The Metal 4 side of D3D12: device, queue, residency, fences and command recording.
//!
//! | D3D12                                  | Metal 4 here                                      |
//! |----------------------------------------|---------------------------------------------------|
//! | `ID3D12CommandQueue`                   | [`Device`]'s `MTL4CommandQueue`                   |
//! | `ID3D12CommandAllocator` + command list| [`CommandList`] (`MTL4CommandAllocator` + buffer) |
//! | `ExecuteCommandLists(n, lists)`        | [`Device::execute`]: one `commit:count:`          |
//! | `ID3D12Fence` / `Signal` / `Wait`      | [`Fence`] (`MTLSharedEvent`), GPU-side wait       |
//! | root CBV/SRV/UAV (GPU virtual address) | argument-table address, [`CommandList::set_root_address`] |
//! | `ResourceBarrier(UAV)`                 | encoder barrier, [`CommandList::uav_barrier`]     |
//! | `MakeResident` / heap residency        | one queue-wide `MTLResidencySet`                  |
//!
//! Performance choices: resources are created hazard-untracked (D3D12 apps declare their own
//! barriers, so Metal's automatic tracking would be pure overhead); residency is one set attached
//! to the queue, committed only when allocations change, instead of per-encoder `useResource`
//! calls; several command lists go to the GPU in a single commit.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::Duration;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSError, NSString};
use objc2_metal::{
    MTL4ArgumentTable, MTL4ArgumentTableDescriptor, MTL4CommandAllocator, MTL4CommandBuffer, MTL4CommandEncoder,
    MTL4CommandQueue, MTL4ComputeCommandEncoder, MTL4RenderCommandEncoder, MTLBuffer, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLGPUFamily, MTLLibrary, MTLResidencySet, MTLResidencySetDescriptor,
    MTLResourceOptions, MTLSharedEvent, MTLSize,
};

use crate::state::Storage;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("no Metal device")]
    NoDevice,
    #[error("this GPU doesn't support Metal 4")]
    NoMetal4,
    #[error("Metal couldn't create a {0}")]
    Create(&'static str),
    #[error("{what}: {message}")]
    Metal { what: &'static str, message: String },
}

pub type Result<T> = std::result::Result<T, Error>;

fn ns_err(what: &'static str) -> impl FnOnce(Retained<NSError>) -> Error {
    move |e| Error::Metal { what, message: e.localizedDescription().to_string() }
}

/// Root parameter slots per argument table (Metal's buffer binding limit).
pub const ROOT_SLOTS: usize = 31;

/// The argument-table slot of a converted shader's top-level argument buffer.
const TOP_LEVEL_SLOT: usize = 2;
/// GPU-visible memory per command list for root-argument snapshots (64 B each: ~16k changes).
const ROOT_RING_BYTES: usize = 1 << 20;

pub struct Device {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Queue,
    residency: std::sync::Arc<Residency>,
    /// Doors' own shaders (`ExecuteIndirect` preparation, rectangle clears): compiled on a
    /// background thread from device creation, so neither startup nor first use waits.
    internal: InternalCell,
    /// Stand-ins for D3D12's null views ([`Device::null_texture`]).
    pub(crate) nulls: crate::resource::Nulls,
    zeroing: std::sync::Arc<Zeroing>,
    /// The converter's tessellator lookup tables, made with the first tessellation pipeline
    /// ([`Device::tessellator_tables`]).
    tessellator_tables: std::sync::OnceLock<Option<Buffer>>,
    /// Where the app's acceleration structures are.
    pub(crate) structures: Arc<crate::acceleration::Structures>,
}

/// D3D12 zero-fills new committed resources and heaps (unless created with
/// `D3D12_HEAP_FLAG_CREATE_NOT_ZEROED`), and games count on it: counters and indirect
/// arguments that start at zero. Metal hands out recycled memory as it is. So new allocations
/// wait here to be filled with zeros, on the device's own queue, before any game queue's next
/// submission; each game queue waits on [`Zeroing::event`] for the fills issued so far. One
/// queue does all the filling, so the event only ever counts up.
pub(crate) struct Zeroing {
    queue: Retained<ProtocolObject<dyn MTL4CommandQueue>>,
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    residency: std::sync::Arc<Residency>,
    event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    /// Buffers to fill (a heap is filled through a buffer spanning it).
    pending: Mutex<Vec<Retained<ProtocolObject<dyn MTLBuffer>>>>,
    /// The last fill's event value.
    issued: AtomicU64,
    /// Command memory of fills the GPU may still be running, with their event values.
    in_flight: Mutex<Vec<Fill>>,
}

/// A fill's event value, command memory and buffers.
type Fill = (u64, Retained<ProtocolObject<dyn MTL4CommandAllocator>>, Vec<Retained<ProtocolObject<dyn MTLBuffer>>>);

// SAFETY: Metal queues, events and buffers may be used from any thread; the lists are locked.
unsafe impl Send for Zeroing {}
unsafe impl Sync for Zeroing {}

impl Zeroing {
    pub(crate) fn add(&self, buffer: Retained<ProtocolObject<dyn MTLBuffer>>) {
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).push(buffer);
    }

    /// Fills what's pending, and makes `queue` wait for every fill so far.
    fn before_submit(&self, queue: &ProtocolObject<dyn MTL4CommandQueue>, waited: &AtomicU64) {
        // Held until the fill is issued: a submission on another thread must not find the list
        // empty and run ahead of a fill that isn't committed yet, which would then wipe what it
        // wrote (committing residency alone can take 80 ms).
        let mut in_flight = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        // Finished fills are let go of now, not at the next one: they keep what they filled
        // allocated, which the game may have released.
        if !in_flight.is_empty() {
            let done = self.event.signaledValue();
            in_flight.retain(|(value, _, _)| *value > done);
        }
        let buffers = std::mem::take(&mut *self.pending.lock().unwrap_or_else(|e| e.into_inner()));
        if !buffers.is_empty() {
            self.fill(buffers, &mut in_flight);
        }
        let issued = self.issued.load(Ordering::Acquire);
        if issued > waited.load(Ordering::Relaxed) {
            crate::watchdog::waits(u32::MAX, &self.event, issued, "zero fills");
            queue.waitForEvent_value(ProtocolObject::from_ref(&*self.event), issued);
            waited.store(issued, Ordering::Relaxed);
        }
    }

    fn fill(&self, buffers: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>, in_flight: &mut Vec<Fill>) {
        let (Some(allocator), Some(buffer)) = (self.device.newCommandAllocator(), self.device.newCommandBuffer()) else {
            unsupported!("zero-filling new resources: no command buffer");
            return;
        };
        buffer.beginCommandBufferWithAllocator(&allocator);
        let Some(enc) = buffer.computeCommandEncoder() else { return };
        for b in &buffers {
            // SAFETY: the whole of a resident buffer.
            unsafe { enc.fillBuffer_range_value(b, objc2_foundation::NSRange { location: 0, length: b.length() }, 0) };
        }
        enc.endEncoding();
        buffer.endCommandBuffer();
        self.residency.commit_if_dirty();
        let ptr = NonNull::from(&*buffer);
        // SAFETY: one finished command buffer.
        unsafe { self.queue.commit_count(NonNull::from(&ptr), 1) };
        let value = self.issued.load(Ordering::Relaxed) + 1;
        self.queue.signalEvent_value(ProtocolObject::from_ref(&*self.event), value);
        self.issued.store(value, Ordering::Release);
        trace!("zero-filled {} new allocation(s)", buffers.len());
        in_flight.push((value, allocator, buffers));
    }
}

impl Device {
    pub fn new() -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().ok_or(Error::NoDevice)?;
        if !device.supportsFamily(MTLGPUFamily::Metal4) {
            return Err(Error::NoMetal4);
        }
        crate::resource::learn_min_max(device.supportsFamily(MTLGPUFamily::Apple10));
        let queue = device.newMTL4CommandQueue().ok_or(Error::Create("command queue"))?;
        let desc = MTLResidencySetDescriptor::new();
        // SAFETY: a capacity hint; any value is valid.
        unsafe { desc.setInitialCapacity(1024) };
        let residency = device.newResidencySetWithDescriptor_error(&desc).map_err(ns_err("residency set"))?;
        queue.addResidencySet(&residency);
        let internal = InternalCell::default();
        let (cell, dev) = (internal.clone(), device.clone());
        std::thread::spawn(move || {
            cell.get_or_init(|| compile_internal(&dev));
        });
        let (ahead, commits) = map_ahead(&device).unzip();
        let residency = std::sync::Arc::new(Residency {
            commits: commits.unwrap_or_default(),
            ahead,
            set: residency,
            dirty: AtomicBool::new(false),
            lock: Mutex::new(()),
            queues: Mutex::new(Vec::new()),
            retired: Mutex::new(Vec::new()),
            presents: Default::default(),
        });
        let event = device.newSharedEvent().ok_or(Error::Create("zeroing event"))?;
        let zeroing = std::sync::Arc::new(Zeroing {
            queue: queue.clone(),
            device: device.clone(),
            residency: residency.clone(),
            event,
            pending: Mutex::new(Vec::new()),
            issued: AtomicU64::new(0),
            in_flight: Mutex::new(Vec::new()),
        });
        let queue = Queue {
            queue,
            residency: residency.clone(),
            id: QUEUES.fetch_add(1, Ordering::Relaxed),
            zeroing: zeroing.clone(),
            zero_waited: Default::default(),
            progress: residency.track(&device)?,
        };
        Ok(Self { device, queue, residency, internal, nulls: Default::default(), zeroing, tessellator_tables: Default::default(), structures: Default::default() })
    }

    /// Doors' internal shader library, waiting for its background compile if needed.
    pub(crate) fn internal_library(&self) -> Option<Retained<ProtocolObject<dyn MTLLibrary>>> {
        self.internal.get_or_init(|| compile_internal(&self.device)).as_ref().ok().map(|i| i.library.clone())
    }

    /// Bytes the GPU may use before performance suffers (Metal's recommended working set).
    pub fn memory_budget(&self) -> u64 {
        self.device.recommendedMaxWorkingSetSize()
    }

    /// Bytes to tell games the adapter has. They fill what they're told with textures, and the GPU
    /// keeps all of it from being paged out, so it can't be all Metal would allow: the game's own
    /// memory, macOS and other apps have to fit beside it. `DOORS_D3D12_VIDEO_MEMORY` (MB) says
    /// otherwise.
    pub fn video_memory(&self) -> u64 {
        if let Some(mb) = std::env::var("DOORS_D3D12_VIDEO_MEMORY").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&mb| mb > 0) {
            return mb << 20;
        }
        // SAFETY: plain queries.
        let (pages, size) = unsafe { (libc::sysconf(libc::_SC_PHYS_PAGES), libc::sysconf(libc::_SC_PAGESIZE)) };
        share_for_video(pages.max(0) as u64 * size.max(0) as u64, self.memory_budget())
    }

    /// Bytes this device has allocated now.
    pub fn memory_in_use(&self) -> u64 {
        self.device.currentAllocatedSize() as u64
    }

    /// Whether textures may have `count` samples (`MULTISAMPLE_QUALITY_LEVELS`).
    pub fn supports_samples(&self, count: u32) -> bool {
        self.device.supportsTextureSampleCount(count as usize)
    }

    /// Whether samplers can return the smallest or largest texel (`MTLSamplerReductionMode`).
    /// GPUs without it average instead, with no error outside Metal's validation.
    pub fn supports_sampler_reduction(&self) -> bool {
        self.device.supportsFamily(MTLGPUFamily::Apple10)
    }

    /// Whether textures and buffers can be made without memory and mapped to heaps by the tile
    /// ([`crate::tiled`]).
    pub fn supports_tiled_resources(&self) -> bool {
        use objc2::runtime::NSObjectProtocol;
        // macOS 26.4 on; newer than the bindings.
        // SAFETY: a BOOL property, checked for first.
        self.device.respondsToSelector(objc2::sel!(supportsPlacementSparse)) && unsafe { objc2::msg_send![&*self.device, supportsPlacementSparse] }
    }

    /// Whether pipelines can test the stored depth against bounds.
    pub fn supports_depth_bounds(&self) -> bool {
        self.device.supportsFamily(MTLGPUFamily::Apple10)
    }

    /// Whether render passes can place their samples (`SetSamplePositions`).
    pub fn supports_sample_positions(&self) -> bool {
        self.device.areProgrammableSamplePositionsSupported()
    }

    pub fn name(&self) -> String {
        self.device.name().to_string()
    }

    pub(crate) fn mtl(&self) -> &ProtocolObject<dyn MTLDevice> {
        &self.device
    }

    pub(crate) fn device_retained(&self) -> Retained<ProtocolObject<dyn MTLDevice>> {
        self.device.clone()
    }

    /// Has `buffer` filled with zeros before any queue's next submission (D3D12's zeroed
    /// committed resources).
    ///
    /// CPU-visible memory is zeroed here and now: the app writes it with the CPU next (an
    /// upload heap), and a fill on the GPU later would wipe what it wrote.
    pub fn zero_later(&self, buffer: &Buffer) {
        if crate::log::skipped("zerofill") {
            return;
        }
        if buffer.cpu_visible {
            // SAFETY: just made; nothing has used it yet.
            if let Some(bytes) = unsafe { buffer.map::<u8>() } {
                bytes.fill(0);
                return;
            }
        }
        self.zeroing.add(buffer.buffer.clone());
    }

    /// Allocations resident now (tests).
    #[cfg(test)]
    pub(crate) fn resident_count(&self) -> usize {
        self.residency.count()
    }

    /// Puts an allocation in the queue's residency set (committed at the next `execute`) for
    /// as long as the returned guard lives.
    pub(crate) fn residency(&self) -> &std::sync::Arc<Residency> {
        &self.residency
    }

    pub(crate) fn make_resident(&self, allocation: Allocation) -> std::sync::Arc<Resident> {
        Resident::new(&self.residency, allocation)
    }

    /// A buffer in the storage its D3D12 heap type calls for, already resident.
    pub fn buffer(&self, len: usize, storage: Storage) -> Result<Buffer> {
        let place = match storage {
            Storage::Private => MTLResourceOptions::StorageModePrivate,
            Storage::SharedWriteCombined => MTLResourceOptions::StorageModeShared | MTLResourceOptions::CPUCacheModeWriteCombined,
            Storage::Shared => MTLResourceOptions::StorageModeShared,
        };
        let options = place | MTLResourceOptions::HazardTrackingModeUntracked;
        let buffer = self.device.newBufferWithLength_options(len, options).ok_or(Error::Create("buffer"))?;
        let resident = Some(self.make_resident(Allocation::Buffer(buffer.clone())));
        if storage != Storage::Private {
            crate::probe::register(&buffer);
        }
        Ok(Buffer { buffer, len, cpu_visible: storage != Storage::Private, resident })
    }

    /// The GPU address of the tessellator lookup tables that converted tessellation shaders read
    /// at argument index 7 (`kIRRuntimeTessellatorTablesBindPoint`): without them, patches lose
    /// the triangles joining their edges to their inner grid. Apple's tables, from
    /// `ir_tessellator_tables.h` (Apache-2.0), extracted by scripts/extract-tessellator-tables.c.
    pub(crate) fn tessellator_tables(&self) -> Option<u64> {
        const TABLES: &[u8] = include_bytes!("tessellator_tables.bin");
        let buffer = self.tessellator_tables.get_or_init(|| {
            let buffer = self.buffer(TABLES.len(), Storage::Shared).ok()?;
            // SAFETY: a new buffer the GPU hasn't seen.
            unsafe { buffer.map::<u8>() }?.copy_from_slice(TABLES);
            Some(buffer)
        });
        buffer.as_ref().map(Buffer::gpu_address)
    }

    /// Compiles Metal Shading Language source. (Games' DXIL arrives through the shader
    /// converter instead; this path is for Doors' own internal shaders and tests.)
    pub fn compute_pipeline(&self, msl: &str, entry: &str) -> Result<Pipeline> {
        let library =
            self.device.newLibraryWithSource_options_error(&NSString::from_str(msl), None).map_err(ns_err("shader"))?;
        let function = library.newFunctionWithName(&NSString::from_str(entry)).ok_or(Error::Create("shader function"))?;
        let state = self.device.newComputePipelineStateWithFunction_error(&function).map_err(ns_err("pipeline"))?;
        Ok(Pipeline { state, threadgroup: None, label: None })
    }

    pub fn fence(&self, initial: u64) -> Result<Fence> {
        let event = self.device.newSharedEvent().ok_or(Error::Create("fence"))?;
        event.setSignaledValue(initial);
        Ok(Fence { event })
    }

    /// `CreateCommandAllocator`.
    pub fn allocator(&self) -> Result<Allocator> {
        let mtl = self.device.newCommandAllocator().ok_or(Error::Create("command allocator"))?;
        let ring = Ring::new(self)?;
        Ok(Allocator { state: Arc::new(Mutex::new(AllocatorState { mtl, ring: Some(ring), recording: false })) })
    }

    /// A command list with an allocator of its own, open for recording. (`CreateCommandList`
    /// with an app's allocator is [`Device::command_list_with`].)
    pub fn command_list(&self) -> Result<CommandList> {
        let allocator = self.allocator()?;
        let mut list = self.command_list_with(&allocator)?;
        list.own = Some(allocator);
        Ok(list)
    }

    /// `CreateCommandList(allocator)`: open for recording into `allocator`.
    pub fn command_list_with(&self, allocator: &Allocator) -> Result<CommandList> {
        let buffer = self.device.newCommandBuffer().ok_or(Error::Create("command buffer"))?;
        let desc = MTL4ArgumentTableDescriptor::new();
        desc.setMaxBufferBindCount(ROOT_SLOTS);
        let table = self.device.newArgumentTableWithDescriptor_error(&desc).map_err(ns_err("argument table"))?;
        // Graphics binds vertex buffers with the stride IASetVertexBuffers gives at draw time.
        let render_desc = MTL4ArgumentTableDescriptor::new();
        render_desc.setMaxBufferBindCount(ROOT_SLOTS);
        render_desc.setSupportAttributeStrides(true);
        let render_table =
            self.device.newArgumentTableWithDescriptor_error(&render_desc).map_err(ns_err("argument table"))?;
        let clear_desc = MTL4ArgumentTableDescriptor::new();
        clear_desc.setMaxBufferBindCount(2);
        let clear_table =
            self.device.newArgumentTableWithDescriptor_error(&clear_desc).map_err(ns_err("argument table"))?;
        let mut list = CommandList {
            device: self.device.clone(),
            allocator: allocator.state.clone(),
            own: None,
            buffer,
            timestamps: 0,
            pass_key: 0,
            last_end: None,
            table,
            compute: None,
            open: true,
            roots: [0; ROOT_SLOTS],
            pipeline: None,
            rays: None,
            root_args: [RootArgs::default(), RootArgs::default()],
            sampler_heap: 0,
            ring: None,
            index: None,
            draw_params: false,
            predicate: None,
            stream: Default::default(),
            statistics: Default::default(),
            render: None,
            render_table,
            ordered: None,
            primitive: objc2_metal::MTLPrimitiveType::Triangle,
            graphics: Default::default(),
            barrier: Default::default(),
            internal: self.internal.clone(),
            structures: self.structures.clone(),
            residency: self.residency.clone(),
            clears: crate::clear::Clears::new(clear_table),
            resolves: Default::default(),
            crumbs: None,
        };
        list.open = false;
        if !list.reset_with(allocator) {
            return Err(Error::Create("command list on an allocator another list is recording into"));
        }
        Ok(list)
    }

    /// `ExecuteCommandLists` on the device's own queue (tests and Doors' internal work).
    pub fn execute(&self, lists: &[&CommandList]) {
        self.queue.execute(lists);
    }

    pub fn signal(&self, fence: &Fence, value: u64) {
        self.queue.signal(fence, value);
    }

    pub fn gpu_wait(&self, fence: &Fence, value: u64) {
        self.queue.gpu_wait(fence, value);
    }

    /// `CreateCommandQueue`: a Metal 4 queue of its own. Each D3D12 queue needs one: queues
    /// wait on each other's fences, which on a shared queue would wait on work behind them.
    pub fn new_queue(&self) -> Result<Queue> {
        let queue = self.device.newMTL4CommandQueue().ok_or(Error::Create("command queue"))?;
        queue.addResidencySet(self.residency.set());
        Ok(Queue {
            queue,
            residency: self.residency.clone(),
            id: QUEUES.fetch_add(1, Ordering::Relaxed),
            zeroing: self.zeroing.clone(),
            zero_waited: Default::default(),
            progress: self.residency.track(&self.device)?,
        })
    }
}

/// `ID3D12CommandQueue`.
pub struct Queue {
    queue: Retained<ProtocolObject<dyn MTL4CommandQueue>>,
    residency: std::sync::Arc<Residency>,
    /// Numbers queues in the log, in creation order (0 is the device's own).
    id: u32,
    zeroing: std::sync::Arc<Zeroing>,
    /// The zero fills this queue has waited for ([`Zeroing`]).
    zero_waited: AtomicU64,
    progress: Arc<Progress>,
}

static QUEUES: AtomicU32 = AtomicU32::new(0);

impl Queue {
    /// `ExecuteCommandLists`: every list in one commit.
    pub fn execute(&self, lists: &[&CommandList]) {
        trace!("ExecuteCommandLists({})", lists.len());
        assert!(lists.iter().all(|l| !l.open), "ExecuteCommandLists with an open list");
        self.zeroing.before_submit(&self.queue, &self.zero_waited);
        self.residency.commit_if_dirty();
        let ptrs: Vec<NonNull<ProtocolObject<dyn MTL4CommandBuffer>>> =
            lists.iter().map(|l| NonNull::from(&*l.buffer)).collect();
        let Some(first) = NonNull::new(ptrs.as_ptr().cast_mut()) else { return };
        if crate::log::level() >= crate::log::Level::Warn {
            // With logging on, GPU errors (faults, timeouts) are reported.
            let options = objc2_metal::MTL4CommitOptions::new();
            let n = ptrs.len();
            let crumbs: Vec<_> = lists.iter().map(|l| l.crumbs()).collect();
            let id = self.id;
            let handler = block2::RcBlock::new(move |feedback: NonNull<ProtocolObject<dyn objc2_metal::MTL4CommitFeedback>>| {
                // SAFETY: Metal passes a valid feedback object for the call.
                let feedback = unsafe { feedback.as_ref() };
                for c in crumbs.iter().flatten() {
                    for slow in c.slow() {
                        unsupported!("slow GPU work: {slow}");
                    }
                }
                if crate::pass_stats::enabled() {
                    let (start, end) = (
                        objc2_metal::MTL4CommitFeedback::GPUStartTime(feedback),
                        objc2_metal::MTL4CommitFeedback::GPUEndTime(feedback),
                    );
                    crate::pass_stats::commit(start, end);
                    // Each encoder's time runs from the end of the one before it, across lists;
                    // the commit's first gets what's left of the commit.
                    let ends: Vec<_> = crumbs.iter().flatten().flat_map(|c| c.ends()).collect();
                    let mut last = ends.first().zip(ends.last()).map_or(0.0, |(a, z)| a.0 - ((end - start) * 1000.0 - (z.0 - a.0)).max(0.0));
                    for (at, label) in &ends {
                        crate::pass_stats::gpu(label, (at - last).max(0.0));
                        last = last.max(*at);
                    }
                }
                let spans: Vec<_> = crumbs.iter().flatten().filter_map(|c| c.span()).collect();
                if let (Some(lo), Some(hi)) = (
                    spans.iter().map(|s| s.0).min_by(f64::total_cmp),
                    spans.iter().map(|s| s.1).max_by(f64::total_cmp),
                ) {
                    let encoders: usize = spans.iter().map(|s| s.2).sum();
                    if hi - lo > 0.5 {
                        unsupported!("debug: commit of {n} lists on queue {id} spans {:.1} s on the GPU ({encoders} encoders)", hi - lo);
                        let mut top: Vec<(f64, String)> = crumbs.iter().flatten().flat_map(|c| c.slowest(3)).collect();
                        top.sort_by(|a, b| b.0.total_cmp(&a.0));
                        for (ms, label) in top.iter().take(3) {
                            unsupported!("debug:   {ms:.0} ms: {}", label.chars().take(300).collect::<String>());
                        }
                    }
                }
                if let Some(e) = objc2_metal::MTL4CommitFeedback::error(feedback) {
                    let (start, end) = (objc2_metal::MTL4CommitFeedback::GPUStartTime(feedback), objc2_metal::MTL4CommitFeedback::GPUEndTime(feedback));
                    unsupported!(
                        "GPU error in a commit of {n} command list(s) on queue {id} (GPU time {:.3} s, started at {start:.3}): {}",
                        end - start,
                        e.localizedDescription()
                    );
                    unsupported!("GPU error details: {}", describe_error(&e, 0));
                    for (i, c) in crumbs.iter().enumerate() {
                        if let Some(report) = c.as_ref().and_then(|c| c.report()) {
                            unsupported!("GPU error: list {} of {n}: {report}", i + 1);
                        }
                    }
                }
            });
            // SAFETY: the block is retained by the options; `ptrs` as below.
            unsafe {
                options.addFeedbackHandler(block2::RcBlock::as_ptr(&handler));
                self.queue.commit_count_options(first, ptrs.len(), &options);
            }
            self.progress.submitted(&self.queue);
            return;
        }
        // SAFETY: `ptrs` holds `ptrs.len()` valid command buffers and outlives the call.
        unsafe { self.queue.commit_count(first, ptrs.len()) };
        self.progress.submitted(&self.queue);
    }

    pub(crate) fn metal(&self) -> &ProtocolObject<dyn MTL4CommandQueue> {
        &self.queue
    }

    /// Makes resources created since the last submission resident now.
    pub(crate) fn commit_residency(&self) {
        self.residency.commit_if_dirty();
    }

    /// Attaches another residency set (a `CAMetalLayer`'s, for its drawables).
    pub(crate) fn add_residency_set(&self, set: &ProtocolObject<dyn MTLResidencySet>) {
        self.queue.addResidencySet(set);
    }

    /// Commits a present: waits for the drawable, runs `buffer` (which draws into it), hands
    /// the drawable back, presents it, and signals `done` to `value` when the GPU is through.
    pub(crate) fn present(
        &self,
        buffer: &ProtocolObject<dyn MTL4CommandBuffer>,
        drawable: &ProtocolObject<dyn objc2_metal::MTLDrawable>,
        done: &ProtocolObject<dyn MTLSharedEvent>,
        value: u64,
    ) {
        self.residency.commit_if_dirty();
        self.queue.waitForDrawable(drawable);
        let ptr = NonNull::from(buffer);
        if crate::log::level() >= crate::log::Level::Warn {
            let options = objc2_metal::MTL4CommitOptions::new();
            let id = self.id;
            let handler = block2::RcBlock::new(move |feedback: NonNull<ProtocolObject<dyn objc2_metal::MTL4CommitFeedback>>| {
                // SAFETY: Metal passes a valid feedback object for the call.
                let feedback = unsafe { feedback.as_ref() };
                if let Some(e) = objc2_metal::MTL4CommitFeedback::error(feedback) {
                    let (start, end) = (objc2_metal::MTL4CommitFeedback::GPUStartTime(feedback), objc2_metal::MTL4CommitFeedback::GPUEndTime(feedback));
                    unsupported!("GPU error in a present on queue {id} (GPU time {:.3} s, started at {start:.3}): {}", end - start, e.localizedDescription());
                }
            });
            // SAFETY: one valid command buffer; the block is retained by the options.
            unsafe {
                options.addFeedbackHandler(block2::RcBlock::as_ptr(&handler));
                self.queue.commit_count_options(NonNull::from(&ptr), 1, &options);
            }
        } else {
            // SAFETY: one valid command buffer.
            unsafe { self.queue.commit_count(NonNull::from(&ptr), 1) };
        }
        self.queue.signalDrawable(drawable);
        objc2_metal::MTLDrawable::present(drawable);
        self.queue.signalEvent_value(ProtocolObject::from_ref(done), value);
        self.progress.submitted(&self.queue);
        self.frame_ended();
    }

    /// A frame was presented, or would have been if its window weren't hidden: memory freed a
    /// few frames ago is given back ([`Residency::retire`]).
    pub fn frame_ended(&self) {
        self.residency.presents.fetch_add(1, Ordering::AcqRel);
    }

    /// `ID3D12CommandQueue::Signal`: sets `fence` to `value` once prior work completes.
    pub fn signal(&self, fence: &Fence, value: u64) {
        trace!("Signal(queue {}, fence {:p}, {value})", self.id, &*fence.event);
        crate::watchdog::signals(Some(self.id), &fence.event, value);
        self.queue.signalEvent_value(ProtocolObject::from_ref(&*fence.event), value);
    }

    /// `ID3D12CommandQueue::Wait`: later work waits on the GPU, not the CPU.
    pub fn gpu_wait(&self, fence: &Fence, value: u64) {
        trace!("Wait(queue {}, fence {:p}, {value}), now {}", self.id, &*fence.event, fence.event.signaledValue());
        crate::watchdog::waits(self.id, &fence.event, value, "fence");
        self.queue.waitForEvent_value(ProtocolObject::from_ref(&*fence.event), value);
    }
}

pub struct Buffer {
    pub(crate) buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) len: usize,
    pub(crate) cpu_visible: bool,
    /// Its residency (its own, or its heap's for a placed buffer).
    pub(crate) resident: Option<std::sync::Arc<Resident>>,
}

// SAFETY: Metal resources may be used from any thread (Apple's Metal threading rules); what's
// in a buffer is the app's to synchronize, as in D3D12.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    /// The Metal buffer object's address: unique among live buffers, and kept by anything that
    /// retains the object (a texture view of it), so it can key such things.
    pub fn aliased(&self) -> crate::barrier::Aliased {
        use objc2_metal::MTLResource;
        let heap = self.buffer.heap().map(|h| &*h as *const _ as *const () as usize);
        crate::barrier::Aliased::of(heap, self.buffer.heapOffset() as u64, self.buffer.allocatedSize() as u64)
    }

        pub fn object_id(&self) -> u64 {
        Retained::as_ptr(&self.buffer) as *const () as u64
    }

    /// The D3D12 GPU virtual address (`GetGPUVirtualAddress`): usable directly as a root descriptor.
    pub fn gpu_address(&self) -> u64 {
        self.buffer.gpuAddress()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// `Map`: the CPU view of an UPLOAD/READBACK buffer. Unified memory: no copy, no staging.
    ///
    /// # Safety
    /// The GPU must not be writing the same bytes while the slice is alive, and `T` must be
    /// valid for any bit pattern.
    // The bytes belong to the GPU-shared allocation, not to `self` (like an `UnsafeCell`); the
    // caller's obligations above are what make the `&mut` sound.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn map<T: Copy>(&self) -> Option<&mut [T]> {
        if !self.cpu_visible {
            return None;
        }
        let ptr: NonNull<c_void> = self.buffer.contents();
        // SAFETY: shared-storage contents are valid for `len` bytes for the buffer's lifetime;
        // the caller upholds the aliasing rules above.
        Some(unsafe { std::slice::from_raw_parts_mut(ptr.cast::<T>().as_ptr(), self.len / size_of::<T>()) })
    }
}

/// The queue-wide residency set. D3D12 creates resources from any thread, and command lists
/// grow their rings while others record, so changes go through one lock. Commits are batched:
/// additions mark it dirty, and the next submission commits once.
pub(crate) struct Residency {
    set: Retained<ProtocolObject<dyn MTLResidencySet>>,
    dirty: AtomicBool,
    lock: Mutex<()>,
    /// Every queue's progress, to tell when freed memory is out of the GPU's hands.
    queues: Mutex<Vec<Arc<Progress>>>,
    /// Freed allocations waiting to leave the set ([`Residency::retire`]).
    retired: Mutex<Vec<Retired>>,
    /// Presents submitted so far, on any queue.
    presents: AtomicU64,
    /// Commits of the set so far.
    commits: Arc<AtomicU64>,
    /// New allocations for the thread that maps them ahead of the commit ([`Ahead`]).
    ahead: Option<std::sync::mpsc::Sender<Ahead>>,
}

/// A large allocation on its way into the residency set.
///
/// The commit that adds memory maps it for the GPU, which takes some 0.1 ms a megabyte: games
/// that stream in 100 MB heaps stalled 10 ms and more in `ExecuteCommandLists`. Memory another
/// set has already made resident costs a commit nothing, so a thread asks for that as soon as
/// the allocation exists. If it's late, the commit takes as long as it would have.
struct Ahead {
    allocation: Retained<ProtocolObject<dyn objc2_metal::MTLAllocation>>,
    /// The set's commits when this was added: the next one has it.
    commits: u64,
}

// SAFETY: Metal allocations may be used and released from any thread.
unsafe impl Send for Ahead {}

/// How much of `ram` games may think of as video memory: three eighths, or on larger Macs all but
/// 10 GB. Never more than Metal recommends.
fn share_for_video(ram: u64, recommended: u64) -> u64 {
    let share = (ram / 8 * 3).max(ram.saturating_sub(10 << 30));
    if recommended == 0 { share } else { share.min(recommended) }
}

/// The smallest allocation worth it, in bytes.
const AHEAD_FROM: usize = 1 << 20;

fn map_ahead(device: &ProtocolObject<dyn MTLDevice>) -> Option<(std::sync::mpsc::Sender<Ahead>, Arc<AtomicU64>)> {
    use std::sync::mpsc::RecvTimeoutError;
    struct Shared(Retained<ProtocolObject<dyn MTLDevice>>);
    // SAFETY: MTLDevice is thread-safe.
    unsafe impl Send for Shared {}
    let (send, receive) = std::sync::mpsc::channel::<Ahead>();
    let commits = Arc::new(AtomicU64::new(0));
    let (device, done) = (Shared(objc2::Message::retain(device)), commits.clone());
    let run = move || {
        let device = device;
        // Sets that hold their memory resident until the common one does.
        let mut held: Vec<(Retained<ProtocolObject<dyn MTLResidencySet>>, u64, std::time::Instant)> = Vec::new();
        loop {
            let next = if held.is_empty() {
                receive.recv().map_err(|_| RecvTimeoutError::Disconnected)
            } else {
                receive.recv_timeout(std::time::Duration::from_millis(20))
            };
            objc2::rc::autoreleasepool(|_| {
                if let Ok(first) = &next
                    && let Ok(set) = device.0.newResidencySetWithDescriptor_error(&MTLResidencySetDescriptor::new())
                {
                    set.addAllocation(&first.allocation);
                    let mut commits = first.commits;
                    for more in receive.try_iter() {
                        set.addAllocation(&more.allocation);
                        commits = more.commits;
                    }
                    set.commit();
                    set.requestResidency();
                    held.push((set, commits, std::time::Instant::now()));
                }
                // Memory nothing submits work for is let go of, too: a set keeps it from being freed.
                held.retain(|(set, commits, since)| {
                    let keep = done.load(Ordering::Acquire) <= *commits && since.elapsed() < std::time::Duration::from_secs(2);
                    if !keep {
                        set.endResidency();
                    }
                    keep
                });
            });
            if matches!(next, Err(RecvTimeoutError::Disconnected)) {
                held.iter().for_each(|(set, ..)| set.endResidency());
                return;
            }
        }
    };
    std::thread::Builder::new().name("doors-residency".into()).spawn(run).ok().map(|_| (send, commits))
}

/// A freed allocation, and when it may leave the residency set.
struct Retired {
    allocation: Allocation,
    /// Stays at least until then, and until `after_presents` presents, then takes `pending`.
    after: std::time::Instant,
    after_presents: u64,
    /// How far each queue had submitted by then: done once each has finished that far.
    pending: Option<Vec<(Arc<Progress>, u64)>>,
}

/// How long a freed allocation stays resident, at least: this long, and this many presents.
/// Games release memory whose last use is in command lists they've recorded but not yet
/// submitted, counting on the frames of latency they keep before reusing it (and Windows
/// doesn't free it from under them). While a game loads, a frame can take seconds.
const RETIRE_AFTER: std::time::Duration =
    if cfg!(test) { std::time::Duration::ZERO } else { std::time::Duration::from_secs(1) };
const RETIRE_AFTER_PRESENTS: u64 = if cfg!(test) { 0 } else { 3 };

/// An error with its underlying errors, nested.
fn describe_error(e: &objc2_foundation::NSError, depth: usize) -> String {
    use objc2_foundation::{NSArray, NSError, NSString};
    let mut out = format!("[{} {}: {}]", e.domain(), e.code(), e.localizedDescription());
    if depth > 3 {
        return out;
    }
    let info = e.userInfo();
    if let Some(u) = info.objectForKey(&NSString::from_str("NSUnderlyingError"))
        && let Ok(u) = u.downcast::<NSError>()
    {
        out += &format!(" <- {}", describe_error(&u, depth + 1));
    }
    if let Some(list) = info.objectForKey(&NSString::from_str("NSMultipleUnderlyingErrorsKey"))
        && let Ok(list) = list.downcast::<NSArray>()
    {
        for item in list.iter() {
            if let Ok(u) = item.downcast::<NSError>() {
                out += &format!(" ++ {}", describe_error(&u, depth + 1));
            }
        }
    }
    out
}

/// How far one queue has got: submissions counted here, completions signalled by the GPU.
pub(crate) struct Progress {
    event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    submitted: AtomicU64,
}

// SAFETY: a shared event may be signalled and read from any thread.
unsafe impl Send for Progress {}
unsafe impl Sync for Progress {}

impl Progress {
    /// After a commit on `queue`: the GPU signals when everything so far is done.
    fn submitted(&self, queue: &ProtocolObject<dyn MTL4CommandQueue>) {
        let value = self.submitted.fetch_add(1, Ordering::AcqRel) + 1;
        queue.signalEvent_value(ProtocolObject::from_ref(&*self.event), value);
    }
}

// SAFETY: every mutation of the set (add, commit) happens under `lock`; `set()` is used only
// to attach the set to queues, which Metal allows from any thread.
unsafe impl Send for Residency {}
unsafe impl Sync for Residency {}

impl Residency {
    pub(crate) fn add(&self, allocation: &ProtocolObject<dyn objc2_metal::MTLAllocation>) {
        let _held = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.set.addAllocation(allocation);
        self.dirty.store(true, Ordering::Release);
        if let Some(ahead) = self.ahead.as_ref().filter(|_| objc2_metal::MTLAllocation::allocatedSize(allocation) >= AHEAD_FROM) {
            // The thread is gone only with the process.
            let _ = ahead.send(Ahead { allocation: objc2::Message::retain(allocation), commits: self.commits.load(Ordering::Acquire) });
        }
    }

    /// A queue to track ([`Residency::retire`]).
    fn track(&self, device: &ProtocolObject<dyn MTLDevice>) -> Result<Arc<Progress>> {
        let event = device.newSharedEvent().ok_or(Error::Create("queue progress event"))?;
        let p = Arc::new(Progress { event, submitted: Default::default() });
        self.queues.lock().unwrap_or_else(|e| e.into_inner()).push(p.clone());
        Ok(p)
    }

    /// How far each queue has submitted, for the queues with work still running.
    fn running(&self) -> Vec<(Arc<Progress>, u64)> {
        self.queues
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|p| (p.clone(), p.submitted.load(Ordering::Acquire)))
            .filter(|(p, v)| *v > p.event.signaledValue())
            .collect()
    }

    /// Takes a freed allocation out of the set once no work can still use it: after
    /// [`RETIRE_AFTER`] and [`RETIRE_AFTER_PRESENTS`], then once every queue has finished what it
    /// had submitted by then.
    /// Windows behaves alike: games that free memory a little early get away with it there.
    fn retire(&self, allocation: Allocation) {
        let after = std::time::Instant::now() + RETIRE_AFTER;
        let after_presents = self.presents.load(Ordering::Acquire) + RETIRE_AFTER_PRESENTS;
        self.retired.lock().unwrap_or_else(|e| e.into_inner()).push(Retired { allocation, after, after_presents, pending: None });
        self.sweep();
    }

    /// Removes retired allocations the GPU is done with.
    fn sweep(&self) {
        let mut retired = self.retired.lock().unwrap_or_else(|e| e.into_inner());
        if retired.is_empty() {
            return;
        }
        let now = std::time::Instant::now();
        let presents = self.presents.load(Ordering::Acquire);
        let mut running = None;
        let _held = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        retired.retain_mut(|r| {
            if r.pending.is_none() {
                if now < r.after || presents < r.after_presents {
                    return true;
                }
                r.pending = Some(running.get_or_insert_with(|| self.running()).clone());
            }
            let done = r.pending.as_ref().is_some_and(|p| p.iter().all(|(q, v)| q.event.signaledValue() >= *v));
            if done && !matches!(r.allocation, Allocation::Placed(_)) {
                self.set.removeAllocation(r.allocation.as_allocation());
                self.dirty.store(true, Ordering::Release);
            }
            !done
        });
    }

    pub(crate) fn commit_if_dirty(&self) {
        self.sweep();
        // `DOORS_D3D12_COUNT_OBJECTS=1`: the set's size every 30 s (debugging leaks).
        static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ON.get_or_init(|| std::env::var_os("DOORS_D3D12_COUNT_OBJECTS").is_some_and(|v| v == "1")) {
            let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
            if last.is_none_or(|t| t.elapsed() > std::time::Duration::from_secs(30)) {
                *last = Some(std::time::Instant::now());
                let retired = self.retired.lock().unwrap_or_else(|e| e.into_inner()).len();
                let _held = self.lock.lock().unwrap_or_else(|e| e.into_inner());
                unsupported!(
                    "debug: residency at {:?}: {} allocations, {} MB, {retired} retired waiting",
                    std::time::SystemTime::now(),
                    self.set.allocationCount(),
                    self.set.allocatedSize() >> 20
                );
            }
        }
        // Locked before `dirty` is read: a thread that finds it clean must know the commit that
        // cleaned it has finished, or its work runs before its memory is resident.
        let _held = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.dirty.swap(false, Ordering::AcqRel) {
            let t = std::time::Instant::now();
            self.set.commit();
            self.commits.fetch_add(1, Ordering::AcqRel);
            let took = t.elapsed();
            if took > std::time::Duration::from_millis(5) {
                unsupported!(
                    "debug: residency commit took {} ms ({} allocations, {} MB)",
                    took.as_millis(),
                    self.set.allocationCount(),
                    self.set.allocatedSize() >> 20
                );
            }
        }
    }

    pub(crate) fn set(&self) -> &ProtocolObject<dyn MTLResidencySet> {
        &self.set
    }

    /// Allocations in the set.
    #[cfg(test)]
    pub(crate) fn count(&self) -> usize {
        let _held = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.set.allocationCount()
    }
}

/// An allocation's place in the residency set, given up when the last thing using the
/// allocation (its object, clones, views) goes. A residency set keeps what it holds alive, so
/// without this nothing a game frees would ever be.
pub(crate) struct Resident {
    residency: std::sync::Arc<Residency>,
    /// Taken when it's retired.
    allocation: Option<Allocation>,
}

#[derive(Clone)]
pub(crate) enum Allocation {
    Buffer(Retained<ProtocolObject<dyn MTLBuffer>>),
    Texture(Retained<ProtocolObject<dyn objc2_metal::MTLTexture>>),
    Heap(Retained<ProtocolObject<dyn objc2_metal::MTLHeap>>),
    Structure(Retained<ProtocolObject<dyn objc2_metal::MTLAccelerationStructure>>),
    Functions(Retained<ProtocolObject<dyn objc2_metal::MTLVisibleFunctionTable>>),
    /// One in a heap that's resident itself: only kept alive.
    Placed(Retained<ProtocolObject<dyn objc2_metal::MTLAccelerationStructure>>),
}

impl Allocation {
    fn as_allocation(&self) -> &ProtocolObject<dyn objc2_metal::MTLAllocation> {
        match self {
            Allocation::Buffer(b) => ProtocolObject::from_ref(&**b),
            Allocation::Texture(t) => ProtocolObject::from_ref(&**t),
            Allocation::Heap(h) => ProtocolObject::from_ref(&**h),
            Allocation::Functions(t) => ProtocolObject::from_ref(&**t),
            Allocation::Structure(s) | Allocation::Placed(s) => ProtocolObject::from_ref(&**s),
        }
    }
}

impl Resident {
    pub(crate) fn new(residency: &std::sync::Arc<Residency>, allocation: Allocation) -> std::sync::Arc<Self> {
        if !matches!(allocation, Allocation::Placed(_)) {
            residency.add(allocation.as_allocation());
        }
        std::sync::Arc::new(Self { residency: residency.clone(), allocation: Some(allocation) })
    }
}

impl Drop for Resident {
    fn drop(&mut self) {
        // `DOORS_D3D12_KEEP_RESIDENT=1`: a debugging switch keeping everything resident (and
        // so alive) for good, as Doors did before freeing worked.
        // `DOORS_D3D12_KEEP_RESIDENT`, a debugging switch: `1` keeps everything resident (and so
        // allocated) for good; `2` takes it out of the set but never frees it (residency
        // versus reuse).
        static KEEP: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let keep = *KEEP.get_or_init(|| match std::env::var("DOORS_D3D12_KEEP_RESIDENT").as_deref() {
            Ok("1") => 1,
            Ok("2") => 2,
            _ => 0,
        });
        if keep == 1 {
            // The set keeps it alive.
            return;
        }
        if let Some(allocation) = self.allocation.take() {
            if keep == 2 {
                std::mem::forget(allocation.clone());
            }
            self.residency.retire(allocation);
        }
    }
}

// SAFETY: Metal allocations may be used and released from any thread; the set is locked.
unsafe impl Send for Resident {}
unsafe impl Sync for Resident {}

/// `ID3D12CommandAllocator`: the memory lists record into (Metal's command allocator, and the
/// ring of root arguments and draw parameters), which the GPU reads until the work completes.
/// D3D12 lets one list move between allocators, and one allocator serve many lists in turn.
#[derive(Clone)]
pub struct Allocator {
    state: Arc<Mutex<AllocatorState>>,
}

pub(crate) struct AllocatorState {
    mtl: Retained<ProtocolObject<dyn MTL4CommandAllocator>>,
    /// Absent while a list records into it.
    ring: Option<Ring>,
    recording: bool,
}

// SAFETY: the Metal allocator is only reset or begun under the mutex, by one list at a time.
unsafe impl Send for AllocatorState {}

impl Allocator {
    /// `ID3D12CommandAllocator::Reset`. False while a list is recording into it (D3D12's
    /// E_FAIL). The GPU must be done with the memory, which D3D12 leaves to the app.
    pub fn reset(&self) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.recording {
            return false;
        }
        state.mtl.reset();
        if let Some(r) = state.ring.as_mut() {
            r.reset();
        }
        true
    }
}

/// The ring a recording list holds.
pub(crate) fn ring(r: &mut Option<Ring>) -> &mut Ring {
    r.as_mut().expect("a list records into its allocator's ring")
}

/// Per-list upload memory for root-argument snapshots and draw parameters: bump-allocated in
/// 1 MB shared chunks, more chunks added when a long list fills one, all reused after `Reset`.
pub(crate) struct Ring {
    pub(crate) device: Retained<ProtocolObject<dyn MTLDevice>>,
    residency: std::sync::Arc<Residency>,
    /// Each chunk with its CPU pointer, length and GPU address, cached: a push happens per draw,
    /// and asking Metal for these each time costs more than the copy.
    chunks: Vec<Chunk>,
    /// The chunk being filled, and how far.
    current: usize,
    used: usize,
}

struct Chunk {
    _resident: std::sync::Arc<Resident>,
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    cpu: *mut u8,
    len: usize,
    gpu: u64,
}

impl Ring {
    fn new(device: &Device) -> Result<Self> {
        let mut ring = Self {
            device: device.device.clone(),
            residency: device.residency.clone(),
            chunks: Vec::new(),
            current: 0,
            used: 0,
        };
        ring.add_chunk(ROOT_RING_BYTES)?;
        Ok(ring)
    }

    fn add_chunk(&mut self, len: usize) -> Result<()> {
        let options = MTLResourceOptions::StorageModeShared
            | MTLResourceOptions::CPUCacheModeWriteCombined
            | MTLResourceOptions::HazardTrackingModeUntracked;
        let chunk = self.device.newBufferWithLength_options(len, options).ok_or(Error::Create("root argument ring"))?;
        let (cpu, gpu) = (chunk.contents().cast::<u8>().as_ptr(), chunk.gpuAddress());
        let resident = Resident::new(&self.residency, Allocation::Buffer(chunk.clone()));
        // Committed now: this can happen mid-recording, after the device last committed.
        self.residency.commit_if_dirty();
        self.chunks.push(Chunk { _resident: resident, buffer: chunk, cpu, len, gpu });
        Ok(())
    }

    /// Where `len` bytes at `align` go: in the current chunk, else the next one big enough
    /// (allocating one if none is).
    fn place(&mut self, len: usize, align: usize) -> usize {
        let mut at = self.used.next_multiple_of(align);
        while at + len > self.chunks[self.current].len {
            self.current += 1;
            if self.current == self.chunks.len() {
                self.add_chunk(ROOT_RING_BYTES.max(len)).expect("another root argument chunk");
            }
            at = 0;
        }
        self.used = at + len;
        at
    }

    /// Copies `bytes` into the ring and returns their GPU address.
    pub(crate) fn push(&mut self, bytes: &[u8], align: usize) -> u64 {
        let at = self.place(bytes.len(), align);
        let chunk = &self.chunks[self.current];
        // SAFETY: shared memory valid for `len` bytes; `place` put `at + bytes.len()` inside it,
        // past everything the GPU will read from earlier pushes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), chunk.cpu.add(at), bytes.len()) };
        chunk.gpu + at as u64
    }

    /// Space for the GPU to write, nothing copied in.
    pub(crate) fn alloc(&mut self, len: usize, align: usize) -> u64 {
        let at = self.place(len, align);
        self.chunks[self.current].gpu + at as u64
    }

    /// Space for the GPU to copy into and out of: the buffer, where in it, and its GPU address.
    pub(crate) fn alloc_buffer(&mut self, len: usize, align: usize) -> (Retained<ProtocolObject<dyn MTLBuffer>>, usize, u64) {
        let at = self.place(len, align);
        let chunk = &self.chunks[self.current];
        (chunk.buffer.clone(), at, chunk.gpu + at as u64)
    }

    fn reset(&mut self) {
        self.current = 0;
        self.used = 0;
    }
}

/// A compute PSO. Cloning shares the Metal object.
#[derive(Clone)]
pub struct Pipeline {
    pub(crate) state: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    /// What breadcrumbs call it ([`crate::breadcrumbs`]): which shader it runs.
    pub label: Option<Arc<str>>,
    /// `[numthreads]`, for indirect dispatches (where only thread-group counts come from the GPU).
    pub(crate) threadgroup: Option<[u32; 3]>,
}

impl Pipeline {
    pub(crate) fn from_state(
        state: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        threadgroup: Option<[u32; 3]>,
    ) -> Self {
        Self { state, threadgroup, label: None }
    }
}

pub struct Fence {
    event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
}

impl Fence {
    /// `GetCompletedValue`.
    pub fn completed(&self) -> u64 {
        self.event.signaledValue()
    }

    /// `ID3D12Fence::Signal`: sets the value from the CPU.
    pub fn set(&self, value: u64) {
        crate::watchdog::signals(None, &self.event, value);
        self.event.setSignaledValue(value);
    }

    /// `SetEventOnCompletion` + wait: blocks the CPU until the fence reaches `value`.
    pub fn wait(&self, value: u64, timeout: Duration) -> bool {
        self.event.waitUntilSignaledValue_timeoutMS(value, timeout.as_millis().try_into().unwrap_or(u64::MAX))
    }
}

// SAFETY: a list's command buffer and encoders are used by one thread at a time, which D3D12
// requires of command lists too; Metal allows encoding a command buffer from any one thread.
// The ring's raw pointers point into its own shared buffers.
unsafe impl Send for CommandList {}

/// How many timestamps a command list's command buffer takes before it is replaced (each leaves
/// a marker of a few dozen bytes in it until the object is released).
pub(crate) const TIMESTAMPS_PER_BUFFER: u32 = 1024;

pub struct CommandList {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    /// The allocator being recorded into (D3D12's: its memory outlives the list's recording,
    /// as the GPU reads it until the work completes).
    allocator: Arc<Mutex<AllocatorState>>,
    /// The allocator of a list made without one ([`Device::command_list`]).
    own: Option<Allocator>,
    buffer: Retained<ProtocolObject<dyn MTL4CommandBuffer>>,
    /// Timestamps written into `buffer` since it was made. Metal keeps a marker for each in the
    /// command buffer for as long as the object lives, reused or not, so a list that writes
    /// them every frame gets a fresh command buffer now and then ([`TIMESTAMPS_PER_BUFFER`]).
    pub(crate) timestamps: u32,
    /// `DOORS_D3D12_PASS_STATS`: the open pass's attachments, and the last pass ended (its
    /// attachments and where), to spot passes split and reopened on the same targets.
    pub(crate) pass_key: u64,
    pub(crate) last_end: Option<(u64, &'static std::panic::Location<'static>)>,
    pub(crate) table: Retained<ProtocolObject<dyn MTL4ArgumentTable>>,
    pub(crate) compute: Option<Retained<ProtocolObject<dyn MTL4ComputeCommandEncoder>>>,
    open: bool,
    /// Shadow state: games re-set identical roots and pipelines constantly, and filtering those
    /// here is far cheaper than a trip into Metal.
    roots: [u64; ROOT_SLOTS],
    /// The compute PSO, kept across the encoders D3D12 doesn't see (a draw or copy in between
    /// ends Metal's compute encoder; the next one gets the PSO again).
    pub(crate) pipeline: Option<Pipeline>,
    /// The last ray tracing pipeline set, which `pipeline` may be.
    pub(crate) rays: Option<Arc<crate::rays::RayPipeline>>,
    /// Compute and graphics root arguments, kept apart as D3D12 keeps them.
    root_args: [RootArgs; 2],
    /// The sampler heap set.
    sampler_heap: u64,
    /// Where each dispatch's or draw's root arguments are snapshotted, so later changes don't
    /// reach work already recorded.
    /// The recording allocator's ring, taken while recording and given back at `Close`.
    pub(crate) ring: Option<Ring>,
    /// `IASetIndexBuffer`: GPU address, length in bytes, index type.
    pub(crate) index: Option<(u64, usize, objc2_metal::MTLIndexType)>,
    /// The bound graphics pipeline's vertex shader reads draw parameters (vertex/instance IDs).
    pub(crate) draw_params: bool,
    /// `SetPredication`: the predicate's GPU address and how it reads ([`crate::indirect`]'s
    /// count modes: 1 skips work when it is zero, 2 when it isn't).
    pub(crate) predicate: Option<(u64, u32)>,
    /// `SOSetTargets`.
    pub(crate) stream: crate::stream_out::StreamState,
    pub(crate) statistics: crate::query::Statistics,
    pub(crate) render: Option<Retained<ProtocolObject<dyn MTL4RenderCommandEncoder>>>,
    pub(crate) render_table: Retained<ProtocolObject<dyn MTL4ArgumentTable>>,
    /// The fragment stage's own, for pixel shaders with rasterizer-ordered views. Made for the
    /// first one a list draws with.
    pub(crate) ordered: Option<Retained<ProtocolObject<dyn MTL4ArgumentTable>>>,
    /// `IASetPrimitiveTopology`.
    pub(crate) primitive: objc2_metal::MTLPrimitiveType,
    /// Render targets, pending clears and the encoder state D3D12 keeps across passes.
    pub(crate) graphics: crate::graphics::GraphicsState,
    pub(crate) barrier: crate::barrier::BarrierState,
    internal: InternalCell,
    pub(crate) structures: Arc<crate::acceleration::Structures>,
    residency: Arc<Residency>,
    pub(crate) clears: crate::clear::Clears,
    pub(crate) resolves: crate::resolve::Resolves,
    /// This recording's breadcrumbs, when they're on.
    pub(crate) crumbs: Option<Arc<crate::breadcrumbs::Crumbs>>,
}

/// Which root arguments a call sets: `SetComputeRoot*` or `SetGraphicsRoot*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bind {
    Compute = 0,
    Graphics = 1,
}

/// Doors' own shaders, compiled from MSL once per device.
pub(crate) struct Internal {
    pub(crate) library: Retained<ProtocolObject<dyn MTLLibrary>>,
    /// `ExecuteIndirect` argument preparation ([`crate::indirect::KERNEL`]).
    pub(crate) indirect: Pipeline,
}

pub(crate) type InternalCell = std::sync::Arc<std::sync::OnceLock<std::result::Result<Internal, String>>>;

fn compile_internal(device: &ProtocolObject<dyn MTLDevice>) -> std::result::Result<Internal, String> {
    let source = [crate::indirect::KERNEL, crate::clear::SHADERS, crate::present::SHADERS, crate::copy::SHADERS, crate::resolve::SHADERS, crate::acceleration::KERNELS].join("\n");
    let library = device
        .newLibraryWithSource_options_error(&NSString::from_str(&source), None)
        .map_err(|e| e.localizedDescription().to_string())?;
    let function = library.newFunctionWithName(&NSString::from_str("doors_indirect")).ok_or("no doors_indirect")?;
    let state = device.newComputePipelineStateWithFunction_error(&function).map_err(|e| e.localizedDescription().to_string())?;
    Ok(Internal { library, indirect: Pipeline { state, threadgroup: None, label: None } })
}

/// One set of root arguments: a converted shader's top-level argument buffer, as set so far.
#[derive(Default)]
struct RootArgs {
    bytes: Vec<u8>,
    /// Changed since the last dispatch or draw saw them.
    dirty: bool,
    /// Where the latest snapshot is.
    at: u64,
    /// Sampler tables bound a second time ([`crate::shader::RootLayout::twins`]).
    twins: Vec<(u32, u32)>,
}

impl CommandList {
    #[track_caller]
    pub(crate) fn compute(&mut self) -> &ProtocolObject<dyn MTL4ComputeCommandEncoder> {
        // D3D12 allows dispatches between draws; Metal needs the render pass closed first, and
        // the dispatch may read targets with clears still pending.
        self.flush_clears();
        self.end_render_pass();
        // Compute work and copies may write a discarded texture: its next pass must load it.
        self.graphics.discards.clear();
        if self.compute.is_none() {
            let enc = self.buffer.computeCommandEncoder().expect("compute encoder on an open command buffer");
            enc.setArgumentTable(Some(&self.table));
            if let Some(p) = &self.pipeline {
                enc.setComputePipelineState(&p.state);
            }
            self.barrier.begin(&*enc, false);
            self.compute = Some(enc);
            if self.crumbs.is_some() {
                let at = std::panic::Location::caller();
                self.crumb(|| format!("opened at {}:{}", at.file().rsplit('/').next().unwrap_or(""), at.line()));
            }
        }
        self.compute.as_deref().expect("just set")
    }

    /// `SetPipelineState` for a compute PSO.
    pub fn set_pipeline(&mut self, pipeline: &Pipeline) {
        if self.pipeline.as_ref().is_some_and(|p| std::ptr::eq(&*p.state, &*pipeline.state)) {
            return;
        }
        self.pipeline = Some(pipeline.clone());
        // An open encoder gets it now; a new one gets it when it opens.
        if let Some(enc) = &self.compute {
            enc.setComputePipelineState(&pipeline.state);
        }
    }

    /// `SetComputeRootUnorderedAccessView` / `…ConstantBufferView` / `…ShaderResourceView`:
    /// just a GPU address in the argument table, no descriptor translation.
    pub fn set_root_address(&mut self, slot: usize, gpu_address: u64) {
        assert!(slot < ROOT_SLOTS, "root slot {slot} out of range");
        if std::mem::replace(&mut self.roots[slot], gpu_address) == gpu_address && gpu_address != 0 {
            return;
        }
        // SAFETY: `slot` is within the table's buffer bind count; the address comes from a
        // resident buffer (D3D12 makes the app responsible for it staying alive).
        unsafe { self.table.setAddress_atIndex(gpu_address, slot) };
    }

    /// What [`CommandList::set_root_address`] last set.
    pub(crate) fn root_address(&self, slot: usize) -> u64 {
        self.roots[slot]
    }

    /// `SetComputeRootSignature`: root arguments start over, sized for the signature's layout.
    pub fn set_root_layout(&mut self, size: usize) {
        self.set_root_layout_for(Bind::Compute, size);
    }

    /// `SetComputeRoot32BitConstants` at the parameter's offset (from its `RootLayout`), plus
    /// `dest_offset` values.
    pub fn set_root_constants(&mut self, offset: u32, dest_offset: u32, values: &[u32]) {
        self.set_root_constants_for(Bind::Compute, offset, dest_offset, values);
    }

    /// `SetComputeRoot{Constant,Shader}BufferView` / `…UnorderedAccessView` (a GPU address) and
    /// `SetComputeRootDescriptorTable` (a descriptor heap address), at the parameter's offset.
    pub fn set_root_argument_address(&mut self, offset: u32, gpu_address: u64) {
        self.set_root_argument_address_for(Bind::Compute, offset, gpu_address);
    }

    /// `Set{Compute,Graphics}RootSignature`.
    pub fn set_root_layout_for(&mut self, bind: Bind, size: usize) {
        let args = &mut self.root_args[bind as usize];
        args.bytes.clear();
        args.bytes.resize(size, 0);
        args.twins.clear();
        args.dirty = true;
    }

    /// The second bindings a root signature's layout has, once it's set.
    pub(crate) fn set_root_twins(&mut self, bind: Bind, layout: &crate::shader::RootLayout) {
        let args = &mut self.root_args[bind as usize];
        args.twins.extend(&layout.twins);
        if let Some(at) = layout.heap_twin {
            // Shaders that index the sampler heap: it's set before the root signature.
            let at = at as usize;
            args.bytes[at..at + 8].copy_from_slice(&self.sampler_heap.to_le_bytes());
        }
    }

    /// `Set{Compute,Graphics}Root32BitConstants`.
    pub fn set_root_constants_for(&mut self, bind: Bind, offset: u32, dest_offset: u32, values: &[u32]) {
        let args = &mut self.root_args[bind as usize];
        let at = (offset + 4 * dest_offset) as usize;
        // No allocation: this runs for every per-object constant change.
        for (dst, v) in args.bytes[at..at + 4 * values.len()].as_chunks_mut::<4>().0.iter_mut().zip(values) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
        args.dirty = true;
    }

    /// Root descriptors and descriptor tables for compute or graphics.
    pub fn set_root_argument_address_for(&mut self, bind: Bind, offset: u32, gpu_address: u64) {
        let args = &mut self.root_args[bind as usize];
        let at = offset as usize;
        args.bytes[at..at + 8].copy_from_slice(&gpu_address.to_le_bytes());
        for (_, twin) in args.twins.iter().filter(|(of, _)| *of == offset) {
            let at = *twin as usize;
            args.bytes[at..at + 8].copy_from_slice(&gpu_address.to_le_bytes());
        }
        args.dirty = true;
    }

    /// Copies `bind`'s root arguments for the next dispatch or draw when they changed, and
    /// returns where they are now.
    pub(crate) fn snapshot_root_arguments(&mut self, bind: Bind) -> Option<u64> {
        let args = &mut self.root_args[bind as usize];
        if !args.dirty || args.bytes.is_empty() {
            return None;
        }
        args.dirty = false;
        args.at = ring(&mut self.ring).push(&args.bytes, 64);
        Some(args.at)
    }

    /// The GPU address of `bind`'s root arguments as they stand now (snapshotting them if they
    /// changed), and their size. `None` with no root signature set.
    /// The root arguments as set now (debugging).
    pub(crate) fn root_bytes(&self, bind: Bind) -> &[u8] {
        &self.root_args[bind as usize].bytes
    }

    pub(crate) fn current_root_arguments(&mut self, bind: Bind) -> Option<(u64, usize)> {
        self.snapshot_root_arguments(bind);
        let args = &self.root_args[bind as usize];
        (!args.bytes.is_empty()).then_some((args.at, args.bytes.len()))
    }

    pub(crate) fn flush_root_arguments(&mut self) {
        if let Some(address) = self.snapshot_root_arguments(Bind::Compute) {
            self.set_root_address(TOP_LEVEL_SLOT, address);
        }
    }

    /// Ends the open render pass, if any.
    #[track_caller]
    pub fn end_render_pass(&mut self) {
        if self.render.is_some() && crate::pass_stats::enabled() {
            let at = std::panic::Location::caller();
            crate::pass_stats::ended(at);
            self.last_end = Some((self.pass_key, at));
        }
        if self.crumbs.is_some() && self.render.is_some() {
            self.crumb_encoder_end();
        }
        self.settle_stores();
        if let Some(enc) = self.render.take() {
            enc.endEncoding();
        }
    }

    /// Doors' internal shaders, waiting for the background compile if it's still running.
    pub(crate) fn internal(&self) -> Option<&Internal> {
        match self.internal.get_or_init(|| compile_internal(&self.device)) {
            Ok(i) => Some(i),
            Err(e) => {
                crate::unsupported!("Doors' internal shaders failed to compile: {e}");
                None
            }
        }
    }

    pub(crate) fn metal_device(&self) -> &Retained<ProtocolObject<dyn MTLDevice>> {
        &self.device
    }

    /// Keeps an allocation (and has it resident, if it isn't in a heap that is) while the guard
    /// lives, and as long after as work may use it.
    pub(crate) fn placed(&self, allocation: Allocation) -> Arc<Resident> {
        Resident::new(&self.residency, allocation)
    }

    pub(crate) fn compute_encoder(&self) -> Option<&ProtocolObject<dyn MTL4ComputeCommandEncoder>> {
        self.compute.as_deref()
    }

    pub(crate) fn command_buffer(&self) -> &ProtocolObject<dyn MTL4CommandBuffer> {
        &self.buffer
    }

    pub(crate) fn end_compute(&mut self) {
        if self.crumbs.is_some() && self.compute.is_some() {
            self.crumb_encoder_end();
        }
        if let Some(enc) = self.compute.take() {
            enc.endEncoding();
        }
    }

    /// `Dispatch(x, y, z)`: thread-group counts, as D3D12 gives them, with the bound pipeline's
    /// `[numthreads]`.
    pub fn dispatch_groups(&mut self, groups: [u32; 3]) {
        if self.predicate.is_some() && self.predicated(crate::indirect::IndirectArgument::Dispatch, &groups) {
            return;
        }
        let Some([x, y, z]) = self.pipeline.as_ref().and_then(|p| p.threadgroup) else {
            invalid!("Dispatch with no compute pipeline (or one of unknown [numthreads])");
            return;
        };
        trace!("Dispatch({groups:?})");
        self.statistics.dispatched(groups, [x, y, z]);
        self.flush_root_arguments();
        let size = |v: [u32; 3]| MTLSize { width: v[0] as usize, height: v[1] as usize, depth: v[2] as usize };
        self.compute().dispatchThreadgroups_threadsPerThreadgroup(size(groups), size([x, y, z]));
        let label = self.pipeline.as_ref().and_then(|p| p.label.clone());
        self.crumb(|| format!("Dispatch({groups:?}) of {}", label.as_deref().unwrap_or("?")));
    }

    /// `SetDescriptorHeaps`: the heaps SM 6.6 shaders index directly (`ResourceDescriptorHeap`),
    /// for compute and graphics alike. Zero leaves a heap unchanged.
    pub fn set_descriptor_heaps(&mut self, views: u64, samplers: u64) {
        if samplers != 0 {
            self.sampler_heap = samplers;
        }
        for (slot, address) in [(crate::shader::VIEW_HEAP_SLOT, views), (crate::shader::SAMPLER_HEAP_SLOT, samplers)] {
            if address != 0 {
                self.set_root_address(slot, address);
                for table in [Some(&self.render_table), self.ordered.as_ref()].into_iter().flatten() {
                    // SAFETY: a heap's GPU address; resident.
                    unsafe { table.setAddress_atIndex(address, slot) };
                }
            }
        }
    }

    /// `Dispatch`, in threads (D3D12 counts thread groups; see [`CommandList::dispatch_groups`]).
    pub fn dispatch(&mut self, threads: [usize; 3], group: [usize; 3]) {
        trace!("Dispatch(threads {threads:?}, group {group:?})");
        self.flush_root_arguments();
        let size = |v: [usize; 3]| MTLSize { width: v[0], height: v[1], depth: v[2] };
        self.compute().dispatchThreads_threadsPerThreadgroup(size(threads), size(group));
        self.crumb(|| format!("Dispatch(threads {threads:?})"));
    }

    /// Still recording (not closed).
    pub fn is_open(&self) -> bool {
        self.open
    }

    /// `Close`.
    pub fn close(&mut self) {
        if !self.open {
            return;
        }
        self.flush_clears();
        self.end_render_pass();
        self.end_compute();
        self.open = false;
        self.buffer.endCommandBuffer();
        let mut state = self.allocator.lock().unwrap_or_else(|e| e.into_inner());
        state.ring = self.ring.take();
        state.recording = false;
    }

    /// `ID3D12CommandAllocator::Reset` + `ID3D12GraphicsCommandList::Reset` for a list with its
    /// own allocator: reuses the same memory for the next frame. The GPU must be done with it
    /// (wait on a fence first).
    pub fn reset(&mut self) {
        self.close();
        let own = self.own.take().expect("reset() is for lists made by Device::command_list");
        own.reset();
        self.reset_with(&own);
        self.own = Some(own);
    }

    /// `ID3D12GraphicsCommandList::Reset(allocator)`: closes the list if open and starts
    /// recording into `allocator`. False if another list is recording into it.
    pub fn reset_with(&mut self, allocator: &Allocator) -> bool {
        self.close();
        let mut state = allocator.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.recording {
            return false;
        }
        state.recording = true;
        self.ring = state.ring.take();
        if self.timestamps >= TIMESTAMPS_PER_BUFFER
            && let Some(fresh) = self.device.newCommandBuffer()
        {
            // The old one may still be running on the GPU: released a little later.
            crate::later::drop_later(std::mem::replace(&mut self.buffer, fresh));
            self.timestamps = 0;
        }
        self.buffer.beginCommandBufferWithAllocator(&state.mtl);
        if crate::breadcrumbs::enabled() {
            self.crumbs = crate::breadcrumbs::Crumbs::new(&self.device);
        }
        drop(state);
        self.allocator = allocator.state.clone();
        self.open = true;
        self.barrier = Default::default();
        self.initial_state();
        true
    }

    /// `ClearState`: the state of a list just reset, with what it recorded kept.
    pub fn clear_state(&mut self) {
        self.flush_clears();
        self.end_render_pass();
        self.end_compute();
        self.initial_state();
    }

    /// No targets, pipeline or bound buffers.
    fn initial_state(&mut self) {
        self.roots = [0; ROOT_SLOTS];
        self.pipeline = None;
        self.rays = None;
        self.root_args = [RootArgs::default(), RootArgs::default()];
        self.graphics = Default::default();
        self.index = None;
        self.draw_params = false;
        self.ordered = None;
        self.predicate = None;
        self.stream = Default::default();
        self.statistics = Default::default();
        self.primitive = objc2_metal::MTLPrimitiveType::Triangle;
    }
}

impl Drop for CommandList {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DOUBLE: &str = r"
        #include <metal_stdlib>
        using namespace metal;
        kernel void double_it(device float *data [[buffer(0)]], uint i [[thread_position_in_grid]]) {
            data[i] *= 2.0f;
        }";

    fn device() -> Option<Device> {
        match Device::new() {
            Ok(d) => Some(d),
            Err(Error::NoDevice | Error::NoMetal4) => {
                eprintln!("skipping: no Metal 4 GPU");
                None
            }
            Err(e) => panic!("{e}"),
        }
    }

    #[test]
    fn video_memory_leaves_room_for_the_game() {
        let gb = |n: u64| n << 30;
        for (ram, recommended, want) in [(8, 5, 3), (16, 11, 6), (24, 17, 14), (32, 25, 22), (128, 107, 107), (16, 0, 6)] {
            assert_eq!(super::share_for_video(gb(ram), gb(recommended)), gb(want), "{ram} GB");
        }
    }

    #[test]
    fn runs_d3d12_style_work_on_the_gpu() {
        let Some(dev) = device() else { return };
        let n = 1 << 20;
        let buf = dev.buffer(n * 4, Storage::Shared).unwrap();
        // SAFETY: the GPU isn't using the buffer yet.
        let data = unsafe { buf.map::<f32>() }.unwrap();
        for (i, v) in data.iter_mut().enumerate() {
            *v = i as f32;
        }
        let pipeline = dev.compute_pipeline(DOUBLE, "double_it").unwrap();
        let fence = dev.fence(0).unwrap();

        let mut list = dev.command_list().unwrap();
        list.set_pipeline(&pipeline);
        list.set_root_address(0, buf.gpu_address());
        list.dispatch([n, 1, 1], [256, 1, 1]);
        list.uav_barrier();
        list.dispatch([n, 1, 1], [256, 1, 1]); // must see the first dispatch's writes
        list.close();
        dev.execute(&[&list]);
        dev.signal(&fence, 1);
        assert!(fence.wait(1, Duration::from_secs(5)), "GPU didn't finish");
        assert_eq!(fence.completed(), 1);
        assert!(data.iter().enumerate().all(|(i, &v)| v == i as f32 * 4.0), "wrong results");

        // Frame 2: same allocator and list, reset after the fence.
        list.reset();
        list.set_pipeline(&pipeline);
        list.set_root_address(0, buf.gpu_address());
        list.dispatch([n, 1, 1], [256, 1, 1]);
        list.close();
        dev.execute(&[&list]);
        dev.signal(&fence, 2);
        assert!(fence.wait(2, Duration::from_secs(5)));
        assert_eq!(data[12345], 12345.0 * 8.0);
    }

    #[test]
    fn gpu_side_wait_orders_queue_work() {
        let Some(dev) = device() else { return };
        let gate = dev.fence(0).unwrap();
        let done = dev.fence(0).unwrap();
        dev.gpu_wait(&gate, 1);
        dev.signal(&done, 1);
        assert!(!done.wait(1, Duration::from_millis(100)), "queue must wait for the gate");
        gate.event.setSignaledValue(1); // the CPU opens the gate
        assert!(done.wait(1, Duration::from_secs(5)));
    }

    #[test]
    fn private_buffers_are_not_mappable() {
        let Some(dev) = device() else { return };
        let buf = dev.buffer(4096, Storage::Private).unwrap();
        assert!(buf.gpu_address() != 0);
        // SAFETY: never dereferenced; Private returns None.
        assert!(unsafe { buf.map::<u8>() }.is_none());
    }

    /// D3D12's allocator rules: one recording list per allocator, no reset while recording,
    /// and a list moving to another allocator while the first one's work is still in flight.
    #[test]
    fn allocators_follow_d3d12_rules() {
        let dev = match Device::new() {
            Ok(d) => d,
            Err(Error::NoDevice | Error::NoMetal4) => return,
            Err(e) => panic!("{e}"),
        };
        let pipeline = dev.compute_pipeline(DOUBLE, "double_it").unwrap();
        let buf = dev.buffer(256 * 4, Storage::Shared).unwrap();
        // SAFETY: the GPU isn't using it yet.
        unsafe { buf.map::<f32>() }.unwrap().fill(1.0);
        let (a, b) = (dev.allocator().unwrap(), dev.allocator().unwrap());
        let mut list = dev.command_list_with(&a).unwrap();
        assert!(!a.reset(), "no reset while a list records into it");
        assert!(dev.command_list_with(&a).is_err(), "one recording list per allocator");
        list.set_pipeline(&pipeline);
        list.set_root_address(0, buf.gpu_address());
        list.dispatch([256, 1, 1], [64, 1, 1]);
        list.close();
        let fence = dev.fence(0).unwrap();
        dev.execute(&[&list]);
        dev.signal(&fence, 1);
        // Without waiting: the list moves to allocator B while A's work may still run.
        assert!(list.reset_with(&b));
        list.set_pipeline(&pipeline);
        list.set_root_address(0, buf.gpu_address());
        list.dispatch([256, 1, 1], [64, 1, 1]);
        list.close();
        dev.execute(&[&list]);
        dev.signal(&fence, 2);
        assert!(fence.wait(2, Duration::from_secs(5)));
        // SAFETY: the GPU is done.
        assert!(unsafe { buf.map::<f32>() }.unwrap().iter().all(|&v| v == 4.0), "both dispatches ran");
        assert!(a.reset() && b.reset(), "both reset once the work is done");
    }

    #[test]
    fn the_root_argument_ring_grows_and_is_reused() {
        let dev = match Device::new() {
            Ok(d) => d,
            Err(Error::NoDevice | Error::NoMetal4) => return,
            Err(e) => panic!("{e}"),
        };
        let mut ring = Ring::new(&dev).unwrap();
        let pushes = ROOT_RING_BYTES / 64 + 100; // spills into a second chunk
        let mut last = 0;
        for i in 0..pushes {
            let at = ring.push(&(i as u64).to_le_bytes(), 64);
            assert_ne!(at, last);
            last = at;
        }
        assert_eq!(ring.chunks.len(), 2);
        // The spilled pushes landed where their addresses say.
        let chunk = &ring.chunks[1];
        // SAFETY: shared memory the GPU never touched.
        let first = unsafe { std::ptr::read_unaligned(chunk.cpu.cast::<u64>()) };
        assert_eq!(first, (ROOT_RING_BYTES / 64) as u64);
        // A push larger than a chunk gets a chunk of its own size.
        let big = vec![7u8; ROOT_RING_BYTES + 1];
        ring.push(&big, 64);
        assert_eq!(ring.chunks.len(), 3);
        ring.reset();
        for i in 0..pushes {
            ring.push(&(i as u64).to_le_bytes(), 64);
        }
        assert_eq!(ring.chunks.len(), 3, "reset reuses chunks instead of allocating");
        // A big push right after reset skips the 1 MB chunks that can't hold it.
        ring.reset();
        let at = ring.push(&big, 64);
        assert_eq!((ring.chunks.len(), at), (3, ring.chunks[2].gpu), "the big push reuses the big chunk");
    }

    /// Large new memory is resident before the commit that needs it, and freed memory isn't kept
    /// by the thread that saw to that.
    #[test]
    fn new_memory_is_mapped_ahead() {
        use objc2_metal::MTLDevice as _;
        let Ok(dev) = Device::new() else { return };
        let (before, wait) = (dev.device.currentAllocatedSize(), std::time::Duration::from_millis(200));
        let busy = |ahead: bool| {
            // Work in flight, or the commit has nothing to do yet.
            let (gate, fence) = (dev.fence(0).unwrap(), dev.fence(0).unwrap());
            let mut list = dev.command_list().unwrap();
            list.close();
            dev.queue.gpu_wait(&gate, 1);
            dev.queue.execute(&[&list]);
            let buffer = dev.buffer(128 << 20, crate::state::Storage::Private).unwrap();
            if ahead {
                std::thread::sleep(wait);
            }
            let t = std::time::Instant::now();
            dev.queue.commit_residency();
            let took = t.elapsed();
            gate.event.setSignaledValue(1);
            dev.queue.signal(&fence, 1);
            assert!(fence.wait(1, std::time::Duration::from_secs(5)), "GPU didn't finish");
            drop(buffer);
            took
        };
        let took = (0..3).map(|_| busy(true)).min().unwrap();
        eprintln!("committing 128 MB: {:?} at once, {took:?} mapped ahead", (0..3).map(|_| busy(false)).min().unwrap());
        assert!(took < std::time::Duration::from_millis(3), "{took:?}");
        std::thread::sleep(wait);
        dev.queue.commit_residency();
        std::thread::sleep(wait);
        let now = dev.device.currentAllocatedSize();
        assert!(now < before + (100 << 20), "{} MB still allocated", (now - before) >> 20);
    }
}
