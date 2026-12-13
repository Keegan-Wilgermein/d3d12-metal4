//! `ID3D12CommandAllocator` and `ID3D12GraphicsCommandList`.

use std::cell::UnsafeCell;

use doors_d3d12::barrier::Barrier;
use doors_d3d12::clear::UavValue;
use doors_d3d12::copy::{Footprint, Region, Subresource};
use doors_d3d12::graphics::{Rect, Viewport};
use doors_d3d12::metal4::{Allocator as CoreAllocator, Bind, CommandList};

use crate::Call;
use crate::com::{self, Guid, Kind, Object, hr};
use crate::device::Device;
use crate::generated as g;
use crate::pipeline::{self, PipelineState, RootSignature};
use crate::resource::{self, HeapMemory};
use crate::types::{self, *};

pub struct Allocator {
    pub core: CoreAllocator,
    ty: u32,
}

static ALLOCATOR_IIDS: [Guid; 4] = [g::IID_ID3D12OBJECT, g::IID_ID3D12DEVICECHILD, g::IID_ID3D12PAGEABLE, g::IID_ID3D12COMMANDALLOCATOR];

/// `CreateCommandAllocator(type, riid, out)`.
pub fn create_allocator(dev: &Object<Device>, c: &Call) -> u64 {
    let core = match dev.inner.core.allocator() {
        Ok(a) => a,
        Err(_) => return hr::E_OUTOFMEMORY,
    };
    let obj = com::create(
        g::VTBL_ID3D12COMMANDALLOCATOR,
        Kind::Allocator,
        &ALLOCATOR_IIDS,
        Some(&dev.header),
        Allocator { core, ty: c.args[1] as u32 },
    );
    // SAFETY: just created.
    let header = unsafe { &(*obj).header };
    let result = com::query(header, c.args[2], c.args[3]);
    com::release(header);
    result
}

fn allocator<'a>(ptr: u64) -> Option<&'a Object<Allocator>> {
    // SAFETY: an allocator pointer from the game.
    unsafe { com::get::<Allocator>(ptr, Kind::Allocator) }
}

pub struct List {
    state: UnsafeCell<ListState>,
    ty: u32,
}

struct ListState {
    core: CommandList,
    /// The root signatures set, by `Bind`, for their parameter offsets. The game keeps them
    /// alive while recording, as D3D12 requires.
    roots: [*const Object<RootSignature>; 2],
    /// A bundle's commands, kept to replay into the list that executes it ([`Recorded`]).
    recorded: Vec<Recorded>,
}

/// `D3D12_COMMAND_LIST_TYPE_BUNDLE`.
const BUNDLE: u32 = 1;

/// One command recorded into a bundle: its method and arguments, with a copy of the memory
/// its pointer argument named then (the game may reuse that memory before the bundle runs).
#[derive(Clone)]
struct Recorded {
    index: usize,
    args: [u64; 12],
    pointee: Option<(usize, Vec<u8>)>,
}

/// The bundle methods that pass a pointer: which argument, and how many bytes it covers.
fn bundle_pointer(index: usize, a: &[u64; 12]) -> Option<(usize, usize)> {
    Some(match index {
        g::ID3D12GRAPHICSCOMMANDLIST_SETCOMPUTEROOT32BITCONSTANTS | g::ID3D12GRAPHICSCOMMANDLIST_SETGRAPHICSROOT32BITCONSTANTS => {
            (3, a[2] as u32 as usize * 4)
        }
        g::ID3D12GRAPHICSCOMMANDLIST_IASETVERTEXBUFFERS => (3, a[2] as u32 as usize * 16),
        g::ID3D12GRAPHICSCOMMANDLIST_IASETINDEXBUFFER => (1, 16),
        g::ID3D12GRAPHICSCOMMANDLIST_SETDESCRIPTORHEAPS => (2, a[1] as u32 as usize * 8),
        g::ID3D12GRAPHICSCOMMANDLIST_OMSETBLENDFACTOR => (1, 16),
        _ => return None,
    })
}

// SAFETY: D3D12 requires one thread at a time per command list; the state is only touched by
// that thread's calls, and the core list is `Send`.
unsafe impl Send for List {}
unsafe impl Sync for List {}

static LIST_IIDS: [Guid; 12] = [
    g::IID_ID3D12OBJECT,
    g::IID_ID3D12DEVICECHILD,
    g::IID_ID3D12COMMANDLIST,
    g::IID_ID3D12GRAPHICSCOMMANDLIST,
    g::IID_ID3D12GRAPHICSCOMMANDLIST1,
    g::IID_ID3D12GRAPHICSCOMMANDLIST2,
    g::IID_ID3D12GRAPHICSCOMMANDLIST3,
    g::IID_ID3D12GRAPHICSCOMMANDLIST4,
    g::IID_ID3D12GRAPHICSCOMMANDLIST5,
    g::IID_ID3D12GRAPHICSCOMMANDLIST6,
    g::IID_ID3D12GRAPHICSCOMMANDLIST7,
    g::IID_IUNKNOWN,
];

fn hand_list(dev: &Object<Device>, core: CommandList, ty: u32, riid: u64, out: u64) -> u64 {
    let list = List { state: UnsafeCell::new(ListState { core, roots: [std::ptr::null(); 2], recorded: Vec::new() }), ty };
    let obj = com::create(g::VTBL_ID3D12GRAPHICSCOMMANDLIST7, Kind::List, &LIST_IIDS, Some(&dev.header), list);
    // SAFETY: just created.
    let header = unsafe { &(*obj).header };
    let result = com::query(header, riid, out);
    com::release(header);
    result
}

/// `CreateCommandList(node_mask, type, allocator, initial_pso, riid, out)`: open.
pub fn create_list(dev: &Object<Device>, c: &Call) -> u64 {
    let Some(alloc) = allocator(c.args[3]) else { return hr::E_INVALIDARG };
    let mut core = match dev.inner.core.command_list_with(&alloc.inner.core) {
        Ok(l) => l,
        Err(e) => {
            doors_d3d12::invalid!("CreateCommandList: {e}");
            return hr::E_INVALIDARG;
        }
    };
    if let Some(pso) = pipeline::pipeline_state(c.args[4]) {
        bind_pipeline(&mut core, &pso.inner);
    }
    let result = hand_list(dev, core, c.args[2] as u32, c.args[5], c.args[6]);
    if c.args[2] as u32 == BUNDLE && c.args[4] != 0 && result == hr::S_OK {
        // SAFETY: the list just handed out.
        if let Some(l) = unsafe { com::get::<List>(*(c.args[6] as *const u64), Kind::List) } {
            // SAFETY: not yet shared.
            let st = unsafe { &mut *l.inner.state.get() };
            st.recorded.push(initial_pipeline(c.args[4]));
        }
    }
    result
}

/// `CreateCommandList1(node_mask, type, flags, riid, out)`: closed, no allocator yet.
pub fn create_list1(dev: &Object<Device>, c: &Call) -> u64 {
    let mut core = match dev.inner.core.command_list() {
        Ok(l) => l,
        Err(_) => return hr::E_OUTOFMEMORY,
    };
    core.close();
    hand_list(dev, core, c.args[2] as u32, c.args[4], c.args[5])
}

/// The recorded list behind a game's pointer, for `ExecuteCommandLists`.
pub fn core<'a>(ptr: u64) -> Option<&'a CommandList> {
    // SAFETY: a command list pointer; executing reads the list, which isn't recording.
    let l = unsafe { com::get::<List>(ptr, Kind::List) }?;
    // SAFETY: as above.
    Some(unsafe { &(*l.inner.state.get()).core })
}

fn bind_pipeline(core: &mut CommandList, pso: &PipelineState) {
    match pso {
        PipelineState::Graphics(p) => core.set_graphics_pipeline(p),
        PipelineState::Compute(p) => core.set_pipeline(p),
    }
}

fn texture_of<'a>(ptr: u64) -> Option<&'a doors_d3d12::resource::Texture> {
    resource::this(ptr).and_then(|r| r.inner.texture())
}

fn region(ptr: u64) -> Option<Region> {
    // SAFETY: an optional `const D3D12_BOX *`.
    unsafe { types::read::<Box3>(ptr) }.map(|b| Region { left: b.left, top: b.top, front: b.front, right: b.right, bottom: b.bottom, back: b.back })
}

fn rects(count: u64, ptr: u64) -> Vec<Rect> {
    let p = ptr as *const types::Rect;
    if p.is_null() {
        return Vec::new();
    }
    // SAFETY: `count` rects.
    (0..count as usize).map(|i| unsafe { *p.add(i) }).map(|r| Rect { left: r.left, top: r.top, right: r.right, bottom: r.bottom }).collect()
}

/// `CopyTextureRegion(dst, x, y, z, src, box)`.
fn copy_texture_region(core: &mut CommandList, c: &Call) {
    // SAFETY: two `const D3D12_TEXTURE_COPY_LOCATION *`.
    let (Some(dst), Some(src)) = (unsafe { types::read::<TextureCopyLocation>(c.args[1]) }, unsafe { types::read::<TextureCopyLocation>(c.args[5]) })
    else {
        return;
    };
    let at = [c.args[2] as u32, c.args[3] as u32, c.args[4] as u32];
    let box_ = region(c.args[6]);
    let footprint = |l: &TextureCopyLocation| {
        let f = l.PlacedFootprint;
        Footprint { offset: f.Offset, width: f.Footprint.Width, height: f.Footprint.Height, depth: f.Footprint.Depth, row_pitch: f.Footprint.RowPitch }
    };
    let index = |l: &TextureCopyLocation| l.PlacedFootprint.Offset as u32;
    let (Some(dr), Some(sr)) = (resource::this(dst.pResource), resource::this(src.pResource)) else { return };
    match (dst.Type, src.Type) {
        (0, 1) => {
            let (Some(t), Some(b)) = (dr.inner.texture(), sr.inner.buffer()) else { return };
            core.copy_buffer_to_texture(&Subresource::from_index(t, index(&dst)), at, b, &footprint(&src), box_);
        }
        (1, 0) => {
            let (Some(b), Some(t)) = (dr.inner.buffer(), sr.inner.texture()) else { return };
            core.copy_texture_to_buffer(b, &footprint(&dst), &Subresource::from_index(t, index(&src)), box_);
        }
        (0, 0) => {
            let (Some(dt), Some(st)) = (dr.inner.texture(), sr.inner.texture()) else { return };
            core.copy_texture_region(&Subresource::from_index(dt, index(&dst)), at, &Subresource::from_index(st, index(&src)), box_);
        }
        _ => doors_d3d12::invalid!("CopyTextureRegion between two footprints"),
    }
}

/// The memory of the resource an aliasing barrier brings into use.
fn aliased(ptr: u64) -> doors_d3d12::barrier::Aliased {
    match resource::this(ptr).map(|r| &r.inner) {
        None => doors_d3d12::barrier::Aliased::Unknown,
        Some(r) => match (r.texture(), r.buffer()) {
            (Some(t), _) => t.aliased(),
            (_, Some(b)) => b.aliased(),
            _ => doors_d3d12::barrier::Aliased::Unknown,
        },
    }
}

/// What a barrier's resource is, for deciding whether the open render pass survives it.
fn subject(ptr: u64, sub: u32) -> doors_d3d12::barrier::Subject {
    use doors_d3d12::barrier::Subject;
    match resource::this(ptr).map(|r| &r.inner) {
        None => Subject::Unknown,
        Some(r) => match r.texture() {
            Some(t) => Subject::Texture(t.metal() as *const _ as *const () as usize, sub),
            None => Subject::Buffer,
        },
    }
}

fn barriers(core: &mut CommandList, count: u64, ptr: u64) {
    let p = ptr as *const types::ResourceBarrier;
    if p.is_null() {
        return;
    }
    let mut list = Vec::with_capacity(count as usize);
    for i in 0..count as usize {
        // SAFETY: `count` barriers.
        let b = unsafe { *p.add(i) };
        // D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY: the split barrier's end does the work.
        if b.Flags & 1 != 0 {
            continue;
        }
        list.push(match b.Type {
            0 => Barrier::Transition { before: b.StateBefore, after: b.StateAfter, subject: subject(b.pResource, b.Subresource) },
            // The union's second pointer (pResourceAfter) overlays Subresource and StateBefore.
            1 => Barrier::Aliasing { after: aliased(u64::from(b.Subresource) | (u64::from(b.StateBefore) << 32)) },
            _ => Barrier::Uav,
        });
    }
    core.resource_barrier(&list);
}

fn initial_pipeline(pso: u64) -> Recorded {
    let mut args = [0; 12];
    args[1] = pso;
    Recorded { index: g::ID3D12GRAPHICSCOMMANDLIST_SETPIPELINESTATE, args, pointee: None }
}

pub fn method(index: usize, c: &mut Call) -> Option<u64> {
    if index == g::ID3D12COMMANDALLOCATOR_RESET {
        let a = allocator(c.args[0])?;
        return Some(if a.inner.core.reset() { hr::S_OK } else { hr::E_FAIL });
    }
    if index == g::ID3D12GRAPHICSCOMMANDLIST_EXECUTEBUNDLE {
        // Replays the bundle's commands into this list, as if recorded here.
        // SAFETY: a closed bundle of ours, which the game keeps alive while it's used.
        let bundle = unsafe { com::get::<List>(c.args[1], Kind::List) }?;
        // SAFETY: a closed bundle isn't being recorded, so nothing writes this meanwhile.
        let commands = unsafe { (*bundle.inner.state.get()).recorded.clone() };
        for r in &commands {
            let mut call = Call { args: r.args, ret: 0 };
            call.args[0] = c.args[0];
            if let Some((arg, data)) = &r.pointee {
                call.args[*arg] = data.as_ptr() as u64;
            }
            method(r.index, &mut call);
        }
        return Some(0);
    }
    let first = g::ID3D12COMMANDLIST_GETTYPE;
    if !(first..=g::ID3D12GRAPHICSCOMMANDLIST_EXECUTEINDIRECT).contains(&index) {
        return None;
    }
    // SAFETY: `This` of a command list method.
    let l = unsafe { com::get::<List>(c.args[0], Kind::List) }?;
    // SAFETY: one thread at a time per list (D3D12's rule), so this is the only reference.
    let st = unsafe { &mut *l.inner.state.get() };
    if l.inner.ty == BUNDLE && !matches!(index, g::ID3D12COMMANDLIST_GETTYPE | g::ID3D12GRAPHICSCOMMANDLIST_CLOSE) {
        if index == g::ID3D12GRAPHICSCOMMANDLIST_RESET {
            st.recorded.clear();
            if c.args[2] != 0 {
                st.recorded.push(initial_pipeline(c.args[2]));
            }
            if let Some(alloc) = allocator(c.args[1]) {
                st.core.reset_with(&alloc.inner.core);
            }
            return Some(hr::S_OK);
        }
        let pointee = bundle_pointer(index, &c.args).and_then(|(arg, len)| {
            let ptr = c.args[arg];
            // SAFETY: the game's array of `len` bytes for this call (null where optional).
            (ptr != 0).then(|| (arg, unsafe { std::slice::from_raw_parts(ptr as *const u8, len) }.to_vec()))
        });
        st.recorded.push(Recorded { index, args: c.args, pointee });
        return Some(0);
    }
    let core = &mut st.core;
    let a = c.args;
    let root_offset = |roots: &[*const Object<RootSignature>; 2], bind: Bind, param: u64| -> Option<u32> {
        // SAFETY: the game keeps a root signature it set alive while recording.
        let rs = unsafe { roots[bind as usize].as_ref() }?;
        rs.inner.core.layout().offsets.get(param as usize).copied()
    };
    let bind_of = |compute: bool| if compute { Bind::Compute } else { Bind::Graphics };
    Some(match index {
        g::ID3D12COMMANDLIST_GETTYPE => u64::from(l.inner.ty),
        g::ID3D12GRAPHICSCOMMANDLIST_CLOSE => {
            core.close();
            hr::S_OK
        }
        g::ID3D12GRAPHICSCOMMANDLIST_RESET => {
            let Some(alloc) = allocator(a[1]) else { return Some(hr::E_INVALIDARG) };
            if !core.reset_with(&alloc.inner.core) {
                doors_d3d12::invalid!("Reset onto an allocator another list is recording into");
                return Some(hr::E_FAIL);
            }
            st.roots = [std::ptr::null(); 2];
            if let Some(pso) = pipeline::pipeline_state(a[2]) {
                bind_pipeline(core, &pso.inner);
            }
            hr::S_OK
        }
        g::ID3D12GRAPHICSCOMMANDLIST_DRAWINSTANCED => {
            core.draw(a[1] as u32 as usize, a[2] as u32 as usize, a[3] as u32 as usize, a[4] as u32 as usize);
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_DRAWINDEXEDINSTANCED => {
            core.draw_indexed(a[1] as u32 as usize, a[2] as u32 as usize, a[3] as u32 as usize, a[4] as i32, a[5] as u32 as usize);
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_DISPATCH => {
            core.dispatch_groups([a[1] as u32, a[2] as u32, a[3] as u32]);
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_COPYBUFFERREGION => {
            if let (Some(d), Some(s)) = (resource::this(a[1]), resource::this(a[3]))
                && let (Some(db), Some(sb)) = (d.inner.buffer(), s.inner.buffer())
            {
                core.copy_buffer_region(db, a[2], sb, a[4], a[5]);
            }
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_COPYTEXTUREREGION => {
            copy_texture_region(core, c);
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_COPYRESOURCE => {
            if let (Some(d), Some(s)) = (resource::this(a[1]), resource::this(a[2])) {
                match (d.inner.buffer(), s.inner.buffer(), d.inner.texture(), s.inner.texture()) {
                    (Some(db), Some(sb), _, _) => core.copy_buffer(db, sb),
                    (_, _, Some(dt), Some(stx)) => core.copy_texture(dt, stx),
                    _ => doors_d3d12::invalid!("CopyResource between a buffer and a texture"),
                }
            }
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_RESOLVESUBRESOURCE => {
            if let (Some(d), Some(s)) = (texture_of(a[1]), texture_of(a[3])) {
                core.resolve_subresource(&Subresource::from_index(d, a[2] as u32), &Subresource::from_index(s, a[4] as u32));
            }
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_IASETPRIMITIVETOPOLOGY => {
            core.set_primitive_topology(a[1] as u32);
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_RSSETVIEWPORTS => {
            let p = a[2] as *const types::Viewport;
            if !p.is_null() {
                // SAFETY: `count` viewports.
                let vps: Vec<Viewport> = (0..a[1] as u32 as usize)
                    .map(|i| unsafe { *p.add(i) })
                    .map(|v| Viewport {
                        x: f64::from(v.TopLeftX),
                        y: f64::from(v.TopLeftY),
                        width: f64::from(v.Width),
                        height: f64::from(v.Height),
                        min_depth: f64::from(v.MinDepth),
                        max_depth: f64::from(v.MaxDepth),
                    })
                    .collect();
                core.set_viewports(&vps);
            }
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_RSSETSCISSORRECTS => {
            core.set_scissors(&rects(a[1] as u32 as u64, a[2]));
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_OMSETBLENDFACTOR => {
            // SAFETY: an optional `const FLOAT[4]`; null means all ones.
            let f = unsafe { types::read::<[f32; 4]>(a[1]) }.unwrap_or([1.0; 4]);
            core.set_blend_factor(f);
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_OMSETSTENCILREF => {
            core.set_stencil_ref(a[1] as u32);
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_SETPIPELINESTATE => {
            if let Some(pso) = pipeline::pipeline_state(a[1]) {
                bind_pipeline(core, &pso.inner);
            }
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_RESOURCEBARRIER => {
            barriers(core, a[1] as u32 as u64, a[2]);
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_SETDESCRIPTORHEAPS => {
            let p = a[2] as *const u64;
            let (mut views, mut samplers) = (0, 0);
            for i in 0..a[1] as u32 as usize {
                // SAFETY: `count` heap pointers.
                let ptr = unsafe { *p.add(i) };
                // SAFETY: a descriptor heap of ours.
                if let Some(h) = unsafe { com::get::<resource::DescriptorHeap>(ptr, Kind::DescriptorHeap) }
                    && let HeapMemory::Shader(m) = &h.inner.memory
                {
                    if m.kind() == doors_d3d12::resource::DescriptorKind::CbvSrvUav {
                        views = m.gpu_address(0);
                    } else {
                        samplers = m.gpu_address(0);
                    }
                }
            }
            core.set_descriptor_heaps(views, samplers);
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_SETCOMPUTEROOTSIGNATURE | g::ID3D12GRAPHICSCOMMANDLIST_SETGRAPHICSROOTSIGNATURE => {
            let compute = index == g::ID3D12GRAPHICSCOMMANDLIST_SETCOMPUTEROOTSIGNATURE;
            let Some(rs) = pipeline::root_signature(a[1]) else { return Some(0) };
            // The same root signature again keeps its arguments: that's how bundles inherit the
            // calling list's (a bundle must set the signature it uses, and it matches).
            if std::ptr::eq(st.roots[bind_of(compute) as usize], rs) {
                return Some(0);
            }
            if compute {
                core.set_compute_root_signature(&rs.inner.core);
            } else {
                core.set_graphics_root_signature(&rs.inner.core);
            }
            st.roots[bind_of(compute) as usize] = rs;
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_SETCOMPUTEROOTDESCRIPTORTABLE
        | g::ID3D12GRAPHICSCOMMANDLIST_SETGRAPHICSROOTDESCRIPTORTABLE
        | g::ID3D12GRAPHICSCOMMANDLIST_SETCOMPUTEROOTCONSTANTBUFFERVIEW
        | g::ID3D12GRAPHICSCOMMANDLIST_SETGRAPHICSROOTCONSTANTBUFFERVIEW
        | g::ID3D12GRAPHICSCOMMANDLIST_SETCOMPUTEROOTSHADERRESOURCEVIEW
        | g::ID3D12GRAPHICSCOMMANDLIST_SETGRAPHICSROOTSHADERRESOURCEVIEW
        | g::ID3D12GRAPHICSCOMMANDLIST_SETCOMPUTEROOTUNORDEREDACCESSVIEW
        | g::ID3D12GRAPHICSCOMMANDLIST_SETGRAPHICSROOTUNORDEREDACCESSVIEW => {
            let compute = matches!(
                index,
                g::ID3D12GRAPHICSCOMMANDLIST_SETCOMPUTEROOTDESCRIPTORTABLE
                    | g::ID3D12GRAPHICSCOMMANDLIST_SETCOMPUTEROOTCONSTANTBUFFERVIEW
                    | g::ID3D12GRAPHICSCOMMANDLIST_SETCOMPUTEROOTSHADERRESOURCEVIEW
                    | g::ID3D12GRAPHICSCOMMANDLIST_SETCOMPUTEROOTUNORDEREDACCESSVIEW
            );
            let bind = bind_of(compute);
            match root_offset(&st.roots, bind, a[1]) {
                Some(off) => st.core.set_root_argument_address_for(bind, off, a[2]),
                None => doors_d3d12::invalid!("{} with no root signature or a bad parameter index", g::NAMES[index]),
            }
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_SETCOMPUTEROOT32BITCONSTANT | g::ID3D12GRAPHICSCOMMANDLIST_SETGRAPHICSROOT32BITCONSTANT => {
            let bind = bind_of(index == g::ID3D12GRAPHICSCOMMANDLIST_SETCOMPUTEROOT32BITCONSTANT);
            if let Some(off) = root_offset(&st.roots, bind, a[1]) {
                st.core.set_root_constants_for(bind, off, a[3] as u32, &[a[2] as u32]);
            }
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_SETCOMPUTEROOT32BITCONSTANTS | g::ID3D12GRAPHICSCOMMANDLIST_SETGRAPHICSROOT32BITCONSTANTS => {
            let bind = bind_of(index == g::ID3D12GRAPHICSCOMMANDLIST_SETCOMPUTEROOT32BITCONSTANTS);
            let (n, data) = (a[2] as u32 as usize, a[3] as *const u32);
            if let Some(off) = root_offset(&st.roots, bind, a[1])
                && !data.is_null()
            {
                // SAFETY: `n` values.
                let values = unsafe { std::slice::from_raw_parts(data, n) };
                st.core.set_root_constants_for(bind, off, a[4] as u32, values);
            }
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_IASETINDEXBUFFER => {
            // SAFETY: an optional `const D3D12_INDEX_BUFFER_VIEW *`.
            if let Some(v) = unsafe { types::read::<IndexBufferView>(a[1]) } {
                core.set_index_buffer(v.BufferLocation, v.SizeInBytes as usize, v.Format);
            }
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_IASETVERTEXBUFFERS => {
            let (start, n, p) = (a[1] as u32 as usize, a[2] as u32 as usize, a[3] as *const VertexBufferView);
            for i in 0..n {
                // SAFETY: `n` views, or null to unbind.
                let v = if p.is_null() { VertexBufferView { BufferLocation: 0, SizeInBytes: 0, StrideInBytes: 0 } } else { unsafe { *p.add(i) } };
                core.set_vertex_buffer_view(start + i, v.BufferLocation, v.SizeInBytes, v.StrideInBytes as usize);
            }
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_OMSETRENDERTARGETS => {
            let (n, handles, single, dsv) = (a[1] as u32 as usize, a[2] as *const u64, a[3] as u32 != 0, a[4] as *const u64);
            let mut rts = Vec::with_capacity(n);
            for i in 0..n {
                // SAFETY: `n` handles, or one starting a contiguous range.
                let h = unsafe { if single { *handles + 32 * i as u64 } else { *handles.add(i) } };
                rts.push(resource::target(h));
            }
            // SAFETY: an optional DSV handle.
            let depth = unsafe { dsv.as_ref() }.and_then(|&h| resource::target(h));
            core.set_render_target_slots(&rts, depth);
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_CLEARRENDERTARGETVIEW => {
            // SAFETY: a `const FLOAT[4]`.
            let color = unsafe { types::read::<[f32; 4]>(a[2]) }.unwrap_or([0.0; 4]);
            if let Some(t) = resource::target(a[1]) {
                core.clear_render_target_rects(t, color, &rects(a[3] as u32 as u64, a[4]));
            }
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_CLEARDEPTHSTENCILVIEW => {
            let flags = a[2] as u32;
            let depth = (flags & 1 != 0).then(|| f32::from_bits(a[3] as u32));
            let stencil = (flags & 2 != 0).then_some(a[4] as u8);
            if let Some(t) = resource::target(a[1]) {
                core.clear_depth_stencil_rects(t, depth, stencil, &rects(a[5] as u32 as u64, a[6]));
            }
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_CLEARUNORDEREDACCESSVIEWUINT | g::ID3D12GRAPHICSCOMMANDLIST_CLEARUNORDEREDACCESSVIEWFLOAT => {
            // (GPU handle, CPU handle, resource, values, rect count, rects): the CPU handle's
            // descriptor says which view.
            let float = index == g::ID3D12GRAPHICSCOMMANDLIST_CLEARUNORDEREDACCESSVIEWFLOAT;
            // SAFETY: a `const UINT[4]` or `const FLOAT[4]`, and a CPU descriptor handle of ours.
            let (values, desc) = unsafe { (types::read::<[u32; 4]>(a[4]).unwrap_or_default(), types::read::<doors_d3d12::resource::Descriptor>(a[2])) };
            let value = if float { UavValue::Float(values.map(f32::from_bits)) } else { UavValue::Uint(values) };
            if a[5] as u32 != 0 {
                doors_d3d12::unsupported!("ClearUnorderedAccessView with rectangles: the whole view cleared");
            }
            if let (Some(r), Some(d)) = (resource::this(a[3]), desc) {
                match r.inner.buffer() {
                    Some(b) if d.texture_view_id == 0 => {
                        let offset = d.gpu_va.saturating_sub(b.gpu_address());
                        core.clear_buffer_uav(b, offset, d.metadata, values[0]);
                    }
                    _ => match r.inner.view_by_id(d.texture_view_id) {
                        Some(t) => core.clear_texture_uav(&t, value),
                        None => doors_d3d12::invalid!("ClearUnorderedAccessView with a descriptor not of this resource: skipped"),
                    },
                }
            }
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_BEGINQUERY | g::ID3D12GRAPHICSCOMMANDLIST_ENDQUERY => {
            if let Some(h) = crate::query::this(a[1]) {
                if index == g::ID3D12GRAPHICSCOMMANDLIST_BEGINQUERY {
                    core.begin_query(&h.inner.core, a[2] as u32, a[3] as u32);
                } else {
                    core.end_query(&h.inner.core, a[2] as u32, a[3] as u32);
                }
            }
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_RESOLVEQUERYDATA => {
            if let (Some(h), Some(dst)) = (crate::query::this(a[1]), resource::this(a[5]))
                && let Some(b) = dst.inner.buffer()
            {
                core.resolve_query_data(&h.inner.core, a[3] as u32, a[4] as u32, b, a[6]);
            }
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_SETPREDICATION => {
            // (buffer or null, offset, D3D12_PREDICATION_OP: 0 EQUAL_ZERO, 1 NOT_EQUAL_ZERO)
            let target = resource::this(a[1]).and_then(|r| r.inner.buffer()).map(|b| (b, a[2]));
            core.set_predication(target, a[3] as u32 == 0);
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_EXECUTEINDIRECT => {
            // SAFETY: a command signature of ours.
            let Some(sig) = (unsafe { com::get::<crate::signature::Signature>(a[1], Kind::CommandSignature) }) else { return Some(0) };
            let (Some(args), count) = (resource::this(a[3]), resource::this(a[5])) else { return Some(0) };
            let Some(args_buf) = args.inner.buffer() else { return Some(0) };
            let count = count.and_then(|r| r.inner.buffer()).map(|b| (b, a[6]));
            core.execute_indirect(&sig.inner.core, a[2] as u32, args_buf, a[4], count);
            0
        }
        g::ID3D12GRAPHICSCOMMANDLIST_DISCARDRESOURCE => {
            // (resource, region): a region with rectangles discards only parts of subresources,
            // which a load action can't express; those are ignored, as the hint they are.
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct DiscardRegion {
                num_rects: u32,
                rects: u64,
                first: u32,
                count: u32,
            }
            // SAFETY: an optional `const D3D12_DISCARD_REGION *`.
            let region = unsafe { types::read::<DiscardRegion>(a[2]) };
            let range = match region {
                None => Some((0, u32::MAX)),
                Some(r) if r.num_rects == 0 => Some((r.first, r.count)),
                Some(_) => None,
            };
            if let (Some((first, count)), Some(t)) = (range, resource::this(a[1]).and_then(|r| r.inner.texture())) {
                core.discard_resource(t, first, count);
            }
            0
        }
        // Hints and PIX markers.
        g::ID3D12GRAPHICSCOMMANDLIST_SETMARKER
        | g::ID3D12GRAPHICSCOMMANDLIST_BEGINEVENT
        | g::ID3D12GRAPHICSCOMMANDLIST_ENDEVENT => 0,
        _ => return None,
    })
}
