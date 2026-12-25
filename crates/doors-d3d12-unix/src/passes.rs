//! D3D12 render passes and enhanced barriers, read from the game's structs (sizes and offsets
//! checked in pe/d3d12/layout_check.c).

use doors_d3d12::barrier::{Barrier, Subject, sync_stages};
use doors_d3d12::copy::{Region, Subresource};
use doors_d3d12::graphics::{PassBegin, PassDepth, PassEnd, PassTarget};
use doors_d3d12::metal4::CommandList;
use doors_d3d12::resolve::ResolveMode;
use doors_d3d12::resource::Texture;
use objc2_metal::{MTLStages, MTLTexture};

use crate::resource;
use crate::types::{u32_at, u64_at};

/// A resolve that Metal's store actions can't do, run once the pass has ended. The resources
/// are the game's to keep alive while recording.
pub struct LateResolve {
    dst: u64,
    dst_sub: u32,
    at: [u32; 2],
    src: u64,
    src_sub: u32,
    rect: Option<Region>,
    format: u32,
    mode: ResolveMode,
}

/// `D3D12_RESOLVE_MODE`; `None` for sampler feedback's.
pub fn resolve_mode(mode: u32) -> Option<ResolveMode> {
    Some(match mode {
        0 => ResolveMode::Decompress,
        1 => ResolveMode::Min,
        2 => ResolveMode::Max,
        3 => ResolveMode::Average,
        _ => return None,
    })
}

/// A `D3D12_RECT` at `p` as a region.
pub fn rect_region(p: u64) -> Region {
    let v = |i: u64| (u32_at(p, 4 * i) as i32).max(0) as u32;
    Region { left: v(0), top: v(1), front: 0, right: v(2), bottom: v(3), back: 1 }
}

// D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE and _ENDING_ACCESS_TYPE.
const DISCARD: u32 = 0;
const NO_ACCESS: u32 = 3;
const CLEAR: u32 = 2;
const RESOLVE: u32 = 2;
// D3D12_RENDER_PASS_FLAGS.
const SUSPENDING: u32 = 2;
const RESUMING: u32 = 4;

/// Reads the resolves of a `D3D12_RENDER_PASS_ENDING_ACCESS` at `p`.
fn resolves(p: u64) -> Vec<LateResolve> {
    let Some(mode) = resolve_mode(u32_at(p, 44)) else {
        doors_d3d12::unsupported!("render pass resolve mode {}", u32_at(p, 44));
        return Vec::new();
    };
    let params = u64_at(p, 32);
    (0..u64::from(u32_at(p, 24)))
        .map(|i| {
            let q = params + 32 * i;
            let r = rect_region(q + 16);
            // An empty rectangle means the whole subresource.
            let rect = (r.right > r.left && r.bottom > r.top).then_some(r);
            LateResolve { dst: u64_at(p, 16), dst_sub: u32_at(q, 4), at: [u32_at(q, 8), u32_at(q, 12)], src: u64_at(p, 8), src_sub: u32_at(q, 0), rect, format: u32_at(p, 40), mode }
        })
        .collect()
}

/// The resolve as a store action of `target`'s attachment, when that's all it is: the whole
/// target averaged into a whole subresource.
fn store_action(list: &[LateResolve], target: &Texture, keep: bool) -> Option<PassEnd> {
    let [r] = list else { return None };
    let into = resource::this(r.dst)?.inner.texture()?;
    let (t, d) = (target.metal(), into.metal());
    let sub = Subresource::from_index(into, r.dst_sub);
    let whole = r.rect.is_none_or(|b| (b.left, b.top) == (0, 0) && b.right as usize >= t.width() && b.bottom as usize >= t.height());
    let fits = (d.width() >> sub.level).max(1) == t.width() && (d.height() >> sub.level).max(1) == t.height();
    let float = doors_d3d12::clear::is_float(t.pixelFormat());
    if r.mode != ResolveMode::Average || r.at != [0, 0] || !whole || !fits || !float || t.sampleCount() < 2 {
        return None;
    }
    // Metal resolves into the attachment's own format.
    let view = if d.pixelFormat() == t.pixelFormat() { into.clone() } else { into.view(t.pixelFormat(), d.textureType(), 0..d.mipmapLevelCount(), 0..d.arrayLength()).ok()? };
    doors_d3d12::later::drop_later(view.clone());
    Some(PassEnd::Resolve { into: view, level: sub.level, slice: sub.slice, keep })
}

/// `BeginRenderPass(count, targets, depth_stencil, flags)`: returns the resolves left for
/// [`finish`].
pub fn begin(core: &mut CommandList, a: &[u64; 12]) -> Vec<LateResolve> {
    let (count, targets, depth, flags) = (a[1] as u32, a[2], a[3], a[4] as u32);
    let (suspending, resuming) = (flags & SUSPENDING != 0, flags & RESUMING != 0);
    let mut late = Vec::new();
    let mut slots = Vec::with_capacity(count as usize);
    for i in 0..u64::from(count) {
        // D3D12_RENDER_PASS_RENDER_TARGET_DESC: handle, beginning access at 8, ending at 32.
        let p = targets + 88 * i;
        let texture = resource::target(u64_at(p, 0));
        let begin = match u32_at(p, 8) {
            _ if resuming => PassBegin::Preserve,
            DISCARD => PassBegin::Discard,
            CLEAR => PassBegin::Clear(std::array::from_fn(|c| f32::from_bits(u32_at(p, 16 + 4 * c as u64)))),
            _ => PassBegin::Preserve,
        };
        let end = match u32_at(p, 32) {
            _ if suspending => PassEnd::Preserve,
            DISCARD => PassEnd::Discard,
            RESOLVE => {
                let list = resolves(p + 32);
                match texture.and_then(|t| store_action(&list, t, u32_at(p, 32 + 48) != 0)) {
                    Some(end) => end,
                    None => {
                        late.extend(list);
                        PassEnd::Preserve
                    }
                }
            }
            _ => PassEnd::Preserve,
        };
        slots.push(PassTarget { texture, begin, end });
    }
    // D3D12_RENDER_PASS_DEPTH_STENCIL_DESC: handle, beginnings at 8 and 32, endings at 56 and 112.
    let texture = if depth == 0 { None } else { resource::target(u64_at(depth, 0)) };
    let depth_target = texture.map(|texture| {
        let (db, sb, de, se) = (u32_at(depth, 8), u32_at(depth, 32), u32_at(depth, 56), u32_at(depth, 112));
        if !suspending {
            for (ty, at) in [(de, 56), (se, 112)] {
                if ty == RESOLVE {
                    late.extend(resolves(depth + at));
                }
            }
        }
        PassDepth {
            texture,
            clear_depth: (db == CLEAR && !resuming).then(|| f32::from_bits(u32_at(depth, 16))),
            clear_stencil: (sb == CLEAR && !resuming).then(|| u32_at(depth, 32 + 12) as u8),
            discard: !resuming && db == DISCARD && matches!(sb, DISCARD | NO_ACCESS),
            drop: (!suspending && de == DISCARD, !suspending && se == DISCARD),
        }
    });
    core.begin_d3d12_render_pass(&slots, depth_target.as_ref());
    late
}

/// `EndRenderPass`.
pub fn finish(core: &mut CommandList, late: Vec<LateResolve>) {
    core.end_d3d12_render_pass();
    for r in late {
        let (Some(d), Some(s)) = (resource::this(r.dst), resource::this(r.src)) else { continue };
        let (Some(d), Some(s)) = (d.inner.texture(), s.inner.texture()) else { continue };
        core.resolve_subresource_region(&Subresource::from_index(d, r.dst_sub), r.at, &Subresource::from_index(s, r.src_sub), r.rect, r.format, r.mode);
    }
}

/// `Barrier(group_count, groups)`.
pub fn barrier(core: &mut CommandList, groups: u64, base: u64) {
    const SPLIT: u32 = 0x8000_0000;
    const ALL_SUBRESOURCES: u32 = u32::MAX;
    let mut list = Vec::new();
    let mut discards = Vec::new();
    let (mut moves, mut then) = (Vec::new(), Vec::new());
    for g in 0..groups {
        // D3D12_BARRIER_GROUP: type, count, then a pointer to that type's barriers.
        let (ty, count, barriers) = (u32_at(base, 16 * g), u32_at(base, 16 * g + 4), u64_at(base, 16 * g + 8));
        let stride = match ty {
            0 => 16,
            1 => 64,
            2 => 40,
            other => {
                doors_d3d12::invalid!("barrier group of type {other}");
                continue;
            }
        };
        for i in 0..u64::from(count) {
            let b = barriers + stride * i;
            let (before, after) = (u32_at(b, 0), u32_at(b, 4));
            if after == SPLIT {
                continue; // the half that ends it does the work
            }
            let subject = match ty {
                1 => {
                    let resource = u64_at(b, 24);
                    // A mip count of 0 makes the first field a subresource index.
                    let sub = if u32_at(b, 36) == 0 { u32_at(b, 32) } else { ALL_SUBRESOURCES };
                    if u32_at(b, 56) & 1 != 0 {
                        discards.push((resource, sub));
                    }
                    crate::list::subject(resource, sub)
                }
                2 => Subject::Buffer,
                _ => Subject::Unknown,
            };
            let (from, to) = (u32_at(b, 8), u32_at(b, 12));
            let (after, before) = (sync_stages(before), sync_stages(after));
            if let (1, Some(r)) = (ty, resource::this(u64_at(b, 24)).map(|r| &r.inner)) {
                // D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, or the layouts for it.
                let writes = |access: u32, layout: u32| access & 0x10 != 0 || resource::uav_layout(layout);
                let (was, is) = (writes(from, u32_at(b, 16)), writes(to, u32_at(b, 20)));
                r.note(was || is);
                if r.twin.is_some() && was != is {
                    // Its contents move over in between.
                    let (blit, copy_dest, copy_source) = (MTLStages::Blit, 0x400, 0x800);
                    moves.push((r, subresources(r, b + 32), is));
                    list.push(Barrier::Enhanced { after, before: blit, from, to: copy_source, subject });
                    then.push(Barrier::Enhanced { after: blit, before, from: copy_dest, to, subject });
                    continue;
                }
            }
            list.push(Barrier::Enhanced { after, before, from, to, subject });
        }
    }
    core.resource_barrier(&list);
    crate::list::move_contents(core, &moves);
    if !then.is_empty() {
        core.resource_barrier(&then);
    }
    for (r, sub) in discards {
        if let Some(t) = resource::this(r).filter(|r| !r.inner.moved()).and_then(|r| r.inner.texture()) {
            let (first, count) = if sub == ALL_SUBRESOURCES { (0, u32::MAX) } else { (sub, 1) };
            core.discard_resource(t, first, count);
        }
    }
}

/// The subresources of a `D3D12_BARRIER_SUBRESOURCE_RANGE` at `p`.
fn subresources(r: &resource::Resource, p: u64) -> Vec<u32> {
    let [first, mips, slice, slices, plane, planes] = std::array::from_fn(|i| u32_at(p, 4 * i as u64));
    let _ = (plane, planes); // colour targets have one
    if mips == 0 {
        return vec![first]; // an index, or all of them
    }
    let all = r.texture().map_or(1, |t| t.metal().mipmapLevelCount() as u32);
    (slice..slice + slices.max(1)).flat_map(|s| (first..first + mips).map(move |m| s * all + m)).collect()
}
