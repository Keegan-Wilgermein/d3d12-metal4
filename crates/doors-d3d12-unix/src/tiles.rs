//! Tiled resources: `CreateReservedResource`, `GetResourceTiling`, `UpdateTileMappings`,
//! `CopyTileMappings` and `CopyTiles`, over [`doors_d3d12::tiled`].

use doors_d3d12::metal4::CommandList;
use doors_d3d12::resource::flags;
use doors_d3d12::tiled::{Coordinate, Range, RegionSize, Target};

use crate::Call;
use crate::com::{Object, hr};
use crate::device::Device;
use crate::queue::Queue;
use crate::resource::{self, Memory, Resource};
use crate::types::{self, HeapProperties, ResourceDesc};

/// `CreateReservedResource(desc, ..., riid, out)`; `castable` lists formats to view it in.
pub fn create_reserved(dev: &Object<Device>, desc: u64, castable: &[u32], riid: u64, out: u64) -> u64 {
    // SAFETY: a `const D3D12_RESOURCE_DESC *`.
    let Some(desc) = (unsafe { types::read::<ResourceDesc>(desc) }) else { return hr::E_INVALIDARG };
    let core = &dev.inner.core;
    let made = if desc.Dimension == 1 {
        core.reserved_buffer(desc.Width.max(1) as usize).map(Memory::Buffer)
    } else {
        let Some(mut td) = resource::texture_desc(&desc) else { return hr::E_INVALIDARG };
        if resource::reinterprets(desc.Format, castable) {
            td.flags |= flags::CASTABLE;
        }
        core.reserved_texture(&td).map(Memory::Texture)
    };
    match made {
        Ok(memory) => resource::finish(dev, memory, None, desc, (0, false), HeapProperties { Type: 1, ..Default::default() }, riid, out),
        Err(e) => {
            doors_d3d12::unsupported!("CreateReservedResource {desc:?}: {e}");
            hr::E_INVALIDARG
        }
    }
}

fn target(r: &Resource) -> Target<'_> {
    match &r.memory {
        Memory::Buffer(b) => Target::Buffer(b),
        Memory::Texture(t) => Target::Texture(t),
    }
}

/// `D3D12_PACKED_TILE`: a subresource that shares its tiles.
const PACKED_TILE: u32 = u32::MAX;

/// `GetResourceTiling(resource, total, packed, shape, count, first, tilings)`.
pub fn tiling(c: &Call) {
    let Some(r) = resource::this(c.args[1]) else { return };
    let Some(t) = target(&r.inner).tiling() else {
        doors_d3d12::invalid!("GetResourceTiling of a resource that isn't tiled");
        return;
    };
    let mips = t.mips.len() as u32;
    let packed_start = if t.packed_mips > 0 { t.first_tile(mips, 0) } else { 0 };
    // SAFETY: optional out-pointers, written with D3D12's layouts: D3D12_PACKED_MIP_INFO is two
    // bytes, padding and two words; D3D12_TILE_SHAPE three words.
    unsafe {
        types::write(c.args[2], t.total());
        types::write(c.args[3], [mips | (t.packed_mips << 8), t.packed_tiles, packed_start]);
        types::write(c.args[4], t.tile);
    }
    // SAFETY: a `UINT *`: the array's room, then how many were written.
    let Some(room) = (unsafe { types::read::<u32>(c.args[5]) }) else { return };
    let (first, levels) = (c.args[6] as u32, mips + t.packed_mips);
    let count = room.min((levels * t.slices).saturating_sub(first));
    for i in 0..count {
        let (level, slice) = ((first + i) % levels, (first + i) / levels);
        // D3D12_SUBRESOURCE_TILING: width, height and depth (16 bits each), first tile.
        let tiling = match t.mips.get(level as usize) {
            Some(&[w, h, d]) => [w, h | (d << 16), t.first_tile(level, slice)],
            None => [0, 0, PACKED_TILE],
        };
        // SAFETY: the game's array of `room` entries, when it passes one.
        unsafe { types::write(if c.args[7] == 0 { 0 } else { c.args[7] + 12 * u64::from(i) }, tiling) };
    }
    // SAFETY: as above.
    unsafe { types::write(c.args[5], count) };
}

fn coordinate(p: u64) -> Coordinate {
    // SAFETY: an optional `const D3D12_TILED_RESOURCE_COORDINATE *`; null means the start.
    let [x, y, z, subresource] = unsafe { types::read::<[u32; 4]>(p) }.unwrap_or_default();
    Coordinate { x, y, z, subresource }
}

fn region_size(p: u64) -> RegionSize {
    // SAFETY: an optional `const D3D12_TILE_REGION_SIZE *`; null means one tile.
    let [tiles, boxed, width, hd] = unsafe { types::read::<[u32; 4]>(p) }.unwrap_or([1, 0, 0, 0]);
    RegionSize { tiles, block: (boxed != 0).then_some([width, hd & 0xffff, hd >> 16]) }
}

/// `UpdateTileMappings(resource, regions, starts, sizes, heap, ranges, flags, offsets, counts, _)`.
pub fn update_mappings(q: &Object<Queue>, c: &Call) {
    let a = c.args;
    let Some(r) = resource::this(a[1]) else { return };
    let (regions, starts, sizes) = (a[2] as u32, a[3], a[4]);
    let (count, range_flags, offsets, counts) = (a[6] as u32, a[7], a[8], a[9]);
    let whole = regions == 1 && starts == 0 && sizes == 0;
    let at = |base: u64, i: u32, stride: u64| if base == 0 { 0 } else { base + u64::from(i) * stride };
    let list: Vec<_> = (0..regions).map(|i| (coordinate(at(starts, i, 16)), region_size(at(sizes, i, 16)))).collect();
    let word = |base: u64, i: u32| {
        // SAFETY: arrays of `count` UINTs, each optional.
        unsafe { types::read::<u32>(at(base, i, 4)) }
    };
    let ranges: Vec<_> = (0..count)
        .map(|i| {
            let offset = word(offsets, i).unwrap_or(0);
            let range = match word(range_flags, i).unwrap_or(0) {
                1 => Range::Null,
                2 => Range::Skip,
                4 => Range::Same(offset),
                _ => Range::Heap(offset),
            };
            // One range with no count covers everything.
            (range, word(counts, i).unwrap_or(if count == 1 { u32::MAX } else { 1 }))
        })
        .collect();
    let heap = resource::metal_heap(a[5]);
    q.inner.core.update_tile_mappings(target(&r.inner), (!whole).then_some(&list[..]), heap, &ranges);
}

/// `CopyTileMappings(dst, dst_start, src, src_start, size, flags)`.
pub fn copy_mappings(q: &Object<Queue>, c: &Call) {
    let (Some(d), Some(s)) = (resource::this(c.args[1]), resource::this(c.args[3])) else { return };
    q.inner.core.copy_tile_mappings(target(&d.inner), coordinate(c.args[2]), target(&s.inner), coordinate(c.args[4]), region_size(c.args[5]));
}

/// `CopyTiles(tiled, start, size, buffer, offset, flags)`.
pub fn copy_tiles(core: &mut CommandList, a: &[u64; 12]) {
    let (Some(r), Some(b)) = (resource::this(a[1]), resource::this(a[4]).and_then(|r| r.inner.buffer())) else { return };
    // D3D12_TILE_COPY_FLAG_SWIZZLED_TILED_RESOURCE_TO_LINEAR_BUFFER
    let to_buffer = a[6] as u32 & 4 != 0;
    core.copy_tiles(target(&r.inner), coordinate(a[2]), region_size(a[3]), b, a[5], to_buffer);
}
