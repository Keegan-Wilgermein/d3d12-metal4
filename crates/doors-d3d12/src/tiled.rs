//! Tiled (reserved) resources: textures and buffers with no memory of their own, whose 64 KB
//! tiles the app maps to places in its heaps (`CreateReservedResource`, `UpdateTileMappings`).
//!
//! Metal 4's placement-sparse resources are the same thing: 64 KB pages, D3D12's own tile
//! shapes for 2D textures (128x128 texels at 32 bits), mappings changed on the queue, and reads of
//! unmapped tiles giving zero. The small mips that share tiles (D3D12's packed mips) are Metal's
//! mip tail. Metal's 3D tiles are one texel deep where D3D12's standard ones are deeper, so only
//! tier 2, without 3D textures, is reported.

use std::ptr::NonNull;

use objc2_foundation::NSRange;
use objc2_metal::{
    MTL4CommandQueue, MTL4CopySparseBufferMappingOperation, MTL4CopySparseTextureMappingOperation, MTL4UpdateSparseBufferMappingOperation,
    MTL4UpdateSparseTextureMappingOperation, MTLDevice, MTLOrigin, MTLRegion, MTLResource, MTLSize, MTLSparsePageSize, MTLSparseTextureMappingMode, MTLTexture,
};

use crate::copy::{Footprint, Region, Subresource};
use crate::metal4::{Buffer, CommandList, Queue};
use crate::resource::{Heap, Texture};

/// Bytes in a tile, of memory or of a resource.
pub const TILE_BYTES: u64 = 65536;

/// How a tiled texture divides into tiles (`GetResourceTiling`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tiling {
    /// Texels in a tile.
    pub tile: [u32; 3],
    /// Tiles across each unpacked mip.
    pub mips: Vec<[u32; 3]>,
    /// Mips after those, which share tiles.
    pub packed_mips: u32,
    /// Tiles the packed mips take, in each array slice.
    pub packed_tiles: u32,
    pub slices: u32,
}

impl Tiling {
    fn mip_tiles(&self, mip: usize) -> u32 {
        self.mips.get(mip).map_or(0, |m| m[0] * m[1] * m[2])
    }

    fn slice_tiles(&self) -> u32 {
        (0..self.mips.len()).map(|m| self.mip_tiles(m)).sum::<u32>() + self.packed_tiles
    }

    /// Tiles in the whole resource.
    pub fn total(&self) -> u32 {
        self.slice_tiles() * self.slices
    }

    /// The first tile of subresource `mip` of `slice` in the resource (packed mips' share one).
    pub fn first_tile(&self, mip: u32, slice: u32) -> u32 {
        let before = (0..(mip as usize).min(self.mips.len())).map(|m| self.mip_tiles(m)).sum::<u32>();
        slice * self.slice_tiles() + before
    }

    /// Tiles across a level as Metal addresses it; the packed mips are one row.
    fn level(&self, level: u32) -> [u32; 3] {
        self.mips.get(level as usize).copied().unwrap_or([self.packed_tiles, 1, 1])
    }

    fn levels(&self) -> u32 {
        self.mips.len() as u32 + u32::from(self.packed_tiles > 0)
    }

    /// The level, slice and tile `n` tiles after `at` of `level` and `slice`, going through each
    /// subresource's rows and on into the next.
    fn advance(&self, mut level: u32, mut slice: u32, at: [u32; 3], n: u32) -> Option<(u32, u32, [u32; 3])> {
        let [w, h, _] = self.level(level);
        let mut index = at[0] + w * (at[1] + h * at[2]) + n;
        loop {
            let [w, h, d] = self.level(level);
            let count = w * h * d;
            if index < count {
                return Some((level, slice, [index % w, index / w % h, index / (w * h)]));
            }
            index -= count;
            level += 1;
            if level >= self.levels() {
                (level, slice) = (0, slice + 1);
                if slice >= self.slices {
                    return None;
                }
            }
        }
    }
}

/// A `D3D12_TILED_RESOURCE_COORDINATE`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Coordinate {
    pub x: u32,
    pub y: u32,
    pub z: u32,
    pub subresource: u32,
}

/// A `D3D12_TILE_REGION_SIZE`: so many tiles, in a box or one after another.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegionSize {
    pub tiles: u32,
    pub block: Option<[u32; 3]>,
}

/// Where a run of tiles goes (`D3D12_TILE_RANGE_FLAGS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Range {
    /// Consecutive heap tiles from this one.
    Heap(u32),
    /// This heap tile, every time.
    Same(u32),
    /// Unmapped.
    Null,
    /// Left as they are.
    Skip,
}

/// A tiled resource.
#[derive(Clone, Copy)]
pub enum Target<'a> {
    Texture(&'a Texture),
    Buffer(&'a Buffer),
}

/// Consecutive tiles in one row of one subresource, and where they go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Run {
    level: u32,
    slice: u32,
    at: [u32; 3],
    count: u32,
    /// The first heap tile, or `None` to unmap.
    heap: Option<u32>,
}

impl Texture {
    /// How this texture divides into tiles. `None` if it isn't tiled.
    pub fn tiling(&self) -> Option<Tiling> {
        let t = self.metal();
        if !t.isSparse() {
            return None;
        }
        // SAFETY: the texture's own properties.
        let tile = unsafe {
            t.device().sparseTileSizeWithTextureType_pixelFormat_sampleCount_sparsePageSize(t.textureType(), t.pixelFormat(), t.sampleCount(), MTLSparsePageSize::Size64)
        };
        let tile = [tile.width as u32, tile.height as u32, tile.depth.max(1) as u32];
        let levels = t.mipmapLevelCount() as u32;
        let unpacked = (t.firstMipmapInTail() as u32).min(levels);
        let across = |v: usize, mip: u32, tile: u32| ((v >> mip).max(1) as u32).div_ceil(tile);
        let mips = (0..unpacked).map(|m| [across(t.width(), m, tile[0]), across(t.height(), m, tile[1]), across(t.depth(), m, tile[2])]).collect();
        let packed_mips = levels - unpacked;
        let packed_tiles = if packed_mips > 0 { (t.tailSizeInBytes() as u64).div_ceil(TILE_BYTES).max(1) as u32 } else { 0 };
        Some(Tiling { tile, mips, packed_mips, packed_tiles, slices: t.arrayLength().max(1) as u32 })
    }

    /// Where `at` is as Metal addresses it: level, slice and tile.
    fn tile_place(&self, tiling: &Tiling, at: &Coordinate) -> (u32, u32, [u32; 3]) {
        let s = Subresource::from_index(self, at.subresource);
        (s.level.min(tiling.mips.len() as u32), s.slice, [at.x, at.y, at.z])
    }
}

/// `UpdateTileMappings`' regions and ranges, matched up tile by tile and gathered into runs.
fn runs(tiling: &Tiling, regions: &[((u32, u32, [u32; 3]), RegionSize)], ranges: &[(Range, u32)]) -> Vec<Run> {
    let mut out: Vec<Run> = Vec::new();
    let mut ranges = ranges.iter().copied();
    let (mut range, mut used) = (ranges.next(), 0u32);
    let mut place = |level: u32, slice: u32, at: [u32; 3]| -> bool {
        while let Some((_, n)) = range
            && used >= n
        {
            (range, used) = (ranges.next(), 0);
        }
        let Some((kind, _)) = range else { return false };
        let heap = match kind {
            Range::Heap(first) => Some(Some(first + used)),
            Range::Same(tile) => Some(Some(tile)),
            Range::Null => Some(None),
            Range::Skip => None,
        };
        used += 1;
        let Some(heap) = heap else { return true };
        if let Some(last) = out.last_mut()
            && (last.level, last.slice, last.at[1], last.at[2], last.at[0] + last.count) == (level, slice, at[1], at[2], at[0])
            && last.heap.map(|h| h + last.count) == heap
        {
            last.count += 1;
        } else {
            out.push(Run { level, slice, at, count: 1, heap });
        }
        true
    };
    'regions: for &((level, slice, at), size) in regions {
        match size.block {
            Some([w, h, d]) => {
                for z in 0..d.max(1) {
                    for y in 0..h.max(1) {
                        for x in 0..w.max(1) {
                            if !place(level, slice, [at[0] + x, at[1] + y, at[2] + z]) {
                                break 'regions;
                            }
                        }
                    }
                }
            }
            None => {
                for n in 0..size.tiles {
                    let Some((level, slice, at)) = tiling.advance(level, slice, at, n) else { break };
                    if !place(level, slice, at) {
                        break 'regions;
                    }
                }
            }
        }
    }
    out
}

/// A buffer as a tiling: one row of tiles.
fn buffer_tiling(len: usize) -> Tiling {
    let tiles = (len as u64).div_ceil(TILE_BYTES) as u32;
    Tiling { tile: [TILE_BYTES as u32, 1, 1], mips: vec![[tiles, 1, 1]], packed_mips: 0, packed_tiles: 0, slices: 1 }
}

fn origin([x, y, z]: [u32; 3]) -> MTLOrigin {
    MTLOrigin { x: x as usize, y: y as usize, z: z as usize }
}

impl<'a> Target<'a> {
    pub fn tiling(&self) -> Option<Tiling> {
        match self {
            Target::Texture(t) => t.tiling(),
            Target::Buffer(b) => Some(buffer_tiling(b.len())),
        }
    }

    fn place(&self, tiling: &Tiling, at: &Coordinate) -> (u32, u32, [u32; 3]) {
        match self {
            Target::Texture(t) => t.tile_place(tiling, at),
            Target::Buffer(_) => (0, 0, [at.x, 0, 0]),
        }
    }
}

impl Queue {
    /// `UpdateTileMappings`, in order with the queue's other work. No regions: the whole
    /// resource. The heap is only needed where a range maps to it.
    pub fn update_tile_mappings(&self, target: Target, regions: Option<&[(Coordinate, RegionSize)]>, heap: Option<&Heap>, ranges: &[(Range, u32)]) {
        let Some(tiling) = target.tiling() else {
            crate::invalid!("UpdateTileMappings of a resource that isn't tiled: skipped");
            return;
        };
        let placed: Vec<_> = match regions {
            Some(r) => r.iter().map(|(at, size)| (target.place(&tiling, at), *size)).collect(),
            None => vec![((0, 0, [0; 3]), RegionSize { tiles: tiling.total(), block: None })],
        };
        let runs = runs(&tiling, &placed, ranges);
        crate::trace!("UpdateTileMappings: {} region(s), {} run(s)", placed.len(), runs.len());
        if runs.is_empty() {
            return;
        }
        if heap.is_none() && runs.iter().any(|r| r.heap.is_some()) {
            crate::invalid!("UpdateTileMappings to heap tiles with no heap: skipped");
            return;
        }
        let mode = |r: &Run| if r.heap.is_some() { MTLSparseTextureMappingMode::Map } else { MTLSparseTextureMappingMode::Unmap };
        // The heap (and a new resource) must be resident on the queue before its first use.
        self.commit_residency();
        let heap = heap.map(Heap::metal);
        match target {
            Target::Texture(t) => {
                let ops: Vec<_> = runs
                    .iter()
                    .map(|r| MTL4UpdateSparseTextureMappingOperation {
                        mode: mode(r),
                        textureRegion: MTLRegion { origin: origin(r.at), size: MTLSize { width: r.count as usize, height: 1, depth: 1 } },
                        textureLevel: r.level as usize,
                        textureSlice: r.slice as usize,
                        heapOffset: r.heap.unwrap_or(0) as usize,
                    })
                    .collect();
                // SAFETY: operations inside the texture and heap, as D3D12 requires of the app.
                unsafe { self.metal().updateTextureMappings_heap_operations_count(t.metal(), heap, NonNull::new(ops.as_ptr().cast_mut()).unwrap(), ops.len()) };
            }
            Target::Buffer(b) => {
                let ops: Vec<_> = runs
                    .iter()
                    .map(|r| MTL4UpdateSparseBufferMappingOperation {
                        mode: mode(r),
                        bufferRange: NSRange { location: r.at[0] as usize, length: r.count as usize },
                        heapOffset: r.heap.unwrap_or(0) as usize,
                    })
                    .collect();
                // SAFETY: as above.
                unsafe { self.metal().updateBufferMappings_heap_operations_count(&b.buffer, heap, NonNull::new(ops.as_ptr().cast_mut()).unwrap(), ops.len()) };
            }
        }
    }

    /// `CopyTileMappings`: `dst`'s tiles from `to` map to what `src`'s from `from` do.
    pub fn copy_tile_mappings(&self, dst: Target, to: Coordinate, src: Target, from: Coordinate, size: RegionSize) {
        let (Some(dt), Some(st)) = (dst.tiling(), src.tiling()) else {
            crate::invalid!("CopyTileMappings between resources that aren't both tiled: skipped");
            return;
        };
        let [w, h, d] = size.block.unwrap_or([size.tiles, 1, 1]);
        let ((dl, ds, da), (sl, ss, sa)) = (dst.place(&dt, &to), src.place(&st, &from));
        self.commit_residency();
        match (dst, src) {
            (Target::Buffer(db), Target::Buffer(sb)) => {
                let op = MTL4CopySparseBufferMappingOperation { sourceRange: NSRange { location: sa[0] as usize, length: size.tiles as usize }, destinationOffset: da[0] as usize };
                // SAFETY: one operation, inside both buffers.
                unsafe { self.metal().copyBufferMappingsFromBuffer_toBuffer_operations_count(&sb.buffer, &db.buffer, NonNull::from(&op), 1) };
            }
            (Target::Texture(dx), Target::Texture(sx)) => {
                let op = |(sl, ss, sa): (u32, u32, [u32; 3]), (dl, ds, da): (u32, u32, [u32; 3]), [w, h, d]: [u32; 3]| MTL4CopySparseTextureMappingOperation {
                    sourceRegion: MTLRegion { origin: origin(sa), size: MTLSize { width: w as usize, height: h as usize, depth: d as usize } },
                    sourceLevel: sl as usize,
                    sourceSlice: ss as usize,
                    destinationOrigin: origin(da),
                    destinationLevel: dl as usize,
                    destinationSlice: ds as usize,
                };
                let ops: Vec<_> = if size.block.is_some() {
                    vec![op((sl, ss, sa), (dl, ds, da), [w, h, d])]
                } else {
                    // One after another: each in its own row and subresource.
                    (0..size.tiles).filter_map(|n| Some(op(st.advance(sl, ss, sa, n)?, dt.advance(dl, ds, da, n)?, [1, 1, 1]))).collect()
                };
                let Some(first) = NonNull::new(ops.as_ptr().cast_mut()).filter(|_| !ops.is_empty()) else { return };
                // SAFETY: operations inside both textures.
                unsafe { self.metal().copyTextureMappingsFromTexture_toTexture_operations_count(sx.metal(), dx.metal(), first, ops.len()) };
            }
            _ => crate::invalid!("CopyTileMappings between a buffer and a texture: skipped"),
        }
    }
}

impl CommandList {
    /// `CopyTiles`: whole tiles between a tiled resource and a buffer holding them one after
    /// another, each in rows of texels. `to_buffer` is
    /// `D3D12_TILE_COPY_FLAG_SWIZZLED_TILED_RESOURCE_TO_LINEAR_BUFFER`.
    pub fn copy_tiles(&mut self, tiled: Target, at: Coordinate, size: RegionSize, buffer: &Buffer, offset: u64, to_buffer: bool) {
        let Some(tiling) = tiled.tiling() else {
            crate::invalid!("CopyTiles of a resource that isn't tiled: skipped");
            return;
        };
        let place = tiled.place(&tiling, &at);
        let skip = Range::Heap(0);
        for run in runs(&tiling, &[(place, size)], &[(skip, u32::MAX)]) {
            // The range counts the tiles before each run: its place in the buffer.
            for i in 0..run.count {
                let start = offset + u64::from(run.heap.unwrap_or(0) + i) * TILE_BYTES;
                let tile = [run.at[0] + i, run.at[1], run.at[2]];
                match tiled {
                    Target::Buffer(b) => {
                        let there = u64::from(tile[0]) * TILE_BYTES;
                        let n = TILE_BYTES.min((b.len() as u64).saturating_sub(there));
                        if to_buffer {
                            self.copy_buffer_region(buffer, start, b, there, n);
                        } else {
                            self.copy_buffer_region(b, there, buffer, start, n);
                        }
                    }
                    Target::Texture(t) => {
                        if run.level as usize >= tiling.mips.len() {
                            crate::unsupported!("CopyTiles of packed mips: skipped");
                            continue;
                        }
                        let sub = Subresource { texture: t, level: run.level, slice: run.slice, plane: 0 };
                        let [w, h, _] = tiling.tile;
                        let rows = if crate::copy::block_compressed(t.metal().pixelFormat()) { h / 4 } else { h };
                        let footprint = Footprint { offset: start, width: w, height: h, depth: 1, row_pitch: (TILE_BYTES / u64::from(rows)) as u32 };
                        let from = [tile[0] * w, tile[1] * h, tile[2]];
                        let extent = sub.extent();
                        // The last tiles of a level hang over its edges.
                        let (cw, ch) = (w.min(extent[0].saturating_sub(from[0])), h.min(extent[1].saturating_sub(from[1])));
                        if to_buffer {
                            let region = Region { left: from[0], top: from[1], front: from[2], right: from[0] + cw, bottom: from[1] + ch, back: from[2] + 1 };
                            self.copy_texture_to_buffer(buffer, &footprint, &sub, Some(region));
                        } else {
                            let region = Region { left: 0, top: 0, front: 0, right: cw, bottom: ch, back: 1 };
                            self.copy_buffer_to_texture(&sub, from, buffer, &footprint, Some(region));
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::metal4::{Device, Error};
    use crate::resource::{TextureDesc, flags};
    use crate::state::Storage;

    #[test]
    fn regions_and_ranges_pair_up_tile_by_tile() {
        let tiling = Tiling { tile: [128, 128, 1], mips: vec![[4, 2, 1], [2, 1, 1]], packed_mips: 3, packed_tiles: 1, slices: 2 };
        assert_eq!((tiling.total(), tiling.first_tile(1, 1), tiling.first_tile(4, 0)), (22, 11 + 8, 10));
        let whole = [((0, 0, [0; 3]), RegionSize { tiles: 11, block: None })];
        let r = runs(&tiling, &whole, &[(Range::Heap(5), 11)]);
        assert_eq!(
            r,
            [
                Run { level: 0, slice: 0, at: [0, 0, 0], count: 4, heap: Some(5) },
                Run { level: 0, slice: 0, at: [0, 1, 0], count: 4, heap: Some(9) },
                Run { level: 1, slice: 0, at: [0, 0, 0], count: 2, heap: Some(13) },
                Run { level: 2, slice: 0, at: [0, 0, 0], count: 1, heap: Some(15) },
            ]
        );
        let block = [((0, 1, [1, 0, 0]), RegionSize { tiles: 4, block: Some([2, 2, 1]) })];
        let r = runs(&tiling, &block, &[(Range::Null, 1), (Range::Skip, 1), (Range::Same(7), 2)]);
        assert_eq!(
            r,
            [
                Run { level: 0, slice: 1, at: [1, 0, 0], count: 1, heap: None },
                Run { level: 0, slice: 1, at: [1, 1, 0], count: 1, heap: Some(7) },
                Run { level: 0, slice: 1, at: [2, 1, 0], count: 1, heap: Some(7) },
            ]
        );
    }

    /// Tiles copied into a texture come back where they're mapped, read zero where they aren't,
    /// and show through a buffer mapped to the same memory.
    #[test]
    fn tiles_map_to_heap_memory() {
        let dev = match Device::new() {
            Ok(d) => d,
            Err(Error::NoDevice | Error::NoMetal4) => return,
            Err(e) => panic!("{e}"),
        };
        if !dev.supports_tiled_resources() {
            return;
        }
        let heap = dev.heap(16 << 16, Storage::Private).unwrap();
        let desc = TextureDesc { flags: flags::ALLOW_UNORDERED_ACCESS, mip_levels: 0, ..TextureDesc::tex2d(28, 1024, 512) };
        let tex = dev.reserved_texture(&desc).unwrap();
        let tiling = tex.tiling().unwrap();
        assert_eq!((tiling.tile, tiling.mips[0]), ([128, 128, 1], [8, 4, 1]));
        let buf = dev.reserved_buffer(4 << 16).unwrap();
        let up = dev.buffer(2 << 16, Storage::Shared).unwrap();
        // SAFETY: the GPU hasn't seen it.
        for (i, w) in unsafe { up.map::<u32>() }.unwrap().iter_mut().enumerate() {
            *w = i as u32 + 1;
        }
        let queue = dev.new_queue().unwrap();
        let at = Coordinate { x: 3, y: 2, z: 0, subresource: 0 };
        let two = RegionSize { tiles: 2, block: Some([2, 1, 1]) };
        queue.update_tile_mappings(Target::Texture(&tex), Some(&[(at, two)]), Some(&heap), &[(Range::Heap(6), 2)]);
        queue.update_tile_mappings(Target::Buffer(&buf), Some(&[(Coordinate { x: 1, ..at }, RegionSize { tiles: 1, block: None })]), Some(&heap), &[(Range::Heap(7), 1)]);
        let down = dev.buffer(4 << 16, Storage::Shared).unwrap();
        let mut list = dev.command_list().unwrap();
        list.copy_tiles(Target::Texture(&tex), at, two, &up, 0, false);
        list.resource_barrier(&[crate::barrier::Barrier::Transition { before: 0x400, after: 0x800, subject: crate::barrier::Subject::Unknown }]);
        let three = RegionSize { tiles: 3, block: Some([3, 1, 1]) };
        list.copy_tiles(Target::Texture(&tex), Coordinate { x: 2, ..at }, three, &down, 0, true);
        list.copy_tiles(Target::Buffer(&buf), Coordinate { x: 1, ..at }, RegionSize { tiles: 1, block: None }, &down, 3 << 16, true);
        list.close();
        queue.execute(&[&list]);
        let fence = dev.fence(0).unwrap();
        queue.signal(&fence, 1);
        assert!(fence.wait(1, Duration::from_secs(5)));
        // SAFETY: the GPU is done.
        let words = unsafe { down.map::<u32>() }.unwrap();
        let tile = 16384;
        assert_eq!((words[0], words[tile], words[2 * tile - 1], words[2 * tile]), (0, 1, tile as u32, tile as u32 + 1));
        assert!(words[3 * tile..].iter().any(|&w| w == tile as u32 + 1), "the buffer shares the texture's second tile");
    }
}
