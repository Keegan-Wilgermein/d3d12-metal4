//! Query heaps: `BeginQuery`, `EndQuery` and `ResolveQueryData`.
//!
//! - Timestamps (`D3D12_QUERY_TYPE_TIMESTAMP`) go into a Metal 4 counter heap, written between
//!   encoders, and resolve to 64-bit values in the device's timestamp ticks
//!   ([`Device::timestamp_frequency`], which `GetTimestampFrequency` reports).
//! - Occlusion queries count samples into the heap's visibility-result buffer, which the render
//!   pass is opened with; a query spans draws within one pass, as Metal counts per pass.
//! - Pipeline statistics have no Metal equivalent. The vertices, primitives and compute threads
//!   of direct draws and dispatches are counted here instead, as if nothing were reused, clipped
//!   or culled; pixel shader invocations, and what's drawn indirectly, count as none.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::{
    MTL4BufferRange, MTL4CommandBuffer, MTL4ComputeCommandEncoder, MTL4CounterHeap, MTL4CounterHeapDescriptor,
    MTL4CounterHeapType, MTL4RenderCommandEncoder, MTLBuffer, MTLDevice, MTLStages, MTLVisibilityResultMode,
};

use crate::metal4::{Buffer, CommandList, Device, Error, Result};
use crate::state::Storage;

/// `D3D12_QUERY_HEAP_TYPE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueryHeapKind {
    Occlusion,
    Timestamp,
    PipelineStatistics,
    /// What stream output wrote ([`crate::stream_out`]).
    StreamOutput,
}

/// Entries per Metal counter heap: Metal's limit. Larger D3D12 heaps are several of them.
const CHUNK: u32 = 4096;

pub struct QueryHeap {
    kind: QueryHeapKind,
    count: u32,
    timestamps: Vec<Retained<ProtocolObject<dyn MTL4CounterHeap>>>,
    /// Occlusion results, 8 bytes per query; stream output's counts, 16.
    visibility: Option<Buffer>,
}

// SAFETY: Metal heaps and buffers may be used from any thread.
unsafe impl Send for QueryHeap {}
unsafe impl Sync for QueryHeap {}

impl QueryHeap {
    pub fn kind(&self) -> QueryHeapKind {
        self.kind
    }
}

/// `D3D12_QUERY_DATA_PIPELINE_STATISTICS`: eleven 64-bit counters.
const STATISTICS_SIZE: u64 = 88;
/// `D3D12_QUERY_DATA_SO_STATISTICS`: primitives written, and those there'd have been room to need.
const STREAM_SIZE: u64 = 16;

/// What a list has drawn and dispatched so far, in `D3D12_QUERY_DATA_PIPELINE_STATISTICS`'s order.
#[derive(Debug, Default)]
pub(crate) struct Statistics {
    totals: [u64; 11],
    /// Open queries, and the totals when they began.
    open: Vec<(u64, [u64; 11])>,
}

impl Statistics {
    pub(crate) fn dispatched(&mut self, groups: [u32; 3], threads: [u32; 3]) {
        self.totals[10] += groups.iter().chain(&threads).map(|n| u64::from(*n)).product::<u64>();
    }
}

impl CommandList {
    pub(crate) fn count_draw(&mut self, args: &[u32; 5]) {
        if self.statistics.open.is_empty() {
            return;
        }
        let (count, instances) = (args[0], u64::from(args[1]));
        let pipeline = self.graphics.pipeline.as_ref().and_then(|p| p.geometry);
        let primitives = match pipeline.and_then(|g| g.tessellation) {
            Some(t) => count / t.control_points.max(1),
            None => match self.ir_topology() {
                Some((_, _, overlap @ 1..)) => count.saturating_sub(overlap),
                Some((_, per_primitive, _)) => count / per_primitive,
                None => 0,
            },
        };
        let (vertices, primitives) = (u64::from(count) * instances, u64::from(primitives) * instances);
        let t = &mut self.statistics.totals;
        // IAVertices, IAPrimitives, VSInvocations, GSInvocations, GSPrimitives, CInvocations,
        // CPrimitives, PSInvocations, HSInvocations, DSInvocations, CSInvocations.
        for (i, n) in [(0, vertices), (1, primitives), (2, vertices)] {
            t[i] += n;
        }
        match pipeline {
            None => {
                t[5] += primitives;
                t[6] += primitives;
            }
            Some(g) if g.tessellation.is_some() => t[8] += primitives,
            Some(g) => t[3] += primitives * u64::from(g.gs_instances.max(1)),
        }
    }
}

impl Device {
    /// `CreateQueryHeap`.
    pub fn query_heap(&self, kind: QueryHeapKind, count: u32) -> Result<QueryHeap> {
        let count = count.max(1);
        let (timestamps, visibility) = match kind {
            QueryHeapKind::Timestamp => {
                let mut heaps = Vec::new();
                let mut left = count;
                while left > 0 {
                    let n = left.min(CHUNK);
                    let d = MTL4CounterHeapDescriptor::new();
                    d.setType(MTL4CounterHeapType::Timestamp);
                    // SAFETY: a plain count, within Metal's limit.
                    unsafe { d.setCount(n as usize) };
                    heaps.push(self.mtl().newCounterHeapWithDescriptor_error(&d).map_err(|e| Error::Metal {
                        what: "timestamp heap",
                        message: e.localizedDescription().to_string(),
                    })?);
                    left -= n;
                }
                (heaps, None)
            }
            QueryHeapKind::Occlusion => (Vec::new(), Some(self.buffer(count as usize * 8, Storage::Shared)?)),
            QueryHeapKind::StreamOutput => (Vec::new(), Some(self.buffer(count as usize * STREAM_SIZE as usize, Storage::Shared)?)),
            QueryHeapKind::PipelineStatistics => (Vec::new(), Some(self.buffer(count as usize * STATISTICS_SIZE as usize, Storage::Shared)?)),
        };
        Ok(QueryHeap { kind, count, timestamps, visibility })
    }

    /// The GPU's timestamp now (`GetClockCalibration`), in the ticks resolved timestamps use.
    pub fn gpu_timestamp(&self) -> u64 {
        let (mut cpu, mut gpu) = (0u64, 0u64);
        // SAFETY: two valid out-pointers.
        unsafe { self.mtl().sampleTimestamps_gpuTimestamp(std::ptr::NonNull::from(&mut cpu), std::ptr::NonNull::from(&mut gpu)) };
        gpu
    }

    /// Ticks per second of resolved timestamps (`GetTimestampFrequency`).
    pub fn timestamp_frequency(&self) -> u64 {
        self.mtl().queryTimestampFrequency()
    }
}

/// `D3D12_QUERY_TYPE`: OCCLUSION 0, BINARY_OCCLUSION 1, TIMESTAMP 2, PIPELINE_STATISTICS 3.
fn visibility_mode(query_type: u32) -> MTLVisibilityResultMode {
    if query_type == 1 { MTLVisibilityResultMode::Boolean } else { MTLVisibilityResultMode::Counting }
}

impl CommandList {
    #[track_caller]
    fn between_encoders(&mut self) {
        self.flush_clears();
        if self.render.is_some() {
            self.end_render_pass();
            self.graphics.pass_dirty = true;
        }
        self.end_compute();
    }

    /// `BeginQuery`: occlusion queries start counting (timestamps have no begin).
    pub fn begin_query(&mut self, heap: &QueryHeap, query_type: u32, index: u32) {
        let Some(buffer) = &heap.visibility else { return };
        crate::trace!("BeginQuery({query_type}, {index})");
        if index >= heap.count {
            crate::invalid!("BeginQuery past the heap's end");
            return;
        }
        if heap.kind == QueryHeapKind::StreamOutput {
            // D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0 is 4.
            if let Some(query) = self.stream.queries.get_mut(query_type.wrapping_sub(4) as usize) {
                *query = buffer.gpu_address() + u64::from(index) * STREAM_SIZE;
                self.barrier.add(MTLStages::Dispatch | MTLStages::Blit, MTLStages::Blit);
                self.end_compute();
                let range = NSRange { location: (u64::from(index) * STREAM_SIZE) as usize, length: STREAM_SIZE as usize };
                // SAFETY: the index was checked against the heap.
                unsafe { self.compute().fillBuffer_range_value(&buffer.buffer, range, 0) };
                self.barrier.add(MTLStages::Blit, MTLStages::Dispatch | MTLStages::Blit);
            }
            return;
        }
        if heap.kind == QueryHeapKind::PipelineStatistics {
            let query = buffer.gpu_address() + u64::from(index) * STATISTICS_SIZE;
            self.statistics.open.retain(|q| q.0 != query);
            self.statistics.open.push((query, self.statistics.totals));
            return;
        }
        // The pass must be opened with this heap's buffer.
        let same = self.graphics.visibility.as_ref().is_some_and(|b| std::ptr::eq(&**b, &*buffer.buffer));
        if !same {
            if self.render.is_some() {
                self.end_render_pass();
                self.graphics.pass_dirty = true;
            }
            self.graphics.visibility = Some(buffer.buffer.clone());
        }
        let mode = (visibility_mode(query_type), u64::from(index) * 8);
        self.graphics.visibility_mode = Some(mode);
        if let Some(enc) = self.render.as_deref() {
            // SAFETY: the offset is inside the pass's visibility buffer.
            unsafe { enc.setVisibilityResultMode_offset(mode.0, mode.1 as usize) };
        }
    }

    /// `EndQuery`: stops counting, or writes a timestamp.
    pub fn end_query(&mut self, heap: &QueryHeap, query_type: u32, index: u32) {
        if index >= heap.count {
            crate::invalid!("EndQuery past the heap's end");
            return;
        }
        match heap.kind {
            QueryHeapKind::Timestamp => {
                if crate::log::skipped("timestamps") {
                    return;
                }
                // Not in the open encoder: an encoder's timestamp marks when the GPU reaches it,
                // not when the work before it has finished, which is what D3D12's means.
                self.between_encoders();
                let chunk = &heap.timestamps[(index / CHUNK) as usize];
                // SAFETY: the index is inside that counter heap (checked above against the total).
                unsafe { self.command_buffer().writeTimestampIntoHeap_atIndex(chunk, (index % CHUNK) as usize) };
                self.timestamps += 1;
            }
            QueryHeapKind::Occlusion => {
                self.graphics.visibility_mode = None;
                if let Some(enc) = self.render.as_deref() {
                    // SAFETY: disabling needs no offset.
                    unsafe { enc.setVisibilityResultMode_offset(MTLVisibilityResultMode::Disabled, 0) };
                }
            }
            QueryHeapKind::StreamOutput => {
                if let Some(query) = self.stream.queries.get_mut(query_type.wrapping_sub(4) as usize) {
                    *query = 0;
                }
            }
            QueryHeapKind::PipelineStatistics => {
                let Some(buffer) = &heap.visibility else { return };
                let query = buffer.gpu_address() + u64::from(index) * STATISTICS_SIZE;
                let Some(at) = self.statistics.open.iter().position(|q| q.0 == query) else {
                    crate::invalid!("EndQuery of statistics that never began");
                    return;
                };
                let (_, before) = self.statistics.open.swap_remove(at);
                let totals = self.statistics.totals;
                let words: Vec<(u64, u32)> = (0..11)
                    .flat_map(|i| {
                        let n = totals[i] - before[i];
                        let to = query + 8 * i as u64;
                        [(to, n as u32), (to + 4, (n >> 32) as u32)]
                    })
                    .collect();
                self.write_buffer_immediate(&words);
            }
        }
    }

    /// `ResolveQueryData(heap, type, start, count, destination, offset)`.
    pub fn resolve_query_data(&mut self, heap: &QueryHeap, start: u32, count: u32, dst: &Buffer, offset: u64) {
        if heap.visibility.is_some() {
            crate::trace!("ResolveQueryData({start}, {count})");
        }
        if start + count > heap.count {
            crate::invalid!("ResolveQueryData past the heap's end");
            return;
        }
        match heap.kind {
            QueryHeapKind::Timestamp if crate::log::skipped("timestamps") => {
                let len = u64::from(count) * 8;
                let enc = self.compute();
                // SAFETY: the app's destination range.
                unsafe { enc.fillBuffer_range_value(&dst.buffer, objc2_foundation::NSRange { location: offset as usize, length: len as usize }, 0) };
            }
            QueryHeapKind::Timestamp => {
                self.between_encoders();
                // One resolve per Metal counter heap the range touches.
                let mut i = start;
                while i < start + count {
                    let (chunk, at) = ((i / CHUNK) as usize, i % CHUNK);
                    let n = (CHUNK - at).min(start + count - i);
                    let range = MTL4BufferRange { bufferAddress: dst.gpu_address() + offset + u64::from(i - start) * 8, length: u64::from(n) * 8 };
                    // SAFETY: the range was checked against the heap; the destination is the app's.
                    unsafe {
                        self.command_buffer().resolveCounterHeap_withRange_intoBuffer_waitFence_updateFence(
                            &heap.timestamps[chunk],
                            NSRange { location: at as usize, length: n as usize },
                            range,
                            None,
                            None,
                        )
                    };
                    i += n;
                }
            }
            QueryHeapKind::Occlusion => {
                let src = heap.visibility.as_ref().expect("an occlusion heap");
                // Visibility results land when their pass ends.
                self.flush_clears();
                if self.render.is_some() {
                    self.end_render_pass();
                    self.graphics.pass_dirty = true;
                }
                self.barrier.add(MTLStages::Fragment, MTLStages::Blit);
                self.copy_buffer_region(dst, offset, src, u64::from(start) * 8, u64::from(count) * 8);
            }
            QueryHeapKind::StreamOutput => {
                let src = heap.visibility.as_ref().expect("a stream output heap");
                self.end_compute();
                self.barrier.add(MTLStages::Dispatch, MTLStages::Blit);
                self.copy_buffer_region(dst, offset, src, u64::from(start) * STREAM_SIZE, u64::from(count) * STREAM_SIZE);
            }
            QueryHeapKind::PipelineStatistics => {
                let src = heap.visibility.as_ref().expect("a statistics heap");
                self.end_compute();
                self.barrier.add(MTLStages::Dispatch, MTLStages::Blit);
                self.copy_buffer_region(dst, offset, src, u64::from(start) * STATISTICS_SIZE, u64::from(count) * STATISTICS_SIZE);
            }
        }
    }
}

const _: fn(&ProtocolObject<dyn MTLBuffer>) = |_| {};
const _: fn(&ProtocolObject<dyn MTLDevice>) = |_| {};
const _: fn(&ProtocolObject<dyn MTL4ComputeCommandEncoder>) = |_| {};
const _: fn(&ProtocolObject<dyn MTL4RenderCommandEncoder>) = |_| {};
const _: fn(&ProtocolObject<dyn MTL4CommandBuffer>) = |_| {};

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn timestamps_resolve_in_order() {
        let dev = match Device::new() {
            Ok(d) => d,
            Err(Error::NoDevice | Error::NoMetal4) => return,
            Err(e) => panic!("{e}"),
        };
        // More than one Metal counter heap's worth, with the two queries in different ones.
        let big = dev.query_heap(QueryHeapKind::Timestamp, 8192).unwrap();
        assert_eq!(big.timestamps.len(), 2);
        let heap = dev.query_heap(QueryHeapKind::Timestamp, 2).unwrap();
        let out = dev.buffer(16, Storage::Shared).unwrap();
        let work = dev.buffer(1 << 20, Storage::Private).unwrap();
        let scratch = dev.buffer(1 << 20, Storage::Private).unwrap();
        let mut list = dev.command_list().unwrap();
        list.end_query(&heap, 2, 0);
        list.copy_buffer_region(&scratch, 0, &work, 0, 1 << 20);
        list.end_query(&heap, 2, 1);
        list.resolve_query_data(&heap, 0, 2, &out, 0);
        list.close();
        let fence = dev.fence(0).unwrap();
        dev.execute(&[&list]);
        dev.signal(&fence, 1);
        assert!(fence.wait(1, Duration::from_secs(5)));
        // SAFETY: the GPU is done.
        let t = unsafe { out.map::<u64>() }.unwrap();
        assert!(t[0] != 0 && t[1] >= t[0], "timestamps {t:?}");
        assert!(dev.timestamp_frequency() > 0);
    }
}

#[cfg(test)]
mod timing_tests {
    use std::time::{Duration, Instant};

    use super::*;

    fn device() -> Option<Device> {
        match Device::new() {
            Ok(d) => Some(d),
            Err(Error::NoDevice | Error::NoMetal4) => None,
            Err(e) => panic!("{e}"),
        }
    }

    /// Runs `copies` round trips of 64 MB between two buffers, timed with timestamp queries
    /// when `timed`: (GPU seconds by the timestamps, wall-clock seconds).
    fn copy_work(dev: &Device, copies: usize, timed: bool) -> (f64, f64) {
        let heap = dev.query_heap(QueryHeapKind::Timestamp, 2).unwrap();
        let out = dev.buffer(16, Storage::Shared).unwrap();
        let a = dev.buffer(64 << 20, Storage::Private).unwrap();
        let b = dev.buffer(64 << 20, Storage::Private).unwrap();
        let mut list = dev.command_list().unwrap();
        if timed {
            list.end_query(&heap, 2, 0);
        }
        for _ in 0..copies {
            list.copy_buffer_region(&b, 0, &a, 0, 64 << 20);
            list.copy_buffer_region(&a, 0, &b, 0, 64 << 20);
        }
        if timed {
            list.end_query(&heap, 2, 1);
            list.resolve_query_data(&heap, 0, 2, &out, 0);
        }
        list.close();
        let fence = dev.fence(0).unwrap();
        let t = Instant::now();
        dev.execute(&[&list]);
        dev.signal(&fence, 1);
        assert!(fence.wait(1, Duration::from_secs(20)), "GPU didn't finish ({copies} copies, timed {timed})");
        let wall = t.elapsed().as_secs_f64();
        // SAFETY: the GPU is done.
        let ts = unsafe { out.map::<u64>() }.unwrap();
        ((ts[1].wrapping_sub(ts[0])) as f64 / dev.timestamp_frequency() as f64, wall)
    }

    /// A list that writes timestamps on every recording gets a fresh command buffer after
    /// `TIMESTAMPS_PER_BUFFER` of them (Metal keeps a marker per timestamp for the command
    /// buffer's life), and its timestamps still come out right.
    #[test]
    fn lists_replace_command_buffers_full_of_timestamps() {
        let Some(dev) = device() else { return };
        let heap = dev.query_heap(QueryHeapKind::Timestamp, 2).unwrap();
        let out = dev.buffer(16, Storage::Shared).unwrap();
        let allocator = dev.allocator().unwrap();
        let mut list = dev.command_list_with(&allocator).unwrap();
        let first = list.command_buffer() as *const _ as *const () as usize;
        let fence = dev.fence(0).unwrap();
        let mut replaced = false;
        for round in 1..=600u64 {
            if round > 1 {
                assert!(allocator.reset());
                assert!(list.reset_with(&allocator));
            }
            list.end_query(&heap, 2, 0);
            list.end_query(&heap, 2, 1);
            list.resolve_query_data(&heap, 0, 2, &out, 0);
            list.close();
            dev.execute(&[&list]);
            dev.signal(&fence, round);
            assert!(fence.wait(round, Duration::from_secs(5)), "round {round} didn't finish");
            replaced |= list.command_buffer() as *const _ as *const () as usize != first;
            // SAFETY: the GPU is done.
            let ts = unsafe { out.map::<u64>() }.unwrap();
            assert!(ts[0] != 0 && ts[1] >= ts[0], "round {round}: timestamps {ts:?}");
        }
        assert!(replaced, "1200 timestamps should have replaced the command buffer");
        assert!(list.timestamps < super::super::metal4::TIMESTAMPS_PER_BUFFER + 2);
    }

    #[test]
    fn copies_alone_finish() {
        let Some(dev) = device() else { return };
        let (_, wall) = copy_work(&dev, 20, false);
        eprintln!("20 round trips of 64 MB: {wall:.3} s");
    }

    #[test]
    fn timestamps_alone_finish() {
        let Some(dev) = device() else { return };
        let (gpu, wall) = copy_work(&dev, 0, true);
        eprintln!("empty timed list: {gpu:.6} s by timestamps, {wall:.3} s wall");
    }

    /// Resolved timestamps over `timestamp_frequency` measure real time: GPU work timed both
    /// ways agrees within a factor of two.
    #[test]
    fn timestamps_measure_real_time() {
        let Some(dev) = device() else { return };
        // Other tests share the GPU and stretch the wall clock now and then: up to three tries.
        let mut tries = Vec::new();
        for _ in 0..3 {
            let (gpu, wall) = copy_work(&dev, 20, true);
            eprintln!("GPU timestamps say {gpu:.4} s, wall clock {wall:.4} s, frequency {} Hz", dev.timestamp_frequency());
            if gpu > wall * 0.5 && gpu < wall * 2.0 {
                return;
            }
            tries.push((gpu, wall));
        }
        panic!("timestamps vs wall clock (s): {tries:?}");
    }
}
