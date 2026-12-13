//! Measures the CPU cost this D3D12-on-Metal-4 path adds: recording dispatches (each with a root
//! address change, like a game's per-draw constant updates), submitting, and the round trip from
//! submit to the CPU seeing the fence. Run with `cargo run --release -p doors-d3d12 --example overhead`.

#[cfg(target_os = "macos")]
fn main() {
    use std::time::{Duration, Instant};

    use doors_d3d12::metal4::Device;
    use doors_d3d12::state::Storage;

    const KERNEL: &str = r"
        #include <metal_stdlib>
        using namespace metal;
        kernel void touch(device uint *data [[buffer(0)]], uint i [[thread_position_in_grid]]) { data[i] += 1; }";

    let dev = Device::new().expect("Metal 4 device");
    println!("GPU: {}", dev.name());
    let pipeline = dev.compute_pipeline(KERNEL, "touch").unwrap();
    let buffers: Vec<_> = (0..64).map(|_| dev.buffer(64 * 4, Storage::SharedWriteCombined).unwrap()).collect();
    let fence = dev.fence(0).unwrap();
    let mut list = dev.command_list().unwrap();
    let mut value = 0;

    // Warm up pipelines, residency and allocator memory.
    for _ in 0..3 {
        list.reset();
        list.set_pipeline(&pipeline);
        for b in &buffers {
            list.set_root_address(0, b.gpu_address());
            list.dispatch([64, 1, 1], [64, 1, 1]);
        }
        list.close();
        dev.execute(&[&list]);
        value += 1;
        dev.signal(&fence, value);
        fence.wait(value, Duration::from_secs(5));
    }

    for &n in &[1_000usize, 10_000, 100_000] {
        list.reset();
        let t = Instant::now();
        list.set_pipeline(&pipeline);
        for i in 0..n {
            list.set_root_address(0, buffers[i % buffers.len()].gpu_address());
            list.dispatch([64, 1, 1], [64, 1, 1]);
        }
        list.close();
        let record = t.elapsed();
        let t = Instant::now();
        dev.execute(&[&list]);
        value += 1;
        dev.signal(&fence, value);
        let submit = t.elapsed();
        assert!(fence.wait(value, Duration::from_secs(30)));
        let total = t.elapsed();
        println!(
            "{n:>7} dispatches: record {:>6.1} ns/dispatch, submit {:>6.1} us, GPU done after {:>7.2} ms",
            record.as_nanos() as f64 / n as f64,
            submit.as_nanos() as f64 / 1e3,
            total.as_secs_f64() * 1e3,
        );
    }

    // Same work, but the game re-sets the same root every time (common in practice).
    let n = 100_000;
    list.reset();
    let t = Instant::now();
    list.set_pipeline(&pipeline);
    for _ in 0..n {
        list.set_pipeline(&pipeline);
        list.set_root_address(0, buffers[0].gpu_address());
        list.dispatch([64, 1, 1], [64, 1, 1]);
    }
    list.close();
    println!("{n:>7} dispatches, redundant state: record {:>6.1} ns/dispatch", t.elapsed().as_nanos() as f64 / n as f64);
    dev.execute(&[&list]);
    value += 1;
    dev.signal(&fence, value);
    fence.wait(value, Duration::from_secs(30));

    // Latency of an empty submission: the floor for any CPU<->GPU sync point.
    let mut samples = Vec::new();
    for _ in 0..200 {
        list.reset();
        list.close();
        let t = Instant::now();
        dev.execute(&[&list]);
        value += 1;
        dev.signal(&fence, value);
        fence.wait(value, Duration::from_secs(5));
        samples.push(t.elapsed());
    }
    samples.sort();
    println!(
        "empty submit -> fence seen by CPU: median {:.1} us, p99 {:.1} us",
        samples[samples.len() / 2].as_nanos() as f64 / 1e3,
        samples[samples.len() * 99 / 100].as_nanos() as f64 / 1e3
    );
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("Metal 4 is macOS-only");
}
