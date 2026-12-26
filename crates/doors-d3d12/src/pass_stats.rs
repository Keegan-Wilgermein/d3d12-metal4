//! `DOORS_D3D12_PASS_STATS=1`: render passes per frame, which call sites end them, which of
//! those were followed by a pass on the very same attachments (a split that cost a store and a
//! reload of the targets for nothing), and why barriers ended passes. Logged every 10 seconds.

use std::collections::HashMap;
use std::panic::Location;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

type Site = &'static Location<'static>;

#[derive(Default)]
struct Stats {
    since: Option<Instant>,
    frames: u64,
    passes: u64,
    ends: HashMap<Site, u64>,
    reopened: HashMap<Site, u64>,
    why: HashMap<String, u64>,
    /// GPU milliseconds by encoder kind and pipelines (with breadcrumbs on).
    gpu: HashMap<String, f64>,
    /// The same by the formats drawn to, with how many encoders.
    by_targets: HashMap<String, (f64, u64)>,
    /// Commits, their summed GPU time (start to end of each), and the union of those spans.
    commits: u64,
    commit_gpu: f64,
    spans: Vec<(f64, f64)>,
}

static STATS: Mutex<Option<Stats>> = Mutex::new(None);

thread_local! {
    /// The reason the last barrier on this thread gave for ending a pass.
    static LAST_WHY: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DOORS_D3D12_PASS_STATS").is_some_and(|v| v == "1"))
}

fn with(f: impl FnOnce(&mut Stats)) {
    let mut g = STATS.lock().unwrap_or_else(|e| e.into_inner());
    let s = g.get_or_insert_with(Stats::default);
    s.since.get_or_insert_with(Instant::now);
    f(s);
}

/// A render pass was opened.
pub fn opened() {
    with(|s| s.passes += 1);
}

/// An open render pass was ended at `at`.
pub fn ended(at: Site) {
    with(|s| *s.ends.entry(at).or_default() += 1);
}

/// The pass ended at `at` was followed by one on the same attachments.
pub fn reopened(at: Site) {
    let why = LAST_WHY.with(|w| std::mem::take(&mut *w.borrow_mut()));
    with(|s| {
        *s.reopened.entry(at).or_default() += 1;
        if !why.is_empty() {
            *s.why.entry(format!("reopened after {why}")).or_default() += 1;
        }
    });
}

/// The reason a barrier is about to end a pass (dirty or not), for [`reopened`].
pub fn ending_because(reason: String) {
    LAST_WHY.with(|w| *w.borrow_mut() = reason);
}

/// A commit ran on the GPU from `start` to `end` (seconds, Metal's clock).
pub fn commit(start: f64, end: f64) {
    if end > start && start > 0.0 {
        with(|s| {
            s.commits += 1;
            s.commit_gpu += end - start;
            s.spans.push((start, end));
        });
    }
}

/// An encoder took `ms` on the GPU; `label` is its breadcrumb summary.
pub fn gpu(label: &str, ms: f64) {
    // "render pass of N commands (first …, last …): 3x [a], 1x [b]" -> "render pass: [a], [b]"
    let kind = label.split(" of ").next().unwrap_or(label);
    let pipelines = label.split_once("): ").map_or("", |(_, p)| p);
    let pipelines: Vec<&str> = pipelines.split(", ").map(|p| p.split_once("x ").map_or(p, |(_, n)| n)).collect();
    let key: String = format!("{kind}: {}", pipelines.join(", ")).chars().take(160).collect();
    let targets = label.split_once("(dsv ").and_then(|(_, t)| t.split_once(']')).map_or(kind.to_owned(), |(t, _)| format!("dsv {t}]"));
    with(|s| {
        *s.gpu.entry(key).or_default() += ms;
        let t = s.by_targets.entry(targets).or_default();
        *t = (t.0 + ms, t.1 + 1);
    });
}

/// Why a barrier ended a pass.
pub fn why(reason: String) {
    with(|s| *s.why.entry(reason).or_default() += 1);
}

/// A frame was presented; logs and resets every 10 seconds.
pub fn frame() {
    with(|s| {
        s.frames += 1;
        if s.since.is_some_and(|t| t.elapsed().as_secs() < 10) {
            return;
        }
        let f = s.frames.max(1) as f64;
        let per_frame = |v: Vec<(String, u64)>| {
            let mut v = v;
            v.sort_by(|a, b| b.1.cmp(&a.1));
            v.iter().take(12).map(|(k, n)| format!("{k} {:.1}", *n as f64 / f)).collect::<Vec<_>>().join(", ")
        };
        let sites = |m: &HashMap<Site, u64>| {
            per_frame(m.iter().map(|(l, n)| (format!("{}:{}", l.file().rsplit('/').next().unwrap_or(""), l.line()), *n)).collect())
        };
        // The GPU's busy time is the union of the commits' spans (queues overlap).
        s.spans.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (mut busy, mut cur) = (0.0, None::<(f64, f64)>);
        for &(a, b) in &s.spans {
            match cur {
                Some((ca, cb)) if a <= cb => cur = Some((ca, cb.max(b))),
                Some((ca, cb)) => {
                    busy += cb - ca;
                    cur = Some((a, b));
                }
                None => cur = Some((a, b)),
            }
        }
        if let Some((ca, cb)) = cur {
            busy += cb - ca;
        }
        let wall = s.spans.first().zip(s.spans.iter().map(|x| x.1).max_by(f64::total_cmp)).map_or(0.0, |(a, b)| b - a.0);
        crate::unsupported!(
            "debug: commits {:.1}/frame, GPU time summed {:.2} ms/frame, GPU busy (union) {:.2} ms/frame of {:.2} ms/frame wall",
            s.commits as f64 / f,
            s.commit_gpu * 1000.0 / f,
            busy * 1000.0 / f,
            wall * 1000.0 / f
        );
        let mut gpu: Vec<_> = s.gpu.iter().collect();
        gpu.sort_by(|a, b| b.1.total_cmp(a.1));
        let total: f64 = s.gpu.values().sum();
        if total > 0.0 {
            crate::unsupported!("debug: GPU time {:.1} ms/frame by encoder; top:", total / f);
            for (k, ms) in gpu.iter().take(15) {
                crate::unsupported!("debug:   {:.2} ms/frame  {k}", **ms / f);
            }
            let mut by: Vec<_> = s.by_targets.iter().collect();
            by.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
            for (k, (ms, n)) in by.iter().take(16) {
                crate::unsupported!("debug:   targets {:.2} ms/frame in {:.1} encoders  {k}", ms / f, *n as f64 / f);
            }
        }
        #[cfg(target_os = "macos")]
        if let [n, time, longest] = crate::spare::made_again()
            && n > 0
        {
            crate::unsupported!("debug: pipelines made again when bound: {n}, {:.1} ms together, {:.1} ms at most", time as f64 / 1000.0, longest as f64 / 1000.0);
        }
        crate::unsupported!(
            "debug: pass stats: {:.1} render passes/frame over {} frames; ends/frame: {}; reopened on the same targets/frame: {}; notes/frame (barrier reasons, discards, presents): {}",
            s.passes as f64 / f,
            s.frames,
            sites(&s.ends),
            sites(&s.reopened),
            per_frame(s.why.iter().map(|(k, n)| (k.clone(), *n)).collect())
        );
        *s = Stats::default();
    });
}
