//! Bring-up diagnostics, switched on with `DOORS_D3D12_LOG`. They make it quick to find what a
//! game uses that this layer doesn't handle yet.
//!
//! - unset or `off`: nothing. The cost is one relaxed atomic load at each check.
//! - `warn` (or `1`): each unsupported feature, fallback or invalid call, printed the first time
//!   it happens, with a count of every occurrence written as a summary when the process exits.
//! - `trace`: all of that, plus a line for each command recorded (draws, dispatches, passes,
//!   clears, pipeline binds, submits).
//!
//! Output goes to stderr, or to the file named by `DOORS_D3D12_LOG_FILE`. Under Wine a game's
//! stderr is often lost, so use the file there.
//!
//! Sites use the [`unsupported!`](crate::unsupported), [`invalid!`](crate::invalid) and
//! [`trace!`](crate::trace) macros, which skip formatting when the level is too low.

use std::collections::HashMap;
use std::fmt;
use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum Level {
    Off = 0,
    Warn = 1,
    Trace = 2,
}

/// What a report is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    /// A D3D12 feature this layer doesn't implement yet: it was skipped or approximated.
    Unsupported,
    /// A call D3D12 itself rejects or leaves undefined (the debug layer would flag it).
    Invalid,
    /// One recorded command (trace level only, never deduplicated).
    Trace,
}

impl Kind {
    fn label(self) -> &'static str {
        match self {
            Kind::Unsupported => "unsupported",
            Kind::Invalid => "invalid",
            Kind::Trace => "trace",
        }
    }
}

const UNSET: u8 = u8::MAX;
static LEVEL: AtomicU8 = AtomicU8::new(UNSET);

struct Sink {
    file: Option<std::fs::File>,
    /// Occurrences of each distinct warning, in first-seen order.
    seen: HashMap<(Kind, String), u64>,
    order: Vec<(Kind, String)>,
}

static SINK: Mutex<Option<Sink>> = Mutex::new(None);

/// Whether `DOORS_D3D12_SKIP` (a comma-separated list) names `what`: a debugging switch that
/// skips a kind of GPU work, to find which one breaks a game (`gs`: emulated geometry shader
/// draws, `indirect`: ExecuteIndirect, `nullviews`: null views as empty descriptors instead
/// of zero stand-ins, `zerofill`: zero-filling new allocations, `uavonly`: draws with no render
/// or depth target, `passwrites`: ending passes for barriers on what their pixel shaders wrote,
/// `directcalls`: calls jumping straight to Wine's dispatcher, `sparepipelines`: letting go of
/// pipelines the game hasn't bound).
pub fn skipped(what: &str) -> bool {
    if !SKIPPING.load(Ordering::Relaxed) {
        return false;
    }
    let mut guard = SKIP.lock().unwrap_or_else(|e| e.into_inner());
    let list = guard.get_or_insert_with(|| {
        let list = skip_list(&std::env::var("DOORS_D3D12_SKIP").unwrap_or_default());
        SKIPPING.store(!list.is_empty(), Ordering::Relaxed);
        list
    });
    list.iter().any(|s| s == what)
}

/// What [`skipped`] matches; read from the environment on first use, then replaced by the
/// control file's. `SKIPPING` is false when it's known to be empty.
static SKIP: Mutex<Option<Vec<String>>> = Mutex::new(None);
static SKIPPING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

fn skip_list(s: &str) -> Vec<String> {
    s.split(',').map(|s| s.trim().to_owned()).filter(|s| !s.is_empty()).collect()
}

/// Called at each present. With logging to a file, `<DOORS_D3D12_LOG_FILE>.ctl` steers a running
/// game: `trace N` traces the next N frames, `skip a,b` replaces `DOORS_D3D12_SKIP`. The file is
/// read and deleted about once a second.
pub fn frame() {
    static FRAMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static TRACING: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
    let was = level();
    if was == Level::Off {
        return;
    }
    let n = FRAMES.fetch_add(1, Ordering::Relaxed);
    crate::trace!("---- present {n}");
    if TRACING.load(Ordering::Relaxed) > 0 && TRACING.fetch_sub(1, Ordering::Relaxed) == 1 {
        LEVEL.store(Level::Warn as u8, Ordering::Relaxed);
    }
    if !n.is_multiple_of(30) {
        return;
    }
    let Some(path) = std::env::var_os("DOORS_D3D12_LOG_FILE") else { return };
    let path = std::path::PathBuf::from(path).with_added_extension("ctl");
    let Ok(text) = std::fs::read_to_string(&path) else { return };
    let _ = std::fs::remove_file(&path);
    for line in text.lines() {
        match line.trim().split_once(' ').unwrap_or((line.trim(), "")) {
            ("trace", n) => {
                TRACING.store(n.trim().parse().unwrap_or(1), Ordering::Relaxed);
                LEVEL.store(Level::Trace as u8, Ordering::Relaxed);
            }
            ("skip", what) => {
                let list = skip_list(what);
                SKIPPING.store(!list.is_empty(), Ordering::Relaxed);
                *SKIP.lock().unwrap_or_else(|e| e.into_inner()) = Some(list);
            }
            _ => {}
        }
    }
}

/// The current level, read from the environment on first use.
#[inline]
pub fn level() -> Level {
    match LEVEL.load(Ordering::Relaxed) {
        0 => Level::Off,
        1 => Level::Warn,
        2 => Level::Trace,
        _ => init(),
    }
}

#[cold]
fn init() -> Level {
    let level = match std::env::var("DOORS_D3D12_LOG").unwrap_or_default().to_ascii_lowercase().as_str() {
        "" | "0" | "off" | "none" => Level::Off,
        "trace" | "2" | "all" => Level::Trace,
        _ => Level::Warn,
    };
    set_level(level);
    level
}

/// Overrides the environment, for tests and for a front end that reads its own config.
pub fn set_level(level: Level) {
    let previous = LEVEL.swap(level as u8, Ordering::Relaxed);
    if level > Level::Off && previous == UNSET {
        extern "C" fn at_exit() {
            write_summary();
        }
        // SAFETY: registering a plain function with no captured state.
        unsafe { libc::atexit(at_exit) };
    }
}

fn with_sink<R>(f: impl FnOnce(&mut Sink) -> R) -> R {
    let mut guard = SINK.lock().unwrap_or_else(|e| e.into_inner());
    let sink = guard.get_or_insert_with(|| Sink {
        file: std::env::var_os("DOORS_D3D12_LOG_FILE").and_then(|p| {
            std::fs::OpenOptions::new().create(true).append(true).open(p).ok()
        }),
        seen: HashMap::new(),
        order: Vec::new(),
    });
    f(sink)
}

fn emit(sink: &mut Sink, line: &str) {
    match &mut sink.file {
        Some(file) => {
            let _ = writeln!(file, "{line}");
        }
        None => eprintln!("{line}"),
    }
}

/// Which thread recorded a traced command: lists are recorded on several at once.
fn thread_id() -> u64 {
    let mut id = 0;
    // SAFETY: the calling thread's own ID.
    unsafe { libc::pthread_threadid_np(0, &mut id) };
    id
}

/// Records one report. Warnings print the first time each distinct message appears; later
/// ones only count. Use the macros rather than calling this directly.
pub fn report(kind: Kind, message: fmt::Arguments) {
    let message = message.to_string();
    with_sink(|sink| {
        if kind == Kind::Trace {
            emit(sink, &format!("doors-d3d12: [{:x}] {message}", thread_id()));
            return;
        }
        let key = (kind, message);
        let count = sink.seen.entry(key.clone()).or_insert(0);
        *count += 1;
        if *count == 1 {
            emit(sink, &format!("doors-d3d12: {}: {}", kind.label(), key.1));
            sink.order.push(key);
        }
    });
}

/// Every distinct warning so far with how often it happened, in first-seen order.
pub fn summary() -> Vec<(Kind, String, u64)> {
    with_sink(|sink| sink.order.iter().map(|k| (k.0, k.1.clone(), sink.seen[k])).collect())
}

/// Writes [`summary`] to the log. Runs at exit when logging is on.
pub fn write_summary() {
    let entries = summary();
    if entries.is_empty() {
        return;
    }
    with_sink(|sink| {
        emit(sink, &format!("doors-d3d12: summary: {} distinct issue(s)", entries.len()));
        for (kind, message, count) in &entries {
            emit(sink, &format!("doors-d3d12:   {count:>8}x {}: {message}", kind.label()));
        }
    });
}

/// A D3D12 feature that isn't implemented yet: `unsupported!("topology {t}: drawn as triangles")`.
#[macro_export]
macro_rules! unsupported {
    ($($arg:tt)*) => {
        if $crate::log::level() >= $crate::log::Level::Warn {
            $crate::log::report($crate::log::Kind::Unsupported, format_args!($($arg)*));
        }
    };
}

/// A call D3D12 itself rejects or leaves undefined.
#[macro_export]
macro_rules! invalid {
    ($($arg:tt)*) => {
        if $crate::log::level() >= $crate::log::Level::Warn {
            $crate::log::report($crate::log::Kind::Invalid, format_args!($($arg)*));
        }
    };
}

/// One recorded command, at trace level.
#[macro_export]
macro_rules! trace {
    ($($arg:tt)*) => {
        if $crate::log::level() >= $crate::log::Level::Trace {
            $crate::log::report($crate::log::Kind::Trace, format_args!($($arg)*));
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warnings_are_counted_once_each() {
        set_level(Level::Warn);
        for _ in 0..3 {
            crate::unsupported!("log test feature {}", 42);
        }
        crate::invalid!("log test misuse");
        crate::trace!("not recorded at warn level");
        let s = summary();
        let find = |m: &str| s.iter().find(|e| e.1 == m).map(|e| (e.0, e.2));
        assert_eq!(find("log test feature 42"), Some((Kind::Unsupported, 3)));
        assert_eq!(find("log test misuse"), Some((Kind::Invalid, 1)));
        assert_eq!(find("not recorded at warn level"), None);
    }
}
