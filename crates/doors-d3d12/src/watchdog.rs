//! A debugging watchdog for GPU-side waits (on with logging): finds the wait a stalled queue
//! is stuck on.
//!
//! `ID3D12CommandQueue::Wait` and Doors' own waits become Metal event waits, which never time
//! out: a queue whose fence value never comes just stops, and Metal reports nothing. Each wait
//! not already satisfied when it's queued is noted here, with the last value each event was
//! signalled to (and from which queue, or the CPU). A thread checks every second and logs any
//! wait still unmet after two.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLSharedEvent;

struct Wait {
    queue: u32,
    event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    value: u64,
    what: &'static str,
    since: Instant,
    reported: bool,
}

// SAFETY: shared events may be read from any thread.
unsafe impl Send for Wait {}

#[derive(Default)]
struct State {
    waits: Vec<Wait>,
    /// Event address to (who signals it last: queue id, or u32::MAX for the CPU; value).
    signals: HashMap<usize, (u32, u64)>,
}

fn state() -> Option<&'static Mutex<State>> {
    if crate::log::level() < crate::log::Level::Warn {
        return None;
    }
    static STATE: OnceLock<Mutex<State>> = OnceLock::new();
    let s = STATE.get_or_init(|| {
        std::thread::spawn(watch);
        Mutex::new(State::default())
    });
    Some(s)
}

fn key(event: &ProtocolObject<dyn MTLSharedEvent>) -> usize {
    std::ptr::from_ref(event).cast::<u8>() as usize
}

/// A queue waits on `event` for `value` (`what` says why).
pub(crate) fn waits(queue: u32, event: &ProtocolObject<dyn MTLSharedEvent>, value: u64, what: &'static str) {
    let Some(s) = state() else { return };
    if event.signaledValue() >= value {
        return;
    }
    s.lock().unwrap_or_else(|e| e.into_inner()).waits.push(Wait {
        queue,
        event: event.retain(),
        value,
        what,
        since: Instant::now(),
        reported: false,
    });
}

/// `event` is signalled to `value` by `queue` (`None`: the CPU).
pub(crate) fn signals(queue: Option<u32>, event: &ProtocolObject<dyn MTLSharedEvent>, value: u64) {
    let Some(s) = state() else { return };
    s.lock().unwrap_or_else(|e| e.into_inner()).signals.insert(key(event), (queue.unwrap_or(u32::MAX), value));
}

fn watch() {
    loop {
        std::thread::sleep(Duration::from_secs(1));
        let Some(s) = state() else { return };
        let mut st = s.lock().unwrap_or_else(|e| e.into_inner());
        let State { waits, signals } = &mut *st;
        waits.retain(|w| w.event.signaledValue() < w.value);
        for w in waits.iter_mut().filter(|w| !w.reported && w.since.elapsed() > Duration::from_secs(2)) {
            w.reported = true;
            let last = match signals.get(&key(&w.event)) {
                Some((q, v)) if *q == u32::MAX => format!("last signalled to {v} from the CPU"),
                Some((q, v)) => format!("last signal queued: {v} on queue {q}"),
                None => "never signalled".to_owned(),
            };
            crate::unsupported!(
                "stuck GPU wait: queue {} waits on {} {:p} for {} for {:.0} s; it's at {}; {last}",
                w.queue,
                w.what,
                &*w.event,
                w.value,
                w.since.elapsed().as_secs_f64(),
                w.event.signaledValue()
            );
        }
    }
}
