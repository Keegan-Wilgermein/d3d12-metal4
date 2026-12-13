//! Objects released a little later: Metal objects the GPU may still be using (a command buffer
//! still executing), whose last reference this layer would otherwise drop at once.

use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Long enough for any submitted frame's work to finish.
const DELAY: Duration = Duration::from_secs(2);

struct Held(#[allow(dead_code)] Box<dyn std::any::Any>);

// SAFETY: only Metal objects are held, which may be released from any thread.
unsafe impl Send for Held {}

static HELD: Mutex<Vec<(Instant, Held)>> = Mutex::new(Vec::new());

/// Keeps `value` for [`DELAY`], then drops it (on a later call).
pub fn drop_later<T: 'static>(value: T) {
    let now = Instant::now();
    let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
    held.retain(|(at, _)| now.duration_since(*at) < DELAY);
    held.push((now, Held(Box::new(value))));
}
