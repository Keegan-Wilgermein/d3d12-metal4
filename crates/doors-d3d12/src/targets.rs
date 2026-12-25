//! Large render targets that shaders may also write to (`ALLOW_UNORDERED_ACCESS`).
//!
//! Metal doesn't compress a texture that shaders may write to. An uncompressed one costs a
//! tile-based GPU a full store and reload for each render pass on it: about 1.3 ms a pass for a
//! 1080p G-buffer on an M3, against 0.1 to 0.4 compressed. Many games allow writes on every
//! target and never write most of them (Horizon Zero Dawn: none of the full-screen ones).
//!
//! So Doors notes, for each game, the kinds of target it draws to and whether it ever puts one
//! in the UNORDERED_ACCESS state. From the next launch on, kinds never written are made without
//! shader writes, compressed. Should the game write to one after all, it does so in a [`Twin`],
//! a writable texture that takes the contents over while the target is in that state.
//!
//! `DOORS_D3D12_COMPRESS_WRITABLE`: `1` compresses all of them (the twins then do the work, for
//! tests), `0` none.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use objc2_metal::{MTLDevice, MTLTexture};

use crate::metal4::{Allocation, Device, Error, Resident, Residency, Result};
use crate::resource::{Dimension, Texture, TextureDesc, flags};
use crate::state::Storage;

/// Targets smaller than this gain little.
const MIN_PIXELS: u64 = 1 << 18;
/// A kind counts as never written after this many frames of use without a write.
const PROVEN_AFTER: u64 = 1200;

/// Width, height, format, flags, mips, slices.
type Kind = [u32; 6];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Use {
    /// Drawn to, never written, since this frame.
    Since(u64),
    /// Never written for long enough.
    Unwritten,
    Written,
}

#[derive(Default)]
struct Known {
    kinds: BTreeMap<Kind, Use>,
    frame: u64,
    dirty: bool,
}

impl Known {
    fn parse(text: &str) -> Self {
        let mut known = Self::default();
        for line in text.lines() {
            let mut words = line.split_whitespace();
            let used = match words.next() {
                Some("written") => Use::Written,
                Some("unwritten") => Use::Unwritten,
                _ => continue,
            };
            let numbers: Vec<u32> = words.filter_map(|w| w.parse().ok()).collect();
            if let Ok(kind) = numbers.try_into() {
                known.kinds.insert(kind, used);
            }
        }
        known
    }

    fn text(&self) -> String {
        let mut out = String::from("# Doors: render targets this game's shaders write to, or never do\n");
        for (kind, used) in &self.kinds {
            let word = match used {
                Use::Written => "written",
                Use::Unwritten => "unwritten",
                Use::Since(_) => continue,
            };
            out += &format!("{word} {}\n", kind.map(|n| n.to_string()).join(" "));
        }
        out
    }

    fn note(&mut self, kind: Kind, written: bool) {
        let frame = self.frame;
        let used = self.kinds.entry(kind).or_insert(Use::Since(frame));
        if written && *used != Use::Written {
            *used = Use::Written;
            self.dirty = true;
        }
    }

    /// Whether there's something new to save.
    fn next_frame(&mut self) -> bool {
        self.frame += 1;
        if !self.frame.is_multiple_of(60) {
            return false;
        }
        for used in self.kinds.values_mut() {
            if matches!(used, Use::Since(then) if self.frame - *then >= PROVEN_AFTER) {
                *used = Use::Unwritten;
                self.dirty = true;
            }
        }
        std::mem::take(&mut self.dirty)
    }
}

/// The running game's file, beside the shader cache; `None` with that off.
fn file() -> Option<PathBuf> {
    let program = std::env::args_os().next()?.to_string_lossy().into_owned();
    let name = program.rsplit(['\\', '/']).next()?.split(".exe").next()?.trim();
    let name: String = name.chars().map(|c| if c.is_alphanumeric() || "-_ ".contains(c) { c } else { '_' }).collect();
    let cache = crate::shader_cache::dir()?;
    (!name.is_empty()).then(|| cache.with_file_name("d3d12-targets").join(format!("{name}.txt")))
}

fn with<R>(f: impl FnOnce(&mut Known) -> R) -> R {
    static KNOWN: OnceLock<Mutex<Known>> = OnceLock::new();
    let known = KNOWN.get_or_init(|| {
        Mutex::new(file().and_then(|p| std::fs::read_to_string(p).ok()).map_or_else(Known::default, |t| Known::parse(&t)))
    });
    f(&mut known.lock().unwrap_or_else(|e| e.into_inner()))
}

/// `DOORS_D3D12_COMPRESS_WRITABLE`.
fn forced() -> Option<bool> {
    static FORCED: OnceLock<Option<bool>> = OnceLock::new();
    *FORCED.get_or_init(|| match std::env::var("DOORS_D3D12_COMPRESS_WRITABLE").ok()?.as_str() {
        "1" => Some(true),
        "0" => Some(false),
        _ => None,
    })
}

/// The kind of a target this module is about.
fn kind(d: &TextureDesc) -> Option<Kind> {
    const BOTH: u32 = flags::ALLOW_RENDER_TARGET | flags::ALLOW_UNORDERED_ACCESS;
    /// ALLOW_SIMULTANEOUS_ACCESS: written with no barrier to say so. (Cross-adapter ones too.)
    const UNORDERED: u32 = 0x10 | 0x20;
    let fits = d.dimension == Dimension::Texture2D
        && d.sample_count <= 1
        && d.flags & BOTH == BOTH
        && d.flags & (UNORDERED | flags::CASTABLE) == 0
        && u64::from(d.width) * u64::from(d.height) >= if forced() == Some(true) { 1 } else { MIN_PIXELS }
        && crate::format::translate(d.format).is_some_and(|i| !i.typeless);
    fits.then_some([d.width, d.height, d.format, d.flags, d.mip_levels, d.depth_or_array_size])
}

/// Notes that a target was used, and whether shaders get to write to it.
pub fn note(desc: &TextureDesc, written: bool) {
    if let Some(kind) = kind(desc) {
        with(|k| k.note(kind, written));
    }
}

/// Whether [`note`] wants to hear of such a texture.
pub fn concerns(desc: &TextureDesc) -> bool {
    kind(desc).is_some()
}

/// `desc` without shader writes, if a target like it should be made that way.
pub fn compressed(desc: &TextureDesc) -> Option<TextureDesc> {
    let kind = kind(desc)?;
    let yes = forced().unwrap_or_else(|| with(|k| k.kinds.get(&kind) == Some(&Use::Unwritten)));
    yes.then(|| TextureDesc { flags: desc.flags & !flags::ALLOW_UNORDERED_ACCESS, ..*desc })
}

/// Called at each present: saves what was learned, now and then.
pub fn frame() {
    let Some(text) = with(|k| k.next_frame().then(|| k.text())) else { return };
    let Some(path) = file() else { return };
    // On a thread: the disk may be slow, and a lost file is only learned again.
    std::thread::spawn(move || {
        let temporary = path.with_extension("tmp");
        let _ = path.parent().map(std::fs::create_dir_all);
        if std::fs::write(&temporary, text).is_ok() {
            let _ = std::fs::rename(&temporary, &path);
        }
    });
}

/// The writable stand-in of a compressed target. It has no memory of its own to speak of until
/// it's first needed: Metal backs a texture when it becomes resident.
pub struct Twin {
    texture: Texture,
    awake: OnceLock<Arc<Resident>>,
    residency: Arc<Residency>,
}

impl Twin {
    pub fn texture(&self) -> &Texture {
        &self.texture
    }

    /// Whether it was ever used.
    pub fn awake(&self) -> bool {
        self.awake.get().is_some()
    }

    /// Makes it resident, for the submissions that follow.
    pub fn wake(&self) {
        self.awake.get_or_init(|| Resident::new(&self.residency, Allocation::Texture(self.texture.texture.clone())));
    }
}

impl Device {
    /// The twin of a target made from [`compressed`]'s answer to `desc`.
    pub fn twin(&self, desc: &TextureDesc) -> Result<Twin> {
        let desc = TextureDesc { flags: desc.flags | flags::CASTABLE, ..*desc };
        let metal = desc.metal(Storage::Private)?;
        let texture = self.mtl().newTextureWithDescriptor(&metal).ok_or(Error::Create("twin texture"))?;
        let id = crate::resource::resource_id(texture.gpuResourceID());
        let texture = Texture { texture, id, planes: (0, 1), d24: false, resident: None };
        Ok(Twin { texture, awake: OnceLock::new(), residency: self.residency().clone() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn targets_are_proven_unwritten_over_time() {
        let (a, b) = ([1920, 1080, 10, 5, 1, 1], [1024, 1024, 24, 5, 1, 1]);
        let mut k = Known::default();
        k.note(a, false);
        k.note(b, false);
        k.note(b, true);
        for _ in 0..60 {
            k.next_frame();
        }
        assert_eq!((k.kinds[&a], k.kinds[&b]), (Use::Since(0), Use::Written));
        let saves = (0..PROVEN_AFTER).filter(|_| k.next_frame()).count();
        assert_eq!((k.kinds[&a], saves), (Use::Unwritten, 1));
        let mut again = Known::parse(&k.text());
        assert_eq!(again.kinds, k.kinds);
        again.note(a, true);
        assert_eq!(again.kinds[&a], Use::Written, "one write is enough");
        assert!((0..60).any(|_| again.next_frame()));
        assert!(!again.text().contains("unwritten"));
    }

    #[test]
    fn only_large_plain_targets_concern_it() {
        let d = TextureDesc { dimension: Dimension::Texture2D, format: 10, width: 1920, height: 1080, depth_or_array_size: 1, mip_levels: 1, sample_count: 1, flags: 5 };
        assert!(concerns(&d));
        for other in [
            TextureDesc { flags: 1, ..d.clone() },
            TextureDesc { flags: 5 | 0x20, ..d.clone() },
            TextureDesc { width: 256, height: 256, ..d.clone() },
            TextureDesc { format: 9, ..d.clone() },
            TextureDesc { sample_count: 4, ..d.clone() },
        ] {
            assert!(!concerns(&other), "{other:?}");
        }
    }
}
