//! What a DXIL library (`lib_6_x`) exports: its functions and the state subobjects written in
//! HLSL, from the container's runtime data (`RDAT`) part.

/// `DXIL::ShaderKind` of a function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    RayGeneration,
    Intersection,
    AnyHit,
    ClosestHit,
    Miss,
    Callable,
    /// A library function no shader stage starts at, or a stage rays don't use.
    Other,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Function {
    /// The name in the bitcode (`\x01?Miss@@YAXUPayload@@@Z`).
    pub mangled: String,
    /// The name in HLSL, which D3D12 exports it by.
    pub name: String,
    pub kind: Kind,
}

/// A subobject of the library, by the name HLSL gives it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Subobject {
    /// `D3D12_STATE_OBJECT_FLAGS`.
    Config(u32),
    /// Serialized, as `CreateRootSignature` takes it.
    GlobalRootSignature(Vec<u8>),
    LocalRootSignature(Vec<u8>),
    /// A subobject's name, and the exports it applies to (none: all that have no other).
    Association(String, Vec<String>),
    ShaderConfig { payload: u32, attributes: u32 },
    PipelineConfig { recursion: u32, flags: u32 },
    HitGroup { procedural: bool, any_hit: String, closest_hit: String, intersection: String },
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Library {
    pub functions: Vec<Function>,
    pub subobjects: Vec<(String, Subobject)>,
}

fn word(b: &[u8], at: usize) -> Option<u32> {
    b.get(at..at.checked_add(4)?).map(|b| u32::from_le_bytes(b.try_into().unwrap()))
}

/// The bytes of a container's part.
pub(crate) fn part<'a>(container: &'a [u8], name: &[u8; 4]) -> Option<&'a [u8]> {
    if container.get(..4)? != b"DXBC" {
        return None;
    }
    (0..word(container, 28)? as usize).find_map(|i| {
        let at = word(container, 32 + 4 * i)? as usize;
        if container.get(at..at + 4)? != name {
            return None;
        }
        container.get(at + 8..(at + 8).checked_add(word(container, at + 4)? as usize)?)
    })
}

/// A table's records.
fn records(table: &[u8]) -> Option<Vec<&[u8]>> {
    let (count, stride) = (word(table, 0)? as usize, word(table, 4)? as usize);
    if stride == 0 {
        return Some(Vec::new());
    }
    Some(table.get(8..)?.chunks_exact(stride).take(count).collect())
}

impl Library {
    /// The exports of a DXIL container, or `None` if it isn't a library.
    pub fn parse(container: &[u8]) -> Option<Self> {
        let data = part(container, b"RDAT")?;
        // Version 0x10, the parts' count and offsets; each part its type and size, then itself.
        let (mut strings, mut arrays, mut functions, mut raw, mut subobjects): (&[u8], &[u8], &[u8], &[u8], &[u8]) = Default::default();
        for i in 0..word(data, 4)? as usize {
            let at = word(data, 8 + 4 * i)? as usize;
            let body = data.get(at + 8..(at + 8).checked_add(word(data, at + 4)? as usize)?)?;
            match word(data, at)? {
                1 => strings = body,
                2 => arrays = body,
                4 => functions = body,
                5 => raw = body,
                6 => subobjects = body,
                _ => {}
            }
        }
        let string = |at: u32| -> Option<String> {
            let s = strings.get(at as usize..)?;
            Some(String::from_utf8_lossy(&s[..s.iter().position(|b| *b == 0)?]).into_owned())
        };
        let mut library = Library::default();
        if !functions.is_empty() {
            for r in records(functions)? {
                library.functions.push(Function {
                    mangled: string(word(r, 0)?)?,
                    name: string(word(r, 4)?)?,
                    kind: match word(r, 16)? {
                        7 => Kind::RayGeneration,
                        8 => Kind::Intersection,
                        9 => Kind::AnyHit,
                        10 => Kind::ClosestHit,
                        11 => Kind::Miss,
                        12 => Kind::Callable,
                        _ => Kind::Other,
                    },
                });
            }
        }
        if !subobjects.is_empty() {
            for r in records(subobjects)? {
                let f = |i: usize| word(r, 8 + 4 * i);
                let blob = || raw.get(f(0)? as usize..(f(0)? as usize).checked_add(f(1)? as usize)?).map(<[u8]>::to_vec);
                let what = match word(r, 0)? {
                    0 => Subobject::Config(f(0)?),
                    1 => Subobject::GlobalRootSignature(blob()?),
                    2 => Subobject::LocalRootSignature(blob()?),
                    8 => {
                        // An index into the arrays: a count, then string offsets.
                        let at = f(1)? as usize;
                        let n = word(arrays, 4 * at)? as usize;
                        let names = (0..n).map(|i| string(word(arrays, 4 * (at + 1 + i))?)).collect::<Option<_>>()?;
                        Subobject::Association(string(f(0)?)?, names)
                    }
                    9 => Subobject::ShaderConfig { payload: f(0)?, attributes: f(1)? },
                    10 => Subobject::PipelineConfig { recursion: f(0)?, flags: 0 },
                    11 => Subobject::HitGroup {
                        procedural: f(0)? != 0,
                        any_hit: string(f(1)?)?,
                        closest_hit: string(f(2)?)?,
                        intersection: string(f(3)?)?,
                    },
                    12 => Subobject::PipelineConfig { recursion: f(0)?, flags: f(1)? },
                    _ => continue,
                };
                library.subobjects.push((string(word(r, 4)?)?, what));
            }
        }
        Some(library)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn libraries_list_their_exports() {
        let words = |v: &[u32]| v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        let strings = b"\0\x01?M@@Z\0M\0hit\0rs\0ch\0\0\0".to_vec();
        let at = |s: &str| strings.windows(s.len()).position(|w| w == s.as_bytes()).unwrap() as u32;
        let (mangled, name, hit, rs, ch) = (1, at("\0M\0") + 1, at("hit"), at("rs"), at("ch"));
        let functions = [words(&[1, 44]), words(&[mangled, name, 0, 0, 11, 8, 0, 0, 0, 0, 0])].concat();
        let subobjects = [
            words(&[3, 24]),
            words(&[2, rs, 0, 4, 0, 0]),
            words(&[8, 0, rs, 1, 0, 0]),
            words(&[11, hit, 1, 0, ch, 0]),
        ]
        .concat();
        let parts = [(1, strings.clone()), (2, words(&[9, 2, hit, name])), (4, functions), (5, b"blob".to_vec()), (6, subobjects)];
        let mut data = words(&[0x10, parts.len() as u32]);
        let mut offset = 8 + 4 * parts.len();
        for (_, p) in &parts {
            data.extend((offset as u32).to_le_bytes());
            offset += 8 + p.len();
        }
        for (ty, p) in &parts {
            data.extend(words(&[*ty, p.len() as u32]));
            data.extend(p);
        }
        let mut container = b"DXBC".to_vec();
        container.extend([0; 16]);
        container.extend(words(&[1, 0, 1, 36]));
        container.extend(b"RDAT");
        container.extend((data.len() as u32).to_le_bytes());
        container.extend(&data);
        let l = Library::parse(&container).unwrap();
        assert_eq!(l.functions, [Function { mangled: "\x01?M@@Z".into(), name: "M".into(), kind: Kind::Miss }]);
        assert_eq!(l.subobjects[0], ("rs".into(), Subobject::LocalRootSignature(b"blob".to_vec())));
        assert_eq!(l.subobjects[1].1, Subobject::Association("rs".into(), vec!["hit".into(), "M".into()]));
        let group = Subobject::HitGroup { procedural: true, any_hit: String::new(), closest_hit: "ch".into(), intersection: String::new() };
        assert_eq!(l.subobjects[2], ("hit".into(), group));
        // Damaged data is refused, not read past.
        assert_eq!(Library::parse(&container[..container.len() - 40]), None);
    }
}
