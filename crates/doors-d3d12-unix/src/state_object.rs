//! Ray tracing: `ID3D12StateObject`, and D3D12's structures for acceleration structures.
//!
//! A state object's description is an array of subobjects: shader libraries, hit groups, root
//! signatures, configuration, and which exports each applies to. Libraries can hold subobjects
//! of their own, written in HLSL. An export takes the subobject associated with it by name, else
//! the default one, the description's own before a library's.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use doors_d3d12::acceleration::{Geometry, Inputs, Postbuild, Shape};
use doors_d3d12::dxil_library::{Kind as ShaderKind, Library, Subobject};
use doors_d3d12::metal4::CommandList;
use doors_d3d12::rays::{Description, HitGroup, Import, RayPipeline, Shader, plain_name, same_name};
use doors_d3d12::shader::RootSignatureObject;

use crate::Call;
use crate::com::{self, Guid, Header, Kind, Object, hr};
use crate::device::Device;
use crate::generated as g;
use crate::pipeline;
use crate::types::{self, u32_at, u64_at};

pub struct StateObject {
    description: Description,
    /// None for collections.
    pub pipeline: Option<Arc<RayPipeline>>,
    /// `SetPipelineStackSize`: Metal sizes its own stack, so it's only given back.
    stack: AtomicU64,
}

static IIDS: [Guid; 4] = [g::IID_ID3D12OBJECT, g::IID_ID3D12DEVICECHILD, g::IID_ID3D12PAGEABLE, g::IID_ID3D12STATEOBJECT];
pub static PROPERTIES_IIDS: [Guid; 3] =
    [g::IID_ID3D12STATEOBJECTPROPERTIES, g::IID_ID3D12STATEOBJECTPROPERTIES1, g::IID_ID3D12STATEOBJECTPROPERTIES2];

/// `D3D12_STATE_OBJECT_TYPE`.
const COLLECTION: u32 = 0;
const RAYTRACING_PIPELINE: u32 = 3;
/// `D3D12_STATE_OBJECT_FLAG_ALLOW_STATE_OBJECT_ADDITIONS`.
const ALLOW_ADDITIONS: u32 = 4;

pub fn this<'a>(ptr: u64) -> Option<&'a Object<StateObject>> {
    // SAFETY: a state object pointer from the game.
    unsafe { com::get::<StateObject>(ptr, Kind::StateObject) }
}

type Signature = Arc<RootSignatureObject>;

/// Something exports are associated with.
#[derive(Clone)]
enum Value {
    Global(Signature),
    Local(Signature),
    Shader(u32, u32),
    Pipeline(u32, u32),
}

impl Value {
    fn same_type(&self, other: &Value) -> bool {
        std::mem::discriminant(self) == std::mem::discriminant(other)
    }
}

/// One subobject and what it's for.
struct Associable {
    value: Value,
    /// Its name in a library, or its address in the description.
    name: String,
    address: u64,
    /// The library it's in, whose exports it's a default for; none for the description's own.
    library: Option<usize>,
    /// Associated with these exports.
    exports: Vec<String>,
    /// Associated with everything that has no other.
    default: bool,
}

/// `(count, WCHAR **)`.
fn names(count: u32, array: u64) -> Vec<String> {
    (0..u64::from(count)).map(|i| com::wide(u64_at(array, 8 * i))).collect()
}

fn optional(name: u64) -> Option<String> {
    Some(com::wide(name)).filter(|n| !n.is_empty())
}

/// `D3D12_EXPORT_DESC`s: each name, and the one it had.
fn exports(count: u32, array: u64) -> Vec<(String, String)> {
    (0..u64::from(count))
        .map(|i| {
            let at = array + 24 * i;
            let name = com::wide(u64_at(at, 0));
            let from = optional(u64_at(at, 8)).unwrap_or_else(|| name.clone());
            (name, from)
        })
        .collect()
}

fn import(name: Option<String>) -> Option<Import> {
    name.map(|name| Import { name, shader: None })
}

/// A state object being put together.
#[derive(Default)]
struct Builder {
    description: Description,
    /// The library of each of `description.shaders` that's new.
    from: Vec<(String, usize)>,
    associables: Vec<Associable>,
}

impl Builder {
    fn library(&mut self, dev: &Object<Device>, desc: u64, index: usize) -> Result<(), String> {
        let (code, len) = (u64_at(desc, 0) as *const u8, u64_at(desc, 8) as usize);
        if code.is_null() {
            return Err("a DXIL library with no code".into());
        }
        // SAFETY: the game's bytecode of `len` bytes.
        let bytes: Arc<[u8]> = unsafe { std::slice::from_raw_parts(code, len) }.into();
        let library = Library::parse(&bytes).ok_or("a DXIL library without runtime data")?;
        let wanted = exports(u32_at(desc, 16), u64_at(desc, 24));
        // The names a function or subobject is exported by: its own if the desc lists none.
        let exported = |name: &str, mangled: &str| -> Vec<String> {
            if wanted.is_empty() {
                return vec![name.to_owned()];
            }
            wanted.iter().filter(|(_, from)| from == name || from == mangled).map(|(to, _)| to.clone()).collect()
        };
        for f in &library.functions {
            if f.kind == ShaderKind::Other {
                continue;
            }
            for name in exported(&f.name, &f.mangled) {
                self.from.push((name.clone(), index));
                let shader = Shader { name, library: bytes.clone(), entry: f.name.clone(), kind: f.kind, global: None, local: None };
                self.description.shaders.push(shader);
            }
        }
        let signature = |blob: &[u8]| dev.inner.core.root_signature(blob).map(Arc::new).map_err(|e| format!("a library's root signature: {e}"));
        for (name, s) in &library.subobjects {
            let value = match s {
                Subobject::GlobalRootSignature(b) => Value::Global(signature(b)?),
                Subobject::LocalRootSignature(b) => Value::Local(signature(b)?),
                Subobject::ShaderConfig { payload, attributes } => Value::Shader(*payload, *attributes),
                Subobject::PipelineConfig { recursion, flags } => Value::Pipeline(*recursion, *flags),
                Subobject::HitGroup { procedural, any_hit, closest_hit, intersection } => {
                    let shader = |n: &String| import(Some(n.clone()).filter(|n| !n.is_empty()));
                    for name in exported(name, name) {
                        self.from.push((name.clone(), index));
                        self.description.groups.push(HitGroup {
                            name,
                            procedural: *procedural,
                            closest_hit: shader(closest_hit),
                            any_hit: shader(any_hit),
                            intersection: shader(intersection),
                            local: None,
                        });
                    }
                    continue;
                }
                Subobject::Config(f) => {
                    self.description.open |= f & ALLOW_ADDITIONS != 0;
                    continue;
                }
                Subobject::Association(..) => continue,
            };
            for name in exported(name, name) {
                self.associables.push(Associable { value: value.clone(), name, address: 0, library: Some(index), exports: Vec::new(), default: false });
            }
        }
        for (_, s) in &library.subobjects {
            if let Subobject::Association(name, exports) = s {
                self.associate(|a| a.library == Some(index) && a.name == *name, exports.clone());
            }
        }
        Ok(())
    }

    /// Associates one subobject with exports, or with none: all that have no other.
    fn associate(&mut self, which: impl Fn(&Associable) -> bool, exports: Vec<String>) -> bool {
        let Some(a) = self.associables.iter_mut().find(|a| which(a)) else { return false };
        a.default |= exports.is_empty();
        a.exports.extend(exports);
        true
    }

    fn collection(&mut self, desc: u64) -> Result<(), String> {
        let from = this(u64_at(desc, 0)).ok_or("not a collection")?;
        let from = &from.inner.description;
        let wanted = exports(u32_at(desc, 8), u64_at(desc, 16));
        let exported = |name: &str| -> Vec<String> {
            if wanted.is_empty() {
                return vec![name.to_owned()];
            }
            wanted.iter().filter(|(_, from)| same_name(from, name)).map(|(to, _)| to.clone()).collect()
        };
        let d = &mut self.description;
        for s in &from.shaders {
            d.shaders.extend(exported(&s.name).into_iter().map(|name| Shader { name, ..s.clone() }));
        }
        for h in &from.groups {
            d.groups.extend(exported(&h.name).into_iter().map(|name| HitGroup { name, ..h.clone() }));
        }
        d.shader_config = d.shader_config.or(from.shader_config);
        d.pipeline_config = d.pipeline_config.or(from.pipeline_config);
        Ok(())
    }

    /// The value of `like`'s type for an export, by D3D12's order of preference.
    fn find(&self, like: impl Fn(&Value) -> bool, export: &str) -> Option<&Value> {
        let of_type = || self.associables.iter().filter(|a| like(&a.value));
        let library = self.from.iter().find(|(n, _)| same_name(n, export)).map(|(_, l)| *l);
        let explicit = |a: &&Associable| a.exports.iter().any(|e| same_name(e, export));
        let own = |a: &&Associable| a.library.is_none();
        let near = |a: &&Associable| a.library.is_some() && a.library == library;
        // Alone of its type in its scope and never associated: a default too.
        let lone = |a: &&Associable| {
            a.exports.is_empty() && self.associables.iter().filter(|b| b.library == a.library && b.value.same_type(&a.value)).count() == 1
        };
        of_type()
            .find(|a| own(a) && explicit(a))
            .or_else(|| of_type().find(|a| !own(a) && explicit(a)))
            .or_else(|| of_type().find(|a| own(a) && a.default))
            .or_else(|| of_type().find(|a| own(a) && lone(a)))
            .or_else(|| of_type().find(|a| near(a) && a.default))
            .or_else(|| of_type().find(|a| near(a) && lone(a)))
            .map(|a| &a.value)
    }

    fn finish(mut self) -> Description {
        let mut d = std::mem::take(&mut self.description);
        let global = |name: &str| match self.find(|v| matches!(v, Value::Global(_)), name) {
            Some(Value::Global(s)) => Some(s.clone()),
            _ => None,
        };
        let local = |name: &str| match self.find(|v| matches!(v, Value::Local(_)), name) {
            Some(Value::Local(s)) => Some(s.clone()),
            _ => None,
        };
        let settle = |s: &mut Shader| {
            s.global = s.global.take().or_else(|| global(&s.name));
            s.local = s.local.take().or_else(|| local(&s.name));
        };
        d.shaders.iter_mut().for_each(settle);
        d.link();
        for h in &mut d.groups {
            h.local = h.local.take().or_else(|| local(&h.name));
            for shader in h.imports().filter_map(|i| i.shader.as_mut()) {
                settle(shader);
            }
        }
        // One of each per pipeline, so any will do.
        for a in &self.associables {
            match a.value {
                Value::Shader(p, t) => {
                    let (p0, t0) = d.shader_config.unwrap_or_default();
                    d.shader_config = Some((p.max(p0), t.max(t0)));
                }
                Value::Pipeline(r, f) => d.pipeline_config = Some((r, f)),
                _ => {}
            }
        }
        d
    }
}

fn describe(dev: &Object<Device>, desc: u64, grow_from: Option<&StateObject>) -> Result<Description, String> {
    // D3D12_STATE_OBJECT_DESC: type, count, then `D3D12_STATE_SUBOBJECT`s, 16 bytes each.
    let (count, array) = (u64::from(u32_at(desc, 4)), u64_at(desc, 8));
    let mut b = Builder::default();
    if let Some(from) = grow_from {
        b.description = from.description.clone();
        let ends = [b.description.shaders.len(), b.description.groups.len()];
        b.description.grown_from.push(ends);
    }
    for i in 0..count {
        let at = array + 16 * i;
        let (ty, p) = (u32_at(at, 0), u64_at(at, 8));
        if p == 0 {
            return Err(format!("subobject {i} is null"));
        }
        let signature = || pipeline::root_signature(u64_at(p, 0)).map(|r| r.inner.core.clone());
        let value = match ty {
            0 => {
                b.description.open |= u32_at(p, 0) & ALLOW_ADDITIONS != 0;
                continue;
            }
            // A null root signature is an empty one.
            1 => signature().map(Value::Global),
            2 => signature().map(Value::Local),
            3 | 7 | 8 => continue, // node masks; associations, once everything's there
            5 => {
                b.library(dev, p, i as usize)?;
                continue;
            }
            6 => {
                b.collection(p)?;
                b.description.open = true;
                continue;
            }
            9 => Some(Value::Shader(u32_at(p, 0), u32_at(p, 4))),
            10 => Some(Value::Pipeline(u32_at(p, 0), 0)),
            11 => {
                let name = |at| import(optional(u64_at(p, at)));
                b.description.groups.push(HitGroup {
                    name: com::wide(u64_at(p, 0)),
                    procedural: u32_at(p, 8) != 0,
                    any_hit: name(16),
                    closest_hit: name(24),
                    intersection: name(32),
                    local: None,
                });
                continue;
            }
            12 => Some(Value::Pipeline(u32_at(p, 0), u32_at(p, 4))),
            other => return Err(format!("subobject type {other}")),
        };
        if let Some(value) = value {
            b.associables.push(Associable { value, name: String::new(), address: at, library: None, exports: Vec::new(), default: false });
        }
    }
    for i in 0..count {
        let at = array + 16 * i;
        let (ty, p) = (u32_at(at, 0), u64_at(at, 8));
        let (to, exports) = match ty {
            7 | 8 => (u64_at(p, 0), names(u32_at(p, 8), u64_at(p, 16))),
            _ => continue,
        };
        if ty == 7 {
            b.associate(|a| a.address == to, exports);
        } else {
            // By name, overriding the library's own associations of these exports.
            let name = com::wide(to);
            let Some(value) = b.associables.iter().find(|a| a.library.is_some() && a.name == name).map(|a| a.value.clone()) else { continue };
            let default = exports.is_empty();
            b.associables.push(Associable { value, name: String::new(), address: 0, library: None, exports, default });
        }
    }
    Ok(b.finish())
}

/// `CreateStateObject`, and `AddToStateObject` with the one to grow from.
pub fn create(dev: &Object<Device>, desc: u64, grow_from: Option<&Object<StateObject>>, riid: u64, out: u64) -> u64 {
    if desc == 0 {
        return hr::E_INVALIDARG;
    }
    let ty = u32_at(desc, 0);
    if ty != COLLECTION && ty != RAYTRACING_PIPELINE {
        doors_d3d12::unsupported!("state object type {ty}");
        return hr::E_INVALIDARG;
    }
    if !dev.inner.core.supports_ray_tracing() {
        return hr::E_INVALIDARG;
    }
    let description = match describe(dev, desc, grow_from.map(|f| &f.inner)) {
        Ok(d) => d,
        Err(why) => {
            crate::errors::note(&format!("CreateStateObject: {why}"));
            return hr::E_INVALIDARG;
        }
    };
    let pipeline = if ty == COLLECTION {
        description.convert_ahead();
        None
    } else {
        match dev.inner.core.ray_pipeline(&description, grow_from.and_then(|from| from.inner.pipeline.as_ref())) {
            Ok(mut p) => {
                let raygen = description.shaders.iter().find(|s| s.kind == ShaderKind::RayGeneration);
                p.set_label(raygen.map_or("rays", |s| plain_name(&s.name)));
                Some(Arc::new(p))
            }
            Err(e) => {
                crate::errors::note(&format!("ray tracing pipeline: {e}"));
                return hr::E_INVALIDARG;
            }
        }
    };
    let object = StateObject { description, pipeline, stack: AtomicU64::new(0) };
    com::make(g::VTBL_ID3D12STATEOBJECT, Kind::StateObject, &IIDS, Some(&dev.header), object, riid, out)
}

/// `ID3D12StateObjectProperties`, an object of its own that keeps its state object.
struct Properties(*const Header);

// SAFETY: a counted reference to an object that is itself shared between threads.
unsafe impl Send for Properties {}
unsafe impl Sync for Properties {}

impl Drop for Properties {
    fn drop(&mut self) {
        // SAFETY: the reference taken in `properties`.
        com::release(unsafe { &*self.0 });
    }
}

/// `QueryInterface` of a state object for its properties.
pub fn properties(state_object: &Header, riid: u64, out: u64) -> u64 {
    com::add_ref(state_object);
    com::make(g::VTBL_ID3D12STATEOBJECTPROPERTIES2, Kind::StateObjectProperties, &PROPERTIES_IIDS, None, Properties(state_object), riid, out)
}

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_SERIALIZATION`: two sizes, not one.
const SERIALIZATION: u32 = 2;

/// Shader stack sizes, for apps that add them up. Metal needs no size, so it's a plausible one.
const SHADER_STACK: u64 = 32;

pub fn method(index: usize, c: &mut Call) -> Option<u64> {
    if !(g::ID3D12STATEOBJECTPROPERTIES_GETSHADERIDENTIFIER..=g::ID3D12STATEOBJECTPROPERTIES2_GETGLOBALROOTSIGNATUREFORSHADER).contains(&index) {
        return None;
    }
    // SAFETY: `This` of a properties method, which holds its state object.
    let object = unsafe {
        let p = com::get::<Properties>(c.args[0], Kind::StateObjectProperties)?;
        com::get::<StateObject>(p.inner.0 as u64, Kind::StateObject)?
    };
    let so = &object.inner;
    let known = |name: &str| {
        // "group::anyhit" names a hit group's shader.
        let name = name.split("::").next().unwrap_or(name);
        so.description.shader(name).is_some() || so.description.groups.iter().any(|h| same_name(&h.name, name))
    };
    Some(match index {
        // A pointer that lives as long as the state object.
        g::ID3D12STATEOBJECTPROPERTIES_GETSHADERIDENTIFIER => {
            let name = com::wide(c.args[1]);
            match so.pipeline.as_ref().and_then(|p| p.identifier(&name)) {
                Some(id) => id.as_ptr() as u64,
                None => {
                    doors_d3d12::trace!("GetShaderIdentifier: no export {name}");
                    0
                }
            }
        }
        g::ID3D12STATEOBJECTPROPERTIES_GETSHADERSTACKSIZE => {
            if known(&com::wide(c.args[1])) { SHADER_STACK } else { 0xffff_ffff }
        }
        g::ID3D12STATEOBJECTPROPERTIES_GETPIPELINESTACKSIZE => match so.stack.load(Ordering::Relaxed) {
            0 => SHADER_STACK * (3 + 2 * u64::from(so.description.pipeline_config.map_or(1, |c| c.0))),
            n => n,
        },
        g::ID3D12STATEOBJECTPROPERTIES_SETPIPELINESTACKSIZE => {
            so.stack.store(c.args[1], Ordering::Relaxed);
            0
        }
        // Programs are for work graphs and generic pipelines.
        g::ID3D12STATEOBJECTPROPERTIES1_GETPROGRAMIDENTIFIER => {
            // SAFETY: the hidden return pointer.
            unsafe { types::write(c.args[1], [0u64; 4]) };
            c.args[1]
        }
        g::ID3D12STATEOBJECTPROPERTIES2_GETGLOBALROOTSIGNATUREFORSHADER => {
            // SAFETY: the state object holds a reference on its device, one of ours.
            let dev = unsafe { com::get::<Device>(com::device_of(&object.header) as u64, Kind::Device)? };
            match so.description.shader(&com::wide(c.args[1])).and_then(|s| s.global.clone()) {
                Some(s) => pipeline::hand_root_signature(dev, s, c.args[2], c.args[3]),
                None => hr::E_INVALIDARG,
            }
        }
        _ => hr::E_INVALIDARG,
    })
}

/// `CreateRootSignatureFromSubobjectInLibrary(node, library, size, name, riid, out)`.
pub fn root_signature_in_library(dev: &Object<Device>, c: &Call) -> u64 {
    if c.args[2] == 0 {
        return hr::E_INVALIDARG;
    }
    // SAFETY: the game's library of that many bytes.
    let bytes = unsafe { std::slice::from_raw_parts(c.args[2] as *const u8, c.args[3] as usize) };
    let name = com::wide(c.args[4]);
    let found = Library::parse(bytes).and_then(|l| {
        l.subobjects.into_iter().find_map(|(n, s)| match s {
            Subobject::GlobalRootSignature(b) | Subobject::LocalRootSignature(b) if n == name => Some(b),
            _ => None,
        })
    });
    match found.map(|b| dev.inner.core.root_signature(&b)) {
        Some(Ok(rs)) => pipeline::hand_root_signature(dev, Arc::new(rs), c.args[5], c.args[6]),
        Some(Err(e)) => {
            doors_d3d12::unsupported!("CreateRootSignatureFromSubobjectInLibrary {name}: {e}");
            hr::E_INVALIDARG
        }
        None => hr::E_INVALIDARG,
    }
}

// ---- Acceleration structures ----

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS`, and its flags.
fn inputs(p: u64) -> Option<(Inputs, u32)> {
    let (ty, flags, count, layout, data) = (u32_at(p, 0), u32_at(p, 4), u32_at(p, 8), u32_at(p, 12), u64_at(p, 16));
    if ty == 0 {
        return Some((Inputs::Instances { count, address: data, pointers: layout == 1 }, flags));
    }
    let geometry = |i: u64| {
        // An array of descs, or of pointers to them.
        let at = if layout == 1 { u64_at(data, 8 * i) } else { data + 56 * i };
        let u = at + 8;
        let shape = match u32_at(at, 0) {
            0 => Shape::Triangles {
                transform: u64_at(u, 0),
                index_format: u32_at(u, 8),
                vertex_format: u32_at(u, 12),
                index_count: u32_at(u, 16),
                vertex_count: u32_at(u, 20),
                indices: u64_at(u, 24),
                vertices: u64_at(u, 32),
                stride: u64_at(u, 40),
            },
            1 => Shape::Boxes { count: u64_at(u, 0), address: u64_at(u, 8), stride: u64_at(u, 16) },
            other => {
                doors_d3d12::unsupported!("raytracing geometry type {other}");
                return None;
            }
        };
        Some(Geometry { flags: u32_at(at, 4), shape })
    };
    Some((Inputs::Geometry((0..u64::from(count)).map(geometry).collect::<Option<_>>()?), flags))
}

/// `GetRaytracingAccelerationStructurePrebuildInfo(inputs, out)`.
pub fn prebuild_info(dev: &Object<Device>, c: &Call) {
    let p = inputs(c.args[1]).map(|(i, flags)| dev.inner.core.acceleration_prebuild(&i, flags)).unwrap_or_default();
    // SAFETY: a `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO *`.
    unsafe { types::write(c.args[2], [p.result, p.scratch, p.update_scratch]) };
}

/// `BuildRaytracingAccelerationStructure(desc, postbuild_count, postbuild)`.
pub fn build(core: &mut CommandList, desc: u64, count: u32, after: u64) {
    if desc == 0 {
        return;
    }
    let Some((i, flags)) = inputs(desc + 8) else { return };
    let dest = u64_at(desc, 0);
    core.build_acceleration_structure(&i, flags, dest, u64_at(desc, 32), u64_at(desc, 40));
    for i in 0..u64::from(count) {
        postbuild(core, after + 16 * i, dest, 0, true);
    }
}

/// One `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC` for a structure, the
/// `index`th it's for.
pub fn postbuild(core: &mut CommandList, desc: u64, source: u64, index: u64, built_here: bool) {
    if desc == 0 {
        return;
    }
    let (dest, ty) = (u64_at(desc, 0), u32_at(desc, 8));
    let what = match ty {
        0 => Postbuild::CompactedSize,
        3 => Postbuild::CurrentSize,
        _ => {
            doors_d3d12::unsupported!("acceleration structure postbuild info {ty} (tools, serialization): zero");
            Postbuild::None
        }
    };
    if ty == SERIALIZATION {
        core.acceleration_postbuild(what, source, dest + 16 * index, built_here);
        core.acceleration_postbuild(what, source, dest + 16 * index + 8, built_here);
    } else {
        core.acceleration_postbuild(what, source, dest + 8 * index, built_here);
    }
}
