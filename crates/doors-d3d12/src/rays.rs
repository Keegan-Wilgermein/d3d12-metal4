//! Ray tracing pipelines (`ID3D12StateObject`) and `DispatchRays`.
//!
//! The converter's shaders read D3D12's shader tables as they are. A shader record starts with a
//! 32-byte identifier, which Metal reads as an entry of an intersection function buffer: its
//! first 8 bytes are the handle of the hit group's intersection function. The next 8 are the
//! place of the record's shader in the pipeline's visible function table. The local root
//! arguments follow, laid out as D3D12 lays them out.
//!
//! A pipeline is one Metal compute pipeline with every shader linked to it. Its kernel is the ray
//! generation shader when there's just one. With more, the shader table decides on the GPU, so
//! they become functions too, called by the converter's own kernel.

use std::collections::HashMap;
use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSString};
use objc2_metal::*;

use crate::dxil_library::Kind;
use crate::metal4::{Allocation, Bind, CommandList, Device, Error, Pipeline, Resident, Result};
use crate::shader::{self, Converted, RayFunction, RayOptions, RootSignatureObject, Stage};

/// `kIRRayDispatchArgumentsBindPoint`.
pub(crate) const ARGUMENTS_SLOT: usize = 3;
/// `D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES`.
pub const IDENTIFIER_BYTES: usize = 32;
/// `D3D12_DISPATCH_RAYS_DESC`'s size.
pub const DESC_BYTES: usize = 104;

type Signature = Option<Arc<RootSignatureObject>>;

/// A library's function, exported from a state object.
#[derive(Clone)]
pub struct Shader {
    pub name: String,
    pub library: Arc<[u8]>,
    /// Its HLSL name there.
    pub entry: String,
    pub kind: Kind,
    pub global: Signature,
    pub local: Signature,
}

/// A shader a hit group names. It may come later, from the state object a collection joins.
#[derive(Clone)]
pub struct Import {
    pub name: String,
    pub shader: Option<Shader>,
}

/// `D3D12_HIT_GROUP_DESC`.
#[derive(Clone)]
pub struct HitGroup {
    pub name: String,
    pub procedural: bool,
    pub closest_hit: Option<Import>,
    pub any_hit: Option<Import>,
    pub intersection: Option<Import>,
    pub local: Signature,
}

impl HitGroup {
    pub fn imports(&mut self) -> impl Iterator<Item = &mut Import> {
        [&mut self.closest_hit, &mut self.any_hit, &mut self.intersection].into_iter().flatten()
    }
}

/// Everything a state object holds, its associations worked out.
#[derive(Clone, Default)]
pub struct Description {
    pub shaders: Vec<Shader>,
    pub groups: Vec<HitGroup>,
    /// `MaxPayloadSizeInBytes` and `MaxAttributeSizeInBytes`.
    pub shader_config: Option<(u32, u32)>,
    /// `MaxTraceRecursionDepth` and `D3D12_RAYTRACING_PIPELINE_FLAGS`.
    pub pipeline_config: Option<(u32, u32)>,
    /// Shaders may be added, or came from a collection: they're compiled to fit any others.
    pub open: bool,
    /// How many shaders and groups there were before each `AddToStateObject`. Those keep their
    /// places in the function table, and so their identifiers.
    pub grown_from: Vec<[usize; 2]>,
}

/// A ray tracing pipeline.
pub struct RayPipeline {
    pub(crate) pipeline: Pipeline,
    /// The visible function table's resource ID.
    table: u64,
    identifiers: HashMap<String, [u8; IDENTIFIER_BYTES]>,
    _table: Retained<ProtocolObject<dyn MTLVisibleFunctionTable>>,
    _resident: Arc<Resident>,
    /// Also keeps the static samplers records point to.
    description: Description,
    /// The pipeline this one was grown from, whose intersection functions shader records name.
    _parent: Option<Arc<RayPipeline>>,
}

// SAFETY: Metal pipelines and function tables may be used from any thread; the table is only
// written before it's shared.
unsafe impl Send for RayPipeline {}
unsafe impl Sync for RayPipeline {}

/// One Metal function to make: a shader, or an intersection and any-hit shader in one.
struct Unit<'a> {
    stage: Stage,
    shader: &'a Shader,
    any_hit: Option<&'a Shader>,
    procedural: bool,
    global: Option<&'a Arc<RootSignatureObject>>,
    local: Option<&'a Arc<RootSignatureObject>>,
}

impl<'a> Unit<'a> {
    /// What makes two units the same function.
    fn id(&self) -> impl PartialEq + use<'a> {
        let shader = |s: &'a Shader| (s.library.as_ptr(), s.entry.as_str());
        (self.stage as i32, shader(self.shader), self.any_hit.map(shader), self.procedural, self.local.map(|l| l.converter.key))
    }

    fn convert(&self, options: &RayOptions) -> Result<Converted> {
        let function = |s: &'a Shader| RayFunction { library: &s.library, entry: &s.entry };
        shader::convert_ray(
            self.stage,
            function(self.shader),
            self.any_hit.map(function),
            self.procedural,
            self.global.map(|g| &g.converter),
            self.local.map(|l| &l.converter),
            options,
        )
    }
}

/// `f` of each item, on a few threads.
fn in_parallel<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = std::thread::available_parallelism().map_or(2, |n| n.get() / 2).clamp(1, items.len().max(1));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut out: Vec<(usize, R)> = std::thread::scope(|s| {
        let work = || {
            let mut mine = Vec::new();
            loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(item) = items.get(i) else { return mine };
                mine.push((i, f(item)));
            }
        };
        let others: Vec<_> = (1..threads).map(|_| s.spawn(work)).collect();
        let mut all = work();
        for o in others {
            all.extend(o.join().expect("a shader conversion thread"));
        }
        all
    });
    out.sort_by_key(|(i, _)| *i);
    out.into_iter().map(|(_, r)| r).collect()
}

/// Whether two names are one export's: apps may use the HLSL name or the mangled one.
pub fn same_name(a: &str, b: &str) -> bool {
    a == b || plain_name(a) == plain_name(b)
}

/// The HLSL name in a mangled one (`\x01?Miss@@YAXUPayload@@@Z`), as the HLSL compiler finds it.
pub fn plain_name(name: &str) -> &str {
    let n = name.strip_prefix('\x01').unwrap_or(name);
    match n.strip_prefix('?') {
        Some(rest) => rest.split('@').next().unwrap_or(rest),
        None => n,
    }
}

impl Description {
    pub fn shader(&self, name: &str) -> Option<&Shader> {
        self.shaders.iter().find(|s| same_name(&s.name, name))
    }

    /// Finds the shaders hit groups name that weren't there before.
    pub fn link(&mut self) {
        let shaders = &self.shaders;
        for import in self.groups.iter_mut().flat_map(HitGroup::imports).filter(|i| i.shader.is_none()) {
            import.shader = shaders.iter().find(|s| same_name(&s.name, &import.name)).cloned();
        }
    }

    /// The functions to make, and for each hit group, its closest-hit and intersection
    /// functions among them.
    #[allow(clippy::type_complexity)]
    fn units(&self) -> Result<(Vec<Unit<'_>>, Vec<[Option<usize>; 2]>)> {
        // The pipeline's global root signature, for shaders with none of their own.
        let global = self.shaders.iter().find_map(|s| s.global.as_ref());
        let mut units: Vec<Unit<'_>> = Vec::new();
        let mut groups = Vec::new();
        let mut from = [0, 0];
        for to in self.grown_from.iter().copied().chain([[self.shaders.len(), self.groups.len()]]) {
            for shader in &self.shaders[from[0]..to[0]] {
                let stage = match shader.kind {
                    Kind::RayGeneration => Stage::RayGeneration,
                    Kind::Miss => Stage::Miss,
                    Kind::Callable => Stage::Callable,
                    _ => continue,
                };
                let global = shader.global.as_ref().or(global);
                units.push(Unit { stage, shader, any_hit: None, procedural: false, global, local: shader.local.as_ref() });
            }
            for group in &self.groups[from[1]..to[1]] {
                groups.push(Self::group_units(group, global, &mut units)?);
            }
            from = to;
        }
        Ok((units, groups))
    }

    fn group_units<'a>(group: &'a HitGroup, global: Option<&'a Arc<RootSignatureObject>>, units: &mut Vec<Unit<'a>>) -> Result<[Option<usize>; 2]> {
        let find = |import: &'a Option<Import>| match import {
            Some(Import { shader: None, name }) => {
                invalid!("hit group {} names shader {name}, which the state object lacks", group.name);
                Err(Error::Create("hit group"))
            }
            Some(i) => Ok(i.shader.as_ref()),
            None => Ok(None),
        };
        let (closest, any, intersection) = (find(&group.closest_hit)?, find(&group.any_hit)?, find(&group.intersection)?);
        let wanted = [
            closest.map(|s| (Stage::ClosestHit, s)),
            match (intersection, any) {
                (Some(i), _) => Some((Stage::Intersection, i)),
                (None, a) => a.map(|s| (Stage::AnyHit, s)),
            },
        ];
        Ok(wanted.map(|w| {
            let (stage, shader) = w?;
            let any_hit = if stage == Stage::Intersection { any } else { None };
            let local = shader.local.as_ref().or(group.local.as_ref());
            let global = shader.global.as_ref().or(global);
            let unit = Unit { stage, shader, any_hit, procedural: group.procedural, global, local };
            Some(units.iter().position(|u| u.id() == unit.id()).unwrap_or_else(|| {
                units.push(unit);
                units.len() - 1
            }))
        }))
    }

    fn options(&self, units: &[Unit<'_>]) -> RayOptions {
        let (recursion, flags) = self.pipeline_config.unwrap_or((1, 0));
        // Converted shaders set aside 16 bytes at least. Told of exactly 8, they lose attributes of
        // one word: they're written as a word and read as two, at an address that suits neither.
        let attribute_bytes = self.shader_config.map_or(32, |c| c.1).max(16);
        let mut masks = (!self.open).then_some([0u64; 4]);
        if let Some(m) = &mut masks {
            for u in units {
                let to = match u.stage {
                    Stage::ClosestHit => 0,
                    Stage::Miss => 1,
                    Stage::Intersection | Stage::AnyHit => 2,
                    Stage::Callable => 3,
                    _ => continue,
                };
                for s in [Some(u.shader), u.any_hit].into_iter().flatten() {
                    match shader::ray_intrinsics(RayFunction { library: &s.library, entry: &s.entry }) {
                        Ok(used) => m[to] |= used,
                        Err(_) => return RayOptions { attribute_bytes, flags, recursion, indirect: true, masks: None },
                    }
                }
            }
        }
        let indirect = self.open || self.shaders.iter().filter(|s| s.kind == Kind::RayGeneration).count() != 1;
        RayOptions { attribute_bytes, flags, recursion, indirect, masks }
    }

    /// Converts a collection's shaders ahead of the pipelines that will use them.
    pub fn convert_ahead(&self) {
        if self.shader_config.is_none() || self.pipeline_config.is_none() || self.shaders.iter().any(|s| s.global.is_none()) {
            return; // the pipeline's settings decide
        }
        if let Ok((units, _)) = self.units() {
            let options = self.options(&units);
            in_parallel(&units, |u| u.convert(&options).is_ok());
        }
    }
}

fn handle_id(h: &ProtocolObject<dyn MTLFunctionHandle>) -> u64 {
    // SAFETY: `MTLResourceID` is one 64-bit integer.
    unsafe { std::mem::transmute::<MTLResourceID, u64>(h.gpuResourceID()) }
}

impl Device {
    /// `CreateStateObject` of a ray tracing pipeline, or `AddToStateObject` to `parent`.
    pub fn ray_pipeline(&self, d: &Description, parent: Option<&Arc<RayPipeline>>) -> Result<RayPipeline> {
        let device = self.mtl();
        let fail = |what: &'static str| {
            move |e: Retained<objc2_foundation::NSError>| Error::Metal { what, message: e.localizedDescription().to_string() }
        };
        let (units, groups) = d.units()?;
        let options = d.options(&units);
        trace!("ray tracing pipeline: {} functions, {} hit groups, {options:?}", units.len(), groups.len());
        let functions = in_parallel(&units, |u| -> Result<_> {
            let c = u.convert(&options)?;
            let library = shader::load_library(device, &c.metallib)?;
            // Intersection functions are called something longer, but there's one per library.
            library.functionNames().firstObject().and_then(|name| library.newFunctionWithName(&name)).ok_or(Error::Create("ray tracing function"))
        })
        .into_iter()
        .collect::<Result<Vec<_>>>()?;

        let is_kernel = |i: usize| !options.indirect && units[i].stage == Stage::RayGeneration;
        let kernel = match (0..units.len()).find(|i| is_kernel(*i)) {
            Some(i) => functions[i].clone(),
            None => {
                let global = units.iter().find_map(|u| u.global).map(|g| &g.converter);
                let library = shader::load_library(device, &shader::ray_dispatch_kernel(global, &options)?)?;
                library.newFunctionWithName(&NSString::from_str("RaygenIndirection")).ok_or(Error::Create("ray dispatch kernel"))?
            }
        };
        let linked: Vec<_> = (0..units.len()).filter(|i| !is_kernel(*i)).map(|i| functions[i].clone()).collect();
        let pd = MTLComputePipelineDescriptor::new();
        pd.setComputeFunction(Some(&kernel));
        let link = MTLLinkedFunctions::new();
        link.setFunctions(Some(&NSArray::from_retained_slice(&linked)));
        pd.setLinkedFunctions(Some(&link));
        // Each trace calls a hit or miss shader, which may trace again; the kernel may call the
        // ray generation shader; and callable shaders may call each other.
        let callable = units.iter().any(|u| u.stage == Stage::Callable);
        let depth = options.recursion.max(1) + u32::from(options.indirect) + if callable { 2 } else { 0 };
        pd.setMaxCallStackDepth(depth as usize);
        let state = device
            .newComputePipelineStateWithDescriptor_options_reflection_error(&pd, MTLPipelineOption::None, None)
            .map_err(fail("ray tracing pipeline"))?;

        // Entry 0 stays empty: it's what a null shader identifier names.
        let td = MTLVisibleFunctionTableDescriptor::new();
        // SAFETY: a count, and indices below it.
        unsafe { td.setFunctionCount(units.len() + 1) };
        let table = state.newVisibleFunctionTableWithDescriptor(&td).ok_or(Error::Create("visible function table"))?;
        let mut handles = vec![0u64; units.len()];
        for (i, f) in functions.iter().enumerate().filter(|(i, _)| !is_kernel(*i)) {
            let h = state.functionHandleWithFunction(f).ok_or(Error::Create("function handle"))?;
            if matches!(units[i].stage, Stage::Intersection | Stage::AnyHit) {
                handles[i] = handle_id(&h);
            } else {
                // SAFETY: below the table's count.
                unsafe { table.setFunction_atIndex(Some(&h), i + 1) };
            }
        }
        let mut identifiers = HashMap::new();
        let mut name = |name: &str, intersection: u64, shader: u64, local: Option<&Arc<RootSignatureObject>>| {
            let samplers = local.and_then(|l| l.static_sampler_table()).unwrap_or(0);
            let mut id = [0; IDENTIFIER_BYTES];
            // `IRShaderIdentifier`. The last word is unused: a hash of the name keeps identifiers
            // apart, and from the null one.
            let hash = name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)) | 1;
            for (to, v) in id.as_chunks_mut::<8>().0.iter_mut().zip([intersection, shader, samplers, hash]) {
                *to = v.to_le_bytes();
            }
            trace!("shader identifier of {name}: intersection {intersection:#x}, shader {shader}, samplers {samplers:#x}");
            identifiers.insert(name.to_owned(), id);
        };
        for (i, u) in units.iter().enumerate() {
            if matches!(u.stage, Stage::RayGeneration | Stage::Miss | Stage::Callable) {
                name(&u.shader.name, 0, i as u64 + 1, u.local);
            }
        }
        for (group, [closest, intersection]) in d.groups.iter().zip(&groups) {
            let local = [closest, intersection].into_iter().flatten().find_map(|i| units[*i].local);
            name(&group.name, intersection.map_or(0, |i| handles[i]), closest.map_or(0, |i| i as u64 + 1), local);
        }
        // What's in both has one identifier. Metal numbers a device's intersection functions as
        // pipelines are made, and any pipeline can call them, so the old ones serve here too.
        if let Some(parent) = parent {
            identifiers.extend(parent.identifiers.iter().map(|(name, id)| (name.clone(), *id)));
        }
        // SAFETY: `MTLResourceID` is one 64-bit integer.
        let id = unsafe { std::mem::transmute::<MTLResourceID, u64>(table.gpuResourceID()) };
        let resident = self.make_resident(Allocation::Functions(table.clone()));
        Ok(RayPipeline {
            pipeline: Pipeline::from_state(state, None),
            table: id,
            identifiers,
            _table: table,
            _resident: resident,
            description: d.clone(),
            _parent: parent.cloned(),
        })
    }
}

impl RayPipeline {
    /// `GetShaderIdentifier`.
    pub fn identifier(&self, name: &str) -> Option<&[u8; IDENTIFIER_BYTES]> {
        self.identifiers.get(name).or_else(|| self.identifiers.iter().find(|(n, _)| same_name(n, name)).map(|(_, id)| id))
    }

    pub fn description(&self) -> &Description {
        &self.description
    }

    /// What shader records and breadcrumbs call it.
    pub fn set_label(&mut self, label: &str) {
        self.pipeline.label = Some(label.into());
    }

    /// Threads per group for rays over a line, or a larger grid.
    pub(crate) fn group(&self, two_dimensional: bool) -> MTLSize {
        let most = self.pipeline.state.maxTotalThreadsPerThreadgroup();
        let (width, height) = if !two_dimensional {
            (64, 1)
        } else if most >= 64 {
            (8, 8)
        } else {
            (8, 4)
        };
        MTLSize { width: width.min(most), height, depth: 1 }
    }
}

impl CommandList {
    /// `SetPipelineState1`.
    pub fn set_ray_pipeline(&mut self, p: &Arc<RayPipeline>) {
        self.set_pipeline(&p.pipeline);
        self.rays = Some(p.clone());
    }

    /// The bound pipeline, if it traces rays.
    pub(crate) fn ray_pipeline(&self) -> Option<Arc<RayPipeline>> {
        let (rays, bound) = (self.rays.as_ref()?, self.pipeline.as_ref()?);
        std::ptr::eq(&*rays.pipeline.state, &*bound.state).then(|| rays.clone())
    }

    /// `IRDispatchRaysArgument`, after the desc: root arguments, heaps, function tables.
    pub(crate) fn ray_arguments(&mut self, rays: &RayPipeline) -> [u64; 6] {
        let roots = self.current_root_arguments(Bind::Compute).map_or(0, |(at, _)| at);
        self.set_root_address(shader::TOP_LEVEL_SLOT, roots);
        [roots, self.root_address(shader::VIEW_HEAP_SLOT), self.root_address(shader::SAMPLER_HEAP_SLOT), rays.table, 0, 0]
    }

    /// `DispatchRays`: `desc` is a `D3D12_DISPATCH_RAYS_DESC`, which the shaders read as it is.
    pub fn dispatch_rays(&mut self, desc: &[u8; DESC_BYTES]) {
        let Some(rays) = self.ray_pipeline() else {
            invalid!("DispatchRays with no ray tracing pipeline: skipped");
            return;
        };
        let size = |i: usize| u32::from_le_bytes(desc[88 + 4 * i..92 + 4 * i].try_into().unwrap()) as usize;
        let grid = MTLSize { width: size(0), height: size(1), depth: size(2) };
        trace!("DispatchRays({}x{}x{})", grid.width, grid.height, grid.depth);
        if grid.width * grid.height * grid.depth == 0 || crate::log::skipped("rays") {
            return;
        }
        let mut bytes = desc.to_vec();
        bytes.extend(self.ray_arguments(&rays).iter().flat_map(|v| v.to_le_bytes()));
        let at = crate::metal4::ring(&mut self.ring).push(&bytes, 16);
        self.set_root_address(ARGUMENTS_SLOT, at);
        self.compute().dispatchThreads_threadsPerThreadgroup(grid, rays.group(grid.height > 1));
        self.crumb(|| format!("DispatchRays({}x{}x{}) of {}", grid.width, grid.height, grid.depth, rays.pipeline.label.as_deref().unwrap_or("?")));
    }
}
