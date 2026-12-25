//! `D3D12CreateDevice` and `ID3D12Device`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use doors_d3d12::metal4;

use crate::Call;
use crate::com::{self, Guid, Kind, Object, hr};
use crate::generated as g;
use crate::types::{self, Luid};

pub struct Device {
    pub core: metal4::Device,
    /// `RemoveDevice` was called.
    removed: AtomicBool,
}

/// The device versions QueryInterface answers: all there are.
static IIDS: [Guid; 16] = [
    g::IID_ID3D12OBJECT,
    g::IID_ID3D12DEVICE,
    g::IID_ID3D12DEVICE1,
    g::IID_ID3D12DEVICE2,
    g::IID_ID3D12DEVICE3,
    g::IID_ID3D12DEVICE4,
    g::IID_ID3D12DEVICE5,
    g::IID_ID3D12DEVICE6,
    g::IID_ID3D12DEVICE7,
    g::IID_ID3D12DEVICE8,
    g::IID_ID3D12DEVICE9,
    g::IID_ID3D12DEVICE10,
    g::IID_ID3D12DEVICE11,
    g::IID_ID3D12DEVICE12,
    g::IID_ID3D12DEVICE13,
    g::IID_ID3D12DEVICE14,
];

/// `D3D_FEATURE_LEVEL_12_2`: the highest asked for that's still accepted.
const MAX_FEATURE_LEVEL: u64 = 0xc200;
/// `D3D_FEATURE_LEVEL_11_0`, the D3D12 minimum.
const MIN_FEATURE_LEVEL: u64 = 0xb000;

/// `D3D12CreateDevice(adapter, level, riid, device)`.
pub fn create(c: &mut Call) -> u64 {
    let level = c.args[1] & 0xffff_ffff;
    if !(MIN_FEATURE_LEVEL..=MAX_FEATURE_LEVEL).contains(&level) {
        doors_d3d12::unsupported!("D3D12CreateDevice at feature level {level:#x}");
        return hr::E_INVALIDARG;
    }
    let Some(core) = new_device("D3D12CreateDevice") else { return hr::E_FAIL };
    let Some(riid) = com::iid(c.args[2]) else { return hr::E_POINTER };
    if c.args[3] == 0 {
        return hr::S_FALSE; // asking whether a device could be made
    }
    let obj = com::create(g::VTBL_ID3D12DEVICE14, Kind::Device, &IIDS, None, Device { core, removed: AtomicBool::new(false) });
    // SAFETY: just created.
    let header = unsafe { &(*obj).header };
    let result = com::query(header, c.args[2], c.args[3]);
    com::release(header);
    doors_d3d12::trace!("D3D12CreateDevice({riid:?}) -> {result:#x}");
    result
}

/// Makes the Metal 4 device behind a D3D12 device or a DXGI adapter. A GPU that is still
/// recovering (from a game that just crashed or hung) can refuse for a moment, so it is tried a
/// few times. Failures always go to the prefix's error file: games turn them into "DirectX 12
/// is not supported on your system" with no reason given.
fn new_device(what: &str) -> Option<metal4::Device> {
    let mut errors = Vec::new();
    for attempt in 0..4u32 {
        // `DOORS_D3D12_SKIP=device` fails the first attempt, to exercise this path.
        let made = if attempt == 0 && doors_d3d12::log::skipped("device") {
            Err(metal4::Error::NoDevice)
        } else {
            metal4::Device::new()
        };
        match made {
            Ok(d) => {
                if attempt > 0 {
                    crate::errors::note(&format!("{what}: Metal 4 device made after {} failure(s): {}", attempt, errors.join("; ")));
                }
                return Some(d);
            }
            Err(e) => {
                errors.push(e.to_string());
                std::thread::sleep(std::time::Duration::from_millis(250 << attempt));
            }
        }
    }
    crate::errors::note(&format!("{what}: no Metal 4 device: {}", errors.join("; ")));
    None
}

/// The device behind `This`.
pub fn this<'a>(c: &Call) -> Option<&'a Object<Device>> {
    // SAFETY: `This` of an ID3D12Device method is a device of ours.
    unsafe { com::get::<Device>(c.args[0], Kind::Device) }
}

/// Every `GetResourceAllocationInfo(__ret, visible_mask, count, descs, ..., infos)`: sizes summed,
/// alignments maxed, as D3D12 reports several resources placed together, and each one's place
/// in `infos` (0 for none). `stride` is the descs': `D3D12_RESOURCE_DESC1`'s are longer.
fn allocation_info(dev: &Object<Device>, c: &Call, stride: u64, infos: u64) -> u64 {
    let (count, descs) = (u64::from(c.args[3] as u32), c.args[4]);
    let mut info = types::AllocationInfo { SizeInBytes: 0, Alignment: 65536 };
    for i in 0..count {
        // SAFETY: `count` descs.
        let Some(d) = (unsafe { types::read::<types::ResourceDesc>(descs + stride * i) }) else { break };
        let sized = if d.Dimension == 1 {
            Some(dev.inner.core.buffer_allocation(d.Width as usize, doors_d3d12::state::Storage::Private))
        } else {
            crate::resource::texture_desc(&d).and_then(|td| {
                let sized = |td: &_| dev.inner.core.texture_allocation(td, doors_d3d12::state::Storage::Private).ok();
                // Room for either way of making it.
                let (size, align) = sized(&td)?;
                let compressed = doors_d3d12::targets::compressed(&td).and_then(|td| sized(&td)).unwrap_or_default();
                Some((size.max(compressed.0), align.max(compressed.1)))
            })
        };
        let Some((size, align)) = sized else {
            // D3D12 reports an invalid desc as SizeInBytes ~0.
            info.SizeInBytes = u64::MAX;
            break;
        };
        // D3D12 places resources at 64 KB alignment by default.
        let (size, align) = (size as u64, (align as u64).max(65536));
        info.Alignment = info.Alignment.max(align);
        let offset = info.SizeInBytes.next_multiple_of(align);
        info.SizeInBytes = offset + size;
        if infos != 0 {
            // D3D12_RESOURCE_ALLOCATION_INFO1: offset, alignment, size.
            // SAFETY: an array of `count`.
            unsafe { types::write(infos + 24 * i, [offset, align, size]) };
        }
    }
    // SAFETY: the hidden return pointer.
    unsafe { types::write(c.args[1], info) };
    c.args[1]
}

/// `DOORS_ADAPTER_INFO(struct doors_adapter_info *)`: the GPU for DXGI's adapter.
pub fn adapter_info(c: &Call) -> u64 {
    #[repr(C)]
    struct Info {
        name: [u16; 128],
        memory: u64,
        luid: u64,
        usage: u64,
    }
    // Only a device that was made is kept: a failure is tried again at the next query.
    static GPU: OnceLock<metal4::Device> = OnceLock::new();
    let gpu = match GPU.get() {
        Some(gpu) => gpu,
        None => {
            let Some(made) = new_device("the DXGI adapter") else { return hr::E_FAIL };
            GPU.get_or_init(|| made)
        }
    };
    let out = c.args[0] as *mut Info;
    if out.is_null() {
        return hr::E_INVALIDARG;
    }
    let mut name = [0u16; 128];
    for (d, s) in name.iter_mut().zip(gpu.name().encode_utf16().take(127)) {
        *d = s;
    }
    let l = luid();
    let info = Info {
        name,
        memory: gpu.memory_budget(),
        luid: u64::from(l.LowPart) | ((l.HighPart as u32 as u64) << 32),
        usage: gpu.memory_in_use(),
    };
    // SAFETY: checked non-null; the PE side passes a `struct doors_adapter_info`.
    unsafe { out.write_unaligned(info) };
    hr::S_OK
}

/// A stable LUID for the one GPU, as DXGI adapters report it.
fn luid() -> Luid {
    static LUID: OnceLock<Luid> = OnceLock::new();
    *LUID.get_or_init(|| Luid { LowPart: 0x0d00_5000 | (std::process::id() & 0xfff), HighPart: 0 })
}

/// Sizes the game steps descriptor handles by (`GetDescriptorHandleIncrementSize`).
pub fn descriptor_increment(heap_type: u64) -> u32 {
    match heap_type {
        // CBV/SRV/UAV and samplers: Metal Shader Converter's `IRDescriptorTableEntry`.
        0 | 1 => doors_d3d12::resource::DescriptorHeap::STRIDE as u32,
        // RTV and DSV: Doors' own view records.
        _ => 32,
    }
}

/// The size of `D3D12_RESOURCE_DESC` and `D3D12_RESOURCE_DESC1`.
const DESC: u64 = size_of::<types::ResourceDesc>() as u64;
const DESC1: u64 = 64;

/// The ID3D12Device methods implemented so far.
const METHODS: &[usize] = &[
    g::ID3D12DEVICE_GETNODECOUNT,
    g::ID3D12DEVICE_GETADAPTERLUID,
    g::ID3D12DEVICE_GETDESCRIPTORHANDLEINCREMENTSIZE,
    g::ID3D12DEVICE_CREATEFENCE,
    g::ID3D12DEVICE_CREATECOMMANDQUEUE,
    g::ID3D12DEVICE_GETDEVICEREMOVEDREASON,
    g::ID3D12DEVICE_CHECKFEATURESUPPORT,
    g::ID3D12DEVICE_CREATECOMMITTEDRESOURCE,
    g::ID3D12DEVICE_GETCOPYABLEFOOTPRINTS,
    g::ID3D12DEVICE_GETRESOURCEALLOCATIONINFO,
    g::ID3D12DEVICE_CREATEDESCRIPTORHEAP,
    g::ID3D12DEVICE_CREATESHADERRESOURCEVIEW,
    g::ID3D12DEVICE_CREATEUNORDEREDACCESSVIEW,
    g::ID3D12DEVICE_CREATECONSTANTBUFFERVIEW,
    g::ID3D12DEVICE_CREATERENDERTARGETVIEW,
    g::ID3D12DEVICE_CREATEDEPTHSTENCILVIEW,
    g::ID3D12DEVICE_CREATESAMPLER,
    g::ID3D12DEVICE_COPYDESCRIPTORSSIMPLE,
    g::ID3D12DEVICE_COPYDESCRIPTORS,
    g::ID3D12DEVICE_CREATECOMMANDALLOCATOR,
    g::ID3D12DEVICE_CREATECOMMANDLIST,
    g::ID3D12DEVICE4_CREATECOMMANDLIST1,
    g::ID3D12DEVICE_CREATEROOTSIGNATURE,
    g::ID3D12DEVICE_CREATEGRAPHICSPIPELINESTATE,
    g::ID3D12DEVICE_CREATECOMPUTEPIPELINESTATE,
    g::ID3D12DEVICE_CREATEHEAP,
    g::ID3D12DEVICE4_CREATEHEAP1,
    g::ID3D12DEVICE_CREATEPLACEDRESOURCE,
    g::ID3D12DEVICE4_CREATECOMMITTEDRESOURCE1,
    g::ID3D12DEVICE_CREATECOMMANDSIGNATURE,
    g::ID3D12DEVICE_CREATEQUERYHEAP,
    g::ID3D12DEVICE2_CREATEPIPELINESTATE,
    g::ID3D12DEVICE_GETCUSTOMHEAPPROPERTIES,
    g::ID3D12DEVICE_CREATERESERVEDRESOURCE,
    g::ID3D12DEVICE_MAKERESIDENT,
    g::ID3D12DEVICE_EVICT,
    g::ID3D12DEVICE_SETSTABLEPOWERSTATE,
    g::ID3D12DEVICE_GETRESOURCETILING,
    g::ID3D12DEVICE1_CREATEPIPELINELIBRARY,
    g::ID3D12DEVICE1_SETRESIDENCYPRIORITY,
    g::ID3D12DEVICE3_ENQUEUEMAKERESIDENT,
    g::ID3D12DEVICE4_CREATEPROTECTEDRESOURCESESSION,
    g::ID3D12DEVICE4_CREATERESERVEDRESOURCE1,
    g::ID3D12DEVICE4_GETRESOURCEALLOCATIONINFO1,
    g::ID3D12DEVICE5_REMOVEDEVICE,
    g::ID3D12DEVICE5_ENUMERATEMETACOMMANDS,
    g::ID3D12DEVICE5_ENUMERATEMETACOMMANDPARAMETERS,
    g::ID3D12DEVICE5_CREATEMETACOMMAND,
    g::ID3D12DEVICE5_CREATESTATEOBJECT,
    g::ID3D12DEVICE5_GETRAYTRACINGACCELERATIONSTRUCTUREPREBUILDINFO,
    g::ID3D12DEVICE5_CHECKDRIVERMATCHINGIDENTIFIER,
    g::ID3D12DEVICE7_ADDTOSTATEOBJECT,
    g::ID3D12DEVICE14_CREATEROOTSIGNATUREFROMSUBOBJECTINLIBRARY,
    g::ID3D12DEVICE6_SETBACKGROUNDPROCESSINGMODE,
    g::ID3D12DEVICE7_CREATEPROTECTEDRESOURCESESSION1,
    g::ID3D12DEVICE8_GETRESOURCEALLOCATIONINFO2,
    g::ID3D12DEVICE8_CREATECOMMITTEDRESOURCE2,
    g::ID3D12DEVICE8_CREATEPLACEDRESOURCE1,
    g::ID3D12DEVICE8_GETCOPYABLEFOOTPRINTS1,
    g::ID3D12DEVICE9_CREATESHADERCACHESESSION,
    g::ID3D12DEVICE9_SHADERCACHECONTROL,
    g::ID3D12DEVICE9_CREATECOMMANDQUEUE1,
    g::ID3D12DEVICE10_CREATECOMMITTEDRESOURCE3,
    g::ID3D12DEVICE10_CREATEPLACEDRESOURCE2,
    g::ID3D12DEVICE10_CREATERESERVEDRESOURCE2,
    g::ID3D12DEVICE11_CREATESAMPLER2,
    g::ID3D12DEVICE12_GETRESOURCEALLOCATIONINFO3,
    g::ID3D12DEVICE13_OPENEXISTINGHEAPFROMADDRESS1,
];

pub fn method(index: usize, c: &mut Call) -> Option<u64> {
    if !METHODS.contains(&index) {
        return None;
    }
    let dev = this(c)?;
    use crate::resource as r;
    Some(match index {
        g::ID3D12DEVICE_CHECKFEATURESUPPORT => {
            let core = &dev.inner.core;
            let gpu = crate::features::Gpu {
                depth_bounds: core.supports_depth_bounds(),
                sample_positions: core.supports_sample_positions(),
                tiled: core.supports_tiled_resources(),
                rays: core.supports_ray_tracing(),
                ordered_views: core.supports_ordered_views(),
            };
            crate::features::check(c.args[1] as u32, c.args[2], c.args[3] as u32 as usize, gpu, |n| core.supports_samples(n))
        }
        g::ID3D12DEVICE_CREATECOMMITTEDRESOURCE => r::create_committed(dev, c),
        // These two pass a protected session before the out-pointers; 2 takes a DESC1.
        g::ID3D12DEVICE4_CREATECOMMITTEDRESOURCE1 | g::ID3D12DEVICE8_CREATECOMMITTEDRESOURCE2 => r::committed(dev, c, None, c.args[7], c.args[8]),
        g::ID3D12DEVICE10_CREATECOMMITTEDRESOURCE3 => r::committed(dev, c, Some(r::formats(c.args[7], c.args[8])), c.args[9], c.args[10]),
        g::ID3D12DEVICE_CREATEPLACEDRESOURCE | g::ID3D12DEVICE8_CREATEPLACEDRESOURCE1 => r::placed(dev, c, None, c.args[6], c.args[7]),
        g::ID3D12DEVICE10_CREATEPLACEDRESOURCE2 => r::placed(dev, c, Some(r::formats(c.args[6], c.args[7])), c.args[8], c.args[9]),
        g::ID3D12DEVICE_CREATERESERVEDRESOURCE => crate::tiles::create_reserved(dev, c.args[1], &[], c.args[4], c.args[5]),
        g::ID3D12DEVICE4_CREATERESERVEDRESOURCE1 => crate::tiles::create_reserved(dev, c.args[1], &[], c.args[5], c.args[6]),
        g::ID3D12DEVICE10_CREATERESERVEDRESOURCE2 => crate::tiles::create_reserved(dev, c.args[1], r::formats(c.args[5], c.args[6]), c.args[7], c.args[8]),
        g::ID3D12DEVICE_GETRESOURCETILING => {
            crate::tiles::tiling(c);
            0
        }
        g::ID3D12DEVICE13_OPENEXISTINGHEAPFROMADDRESS1 => r::open_existing(dev, c),
        g::ID3D12DEVICE_GETCUSTOMHEAPPROPERTIES => {
            // SAFETY: the hidden return pointer.
            unsafe { types::write(c.args[1], r::custom_heap(c.args[3] as u32)) };
            c.args[1]
        }
        g::ID3D12DEVICE_GETCOPYABLEFOOTPRINTS | g::ID3D12DEVICE8_GETCOPYABLEFOOTPRINTS1 => {
            r::copyable_footprints(c);
            0
        }
        g::ID3D12DEVICE_GETRESOURCEALLOCATIONINFO => allocation_info(dev, c, DESC, 0),
        g::ID3D12DEVICE4_GETRESOURCEALLOCATIONINFO1 => allocation_info(dev, c, DESC, c.args[5]),
        g::ID3D12DEVICE8_GETRESOURCEALLOCATIONINFO2 => allocation_info(dev, c, DESC1, c.args[5]),
        g::ID3D12DEVICE12_GETRESOURCEALLOCATIONINFO3 => allocation_info(dev, c, DESC1, c.args[7]),
        g::ID3D12DEVICE_CREATEDESCRIPTORHEAP => r::create_heap(dev, c),
        g::ID3D12DEVICE_CREATESHADERRESOURCEVIEW => {
            r::srv(dev, c);
            0
        }
        g::ID3D12DEVICE_CREATEUNORDEREDACCESSVIEW => {
            r::uav(dev, c);
            0
        }
        g::ID3D12DEVICE_CREATECONSTANTBUFFERVIEW => {
            r::cbv(c);
            0
        }
        g::ID3D12DEVICE_CREATERENDERTARGETVIEW => {
            r::rtv(c);
            0
        }
        g::ID3D12DEVICE_CREATEDEPTHSTENCILVIEW => {
            r::dsv(c);
            0
        }
        // D3D12_SAMPLER_DESC2 is a D3D12_SAMPLER_DESC and flags: 1 an integer border colour, 2
        // unnormalized coordinates.
        g::ID3D12DEVICE_CREATESAMPLER | g::ID3D12DEVICE11_CREATESAMPLER2 => {
            r::sampler(dev, c, index == g::ID3D12DEVICE11_CREATESAMPLER2 && types::u32_at(c.args[1], 52) & 2 != 0);
            0
        }
        g::ID3D12DEVICE_COPYDESCRIPTORSSIMPLE => {
            r::copy_simple(c);
            0
        }
        g::ID3D12DEVICE_COPYDESCRIPTORS => {
            r::copy_ranges(c);
            0
        }
        g::ID3D12DEVICE_CREATECOMMANDALLOCATOR => crate::list::create_allocator(dev, c),
        g::ID3D12DEVICE_CREATECOMMANDLIST => crate::list::create_list(dev, c),
        g::ID3D12DEVICE4_CREATECOMMANDLIST1 => crate::list::create_list1(dev, c),
        g::ID3D12DEVICE_CREATEROOTSIGNATURE => crate::pipeline::create_root_signature(dev, c),
        g::ID3D12DEVICE_CREATEGRAPHICSPIPELINESTATE => crate::pipeline::create_graphics(dev, c),
        g::ID3D12DEVICE_CREATECOMPUTEPIPELINESTATE => crate::pipeline::create_compute(dev, c),
        g::ID3D12DEVICE_CREATEHEAP => r::create_heap_object(dev, c.args[1], c.args[2], c.args[3]),
        g::ID3D12DEVICE4_CREATEHEAP1 => r::create_heap_object(dev, c.args[1], c.args[3], c.args[4]),
        g::ID3D12DEVICE_CREATECOMMANDSIGNATURE => crate::signature::create(dev, c),
        g::ID3D12DEVICE_CREATEQUERYHEAP => crate::query::create(dev, c),
        g::ID3D12DEVICE2_CREATEPIPELINESTATE => crate::pipeline::create_from_stream(dev, c),
        g::ID3D12DEVICE_GETNODECOUNT => 1,
        g::ID3D12DEVICE_GETADAPTERLUID => {
            // SAFETY: the hidden return pointer the trampoline passes.
            unsafe { types::write(c.args[1], luid()) };
            c.args[1]
        }
        g::ID3D12DEVICE_GETDESCRIPTORHANDLEINCREMENTSIZE => u64::from(descriptor_increment(c.args[1] & 0xffff_ffff)),
        g::ID3D12DEVICE_GETDEVICEREMOVEDREASON => {
            if dev.inner.removed.load(Ordering::Relaxed) { hr::DXGI_ERROR_DEVICE_REMOVED } else { hr::S_OK }
        }
        g::ID3D12DEVICE5_REMOVEDEVICE => {
            dev.inner.removed.store(true, Ordering::Relaxed);
            0
        }
        // Everything is resident for as long as it lives ([`metal4`]'s residency set).
        g::ID3D12DEVICE_MAKERESIDENT | g::ID3D12DEVICE_EVICT | g::ID3D12DEVICE1_SETRESIDENCYPRIORITY => hr::S_OK,
        g::ID3D12DEVICE3_ENQUEUEMAKERESIDENT => match crate::fence::this(c.args[4]) {
            Some(f) => {
                f.inner.core.set(c.args[5]);
                hr::S_OK
            }
            None => hr::E_INVALIDARG,
        },
        g::ID3D12DEVICE5_CREATESTATEOBJECT => crate::state_object::create(dev, c.args[1], None, c.args[2], c.args[3]),
        g::ID3D12DEVICE7_ADDTOSTATEOBJECT => match crate::state_object::this(c.args[2]) {
            Some(from) => crate::state_object::create(dev, c.args[1], Some(from), c.args[3], c.args[4]),
            None => hr::E_INVALIDARG,
        },
        g::ID3D12DEVICE5_GETRAYTRACINGACCELERATIONSTRUCTUREPREBUILDINFO => {
            crate::state_object::prebuild_info(dev, c);
            0
        }
        // D3D12_DRIVER_MATCHING_IDENTIFIER_UNRECOGNIZED: nothing here serializes structures.
        g::ID3D12DEVICE5_CHECKDRIVERMATCHINGIDENTIFIER => 2,
        g::ID3D12DEVICE14_CREATEROOTSIGNATUREFROMSUBOBJECTINLIBRARY => crate::state_object::root_signature_in_library(dev, c),
        // Hints for drivers.
        g::ID3D12DEVICE_SETSTABLEPOWERSTATE | g::ID3D12DEVICE9_SHADERCACHECONTROL => hr::S_OK,
        g::ID3D12DEVICE6_SETBACKGROUNDPROCESSINGMODE => {
            // SAFETY: an optional `BOOL *`: whether more measurements are wanted.
            unsafe { types::write(c.args[4], 0u32) };
            hr::S_OK
        }
        // No vendor meta commands, and no protected memory (features.rs says so).
        g::ID3D12DEVICE5_ENUMERATEMETACOMMANDS => {
            // SAFETY: a `UINT *`.
            if unsafe { types::write(c.args[1], 0u32) } { hr::S_OK } else { hr::E_INVALIDARG }
        }
        g::ID3D12DEVICE5_ENUMERATEMETACOMMANDPARAMETERS => hr::E_INVALIDARG,
        g::ID3D12DEVICE5_CREATEMETACOMMAND
        | g::ID3D12DEVICE4_CREATEPROTECTEDRESOURCESESSION
        | g::ID3D12DEVICE7_CREATEPROTECTEDRESOURCESESSION1 => hr::DXGI_ERROR_UNSUPPORTED,
        g::ID3D12DEVICE1_CREATEPIPELINELIBRARY => crate::library::create(dev, c),
        g::ID3D12DEVICE9_CREATESHADERCACHESESSION => crate::shader_cache::create(dev, c),
        g::ID3D12DEVICE9_CREATECOMMANDQUEUE1 => crate::queue::create(dev, c.args[1], c.args[3], c.args[4]),
        g::ID3D12DEVICE_CREATEFENCE => crate::fence::create(dev, c.args[1], c.args[2], c.args[3], c.args[4]),
        g::ID3D12DEVICE_CREATECOMMANDQUEUE => crate::queue::create(dev, c.args[1], c.args[2], c.args[3]),
        _ => unreachable!(),
    })
}
