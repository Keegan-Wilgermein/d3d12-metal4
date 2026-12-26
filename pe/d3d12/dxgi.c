/* Doors' dxgi.dll for D3D12 games: factory, adapter and outputs here, swapchains on the Unix
 * side (crates/doors-d3d12-unix/src/swapchain.rs), with the few swapchain methods that need
 * Windows objects below. Outputs answer from Win32's own monitor and display-mode queries,
 * so they report what Wine (and Doors' render scale) present to the game. */
#define COBJMACROS
#define WIDL_C_INLINE_WRAPPERS
#include "common.h"
#include <d3d12.h>
#include <dxgi1_6.h>
#include <stddef.h>
#include <stdio.h>
#include "generated/methods.h"

/* Private data a swapchain keeps for the PE side: its factory, and its latency semaphore. */
static const GUID doors_factory_guid = {0x6f0d2a61, 0x4b8e, 0x4d3c, {0x9a, 0x41, 0x1c, 0x5e, 0x77, 0x02, 0xd1, 0x10}};
static const GUID doors_latency_guid = {0x6f0d2a61, 0x4b8e, 0x4d3c, {0x9a, 0x41, 0x1c, 0x5e, 0x77, 0x02, 0xd1, 0x11}};
static const GUID doors_window_guid = {0x6f0d2a61, 0x4b8e, 0x4d3c, {0x9a, 0x41, 0x1c, 0x5e, 0x77, 0x02, 0xd1, 0x12}};

#define DXGI_VENDOR_APPLE 0x106b

static void *alloc_zero(size_t n) { return HeapAlloc(GetProcessHeap(), HEAP_ZERO_MEMORY, n); }

/* ---- Outputs ---- */

struct output
{
    IDXGIOutput6 iface;
    LONG refs;
    HMONITOR monitor;
    IDXGIAdapter *adapter;
    WCHAR device[CCHDEVICENAME];
};

static struct output *impl_output(IDXGIOutput6 *iface) { return CONTAINING_RECORD(iface, struct output, iface); }

static HRESULT STDMETHODCALLTYPE output_QueryInterface(IDXGIOutput6 *iface, REFIID riid, void **out)
{
    if (IsEqualGUID(riid, &IID_IUnknown) || IsEqualGUID(riid, &IID_IDXGIObject) || IsEqualGUID(riid, &IID_IDXGIOutput)
        || IsEqualGUID(riid, &IID_IDXGIOutput1) || IsEqualGUID(riid, &IID_IDXGIOutput2) || IsEqualGUID(riid, &IID_IDXGIOutput3)
        || IsEqualGUID(riid, &IID_IDXGIOutput4) || IsEqualGUID(riid, &IID_IDXGIOutput5) || IsEqualGUID(riid, &IID_IDXGIOutput6))
    {
        IDXGIOutput6_AddRef(iface);
        *out = iface;
        return S_OK;
    }
    *out = NULL;
    doors_log(0, "output QueryInterface: no interface {%08lx-%04x-%04x}", riid->Data1, riid->Data2, riid->Data3);
    return E_NOINTERFACE;
}

static ULONG STDMETHODCALLTYPE output_AddRef(IDXGIOutput6 *iface) { return InterlockedIncrement(&impl_output(iface)->refs); }

static ULONG STDMETHODCALLTYPE output_Release(IDXGIOutput6 *iface)
{
    struct output *o = impl_output(iface);
    ULONG left = InterlockedDecrement(&o->refs);
    if (!left)
    {
        IDXGIAdapter_Release(o->adapter);
        HeapFree(GetProcessHeap(), 0, o);
    }
    return left;
}

static HRESULT STDMETHODCALLTYPE output_SetPrivateData(IDXGIOutput6 *iface, REFGUID g, UINT n, const void *d) { return S_OK; }
static HRESULT STDMETHODCALLTYPE output_SetPrivateDataInterface(IDXGIOutput6 *iface, REFGUID g, const IUnknown *u) { return S_OK; }
static HRESULT STDMETHODCALLTYPE output_GetPrivateData(IDXGIOutput6 *iface, REFGUID g, UINT *n, void *d) { return DXGI_ERROR_NOT_FOUND; }

static HRESULT STDMETHODCALLTYPE output_GetParent(IDXGIOutput6 *iface, REFIID riid, void **parent)
{
    return IDXGIAdapter_QueryInterface(impl_output(iface)->adapter, riid, parent);
}

static HRESULT STDMETHODCALLTYPE output_GetDesc(IDXGIOutput6 *iface, DXGI_OUTPUT_DESC *desc)
{
    struct output *o = impl_output(iface);
    MONITORINFOEXW mi = {.cbSize = sizeof(mi)};
    if (!desc) return E_INVALIDARG;
    GetMonitorInfoW(o->monitor, (MONITORINFO *)&mi);
    memset(desc, 0, sizeof(*desc));
    lstrcpynW(desc->DeviceName, mi.szDevice, ARRAYSIZE(desc->DeviceName));
    desc->DesktopCoordinates = mi.rcMonitor;
    desc->AttachedToDesktop = TRUE;
    desc->Rotation = DXGI_MODE_ROTATION_IDENTITY;
    desc->Monitor = o->monitor;
    return S_OK;
}

static BOOL format_supported(DXGI_FORMAT f)
{
    switch (f)
    {
    case DXGI_FORMAT_R8G8B8A8_UNORM: case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
    case DXGI_FORMAT_B8G8R8A8_UNORM: case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
    case DXGI_FORMAT_R10G10B10A2_UNORM: case DXGI_FORMAT_R16G16B16A16_FLOAT:
        return TRUE;
    default:
        return FALSE;
    }
}

/* The display's modes from Win32, as DXGI_MODE_DESC1s (no duplicates). */
static UINT list_modes(struct output *o, DXGI_FORMAT format, DXGI_MODE_DESC1 *modes, UINT room)
{
    DEVMODEW dm = {.dmSize = sizeof(dm)};
    UINT n = 0;
    if (!format_supported(format)) return 0;
    for (DWORD i = 0; EnumDisplaySettingsExW(o->device, i, &dm, 0); i++)
    {
        UINT hz = dm.dmDisplayFrequency ? dm.dmDisplayFrequency : 60;
        BOOL seen = FALSE;
        for (UINT j = 0; j < n && modes; j++)
            if (modes[j].Width == dm.dmPelsWidth && modes[j].Height == dm.dmPelsHeight && modes[j].RefreshRate.Numerator == hz)
                seen = TRUE;
        if (seen) continue;
        if (modes && n < room)
        {
            DXGI_MODE_DESC1 *m = &modes[n];
            memset(m, 0, sizeof(*m));
            m->Width = dm.dmPelsWidth;
            m->Height = dm.dmPelsHeight;
            m->RefreshRate.Numerator = hz;
            m->RefreshRate.Denominator = 1;
            m->Format = format;
            m->ScanlineOrdering = DXGI_MODE_SCANLINE_ORDER_PROGRESSIVE;
        }
        n++;
    }
    return n;
}

static HRESULT get_modes(struct output *o, DXGI_FORMAT format, UINT *count, DXGI_MODE_DESC1 *out, BOOL one)
{
    if (!count) return E_INVALIDARG;
    /* Count first (duplicates included), then fill a scratch list without duplicates. */
    UINT upper = list_modes(o, format, NULL, 0);
    DXGI_MODE_DESC1 *all = alloc_zero((upper + 1) * sizeof(*all));
    if (!all) return E_OUTOFMEMORY;
    UINT n = list_modes(o, format, all, upper);
    if (n > upper) n = upper;
    if (!out)
    {
        *count = n;
        HeapFree(GetProcessHeap(), 0, all);
        return S_OK;
    }
    HRESULT hr = *count < n ? DXGI_ERROR_MORE_DATA : S_OK;
    UINT copy = min(*count, n);
    for (UINT i = 0; i < copy; i++)
    {
        if (one) out[i] = all[i];
        else memcpy(&((DXGI_MODE_DESC *)out)[i], &all[i], sizeof(DXGI_MODE_DESC));
    }
    *count = copy;
    HeapFree(GetProcessHeap(), 0, all);
    return hr;
}

static HRESULT STDMETHODCALLTYPE output_GetDisplayModeList(IDXGIOutput6 *iface, DXGI_FORMAT f, UINT flags, UINT *n, DXGI_MODE_DESC *d)
{
    return get_modes(impl_output(iface), f, n, (DXGI_MODE_DESC1 *)d, FALSE);
}

static HRESULT find_closest(struct output *o, const DXGI_MODE_DESC1 *want, DXGI_MODE_DESC1 *closest)
{
    DXGI_FORMAT format = want->Format ? want->Format : DXGI_FORMAT_R8G8B8A8_UNORM;
    UINT n = list_modes(o, format, NULL, 0);
    DXGI_MODE_DESC1 *all = alloc_zero((n + 1) * sizeof(*all));
    if (!all) return E_OUTOFMEMORY;
    n = min(list_modes(o, format, all, n), n);
    if (!n) { HeapFree(GetProcessHeap(), 0, all); return DXGI_ERROR_NOT_FOUND; }
    UINT best = 0;
    double best_score = 1e30;
    for (UINT i = 0; i < n; i++)
    {
        double dw = want->Width ? (double)all[i].Width - want->Width : 0, dh = want->Height ? (double)all[i].Height - want->Height : 0;
        double hz = want->RefreshRate.Numerator ? (double)all[i].RefreshRate.Numerator - (double)want->RefreshRate.Numerator / max(want->RefreshRate.Denominator, 1) : 0;
        double score = dw * dw + dh * dh + hz * hz;
        if (score < best_score) { best_score = score; best = i; }
    }
    *closest = all[best];
    HeapFree(GetProcessHeap(), 0, all);
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE output_FindClosestMatchingMode(IDXGIOutput6 *iface, const DXGI_MODE_DESC *mode, DXGI_MODE_DESC *closest, IUnknown *device)
{
    DXGI_MODE_DESC1 want = {0}, got;
    memcpy(&want, mode, sizeof(*mode));
    HRESULT hr = find_closest(impl_output(iface), &want, &got);
    if (SUCCEEDED(hr)) memcpy(closest, &got, sizeof(*closest));
    return hr;
}

static HRESULT STDMETHODCALLTYPE output_WaitForVBlank(IDXGIOutput6 *iface)
{
    DEVMODEW dm = {.dmSize = sizeof(dm)};
    DWORD hz = EnumDisplaySettingsW(impl_output(iface)->device, ENUM_CURRENT_SETTINGS, &dm) && dm.dmDisplayFrequency ? dm.dmDisplayFrequency : 60;
    Sleep(1000 / hz);
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE output_TakeOwnership(IDXGIOutput6 *iface, IUnknown *device, BOOL exclusive) { return S_OK; }
static void STDMETHODCALLTYPE output_ReleaseOwnership(IDXGIOutput6 *iface) {}
static HRESULT STDMETHODCALLTYPE output_GetGammaControlCapabilities(IDXGIOutput6 *iface, DXGI_GAMMA_CONTROL_CAPABILITIES *c) { return DXGI_ERROR_NOT_CURRENTLY_AVAILABLE; }
static HRESULT STDMETHODCALLTYPE output_SetGammaControl(IDXGIOutput6 *iface, const DXGI_GAMMA_CONTROL *c) { return DXGI_ERROR_NOT_CURRENTLY_AVAILABLE; }
static HRESULT STDMETHODCALLTYPE output_GetGammaControl(IDXGIOutput6 *iface, DXGI_GAMMA_CONTROL *c) { return DXGI_ERROR_NOT_CURRENTLY_AVAILABLE; }
static HRESULT STDMETHODCALLTYPE output_SetDisplaySurface(IDXGIOutput6 *iface, IDXGISurface *s) { return E_NOTIMPL; }
static HRESULT STDMETHODCALLTYPE output_GetDisplaySurfaceData(IDXGIOutput6 *iface, IDXGISurface *s) { return E_NOTIMPL; }
static HRESULT STDMETHODCALLTYPE output_GetFrameStatistics(IDXGIOutput6 *iface, DXGI_FRAME_STATISTICS *s) { return DXGI_ERROR_FRAME_STATISTICS_DISJOINT; }

static HRESULT STDMETHODCALLTYPE output_GetDisplayModeList1(IDXGIOutput6 *iface, DXGI_FORMAT f, UINT flags, UINT *n, DXGI_MODE_DESC1 *d)
{
    return get_modes(impl_output(iface), f, n, d, TRUE);
}

static HRESULT STDMETHODCALLTYPE output_FindClosestMatchingMode1(IDXGIOutput6 *iface, const DXGI_MODE_DESC1 *mode, DXGI_MODE_DESC1 *closest, IUnknown *device)
{
    return find_closest(impl_output(iface), mode, closest);
}

static HRESULT STDMETHODCALLTYPE output_GetDisplaySurfaceData1(IDXGIOutput6 *iface, IDXGIResource *r) { return E_NOTIMPL; }
static HRESULT STDMETHODCALLTYPE output_DuplicateOutput(IDXGIOutput6 *iface, IUnknown *d, IDXGIOutputDuplication **o) { return E_NOTIMPL; }
static BOOL STDMETHODCALLTYPE output_SupportsOverlays(IDXGIOutput6 *iface) { return FALSE; }
static HRESULT STDMETHODCALLTYPE output_CheckOverlaySupport(IDXGIOutput6 *iface, DXGI_FORMAT f, IUnknown *d, UINT *flags) { if (flags) *flags = 0; return DXGI_ERROR_UNSUPPORTED; }
static HRESULT STDMETHODCALLTYPE output_CheckOverlayColorSpaceSupport(IDXGIOutput6 *iface, DXGI_FORMAT f, DXGI_COLOR_SPACE_TYPE c, IUnknown *d, UINT *flags) { if (flags) *flags = 0; return DXGI_ERROR_UNSUPPORTED; }
static HRESULT STDMETHODCALLTYPE output_DuplicateOutput1(IDXGIOutput6 *iface, IUnknown *d, UINT f, UINT n, const DXGI_FORMAT *fs, IDXGIOutputDuplication **o) { return E_NOTIMPL; }

static HRESULT STDMETHODCALLTYPE output_GetDesc1(IDXGIOutput6 *iface, DXGI_OUTPUT_DESC1 *desc)
{
    DXGI_OUTPUT_DESC d;
    if (!desc) return E_INVALIDARG;
    memset(desc, 0, sizeof(*desc));
    output_GetDesc(iface, &d);
    memcpy(desc->DeviceName, d.DeviceName, sizeof(d.DeviceName));
    desc->DesktopCoordinates = d.DesktopCoordinates;
    desc->AttachedToDesktop = d.AttachedToDesktop;
    desc->Rotation = d.Rotation;
    desc->Monitor = d.Monitor;
    desc->BitsPerColor = 8;
    desc->ColorSpace = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
    /* sRGB primaries and an ordinary SDR display. */
    desc->RedPrimary[0] = 0.64f; desc->RedPrimary[1] = 0.33f;
    desc->GreenPrimary[0] = 0.30f; desc->GreenPrimary[1] = 0.60f;
    desc->BluePrimary[0] = 0.15f; desc->BluePrimary[1] = 0.06f;
    desc->WhitePoint[0] = 0.3127f; desc->WhitePoint[1] = 0.3290f;
    desc->MinLuminance = 0.5f;
    desc->MaxLuminance = 400.0f;
    desc->MaxFullFrameLuminance = 400.0f;
    {
        /* As with Windows' HDR setting on. */
        char hdr[8];
        if (GetEnvironmentVariableA("DOORS_HDR", hdr, sizeof(hdr)) == 1 && hdr[0] == '1')
        {
            desc->BitsPerColor = 10;
            desc->ColorSpace = DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
            desc->MinLuminance = 0.01f;
            desc->MaxLuminance = 1000.0f;
            desc->MaxFullFrameLuminance = 600.0f;
        }
    }
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE output_CheckHardwareCompositionSupport(IDXGIOutput6 *iface, UINT *flags) { if (flags) *flags = 0; return S_OK; }

static const IDXGIOutput6Vtbl output_vtbl =
{
    output_QueryInterface, output_AddRef, output_Release,
    output_SetPrivateData, output_SetPrivateDataInterface, output_GetPrivateData, output_GetParent,
    output_GetDesc, output_GetDisplayModeList, output_FindClosestMatchingMode, output_WaitForVBlank,
    output_TakeOwnership, output_ReleaseOwnership, output_GetGammaControlCapabilities, output_SetGammaControl,
    output_GetGammaControl, output_SetDisplaySurface, output_GetDisplaySurfaceData, output_GetFrameStatistics,
    output_GetDisplayModeList1, output_FindClosestMatchingMode1, output_GetDisplaySurfaceData1, output_DuplicateOutput,
    output_SupportsOverlays,
    output_CheckOverlaySupport,
    output_CheckOverlayColorSpaceSupport,
    output_DuplicateOutput1,
    output_GetDesc1, output_CheckHardwareCompositionSupport,
};

static HRESULT create_output(IDXGIAdapter *adapter, HMONITOR monitor, IDXGIOutput **out)
{
    struct output *o = alloc_zero(sizeof(*o));
    MONITORINFOEXW mi = {.cbSize = sizeof(mi)};
    if (!o) return E_OUTOFMEMORY;
    o->iface.lpVtbl = (void *)&output_vtbl;
    o->refs = 1;
    o->monitor = monitor;
    o->adapter = adapter;
    IDXGIAdapter_AddRef(adapter);
    GetMonitorInfoW(monitor, (MONITORINFO *)&mi);
    lstrcpynW(o->device, mi.szDevice, CCHDEVICENAME);
    *out = (IDXGIOutput *)&o->iface;
    return S_OK;
}

struct monitors { HMONITOR list[16]; UINT count; };

static BOOL CALLBACK collect_monitor(HMONITOR m, HDC dc, RECT *r, LPARAM p)
{
    struct monitors *ms = (struct monitors *)p;
    MONITORINFO mi = {.cbSize = sizeof(mi)};
    /* The primary display comes first, as Windows enumerates outputs. */
    if (GetMonitorInfoW(m, &mi) && (mi.dwFlags & MONITORINFOF_PRIMARY) && ms->count)
    {
        ms->list[ms->count++] = ms->list[0];
        ms->list[0] = m;
    }
    else if (ms->count < ARRAYSIZE(ms->list)) ms->list[ms->count++] = m;
    return TRUE;
}

/* ---- Adapter ---- */

struct adapter
{
    IDXGIAdapter4 iface;
    LONG refs;
    IDXGIFactory *factory;
    struct doors_adapter_info info;
};

static struct adapter *impl_adapter(IDXGIAdapter4 *iface) { return CONTAINING_RECORD(iface, struct adapter, iface); }

static HRESULT STDMETHODCALLTYPE adapter_QueryInterface(IDXGIAdapter4 *iface, REFIID riid, void **out)
{
    if (IsEqualGUID(riid, &IID_IUnknown) || IsEqualGUID(riid, &IID_IDXGIObject) || IsEqualGUID(riid, &IID_IDXGIAdapter)
        || IsEqualGUID(riid, &IID_IDXGIAdapter1) || IsEqualGUID(riid, &IID_IDXGIAdapter2) || IsEqualGUID(riid, &IID_IDXGIAdapter3)
        || IsEqualGUID(riid, &IID_IDXGIAdapter4))
    {
        IDXGIAdapter4_AddRef(iface);
        *out = iface;
        return S_OK;
    }
    *out = NULL;
    doors_log(0, "adapter QueryInterface: no interface {%08lx-%04x-%04x}", riid->Data1, riid->Data2, riid->Data3);
    return E_NOINTERFACE;
}

static ULONG STDMETHODCALLTYPE adapter_AddRef(IDXGIAdapter4 *iface) { return InterlockedIncrement(&impl_adapter(iface)->refs); }

static ULONG STDMETHODCALLTYPE adapter_Release(IDXGIAdapter4 *iface)
{
    struct adapter *a = impl_adapter(iface);
    ULONG left = InterlockedDecrement(&a->refs);
    if (!left)
    {
        IDXGIFactory_Release(a->factory);
        HeapFree(GetProcessHeap(), 0, a);
    }
    return left;
}

static HRESULT STDMETHODCALLTYPE adapter_SetPrivateData(IDXGIAdapter4 *iface, REFGUID g, UINT n, const void *d) { return S_OK; }
static HRESULT STDMETHODCALLTYPE adapter_SetPrivateDataInterface(IDXGIAdapter4 *iface, REFGUID g, const IUnknown *u) { return S_OK; }
static HRESULT STDMETHODCALLTYPE adapter_GetPrivateData(IDXGIAdapter4 *iface, REFGUID g, UINT *n, void *d) { return DXGI_ERROR_NOT_FOUND; }

static HRESULT STDMETHODCALLTYPE adapter_GetParent(IDXGIAdapter4 *iface, REFIID riid, void **parent)
{
    return IDXGIFactory_QueryInterface(impl_adapter(iface)->factory, riid, parent);
}

static HRESULT STDMETHODCALLTYPE adapter_EnumOutputs(IDXGIAdapter4 *iface, UINT index, IDXGIOutput **out)
{
    doors_log(1, "EnumOutputs(%u)", index);
    struct monitors ms = {0};
    if (!out) return E_INVALIDARG;
    *out = NULL;
    EnumDisplayMonitors(NULL, NULL, collect_monitor, (LPARAM)&ms);
    if (index >= ms.count) return DXGI_ERROR_NOT_FOUND;
    return create_output((IDXGIAdapter *)iface, ms.list[index], out);
}

static HRESULT STDMETHODCALLTYPE adapter_GetDesc3(IDXGIAdapter4 *iface, DXGI_ADAPTER_DESC3 *desc)
{
    doors_log(1, "IDXGIAdapter::GetDesc");
    struct adapter *a = impl_adapter(iface);
    if (!desc) return E_INVALIDARG;
    memset(desc, 0, sizeof(*desc));
    memcpy(desc->Description, a->info.name, sizeof(desc->Description));
    desc->VendorId = DXGI_VENDOR_APPLE;
    /* Bring-up: DOORS_DXGI_IDS=vendor:device (hex) reports other IDs, to see what a game keys on. */
    {
        char ids[32];
        unsigned int v, d;
        if (GetEnvironmentVariableA("DOORS_DXGI_IDS", ids, sizeof(ids)) && sscanf(ids, "%x:%x", &v, &d) == 2)
        {
            desc->VendorId = v;
            desc->DeviceId = d;
        }
    }
    desc->DedicatedVideoMemory = a->info.memory;
    /* None shared: some games add it to the dedicated memory, and it's all the same memory. */
    desc->SharedSystemMemory = 0;
    desc->AdapterLuid.LowPart = (DWORD)a->info.luid;
    desc->AdapterLuid.HighPart = (LONG)(a->info.luid >> 32);
    desc->GraphicsPreemptionGranularity = DXGI_GRAPHICS_PREEMPTION_DMA_BUFFER_BOUNDARY;
    desc->ComputePreemptionGranularity = DXGI_COMPUTE_PREEMPTION_DMA_BUFFER_BOUNDARY;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE adapter_GetDesc2(IDXGIAdapter4 *iface, DXGI_ADAPTER_DESC2 *desc)
{
    DXGI_ADAPTER_DESC3 d;
    if (!desc) return E_INVALIDARG;
    adapter_GetDesc3(iface, &d);
    memset(desc, 0, sizeof(*desc));
    memcpy(desc, &d, offsetof(DXGI_ADAPTER_DESC2, Flags));
    desc->Flags = 0;
    desc->GraphicsPreemptionGranularity = (DXGI_GRAPHICS_PREEMPTION_GRANULARITY)d.GraphicsPreemptionGranularity;
    desc->ComputePreemptionGranularity = (DXGI_COMPUTE_PREEMPTION_GRANULARITY)d.ComputePreemptionGranularity;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE adapter_GetDesc1(IDXGIAdapter4 *iface, DXGI_ADAPTER_DESC1 *desc)
{
    DXGI_ADAPTER_DESC2 d;
    if (!desc) return E_INVALIDARG;
    adapter_GetDesc2(iface, &d);
    memcpy(desc, &d, sizeof(*desc));
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE adapter_GetDesc(IDXGIAdapter4 *iface, DXGI_ADAPTER_DESC *desc)
{
    DXGI_ADAPTER_DESC1 d;
    if (!desc) return E_INVALIDARG;
    adapter_GetDesc1(iface, &d);
    memcpy(desc, &d, sizeof(*desc));
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE adapter_CheckInterfaceSupport(IDXGIAdapter4 *iface, REFGUID g, LARGE_INTEGER *version)
{
    doors_log(1, "CheckInterfaceSupport(%08lx)", g->Data1);
    return DXGI_ERROR_UNSUPPORTED; /* D3D10/11 devices aren't Doors' to make */
}

static HRESULT STDMETHODCALLTYPE adapter_RegisterHardwareContentProtectionTeardownStatusEvent(IDXGIAdapter4 *iface, HANDLE e, DWORD *cookie) { if (cookie) *cookie = 1; return S_OK; }
static void STDMETHODCALLTYPE adapter_UnregisterHardwareContentProtectionTeardownStatus(IDXGIAdapter4 *iface, DWORD cookie) {}

static HRESULT STDMETHODCALLTYPE adapter_QueryVideoMemoryInfo(IDXGIAdapter4 *iface, UINT node, DXGI_MEMORY_SEGMENT_GROUP group, DXGI_QUERY_VIDEO_MEMORY_INFO *info)
{
    struct adapter *a = impl_adapter(iface);
    struct doors_adapter_info now = {0};
    struct doors_call c = {{(UINT_PTR)&now}};
    if (!info) return E_INVALIDARG;
    memset(info, 0, sizeof(*info));
    /* Unified memory: everything is "local". */
    if (group != DXGI_MEMORY_SEGMENT_GROUP_LOCAL) return S_OK;
    doors_call_hr(DOORS_ADAPTER_INFO, &c);
    info->Budget = a->info.memory;
    info->CurrentUsage = now.usage;
    info->AvailableForReservation = a->info.memory / 2;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE adapter_SetVideoMemoryReservation(IDXGIAdapter4 *iface, UINT node, DXGI_MEMORY_SEGMENT_GROUP g, UINT64 r) { return S_OK; }
static HRESULT STDMETHODCALLTYPE adapter_RegisterVideoMemoryBudgetChangeNotificationEvent(IDXGIAdapter4 *iface, HANDLE e, DWORD *cookie) { if (cookie) *cookie = 1; return S_OK; }
static void STDMETHODCALLTYPE adapter_UnregisterVideoMemoryBudgetChangeNotification(IDXGIAdapter4 *iface, DWORD cookie) {}

static const IDXGIAdapter4Vtbl adapter_vtbl =
{
    adapter_QueryInterface, adapter_AddRef, adapter_Release,
    adapter_SetPrivateData, adapter_SetPrivateDataInterface, adapter_GetPrivateData, adapter_GetParent,
    adapter_EnumOutputs, adapter_GetDesc, adapter_CheckInterfaceSupport,
    adapter_GetDesc1,
    adapter_GetDesc2,
    adapter_RegisterHardwareContentProtectionTeardownStatusEvent, adapter_UnregisterHardwareContentProtectionTeardownStatus,
    adapter_QueryVideoMemoryInfo, adapter_SetVideoMemoryReservation,
    adapter_RegisterVideoMemoryBudgetChangeNotificationEvent, adapter_UnregisterVideoMemoryBudgetChangeNotification,
    adapter_GetDesc3,
};

static HRESULT create_adapter(IDXGIFactory *factory, IDXGIAdapter **out)
{
    struct adapter *a = alloc_zero(sizeof(*a));
    struct doors_call c;
    HRESULT hr;
    if (!a) return E_OUTOFMEMORY;
    memset(&c, 0, sizeof(c));
    c.args[0] = (UINT_PTR)&a->info;
    if (FAILED(hr = doors_call_hr(DOORS_ADAPTER_INFO, &c)))
    {
        HeapFree(GetProcessHeap(), 0, a);
        return hr;
    }
    a->iface.lpVtbl = (void *)&adapter_vtbl;
    a->refs = 1;
    a->factory = factory;
    IDXGIFactory_AddRef(factory);
    *out = (IDXGIAdapter *)&a->iface;
    return S_OK;
}

/* ---- Factory ---- */

struct factory
{
    IDXGIFactory7 iface;
    LONG refs;
    UINT flags;
    HWND association;
};

static struct factory *impl_factory(IDXGIFactory7 *iface) { return CONTAINING_RECORD(iface, struct factory, iface); }

static HRESULT STDMETHODCALLTYPE factory_QueryInterface(IDXGIFactory7 *iface, REFIID riid, void **out)
{
    if (IsEqualGUID(riid, &IID_IUnknown) || IsEqualGUID(riid, &IID_IDXGIObject) || IsEqualGUID(riid, &IID_IDXGIFactory)
        || IsEqualGUID(riid, &IID_IDXGIFactory1) || IsEqualGUID(riid, &IID_IDXGIFactory2) || IsEqualGUID(riid, &IID_IDXGIFactory3)
        || IsEqualGUID(riid, &IID_IDXGIFactory4) || IsEqualGUID(riid, &IID_IDXGIFactory5) || IsEqualGUID(riid, &IID_IDXGIFactory6)
        || IsEqualGUID(riid, &IID_IDXGIFactory7))
    {
        IDXGIFactory7_AddRef(iface);
        *out = iface;
        return S_OK;
    }
    *out = NULL;
    doors_log(0, "factory QueryInterface: no interface {%08lx-%04x-%04x}", riid->Data1, riid->Data2, riid->Data3);
    return E_NOINTERFACE;
}

static ULONG STDMETHODCALLTYPE factory_AddRef(IDXGIFactory7 *iface) { return InterlockedIncrement(&impl_factory(iface)->refs); }

static ULONG STDMETHODCALLTYPE factory_Release(IDXGIFactory7 *iface)
{
    struct factory *f = impl_factory(iface);
    ULONG left = InterlockedDecrement(&f->refs);
    if (!left) HeapFree(GetProcessHeap(), 0, f);
    return left;
}

static HRESULT STDMETHODCALLTYPE factory_SetPrivateData(IDXGIFactory7 *iface, REFGUID g, UINT n, const void *d) { return S_OK; }
static HRESULT STDMETHODCALLTYPE factory_SetPrivateDataInterface(IDXGIFactory7 *iface, REFGUID g, const IUnknown *u) { return S_OK; }
static HRESULT STDMETHODCALLTYPE factory_GetPrivateData(IDXGIFactory7 *iface, REFGUID g, UINT *n, void *d) { return DXGI_ERROR_NOT_FOUND; }
static HRESULT STDMETHODCALLTYPE factory_GetParent(IDXGIFactory7 *iface, REFIID riid, void **parent) { if (parent) *parent = NULL; return E_NOINTERFACE; }

static HRESULT STDMETHODCALLTYPE factory_EnumAdapters1(IDXGIFactory7 *iface, UINT index, IDXGIAdapter1 **out)
{
    doors_log(1, "EnumAdapters(%u)", index);
    if (!out) return E_INVALIDARG;
    *out = NULL;
    if (index) return DXGI_ERROR_NOT_FOUND; /* one GPU */
    return create_adapter((IDXGIFactory *)iface, (IDXGIAdapter **)out);
}

static HRESULT STDMETHODCALLTYPE factory_EnumAdapters(IDXGIFactory7 *iface, UINT index, IDXGIAdapter **out)
{
    return factory_EnumAdapters1(iface, index, (IDXGIAdapter1 **)out);
}

static HRESULT STDMETHODCALLTYPE factory_MakeWindowAssociation(IDXGIFactory7 *iface, HWND w, UINT flags) { impl_factory(iface)->association = w; return S_OK; }
static HRESULT STDMETHODCALLTYPE factory_GetWindowAssociation(IDXGIFactory7 *iface, HWND *w) { if (!w) return E_INVALIDARG; *w = impl_factory(iface)->association; return S_OK; }

/* Every swapchain is made here: sizes from the window when the game leaves them zero. */
static HRESULT create_swapchain(IDXGIFactory7 *factory, IUnknown *device, HWND hwnd, const DXGI_SWAP_CHAIN_DESC1 *in, BOOL fullscreen, IDXGISwapChain1 **out)
{
    DXGI_SWAP_CHAIN_DESC1 desc;
    struct doors_call c = {0};
    HRESULT hr;
    if (!device || !hwnd || !in || !out) return DXGI_ERROR_INVALID_CALL;
    *out = NULL;
    desc = *in;
    if (!desc.Width || !desc.Height)
    {
        RECT r;
        GetClientRect(hwnd, &r);
        if (!desc.Width) desc.Width = max(r.right - r.left, 1);
        if (!desc.Height) desc.Height = max(r.bottom - r.top, 1);
    }
    c.args[0] = (UINT_PTR)device;
    c.args[1] = (UINT_PTR)hwnd;
    c.args[2] = (UINT_PTR)&desc;
    c.args[3] = (UINT_PTR)out;
    if (FAILED(hr = doors_call_hr(DOORS_CREATE_SWAPCHAIN, &c))) return hr;
    /* GetParent finds the factory here; it stays alive with the swapchain, as in DXGI. */
    IDXGIFactory7_AddRef(factory);
    IDXGISwapChain1_SetPrivateData(*out, &doors_factory_guid, sizeof(factory), &factory);
    if (desc.Flags & DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT)
    {
        HANDLE sem = CreateSemaphoreW(NULL, 1, 16, NULL);
        IDXGISwapChain1_SetPrivateData(*out, &doors_latency_guid, sizeof(sem), &sem);
    }
    if (fullscreen) IDXGISwapChain1_SetFullscreenState(*out, TRUE, NULL);
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE factory_CreateSwapChain(IDXGIFactory7 *iface, IUnknown *device, DXGI_SWAP_CHAIN_DESC *d, IDXGISwapChain **out)
{
    DXGI_SWAP_CHAIN_DESC1 desc = {0};
    if (!d) return DXGI_ERROR_INVALID_CALL;
    desc.Width = d->BufferDesc.Width;
    desc.Height = d->BufferDesc.Height;
    desc.Format = d->BufferDesc.Format;
    desc.SampleDesc = d->SampleDesc;
    desc.BufferUsage = d->BufferUsage;
    desc.BufferCount = d->BufferCount;
    desc.Scaling = DXGI_SCALING_STRETCH;
    desc.SwapEffect = d->SwapEffect;
    desc.Flags = d->Flags;
    return create_swapchain(iface, device, d->OutputWindow, &desc, !d->Windowed, (IDXGISwapChain1 **)out);
}

static HRESULT STDMETHODCALLTYPE factory_CreateSoftwareAdapter(IDXGIFactory7 *iface, HMODULE m, IDXGIAdapter **a) { return DXGI_ERROR_UNSUPPORTED; }
static BOOL STDMETHODCALLTYPE factory_IsCurrent(IDXGIFactory7 *iface) { return TRUE; }
static BOOL STDMETHODCALLTYPE factory_IsWindowedStereoEnabled(IDXGIFactory7 *iface) { return FALSE; }

static HRESULT STDMETHODCALLTYPE factory_CreateSwapChainForHwnd(IDXGIFactory7 *iface, IUnknown *device, HWND hwnd, const DXGI_SWAP_CHAIN_DESC1 *desc,
        const DXGI_SWAP_CHAIN_FULLSCREEN_DESC *fs, IDXGIOutput *restrict_to, IDXGISwapChain1 **out)
{
    return create_swapchain(iface, device, hwnd, desc, fs && !fs->Windowed, out);
}

static HRESULT STDMETHODCALLTYPE factory_CreateSwapChainForCoreWindow(IDXGIFactory7 *iface, IUnknown *d, IUnknown *w, const DXGI_SWAP_CHAIN_DESC1 *desc, IDXGIOutput *o, IDXGISwapChain1 **s) { return DXGI_ERROR_INVALID_CALL; }
static HRESULT STDMETHODCALLTYPE factory_GetSharedResourceAdapterLuid(IDXGIFactory7 *iface, HANDLE r, LUID *luid) { return E_NOTIMPL; }
static HRESULT STDMETHODCALLTYPE factory_RegisterStereoStatusWindow(IDXGIFactory7 *iface, HWND w, UINT m, DWORD *c) { if (c) *c = 1; return S_OK; }
static HRESULT STDMETHODCALLTYPE factory_RegisterStereoStatusEvent(IDXGIFactory7 *iface, HANDLE e, DWORD *c) { if (c) *c = 1; return S_OK; }
static void STDMETHODCALLTYPE factory_UnregisterStereoStatus(IDXGIFactory7 *iface, DWORD c) {}
static HRESULT STDMETHODCALLTYPE factory_RegisterOcclusionStatusWindow(IDXGIFactory7 *iface, HWND w, UINT m, DWORD *c) { if (c) *c = 1; return S_OK; }
static HRESULT STDMETHODCALLTYPE factory_RegisterOcclusionStatusEvent(IDXGIFactory7 *iface, HANDLE e, DWORD *c) { if (c) *c = 1; return S_OK; }
static void STDMETHODCALLTYPE factory_UnregisterOcclusionStatus(IDXGIFactory7 *iface, DWORD c) {}
static HRESULT STDMETHODCALLTYPE factory_CreateSwapChainForComposition(IDXGIFactory7 *iface, IUnknown *d, const DXGI_SWAP_CHAIN_DESC1 *desc, IDXGIOutput *o, IDXGISwapChain1 **s) { return DXGI_ERROR_INVALID_CALL; }
static UINT STDMETHODCALLTYPE factory_GetCreationFlags(IDXGIFactory7 *iface) { return impl_factory(iface)->flags; }

static HRESULT STDMETHODCALLTYPE factory_EnumAdapterByLuid(IDXGIFactory7 *iface, LUID luid, REFIID riid, void **out)
{
    IDXGIAdapter *a;
    DXGI_ADAPTER_DESC d;
    HRESULT hr;
    if (!out) return E_INVALIDARG;
    *out = NULL;
    if (FAILED(hr = create_adapter((IDXGIFactory *)iface, &a))) return hr;
    IDXGIAdapter_GetDesc(a, &d);
    if (d.AdapterLuid.LowPart != luid.LowPart || d.AdapterLuid.HighPart != luid.HighPart) hr = DXGI_ERROR_NOT_FOUND;
    else hr = IDXGIAdapter_QueryInterface(a, riid, out);
    IDXGIAdapter_Release(a);
    return hr;
}

static HRESULT STDMETHODCALLTYPE factory_EnumWarpAdapter(IDXGIFactory7 *iface, REFIID riid, void **out) { if (out) *out = NULL; return DXGI_ERROR_UNSUPPORTED; }

static HRESULT STDMETHODCALLTYPE factory_CheckFeatureSupport(IDXGIFactory7 *iface, DXGI_FEATURE feature, void *data, UINT size)
{
    doors_log(1, "IDXGIFactory5::CheckFeatureSupport(%d)", feature);
    if (feature == DXGI_FEATURE_PRESENT_ALLOW_TEARING && data && size == sizeof(BOOL))
    {
        *(BOOL *)data = TRUE; /* presents without vsync are supported */
        return S_OK;
    }
    return DXGI_ERROR_UNSUPPORTED;
}

static HRESULT STDMETHODCALLTYPE factory_EnumAdapterByGpuPreference(IDXGIFactory7 *iface, UINT index, DXGI_GPU_PREFERENCE pref, REFIID riid, void **out)
{
    IDXGIAdapter *a;
    HRESULT hr;
    if (!out) return E_INVALIDARG;
    *out = NULL;
    doors_log(1, "EnumAdapterByGpuPreference(%u, %d)", index, pref);
    if (index) return DXGI_ERROR_NOT_FOUND;
    if (FAILED(hr = create_adapter((IDXGIFactory *)iface, &a))) return hr;
    hr = IDXGIAdapter_QueryInterface(a, riid, out);
    IDXGIAdapter_Release(a);
    return hr;
}

static HRESULT STDMETHODCALLTYPE factory_RegisterAdaptersChangedEvent(IDXGIFactory7 *iface, HANDLE e, DWORD *c) { if (c) *c = 1; return S_OK; }
static HRESULT STDMETHODCALLTYPE factory_UnregisterAdaptersChangedEvent(IDXGIFactory7 *iface, DWORD c) { return S_OK; }

static const IDXGIFactory7Vtbl factory_vtbl =
{
    factory_QueryInterface, factory_AddRef, factory_Release,
    factory_SetPrivateData, factory_SetPrivateDataInterface, factory_GetPrivateData, factory_GetParent,
    factory_EnumAdapters, factory_MakeWindowAssociation, factory_GetWindowAssociation, factory_CreateSwapChain, factory_CreateSoftwareAdapter,
    factory_EnumAdapters1, factory_IsCurrent,
    factory_IsWindowedStereoEnabled, factory_CreateSwapChainForHwnd, factory_CreateSwapChainForCoreWindow, factory_GetSharedResourceAdapterLuid,
    factory_RegisterStereoStatusWindow, factory_RegisterStereoStatusEvent, factory_UnregisterStereoStatus,
    factory_RegisterOcclusionStatusWindow, factory_RegisterOcclusionStatusEvent, factory_UnregisterOcclusionStatus,
    factory_CreateSwapChainForComposition,
    factory_GetCreationFlags,
    factory_EnumAdapterByLuid, factory_EnumWarpAdapter,
    factory_CheckFeatureSupport,
    factory_EnumAdapterByGpuPreference,
    factory_RegisterAdaptersChangedEvent, factory_UnregisterAdaptersChangedEvent,
};

static HRESULT create_factory(UINT flags, REFIID riid, void **out)
{
    struct factory *f;
    HRESULT hr;
    if (!out) return E_INVALIDARG;
    *out = NULL;
    if (!doors_ready()) return E_FAIL;
    doors_log(1, "CreateDXGIFactory(flags %#x, riid %08lx)", flags, riid ? riid->Data1 : 0);
    if (!(f = alloc_zero(sizeof(*f)))) return E_OUTOFMEMORY;
    f->iface.lpVtbl = (void *)&factory_vtbl;
    f->refs = 1;
    f->flags = flags;
    hr = IDXGIFactory7_QueryInterface(&f->iface, riid, out);
    IDXGIFactory7_Release(&f->iface);
    if (FAILED(hr)) doors_log(0, "CreateDXGIFactory: no interface %08lx", riid ? riid->Data1 : 0);
    return hr;
}

HRESULT WINAPI CreateDXGIFactory2(UINT flags, REFIID riid, void **out) { return create_factory(flags, riid, out); }
HRESULT WINAPI CreateDXGIFactory1(REFIID riid, void **out) { return create_factory(0, riid, out); }
HRESULT WINAPI CreateDXGIFactory(REFIID riid, void **out) { return create_factory(0, riid, out); }
HRESULT WINAPI DXGIGetDebugInterface1(UINT flags, REFIID riid, void **out) { if (out) *out = NULL; return E_NOINTERFACE; }
HRESULT WINAPI DXGIDeclareAdapterRemovalSupport(void) { return S_OK; }

/* ---- Swapchain methods that need Windows objects ---- */

static HANDLE latency_semaphore(IDXGISwapChain4 *sc)
{
    HANDLE sem = NULL;
    UINT size = sizeof(sem);
    if (FAILED(IDXGISwapChain4_GetPrivateData(sc, &doors_latency_guid, &size, &sem))) return NULL;
    return sem;
}

static HRESULT present(IDXGISwapChain4 *This, UINT sync, UINT flags, unsigned int func)
{
    struct doors_call c = {{(UINT_PTR)This, sync, flags}};
    HANDLE sem;
    HRESULT hr;
    if (flags & DXGI_PRESENT_TEST) return S_OK;
    if (doors_unix_call(func, &c)) return E_FAIL;
    hr = (HRESULT)c.ret;
    /* The Unix side leaves the present's number in the last slot. */
    if (SUCCEEDED(hr) && c.args[DOORS_MAX_ARGS - 1] && (sem = latency_semaphore(This)))
        doors_wait_add((IUnknown *)This, c.args[DOORS_MAX_ARGS - 1], sem, DOORS_WAIT_PRESENT);
    return hr;
}

HRESULT STDMETHODCALLTYPE doors_custom_IDXGISwapChain4_Present(IDXGISwapChain4 *This, UINT sync, UINT flags)
{
    return present(This, sync, flags, DOORS_M_IDXGISWAPCHAIN_PRESENT);
}

HRESULT STDMETHODCALLTYPE doors_custom_IDXGISwapChain4_Present1(IDXGISwapChain4 *This, UINT sync, UINT flags, const DXGI_PRESENT_PARAMETERS *params)
{
    return present(This, sync, flags, DOORS_M_IDXGISWAPCHAIN1_PRESENT1);
}

static void client_size(IDXGISwapChain4 *This, UINT *w, UINT *h)
{
    HWND hwnd = NULL;
    RECT r = {0};
    if (*w && *h) return;
    IDXGISwapChain4_GetHwnd(This, &hwnd);
    GetClientRect(hwnd, &r);
    if (!*w) *w = max(r.right - r.left, 1);
    if (!*h) *h = max(r.bottom - r.top, 1);
}

HRESULT STDMETHODCALLTYPE doors_custom_IDXGISwapChain4_ResizeBuffers(IDXGISwapChain4 *This, UINT count, UINT w, UINT h, DXGI_FORMAT format, UINT flags)
{
    client_size(This, &w, &h);
    struct doors_call c = {{(UINT_PTR)This, count, w, h, format, flags}};
    if (doors_unix_call(DOORS_M_IDXGISWAPCHAIN_RESIZEBUFFERS, &c)) return E_FAIL;
    return (HRESULT)c.ret;
}

HRESULT STDMETHODCALLTYPE doors_custom_IDXGISwapChain4_ResizeBuffers1(IDXGISwapChain4 *This, UINT count, UINT w, UINT h, DXGI_FORMAT format, UINT flags,
        const UINT *node_mask, IUnknown *const *queues)
{
    return doors_custom_IDXGISwapChain4_ResizeBuffers(This, count, w, h, format, flags);
}

HRESULT STDMETHODCALLTYPE doors_custom_IDXGISwapChain4_GetParent(IDXGISwapChain4 *This, REFIID riid, void **parent)
{
    IDXGIFactory7 *factory = NULL;
    UINT size = sizeof(factory);
    if (!parent) return E_INVALIDARG;
    *parent = NULL;
    if (FAILED(IDXGISwapChain4_GetPrivateData(This, &doors_factory_guid, &size, &factory)) || !factory) return E_NOINTERFACE;
    return IDXGIFactory7_QueryInterface(factory, riid, parent);
}

HRESULT STDMETHODCALLTYPE doors_custom_IDXGISwapChain4_GetContainingOutput(IDXGISwapChain4 *This, IDXGIOutput **out)
{
    IDXGIFactory *factory;
    IDXGIAdapter *adapter;
    HWND hwnd = NULL;
    HRESULT hr;
    if (!out) return E_INVALIDARG;
    *out = NULL;
    if (FAILED(hr = doors_custom_IDXGISwapChain4_GetParent(This, &IID_IDXGIFactory, (void **)&factory))) return hr;
    hr = create_adapter(factory, &adapter);
    IDXGIFactory_Release(factory);
    if (FAILED(hr)) return hr;
    IDXGISwapChain4_GetHwnd(This, &hwnd);
    hr = create_output(adapter, MonitorFromWindow(hwnd, MONITOR_DEFAULTTOPRIMARY), out);
    IDXGIAdapter_Release(adapter);
    return hr;
}

HANDLE STDMETHODCALLTYPE doors_custom_IDXGISwapChain4_GetFrameLatencyWaitableObject(IDXGISwapChain4 *This)
{
    HANDLE sem = latency_semaphore(This), mine = NULL;
    /* The game closes what it gets back: hand out a copy. */
    if (sem) DuplicateHandle(GetCurrentProcess(), sem, GetCurrentProcess(), &mine, 0, FALSE, DUPLICATE_SAME_ACCESS);
    return mine;
}

/* ---- Full screen ---- */

/* The game's window before full screen, to put back afterwards. */
struct window_state
{
    LONG style, exstyle;
    RECT rect;
};

#define FULLSCREEN_STYLE(s) (((s) | WS_POPUP | WS_SYSMENU) & ~(WS_CAPTION | WS_THICKFRAME))
#define FULLSCREEN_EXSTYLE(s) ((s) & ~(WS_EX_WINDOWEDGE | WS_EX_CLIENTEDGE))

static BOOL is_fullscreen(IDXGISwapChain4 *sc)
{
    BOOL on = FALSE;
    struct doors_call c = {{(UINT_PTR)sc, (UINT_PTR)&on}};
    doors_unix_call(DOORS_M_IDXGISWAPCHAIN_GETFULLSCREENSTATE, &c);
    return on;
}

/* The display's mode never changes: the window covers the display without its border, and the
 * presenter scales the buffers to it. */
HRESULT STDMETHODCALLTYPE doors_custom_IDXGISwapChain4_SetFullscreenState(IDXGISwapChain4 *This, BOOL fullscreen, IDXGIOutput *target)
{
    struct doors_call c = {{(UINT_PTR)This, fullscreen}};
    struct window_state w;
    UINT size = sizeof(w);
    HWND hwnd = NULL;
    if (!fullscreen && target) return DXGI_ERROR_INVALID_CALL;
    IDXGISwapChain4_GetHwnd(This, &hwnd);
    if (!hwnd || !fullscreen == !is_fullscreen(This)) return S_OK;
    doors_log(1, "SetFullscreenState(%d)", fullscreen);
    /* First, as the window's messages can reach the game's handlers, which may ask. */
    if (doors_unix_call(DOORS_M_IDXGISWAPCHAIN_SETFULLSCREENSTATE, &c)) return E_FAIL;
    if (fullscreen)
    {
        HMONITOR monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTOPRIMARY);
        MONITORINFO mi = {sizeof(mi)};
        DXGI_OUTPUT_DESC od;
        if (target && SUCCEEDED(IDXGIOutput_GetDesc(target, &od))) monitor = od.Monitor;
        GetMonitorInfoW(monitor, &mi);
        w.style = GetWindowLongW(hwnd, GWL_STYLE);
        w.exstyle = GetWindowLongW(hwnd, GWL_EXSTYLE);
        GetWindowRect(hwnd, &w.rect);
        IDXGISwapChain4_SetPrivateData(This, &doors_window_guid, sizeof(w), &w);
        SetWindowLongW(hwnd, GWL_STYLE, FULLSCREEN_STYLE(w.style));
        SetWindowLongW(hwnd, GWL_EXSTYLE, FULLSCREEN_EXSTYLE(w.exstyle));
        SetWindowPos(hwnd, HWND_TOP, mi.rcMonitor.left, mi.rcMonitor.top, mi.rcMonitor.right - mi.rcMonitor.left,
                mi.rcMonitor.bottom - mi.rcMonitor.top, SWP_FRAMECHANGED | SWP_SHOWWINDOW | SWP_NOACTIVATE);
    }
    else if (SUCCEEDED(IDXGISwapChain4_GetPrivateData(This, &doors_window_guid, &size, &w)))
    {
        LONG style = GetWindowLongW(hwnd, GWL_STYLE), exstyle = GetWindowLongW(hwnd, GWL_EXSTYLE);
        /* A game that has restyled its window meanwhile keeps its own style. */
        if ((style & ~WS_VISIBLE) == (FULLSCREEN_STYLE(w.style) & ~WS_VISIBLE))
            SetWindowLongW(hwnd, GWL_STYLE, (w.style & ~WS_VISIBLE) | (style & WS_VISIBLE));
        if (exstyle == FULLSCREEN_EXSTYLE(w.exstyle)) SetWindowLongW(hwnd, GWL_EXSTYLE, w.exstyle);
        SetWindowPos(hwnd, NULL, w.rect.left, w.rect.top, w.rect.right - w.rect.left, w.rect.bottom - w.rect.top,
                SWP_FRAMECHANGED | SWP_NOZORDER | SWP_NOACTIVATE);
    }
    return S_OK;
}

HRESULT STDMETHODCALLTYPE doors_custom_IDXGISwapChain4_GetFullscreenState(IDXGISwapChain4 *This, BOOL *fullscreen, IDXGIOutput **target)
{
    BOOL on = is_fullscreen(This);
    if (fullscreen) *fullscreen = on;
    if (target)
    {
        *target = NULL;
        if (on) return doors_custom_IDXGISwapChain4_GetContainingOutput(This, target);
    }
    return S_OK;
}

HRESULT STDMETHODCALLTYPE doors_custom_IDXGISwapChain4_ResizeTarget(IDXGISwapChain4 *This, const DXGI_MODE_DESC *mode)
{
    RECT r = {0};
    HWND hwnd = NULL;
    if (!mode) return DXGI_ERROR_INVALID_CALL;
    IDXGISwapChain4_GetHwnd(This, &hwnd);
    /* In full screen this picks a display mode; the window covers the display in any. */
    if (!hwnd || !mode->Width || !mode->Height || is_fullscreen(This)) return S_OK;
    r.right = mode->Width;
    r.bottom = mode->Height;
    AdjustWindowRectEx(&r, GetWindowLongW(hwnd, GWL_STYLE), GetMenu(hwnd) != NULL, GetWindowLongW(hwnd, GWL_EXSTYLE));
    SetWindowPos(hwnd, NULL, 0, 0, r.right - r.left, r.bottom - r.top, SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);
    return S_OK;
}
