/* Doors' d3d12.dll: the exported entry points. Everything else is generated trampolines
 * (generated/thunks.c) into the Rust renderer on the Unix side, which owns every object. */
#include "common.h"
#include <d3d12.h>
#include <string.h>

/* Bring-up: the moment an export is entered, before anything that could fail. */
static void entered(const char *name)
{
    DWORD written;
    HANDLE f = CreateFileA("C:\\users\\Public\\doors-d3d12-calls.txt", FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_ALWAYS, 0, NULL);
    if (f == INVALID_HANDLE_VALUE) return;
    WriteFile(f, name, (DWORD)strlen(name), &written, NULL);
    WriteFile(f, "\n", 1, &written, NULL);
    CloseHandle(f);
}

static HRESULT call(enum doors_unix_func func, struct doors_call *c)
{
    return doors_call_hr(func, c);
}


HRESULT WINAPI D3D12CreateDevice(IUnknown *adapter, D3D_FEATURE_LEVEL level, REFIID riid, void **device)
{
    entered("D3D12CreateDevice");
    if (doors_ready()) doors_log(1, "D3D12CreateDevice(adapter %p, level %#x, out %p)", adapter, level, device);
    struct doors_call c = {{(UINT_PTR)adapter, (UINT)level, (UINT_PTR)riid, (UINT_PTR)device}};
    return call(DOORS_CREATE_DEVICE, &c);
}

HRESULT WINAPI D3D12GetDebugInterface(REFIID riid, void **debug)
{
    entered("D3D12GetDebugInterface");
    struct doors_call c = {{(UINT_PTR)riid, (UINT_PTR)debug}};
    return call(DOORS_GET_DEBUG_INTERFACE, &c);
}

/* Version 0 in the slot marks the unversioned (1.0) desc. */
HRESULT WINAPI D3D12SerializeRootSignature(const D3D12_ROOT_SIGNATURE_DESC *desc, D3D_ROOT_SIGNATURE_VERSION version,
                                           ID3DBlob **blob, ID3DBlob **errors)
{
    entered("D3D12SerializeRootSignature");
    struct doors_call c = {{(UINT_PTR)desc, 0, (UINT_PTR)blob, (UINT_PTR)errors}};
    return call(DOORS_SERIALIZE_ROOT_SIGNATURE, &c);
}

HRESULT WINAPI D3D12SerializeVersionedRootSignature(const D3D12_VERSIONED_ROOT_SIGNATURE_DESC *desc,
                                                    ID3DBlob **blob, ID3DBlob **errors)
{
    entered("D3D12SerializeVersionedRootSignature");
    struct doors_call c = {{(UINT_PTR)desc, 1, (UINT_PTR)blob, (UINT_PTR)errors}};
    return call(DOORS_SERIALIZE_ROOT_SIGNATURE, &c);
}

HRESULT WINAPI D3D12CreateRootSignatureDeserializer(const void *data, SIZE_T size, REFIID riid, void **out)
{
    entered("D3D12CreateRootSignatureDeserializer");
    struct doors_call c = {{(UINT_PTR)data, size, (UINT_PTR)riid, (UINT_PTR)out, 0}};
    return call(DOORS_CREATE_ROOT_SIGNATURE_DESERIALIZER, &c);
}

HRESULT WINAPI D3D12CreateVersionedRootSignatureDeserializer(const void *data, SIZE_T size, REFIID riid, void **out)
{
    entered("D3D12CreateVersionedRootSignatureDeserializer");
    struct doors_call c = {{(UINT_PTR)data, size, (UINT_PTR)riid, (UINT_PTR)out, 1}};
    return call(DOORS_CREATE_ROOT_SIGNATURE_DESERIALIZER, &c);
}

HRESULT WINAPI D3D12EnableExperimentalFeatures(UINT count, const IID *iids, void *structs, UINT *sizes)
{
    entered("D3D12EnableExperimentalFeatures");
    if (doors_ready()) doors_log(1, "D3D12EnableExperimentalFeatures(%u)", count);
    return E_NOINTERFACE;
}

/* Ordinal 100 in Windows' d3d12.dll; nothing calls it that Doors knows of. */
HRESULT WINAPI GetBehaviorValue(void)
{
    entered("GetBehaviorValue");
    return E_NOTIMPL;
}

HRESULT WINAPI D3D12GetInterface(REFCLSID clsid, REFIID riid, void **out)
{
    entered("D3D12GetInterface");
    if (doors_ready()) doors_log(1, "D3D12GetInterface({%08lx-%04x}, {%08lx})", clsid->Data1, clsid->Data2, riid->Data1);
    if (out) *out = NULL;
    return E_NOINTERFACE;
}
