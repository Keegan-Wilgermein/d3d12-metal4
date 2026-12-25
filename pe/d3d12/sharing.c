/* The device calls about Windows memory and handles: heaps over existing allocations, and shared
 * handles. */
#include "common.h"
#include <d3d12.h>

#include "generated/methods.h"

/* ---- Heaps over memory the process already has ---- */

static HRESULT open_heap(ID3D12Device10 *This, const void *address, SIZE_T size, REFIID riid, void **heap)
{
    struct doors_call c = {{(UINT_PTR)This, (UINT_PTR)address, size, (UINT_PTR)riid, (UINT_PTR)heap}};
    if (doors_unix_call(DOORS_M_ID3D12DEVICE13_OPENEXISTINGHEAPFROMADDRESS1, &c)) return E_FAIL;
    return (HRESULT)c.ret;
}

HRESULT STDMETHODCALLTYPE doors_custom_ID3D12Device14_OpenExistingHeapFromAddress1(ID3D12Device10 *This, const void *address, SIZE_T size,
                                                                                  REFIID riid, void **heap)
{
    return open_heap(This, address, size, riid, heap);
}

/* The heap covers the whole VirtualAlloc allocation that starts at `address`. */
HRESULT STDMETHODCALLTYPE doors_custom_ID3D12Device14_OpenExistingHeapFromAddress(ID3D12Device10 *This, const void *address, REFIID riid, void **heap)
{
    MEMORY_BASIC_INFORMATION info;
    if (!VirtualQuery(address, &info, sizeof(info)) || info.State != MEM_COMMIT || info.AllocationBase != address) return E_INVALIDARG;
    return open_heap(This, address, info.RegionSize, riid, heap);
}

HRESULT STDMETHODCALLTYPE doors_custom_ID3D12Device14_OpenExistingHeapFromFileMapping(ID3D12Device10 *This, HANDLE mapping, REFIID riid, void **heap)
{
    /* The view stays mapped: the heap's memory is the game's mapping, for the process's life. */
    void *view = MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, 0);
    HRESULT hr;
    if (!view) return E_INVALIDARG;
    hr = doors_custom_ID3D12Device14_OpenExistingHeapFromAddress(This, view, riid, heap);
    if (FAILED(hr)) UnmapViewOfFile(view);
    return hr;
}

/* ---- Shared handles ----
 *
 * A handle is a small file mapping naming the object, so it can be duplicated, named, opened by
 * name and closed like any other. Metal objects don't cross processes here, so opening one in
 * another process fails. The object is kept alive: closing the last handle can't be noticed. */

struct shared
{
    UINT64 magic;
    UINT64 process;
    UINT64 object;
};
#define SHARED_MAGIC 0x3153726f6f44ull /* "DoorS1" */

HRESULT STDMETHODCALLTYPE doors_custom_ID3D12Device14_CreateSharedHandle(ID3D12Device10 *This, ID3D12DeviceChild *object,
    const SECURITY_ATTRIBUTES *attributes, DWORD access, const WCHAR *name, HANDLE *handle)
{
    struct shared *s;
    HANDLE mapping;
    if (!object || !handle) return E_INVALIDARG;
    *handle = NULL;
    mapping = CreateFileMappingW(INVALID_HANDLE_VALUE, (SECURITY_ATTRIBUTES *)attributes, PAGE_READWRITE, 0, sizeof(*s), name);
    if (!mapping) return HRESULT_FROM_WIN32(GetLastError());
    if (name && GetLastError() == ERROR_ALREADY_EXISTS)
    {
        CloseHandle(mapping);
        return DXGI_ERROR_NAME_ALREADY_EXISTS;
    }
    s = MapViewOfFile(mapping, FILE_MAP_WRITE, 0, 0, sizeof(*s));
    if (!s)
    {
        CloseHandle(mapping);
        return E_FAIL;
    }
    object->lpVtbl->AddRef(object);
    *s = (struct shared){SHARED_MAGIC, GetCurrentProcessId(), (UINT_PTR)object};
    UnmapViewOfFile(s);
    *handle = mapping;
    return S_OK;
}

HRESULT STDMETHODCALLTYPE doors_custom_ID3D12Device14_OpenSharedHandle(ID3D12Device10 *This, HANDLE handle, REFIID riid, void **object)
{
    HRESULT hr = E_INVALIDARG;
    struct shared *s;
    if (object) *object = NULL;
    s = MapViewOfFile(handle, FILE_MAP_READ, 0, 0, sizeof(*s));
    if (!s) return E_INVALIDARG;
    if (s->magic == SHARED_MAGIC && s->process == GetCurrentProcessId())
        {
        IUnknown *found = (IUnknown *)(UINT_PTR)s->object;
        hr = found->lpVtbl->QueryInterface(found, riid, object);
    }
    else if (s->magic == SHARED_MAGIC)
        doors_log(0, "OpenSharedHandle of an object from another process");
    UnmapViewOfFile(s);
    return hr;
}

HRESULT STDMETHODCALLTYPE doors_custom_ID3D12Device14_OpenSharedHandleByName(ID3D12Device10 *This, const WCHAR *name, DWORD access, HANDLE *handle)
{
    if (!name || !handle) return E_INVALIDARG;
    *handle = OpenFileMappingW(FILE_MAP_ALL_ACCESS, FALSE, name);
    return *handle ? S_OK : HRESULT_FROM_WIN32(GetLastError());
}
