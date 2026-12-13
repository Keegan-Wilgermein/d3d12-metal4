/* Finding and calling doors_d3d12.so from the PE side.
 *
 * Mach9's Wine can load a Unix library for any DLL by path (NtQueryVirtualMemory with
 * MemoryWineLoadUnixLibByName), so this DLL doesn't need to be a Wine builtin. The library
 * sits next to this DLL, or wherever DOORS_D3D12_UNIXLIB (a Unix path) points. */
#include "unixlib.h"
#include <stdint.h>
#include <stdio.h>
#include <wchar.h>

NTSTATUS NTAPI NtQueryVirtualMemory(HANDLE process, const void *addr, int info_class, void *buffer,
                                    SIZE_T len, SIZE_T *res_len);

#define MemoryWineLoadUnixLibByName 1002

static uint64_t unixlib_handle;
static NTSTATUS (WINAPI **dispatcher)(uint64_t, unsigned int, void *);

/* An NT path ("\??\Z:\...") for the library: next to this DLL, or from the environment. */
static BOOL library_path(HMODULE self, WCHAR *out, DWORD len)
{
    WCHAR path[MAX_PATH];
    DWORD n = GetEnvironmentVariableW(L"DOORS_D3D12_UNIXLIB", path, MAX_PATH);
    if (n && n < MAX_PATH)
    {
        /* A Unix path: Wine's Z: drive is the root of the Mac's file system. */
        WCHAR *p;
        for (p = path; *p; p++) if (*p == '/') *p = '\\';
        return swprintf(out, len, L"\\??\\Z:%s", path) > 0;
    }
    n = GetModuleFileNameW(self, path, MAX_PATH);
    if (!n || n >= MAX_PATH) return FALSE;
    WCHAR *slash = wcsrchr(path, '\\');
    if (!slash) return FALSE;
    slash[1] = 0;
    return swprintf(out, len, L"\\??\\%sdoors_d3d12.so", path) > 0;
}

NTSTATUS doors_unixlib_init(HMODULE self)
{
    WCHAR path[MAX_PATH + 16];
    UNICODE_STRING name;
    uint64_t res[2] = {0};
    NTSTATUS status;
    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");

#ifdef __arm64ec__
    dispatcher = (void *)GetProcAddress(ntdll, "__wine_unix_call_dispatcher_arm64ec");
#else
    dispatcher = (void *)GetProcAddress(ntdll, "__wine_unix_call_dispatcher");
#endif
    if (!dispatcher) return STATUS_ENTRYPOINT_NOT_FOUND;
    if (!library_path(self, path, ARRAYSIZE(path))) return STATUS_OBJECT_PATH_INVALID;
    RtlInitUnicodeString(&name, path);
    status = NtQueryVirtualMemory(GetCurrentProcess(), &name, MemoryWineLoadUnixLibByName, res, sizeof(res), NULL);
    if (status) return status;
    unixlib_handle = res[1];
    return STATUS_SUCCESS;
}

NTSTATUS doors_unix_call(enum doors_unix_func func, void *params)
{
    if (!unixlib_handle) return STATUS_DLL_NOT_FOUND;
    /* Read each time: ntdll fills the dispatcher in after start-up. */
    return (*dispatcher)(unixlib_handle, func, params);
}
