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

/* Wine's own dispatcher, once DOORS_INIT has checked it: calls jump straight to it.
 *
 * For an x86-64 process the dispatcher ntdll exports is a wrapper in the emulator, which turns
 * the CPU's x86 memory ordering off for the call, and on again before the program's next x86
 * code. Each is a system call, so a call from the program cost ~250 ns, nearly all of it that.
 * Leaving the ordering on is safe: it only makes the Unix side's memory accesses stricter than
 * Arm requires, and the emulator's record of it stays true. */
void *doors_direct_dispatcher;

#ifdef __arm64ec__
/* The wrapper ends by loading Wine's dispatcher and jumping to it, all registers as they came:
 * adrp x16, page; ldr x16, [x16, #offset]; br x16. Returns what it loads, or NULL if this
 * wrapper looks any different. */
void *doors_find_direct_dispatcher(void)
{
    const uint32_t *p = dispatcher ? (const uint32_t *)*dispatcher : NULL;
    HMODULE owner = NULL;
    /* Only a DLL's code is read: anything else isn't the emulator's wrapper. */
    if (!p || !GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (const WCHAR *)p, &owner)) return NULL;
    for (int i = 0; i < 48; i++)
    {
        uint32_t adrp = p[i], ldr = p[i + 1];
        if (adrp == 0xd65f03c0) return NULL; /* ret: past the wrapper's end */
        if ((adrp & 0x9f00001f) != 0x90000010 || (ldr & 0xffc003ff) != 0xf9400210 || p[i + 2] != 0xd61f0200) continue;
        int64_t pages = (int64_t)((((adrp >> 5) & 0x7ffff) << 2) | ((adrp >> 29) & 3));
        if (pages & 0x100000) pages -= 0x200000;
        uintptr_t at = ((uintptr_t)(p + i) & ~(uintptr_t)0xfff) + pages * 4096 + ((ldr >> 10) & 0xfff) * 8;
        return *(void **)at;
    }
    return NULL;
}

/* A plain jump: a C call through the pointer would take Unix code for x86-64 code to emulate. */
__attribute__((naked)) static NTSTATUS direct_call(uint64_t handle, unsigned int func, void *params, void *target)
{
    __asm__("mov x16, x3\n\tbr x16");
}
#else
void *doors_find_direct_dispatcher(void) { return NULL; }
#endif

NTSTATUS doors_unix_call(enum doors_unix_func func, void *params)
{
    if (!unixlib_handle) return STATUS_DLL_NOT_FOUND;
#ifdef __arm64ec__
    void *direct = *(void *volatile *)&doors_direct_dispatcher;
    if (direct) return direct_call(unixlib_handle, func, params, direct);
#endif
    /* Read each time: ntdll fills the dispatcher in after start-up. */
    return (*dispatcher)(unixlib_handle, func, params);
}
