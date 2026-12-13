/* A test DLL: proves the PE -> Unix path before any D3D12 runs through it. */
#include "unixlib.h"
#include <stdio.h>

static HMODULE self;

BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, void *reserved)
{
    if (reason == DLL_PROCESS_ATTACH) self = instance;
    return TRUE;
}

/* Nanoseconds per unix call, over `n` calls. */
__declspec(dllexport) double doors_probe_crossing(int n)
{
    LARGE_INTEGER f, a, b;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&a);
    for (int i = 0; i < n; i++) doors_unix_call(DOORS_NOP, NULL);
    QueryPerformanceCounter(&b);
    UINT64 count = 0;
    doors_unix_call(DOORS_NOP, &count);
    printf("  unix side counted %llu calls\n", (unsigned long long)count);
    return (double)(b.QuadPart - a.QuadPart) * 1e9 / (double)f.QuadPart / n;
}

/* Nanoseconds per call of an ordinary function in this DLL from x86-64 code is measured by
 * the caller; this is the callee. */
__declspec(dllexport) int doors_probe_empty(int x) { return x + 1; }

/* Fills `buf` with "<status> <metal4> <gpu name>". */
__declspec(dllexport) int doors_probe(char *buf, int len)
{
    char name[128] = {0};
    struct doors_probe_params p = {name, sizeof(name), 0};
    NTSTATUS status = doors_unixlib_init(self);
    if (!status) status = doors_unix_call(DOORS_PROBE, &p);
    return snprintf(buf, len, "%08lx %u %s", (unsigned long)status, p.metal4, name);
}
