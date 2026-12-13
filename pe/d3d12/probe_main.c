/* An x86-64 test program, standing in for a game: loads the ARM64EC probe DLL and prints what
 * the Unix side reports. */
#include <windows.h>
#include <stdio.h>

int main(void)
{
    HMODULE dll = LoadLibraryA("doors_probe.dll");
    if (!dll) { printf("LoadLibrary failed: %lu\n", GetLastError()); return 1; }
    int (*probe)(char *, int) = (void *)GetProcAddress(dll, "doors_probe");
    if (!probe) { printf("no doors_probe export\n"); return 1; }
    char buf[256];
    probe(buf, sizeof(buf));
    printf("doors_probe: %s\n", buf);
    double (*crossing)(int) = (void *)GetProcAddress(dll, "doors_probe_crossing");
    int (*empty)(int) = (void *)GetProcAddress(dll, "doors_probe_empty");
    for (int round = 0; round < 3; round++)
    {
        LARGE_INTEGER f, a, b;
        int n = 200000, acc = 0;
        QueryPerformanceFrequency(&f);
        QueryPerformanceCounter(&a);
        for (int i = 0; i < n; i++) acc = empty(acc);
        QueryPerformanceCounter(&b);
        printf("x64 -> ARM64EC call: %.0f ns, unix call: %.0f ns (%d)\n",
               (double)(b.QuadPart - a.QuadPart) * 1e9 / (double)f.QuadPart / n, crossing(n), acc);
    }
    return 0;
}
