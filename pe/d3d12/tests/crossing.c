/* What a D3D12 method call costs an x86-64 program, returning to it each time. (A loop inside
 * the DLL costs far less: the x86 emulator switches the CPU's memory ordering at each change
 * between the program's code and Unix code, with a system call each way.) */
#define COBJMACROS
#include <initguid.h>
#include <d3d12.h>
#include <stdio.h>

static double now(void)
{
    LARGE_INTEGER f, t;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1e9 / (double)f.QuadPart;
}

int main(void)
{
    HMODULE lib = LoadLibraryA("d3d12_doors.dll"), ntdll = GetModuleHandleA("ntdll.dll");
    HRESULT (WINAPI *create)(IUnknown *, D3D_FEATURE_LEVEL, REFIID, void **) = (void *)GetProcAddress(lib, "D3D12CreateDevice");
    for (int i = 0; i < 2; i++)
    {
        const char *name = i ? "__wine_unix_call_dispatcher_arm64ec" : "__wine_unix_call_dispatcher";
        void **p = (void **)GetProcAddress(ntdll, name);
        HMODULE owner = NULL;
        char path[MAX_PATH] = "(no DLL)";
        if (p && GetModuleHandleExA(6, *p, &owner)) GetModuleFileNameA(owner, path, MAX_PATH);
        printf("%s at %p -> %p %s\n", name, p, p ? *p : NULL, path);
    }
    ID3D12Device *dev = NULL;
    if (!create || FAILED(create(NULL, D3D_FEATURE_LEVEL_11_0, &IID_ID3D12Device, (void **)&dev))) return printf("no device\n"), 1;
    D3D12_HEAP_PROPERTIES heap = {D3D12_HEAP_TYPE_UPLOAD};
    D3D12_RESOURCE_DESC d = {D3D12_RESOURCE_DIMENSION_BUFFER, 0, 65536, 1, 1, 1, 0, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
    ID3D12Resource *r = NULL;
    ID3D12Device_CreateCommittedResource(dev, &heap, 0, &d, D3D12_RESOURCE_STATE_GENERIC_READ, NULL, &IID_ID3D12Resource, (void **)&r);
    D3D12_DESCRIPTOR_HEAP_DESC hd = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 64};
    ID3D12DescriptorHeap *from = NULL, *to = NULL;
    ID3D12Device_CreateDescriptorHeap(dev, &hd, &IID_ID3D12DescriptorHeap, (void **)&from);
    ID3D12Device_CreateDescriptorHeap(dev, &hd, &IID_ID3D12DescriptorHeap, (void **)&to);
    if (!r || !from || !to) return printf("no resources\n"), 1;
    D3D12_CPU_DESCRIPTOR_HANDLE a, b;
    from->lpVtbl->GetCPUDescriptorHandleForHeapStart(from, &a);
    to->lpVtbl->GetCPUDescriptorHandleForHeapStart(to, &b);
    enum { N = 300000 };
    volatile UINT64 sum = 0;
    double t0 = now();
    for (int i = 0; i < N; i++) sum += ID3D12Resource_GetGPUVirtualAddress(r);
    double t1 = now();
    for (int i = 0; i < N; i++) ID3D12Device_CopyDescriptorsSimple(dev, 1, b, a, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    double t2 = now();
    /* DOORS_D3D12_SKIP=directcalls gives the cost through the emulator's wrapper. */
    printf("GetGPUVirtualAddress %.0f ns, CopyDescriptorsSimple %.0f ns a call\n", (t1 - t0) / N, (t2 - t1) / N);
    return 0;
}
