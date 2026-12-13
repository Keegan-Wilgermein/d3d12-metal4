/* A spinning triangle in a real window, through Doors' d3d12.dll and dxgi.dll under Wine:
 * swapchain on the window, back buffers as render targets, the frame-latency object, and a
 * resize partway through, and full screen and back. Prints the frame rate. `window.exe [seconds]` (default 6). */
#define COBJMACROS
#define WIDL_C_INLINE_WRAPPERS
#include <windows.h>
#include <stdio.h>
#include <math.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include "tri_shaders.h"

static int failures;
#define CHECK(cond, ...) do { if (cond) printf("ok    " __VA_ARGS__); else { failures++; printf("FAIL  " __VA_ARGS__); } printf("\n"); fflush(stdout); } while (0)
#define BUFFERS 2

static BOOL resized;

static LRESULT CALLBACK wndproc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp)
{
    if (msg == WM_SIZE) resized = TRUE;
    if (msg == WM_DESTROY) PostQuitMessage(0);
    return DefWindowProcW(hwnd, msg, wp, lp);
}

/* Full screen covers the display without a border; leaving it puts the window back. */
static void check_fullscreen(IDXGISwapChain3 *sc, HWND hwnd)
{
    RECT before, r;
    BOOL on = TRUE;
    IDXGIOutput *out = NULL;
    MONITORINFO mi = {sizeof(mi)};
    LONG style = GetWindowLongW(hwnd, GWL_STYLE);
    DXGI_MODE_DESC mode = {640, 480};
    HRESULT hr;
    GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTOPRIMARY), &mi);
    GetWindowRect(hwnd, &before);
    hr = IDXGISwapChain3_GetFullscreenState(sc, &on, &out);
    CHECK(hr == S_OK && !on && !out, "windowed to begin with");
    hr = IDXGISwapChain3_SetFullscreenState(sc, TRUE, NULL);
    GetWindowRect(hwnd, &r);
    CHECK(hr == S_OK && EqualRect(&r, &mi.rcMonitor), "full screen: %ldx%ld at %ld,%ld", r.right - r.left, r.bottom - r.top, r.left, r.top);
    GetClientRect(hwnd, &r);
    CHECK(r.right == mi.rcMonitor.right - mi.rcMonitor.left && r.bottom == mi.rcMonitor.bottom - mi.rcMonitor.top, "no border");
    hr = IDXGISwapChain3_GetFullscreenState(sc, &on, &out);
    CHECK(hr == S_OK && on && out, "GetFullscreenState gives the output");
    if (out) IDXGIOutput_Release(out);
    IDXGISwapChain3_ResizeTarget(sc, &mode);
    hr = IDXGISwapChain3_SetFullscreenState(sc, FALSE, NULL);
    GetWindowRect(hwnd, &r);
    CHECK(hr == S_OK && EqualRect(&r, &before) && GetWindowLongW(hwnd, GWL_STYLE) == style, "back in the window: %ldx%ld", r.right - r.left, r.bottom - r.top);
    hr = IDXGISwapChain3_ResizeTarget(sc, &mode);
    GetClientRect(hwnd, &r);
    CHECK(hr == S_OK && r.right == 640 && r.bottom == 480, "ResizeTarget: client area %ldx%ld", r.right, r.bottom);
}

static HMODULE load_beside(const char *name)
{
    char path[MAX_PATH];
    GetModuleFileNameA(NULL, path, MAX_PATH);
    strcpy(strrchr(path, '\\') + 1, name);
    return LoadLibraryA(path);
}

int main(int argc, char **argv)
{
    double seconds = argc > 1 ? atof(argv[1]) : 6.0;
    PFN_D3D12_CREATE_DEVICE create_device = (void *)GetProcAddress(load_beside("d3d12_doors.dll"), "D3D12CreateDevice");
    HRESULT (WINAPI *create_factory)(UINT, REFIID, void **) = (void *)GetProcAddress(load_beside("dxgi_doors.dll"), "CreateDXGIFactory2");
    CHECK(create_device && create_factory, "loaded d3d12_doors.dll and dxgi_doors.dll");

    WNDCLASSW wc = {0, wndproc, 0, 0, GetModuleHandleW(NULL), NULL, LoadCursorW(NULL, (LPCWSTR)IDC_ARROW), NULL, NULL, L"doors"};
    RegisterClassW(&wc);
    HWND hwnd = CreateWindowExW(0, L"doors", L"Doors D3D12 on Metal 4", WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                                100, 100, 800, 600, NULL, NULL, wc.hInstance, NULL);
    CHECK(hwnd != NULL, "window");

    IDXGIFactory4 *factory;
    CHECK(SUCCEEDED(create_factory(0, &IID_IDXGIFactory4, (void **)&factory)), "CreateDXGIFactory2");
    IDXGIAdapter1 *adapter;
    DXGI_ADAPTER_DESC1 ad;
    IDXGIFactory4_EnumAdapters1(factory, 0, &adapter);
    IDXGIAdapter1_GetDesc1(adapter, &ad);
    printf("info  adapter: %ls, %llu MB\n", ad.Description, (unsigned long long)(ad.DedicatedVideoMemory >> 20));
    IDXGIOutput *output;
    if (SUCCEEDED(IDXGIAdapter1_EnumOutputs(adapter, 0, &output)))
    {
        DXGI_OUTPUT_DESC od;
        UINT modes = 0;
        IDXGIOutput_GetDesc(output, &od);
        IDXGIOutput_GetDisplayModeList(output, DXGI_FORMAT_R8G8B8A8_UNORM, 0, &modes, NULL);
        printf("info  output %ls: %ldx%ld, %u modes\n", od.DeviceName, od.DesktopCoordinates.right - od.DesktopCoordinates.left,
               od.DesktopCoordinates.bottom - od.DesktopCoordinates.top, modes);
        IDXGIOutput_Release(output);
    }

    ID3D12Device *dev;
    CHECK(SUCCEEDED(create_device((IUnknown *)adapter, D3D_FEATURE_LEVEL_12_0, &IID_ID3D12Device, (void **)&dev)), "device");
    D3D12_COMMAND_QUEUE_DESC qd = {D3D12_COMMAND_LIST_TYPE_DIRECT};
    ID3D12CommandQueue *queue;
    ID3D12Device_CreateCommandQueue(dev, &qd, &IID_ID3D12CommandQueue, (void **)&queue);

    DXGI_SWAP_CHAIN_DESC1 sd = {0};
    sd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sd.SampleDesc.Count = 1;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.BufferCount = BUFFERS;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    sd.Flags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;
    IDXGISwapChain1 *sc1;
    HRESULT hr = IDXGIFactory4_CreateSwapChainForHwnd(factory, (IUnknown *)queue, hwnd, &sd, NULL, NULL, &sc1);
    CHECK(SUCCEEDED(hr), "CreateSwapChainForHwnd: %08lx", hr);
    if (FAILED(hr)) return 1;
    IDXGISwapChain3 *sc;
    IDXGISwapChain1_QueryInterface(sc1, &IID_IDXGISwapChain3, (void **)&sc);
    IDXGISwapChain1_GetDesc1(sc1, &sd);
    CHECK(sd.Width > 0 && sd.Height > 0, "swapchain sized from the window: %ux%u", sd.Width, sd.Height);
    HANDLE latency = IDXGISwapChain3_GetFrameLatencyWaitableObject(sc);
    CHECK(latency != NULL, "frame latency object");
    IDXGIFactory4 *parent = NULL;
    CHECK(SUCCEEDED(IDXGISwapChain3_GetParent(sc, &IID_IDXGIFactory4, (void **)&parent)) && parent == factory, "GetParent is the factory");
    if (parent) IDXGIFactory4_Release(parent);

    check_fullscreen(sc, hwnd);

    ID3D12RootSignature *rs;
    ID3D12Device_CreateRootSignature(dev, 0, tri_rs_bin, tri_rs_bin_len, &IID_ID3D12RootSignature, (void **)&rs);
    D3D12_INPUT_ELEMENT_DESC layout[] = {
        {"POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
        {"COLOR", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, D3D12_APPEND_ALIGNED_ELEMENT, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
    };
    D3D12_GRAPHICS_PIPELINE_STATE_DESC pd = {0};
    pd.pRootSignature = rs;
    pd.VS = (D3D12_SHADER_BYTECODE){tri_vs_dxil, tri_vs_dxil_len};
    pd.PS = (D3D12_SHADER_BYTECODE){tri_ps_dxil, tri_ps_dxil_len};
    pd.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    pd.SampleMask = UINT_MAX;
    pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    pd.RasterizerState.DepthClipEnable = TRUE;
    pd.InputLayout = (D3D12_INPUT_LAYOUT_DESC){layout, 2};
    pd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    pd.NumRenderTargets = 1;
    pd.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    pd.SampleDesc.Count = 1;
    ID3D12PipelineState *pso;
    CHECK(SUCCEEDED(ID3D12Device_CreateGraphicsPipelineState(dev, &pd, &IID_ID3D12PipelineState, (void **)&pso)), "PSO");

    /* One vertex buffer per back buffer, rewritten each frame for the spin. */
    D3D12_HEAP_PROPERTIES upload = {D3D12_HEAP_TYPE_UPLOAD};
    D3D12_RESOURCE_DESC bd = {D3D12_RESOURCE_DIMENSION_BUFFER, 0, 18 * sizeof(float), 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
    ID3D12Resource *vb[BUFFERS];
    float *vmap[BUFFERS];
    ID3D12CommandAllocator *alloc[BUFFERS];
    UINT64 frame_fence[BUFFERS] = {0};
    for (int i = 0; i < BUFFERS; i++)
    {
        ID3D12Device_CreateCommittedResource(dev, &upload, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, NULL, &IID_ID3D12Resource, (void **)&vb[i]);
        ID3D12Resource_Map(vb[i], 0, NULL, (void **)&vmap[i]);
        ID3D12Device_CreateCommandAllocator(dev, D3D12_COMMAND_LIST_TYPE_DIRECT, &IID_ID3D12CommandAllocator, (void **)&alloc[i]);
    }
    ID3D12GraphicsCommandList *list;
    ID3D12Device_CreateCommandList(dev, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc[0], pso, &IID_ID3D12GraphicsCommandList, (void **)&list);
    ID3D12GraphicsCommandList_Close(list);

    D3D12_DESCRIPTOR_HEAP_DESC hd = {D3D12_DESCRIPTOR_HEAP_TYPE_RTV, BUFFERS};
    ID3D12DescriptorHeap *rtvs;
    ID3D12Device_CreateDescriptorHeap(dev, &hd, &IID_ID3D12DescriptorHeap, (void **)&rtvs);
    UINT inc = ID3D12Device_GetDescriptorHandleIncrementSize(dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    D3D12_CPU_DESCRIPTOR_HANDLE rtv0 = ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(rtvs);
    ID3D12Resource *back[BUFFERS];
    #define MAKE_RTVS() for (int i = 0; i < BUFFERS; i++) { \
        IDXGISwapChain3_GetBuffer(sc, i, &IID_ID3D12Resource, (void **)&back[i]); \
        D3D12_CPU_DESCRIPTOR_HANDLE h = {rtv0.ptr + i * inc}; \
        ID3D12Device_CreateRenderTargetView(dev, back[i], NULL, h); }
    MAKE_RTVS();

    ID3D12Fence *fence;
    ID3D12Device_CreateFence(dev, 0, D3D12_FENCE_FLAG_NONE, &IID_ID3D12Fence, (void **)&fence);
    HANDLE event = CreateEventW(NULL, FALSE, FALSE, NULL);
    UINT64 fence_value = 0;

    LARGE_INTEGER freq, start, now;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&start);
    int frames = 0, resizes = 0;
    BOOL did_resize = FALSE, quit = FALSE;
    resized = FALSE;
    while (!quit)
    {
        MSG msg;
        while (PeekMessageW(&msg, NULL, 0, 0, PM_REMOVE))
        {
            if (msg.message == WM_QUIT) quit = TRUE;
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        QueryPerformanceCounter(&now);
        double t = (double)(now.QuadPart - start.QuadPart) / freq.QuadPart;
        if (t > seconds) break;
        if (!did_resize && t > seconds / 2)
        {
            SetWindowPos(hwnd, NULL, 0, 0, 1000, 700, SWP_NOMOVE | SWP_NOZORDER);
            did_resize = TRUE;
        }
        if (resized)
        {
            /* Wait for the GPU, drop the old buffers, resize, make new RTVs. */
            resized = FALSE;
            ID3D12CommandQueue_Signal(queue, fence, ++fence_value);
            ID3D12Fence_SetEventOnCompletion(fence, fence_value, event);
            WaitForSingleObject(event, 5000);
            for (int i = 0; i < BUFFERS; i++) ID3D12Resource_Release(back[i]);
            hr = IDXGISwapChain3_ResizeBuffers(sc, 0, 0, 0, DXGI_FORMAT_UNKNOWN, DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT);
            if (SUCCEEDED(hr)) resizes++;
            MAKE_RTVS();
            IDXGISwapChain3_GetDesc1(sc, &sd);
        }

        WaitForSingleObjectEx(latency, 1000, TRUE);
        UINT i = IDXGISwapChain3_GetCurrentBackBufferIndex(sc);
        if (ID3D12Fence_GetCompletedValue(fence) < frame_fence[i])
        {
            ID3D12Fence_SetEventOnCompletion(fence, frame_fence[i], event);
            WaitForSingleObject(event, 5000);
        }
        /* Spin, keeping the triangle round in a non-square window. */
        float aspect = (float)sd.Height / (float)sd.Width;
        for (int v = 0; v < 3; v++)
        {
            float a = (float)t * 1.5f + v * 2.0943951f;
            float *p = vmap[i] + v * 6;
            p[0] = 0.7f * sinf(a) * aspect;
            p[1] = 0.7f * cosf(a);
            p[2] = v == 0; p[3] = v == 1; p[4] = v == 2; p[5] = 1;
        }
        ID3D12CommandAllocator_Reset(alloc[i]);
        ID3D12GraphicsCommandList_Reset(list, alloc[i], pso);
        D3D12_RESOURCE_BARRIER b = {D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
        b.Transition = (D3D12_RESOURCE_TRANSITION_BARRIER){back[i], 0, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET};
        ID3D12GraphicsCommandList_ResourceBarrier(list, 1, &b);
        D3D12_CPU_DESCRIPTOR_HANDLE rtv = {rtv0.ptr + i * inc};
        float bg[4] = {0.08f + 0.06f * sinf((float)t), 0.08f, 0.12f + 0.06f * cosf((float)t * 0.7f), 1};
        ID3D12GraphicsCommandList_OMSetRenderTargets(list, 1, &rtv, FALSE, NULL);
        ID3D12GraphicsCommandList_ClearRenderTargetView(list, rtv, bg, 0, NULL);
        D3D12_VIEWPORT vp = {0, 0, (float)sd.Width, (float)sd.Height, 0, 1};
        D3D12_RECT scissor = {0, 0, (LONG)sd.Width, (LONG)sd.Height};
        ID3D12GraphicsCommandList_RSSetViewports(list, 1, &vp);
        ID3D12GraphicsCommandList_RSSetScissorRects(list, 1, &scissor);
        ID3D12GraphicsCommandList_SetGraphicsRootSignature(list, rs);
        ID3D12GraphicsCommandList_IASetPrimitiveTopology(list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        D3D12_VERTEX_BUFFER_VIEW vbv = {ID3D12Resource_GetGPUVirtualAddress(vb[i]), 18 * sizeof(float), 24};
        ID3D12GraphicsCommandList_IASetVertexBuffers(list, 0, 1, &vbv);
        ID3D12GraphicsCommandList_DrawInstanced(list, 3, 1, 0, 0);
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_PRESENT;
        ID3D12GraphicsCommandList_ResourceBarrier(list, 1, &b);
        ID3D12GraphicsCommandList_Close(list);
        ID3D12CommandQueue_ExecuteCommandLists(queue, 1, (ID3D12CommandList **)&list);
        hr = IDXGISwapChain3_Present(sc, 1, 0);
        if (FAILED(hr)) { CHECK(FALSE, "Present: %08lx", hr); break; }
        ID3D12CommandQueue_Signal(queue, fence, ++fence_value);
        frame_fence[i] = fence_value;
        frames++;
    }
    QueryPerformanceCounter(&now);
    double elapsed = (double)(now.QuadPart - start.QuadPart) / freq.QuadPart;
    CHECK(frames > 30, "presented %d frames in %.1f s: %.1f fps (vsync on)", frames, elapsed, frames / elapsed);
    CHECK(resizes >= 1, "resized %d time(s), now %ux%u", resizes, sd.Width, sd.Height);

    ID3D12CommandQueue_Signal(queue, fence, ++fence_value);
    ID3D12Fence_SetEventOnCompletion(fence, fence_value, event);
    WaitForSingleObject(event, 5000);
    for (int i = 0; i < BUFFERS; i++) ID3D12Resource_Release(back[i]);
    IDXGISwapChain3_Release(sc);
    IDXGISwapChain1_Release(sc1);
    printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
    DestroyWindow(hwnd);
    return failures != 0;
}
