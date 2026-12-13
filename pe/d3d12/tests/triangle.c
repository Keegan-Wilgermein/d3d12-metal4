/* A D3D12 triangle, drawn as a game draws one, through Doors' d3d12.dll under Wine: root
 * signature and PSO from DXC-compiled DXIL, vertices in an upload heap, a render target
 * cleared and drawn, a barrier, a copy into a readback heap, and a fence with a Windows event.
 * Two frames, the second after resetting the allocator, each checked pixel by pixel. */
#define COBJMACROS
#define WIDL_C_INLINE_WRAPPERS
#include <windows.h>
#include <stdio.h>
#include <d3d12.h>
#include "tri_shaders.h"

#define DIM 256
static int failures;

/* Saves a frame as a 32-bit BMP beside the exe, so it can be looked at. */
static void save_bmp(const char *name, const unsigned char *px, UINT pitch)
{
    char path[MAX_PATH];
    GetModuleFileNameA(NULL, path, MAX_PATH);
    strcpy(strrchr(path, '\\') + 1, name);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    unsigned int size = 54 + DIM * DIM * 4;
    unsigned char h[54] = {'B', 'M'};
    memcpy(h + 2, &size, 4);
    h[10] = 54; h[14] = 40;
    int w = DIM, ht = -DIM; /* negative: rows top-down */
    memcpy(h + 18, &w, 4);
    memcpy(h + 22, &ht, 4);
    h[26] = 1; h[28] = 32;
    fwrite(h, 1, 54, f);
    for (int y = 0; y < DIM; y++)
        for (int x = 0; x < DIM; x++)
        {
            const unsigned char *p = px + y * pitch + x * 4;
            unsigned char bgra[4] = {p[2], p[1], p[0], p[3]};
            fwrite(bgra, 1, 4, f);
        }
    fclose(f);
    printf("info  saved %s\n", path);
}
#define CHECK(cond, ...) do { if (cond) printf("ok    " __VA_ARGS__); else { failures++; printf("FAIL  " __VA_ARGS__); } printf("\n"); } while (0)
#define DIM 256

int main(void)
{
    char path[MAX_PATH];
    GetModuleFileNameA(NULL, path, MAX_PATH);
    strcpy(strrchr(path, '\\') + 1, "d3d12_doors.dll");
    HMODULE dll = LoadLibraryA(path);
    PFN_D3D12_CREATE_DEVICE create = (void *)GetProcAddress(dll, "D3D12CreateDevice");
    ID3D12Device *dev;
    if (FAILED(create(NULL, D3D_FEATURE_LEVEL_11_0, &IID_ID3D12Device, (void **)&dev))) { printf("FAIL  no device\n"); return 1; }

    D3D12_COMMAND_QUEUE_DESC qd = {D3D12_COMMAND_LIST_TYPE_DIRECT};
    ID3D12CommandQueue *queue;
    ID3D12CommandAllocator *alloc;
    ID3D12GraphicsCommandList *list;
    ID3D12Device_CreateCommandQueue(dev, &qd, &IID_ID3D12CommandQueue, (void **)&queue);
    CHECK(SUCCEEDED(ID3D12Device_CreateCommandAllocator(dev, D3D12_COMMAND_LIST_TYPE_DIRECT, &IID_ID3D12CommandAllocator, (void **)&alloc)), "CreateCommandAllocator");

    ID3D12RootSignature *rs = NULL;
    CHECK(SUCCEEDED(ID3D12Device_CreateRootSignature(dev, 0, tri_rs_bin, tri_rs_bin_len, &IID_ID3D12RootSignature, (void **)&rs)), "CreateRootSignature");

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
    ID3D12PipelineState *pso = NULL;
    HRESULT hr = ID3D12Device_CreateGraphicsPipelineState(dev, &pd, &IID_ID3D12PipelineState, (void **)&pso);
    CHECK(SUCCEEDED(hr), "CreateGraphicsPipelineState: %08lx", hr);
    if (!pso) return 1;

    CHECK(SUCCEEDED(ID3D12Device_CreateCommandList(dev, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, pso, &IID_ID3D12GraphicsCommandList, (void **)&list)), "CreateCommandList");

    /* The same pipeline as a subobject stream (ID3D12Device2::CreatePipelineState), laid out
     * as d3dx12's CD3DX12_PIPELINE_STATE_STREAM_SUBOBJECT does; frame 2 draws with it. */
    #define SUB(T) struct __attribute__((aligned(8))) { D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type; T v; }
    struct
    {
        SUB(ID3D12RootSignature *) rs;
        SUB(D3D12_SHADER_BYTECODE) vs;
        SUB(D3D12_SHADER_BYTECODE) ps;
        SUB(D3D12_INPUT_LAYOUT_DESC) il;
        SUB(D3D12_RASTERIZER_DESC) rast;
        SUB(struct D3D12_RT_FORMAT_ARRAY) rtv;
        SUB(D3D12_PRIMITIVE_TOPOLOGY_TYPE) topo;
    } stream = {
        {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, rs},
        {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, pd.VS},
        {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, pd.PS},
        {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, pd.InputLayout},
        {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, pd.RasterizerState},
        {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, {{DXGI_FORMAT_R8G8B8A8_UNORM}, 1}},
        {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE},
    };
    D3D12_PIPELINE_STATE_STREAM_DESC sdesc = {sizeof(stream), &stream};
    ID3D12Device2 *dev2 = NULL;
    ID3D12PipelineState *pso2 = NULL;
    ID3D12Device_QueryInterface(dev, &IID_ID3D12Device2, (void **)&dev2);
    hr = dev2 ? ID3D12Device2_CreatePipelineState(dev2, &sdesc, &IID_ID3D12PipelineState, (void **)&pso2) : E_NOINTERFACE;
    CHECK(SUCCEEDED(hr), "CreatePipelineState from a subobject stream: %08lx", hr);
    if (dev2) ID3D12Device2_Release(dev2);

    /* Lower-left half in green: x, y, then r, g, b, a. */
    float vertices[] = {-1, -1, 0, 1, 0, 1, 1, -1, 0, 1, 0, 1, -1, 1, 0, 1, 0, 1};
    D3D12_HEAP_PROPERTIES upload = {D3D12_HEAP_TYPE_UPLOAD}, gpu = {D3D12_HEAP_TYPE_DEFAULT}, readback = {D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC bd = {D3D12_RESOURCE_DIMENSION_BUFFER, 0, sizeof(vertices), 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
    ID3D12Resource *vb;
    ID3D12Device_CreateCommittedResource(dev, &upload, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, NULL, &IID_ID3D12Resource, (void **)&vb);
    void *mapped = NULL;
    D3D12_RANGE none = {0, 0};
    CHECK(SUCCEEDED(ID3D12Resource_Map(vb, 0, &none, &mapped)) && mapped, "Map the upload buffer");
    memcpy(mapped, vertices, sizeof(vertices));
    ID3D12Resource_Unmap(vb, 0, NULL);
    D3D12_VERTEX_BUFFER_VIEW vbv = {ID3D12Resource_GetGPUVirtualAddress(vb), sizeof(vertices), 24};
    CHECK(vbv.BufferLocation != 0, "GetGPUVirtualAddress %llx", (unsigned long long)vbv.BufferLocation);

    D3D12_RESOURCE_DESC td = {D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, DIM, DIM, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET};
    D3D12_CLEAR_VALUE clear = {DXGI_FORMAT_R8G8B8A8_UNORM, {0, 0, 1, 1}};
    ID3D12Resource *rt;
    CHECK(SUCCEEDED(ID3D12Device_CreateCommittedResource(dev, &gpu, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_RENDER_TARGET, &clear, &IID_ID3D12Resource, (void **)&rt)), "render target");

    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT rows;
    UINT64 row_size, total;
    ID3D12Device_GetCopyableFootprints(dev, &td, 0, 1, 0, &fp, &rows, &row_size, &total);
    CHECK(fp.Footprint.RowPitch == ((DIM * 4 + 255) & ~255) && rows == DIM && row_size == DIM * 4, "GetCopyableFootprints: pitch %u rows %u", fp.Footprint.RowPitch, rows);
    bd.Width = total;
    ID3D12Resource *rb;
    ID3D12Device_CreateCommittedResource(dev, &readback, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, NULL, &IID_ID3D12Resource, (void **)&rb);

    D3D12_DESCRIPTOR_HEAP_DESC hd = {D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1};
    ID3D12DescriptorHeap *rtvs;
    ID3D12Device_CreateDescriptorHeap(dev, &hd, &IID_ID3D12DescriptorHeap, (void **)&rtvs);
    D3D12_CPU_DESCRIPTOR_HANDLE rtv = ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(rtvs);
    ID3D12Device_CreateRenderTargetView(dev, rt, NULL, rtv);

    ID3D12Fence *fence;
    ID3D12Device_CreateFence(dev, 0, D3D12_FENCE_FLAG_NONE, &IID_ID3D12Fence, (void **)&fence);
    HANDLE event = CreateEventW(NULL, FALSE, FALSE, NULL);

    /* Frame 3 is for looking at: a red/green/blue triangle on a dark background. */
    float show[] = {0, 0.8f, 1, 0, 0, 1, 0.75f, -0.7f, 0, 1, 0, 1, -0.75f, -0.7f, 0, 0, 1, 1};
    ID3D12Resource *show_vb;
    bd.Width = sizeof(show);
    ID3D12Device_CreateCommittedResource(dev, &upload, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, NULL, &IID_ID3D12Resource, (void **)&show_vb);
    ID3D12Resource_Map(show_vb, 0, &none, &mapped);
    memcpy(mapped, show, sizeof(show));
    D3D12_VERTEX_BUFFER_VIEW show_vbv = {ID3D12Resource_GetGPUVirtualAddress(show_vb), sizeof(show), 24};

    float clears[3][4] = {{0, 0, 1, 1}, {1, 0, 0, 1}, {0.08f, 0.08f, 0.1f, 1}};
    unsigned char want_bg[2][4] = {{0, 0, 255, 255}, {255, 0, 0, 255}};
    for (int frame = 0; frame < 3; frame++)
    {
        if (frame)
        {
            CHECK(SUCCEEDED(ID3D12CommandAllocator_Reset(alloc)), "frame %d: allocator Reset", frame);
            CHECK(SUCCEEDED(ID3D12GraphicsCommandList_Reset(list, alloc, pso2 ? pso2 : pso)), "frame %d: list Reset (with the stream PSO)", frame);
            D3D12_RESOURCE_BARRIER back = {D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
            back.Transition = (D3D12_RESOURCE_TRANSITION_BARRIER){rt, 0, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET};
            ID3D12GraphicsCommandList_ResourceBarrier(list, 1, &back);
        }
        ID3D12GraphicsCommandList_OMSetRenderTargets(list, 1, &rtv, FALSE, NULL);
        ID3D12GraphicsCommandList_ClearRenderTargetView(list, rtv, clears[frame], 0, NULL);
        D3D12_VIEWPORT vp = {0, 0, DIM, DIM, 0, 1};
        D3D12_RECT sc = {0, 0, DIM, DIM};
        ID3D12GraphicsCommandList_RSSetViewports(list, 1, &vp);
        ID3D12GraphicsCommandList_RSSetScissorRects(list, 1, &sc);
        ID3D12GraphicsCommandList_SetGraphicsRootSignature(list, rs);
        ID3D12GraphicsCommandList_IASetPrimitiveTopology(list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ID3D12GraphicsCommandList_IASetVertexBuffers(list, 0, 1, frame == 2 ? &show_vbv : &vbv);
        ID3D12GraphicsCommandList_DrawInstanced(list, 3, 1, 0, 0);
        D3D12_RESOURCE_BARRIER b = {D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
        b.Transition = (D3D12_RESOURCE_TRANSITION_BARRIER){rt, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE};
        ID3D12GraphicsCommandList_ResourceBarrier(list, 1, &b);
        D3D12_TEXTURE_COPY_LOCATION dst = {rb, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT}, src = {rt, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
        dst.PlacedFootprint = fp;
        src.SubresourceIndex = 0;
        ID3D12GraphicsCommandList_CopyTextureRegion(list, &dst, 0, 0, 0, &src, NULL);
        CHECK(SUCCEEDED(ID3D12GraphicsCommandList_Close(list)), "frame %d: Close", frame);

        ID3D12CommandQueue_ExecuteCommandLists(queue, 1, (ID3D12CommandList **)&list);
        ID3D12CommandQueue_Signal(queue, fence, frame + 1);
        ID3D12Fence_SetEventOnCompletion(fence, frame + 1, event);
        CHECK(WaitForSingleObject(event, 5000) == WAIT_OBJECT_0, "frame %d: fence event fired", frame);

        unsigned char *px = NULL;
        D3D12_RANGE all = {0, total};
        ID3D12Resource_Map(rb, 0, &all, (void **)&px);
        unsigned char *ll = px + (DIM - 4) * fp.Footprint.RowPitch + 4 * 4, *ur = px + 4 * fp.Footprint.RowPitch + (DIM - 4) * 4;
        if (frame == 2)
        {
            save_bmp("triangle.bmp", px, fp.Footprint.RowPitch);
            ID3D12Resource_Unmap(rb, 0, NULL);
            continue;
        }
        CHECK(ll[0] == 0 && ll[1] == 255 && ll[2] == 0 && ll[3] == 255, "frame %d: lower left is the green triangle (%u %u %u %u)", frame, ll[0], ll[1], ll[2], ll[3]);
        CHECK(!memcmp(ur, want_bg[frame], 4), "frame %d: upper right is the clear colour (%u %u %u %u)", frame, ur[0], ur[1], ur[2], ur[3]);
        ID3D12Resource_Unmap(rb, 0, NULL);
    }

    ID3D12Resource_Release(show_vb);
    ID3D12Resource_Release(rb);
    ID3D12Resource_Release(rt);
    ID3D12Resource_Release(vb);
    ID3D12DescriptorHeap_Release(rtvs);
    ID3D12PipelineState_Release(pso);
    if (pso2) ID3D12PipelineState_Release(pso2);
    ID3D12RootSignature_Release(rs);
    ID3D12GraphicsCommandList_Release(list);
    ID3D12CommandAllocator_Release(alloc);
    ID3D12Fence_Release(fence);
    ID3D12CommandQueue_Release(queue);
    ULONG left = ID3D12Device_Release(dev);
    CHECK(left == 0, "everything released (%lu left on the device)", left);
    printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
    return failures != 0;
}
