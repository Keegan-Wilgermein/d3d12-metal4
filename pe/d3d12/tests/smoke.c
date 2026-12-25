/* Smoke test for Doors' d3d12.dll, as an x86-64 game would use it: device, debug layer,
 * QueryInterface across versions, fences on the CPU and a queue, names and private data.
 * Loads the DLL by path (as d3d12_doors.dll) so Wine's own d3d12 isn't picked by name. */
#define COBJMACROS
#define WIDL_C_INLINE_WRAPPERS
#include <windows.h>
#include <stdio.h>
#include <d3d12.h>
#include <d3d12sdklayers.h>

static int failures;
#define CHECK(cond, ...) do { if (cond) printf("ok    " __VA_ARGS__); else { failures++; printf("FAIL  " __VA_ARGS__); } printf("\n"); } while (0)

int main(int argc, char **argv)
{
    char path[MAX_PATH];
    GetModuleFileNameA(NULL, path, MAX_PATH);
    strcpy(strrchr(path, '\\') + 1, "d3d12_doors.dll");
    HMODULE dll = LoadLibraryA(path);
    CHECK(dll != NULL, "load %s", path);
    if (!dll) return 1;
    PFN_D3D12_CREATE_DEVICE create = (void *)GetProcAddress(dll, "D3D12CreateDevice");
    PFN_D3D12_GET_DEBUG_INTERFACE get_debug = (void *)GetProcAddress(dll, "D3D12GetDebugInterface");

    ID3D12Debug *debug = NULL;
    CHECK(SUCCEEDED(get_debug(&IID_ID3D12Debug, (void **)&debug)) && debug, "D3D12GetDebugInterface");
    if (debug) { ID3D12Debug_EnableDebugLayer(debug); ID3D12Debug_Release(debug); }

    CHECK(create(NULL, D3D_FEATURE_LEVEL_11_0, &IID_ID3D12Device, NULL) == S_FALSE, "D3D12CreateDevice probe returns S_FALSE");
    ID3D12Device *dev = NULL;
    HRESULT hr = create(NULL, D3D_FEATURE_LEVEL_12_0, &IID_ID3D12Device, (void **)&dev);
    CHECK(SUCCEEDED(hr) && dev, "D3D12CreateDevice: %08lx", hr);
    if (!dev) return 1;

    ID3D12Device5 *dev5 = NULL;
    CHECK(SUCCEEDED(ID3D12Device_QueryInterface(dev, &IID_ID3D12Device5, (void **)&dev5)) && (void *)dev5 == (void *)dev, "QueryInterface Device5 gives the same object");
    if (dev5) ID3D12Device5_Release(dev5);
    ID3D12Device9 *dev9 = NULL;
    CHECK(SUCCEEDED(ID3D12Device_QueryInterface(dev, &IID_ID3D12Device9, (void **)&dev9)) && (void *)dev9 == (void *)dev, "QueryInterface Device9 gives the same object");
    if (dev9) ID3D12Device9_Release(dev9);
    IUnknown *not_a_device = (void *)1;
    CHECK(ID3D12Device_QueryInterface(dev, &IID_ID3D12Resource, (void **)&not_a_device) == E_NOINTERFACE && !not_a_device, "QueryInterface Resource is refused");

    CHECK(ID3D12Device_GetNodeCount(dev) == 1, "GetNodeCount");
    UINT inc = ID3D12Device_GetDescriptorHandleIncrementSize(dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    CHECK(inc == 24, "CBV/SRV/UAV increment %u", inc);
    LUID luid = ID3D12Device_GetAdapterLuid(dev);
    CHECK(luid.LowPart != 0, "GetAdapterLuid %08lx", luid.LowPart);

    ID3D12Fence *fence = NULL;
    CHECK(SUCCEEDED(ID3D12Device_CreateFence(dev, 3, D3D12_FENCE_FLAG_NONE, &IID_ID3D12Fence, (void **)&fence)), "CreateFence");
    CHECK(ID3D12Fence_GetCompletedValue(fence) == 3, "initial value 3");
    ID3D12Fence_Signal(fence, 5);
    CHECK(ID3D12Fence_GetCompletedValue(fence) == 5, "CPU Signal to 5");

    D3D12_COMMAND_QUEUE_DESC qd = {D3D12_COMMAND_LIST_TYPE_DIRECT, 0, D3D12_COMMAND_QUEUE_FLAG_NONE, 0};
    ID3D12CommandQueue *queue = NULL;
    CHECK(SUCCEEDED(ID3D12Device_CreateCommandQueue(dev, &qd, &IID_ID3D12CommandQueue, (void **)&queue)), "CreateCommandQueue");
    CHECK(SUCCEEDED(ID3D12CommandQueue_Signal(queue, fence, 7)), "queue Signal 7");
    CHECK(SUCCEEDED(ID3D12Fence_SetEventOnCompletion(fence, 7, NULL)), "SetEventOnCompletion(7, NULL) blocks until done");
    CHECK(ID3D12Fence_GetCompletedValue(fence) == 7, "GPU reached 7");
    UINT64 freq = 0;
    ID3D12CommandQueue_GetTimestampFrequency(queue, &freq);
    CHECK(freq > 0, "timestamp frequency %llu", (unsigned long long)freq);
    D3D12_COMMAND_QUEUE_DESC back = ID3D12CommandQueue_GetDesc(queue);
    CHECK(back.Type == D3D12_COMMAND_LIST_TYPE_DIRECT, "GetDesc");

    ID3D12Device *owner = NULL;
    CHECK(SUCCEEDED(ID3D12CommandQueue_GetDevice(queue, &IID_ID3D12Device, (void **)&owner)) && owner == dev, "GetDevice");
    if (owner) ID3D12Device_Release(owner);

    ID3D12Fence_SetName(fence, L"frame fence");
    GUID guid = {0x12345678, 0x1234, 0x1234, {1, 2, 3, 4, 5, 6, 7, 8}};
    UINT data = 0xfeed, size = 0;
    ID3D12Fence_SetPrivateData(fence, &guid, sizeof(data), &data);
    ID3D12Fence_GetPrivateData(fence, &guid, &size, NULL);
    UINT got = 0;
    ID3D12Fence_GetPrivateData(fence, &guid, &size, &got);
    CHECK(size == 4 && got == 0xfeed, "private data round trip");

    /* A root signature built at runtime, as engines do: constants, a CBV, an SRV table, a sampler. */
    PFN_D3D12_SERIALIZE_ROOT_SIGNATURE serialize = (void *)GetProcAddress(dll, "D3D12SerializeRootSignature");
    D3D12_DESCRIPTOR_RANGE range = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 4, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
    D3D12_ROOT_PARAMETER params[3] = {0};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants.Num32BitValues = 4;
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params[1].Descriptor.ShaderRegister = 1;
    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[2].DescriptorTable.NumDescriptorRanges = 1;
    params[2].DescriptorTable.pDescriptorRanges = &range;
    D3D12_STATIC_SAMPLER_DESC sampler = {D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_TEXTURE_ADDRESS_MODE_WRAP, 0, 1, D3D12_COMPARISON_FUNC_NEVER, D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK, 0, D3D12_FLOAT32_MAX, 0, 0, D3D12_SHADER_VISIBILITY_ALL};
    D3D12_ROOT_SIGNATURE_DESC rsd = {3, params, 1, &sampler, D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT};
    ID3DBlob *blob = NULL, *errors = NULL;
    hr = serialize(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &errors);
    CHECK(SUCCEEDED(hr) && blob && ID3D10Blob_GetBufferSize(blob) > 44, "D3D12SerializeRootSignature: %08lx", hr);
    ID3D12RootSignature *rs = NULL;
    if (blob)
    {
        hr = ID3D12Device_CreateRootSignature(dev, 0, ID3D10Blob_GetBufferPointer(blob), ID3D10Blob_GetBufferSize(blob), &IID_ID3D12RootSignature, (void **)&rs);
        CHECK(SUCCEEDED(hr), "CreateRootSignature from the serialized blob: %08lx", hr);
        ID3D10Blob_Release(blob);
    }

    /* A heap, and a buffer placed in it. */
    D3D12_HEAP_DESC heap_desc = {1 << 20, {D3D12_HEAP_TYPE_UPLOAD}, 0, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS};
    ID3D12Heap *heap = NULL;
    CHECK(SUCCEEDED(ID3D12Device_CreateHeap(dev, &heap_desc, &IID_ID3D12Heap, (void **)&heap)), "CreateHeap");
    D3D12_RESOURCE_DESC bd = {D3D12_RESOURCE_DIMENSION_BUFFER, 0, 4096, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
    ID3D12Resource *placed = NULL;
    hr = ID3D12Device_CreatePlacedResource(dev, heap, 65536, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, NULL, &IID_ID3D12Resource, (void **)&placed);
    UINT *mapped = NULL;
    if (placed) ID3D12Resource_Map(placed, 0, NULL, (void **)&mapped);
    CHECK(SUCCEEDED(hr) && mapped, "CreatePlacedResource at 64 KB, mapped");
    if (mapped) { mapped[0] = 42; CHECK(mapped[0] == 42, "placed buffer is writable"); }

    D3D12_QUERY_HEAP_DESC qhd = {D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 16, 0};
    ID3D12QueryHeap *qheap = NULL;
    CHECK(SUCCEEDED(ID3D12Device_CreateQueryHeap(dev, &qhd, &IID_ID3D12QueryHeap, (void **)&qheap)), "CreateQueryHeap (timestamps)");

    D3D12_INDIRECT_ARGUMENT_DESC arg = {D3D12_INDIRECT_ARGUMENT_TYPE_DRAW};
    D3D12_COMMAND_SIGNATURE_DESC csd = {sizeof(D3D12_DRAW_ARGUMENTS), 1, &arg, 0};
    ID3D12CommandSignature *sig = NULL;
    CHECK(SUCCEEDED(ID3D12Device_CreateCommandSignature(dev, &csd, NULL, &IID_ID3D12CommandSignature, (void **)&sig)), "CreateCommandSignature");
    if (sig) ID3D12CommandSignature_Release(sig);
    if (qheap) ID3D12QueryHeap_Release(qheap);
    if (placed) ID3D12Resource_Release(placed);
    if (heap) ID3D12Heap_Release(heap);
    if (rs) ID3D12RootSignature_Release(rs);

    D3D12_FEATURE_DATA_D3D12_OPTIONS opts;
    hr = ID3D12Device_CheckFeatureSupport(dev, D3D12_FEATURE_D3D12_OPTIONS, &opts, sizeof(opts));
    printf("info  CheckFeatureSupport(OPTIONS): %08lx\n", hr);

    ID3D12CommandQueue_Release(queue);
    ID3D12Fence_Release(fence);
    ULONG left = ID3D12Device_Release(dev);
    CHECK(left == 0, "device released (%lu left)", left);
    printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
    return failures != 0;
}
