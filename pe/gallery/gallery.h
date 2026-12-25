/* Doors' D3D12 gallery: one scene per rendering technique, each rendered on screen and checked
 * against pixels it can predict. See docs/gallery.md for the scene list. */
#pragma once
#define WIDL_EXPLICIT_AGGREGATE_RETURNS
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

/* Pixels are compared as R, G, B, A bytes. */
#define COLA(r, g, b, a) ((uint32_t)(r) | ((uint32_t)(g) << 8) | ((uint32_t)(b) << 16) | ((uint32_t)(a) << 24))
#define COL(r, g, b) COLA(r, g, b, 255)

/* Compiled bytecode. It lives as long as the program, so descriptions can point at it freely. */
struct Blob {
    const uint8_t *data = nullptr;
    size_t size = 0;
    D3D12_SHADER_BYTECODE code() const { return {data, size}; }
    bool ok() const { return size != 0; }
};

/* A descriptor in one of the gallery's heaps. */
struct View {
    D3D12_CPU_DESCRIPTOR_HANDLE cpu;
    D3D12_GPU_DESCRIPTOR_HANDLE gpu;
    UINT index;
};

/* What a scene draws into: RGBA8 colour, plus a depth-stencil (R32G8X24 typeless, viewed as
 * D32_FLOAT_S8X24_UINT) the scene may use. On entry the colour is cleared to opaque black and
 * in RENDER_TARGET, the depth cleared to 1 and stencil 0, in DEPTH_WRITE; leave them so. */
struct Target {
    ID3D12Resource *color, *depth;
    D3D12_CPU_DESCRIPTOR_HANDLE rtv, dsv;
    UINT w, h;
};

/* A pixel a scene expects at time 0: normalized position (y down), colour, tolerance per byte. */
struct Probe {
    float x, y;
    uint32_t rgba;
    int tol;
    const char *what;
};

struct Gfx {
    HMODULE d3d12 = nullptr; /* the d3d12.dll under test, for its other exports */
    ID3D12Device *dev = nullptr;
    IDXGIFactory4 *factory = nullptr;
    IDXGIAdapter1 *adapter = nullptr;
    ID3D12CommandQueue *queue = nullptr;
    ID3D12DescriptorHeap *views = nullptr, *samplers = nullptr, *rtvs = nullptr, *dsvs = nullptr, *cpu_views = nullptr;
    UINT view_inc = 0, sampler_inc = 0, rtv_inc = 0, dsv_inc = 0;
    UINT next_view = 0, next_sampler = 0, next_rtv = 0, next_dsv = 0, next_cpu_view = 0;
    ID3D12Fence *fence = nullptr;
    UINT64 fence_value = 0;
    HANDLE event = nullptr;
    std::string error; /* the last compile or creation error */
};
extern Gfx g;

#define DEPTH_FORMAT DXGI_FORMAT_D32_FLOAT_S8X24_UINT
#define COLOR_FORMAT DXGI_FORMAT_R8G8B8A8_UNORM

/* Descriptors, allocated for the life of the program. */
View alloc_view(UINT count = 1);    /* shader-visible CBV/SRV/UAV */
View alloc_sampler(UINT count = 1); /* shader-visible sampler */
View alloc_cpu_view();              /* CPU-only CBV/SRV/UAV (ClearUnorderedAccessView needs one) */
D3D12_CPU_DESCRIPTOR_HANDLE alloc_rtv();
D3D12_CPU_DESCRIPTOR_HANDLE alloc_dsv();
View view_at(View first, UINT i);

/* Shaders compile at startup with DXC. `src` gets the shared prelude (scenes.h) prepended. */
Blob compile(const char *src, const char *entry, const char *target, std::vector<const wchar_t *> extra = {});
/* The same as shader model 5 bytecode (DXBC), through d3dcompiler_47: vs_5_0, ps_5_1, ... */
Blob compile_sm5(const char *src, const char *entry, const char *target);
extern bool sm5_only; /* --sm5 */
extern std::vector<std::string> sm5_compiled, sm5_fell_back;
/* The root signature `#define RS "..."` in `src`. */
ID3D12RootSignature *root_signature(const char *src, const char *name = "RS");

D3D12_GRAPHICS_PIPELINE_STATE_DESC pso_desc(ID3D12RootSignature *rs, const Blob &vs, const Blob &ps, DXGI_FORMAT rt = COLOR_FORMAT,
                                            D3D12_PRIMITIVE_TOPOLOGY_TYPE topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE);
ID3D12PipelineState *graphics_pso(const D3D12_GRAPHICS_PIPELINE_STATE_DESC &d);
ID3D12PipelineState *compute_pso(ID3D12RootSignature *rs, const Blob &cs);

ID3D12Resource *buffer(UINT64 size, D3D12_HEAP_TYPE heap = D3D12_HEAP_TYPE_DEFAULT,
                       D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE);
ID3D12Resource *upload(const void *data, size_t size); /* an UPLOAD-heap buffer holding `data` */
D3D12_RESOURCE_DESC tex_desc(DXGI_FORMAT f, UINT w, UINT h, UINT16 mips = 1, UINT16 array = 1,
                             D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE, UINT samples = 1,
                             D3D12_RESOURCE_DIMENSION dim = D3D12_RESOURCE_DIMENSION_TEXTURE2D);
ID3D12Resource *texture(const D3D12_RESOURCE_DESC &d, D3D12_RESOURCE_STATES state, const D3D12_CLEAR_VALUE *clear = nullptr);
/* Fills subresource `sub` from tightly packed rows of `row_bytes` (whole rows of blocks for BC). */
void upload_texture(ID3D12Resource *tex, UINT sub, const void *data, UINT row_bytes, D3D12_RESOURCE_STATES before,
                    D3D12_RESOURCE_STATES after);
/* A texture of `w`x`h` texels of one colour (RGBA8), ready to sample. */
ID3D12Resource *solid_texture(uint32_t rgba, UINT w = 4, UINT h = 4);

/* Records `fn` into a fresh direct list, runs it and waits. */
void immediate(const std::function<void(ID3D12GraphicsCommandList *)> &fn);
void wait_idle();

void barrier(ID3D12GraphicsCommandList *l, ID3D12Resource *r, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after,
             UINT sub = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES);
void uav_barrier(ID3D12GraphicsCommandList *l, ID3D12Resource *r = nullptr);
void viewport(ID3D12GraphicsCommandList *l, float x, float y, float w, float h);
void viewport(ID3D12GraphicsCommandList *l, const Target &t);
void bind_heaps(ID3D12GraphicsCommandList *l);
void srv_2d(ID3D12Resource *r, View v, DXGI_FORMAT f = DXGI_FORMAT_UNKNOWN, UINT mips = (UINT)-1);
void uav_2d(ID3D12Resource *r, View v, DXGI_FORMAT f = DXGI_FORMAT_UNKNOWN, UINT mip = 0);

/* Quads from the prelude's `quad` vertex shader: rect in normalized target space (y down). */
struct QuadArgs {
    float rect[4];
    float color[4];
    float z;
    UINT flip;
    float pad[2];
};
QuadArgs quad(float x0, float y0, float x1, float y1, uint32_t rgba, float z = 0.5f, bool flip = false);
void draw_quad(ID3D12GraphicsCommandList *l, UINT root_param, const QuadArgs &q);

/* RGBA8 pixels of a 2D subresource (read back through a buffer). */
std::vector<uint32_t> read_texture(ID3D12Resource *tex, D3D12_RESOURCE_STATES state, UINT sub = 0, UINT *w = nullptr, UINT *h = nullptr);
std::vector<uint8_t> read_buffer(ID3D12Resource *buf, D3D12_RESOURCE_STATES state, size_t size);

struct Scene {
    const char *name;   /* short, shown on the tile */
    const char *group;  /* basics, output merger, resources, shaders, compute, advanced */
    const char *tests;  /* what it exercises, shown in the single view */
    Scene(const char *n, const char *gr, const char *t) : name(n), group(gr), tests(t) {}
    virtual ~Scene() {}
    /* "" when ready; "unsupported: <why>" for a feature the device reports it lacks; else an error. */
    virtual std::string init() = 0;
    virtual void render(ID3D12GraphicsCommandList *l, const Target &t, float time) = 0;
    virtual std::vector<Probe> probes() { return {}; }
    /* Checks beyond pixels (buffers the GPU wrote), after the check render: "" when right. */
    virtual std::string verify() { return ""; }
    /* How many checks `verify` made, for the report. */
    virtual size_t checked() { return 0; }
};
std::vector<Scene *> &scenes();
/* A scene that runs a feature once at setup and checks what it did: each check is a tile, green
 * if it passed and red if not. `run` returns as `init` does, and calls `check` as it goes. */
struct Checks : Scene {
    using Scene::Scene;
    struct Result {
        std::string what;
        bool ok;
    };
    std::vector<Result> results;
    /* `what` says what was expected, and `got` what happened instead. */
    void check(bool ok, const std::string &what, const std::string &got = "");
    void equal(uint64_t got, uint64_t want, const std::string &what);
    virtual std::string run() = 0;
    std::string init() override;
    void render(ID3D12GraphicsCommandList *l, const Target &t, float) override;
    std::string verify() override;
    size_t checked() override { return results.size(); }
};

#define SCENE(cls) static bool registered_##cls = (scenes().push_back(new cls()), true)

/* Shared HLSL: `quad` and `fullscreen` vertex shaders, `QUAD_RS` root constants. */
extern const char *PRELUDE;

/* The device's and list's newest interfaces, for the features that need them. */
template <typename T, typename F> T *as(F *from)
{
    T *to = nullptr;
    from->QueryInterface(IID_PPV_ARGS(&to));
    return to;
}

/* Feature queries, wrapped. */
template <typename T> bool feature(D3D12_FEATURE f, T &data) { return SUCCEEDED(g.dev->CheckFeatureSupport(f, &data, sizeof data)); }
