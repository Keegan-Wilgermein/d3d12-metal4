/* The fence calls that need Windows objects: events, and the performance counter. */
#include "common.h"
#include <d3d12.h>

#include "generated/methods.h"

/* GPU and CPU (QueryPerformanceCounter) timestamps taken together: the GPU one on the Unix side,
 * the CPU one here, as only Windows knows its performance counter. */
HRESULT STDMETHODCALLTYPE doors_custom_ID3D12CommandQueue1_GetClockCalibration(ID3D12CommandQueue *This, UINT64 *gpu, UINT64 *cpu)
{
    struct doors_call c = {{(UINT_PTR)This, (UINT_PTR)gpu}};
    LARGE_INTEGER now;
    if (!gpu || !cpu) return E_INVALIDARG;
    if (doors_unix_call(DOORS_M_ID3D12COMMANDQUEUE_GETCLOCKCALIBRATION, &c)) return E_FAIL;
    QueryPerformanceCounter(&now);
    *cpu = now.QuadPart;
    return (HRESULT)c.ret;
}

HRESULT STDMETHODCALLTYPE doors_custom_ID3D12Fence1_SetEventOnCompletion(ID3D12Fence1 *This, UINT64 value, HANDLE event)
{
    IUnknown *object = (IUnknown *)This;
    if (!event)
    {
        while (!doors_reached(object, value, 1000, DOORS_WAIT_FENCE)) {}
        return S_OK;
    }
    if (doors_reached(object, value, 0, DOORS_WAIT_FENCE))
        return SetEvent(event) ? S_OK : E_FAIL;
    return doors_wait_add(object, value, event, DOORS_WAIT_FENCE);
}

/* SetEventOnMultipleFenceCompletion: all of the fences, or any of them. */
struct multi_wait
{
    HANDLE event;
    UINT count;
    BOOL any;
    struct { IUnknown *fence; UINT64 value; } waits[];
};

/* Whether it's done, waiting up to a millisecond or so if not. */
static BOOL multi_reached(const struct multi_wait *w, UINT64 timeout_ms)
{
    UINT reached = 0;
    for (UINT i = 0; i < w->count; i++)
    {
        BOOL r = doors_reached(w->waits[i].fence, w->waits[i].value, i == reached ? timeout_ms : 0, DOORS_WAIT_FENCE);
        if (r && w->any) return TRUE;
        if (!r && !w->any) return FALSE;
        reached += r;
    }
    return !w->any;
}

static DWORD WINAPI multi_thread(void *arg)
{
    struct multi_wait *w = arg;
    while (!multi_reached(w, 1)) {}
    SetEvent(w->event);
    CloseHandle(w->event);
    for (UINT i = 0; i < w->count; i++) w->waits[i].fence->lpVtbl->Release(w->waits[i].fence);
    HeapFree(GetProcessHeap(), 0, w);
    return 0;
}

HRESULT STDMETHODCALLTYPE doors_custom_ID3D12Device14_SetEventOnMultipleFenceCompletion(ID3D12Device10 *This, ID3D12Fence *const *fences,
    const UINT64 *values, UINT count, D3D12_MULTIPLE_FENCE_WAIT_FLAGS flags, HANDLE event)
{
    struct multi_wait *w;
    if (!count || !fences || !values) return E_INVALIDARG;
    w = HeapAlloc(GetProcessHeap(), 0, sizeof(*w) + count * sizeof(w->waits[0]));
    if (!w) return E_OUTOFMEMORY;
    w->event = NULL;
    w->count = count;
    w->any = (flags & D3D12_MULTIPLE_FENCE_WAIT_FLAG_ANY) != 0;
    for (UINT i = 0; i < count; i++)
    {
        w->waits[i].fence = (IUnknown *)fences[i];
        w->waits[i].value = values[i];
    }
    if (!event) /* blocks, as SetEventOnCompletion does */
        while (!multi_reached(w, 1)) {}
    if (!event || multi_reached(w, 0))
    {
        HeapFree(GetProcessHeap(), 0, w);
        return !event || SetEvent(event) ? S_OK : E_FAIL;
    }
    if (!DuplicateHandle(GetCurrentProcess(), event, GetCurrentProcess(), &w->event, 0, FALSE, DUPLICATE_SAME_ACCESS))
    {
        HeapFree(GetProcessHeap(), 0, w);
        return E_FAIL;
    }
    for (UINT i = 0; i < count; i++) w->waits[i].fence->lpVtbl->AddRef(w->waits[i].fence);
    if (QueueUserWorkItem(multi_thread, w, WT_EXECUTELONGFUNCTION)) return S_OK;
    for (UINT i = 0; i < count; i++) w->waits[i].fence->lpVtbl->Release(w->waits[i].fence);
    CloseHandle(w->event);
    HeapFree(GetProcessHeap(), 0, w);
    return E_FAIL;
}
