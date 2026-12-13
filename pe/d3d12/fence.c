/* ID3D12Fence::SetEventOnCompletion: the one D3D12 call that needs a Windows object. */
#include "common.h"
#include <d3d12.h>

#include "generated/methods.h"

/* GPU and CPU (QueryPerformanceCounter) timestamps taken together: the GPU one on the Unix side,
 * the CPU one here, as only Windows knows its performance counter. */
HRESULT STDMETHODCALLTYPE doors_custom_ID3D12CommandQueue_GetClockCalibration(ID3D12CommandQueue *This, UINT64 *gpu, UINT64 *cpu)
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
