/* What d3d12.dll and dxgi.dll share: loading the Unix side, and the waiter thread. */
#ifndef DOORS_COMMON_H
#define DOORS_COMMON_H
#include "unixlib.h"

/* Set by each DLL's DllMain: where to find doors_d3d12.so. */
extern HMODULE doors_self;

/* Loads the Unix side and registers the vtables, once (not in DllMain: loader lock). */
BOOL doors_ready(void);
/* doors_ready() and a unix call; E_FAIL if either fails, else the call's HRESULT. */
HRESULT doors_call_hr(unsigned int func, struct doors_call *c);

enum doors_wait_kind
{
    DOORS_WAIT_FENCE,   /* object: ID3D12Fence; SetEvent(handle) */
    DOORS_WAIT_PRESENT, /* object: IDXGISwapChain; ReleaseSemaphore(handle) */
};
/* Signals `handle` once `object` reaches `value`. Takes a reference on `object` and its own
 * copy of `handle` for as long as the wait lasts. */
HRESULT doors_wait_add(IUnknown *object, UINT64 value, HANDLE handle, enum doors_wait_kind kind);
/* A line in Doors' D3D12 log (DOORS_D3D12_LOG), printf-style. Level 0 is a warning, 1 trace. */
void doors_log(int level, const char *fmt, ...);

/* Whether `object` has reached `value`, waiting up to `timeout_ms`. */
BOOL doors_reached(IUnknown *object, UINT64 value, UINT64 timeout_ms, enum doors_wait_kind kind);
#endif
