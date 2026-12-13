/* Waits that end in a Windows object being signalled: fence events (SetEventOnCompletion) and
 * frame-latency semaphores (presents). One thread works through them all: it blocks on the
 * Unix side for the oldest (1 ms at a time) and then checks every pending wait. */
#include "common.h"

struct wait
{
    IUnknown *object;
    UINT64 value;
    HANDLE handle;
    enum doors_wait_kind kind;
};

static CRITICAL_SECTION lock;
static struct wait *waits;
static size_t count, capacity;
static HANDLE wake, thread;
static INIT_ONCE once = INIT_ONCE_STATIC_INIT;

BOOL doors_reached(IUnknown *object, UINT64 value, UINT64 timeout_ms, enum doors_wait_kind kind)
{
    struct doors_call c = {{(UINT_PTR)object, value, timeout_ms}};
    doors_unix_call(kind == DOORS_WAIT_FENCE ? DOORS_FENCE_WAIT : DOORS_PRESENT_WAIT, &c);
    return c.ret != 0;
}

static void finish(struct wait *w)
{
    if (w->kind == DOORS_WAIT_FENCE) SetEvent(w->handle);
    else ReleaseSemaphore(w->handle, 1, NULL);
    CloseHandle(w->handle);
    w->object->lpVtbl->Release(w->object);
}

static DWORD WINAPI waiter(void *arg)
{
    for (;;)
    {
        EnterCriticalSection(&lock);
        size_t n = count;
        struct wait first = n ? waits[0] : (struct wait){0};
        LeaveCriticalSection(&lock);
        if (!n)
        {
            WaitForSingleObject(wake, INFINITE);
            continue;
        }
        doors_reached(first.object, first.value, 1, first.kind);
        EnterCriticalSection(&lock);
        for (size_t i = 0; i < count;)
        {
            if (doors_reached(waits[i].object, waits[i].value, 0, waits[i].kind))
            {
                finish(&waits[i]);
                /* Keep the order: the oldest stays first. */
                memmove(&waits[i], &waits[i + 1], (count - i - 1) * sizeof(*waits));
                count--;
            }
            else i++;
        }
        LeaveCriticalSection(&lock);
    }
    return 0;
}

static BOOL CALLBACK start(INIT_ONCE *o, void *param, void **context)
{
    InitializeCriticalSection(&lock);
    wake = CreateEventW(NULL, FALSE, FALSE, NULL);
    thread = CreateThread(NULL, 0, waiter, NULL, 0, NULL);
    return wake && thread;
}

HRESULT doors_wait_add(IUnknown *object, UINT64 value, HANDLE handle, enum doors_wait_kind kind)
{
    HANDLE mine;
    if (!InitOnceExecuteOnce(&once, start, NULL, NULL)) return E_FAIL;
    if (!DuplicateHandle(GetCurrentProcess(), handle, GetCurrentProcess(), &mine, 0, FALSE, DUPLICATE_SAME_ACCESS))
        return E_FAIL;
    object->lpVtbl->AddRef(object);
    EnterCriticalSection(&lock);
    if (count == capacity)
    {
        size_t cap = capacity ? capacity * 2 : 16;
        struct wait *grown = waits ? HeapReAlloc(GetProcessHeap(), 0, waits, cap * sizeof(*waits))
                                   : HeapAlloc(GetProcessHeap(), 0, cap * sizeof(*waits));
        if (!grown)
        {
            LeaveCriticalSection(&lock);
            CloseHandle(mine);
            object->lpVtbl->Release(object);
            return E_OUTOFMEMORY;
        }
        waits = grown;
        capacity = cap;
    }
    waits[count++] = (struct wait){object, value, mine, kind};
    LeaveCriticalSection(&lock);
    SetEvent(wake);
    return S_OK;
}
