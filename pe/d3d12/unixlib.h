#ifndef DOORS_PE_UNIXLIB_H
#define DOORS_PE_UNIXLIB_H
#define WIN32_NO_STATUS
#include <windows.h>
#undef WIN32_NO_STATUS
#include <ntstatus.h>
#include <winternl.h>
#include "doors_unixlib.h"

NTSTATUS doors_unixlib_init(HMODULE self);
NTSTATUS doors_unix_call(enum doors_unix_func func, void *params);
#endif
