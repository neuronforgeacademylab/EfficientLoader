"""Read existing Windows job memory limits without creating or changing a job."""

import ctypes
import sys
from ctypes import wintypes

import psutil


class _BasicLimit(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class ExtendedJobLimit(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimit),
        ("IoInfo", ctypes.c_ulonglong * 6),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


if sys.platform == "win32":
    _query = ctypes.WinDLL("kernel32", use_last_error=True).QueryInformationJobObject
    _query.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p]
    _query.restype = wintypes.BOOL


def memory_limits() -> list[tuple[int, int | None]]:
    if sys.platform != "win32":
        return []
    info = ExtendedJobLimit()
    if not _query(None, 9, ctypes.byref(info), ctypes.sizeof(info), None):
        return []
    flags = info.BasicLimitInformation.LimitFlags
    limits = []
    if flags & 0x100 and info.ProcessMemoryLimit:
        try:
            usage = psutil.Process().memory_info().private
        except (AttributeError, psutil.Error):
            usage = None
        limits.append((info.ProcessMemoryLimit, usage))
    if flags & 0x200 and info.JobMemoryLimit:
        # Peak commit gives conservative headroom when the live job counter is unavailable.
        limits.append((info.JobMemoryLimit, info.PeakJobMemoryUsed))
    return limits
