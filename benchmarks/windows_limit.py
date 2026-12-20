"""A Windows job object bounds aggregate commit for the controlled stress run."""

import ctypes
from ctypes import wintypes


from efficientloader._windows import ExtendedJobLimit


class JobLimit:
    def __init__(self, pid: int, commit_limit: int) -> None:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        H, D, B, P = wintypes.HANDLE, wintypes.DWORD, wintypes.BOOL, ctypes.c_void_p
        signatures = {
            "CreateJobObjectW": ([P, wintypes.LPCWSTR], H),
            "SetInformationJobObject": ([H, ctypes.c_int, P, D], B),
            "QueryInformationJobObject": ([H, ctypes.c_int, P, D, P], B),
            "OpenProcess": ([D, B, D], H),
            "AssignProcessToJobObject": ([H, H], B),
            "CloseHandle": ([H], B),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(kernel, name)
            function.argtypes = arguments
            function.restype = result
        self.kernel = kernel
        self.handle = kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            info = ExtendedJobLimit()
            info.BasicLimitInformation.LimitFlags = 0x00000200 | 0x00002000
            info.JobMemoryLimit = commit_limit
            if not kernel.SetInformationJobObject(self.handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
                raise ctypes.WinError(ctypes.get_last_error())
            process = kernel.OpenProcess(0x0100 | 0x0001, False, pid)
            if not process:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                if not kernel.AssignProcessToJobObject(self.handle, process):
                    raise ctypes.WinError(ctypes.get_last_error())
            finally:
                kernel.CloseHandle(process)
        except BaseException:
            self.close()
            raise

    def peak_commit(self) -> int | None:
        info = ExtendedJobLimit()
        if self.kernel.QueryInformationJobObject(self.handle, 9, ctypes.byref(info), ctypes.sizeof(info), None):
            return info.PeakJobMemoryUsed
        return None

    def close(self) -> None:
        if self.handle:
            self.kernel.CloseHandle(self.handle)
            self.handle = None
