import ctypes
import os
import re
import shutil
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import psutil

from .config import GiB, MiB, ResourceBudget
from . import _cgroups, _windows


def _linux_groups(memberships: str | None = None) -> dict[str, tuple[Path, ...]]:
    if sys.platform != "linux":
        return {}
    return _cgroups.directories(
        _cgroups.read(Path("/proc/self/cgroup")) if memberships is None else memberships,
        _cgroups.read(Path("/proc/self/mountinfo")),
    )


def _env_int(name: str) -> int | None:
    return _cgroups.integer(os.environ.get(name, ""))


def local_rank_count(budget: ResourceBudget) -> int:
    if budget.local_ranks is not None:
        return budget.local_ranks
    for name in ("LOCAL_WORLD_SIZE", "OMPI_COMM_WORLD_LOCAL_SIZE", "SLURM_NTASKS_PER_NODE"):
        count = _env_int(name)
        if count:
            return count
    slurm_tasks = os.environ.get("SLURM_STEP_TASKS_PER_NODE") or os.environ.get("SLURM_TASKS_PER_NODE", "")
    if slurm_tasks and len(slurm_tasks) <= 4096:
        counts = []
        for entry in slurm_tasks.split(","):
            match = re.fullmatch(r"([0-9]{1,20})(?:\(x[0-9]{1,20}\))?", entry)
            if not match:
                break
            counts.append(int(match[1]))
        else:
            return max(1, *counts)
    return 1


def in_distributed_job() -> bool:
    for name in ("WORLD_SIZE", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "SLURM_STEP_NUM_TASKS", "SLURM_NTASKS"):
        size = _env_int(name)
        if size:
            return size > 1
    return False


def cuda_ordinal(cuda: Any) -> int:
    count = cuda.device_count()
    if count <= 1:
        return 0
    for name in ("LOCAL_RANK", "OMPI_COMM_WORLD_LOCAL_RANK", "SLURM_LOCALID"):
        rank = _env_int(name)
        if rank is not None:
            if rank >= count:
                raise ValueError("Local rank exceeds visible CUDA devices; pass the rank's visible device explicitly")
            return rank
    return 0


def cpu_capacity() -> int:
    process_cpu_count = getattr(os, "process_cpu_count", os.cpu_count)
    count = process_cpu_count() or 1
    try:
        count = min(count, len(psutil.Process().cpu_affinity()))
    except (AttributeError, psutil.Error, NotImplementedError):
        pass
    limits = _cgroups.cpu_limits(_linux_groups())
    slurm = _env_int("SLURM_CPUS_PER_TASK")
    if slurm:
        limits.append(slurm)
    return max(1, min(count, *limits) if limits else count)


if sys.platform == "win32":
    class _PerformanceInfo(ctypes.Structure):
        # PERFORMANCE_INFORMATION from psapi.h.
        _fields_ = [
            ("size", ctypes.c_ulong),
            *[(name, ctypes.c_size_t) for name in (
                "commit_total", "commit_limit", "commit_peak", "physical_total",
                "physical_available", "system_cache", "kernel_total", "kernel_paged",
                "kernel_nonpaged", "page_size",
            )],
            ("handles", ctypes.c_ulong),
            ("processes", ctypes.c_ulong),
            ("threads", ctypes.c_ulong),
        ]

    _get_performance_info = ctypes.WinDLL("psapi", use_last_error=True).GetPerformanceInfo
    _get_performance_info.argtypes = [ctypes.POINTER(_PerformanceInfo), ctypes.c_ulong]
    _get_performance_info.restype = ctypes.c_int


def _commit_available() -> int | None:
    if sys.platform != "win32":
        return None
    info = _PerformanceInfo()
    info.size = ctypes.sizeof(info)
    if _get_performance_info(ctypes.byref(info), info.size):
        return max(0, info.commit_limit - info.commit_total) * info.page_size
    return None


@dataclass(frozen=True)
class HostMemory:
    available: int
    total: int
    shared_free: int | None
    shared_total: int | None
    shared_unavailable: bool = False
    process_slots: int | None = None
    memory_usage_unknown: bool = False

    @property
    def shared_reserve(self) -> int:
        return min(8 * MiB, (self.shared_total or 0) // 10)

    def divide_shared(self, ranks: int) -> "HostMemory":
        return replace(
            self, shared_free=None if self.shared_free is None else self.shared_free // ranks,
            shared_total=None if self.shared_total is None else self.shared_total // ranks,
            process_slots=None if self.process_slots is None else self.process_slots // ranks,
        )


def _address_space_headroom() -> int | None:
    if sys.platform == "win32":
        return None
    import resource

    if not hasattr(resource, "RLIMIT_AS"):
        return None
    try:
        limit, _ = resource.getrlimit(resource.RLIMIT_AS)
        if limit >= 0:
            return max(0, limit - psutil.Process().memory_info().vms)
    except (OSError, ValueError, psutil.Error):
        pass
    return None


class HostMonitor:
    def __init__(self) -> None:
        self._memberships = None
        self.groups: dict[str, tuple[Path, ...]] = {}

    def sample(self) -> HostMemory:
        if sys.platform == "linux":
            memberships = _cgroups.read(Path("/proc/self/cgroup"))
            if memberships != self._memberships:
                self._memberships = memberships
                self.groups = _linux_groups(memberships)
        physical = psutil.virtual_memory()
        available, total = physical.available, physical.total
        commit_available = _commit_available()
        if commit_available is not None:
            available = min(available, commit_available)
        address_space = _address_space_headroom()
        if address_space is not None:
            available = min(available, address_space)
        limits = [*_cgroups.memory_limits(self.groups), *_windows.memory_limits()]
        for limit, usage in limits:
            total = min(total, limit)
            available = min(available, limit if usage is None else max(0, limit - usage))
        slurm_memory = _env_int("SLURM_MEM_PER_NODE")
        slurm_per_cpu = _env_int("SLURM_MEM_PER_CPU")
        slurm_cpus = _env_int("SLURM_CPUS_ON_NODE") or _env_int("SLURM_CPUS_PER_TASK")
        if not slurm_memory and slurm_per_cpu and slurm_cpus:
            slurm_memory = slurm_per_cpu * slurm_cpus
        if slurm_memory:
            total = min(total, slurm_memory * MiB)
            available = min(available, total)

        shared_free = shared_total = None
        shared_unavailable = False
        if sys.platform == "linux":
            try:
                if not os.access("/dev/shm", os.W_OK | os.X_OK):
                    raise PermissionError("/dev/shm is unavailable")
                shared = shutil.disk_usage("/dev/shm")
            except OSError:
                shared_unavailable = True
            else:
                shared_free, shared_total = shared.free, shared.total
        return HostMemory(
            available, total, shared_free, shared_total, shared_unavailable,
            _cgroups.process_slots(self.groups), any(usage is None for _, usage in limits),
        )


def default_host_reserve(total: int) -> int:
    return min(max(GiB, total // 10), total // 4)


def default_gpu_reserve(total: int) -> int:
    return min(max(512 * MiB, total // 10), total // 4)


def usable_bytes(available: int, reserve: int, fraction: float) -> int:
    return int(max(0, available - reserve) * fraction)


def host_allowance(available: int, reserve: int, budget: ResourceBudget, ranks: int = 1) -> int:
    allowance = usable_bytes(available, reserve, budget.ram_fraction) // ranks
    return min(allowance, budget.ram_limit_bytes) if budget.ram_limit_bytes is not None else allowance


def host_floor(available: int, reserve: int, allowance: int | None) -> int:
    return reserve if allowance is None else max(reserve, available - allowance)


def worker_limit(visible_cpus: int, budget: ResourceBudget, ranks: int = 1) -> int:
    # Leave one slot for the training process.
    return max(0, int(visible_cpus * budget.cpu_fraction) // ranks - 1)


@dataclass(frozen=True)
class CudaBudget:
    total: int
    reserved: int
    free: int
    available: int

    def apply(self, cuda: Any, device: Any) -> None:
        cuda.set_per_process_memory_fraction((self.reserved + self.available) / self.total, device)


def cuda_budget(cuda: Any, device: Any, reserve: int | None, fraction: float, limit: int | None = None) -> CudaBudget:
    free, total = cuda.mem_get_info(device)
    reserved = cuda.memory_reserved(device)
    floor = default_gpu_reserve(total) if reserve is None else reserve
    available = usable_bytes(free, floor, fraction)
    if limit is not None:
        available = min(available, limit)
    existing_limit = getattr(cuda, "get_per_process_memory_fraction", None)
    if existing_limit is not None:
        available = min(available, max(0, int(total * existing_limit(device)) - reserved))
    return CudaBudget(total, reserved, free, available)


def pressure_reason(memory: HostMemory, reserve: int, *, workers: int) -> str:
    if memory.available <= reserve:
        return f"Host memory fell to {memory.available / MiB:.0f} MiB available"
    if workers and memory.shared_unavailable:
        return "/dev/shm is unavailable or inaccessible"
    if workers and memory.shared_free is not None and memory.shared_free <= memory.shared_reserve:
        return f"/dev/shm fell to {memory.shared_free / MiB:.0f} MiB free"
    return ""
