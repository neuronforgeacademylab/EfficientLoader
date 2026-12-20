import math
import multiprocessing
import random
import sys
import time
from collections.abc import Callable, Sized
from functools import partial
from typing import Any

import psutil

from .config import GpuBatchProfile, LoaderConfig, MiB, ResourceBudget
from .probe import _tensor_bytes
from .resources import (
    HostMemory, HostMonitor, cpu_capacity, cuda_budget, cuda_ordinal, default_host_reserve, host_allowance,
    host_floor, in_distributed_job, local_rank_count, worker_limit,
)
from .tuner import MemoryPressureError, _queue_gate


def _supports_worker_start(dataset: Any, kwargs: dict[str, Any], start_method: str) -> bool:
    main_path = getattr(sys.modules["__main__"], "__file__", None)
    if not main_path or main_path.startswith("<"):
        return False
    if start_method == "fork":
        return True
    for obj in (type(dataset), kwargs.get("collate_fn"), kwargs.get("worker_init_fn")):
        while isinstance(obj, partial):
            obj = obj.func
        name = getattr(obj, "__qualname__", "")
        if "<locals>" in name or "<lambda>" in name:
            return False
    return True


def _sample_batch(dataset: Any, batch_size: int, collate: Any, torch: Any) -> tuple[int, float]:
    """Estimate bytes and serial load time with up to four representative samples."""
    size = len(dataset)
    count = min(4, size, batch_size)
    if count == 0:
        return 0, 0.0
    indices = [index * (size - 1) // max(1, count - 1) for index in range(count)]
    fetch_batch = getattr(dataset, "__getitems__", None)
    python_state = random.getstate()
    numpy_random = sys.modules.get("numpy.random")
    numpy_state = numpy_random.get_state() if numpy_random is not None else None
    try:
        with torch.random.fork_rng(devices=[]):
            started = time.perf_counter()
            samples = fetch_batch(indices) if fetch_batch else [dataset[index] for index in indices]
            batch = collate(samples)
            seconds = time.perf_counter() - started
            return math.ceil(_tensor_bytes(batch, torch) / count), seconds / count
    finally:
        random.setstate(python_state)
        if numpy_state is not None:
            numpy_random.set_state(numpy_state)


def _start_method(context: Any) -> str:
    if context is None:
        return multiprocessing.get_start_method(allow_none=True) or multiprocessing.get_all_start_methods()[0]
    if isinstance(context, str):
        return multiprocessing.get_context(context).get_start_method()
    return context.get_start_method()


def _worker_memory(start_method: str) -> int:
    if start_method == "fork":
        return 256 * MiB
    memory = psutil.Process().memory_info()
    return getattr(memory, "private", memory.rss) + 768 * MiB


def _host_batch_limit(
    payload_per_sample: int, allowance: int, host: HostMemory, workers: int,
    prefetch: int, pinned: bool, worker_bytes: int,
) -> int:
    slots = workers * prefetch
    copies = (slots + 2) * (2 if pinned else 1)
    limit = max(0, allowance - workers * worker_bytes) // (copies * payload_per_sample)
    if workers and host.shared_free is not None:
        shared_limit = max(0, host.shared_free - host.shared_reserve) // ((slots + 2) * payload_per_sample)
        limit = min(limit, shared_limit)
    return limit


def AutoDataLoader(
    dataset: Any,
    batch_size: int | None = 1,
    shuffle: bool | None = None,
    *,
    num_workers: int | None = None,
    prefetch_factor: int | None = None,
    pin_memory: bool | None = None,
    persistent_workers: bool | None = None,
    device: Any = "auto",
    max_workers: int = 4,
    host_reserve_bytes: int | None = None,
    batch_bytes: int | None = None,
    calibrate: bool = True,
    budget: ResourceBudget | None = None,
    gpu_profile: GpuBatchProfile | None = None,
    gpu_reserve_bytes: int | None = None,
    enforce_cuda_budget: bool = False,
    batch_policy: str = "shrink",
    report: Callable[[str], None] | None = print,
    **loader_kwargs: Any,
) -> Any:
    """Size a standard PyTorch DataLoader from remaining resources and report its settings."""
    import torch
    from torch.utils.data import DataLoader, IterableDataset, default_collate

    if max_workers < 0 or any(
        value is not None and value < 0 for value in (num_workers, host_reserve_bytes, gpu_reserve_bytes, batch_bytes)
    ):
        raise ValueError("Worker counts and memory sizes must be nonnegative")
    if prefetch_factor is not None and prefetch_factor < 1:
        raise ValueError("prefetch_factor must be positive")
    if batch_policy not in {"shrink", "error", "keep"}:
        raise ValueError("batch_policy must be shrink, error or keep")

    budget = budget or ResourceBudget()
    ranks = local_rank_count(budget)
    visible_cpus = cpu_capacity()
    cpu_limit = worker_limit(visible_cpus, budget, ranks)
    if num_workers is not None and (budget.cpu_fraction < 1 or ranks > 1) and num_workers > cpu_limit:
        raise ValueError(f"CPU budget allows up to {cpu_limit} workers, but num_workers={num_workers}")
    workers = num_workers if num_workers is not None else 0
    prefetch = prefetch_factor
    pinned = pin_memory if pin_memory is not None else False
    persistent = persistent_workers if persistent_workers is not None else False
    start_method = _start_method(loader_kwargs.get("multiprocessing_context"))
    can_use_workers = (
        num_workers is None and max_workers and not isinstance(dataset, IterableDataset)
        and _supports_worker_start(dataset, loader_kwargs, start_method)
    )
    can_size = isinstance(batch_size, int) and batch_size > 0 and loader_kwargs.get("batch_sampler") is None
    can_sample = (
        can_size and isinstance(dataset, Sized) and not isinstance(dataset, IterableDataset)
        and loader_kwargs.get("sampler") is None
    )
    monitor = HostMonitor()
    host = monitor.sample()
    reserve = default_host_reserve(host.total) if host_reserve_bytes is None else host_reserve_bytes
    allowance = host_allowance(host.available, reserve, budget, ranks)
    if not allowance and batch_policy != "keep":
        raise MemoryPressureError("No host RAM remains inside the budget after the reserve")
    per_sample = None
    seconds_per_sample = None
    largest_real_batch = batch_size
    dataset_limit = None
    if can_sample:
        size = len(dataset)
        dataset_limit = size if size else None
        if not loader_kwargs.get("drop_last"):
            largest_real_batch = min(batch_size, size)
    if can_size and batch_bytes:
        reference_size = largest_real_batch or batch_size
        per_sample = (batch_bytes + reference_size - 1) // reference_size
    elif calibrate and batch_bytes is None and can_sample and allowance:
        try:
            per_sample, seconds_per_sample = _sample_batch(
                dataset, batch_size, loader_kwargs.get("collate_fn") or default_collate, torch,
            )
        except MemoryError as exc:
            raise MemoryPressureError("Host allocation failed during batch calibration; supply batch_bytes") from exc
        except (IndexError, KeyError, TypeError, ValueError, RuntimeError):
            # A short calibration batch may be incompatible with a custom dataset or collator.
            pass
        host = monitor.sample()
        allowance = min(allowance, host_allowance(host.available, reserve, budget, ranks))
    if not allowance and batch_policy != "keep":
        raise MemoryPressureError("Host RAM fell below the reserve during batch calibration")
    if (budget.ram_fraction < 1 or budget.ram_limit_bytes is not None) and can_size and not per_sample and batch_policy != "keep":
        raise ValueError("This loader needs batch_bytes to estimate a batch size against the RAM budget")

    use_cuda = False
    target = None if device == "auto" else torch.device(device)
    explicit_cuda = target is not None and target.type == "cuda"
    if device == "auto" or explicit_cuda:
        try:
            use_cuda = torch.cuda.is_available()
        except (OSError, RuntimeError):
            if explicit_cuda or gpu_profile is not None or enforce_cuda_budget:
                raise MemoryPressureError("CUDA availability could not be determined")
    if explicit_cuda and (
        not use_cuda or (target.index not in (None, 0) and target.index >= torch.cuda.device_count())
    ):
        raise MemoryPressureError(f"CUDA device {target} is unavailable to this process")
    if (budget.vram_fraction < 1 or budget.vram_limit_bytes is not None) and gpu_profile is None and not enforce_cuda_budget:
        raise ValueError("A VRAM budget requires gpu_profile or enforce_cuda_budget=True; tune() can measure GPU batches")
    gpu = None
    gpu_limit = None
    cuda_device = device
    if gpu_profile is not None or enforce_cuda_budget:
        if not use_cuda:
            raise ValueError("gpu_profile and enforce_cuda_budget require an available CUDA device")
        if gpu_profile is not None and not can_size:
            raise ValueError("gpu_profile requires an explicit batch size with standard batching")
        try:
            if device == "auto":
                cuda_device = f"cuda:{cuda_ordinal(torch.cuda)}"
            gpu = cuda_budget(torch.cuda, cuda_device, gpu_reserve_bytes, budget.vram_fraction, budget.vram_limit_bytes)
        except (OSError, RuntimeError) as exc:
            raise MemoryPressureError(f"Could not read the CUDA budget for {cuda_device}") from exc
        if not gpu.available:
            raise MemoryPressureError("No CUDA memory remains inside the budget after the reserve and allocator limit")
        if gpu_profile is not None:
            gpu_limit = gpu_profile.batch_limit(gpu.available)

    depth = prefetch if prefetch is not None else 1
    worker_bytes = _worker_memory(start_method) if workers or can_use_workers else 0
    host = host.divide_shared(ranks)
    if workers and host.shared_unavailable and batch_policy != "keep":
        raise MemoryPressureError("/dev/shm is unavailable; use num_workers=0 or restore shared memory")
    if workers and host.process_slots is not None and workers >= host.process_slots and batch_policy != "keep":
        raise MemoryPressureError("The process-slot budget cannot start the requested workers")
    ram_limit = _host_batch_limit(per_sample, allowance, host, workers, depth, pinned, worker_bytes) if per_sample else None
    limits = [value for value in (ram_limit, gpu_limit, dataset_limit) if value is not None]
    ceiling = min(limits) if limits else None
    requested_batch = batch_size
    if ceiling is not None and largest_real_batch is not None and largest_real_batch > ceiling:
        distributed = ranks > 1 or in_distributed_job() or (
            torch.distributed.is_available() and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        )
        if batch_policy == "shrink" and distributed:
            raise MemoryPressureError(
                f"Rank-local ceiling {ceiling} is below batch {batch_size}; choose a common batch size before training"
            )
        if batch_policy == "error" or (batch_policy == "shrink" and ceiling == 0):
            raise MemoryPressureError(f"Requested batch {batch_size} exceeds the estimated resource ceiling of {ceiling}")
        if batch_policy == "shrink":
            batch_size = ceiling

    payload = per_sample * min(batch_size, largest_real_batch) if per_sample and can_size else batch_bytes
    if can_use_workers and payload:
        limit = min(max_workers, cpu_limit)
        candidates = min(2, limit)
        if seconds_per_sample is not None and can_size:
            batch_seconds = seconds_per_sample * min(batch_size, largest_real_batch)
            candidates = min(limit, math.ceil(batch_seconds / 0.010)) if batch_seconds >= 0.004 else 0
        # Leave half of the selected allowance for other training-side host costs.
        floor = host_floor(host.available, reserve, allowance // 2)
        keep_workers = persistent_workers if persistent_workers is not None else True
        for count in range(candidates, 0, -1):
            config = LoaderConfig(batch_size or 1, count, depth, pinned, keep_workers)
            if _queue_gate(config, payload, host, floor, 0, worker_bytes):
                continue
            workers, prefetch, persistent = count, depth, keep_workers
            if pin_memory is None and use_cuda and payload >= MiB:
                pinned_config = LoaderConfig(config.batch_size, count, depth, True, keep_workers)
                pinned = not _queue_gate(pinned_config, payload, host, floor, 0, worker_bytes)
            break
    if num_workers is None and not workers:
        prefetch, persistent = None, False
        loader_kwargs.pop("multiprocessing_context", None)
        loader_kwargs.pop("timeout", None)
    elif workers and prefetch is None:
        prefetch = 1

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        prefetch_factor=prefetch,
        pin_memory=pinned,
        persistent_workers=persistent,
        **loader_kwargs,
    )
    if enforce_cuda_budget:
        gpu.apply(torch.cuda, cuda_device)
    if report is not None:
        ram_ceiling = str(ram_limit) if ram_limit is not None else "unmeasured"
        gpu_ceiling = str(gpu_limit) if gpu_limit is not None else ("unmeasured" if use_cuda else "n/a")
        dataset_ceiling = f", dataset {dataset_limit}" if dataset_limit is not None else ""
        estimated = str(ceiling) if ceiling is not None else "unmeasured"
        gpu_text = f", VRAM budget {gpu.available / MiB:,.0f} MiB" if gpu is not None else ""
        override = batch_policy == "keep" and ceiling is not None and largest_real_batch > ceiling
        status = " (requested override)" if override else ""
        if not override and ceiling is not None and requested_batch > ceiling and batch_size == requested_batch:
            status = f" (at most {largest_real_batch} samples available)"
        report(
            f"EfficientLoader requested batch {requested_batch}; estimated ceiling {estimated} "
            f"(RAM {ram_ceiling}, GPU {gpu_ceiling}{dataset_ceiling}). Using batch {batch_size}{status}, "
            f"workers {workers}, prefetch {prefetch}, pin_memory {pinned}, persistent_workers {persistent}. "
            f"RAM budget {allowance / MiB:,.0f} MiB{gpu_text}; automatic CPU ceiling {cpu_limit} workers "
            f"with {ranks} local rank(s)."
        )
    return loader
