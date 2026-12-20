import errno
import importlib
import json
import math
import multiprocessing as mp
import random
import time
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import asdict, dataclass
from multiprocessing.connection import Connection
from typing import Any

import psutil

from .config import LoaderConfig, Metrics, MiB, Trial, TuneOptions, Workload
from .resources import HostMonitor, cuda_budget, default_gpu_reserve, host_floor, pressure_reason


class ProbeMemoryPressure(RuntimeError):
    pass


class EmptyProbe(RuntimeError):
    pass


class ProbeDeviceUnavailable(RuntimeError):
    pass


_RESULT_LIMIT = 16 * 1024


def _send_result(sender: Connection, status: str, reason: str = "", metrics: Metrics | None = None) -> None:
    payload = {"status": status, "reason": reason[:2048], "metrics": asdict(metrics) if metrics else None}
    sender.send_bytes(json.dumps(payload, allow_nan=False, ensure_ascii=False).encode())


def _read_result(receiver: Connection) -> tuple[str, str, Metrics | None]:
    payload = json.loads(receiver.recv_bytes(_RESULT_LIMIT))
    status, reason, raw = payload["status"], payload["reason"], payload["metrics"]
    if status not in {"ok", "oom", "pressure", "skipped", "worker_failure", "device_unavailable", "error"}:
        raise ValueError("Unknown probe status")
    if not isinstance(reason, str) or (status == "ok") != (raw is not None):
        raise ValueError("Invalid probe result")
    metrics = None
    if raw is not None:
        metrics = Metrics(**raw)
        if any(
            value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0)
            for value in raw.values()
        ) or any(raw.get(name) is None for name in (
            "mean_batch_wait_ms", "first_batch_seconds", "restart_batch_seconds", "max_batch_bytes",
        )) or not metrics.samples_per_second or not metrics.steady_samples_per_second:
            raise ValueError("Invalid probe metrics")
    return status, reason, metrics


def _failure_status(exc: Exception) -> str:
    message = str(exc).lower()
    memory_errors = (
        "out of memory", "defaultcpuallocator", "not enough memory",
        "couldn't open shared memory", "unable to open shared memory",
        "unable to mmap", "no space left on device", "bus error",
        "paging file is too small", "cudahostalloc",
    )
    if (
        getattr(exc, "winerror", None) == 1455
        or getattr(exc, "errno", None) == errno.ENOMEM
        or any(fragment in message for fragment in memory_errors)
    ):
        return "oom"
    if message.startswith("dataloader worker") and "exited unexpectedly" in message:
        return "worker_failure"
    if getattr(exc, "errno", None) in {errno.EAGAIN, errno.EMFILE, errno.ENFILE} or "too many open files" in message:
        return "worker_failure"
    return "error"


def _tensor_bytes(batch: Any, torch: Any) -> int:
    seen = set()

    def count(value: Any) -> int:
        if isinstance(value, torch.Tensor):
            if value.layout != torch.strided:
                return value.numel() * value.element_size()
            storage = value.untyped_storage()
            key = (value.device, storage.data_ptr())
            if key in seen:
                return 0
            seen.add(key)
            return storage.nbytes()
        if isinstance(value, Mapping):
            return sum(map(count, value.values()))
        if isinstance(value, (list, tuple)):
            return sum(map(count, value))
        return 0

    return count(batch)


@dataclass
class Window:
    samples: int
    steps: int
    seconds: float
    wait: float
    waits: int
    first_batch: float
    max_batch_bytes: int


def _measure_window(
    loader: Any,
    workload: Workload,
    epoch_steps: int,
    options: TuneOptions,
    synchronize: Any,
    count_bytes: Any,
    non_blocking: bool,
) -> Window:
    start = time.perf_counter()
    iterator = iter(loader)
    try:
        batch = next(iterator)
    except StopIteration as exc:
        raise EmptyProbe("The probe loader produced no batches. Check dataset size and drop_last.") from exc
    first_batch = time.perf_counter() - start

    warmup = min(options.warmup_steps, epoch_steps - 1)
    peak_bytes = 0
    for index in range(warmup):
        if index:
            try:
                batch = next(iterator)
            except StopIteration as exc:
                raise ValueError("The probe dataset ended during warmup. Check steps_per_epoch.") from exc
        peak_bytes = max(peak_bytes, count_bytes(batch))
        workload.step(batch, non_blocking)
        del batch
    synchronize()
    started = time.perf_counter()
    samples = 0
    wait = waits = 0
    steps = min(options.measure_steps, epoch_steps - warmup)
    executed = 0
    for index in range(steps):
        before_fetch = time.perf_counter()
        if index or warmup:
            try:
                batch = next(iterator)
            except StopIteration:
                break
            wait += time.perf_counter() - before_fetch
            waits += 1
        peak_bytes = max(peak_bytes, count_bytes(batch))
        consumed = workload.step(batch, non_blocking)
        if type(consumed) is not int or consumed < 1:
            raise ValueError("Workload.step must return a positive Python int sample count")
        samples += consumed
        executed += 1
        del batch
    synchronize()
    elapsed = time.perf_counter() - started
    del iterator
    if not executed:
        raise ValueError("No batches remained after warmup. Check steps_per_epoch.")
    return Window(samples, executed, elapsed, wait, waits, first_batch, peak_bytes)


def _benchmark(
    torch: Any,
    factory: str,
    device_name: str,
    config: LoaderConfig,
    options: TuneOptions,
) -> Metrics:
    device = torch.device(device_name)
    synchronize = lambda: None
    gpu_floor = options.gpu_reserve_bytes
    gpu_min_free = None
    if device.type == "cuda":
        try:
            torch.cuda.set_device(device)
            memory = cuda_budget(
                torch.cuda, device, gpu_floor, options.budget.vram_fraction, options.budget.vram_limit_bytes,
            )
        except torch.cuda.OutOfMemoryError:
            raise
        except (OSError, RuntimeError) as exc:
            if _failure_status(exc) == "oom":
                raise
            raise ProbeDeviceUnavailable(f"CUDA initialization or memory telemetry unavailable for {device}") from exc
        if not memory.available:
            raise ProbeMemoryPressure(f"No CUDA allocation budget at probe start ({memory.free / MiB:.0f} MiB free)")
        if gpu_floor is None:
            gpu_floor = default_gpu_reserve(memory.total)
        gpu_floor = max(gpu_floor, memory.free - memory.available)
        try:
            memory.apply(torch.cuda, device)
        except (OSError, RuntimeError) as exc:
            raise ProbeDeviceUnavailable(f"CUDA allocator limit unavailable for {device}") from exc
        torch.cuda.reset_peak_memory_stats(device)
        synchronize = lambda: torch.cuda.synchronize(device)
        gpu_min_free = memory.free

    module_name, _, function_name = factory.partition(":")
    make_workload = getattr(importlib.import_module(module_name), function_name)
    # Keep Python and PyTorch initialization comparable between candidates.
    random.seed(0)
    torch.manual_seed(0)
    if device.type == "cuda":
        torch.cuda.manual_seed(0)
    workload = make_workload(device)
    if not isinstance(workload, Workload):
        raise TypeError("The factory must return an efficientloader.Workload")
    loader = config.build(workload.dataset, **workload.loader_kwargs)
    epoch_steps = workload.steps_per_epoch if workload.steps_per_epoch is not None else len(loader)
    if not isinstance(epoch_steps, int) or epoch_steps < 1:
        raise EmptyProbe("Require at least one batch per epoch. Check drop_last and steps_per_epoch.")

    count_bytes = workload.batch_bytes or (lambda batch: _tensor_bytes(batch, torch))
    windows = []
    for _ in range(2):
        windows.append(_measure_window(
            loader, workload, epoch_steps, options, synchronize, count_bytes,
            config.pin_memory and device.type == "cuda",
        ))
        if gpu_min_free is not None:
            free, _ = torch.cuda.mem_get_info(device)
            gpu_min_free = min(gpu_min_free, free)
            if free <= gpu_floor:
                raise ProbeMemoryPressure(f"GPU memory fell to {free / MiB:.0f} MiB free")
    del loader

    sample_count = sum(window.samples for window in windows)
    step_count = sum(window.steps for window in windows)
    measured_seconds = sum(window.seconds for window in windows)
    wait_seconds = sum(window.wait for window in windows)
    wait_count = sum(window.waits for window in windows)
    batch_wait = wait_seconds / max(1, wait_count)
    # Score a typical epoch, amortizing the observed restart over the real epoch length.
    assumed_epoch_seconds = measured_seconds / step_count * epoch_steps
    startup_cost = max(0.0, windows[1].first_batch - batch_wait)
    return Metrics(
        samples_per_second=(sample_count / step_count * epoch_steps) / (assumed_epoch_seconds + startup_cost),
        steady_samples_per_second=sample_count / measured_seconds,
        mean_batch_wait_ms=batch_wait * 1000,
        first_batch_seconds=windows[0].first_batch,
        restart_batch_seconds=windows[1].first_batch,
        max_batch_bytes=max(window.max_batch_bytes for window in windows),
        gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if gpu_min_free is not None else None,
        gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if gpu_min_free is not None else None,
        gpu_min_free_bytes=gpu_min_free,
    )


def _probe_entry(
    sender: Connection, factory: str, device: str, config: LoaderConfig, options: TuneOptions,
) -> None:
    with sender:
        try:
            import torch
        except (ImportError, OSError) as exc:
            _send_result(sender, _failure_status(exc), f"PyTorch import failed ({type(exc).__name__})")
            return
        try:
            metrics = _benchmark(torch, factory, device, config, options)
        except ProbeMemoryPressure as exc:
            _send_result(sender, "pressure", str(exc))
        except EmptyProbe as exc:
            _send_result(sender, "skipped", str(exc))
        except ProbeDeviceUnavailable as exc:
            _send_result(sender, "device_unavailable", str(exc))
        except (torch.cuda.OutOfMemoryError, MemoryError):
            _send_result(sender, "oom", "The trial ran out of memory")
        except (RuntimeError, OSError) as exc:
            status = _failure_status(exc)
            _send_result(sender, status, f"Workload raised {type(exc).__name__}; reproduce the step locally to see details")
        except Exception as exc:
            _send_result(sender, "error", f"Workload raised {type(exc).__name__}; reproduce the step locally to see details")
        else:
            _send_result(sender, "ok", metrics=metrics)


def _children(parent: psutil.Process | None) -> list[psutil.Process]:
    try:
        return parent.children(recursive=True) if parent is not None and parent.is_running() else []
    except psutil.Error:
        return []


def _stop_trial(process: Any, parent: psutil.Process | None, known_children: set[psutil.Process]) -> None:
    known_children.update(_children(parent))
    if process.is_alive():
        process.kill()
    for child in known_children:
        with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            child.kill()
    process.join(timeout=5)
    psutil.wait_procs(known_children, timeout=2)
    if process.is_alive():
        raise RuntimeError("Could not stop a tuning subprocess")


def run_trial(
    factory: str, device: str, config: LoaderConfig, options: TuneOptions,
    host: HostMonitor, host_reserve: int, *, host_budget: int | None = None,
) -> Trial:
    initial = host.sample()
    floor = host_floor(initial.available, host_reserve, host_budget)
    reason = pressure_reason(initial, floor, workers=config.num_workers)
    if reason:
        return Trial(config, "skipped", reason)
    host_min = initial.available
    shared_min = initial.shared_free if config.num_workers else None

    ctx = mp.get_context("spawn")
    receiver, sender = ctx.Pipe(duplex=False)
    process = ctx.Process(target=_probe_entry, args=(sender, factory, device, config, options))
    known_children: set[psutil.Process] = set()
    started = time.monotonic()
    child_check = started
    completed = False
    metrics = None
    parent = None
    try:
        try:
            process.start()
        except OSError as exc:
            status = "oom" if _failure_status(exc) == "oom" else "worker_failure"
            return Trial(config, status, f"Could not start a probe ({type(exc).__name__})")
        if process.is_alive():
            with suppress(psutil.Error):
                parent = psutil.Process(process.pid)
        sender.close()
        while True:
            snapshot = host.sample()
            host_min = min(host_min, snapshot.available)
            if shared_min is not None and snapshot.shared_free is not None:
                shared_min = min(shared_min, snapshot.shared_free)
            reason = pressure_reason(snapshot, floor, workers=config.num_workers)
            if reason:
                status = "pressure"
                break
            now = time.monotonic()
            if now >= child_check:
                known_children.update(_children(parent))
                child_check = now + 0.5
            if now - started > options.probe_timeout_seconds:
                status, reason = "timeout", "Probe exceeded its time budget"
                break
            if receiver.poll(0.05):
                try:
                    status, reason, metrics = _read_result(receiver)
                except EOFError:
                    status, reason = "crash", "Probe process exited without reporting a result"
                except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
                    status, reason = "error", "Probe returned an invalid or oversized result"
                else:
                    process.join(timeout=min(5, options.probe_timeout_seconds))
                    completed = process.exitcode == 0
                    if not completed:
                        status, reason, metrics = "crash", "Probe did not exit cleanly", None
                break
    finally:
        receiver.close()
        sender.close()
        if process.pid is not None and (not completed or known_children):
            _stop_trial(process, parent, known_children)
        process.close()
    return Trial(
        config, status, reason, metrics, host_min,
        max(0, initial.available - host_min), shared_min,
    )
