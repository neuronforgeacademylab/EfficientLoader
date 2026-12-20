import sys
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from .config import LoaderConfig, MiB, Trial, TuneOptions, TuningError, TuningResult
from .probe import run_trial
from .resources import (
    HostMemory, HostMonitor, cpu_capacity, cuda_budget, default_gpu_reserve, default_host_reserve,
    host_allowance, host_floor, in_distributed_job, local_rank_count, pressure_reason, worker_limit,
)


class MemoryPressureError(RuntimeError):
    """A resource fell below its configured reserve."""


class MemoryGuard:
    """Check headroom at a training boundary where the caller can stop safely."""

    def __init__(self, result: TuningResult) -> None:
        self.result = result
        self.host = HostMonitor()
        self.host_floor = host_floor(self.host.sample().available, result.host_reserve_bytes, result.host_budget_bytes)
        self.gpu_floor = None

    def limit_cuda_allocator(self) -> None:
        """Apply the probe's allocator budget to this process before model allocation."""
        if not self.result.device.startswith("cuda"):
            return
        import torch

        device = self.result.device
        memory = cuda_budget(
            torch.cuda, device, self.result.gpu_reserve_bytes,
            self.result.budget.vram_fraction, self.result.budget.vram_limit_bytes,
        )
        if not memory.available:
            raise MemoryPressureError(f"No CUDA allocation budget at training start ({memory.free / MiB:.0f} MiB free)")
        memory.apply(torch.cuda, device)
        self.gpu_floor = memory.free - memory.available

    def check(self, *, config: LoaderConfig | None = None) -> None:
        config = config or self.result.config
        reason = pressure_reason(
            self.host.sample(), self.host_floor,
            workers=config.num_workers,
        )
        if reason:
            raise MemoryPressureError(reason)
        if self.result.device.startswith("cuda"):
            import torch

            free, total = torch.cuda.mem_get_info(self.result.device)
            reserve = self.result.gpu_reserve_bytes
            if reserve is None:
                reserve = default_gpu_reserve(total)
            if self.gpu_floor is not None:
                reserve = max(reserve, self.gpu_floor)
            if free <= reserve:
                raise MemoryPressureError(f"GPU memory fell to {free / MiB:.0f} MiB free")


def _device_name(request: str) -> str:
    import torch

    if request == "auto":
        try:
            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except (RuntimeError, OSError):
            return "cpu"
    device = torch.device(request)
    if device.type == "cpu":
        return "cpu"
    if device.type != "cuda":
        raise ValueError("Use auto, cpu or a single CUDA device")
    index = 0 if device.index is None else device.index
    if index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {index} is unavailable")
    return f"cuda:{index}"


def _doubling(start: int, stop: int) -> list[int]:
    candidates = []
    while start < stop:
        candidates.append(start)
        start *= 2
    return [*candidates, stop]


def _queue_gate(
    config: LoaderConfig, batch_bytes: int, host: HostMemory, host_reserve: int,
    baseline_cost: int, worker_cost: int,
) -> str:
    if config.num_workers and host.shared_unavailable:
        return "/dev/shm is unavailable or inaccessible"
    if config.num_workers and host.memory_usage_unknown:
        return "Cgroup usage is unreadable; a serial loader avoids adding worker memory"
    if config.num_workers and host.process_slots is not None and config.num_workers >= host.process_slots:
        return "Insufficient cgroup process slots for workers and their supervisor"
    if not batch_bytes and config.num_workers:
        return "Cannot estimate batch payload. Supply Workload.batch_bytes for custom batch types."
    slots = config.prefetch_batches
    # One active and one transient batch, plus a conservative duplicate allowance for pinning.
    copies = (slots + 2) * (2 if config.pin_memory else 1)
    host_estimate = baseline_cost + worker_cost * config.num_workers + copies * batch_bytes
    if host_estimate > host.available - host_reserve:
        return f"Estimated host demand {host_estimate / MiB:.0f} MiB exceeds the current budget"
    if slots and host.shared_free is not None:
        shared_estimate = (slots + 2) * batch_bytes
        if shared_estimate > host.shared_free - host.shared_reserve:
            return f"Estimated shared-memory demand {shared_estimate / MiB:.0f} MiB exceeds /dev/shm budget"
    return ""


def _best(candidates: list[Trial], *, steady: bool = False) -> Trial:
    def rate(trial: Trial) -> float:
        return trial.metrics.steady_samples_per_second if steady else trial.metrics.samples_per_second

    best_rate = max(map(rate, candidates))
    near_best = [trial for trial in candidates if rate(trial) >= best_rate * 0.98]
    return min(near_best, key=lambda trial: (
        trial.config.prefetch_batches, trial.config.num_workers, trial.config.pin_memory,
        trial.config.persistent_workers, -rate(trial),
    ))


class AdaptiveLoader:
    """Switch to a lower-memory measured configuration between complete epochs."""

    def __init__(self, result: TuningResult, dataset: Any, **loader_kwargs: Any) -> None:
        self.config = result.config
        self._result = result
        self._dataset = dataset
        self._loader_kwargs = loader_kwargs
        self._loader = None
        self._host = HostMonitor()
        self._host_floor = host_floor(
            self._host.sample().available, result.host_reserve_bytes, result.host_budget_bytes,
        )

    def __iter__(self):
        reserve = self._host_floor
        host = self._host.sample()
        reason = pressure_reason(host, reserve, workers=self.config.num_workers)
        if self._loader is not None and not reason:
            return iter(self._loader)
        if reason:
            # A fully consumed epoch has no outstanding references owned by this wrapper.
            self._loader = None
            host = self._host.sample()
        if pressure_reason(host, reserve, workers=0):
            raise MemoryPressureError("Insufficient host RAM to start the next epoch")

        eligible = []
        for trial in self._result.trials:
            config = trial.config
            if (
                trial.status != "ok" or config.batch_size != self.config.batch_size
                or config.num_workers > self.config.num_workers
                or config.prefetch_batches > self.config.prefetch_batches
                or config.pin_memory > self.config.pin_memory
            ):
                continue
            if reason and config == self.config:
                continue
            if (trial.host_peak_pressure_bytes or 0) > host.available - reserve:
                continue
            if config.num_workers:
                if host.shared_unavailable or host.memory_usage_unknown or (
                    host.process_slots is not None and config.num_workers >= host.process_slots
                ):
                    continue
                if host.shared_free is not None:
                    queued = (config.prefetch_batches + 2) * trial.metrics.max_batch_bytes
                    if queued > host.shared_free - host.shared_reserve:
                        continue
            eligible.append(trial)
        if not eligible:
            raise MemoryPressureError("No measured loader with the current batch size fits available memory")

        self.config = _best(eligible).config
        self._loader = self.config.build(self._dataset, **self._loader_kwargs)
        return iter(self._loader)


def tune(
    factory: str, *, device: str = "auto", options: TuneOptions | None = None,
    progress: Callable[[Trial], None] | None = None, report: Callable[[str], None] | None = None,
) -> TuningResult:
    """Benchmark an importable module:function factory before constructing the training model."""
    module, separator, function = factory.partition(":")
    if not separator or not module or module == "__main__" or not function.isidentifier():
        raise ValueError("Use an importable factory path such as my_workload:make_workload")
    options = options or TuneOptions()
    main_path = getattr(sys.modules["__main__"], "__file__", "")
    if not main_path or main_path.startswith("<"):
        raise TuningError("Run tune() from a Python script under a main guard; AutoDataLoader supports interactive use")
    import torch

    if in_distributed_job() or local_rank_count(options.budget) > 1 or (
        torch.distributed.is_available() and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
    ):
        raise TuningError("Run single-device tune() before launching distributed ranks, then use a common batch size")
    requested_device = device
    device = _device_name(device)
    requires_cuda_budget = options.budget.vram_fraction < 1 or options.budget.vram_limit_bytes is not None
    if device == "cpu" and requires_cuda_budget:
        raise TuningError("A VRAM budget requires a visible CUDA device")
    host = HostMonitor()
    initial = host.sample()
    host_reserve = options.host_reserve_bytes
    if host_reserve is None:
        host_reserve = default_host_reserve(initial.total)
    host_budget = (
        host_allowance(initial.available, host_reserve, options.budget)
        if options.budget.ram_fraction < 1 or options.budget.ram_limit_bytes is not None else None
    )
    if initial.available <= host_reserve or host_budget == 0:
        raise TuningError("No host RAM remains inside the tuning budget after the reserve")
    max_workers = worker_limit(cpu_capacity(), options.budget)
    if options.max_workers is not None:
        max_workers = min(max_workers, options.max_workers)
    trials: dict[LoaderConfig, Trial] = {}

    def evaluate(
        config: LoaderConfig, baseline: Trial | None = None, worker_cost: int = 256 * MiB,
    ) -> Trial:
        if config in trials:
            return trials[config]
        gate = ""
        if baseline is not None:
            snapshot = host.sample()
            gate = _queue_gate(
                config, baseline.metrics.max_batch_bytes, snapshot,
                host_floor(snapshot.available, host_reserve, host_budget),
                baseline.host_peak_pressure_bytes or 0, worker_cost,
            )
        if gate:
            trial = Trial(config, "skipped", gate)
        else:
            trial = run_trial(factory, device, config, options, host, host_reserve, host_budget=host_budget)
        trials[config] = trial
        if progress is not None:
            progress(trial)
        if trial.status == "error":
            raise TuningError(trial.reason, tuple(trials.values()))
        return trial

    # Establish feasible batch sizes with the lowest-memory loader first.
    batch_start = max(options.min_batch_size, min(16, options.max_batch_size))
    baselines = []
    rejected_size = None
    for size in _doubling(batch_start, options.max_batch_size):
        trial = evaluate(LoaderConfig(size))
        if trial.status == "device_unavailable" and not baselines:
            if requested_device == "auto" and not requires_cuda_budget:
                if report is not None:
                    report(f"EfficientLoader CUDA probe unavailable ({trial.reason}). Trying CPU.")
                fallback = tune(factory, device="cpu", options=options, progress=progress, report=report)
                return replace(fallback, trials=(*trials.values(), *fallback.trials))
            raise TuningError(trial.reason, tuple(trials.values()))
        if trial.status != "ok":
            rejected_size = size if trial.status in {"oom", "pressure", "skipped"} else None
            break
        baselines.append(trial)
    while not baselines and batch_start > options.min_batch_size:
        batch_start = max(options.min_batch_size, batch_start // 2)
        trial = evaluate(LoaderConfig(batch_start))
        if trial.status == "ok":
            baselines.append(trial)
        elif trial.status in {"oom", "pressure", "skipped"}:
            rejected_size = batch_start
    if not baselines:
        raise TuningError("No baseline fit the workload and memory budgets", tuple(trials.values()))
    if rejected_size is not None:
        for _ in range(2):
            largest_fit = baselines[-1].config.batch_size
            if rejected_size - largest_fit <= 1:
                break
            size = (largest_fit + rejected_size) // 2
            trial = evaluate(LoaderConfig(size))
            if trial.status == "ok":
                baselines.append(trial)
            elif trial.status in {"oom", "pressure", "skipped"}:
                rejected_size = size
            else:
                break

    shortlisted = [_best(baselines)]
    if baselines[-1] != shortlisted[0]:
        shortlisted.append(baselines[-1])

    for baseline in shortlisted:
        batch_size = baseline.config.batch_size
        worker_cost = 256 * MiB
        parallel_trials = []
        if max_workers:
            for workers in _doubling(1, max_workers):
                trial = evaluate(LoaderConfig(batch_size, workers, 1), baseline, worker_cost)
                if trial.status != "ok":
                    break
                parallel_trials.append(trial)
                if workers == 1:
                    marginal = (trial.host_peak_pressure_bytes or 0) - (baseline.host_peak_pressure_bytes or 0)
                    worker_cost = max(worker_cost, marginal)

        if device.startswith("cuda"):
            evaluate(replace(baseline.config, pin_memory=True), baseline)
        if not parallel_trials:
            continue

        worker_base = _best(parallel_trials, steady=True)
        variants = [worker_base, _best(parallel_trials)]
        persistent = evaluate(replace(worker_base.config, persistent_workers=True), baseline, worker_cost)
        if persistent.status == "ok":
            variants.append(persistent)
        if device.startswith("cuda"):
            trial = evaluate(replace(_best(variants).config, pin_memory=True), baseline, worker_cost)
            if trial.status == "ok":
                variants.append(trial)
        prefetch_base = _best(variants).config
        for depth in (2, 4):
            trial = evaluate(replace(prefetch_base, prefetch_factor=depth), baseline, worker_cost)
            if trial.status != "ok":
                break
            variants.append(trial)
    successful = [trial for trial in trials.values() if trial.status == "ok"]
    result = TuningResult(
        device, _best(successful).config, tuple(trials.values()), host_reserve,
        options.gpu_reserve_bytes if device.startswith("cuda") else None, options.budget, host_budget,
    )
    if report is not None:
        selected = result.config
        report(
            f"EfficientLoader requested up to batch {options.max_batch_size}; "
            f"largest measured batch {result.largest_measured_batch}. "
            f"Using batch {selected.batch_size} on {device}, workers {selected.num_workers}, "
            f"prefetch {selected.prefetch_factor}, pin_memory {selected.pin_memory}, "
            f"persistent_workers {selected.persistent_workers}."
        )
    return result
