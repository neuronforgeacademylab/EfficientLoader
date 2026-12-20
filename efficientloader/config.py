from dataclasses import dataclass, field
from typing import Any, Callable

MiB = 1024**2
GiB = 1024**3


@dataclass(frozen=True)
class ResourceBudget:
    """Fractions of usable RAM and VRAM after reserves, and of visible CPU capacity."""

    ram_fraction: float = 1.0
    vram_fraction: float = 1.0
    cpu_fraction: float = 1.0
    ram_limit_bytes: int | None = None
    vram_limit_bytes: int | None = None
    local_ranks: int | None = None

    def __post_init__(self) -> None:
        for name in ("ram_fraction", "vram_fraction", "cpu_fraction"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} must be greater than 0 and at most 1")
        for name in ("ram_limit_bytes", "vram_limit_bytes", "local_ranks"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class GpuBatchProfile:
    """Estimated additional VRAM relative to the loader's device snapshot."""

    bytes_per_sample: int
    additional_fixed_bytes: int = 0

    def __post_init__(self) -> None:
        if self.bytes_per_sample <= 0 or self.additional_fixed_bytes < 0:
            raise ValueError("Use positive bytes_per_sample and nonnegative additional_fixed_bytes")

    def batch_limit(self, available_bytes: int) -> int:
        return max(0, available_bytes - self.additional_fixed_bytes) // self.bytes_per_sample


@dataclass(frozen=True)
class LoaderConfig:
    batch_size: int
    num_workers: int = 0
    prefetch_factor: int | None = None
    pin_memory: bool = False
    persistent_workers: bool = False

    def __post_init__(self) -> None:
        if self.batch_size < 1 or self.num_workers < 0:
            raise ValueError("batch_size must be positive and num_workers must be nonnegative")
        if self.num_workers == 0 and (self.prefetch_factor is not None or self.persistent_workers):
            raise ValueError("prefetch_factor and persistent_workers require worker processes")
        if self.num_workers > 0 and (self.prefetch_factor is None or self.prefetch_factor < 1):
            raise ValueError("worker processes require a positive prefetch_factor")

    @property
    def prefetch_batches(self) -> int:
        return self.num_workers * (self.prefetch_factor or 0)

    def build(self, dataset: Any, **kwargs: Any) -> Any:
        from torch.utils.data import DataLoader

        # Match the process start method used by the tuning probes on all platforms.
        conflicts = {
            "batch_size", "num_workers", "prefetch_factor", "pin_memory",
            "persistent_workers", "multiprocessing_context", "batch_sampler",
        }.intersection(kwargs)
        if conflicts:
            raise ValueError(f"These loader arguments are managed by the tuner: {sorted(conflicts)}")
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            prefetch_factor=self.prefetch_factor,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
            multiprocessing_context="spawn" if self.num_workers else None,
            **kwargs,
        )


@dataclass
class Workload:
    """A disposable dataset and real training step; step returns samples processed."""

    dataset: Any
    step: Callable[[Any, bool], int]
    loader_kwargs: dict[str, Any] = field(default_factory=dict)
    steps_per_epoch: int | None = None
    batch_bytes: Callable[[Any], int] | None = None


@dataclass(frozen=True)
class TuneOptions:
    max_batch_size: int = 512
    min_batch_size: int = 1
    max_workers: int | None = None
    host_reserve_bytes: int | None = None
    gpu_reserve_bytes: int | None = None
    warmup_steps: int = 3
    measure_steps: int = 12
    probe_timeout_seconds: float = 120.0
    budget: ResourceBudget = field(default_factory=ResourceBudget)

    def __post_init__(self) -> None:
        if not 1 <= self.min_batch_size <= self.max_batch_size:
            raise ValueError("Require 1 <= min_batch_size <= max_batch_size")
        if self.max_workers is not None and self.max_workers < 0:
            raise ValueError("max_workers must be nonnegative")
        if any(value is not None and value < 0 for value in (
            self.host_reserve_bytes, self.gpu_reserve_bytes
        )):
            raise ValueError("Memory reserves must be nonnegative")
        if self.warmup_steps < 1 or self.measure_steps < 1 or self.probe_timeout_seconds <= 0:
            raise ValueError("Warmup, measurement and timeout settings must be positive")


@dataclass(frozen=True)
class Metrics:
    samples_per_second: float
    steady_samples_per_second: float
    mean_batch_wait_ms: float
    first_batch_seconds: float
    restart_batch_seconds: float
    max_batch_bytes: int
    gpu_peak_allocated_bytes: int | None = None
    gpu_peak_reserved_bytes: int | None = None
    gpu_min_free_bytes: int | None = None


@dataclass(frozen=True)
class Trial:
    config: LoaderConfig
    status: str
    reason: str = ""
    metrics: Metrics | None = None
    host_min_available_bytes: int | None = None
    host_peak_pressure_bytes: int | None = None
    shm_min_free_bytes: int | None = None


@dataclass(frozen=True)
class TuningResult:
    device: str
    config: LoaderConfig
    trials: tuple[Trial, ...]
    host_reserve_bytes: int
    gpu_reserve_bytes: int | None
    budget: ResourceBudget = field(default_factory=ResourceBudget)
    host_budget_bytes: int | None = None

    @property
    def largest_measured_batch(self) -> int:
        return max(trial.config.batch_size for trial in self.trials if trial.status == "ok")


class TuningError(RuntimeError):
    def __init__(self, message: str, trials: tuple[Trial, ...] = ()):
        super().__init__(message)
        self.trials = trials
