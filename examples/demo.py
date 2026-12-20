import argparse
import json
import multiprocessing
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import Dataset

from efficientloader import AdaptiveLoader, MemoryGuard, ResourceBudget, Trial, TuneOptions, TuningError, Workload, tune


class SyntheticDataset(Dataset):
    def __len__(self) -> int:
        return 2048

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        rng = torch.Generator().manual_seed(index)
        return torch.randn(1024, generator=rng), index % 10


def make_workload(device: torch.device) -> Workload:
    if device.type == "cpu":
        torch.set_num_threads(2)
    model = nn.Sequential(nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, 10)).to(device)
    optimizer = torch.optim.AdamW(model.parameters())
    loss_function = nn.CrossEntropyLoss()

    def step(batch, non_blocking: bool) -> int:
        inputs, targets = batch
        inputs = inputs.to(device, non_blocking=non_blocking)
        targets = targets.to(device, non_blocking=non_blocking)
        optimizer.zero_grad(set_to_none=True)
        loss_function(model(inputs), targets).backward()
        optimizer.step()
        return len(targets)

    return Workload(
        SyntheticDataset(), step,
        {"shuffle": True, "generator": torch.Generator().manual_seed(42)},
    )


def print_trial(trial: Trial) -> None:
    config = trial.config
    description = (
        f"batch={config.batch_size} workers={config.num_workers} "
        f"prefetch={config.prefetch_factor} pin={config.pin_memory} "
        f"persistent={config.persistent_workers}"
    )
    if trial.metrics is None:
        print(f"{description}  {trial.status}  {trial.reason}", flush=True)
        return
    metrics = trial.metrics
    print(
        f"{description}  {metrics.samples_per_second:,.0f} samples/s  "
        f"{metrics.mean_batch_wait_ms:.1f} ms batch wait  "
        f"{trial.host_min_available_bytes / 1024**3:.2f} GiB min host headroom",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune and optionally train a small PyTorch model")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-batch-size", type=int, default=64)
    parser.add_argument("--min-batch-size", type=int, default=1)
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--ram-fraction", type=float, default=1.0)
    parser.add_argument("--vram-fraction", type=float, default=1.0)
    parser.add_argument("--cpu-fraction", type=float, default=1.0)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--measure-steps", type=int, default=12)
    parser.add_argument("--probe-timeout", type=float, default=120)
    parser.add_argument("--train-epochs", type=int, default=0)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    try:
        budget = ResourceBudget(args.ram_fraction, args.vram_fraction, args.cpu_fraction)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        result = tune(
            "examples.demo:make_workload",
            device=args.device,
            options=TuneOptions(
                max_batch_size=args.max_batch_size, min_batch_size=args.min_batch_size,
                max_workers=args.max_workers, warmup_steps=args.warmup_steps,
                measure_steps=args.measure_steps, probe_timeout_seconds=args.probe_timeout, budget=budget,
            ),
            progress=print_trial,
            report=print,
        )
    except TuningError as exc:
        parser.exit(1, f"{exc}\n")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(asdict(result), indent=2) + "\n", encoding="utf-8")

    if args.train_epochs:
        guard = MemoryGuard(result)
        guard.limit_cuda_allocator()
        workload = make_workload(torch.device(result.device))
        loader = AdaptiveLoader(result, workload.dataset, **workload.loader_kwargs)
        for epoch in range(args.train_epochs):
            samples = 0
            for step_index, batch in enumerate(loader):
                samples += workload.step(batch, loader.config.pin_memory)
                if step_index % 32 == 0:
                    guard.check(config=loader.config)
            if result.device.startswith("cuda"):
                torch.cuda.synchronize(result.device)
            print(f"Epoch {epoch + 1}: processed {samples} samples", flush=True)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
