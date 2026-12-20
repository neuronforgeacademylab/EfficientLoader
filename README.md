# EfficientLoader

Use host-memory-aware PyTorch DataLoader defaults in an existing training loop. For model-aware batch sizing and throughput benchmarks, EfficientLoader also includes an explicit tuner for one CUDA GPU or CPU.

EfficientLoader is distributed under the [MIT License](LICENSE).

## Quick start

Install EfficientLoader from [PyPI](https://pypi.org/project/efficientloader/).

~~~sh
pip install efficientloader==0.4.0
~~~

EfficientLoader requires Python 3.10 or newer and PyTorch 2.13 or newer. For GPU training, install the PyTorch build for your accelerator first. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

Replace the `DataLoader` import and the line that creates `train_loader`. Your existing loop can iterate over `train_loader` as usual.

~~~python
from efficientloader import AutoDataLoader

train_loader = AutoDataLoader(train_dataset, batch_size=512, shuffle=True)
~~~

`AutoDataLoader` returns an ordinary PyTorch DataLoader and passes through options such as `shuffle`, `sampler`, `collate_fn`, `drop_last`, and `generator`. Before training, it prints the requested size, the estimated batch ceiling, the size it will use, and the loader settings. Inspect the result via `train_loader.batch_size`, `train_loader.num_workers`, and `train_loader.prefetch_factor`.

- Omit hard-coded worker and prefetch settings to use automatic defaults. The loader estimates the collated payload and serial loading time from up to four samples on supported datasets. It checks RAM, CPU capacity and Linux shared memory where visible, and leaves headroom for the training loop. It considers pinning for CUDA worker queues with sufficient host headroom.
- Use `max_workers` to cap automatically chosen workers. The default cap is four. Use `batch_bytes` to provide the estimated size of a full collated batch in bytes and skip sampling. Iterable datasets default to serial loading so worker sharding stays under the caller's control. A custom sampler or batch sampler also skips automatic sampling.
- Explicit values such as `num_workers=2` or `pin_memory=False` override the corresponding defaults. When automatic worker selection falls back to serial loading, worker-only options are disabled. On platforms that spawn workers, keep your training entry point under `if __name__ == "__main__":` when using multiprocessing.
- The quick start estimates host-side loading costs at construction time. CUDA training memory depends on your model, inputs, and optimizer. Use [the model-aware tuner](#benchmark-your-training-step) to measure GPU peaks, compare end-to-end throughput, or search for a different microbatch size.

## Fixed-batch CUDA benchmark

This synthetic benchmark used batch size 512 on Windows 11 with an RTX 4060 Laptop GPU (8 GiB VRAM), 20 logical CPUs, and PyTorch 2.11.0 with CUDA 12.8. Completed configurations were measured over three fresh-process runs.

The guarded run with 16 workers and `prefetch_factor=4` failed during worker startup at 6.64 GiB of peak job commit, before its first training batch. The tuner kept batch size 512 and chose a serial loader with pinning off. It completed all three runs with medians of 2.75 GiB peak job commit, 320 MiB peak PyTorch reserved VRAM, and 5,186 samples/s.

![Host headroom, job commit, and device VRAM over time for the guarded stress run and the tuner pick](benchmarks/results/batch512-windows/memory-pressure.png)

In a separate matched test, removing the 35 ms synthetic collate delay increased throughput from 5,219 to 8,918 samples/s and cut wall time for 24 training batches from 2.35 to 1.38 seconds. Peak PyTorch reserved VRAM stayed at 320 MiB.

![Throughput, host commit, VRAM, batch wait, and CUDA timing across completed configurations](benchmarks/results/batch512-windows/loader-performance.png)

The share of measured CUDA stream time spent between batches fell from 68.5% to 50.3% when the delay was removed. The timeline shows activity on the training stream.

![CUDA stream timeline showing the time between batches with and without the synthetic input delay](benchmarks/results/batch512-windows/gpu-stream-timeline.png)

[Results, raw data, and SVG figures](benchmarks/results/batch512-windows/README.md) · [Reproduce the benchmark](benchmarks/README.md)

## Very large batches and resource percentages

~~~python
from efficientloader import AutoDataLoader, ResourceBudget

train_loader = AutoDataLoader(
    train_dataset,
    batch_size=8192,
    shuffle=True,
    budget=ResourceBudget(ram_fraction=0.60, cpu_fraction=0.50),
)
~~~

If the estimate says the requested batch exceeds the ceiling, the default `batch_policy="shrink"` uses the largest estimated size at or below the request. It never increases the requested size. If even one sample exceeds the estimate, it raises a memory-pressure error. Use `batch_policy="error"` when the exact batch size is required, or `batch_policy="keep"` to keep it and display the difference. A changed microbatch size changes optimizer-step and effective-batch semantics, so adjust gradient accumulation or schedules when needed. Set `report=None` for quiet output or pass `report=logger.info`.

For a sized dataset using the default sampler, the ceiling includes the number of available samples. An oversized request with incomplete batches dropped shrinks to produce a full batch. With incomplete batches allowed, a request can stay larger than the dataset if all available samples fit.

| Setting | How it is applied |
| --- | --- |
| `ram_fraction=0.60` | Budgets 60% of available host memory after subtracting the reserve. Available memory reflects physical RAM, Windows commit headroom and visible cgroup limits where applicable. |
| `cpu_fraction=0.50` | Budgets 50% of visible logical CPU slots and leaves one slot for the trainer. On 20 visible CPUs this allows up to 9 workers, subject to `max_workers` and the memory estimate. This is a worker-count budget. |
| `vram_fraction=0.75` | Budgets 75% of currently free CUDA VRAM after the device reserve. With 12 GiB free and a 2 GiB reserve, the allowance is 7.5 GiB. Already occupied memory stays outside the calculation. |

The RAM allowance is used in the sizing and prefetch estimates. Full tuning also monitors host headroom and can stop a probe. A quick-start loader has no operating-system memory cap or live worker controller. For variable-size examples, pass a conservative `batch_bytes` for the requested batch. For custom batches that cannot be sampled, the quick start reports an unmeasured ceiling. Supply a payload estimate to apply a fractional RAM budget to such batches.

### CUDA sizing and allocator budget

To estimate a CUDA batch ceiling in the existing loop, supply a measured profile. In this example, the workload needs an estimated 20 MiB of additional VRAM per sample plus 512 MiB of fixed allocations that are not yet present at loader construction.

~~~python
from efficientloader import AutoDataLoader, GpuBatchProfile, ResourceBudget

train_loader = AutoDataLoader(
    train_dataset,
    batch_size=8192,
    device="cuda:0",
    budget=ResourceBudget(ram_fraction=0.60, vram_fraction=0.75, cpu_fraction=0.50),
    gpu_profile=GpuBatchProfile(
        bytes_per_sample=20 * 1024**2,
        additional_fixed_bytes=512 * 1024**2,
    ),
)
~~~

Use representative training measurements for the profile, including activations, optimizer initialization, and large input shapes. The GPU estimate assumes per-sample demand scales approximately linearly. Without a profile the quick start can estimate host capacity only. Use the full tuner when you need to discover the GPU ceiling with real training steps.

Set `enforce_cuda_budget=True` to explicitly cap the current process's PyTorch CUDA caching allocator on the selected device. This also works without a profile, in which case the GPU batch ceiling is unmeasured. The cap applies to future allocator reservations and preserves tighter existing limits. External CUDA allocations can still consume memory. [PyTorch CUDA allocator limit](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.set_per_process_memory_fraction.html)

## Run the benchmark example

Install PyTorch for your machine using the [PyTorch installation guide](https://pytorch.org/get-started/locally/), then run from the repository root. The example uses synthetic data and writes a report for every attempted configuration.

~~~powershell
python -m pip install -e .
python -m examples.demo --device auto --max-batch-size 64 --max-workers 2 --train-epochs 2 --report reports/demo.json
~~~

## Benchmark your training step

Create an importable factory such as `my_workload.make_workload`. It receives a `torch.device` and returns a `Workload` containing a fresh dataset, a step function, and ordinary loader arguments. The step accepts `(batch, non_blocking)`, performs the device transfer, forward pass, backward pass and optimizer step, then returns the number of samples processed. Use your actual model, optimizer, precision, collation and representative input shapes. See [the example factory](examples/demo.py).

~~~python
import torch

from efficientloader import AdaptiveLoader, MemoryGuard, ResourceBudget, TuneOptions, tune
from my_workload import make_workload


def main():
    result = tune(
        "my_workload:make_workload",
        device="cuda:0",
        options=TuneOptions(max_batch_size=512, max_workers=16, budget=ResourceBudget(vram_fraction=0.75)),
        report=print,
    )
    print(result.config)

    guard = MemoryGuard(result)
    guard.limit_cuda_allocator()  # Optional process-wide CUDA allocator budget.
    workload = make_workload(torch.device(result.device))
    loader = AdaptiveLoader(result, workload.dataset, **workload.loader_kwargs)

    for epoch in range(5):
        for step_index, batch in enumerate(loader):
            workload.step(batch, loader.config.pin_memory)
            if step_index % 32 == 0:
                guard.check(config=loader.config)


if __name__ == "__main__":
    main()
~~~

- Start tuning before allocating the training model. Each probe uses fresh model and optimizer state in a spawned subprocess. Keep the factory, dataset class, collate function and worker initializer importable at module scope. Keep checkpoints and other production side effects out of the probe factory and step.
- The selected batch size is the **microbatch size**. Give `min_batch_size` and `max_batch_size` the same value when training requires a fixed size. When using gradient accumulation, validate the effective batch size, loss normalization and optimizer schedule separately.
- `result.config.build(dataset, **loader_kwargs)` returns a standard PyTorch DataLoader. `AdaptiveLoader` can switch to a lower-resource measured setup of the same batch size at epoch boundaries. Fully consume and release the previous iterator before starting another epoch.
- `MemoryGuard.check()` reports low headroom at training checkpoints. A CUDA OOM or guard exception should be handled at a checkpoint boundary. An optimizer step can partially update state, so replay requires restoring a known-good checkpoint.
- For custom batch types, provide `Workload.batch_bytes` to estimate the CPU payload. The default measures tensor storage in mappings, lists and tuples. For loaders without a reliable `len()`, provide a representative `Workload.steps_per_epoch`.

## What the tuner measures

See [training environments, fallbacks, and the security review](docs/environments.md) for shared hosts, schedulers, containers, VMs, partitioned GPUs, notebooks, and distributed jobs.

The tuner first finds workable batch sizes using a serial loader with unpinned memory. It then compares worker counts and tests pinning, deeper queues and worker persistence on a shortlist. Estimates gate risky probes before launch. A parent process samples host headroom and can stop a trial. CUDA probes limit the PyTorch allocator and record allocated and reserved VRAM peaks.

Reports include host pressure, sampled driver free VRAM, CUDA allocator peaks, startup and restart latency, batch wait and throughput. Selection uses estimated samples per second over an epoch and favors a lighter loader when rates are within 2%. This is a bounded search.

The tuning summary distinguishes the largest batch that passed a training probe from the batch size selected for throughput. RAM percentages bound the observed incremental host pressure of the probes. CUDA percentages limit each probe's PyTorch allocator. Use `MemoryGuard(result).limit_cuda_allocator()` before constructing the real model to apply the same VRAM policy to training.

Memory reserves and representative probes reduce OOM risk. Transient allocations, different input shapes, external GPU allocations and other processes can still exhaust memory. Linux cgroup v2 and `/dev/shm` checks operate where visible. Distributed training and custom batch samplers are outside the current measurement model.

See [the memory model and benchmarking notes](docs/memory-and-benchmarking.md) for the 512 × 16 × 4 case, measurement details and source links.

See [build and release](docs/release.md) for pip installation from a wheel and release checks.
