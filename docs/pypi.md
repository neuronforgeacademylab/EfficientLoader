# EfficientLoader

EfficientLoader helps PyTorch training jobs choose a batch size and DataLoader settings within the resources visible to the process. It provides a drop-in loader and an optional tuner that benchmarks a real training step.

The project is MIT-licensed. Examples, benchmark results, and the issue tracker are available on [GitHub](https://github.com/neuronforgeacademylab/EfficientLoader).

## Install

```bash
python -m pip install efficientloader
```

Requires Python 3.10 or newer and PyTorch 2.13 or newer. For accelerated training, install the PyTorch build for your device first. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

## Use with an existing loop

```python
from efficientloader import AutoDataLoader, ResourceBudget

train_loader = AutoDataLoader(
    train_dataset,
    batch_size=512,
    shuffle=True,
    budget=ResourceBudget(ram_fraction=0.60, cpu_fraction=0.50),
)
```

The returned object is a standard PyTorch DataLoader. It prints the requested batch size, its estimated ceiling, the selected batch size, and the worker settings. Set `batch_policy="error"` if training requires the requested size. The RAM fraction applies to available host memory after reserve. The CPU fraction limits worker counts using visible logical CPUs.

Use a measured `GpuBatchProfile` for a CUDA batch estimate, or use `tune()` to measure a single-device training step before training. In a distributed job, agree on a common batch size across ranks before starting training.

EfficientLoader is in alpha. Memory measurements are snapshots and estimates. Keep scheduler resource limits and checkpoints in place on shared machines.
