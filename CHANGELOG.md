# Changelog

## 0.4.0

- Added resource detection for shared machines, Windows Job Objects, Linux cgroup v1 and v2, Slurm allocations, containers, and virtual machines.
- Added rank-aware host and worker budgets, absolute RAM and VRAM caps, and CUDA sizing against the device or partition visible to the process.
- Added serial loading fallbacks for constrained shared memory and process limits. A distributed rank reports an incompatible batch size so the job can start with a common batch size.
- Changed probe results to bounded, validated JSON and kept workload exception details out of saved trial reports.
- Raised the minimum versions to PyTorch 2.13 and setuptools 84.1.
