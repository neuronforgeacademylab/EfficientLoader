# Training environments and fallback behavior

EfficientLoader budgets against resources visible to the training process. Resource measurements are snapshots. Isolation and hard limits belong to the operating system, container runtime, scheduler or GPU driver.

## Environment coverage

| Environment | What EfficientLoader measures or accepts | Fallback or boundary |
| --- | --- | --- |
| Windows workstation with other applications or jobs | Available physical RAM, system commit, visible CPU affinity, and readable Windows Job Object memory limits. Job-wide headroom uses the reported peak commit conservatively. | Probes stop when headroom drops. A move to a smaller measured loader can happen between complete epochs. Nested job limits may be hidden from the process. [Microsoft Job Object limits](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_extended_limit_information) |
| Linux workstation or shared bare-metal server | Host memory, CPU affinity, process address-space limits, and cgroup limits when assigned. Each CUDA process sees its device's current free memory. | Other users can consume headroom between checks. Configure an explicit job budget before testing a busy shared system. [Linux cgroup v2](https://docs.kernel.org/admin-guide/cgroup-v2.html) |
| Slurm or MPI allocation | Visible CPU binding, cgroup limits, available Slurm CPU and memory hints, and local-rank hints. CUDA ordinals come from inside the job. | Scheduling hints narrow the estimate and can be incomplete. Use explicit per-process caps for limits the runtime cannot expose. [Slurm job resources](https://slurm.schedmd.com/srun.html) · [Slurm GPU visibility](https://slurm.schedmd.com/gres.html) |
| Docker, Podman, Kubernetes and managed training containers | Mount and membership information locate cgroup v1, v2 or hybrid controllers. CPU quota, memory limits and usage, v2 throttling threshold, PID headroom, and private or bound `/dev/shm` reduce the usable budget. | A small or inaccessible shared-memory mount or low PID headroom can force serial loading. Kubernetes requests and Docker defaults alone are insufficient to establish a hard budget. [Docker runtime metrics](https://docs.docker.com/engine/containers/runmetrics/) · [Kubernetes resource management](https://kubernetes.io/docs/concepts/configuration/manage-resources-containers/) |
| VM, WSL2, or cloud GPU instance | The guest's reported RAM, CPU and visible accelerator capacity. Docker inside a VM is also subject to visible guest cgroups. | Hypervisor limits and other guests can be invisible. Use explicit caps for assigned resources absent from guest telemetry. [WSL configuration](https://learn.microsoft.com/windows/wsl/wsl-config) |
| GPU passthrough, NVIDIA MIG or vGPU | PyTorch's CUDA device mapping and free/total memory for the selected visible device. A single exposed GPU or partition is addressed as `cuda:0`. | The library uses the visible device or partition size. It does not query the physical parent to enlarge that budget. An explicit missing or unreadable CUDA device fails with an explanation. [CUDA visibility](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html) · [NVIDIA MIG device names](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/610/mig-device-names.html) · [NVIDIA vGPU deployment](https://docs.nvidia.com/vgpu/support/faq/deployment) |
| GPU time-slicing, NVIDIA MPS, or multiple jobs on one GPU | Current visible CUDA memory and an optional process allocator cap. | Time-sliced jobs can share the same memory pool. A free-memory snapshot cannot establish a per-tenant reservation. Set a cap from the scheduler's allocation and retain reserve headroom. [NVIDIA device-plugin sharing](https://github.com/NVIDIA/k8s-device-plugin#shared-access-to-gpus) |
| Notebook or hosted interactive runtime | The quick loader sizes the batch with the same host checks. Automatic workers default to serial in interactive sessions. | Use `AutoDataLoader` in a notebook. Run full isolated tuning from a guarded Python script. Runtime eviction and session limits require checkpointing at the training layer. [Colab resource limits](https://research.google.com/colaboratory/faq.html) · [PyTorch multiprocessing guidance](https://docs.pytorch.org/docs/stable/notes/multiprocessing.html) |
| SageMaker, Vertex AI and similar cloud jobs | The same guest, container, device and launcher signals available to the job. | The library runs without calling provider APIs. For opaque provider limits pass byte caps or use the scheduler's controls. [SageMaker training containers](https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-training-algo-running-container.html) · [Vertex AI distributed training](https://cloud.google.com/vertex-ai/docs/training/distributed-training) |
| DDP, FSDP, DeepSpeed, Accelerate and worker launchers | Known launcher variables divide shared host and worker estimates across local ranks. Supply `ResourceBudget(local_ranks=...)` when the launcher does not expose the count, or `local_ranks=1` when each process has its own enforced allocation. | A rank-local estimate cannot silently shrink the shared batch schedule. Run full single-device tuning separately, choose an agreed batch size across ranks, and validate the actual distributed model configuration. The launcher and user own sampler sharding, mixed precision and collectives. [PyTorch torchrun variables](https://docs.pytorch.org/docs/stable/elastic/run.html#environment-variables) |
| CPU-only, Apple MPS, ROCm, other accelerators, slow storage or streaming input | Host sizing applies wherever the PyTorch loader runs. Streamed datasets use caller-managed sharding. ROCm uses PyTorch's CUDA-style interface and can follow the same device path where the required telemetry and allocator limit are available. | Apple MPS and other non-CUDA-style backends use host-only sizing. Pass `calibrate=False` for sensitive or expensive reads, or pass `batch_bytes` to size without fetching examples. [PyTorch ROCm API semantics](https://docs.pytorch.org/docs/2.15/notes/hip.html) |

## Explicit caps and failure behavior

```python
from efficientloader import AutoDataLoader, ResourceBudget

loader = AutoDataLoader(
    dataset,
    batch_size=256,
    device="cuda:0",
    budget=ResourceBudget(
        ram_fraction=0.60,
        ram_limit_bytes=6 * 1024**3,
        vram_limit_bytes=4 * 1024**3,
    ),
    batch_bytes=256 * 1024**2,
    enforce_cuda_budget=True,
)
```

The example caps additional host use in the sizing estimate and caps additional reservations by the PyTorch CUDA allocator. For a GPU-based batch ceiling, also supply a measured `GpuBatchProfile`, or tune a real step before the training run. Absolute byte caps tighten percentages and device or host limits. They cannot raise runtime limits. The six-GiB and four-GiB values are examples to replace with your job allocation.

- Automatic setup reduces worker and prefetch pressure before training. Serial loading can still require a smaller batch. A requested CUDA budget with unreadable telemetry fails closed.
- Full tuning tries lower-pressure settings for resource failures and retains successful configurations. With `device="auto"` and no requested VRAM cap, CUDA initialization failure can trigger a CPU probe. CUDA OOM and explicit CUDA requests stay on the CUDA path.
- `AdaptiveLoader` can release a worker pool and select a lighter, previously measured setup before the next epoch. The selected batch size stays fixed. A failed iterator or optimizer step is surfaced to the caller. Restore a checkpoint to resume after a partially completed training step.
- Kernel OOM kills, eviction, GPU resets, driver failures and model bugs can still stop a job. Keep checkpoints and use the scheduler's restart policy for these events.

## Security review

- Resource discovery uses local kernel/runtime APIs and numeric launcher hints. It requires no cluster credentials, shell commands, uploads, or changes to cgroups and device visibility.
- Probe results use bounded, validated JSON over a one-way local pipe. Unexpected workload errors report the error type without copying traceback paths or exception text into trial reports.
- Probe cleanup tracks subprocess descendants by process identity. It targets the owned probe and observed descendants. A reparented or detached process can escape observation, so an OS job or cgroup is the right containment boundary for production.
- A workload factory, model, dataset, sampler and collator execute user code. Only pass trusted Python objects and import paths. Spawned PyTorch workers inherit the invoking user's permissions and environment. Put untrusted jobs behind OS isolation, with least privilege and restricted credentials. [PyTorch security guidance](https://github.com/pytorch/pytorch/blob/main/SECURITY.md)
- The runtime dependency review checked the installed PyTorch, psutil and their active transitive dependencies against release-specific PyPI advisory records. The development environment's PyTorch 2.11.0 and setuptools 78.1.0 had published advisories. The project now requires PyTorch 2.13 and setuptools 84.1 or newer. Use a supported accelerator build and audit the deployment's resolved versions, including backend-specific dependencies. [PyTorch advisory](https://osv.dev/vulnerability/GHSA-rrmf-rvhw-rf47) · [setuptools advisory](https://osv.dev/vulnerability/GHSA-xmj3-9gf7-h52w) · [PyPI advisory API](https://docs.pypi.org/api/json/)
- Platform limits, telemetry and estimates are tested separately. The test matrix includes simulated nested cgroups, rank mappings, partition-sized CUDA budgets and malformed probe messages. Vendor-managed services and actual partitioned hardware require integration validation on the target deployment.
