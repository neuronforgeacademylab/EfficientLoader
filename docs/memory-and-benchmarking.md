# DataLoader memory and benchmarking

## Why RAM can fill first

Worker processes read and transform data on the CPU. With automatic batching, `prefetch_factor` controls how many batches each worker can have in advance. Sixteen workers and a prefetch factor of four give up to 64 prefetched batch tasks. Some will still be decoding or in transfer, so the number of completed batches resident in RAM changes over time. [PyTorch DataLoader reference](https://docs.pytorch.org/docs/2.15/data.html#torch.utils.data.DataLoader)

For this example, each collated sample contains a dense FP32 RGB image with shape `3 × 224 × 224`. The calculation excludes labels.

| Quantity | Calculation | Payload |
| --- | --- | ---: |
| One sample | 3 × 224 × 224 × 4 bytes | 0.574 MiB |
| Batch of 512 | 512 × 602,112 bytes | 294 MiB |
| Up to 64 prefetched batches | 64 × 294 MiB | 18.375 GiB |
| Two workers at prefetch 1 | 2 × 294 MiB | 588 MiB |

The queue estimate excludes the batch training is using, dataset replication, decoded temporary buffers, collate scratch space and pinned copies. Compressed size on disk can differ greatly from tensor size after decoding. Large Python objects or per-worker caches can consume substantial memory even with a short queue. On Linux, worker transfer can hit the `/dev/shm` limit independently of available RAM. [PyTorch multiprocessing data loading](https://docs.pytorch.org/docs/2.15/data.html#multi-process-data-loading) · [PyTorch data loading optimization](https://docs.pytorch.org/tutorials/intermediate/intermediate_data_loading_tutorial.html)

## What each setting changes

| Setting | Role | What to measure |
| --- | --- | --- |
| `batch_size` | Changes how many samples are collated and processed per step. | CPU bytes per batch, GPU training peak and samples per second. |
| `num_workers` | Parallelizes reads and transforms. Workers add process and dataset state and can add native-library threads. | Does throughput improve after accounting for startup, contention and memory? |
| `prefetch_factor` | Allows more outstanding data work as the GPU consumes batches. | Does a deeper queue reduce batch wait enough to justify its memory? |
| `pin_memory` | Uses page-locked CPU memory for eligible tensors. | Does pinning with `non_blocking=True` improve end-to-end throughput? |
| `persistent_workers` | Retains workers and their dataset state across epochs. | Is the restart time saved worth retaining the workers and caches? |

Pinning keeps batches on the host until your step transfers them. `non_blocking=True` can let the host continue sooner. Actual overlap of copy and GPU compute depends on stream placement, hardware and synchronization. The tuner measures the transfer path your training step supplies. [PyTorch pinning and asynchronous copy guide](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html)

## What determines GPU batch capacity

CUDA initializes when the device is used. Training allocations include model parameters, inputs, activations, gradients, optimizer state and kernel workspaces. The first optimizer step can allocate state lazily. Activations and workspaces can change with input shape and precision. PyTorch can retain reserved memory in its cache. `max_memory_allocated` tracks the peak of live PyTorch tensor memory, `max_memory_reserved` includes the cache, and `mem_get_info` samples device-wide free and total bytes. External CUDA allocations can fall outside PyTorch allocator statistics. [PyTorch CUDA memory management](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management) · [CUDA memory visibility](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html)

A job can occupy most of VRAM while the GPU sits idle between steps. Measure actual GPU idle gaps with a CUDA timeline. Long `next(loader)` waits can overlap previously queued GPU work, so use batch wait alongside GPU utilization traces. [PyTorch profiler recipe](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)

## How the probes work

1. **Read capacity.** Check CPU affinity and visible cgroup v2 CPU quotas. Host headroom uses physical memory, Windows commit headroom or visible cgroup v2 limits where applicable. Linux shared memory is checked separately. Defaults reserve 10% of host capacity with a 1 GiB minimum and 10% of device capacity with a 512 MiB minimum. Each default is capped at one quarter of capacity on small systems. Both reserves are configurable. [psutil API](https://psutil.io/api/) · [Windows commit accounting](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-performance_information) · [Linux cgroup v2](https://docs.kernel.org/admin-guide/cgroup-v2.html)
2. **Find feasible microbatch sizes.** Start up to 16 samples with no workers or pinning and try larger sizes up to the specified maximum. Try smaller sizes if the first size fails. A larger memory failure can trigger up to two intermediate trials. CUDA trials set an allocator budget before constructing the model and include optimizer steps. [PyTorch allocator limit](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.set_per_process_memory_fraction.html)
3. **Compare host pipelines.** Gate worker and prefetch settings against measured batch payload, baseline host pressure, per-worker cost and potential pinning copies. The estimates can skip feasible settings. Spawn a fresh process for every trial. The parent samples host headroom approximately every 50 ms and stops probes that cross a reserve or time out.
4. **Measure turnover and steady work.** Run warmup and measured steps with two epoch iterators, synchronize CUDA at timing boundaries, and amortize the second iterator's startup over the real or declared epoch length. Driver free memory is sampled after each window. PyTorch allocator peaks track intra-window allocator use. Resetting a partially consumed persistent iterator can include cleanup of queued data.
5. **Apply and recheck.** Begin training with fresh state. The adaptive loader can shed host resources at epoch boundaries while keeping batch size fixed. The optional guard checks sampled pressure and can cap the process's CUDA allocator. Spikes can occur between checks, and the cap can still raise an OOM if the workload exceeds its budget.

## Validate on the real job

Hold the split, transforms, sampler, precision, model and effective batch constant when comparing loader settings. Include representative long sequences or large images when input sizes vary. Measure phases such as compilation, late memory growth or overlapping validation separately. Repeat promising settings for complete epochs to check the short-run result.

For the 512-sample case, measure the training step at batch 512 with a serial loader if that microbatch is important. Compare one or two workers at prefetch 1 before expanding the queue. If the GPU step needs a smaller microbatch, decide whether gradient accumulation should preserve effective batch size. Accumulation needs correct loss scaling and can differ from a larger microbatch for operations such as batch normalization.

Log the settings, actual epoch throughput, GPU idle gaps and resource peaks together. Host headroom can move because of other processes or the file cache. Changes in workload or competing jobs can warrant a new tune.
