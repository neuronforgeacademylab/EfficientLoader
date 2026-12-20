# Fixed-batch CUDA benchmark

This experiment recreates the queue settings of a 512-sample training job with 16 workers and prefetch 4. It also compares the tuner against serial loading and a shallow parallel queue at the same batch size. The workload uses a single CUDA device, synthetic FP32 RGB images with shape 3 × 224 × 224, a fixed 35 ms delay in each CPU collate, and a small model trained with AdamW.

See the [measured Windows results](results/batch512-windows/README.md) for the run-level data, findings and publication figures.

A batch payload is about 294 MiB. With 64 outstanding tasks, the theoretical full queue approaches 18.4 GiB before worker and temporary overhead. The exact setting runs under a Windows Job Object that caps total process-tree commit at the starting host headroom minus the reserve. A separate watchdog stops the trial when measured headroom reaches the reserve. The stress case requires Windows. The lighter comparisons and plotting can run independently. [PyTorch DataLoader reference](https://docs.pytorch.org/docs/2.15/data.html#torch.utils.data.DataLoader) · [Windows Job Object memory limits](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_extended_limit_information)

## Reproduce

Install CUDA-enabled PyTorch for the target GPU first. Use a dedicated single-GPU session with physical GPU 0 exposed as CUDA device 0. Start from the repository root.

~~~powershell
python -m pip install -e ".[benchmark]"
python -m benchmarks.run --phase all --steps 24 --repeats 3 --output reports/batch512
python -m benchmarks.run --phase ablation --steps 24 --repeats 3 --reserve-gib 2.5 --output reports/batch512
python -m benchmarks.run --phase pinning --steps 24 --repeats 3 --reserve-gib 2.5 --output reports/batch512
python -m benchmarks.plot reports/batch512/benchmark.json --output reports/batch512/figures
~~~

The exact case is attempted once. Three comparisons per configuration each warm up over four batches and time 24 more. The runner rotates configuration order between repeats. Each repeat uses a fresh process and the same model, batch size, image data, device, and asynchronous transfer request. The tuning sweep is also constrained to batch size 512. The first iterator's startup is recorded separately from timed throughput.

The additional ablation repeats serial loading with and without the synthetic delay and tries a single persistent worker. The paired serial and no-delay controls hold every other setting constant, including GPU batch size. A 2.5 GiB host reserve applies to these short ablation trials, and the per-trial budget is recorded in the output.

The pinning phase runs the serial loader with \`pin_memory=True\` and the original 35 ms delay. Compare it with the serial control to see how pinning alone affects throughput, host commit and VRAM.

## Interpret the results

- **Host headroom** is the minimum of available physical RAM and remaining Windows commit where applicable. **Job peak commit** is process-tree committed virtual memory. These answer different questions and should be labeled separately.
- **Device-wide VRAM** comes from NVML and includes memory used by the desktop and other processes. **Peak PyTorch VRAM** measures allocated tensor memory and allocator reserve in each successful training trial. Aborted runs can have a device-wide VRAM trace without a training allocator peak.
- **CPU batch wait** times `next(iterator)`. **Inter-batch stream gaps** use CUDA events from the end of one training step to the start of the next transfer. The gap percentage divides their sum by the measured CUDA stream span. The first gap starts after warmup at a recorded CUDA origin. [PyTorch CUDA events](https://docs.pytorch.org/docs/stable/generated/torch.cuda.Event.html)
- **GPU training window** runs from the event after input transfer to the event after the optimizer update. It includes stream activity and scheduling or launch gaps within that window. The stream timeline uses relative CUDA event time. The inter-batch gaps describe this workload's stream, while whole-device utilization would require a GPU trace.
- A stopped run has unavailable steady-state throughput. Equal reserved VRAM among completed runs establishes comparable allocator capacity for this experiment. Compare CPU batch wait, stream gaps and end-to-end throughput together to investigate data starvation.

The plotting command produces a CSV comparison plus 300 dpi PNG and SVG figures. `benchmark.json` preserves the sampled host and NVML traces, per-batch events, tuner decisions and trial outcomes.
