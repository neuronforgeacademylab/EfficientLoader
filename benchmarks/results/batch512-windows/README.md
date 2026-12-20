# Batch 512 on Windows and an RTX 4060 Laptop GPU

Windows 11, Python 3.13.5, PyTorch 2.11.0 with CUDA 12.8, NVIDIA driver 581.86, 20 logical CPUs, 23.71 GiB physical RAM and 8,188 MiB device VRAM. The workload used synthetic FP32 images at 224 × 224 × 3, a small MLP, and AdamW. Each completed trial warmed up for four batches and timed 24 batches. Values for completed configurations are medians of three fresh-process runs unless indicated.

## Guarded stress test and tuner choice

| Configuration | Outcome | Peak job commit | Device-wide VRAM peak | Peak PyTorch reserved VRAM | Samples/s |
| --- | --- | ---: | ---: | ---: | ---: |
| 512 samples, 16 workers, prefetch 4 | Windows allocation failure during worker startup | 6.64 GiB | 326 MiB | — | — |
| Tuner pick, 512 samples, serial, pinning off | 3 of 3 completed | 2.75 GiB | 674 MiB | 320 MiB | 5,186 |

Windows reported WinError 1455 while loading PyTorch CUDA DLLs in worker processes. The job's configured commit cap was 6.40 GiB, the Windows-reported peak was 6.64 GiB, and sampled system headroom stayed above 7.14 GiB during the failed trial. The cap allowed the run to reproduce host allocation pressure while preserving workstation headroom. The failed trial never supplied its first training batch. Its device-wide VRAM includes the desktop and CUDA setup. It has no comparable steady-state throughput or framework allocator peak.

With the same 35 ms input delay, the capped one-worker and two-worker controls failed before completing a timed window. The tuner chose the serial setting, so its repeated measurements are an independent run of the same settings as the serial control. There is no measured speedup over the failed 16-worker run.

## Matched test of waiting for data

The serial-input ablation held the model, batch size, tensor shape, transfer path and optimizer fixed. It removed only the 35 ms synthetic delay from the collate function.

| Metric | 35 ms delay | Delay removed |
| --- | ---: | ---: |
| Peak allocated VRAM | 315.7 MiB | 315.7 MiB |
| Peak reserved VRAM | 320 MiB | 320 MiB |
| CPU wait for the next batch | 65.4 ms | 27.4 ms |
| Inter-batch CUDA stream gap share | 68.5% | 50.3% |
| CUDA training window | 1.63 ms/batch | 1.53 ms/batch |
| Wall time for 24 training batches | 2.35 s | 1.38 s |
| Throughput | 5,219 samples/s | 8,918 samples/s |

Removing the delay improved throughput by **1.71×** and reduced the measured wall time by **41%** at the same peak VRAM. The CUDA training window changed little while data wait and the measured stream gaps fell. This demonstrates input starvation for the synthetic workload. CUDA stream gaps measure this workload's stream and are distinct from device-wide utilization.

## Pinning at fixed batch size

With the original 35 ms delay and zero workers, turning pinning on kept peak allocator reserve at 320 MiB. Median job commit rose from 2.75 to 3.25 GiB, throughput fell from 5,219 to 4,986 samples/s, and the measured inter-batch gap share rose from 68.5% to 75.1%. This comparison is specific to the synthetic workload and the serial loader path.

## Figures and data

- Memory trace for the stress run and median-throughput tuner repeat. [PNG](memory-pressure.png) · [SVG](memory-pressure.svg)
- Completed-run throughput, memory and timing measurements. Points show individual repeats and bars show medians. The serial group includes both the original and the ablation repeats with the 35 ms delay. [PNG](loader-performance.png) · [SVG](loader-performance.svg)
- First eight measured steps from representative CUDA timelines. [PNG](gpu-stream-timeline.png) · [SVG](gpu-stream-timeline.svg)
- [Run-level CSV](results.csv) · [Raw traces and tuner decisions](benchmark.json) · [Reproduction commands](../../README.md)
