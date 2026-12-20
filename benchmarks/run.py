import argparse
import json
import os
import platform
import subprocess
import sys
import sysconfig
import time
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path

import psutil

from efficientloader import LoaderConfig, TuneOptions, tune
from efficientloader.config import GiB, MiB
from efficientloader.resources import HostMonitor, cpu_capacity

BATCH_SIZE = 512


def save(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def worker(result_path: Path, config: LoaderConfig, steps: int, delay_ms: float) -> None:
    if sys.stdin.readline().strip() != "start":
        raise SystemExit("Trial did not receive a launch permit from its memory monitor")
    import torch

    from benchmarks.workload import make_workload

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    workload = make_workload(device, delay=delay_ms / 1000)
    loader = config.build(workload.dataset, **workload.loader_kwargs)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    iterator = iter(loader)
    first = next(iterator)
    first_batch_ms = (time.perf_counter() - started) * 1000
    workload.step(first, True)
    del first
    for _ in range(3):
        workload.step(next(iterator), True)
    torch.cuda.synchronize(device)
    save(result_path, {"state": "warmed_up", "first_batch_ms": first_batch_ms})

    origin = torch.cuda.Event(enable_timing=True)
    events = []
    origin.record()
    start_wall = time.perf_counter()
    for index in range(steps):
        fetch_start = time.perf_counter()
        batch = next(iterator)
        fetch_end = time.perf_counter()
        copy_start = torch.cuda.Event(enable_timing=True)
        train_start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        copy_start.record()
        inputs, labels = workload.step.transfer(batch)
        train_start.record()
        workload.step.train(inputs, labels)
        end.record()
        events.append((copy_start, train_start, end, fetch_start, fetch_end))
        del batch, inputs, labels
    torch.cuda.synchronize(device)
    wall_seconds = time.perf_counter() - start_wall

    rows = []
    previous = origin
    for index, (copy_start, train_start, end, fetch_start, fetch_end) in enumerate(events):
        rows.append({
            "step": index + 1,
            "fetch_start_ms": (fetch_start - start_wall) * 1000,
            "fetch_end_ms": (fetch_end - start_wall) * 1000,
            "batch_wait_ms": (fetch_end - fetch_start) * 1000,
            "gpu_copy_start_ms": origin.elapsed_time(copy_start),
            "gpu_train_start_ms": origin.elapsed_time(train_start),
            "gpu_end_ms": origin.elapsed_time(end),
            "inter_batch_gap_ms": previous.elapsed_time(copy_start),
            "gpu_train_window_ms": train_start.elapsed_time(end),
        })
        previous = end
    elapsed_stream_ms = rows[-1]["gpu_end_ms"]
    save(result_path, {
        "state": "complete",
        "first_batch_ms": first_batch_ms,
        "wall_seconds": wall_seconds,
        "samples_per_second": BATCH_SIZE * steps / wall_seconds,
        "mean_batch_wait_ms": sum(row["batch_wait_ms"] for row in rows) / steps,
        "mean_gpu_train_window_ms": sum(row["gpu_train_window_ms"] for row in rows) / steps,
        "inter_batch_gap_fraction": sum(row["inter_batch_gap_ms"] for row in rows) / elapsed_stream_ms,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "steps": rows,
    })


def stop_process(process: subprocess.Popen, job) -> None:
    if job is not None:
        job.close()
    elif process.poll() is None:
        with suppress(psutil.Error):
            children = psutil.Process(process.pid).children(recursive=True)
            process.kill()
            for child in children:
                with suppress(psutil.Error):
                    child.kill()
    if process.poll() is None:
        process.kill()
        process.wait(timeout=10)


def capture(
    directory: Path, name: str, config: LoaderConfig, floor: int, steps: int, gpu, *,
    require_commit_cap: bool = False, delay_ms: float = 35,
) -> dict:
    import pynvml

    host = HostMonitor()
    initial = host.sample()
    memory_limit = initial.available - floor
    result_path = directory / f"{name}-steps.json"
    log_path = directory / f"{name}.log"
    trace = []
    record = {
        "name": name, "config": asdict(config), "trace": trace, "host_floor_bytes": floor,
        "collate_delay_ms": delay_ms,
    }
    if memory_limit < 512 * MiB:
        record.update(status="skipped", reason="Less than 512 MiB above the host reserve before launch")
        return record

    save(result_path, {"state": "pending"})
    print(f"Running {name} {config}", flush=True)
    launcher = [sys.executable, "-m", "benchmarks.run"]
    if os.name == "nt" and sys.prefix != sys.base_prefix:
        # Attach the actual interpreter to the job before importing torch or spawning workers.
        launcher = [
            sys._base_executable, "-c",
            "import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); "
            "runpy.run_module('benchmarks.run', run_name='__main__')",
            sysconfig.get_path("purelib"),
        ]
    command = [
        *launcher, "--child", str(result_path),
        "--config", json.dumps(asdict(config)), "--steps", str(steps), "--delay-ms", str(delay_ms),
    ]
    with log_path.open("w", encoding="utf-8") as logs:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=logs, stderr=logs, text=True)
        job = None
        launched = False
        try:
            if os.name == "nt":
                from benchmarks.windows_limit import JobLimit

                job = JobLimit(process.pid, memory_limit)
            elif require_commit_cap:
                raise RuntimeError("Run the exact stress case with a Windows job commit cap")
            assert process.stdin is not None
            process.stdin.write("start\n")
            process.stdin.close()
            launched = True
            start = time.monotonic()
            status = "exited"
            while True:
                snapshot = host.sample()
                gpu_memory = pynvml.nvmlDeviceGetMemoryInfo(gpu).used
                job_peak = job.peak_commit() if job else None
                trace.append({
                    "seconds": time.monotonic() - start,
                    "host_available_bytes": snapshot.available,
                    "device_used_bytes": gpu_memory,
                    "job_peak_commit_bytes": job_peak,
                })
                if snapshot.available <= floor:
                    status = "host_reserve"
                    break
                if snapshot.shared_free is not None and config.num_workers:
                    if snapshot.shared_free <= snapshot.shared_reserve:
                        status = "shared_memory_reserve"
                        break
                if process.poll() is not None:
                    break
                if time.monotonic() - start >= 90:
                    status = "timeout"
                    break
                time.sleep(0.05)
            record.update(
                status=status, exit_code=process.poll(), initial_host_available_bytes=initial.available,
                job_commit_limit_bytes=memory_limit if job else None,
                job_peak_commit_bytes=job.peak_commit() if job else None,
            )
        finally:
            if not launched and process.stdin is not None:
                process.stdin.close()
            stop_process(process, job)
    training = json.loads(result_path.read_text(encoding="utf-8"))
    if training["state"] != "pending":
        record["training"] = training
    if record["status"] == "exited":
        log = log_path.read_text(encoding="utf-8", errors="replace").lower()
        if record["exit_code"] == 0 and record.get("training", {}).get("state") == "complete":
            record["status"] = "complete"
        elif any(fragment in log for fragment in (
            "out of memory", "paging file is too small", "not enough memory", "1455",
            "defaultcpuallocator",
        )):
            record["status"] = "allocation_failure"
        else:
            record["status"] = "failed"
    print(f"  {record['status']}", flush=True)
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("reports/batch512"))
    parser.add_argument("--phase", choices=("stress", "compare", "ablation", "pinning", "all"), default="all")
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--reserve-gib", type=float, default=3.0)
    parser.add_argument("--child", type=Path)
    parser.add_argument("--config")
    parser.add_argument("--delay-ms", type=float, default=35, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        worker(args.child, LoaderConfig(**json.loads(args.config)), args.steps, args.delay_ms)
        return

    import pynvml

    if args.steps < 2 or args.repeats < 1 or args.reserve_gib < 2:
        parser.error("Require at least two steps, one repeat, and a 2 GiB host reserve")
    if args.steps > 124:
        parser.error("Require no more than 124 timed batches per trial")
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    summary_path = directory / "benchmark.json"
    floor = int(args.reserve_gib * GiB)
    pynvml.nvmlInit()
    try:
        gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
        report = {
            "system": {
                "os": platform.platform(), "python": platform.python_version(), "cpu_capacity": cpu_capacity(),
                "physical_ram_bytes": psutil.virtual_memory().total, "gpu": pynvml.nvmlDeviceGetName(gpu),
                "vram_bytes": pynvml.nvmlDeviceGetMemoryInfo(gpu).total,
                "driver": pynvml.nvmlSystemGetDriverVersion(),
            },
            "trials": [],
        }
        if args.phase in {"compare", "ablation", "pinning"} and summary_path.exists():
            report = json.loads(summary_path.read_text(encoding="utf-8"))
            if args.phase == "compare":
                report["trials"] = [
                    trial for trial in report["trials"] if "group" not in trial or "experiment" in trial
                ]
            else:
                experiment = "input-latency" if args.phase == "ablation" else "pinning"
                report["trials"] = [trial for trial in report["trials"] if trial.get("experiment") != experiment]
        if args.phase in {"stress", "all"}:
            exact = LoaderConfig(BATCH_SIZE, 16, 4)
            report["trials"].append(capture(
                directory, "exact-512w16p4", exact, floor, args.steps, gpu, require_commit_cap=True,
            ))
            save(summary_path, report)

        if args.phase in {"compare", "all"}:
            result = tune(
                "benchmarks.workload:make_workload", device="cuda:0",
                options=TuneOptions(
                    min_batch_size=BATCH_SIZE, max_batch_size=BATCH_SIZE, max_workers=16,
                    host_reserve_bytes=floor, measure_steps=10,
                ),
                progress=lambda trial: print(f"Tuner {trial.config} {trial.status}", flush=True),
            )
            report["tuning"] = asdict(result)
            save(summary_path, report)
            controls = {
                "serial": LoaderConfig(BATCH_SIZE),
                "two-workers": LoaderConfig(BATCH_SIZE, 2, 1, persistent_workers=True),
                "tuned": result.config,
            }
            # Rotate order to reduce the influence of machine load and warm clocks.
            for repeat in range(args.repeats):
                names = list(controls)
                for name in names[repeat % len(names):] + names[:repeat % len(names)]:
                    trial = capture(directory, f"{name}-{repeat + 1}", controls[name], floor, args.steps, gpu)
                    trial.update(group=name, repeat=repeat + 1)
                    report["trials"].append(trial)
                    save(summary_path, report)
        if args.phase == "ablation":
            controls = {
                "serial": (LoaderConfig(BATCH_SIZE), 35),
                "fast-input": (LoaderConfig(BATCH_SIZE), 0),
                "one-worker": (LoaderConfig(BATCH_SIZE, 1, 1, persistent_workers=True), 35),
            }
            for repeat in range(args.repeats):
                names = list(controls)
                for name in names[repeat % len(names):] + names[:repeat % len(names)]:
                    config, delay = controls[name]
                    trial = capture(
                        directory, f"ablation-{name}-{repeat + 1}", config, floor, args.steps, gpu,
                        delay_ms=delay,
                    )
                    trial.update(group=name, repeat=repeat + 1, experiment="input-latency")
                    report["trials"].append(trial)
                    save(summary_path, report)
        if args.phase == "pinning":
            for repeat in range(args.repeats):
                trial = capture(
                    directory, f"pinning-{repeat + 1}", LoaderConfig(BATCH_SIZE, pin_memory=True),
                    floor, args.steps, gpu,
                )
                trial.update(group="pinned", repeat=repeat + 1, experiment="pinning")
                report["trials"].append(trial)
                save(summary_path, report)
    finally:
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
