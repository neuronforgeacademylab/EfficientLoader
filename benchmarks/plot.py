import argparse
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from efficientloader.config import GiB, MiB

COLORS = {
    "exact": "#be3c2f", "serial": "#48728f", "one-worker": "#577e48", "two-workers": "#32736f",
    "tuned": "#6957a5", "fast-input": "#aa642a", "pinned": "#3a7467",
}
LABELS = {
    "serial": "Serial", "one-worker": "1 worker", "two-workers": "2 workers",
    "tuned": "Tuner pick", "pinned": "Pinned", "fast-input": "No delay",
}


def save_figure(figure, output: Path, name: str) -> None:
    figure.savefig(output / f"{name}.png", dpi=300, facecolor="white", bbox_inches="tight")
    figure.savefig(output / f"{name}.svg", facecolor="white", bbox_inches="tight")
    plt.close(figure)


def representative(trials: list[dict]) -> dict:
    center = median(trial["training"]["samples_per_second"] for trial in trials)
    return min(trials, key=lambda trial: abs(trial["training"]["samples_per_second"] - center))


def config_text(config: dict) -> str:
    worker = config["num_workers"]
    if worker == 0:
        return "0 workers"
    flags = [f"{worker} workers", f"prefetch {config['prefetch_factor']}"]
    if config["pin_memory"]:
        flags.append("pinned")
    if config["persistent_workers"]:
        flags.append("persistent")
    return ", ".join(flags)


def memory_figure(exact: dict, tuned: dict, output: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(8.1, 7.8), sharex=True, layout="constrained")
    fig.suptitle("Host memory and device VRAM during the guarded trial", fontweight="bold")
    for trial, key, label in (
        (exact, "exact", "Exact case · 16 workers, prefetch 4"),
        (tuned, "tuned", f"Tuner pick · {config_text(tuned['config'])}"),
    ):
        trace = trial["trace"]
        seconds = [sample["seconds"] for sample in trace]
        for axis, field, scale in zip(
            axes, ("host_available_bytes", "job_peak_commit_bytes", "device_used_bytes"), (GiB, GiB, MiB),
        ):
            points = [(second, item[field] / scale) for second, item in zip(seconds, trace) if item[field] is not None]
            if points:
                times, values = zip(*points)
                axis.plot(times, values, color=COLORS[key], linewidth=2, label=label)
                axis.scatter(times[-1], values[-1], color=COLORS[key], s=18, zorder=3)
    axes[0].axhline(exact["host_floor_bytes"] / GiB, color="#616a78", linestyle="--", label="Host reserve")
    axes[0].set_ylabel("Host headroom (GiB)")
    axes[0].legend(loc="best", frameon=False, fontsize=8)
    cap = exact.get("job_commit_limit_bytes")
    if cap:
        axes[1].axhline(cap / GiB, color=COLORS["exact"], linestyle=":", label=f"Exact job cap · {cap / GiB:.2f} GiB")
        axes[1].legend(loc="lower right", frameon=False, fontsize=8)
    axes[1].set_ylabel("Job peak commit (GiB)")
    axes[2].set_ylabel("Device-wide VRAM (MiB)")
    axes[2].set_xlabel("Seconds since child launch")
    save_figure(fig, output, "memory-pressure")


def performance_figure(groups: dict[str, list[dict]], output: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 6.1), layout="constrained")
    fig.suptitle("Training throughput and GPU timing at batch size 512", fontweight="bold")
    metrics = (
        ("Training throughput", "Samples/s", lambda t: t["samples_per_second"]),
        ("End-to-end training time", "Wall ms/batch", lambda t: t["wall_seconds"] * 1000 / len(t["steps"])),
        ("PyTorch allocator peak", "Reserved VRAM (MiB)", lambda t: t["cuda_peak_reserved_bytes"] / MiB),
        ("CPU wait for next batch", "Mean ms/batch", lambda t: t["mean_batch_wait_ms"]),
        ("GPU inter-batch stream gaps", "% of measured stream span", lambda t: t["inter_batch_gap_fraction"] * 100),
        ("GPU training window", "Mean ms/batch", lambda t: t["mean_gpu_train_window_ms"]),
    )
    for axis, (title, ylabel, value) in zip(axes.flat, metrics):
        axis.set_title(title, loc="left", fontsize=10, fontweight="bold")
        axis.set_ylabel(ylabel)
        xlabels = []
        for index, (key, trials) in enumerate(groups.items()):
            points = [value(trial["training"]) for trial in trials]
            color = COLORS[key]
            axis.bar(index, median(points), width=0.62, color=color, alpha=0.23)
            offset = [(i - (len(points) - 1) / 2) * 0.11 for i in range(len(points))]
            axis.scatter([index + shift for shift in offset], points, color=color, s=30, zorder=3)
            xlabels.append(f"{LABELS[key]}\n({len(points)} runs)")
        axis.set_xticks(range(len(xlabels)), xlabels, fontsize=8)
        axis.set_ylim(bottom=0)
    save_figure(fig, output, "loader-performance")


def timeline_figure(groups: dict[str, list[dict]], output: Path) -> None:
    groups_to_plot = [key for key in ("serial", "one-worker", "pinned", "fast-input") if key in groups]
    if len(groups_to_plot) == 1 and "tuned" in groups:
        groups_to_plot.append("tuned")
    fig, axis = plt.subplots(figsize=(10.1, 3.2), layout="constrained")
    fig.suptitle("Inter-batch gaps on the CUDA training stream", fontweight="bold")
    colors = {"gap": "#d8dce1", "copy": "#729fbc", "train": "#2d6570"}
    ticks = []
    for row_index, key in enumerate(groups_to_plot):
        paired = [trial for trial in groups[key] if trial.get("experiment") == "input-latency"]
        trial = representative(paired or groups[key])
        previous_end = 0.0
        ticks.append(f"{LABELS[key]}\n{config_text(trial['config'])} · {trial.get('collate_delay_ms', 35):g} ms delay")
        for step in trial["training"]["steps"][:8]:
            copy = step["gpu_copy_start_ms"]
            train = step["gpu_train_start_ms"]
            end = step["gpu_end_ms"]
            ranges = ((previous_end, copy, "gap"), (copy, train, "copy"), (train, end, "train"))
            for left, right, activity in ranges:
                axis.barh(row_index, max(0, right - left), left=left, height=0.43, color=colors[activity])
            previous_end = end
    axis.set_yticks(range(len(ticks)), ticks, fontsize=8)
    axis.invert_yaxis()
    axis.set_xlabel("Milliseconds from the first measured fetch · first 8 steps")
    axis.legend(handles=[
        Patch(facecolor=colors["gap"], label="Between batches"),
        Patch(facecolor=colors["copy"], label="Transfer window"),
        Patch(facecolor=colors["train"], label="Training window"),
    ], loc="upper center", bbox_to_anchor=(0.5, -0.25), frameon=False, ncol=3, fontsize=8)
    save_figure(fig, output, "gpu-stream-timeline")


def export_csv(report: dict, output: Path) -> None:
    columns = [
        "name", "group", "experiment", "status", "collate_delay_ms", "batch_size", "num_workers", "prefetch_factor", "pin_memory",
        "persistent_workers", "timed_steps", "samples_per_second", "wall_ms_per_batch",
        "mean_batch_wait_ms", "inter_batch_gap_pct", "mean_gpu_train_window_ms",
        "cuda_peak_allocated_mib", "cuda_peak_reserved_mib", "device_peak_used_mib",
        "min_host_headroom_gib", "job_peak_commit_gib", "job_commit_limit_gib",
    ]
    with (output / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for trial in report["trials"]:
            trace = trial["trace"]
            row = {
                "name": trial["name"], "group": trial.get("group", "exact"),
                "status": trial["status"], "collate_delay_ms": trial.get("collate_delay_ms", 35),
                "experiment": trial.get("experiment", "loader-settings"),
            }
            row.update(trial["config"])
            if trace:
                row.update(
                    device_peak_used_mib=max(sample["device_used_bytes"] for sample in trace) / MiB,
                    min_host_headroom_gib=min(sample["host_available_bytes"] for sample in trace) / GiB,
                )
            for field in ("job_peak_commit", "job_commit_limit"):
                value = trial.get(f"{field}_bytes")
                if value is not None:
                    row[f"{field}_gib"] = value / GiB
            if trial["status"] == "complete":
                value = trial["training"]
                row.update(
                    timed_steps=len(value["steps"]), samples_per_second=value["samples_per_second"],
                    wall_ms_per_batch=value["wall_seconds"] * 1000 / len(value["steps"]),
                    mean_batch_wait_ms=value["mean_batch_wait_ms"],
                    inter_batch_gap_pct=value["inter_batch_gap_fraction"] * 100,
                    mean_gpu_train_window_ms=value["mean_gpu_train_window_ms"],
                    cuda_peak_allocated_mib=value["cuda_peak_allocated_bytes"] / MiB,
                    cuda_peak_reserved_mib=value["cuda_peak_reserved_bytes"] / MiB,
                )
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "text.color": "#172638",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e5e8ec",
        "axes.labelcolor": "#344454", "svg.fonttype": "none",
    })
    groups = {
        name: [trial for trial in report["trials"] if trial.get("group") == name and trial["status"] == "complete"]
        for name in LABELS
    }
    groups = {name: trials for name, trials in groups.items() if trials}
    exact = next(trial for trial in report["trials"] if trial["name"] == "exact-512w16p4")
    export_csv(report, args.output)
    memory_figure(exact, representative(groups["tuned"]), args.output)
    performance_figure(groups, args.output)
    timeline_figure(groups, args.output)


if __name__ == "__main__":
    main()
