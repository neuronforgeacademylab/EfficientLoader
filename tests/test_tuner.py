import unittest
from unittest.mock import Mock, patch

import torch
from torch.utils.data import TensorDataset

from efficientloader import (
    AdaptiveLoader, LoaderConfig, Metrics, ResourceBudget, Trial, TuneOptions, TuningResult, Workload, tune,
)
from efficientloader.config import GiB, MiB
from efficientloader.probe import _failure_status, _tensor_bytes, run_trial
from efficientloader.resources import HostMemory
from efficientloader.tuner import _queue_gate


def bounded_workload(device: torch.device) -> Workload:
    def step(batch, non_blocking: bool) -> int:
        (inputs,) = batch
        if len(inputs) > 2:
            raise torch.cuda.OutOfMemoryError("Simulated training memory limit")
        return len(inputs)

    return Workload(TensorDataset(torch.arange(8, device=device)), step)


class TunerTests(unittest.TestCase):
    def test_invalid_budget_fractions_are_rejected(self):
        for values in ({"ram_fraction": 0}, {"vram_fraction": 1.01}, {"cpu_fraction": float("nan")}):
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    ResourceBudget(**values)

    def test_worker_allocation_failures_allow_a_smaller_loader(self):
        allocation = OSError("The paging file is too small for this operation to complete.")
        worker_exit = RuntimeError("DataLoader worker (pid(s) 123) exited unexpectedly")
        dataset_error = RuntimeError("Caught RuntimeError in DataLoader worker process 0")
        self.assertEqual(_failure_status(allocation), "oom")
        self.assertEqual(_failure_status(worker_exit), "worker_failure")
        self.assertEqual(_failure_status(dataset_error), "error")

    def test_queue_gate_checks_ram_and_shared_memory_independently(self):
        config = LoaderConfig(512, 16, 4)
        batch_bytes = 294 * MiB
        host = HostMemory(12 * GiB, 24 * GiB, 64 * GiB, 64 * GiB)
        self.assertIn("host demand", _queue_gate(config, batch_bytes, host, 2 * GiB, 0, 0))
        host = HostMemory(40 * GiB, 48 * GiB, 64 * MiB, 64 * MiB)
        self.assertIn("/dev/shm", _queue_gate(config, batch_bytes, host, 2 * GiB, 0, 0))

    def test_tensor_views_count_their_shared_storage_once(self):
        base = torch.zeros(16)
        batch = {"left": base[:8], "right": base[8:], "targets": torch.zeros(2, dtype=torch.long)}
        self.assertEqual(_tensor_bytes(batch, torch), 16 * 4 + 2 * 8)

    def test_probe_watchdog_stops_on_host_pressure(self):
        host = Mock()
        host.sample.side_effect = [
            HostMemory(4 * GiB, 8 * GiB, None, None),
            HostMemory(512 * MiB, 8 * GiB, None, None),
        ]
        trial = run_trial(
            "tests.test_tuner:bounded_workload", "cpu", LoaderConfig(2),
            TuneOptions(), host, GiB,
        )
        self.assertEqual(trial.status, "pressure")
        self.assertEqual(trial.host_min_available_bytes, 512 * MiB)

    def test_probe_watchdog_stops_on_incremental_ram_budget_before_reserve(self):
        host = Mock()
        host.sample.side_effect = [
            HostMemory(4 * GiB, 8 * GiB, None, None),
            HostMemory(2 * GiB, 8 * GiB, None, None),
        ]
        trial = run_trial(
            "tests.test_tuner:bounded_workload", "cpu", LoaderConfig(2),
            TuneOptions(), host, GiB, host_budget=GiB,
        )
        self.assertEqual(trial.status, "pressure")
        self.assertEqual(trial.host_min_available_bytes, 2 * GiB)

    def test_tune_recovers_from_an_oom_and_rejects_the_next_larger_size(self):
        result = tune(
            "tests.test_tuner:bounded_workload", device="cpu",
            options=TuneOptions(max_batch_size=4, max_workers=0, warmup_steps=1, measure_steps=2),
        )
        self.assertEqual(result.config, LoaderConfig(2))
        self.assertEqual(result.largest_measured_batch, 2)
        self.assertEqual(
            {trial.config.batch_size: trial.status for trial in result.trials},
            {4: "oom", 2: "ok", 3: "oom"},
        )

    def test_adaptive_loader_reuses_then_switches_without_changing_batch_size(self):
        worker = LoaderConfig(4, 1, 1, persistent_workers=True)
        serial = LoaderConfig(4)
        unrelated = LoaderConfig(2)
        metrics = Metrics(100, 100, 1, 1, 1, MiB)
        result = TuningResult(
            "cpu", worker,
            (
                Trial(worker, "ok", metrics=Metrics(150, 150, 1, 1, 1, MiB)),
                Trial(serial, "ok", metrics=metrics),
                Trial(unrelated, "ok", metrics=metrics),
            ),
            GiB, None,
        )
        enough = HostMemory(4 * GiB, 8 * GiB, None, None)
        tight = HostMemory(512 * MiB, 8 * GiB, None, None)
        loader = AdaptiveLoader(result, object())
        with patch.object(loader._host, "sample", side_effect=[enough, enough, tight, enough]):
            with patch.object(LoaderConfig, "build", autospec=True, return_value=(1, 2)) as build:
                self.assertEqual(list(loader), [1, 2])
                self.assertEqual(build.call_args.args[0], worker)
                self.assertEqual(list(loader), [1, 2])
                build.assert_called_once()
                self.assertEqual(list(loader), [1, 2])
                self.assertEqual(build.call_args.args[0], serial)
                self.assertEqual(loader.config, serial)


if __name__ == "__main__":
    unittest.main()
