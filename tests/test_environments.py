import errno
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from efficientloader import AutoDataLoader, MemoryPressureError, Metrics, ResourceBudget, Trial, TuneOptions, TuningError, tune
from efficientloader import _cgroups, probe
from efficientloader.config import GiB, MiB
from efficientloader.resources import HostMemory, cuda_budget, cuda_ordinal, host_allowance, local_rank_count, worker_limit


def mount_line(root, path, filesystem, options="rw"):
    escaped = path.as_posix().replace(" ", r"\040")
    return f"31 22 0:31 {root} {escaped} rw - {filesystem} cgroup {options}"


class LinuxLimitTests(unittest.TestCase):
    def test_container_namespace_and_stricter_ancestor_limits(self):
        with tempfile.TemporaryDirectory() as directory:
            mount = Path(directory) / "container mount"
            child = mount / "training"
            child.mkdir(parents=True)
            for path, quota, high, usage, slots in (
                (mount, "200000 100000", 3 * GiB, 2 * GiB, (16, 14)),
                (child, "max 100000", 5 * GiB, GiB, (16, 4)),
            ):
                for key, value in {
                    "cpu.max": quota, "memory.max": 8 * GiB, "memory.high": high, "memory.current": usage,
                    "pids.max": slots[0], "pids.current": slots[1],
                }.items():
                    (path / key).write_text(str(value))
            info = mount_line("/docker/job", mount, "cgroup2")
            groups = _cgroups.directories("0::/training", info)
            self.assertEqual(groups[""], (child, mount))
            self.assertEqual(_cgroups.cpu_limits(groups), [2])
            self.assertEqual(min(limit - usage for limit, usage in _cgroups.memory_limits(groups)), GiB)
            self.assertEqual(_cgroups.process_slots(groups), 2)
            self.assertEqual(_cgroups.directories("0::/../outside", info), {})

    def test_v1_controller_mounts_and_unlimited_sentinel(self):
        with tempfile.TemporaryDirectory() as directory:
            cpu, ram = (Path(directory) / name for name in ("cpu", "ram"))
            cpu.mkdir()
            ram.mkdir()
            (cpu / "cpu.cfs_quota_us").write_text("250000")
            (cpu / "cpu.cfs_period_us").write_text("100000")
            (ram / "memory.usage_in_bytes").write_text(str(GiB))
            (ram / "memory.limit_in_bytes").write_text("9223372036854771712")
            mounts = "\n".join((mount_line("/job", cpu, "cgroup", "rw,cpu,cpuacct"), mount_line("/job", ram, "cgroup", "rw,memory")))
            groups = _cgroups.directories("2:cpu,cpuacct:/job\n3:memory:/job", mounts)
            self.assertEqual(_cgroups.cpu_limits(groups), [2])
            self.assertEqual(_cgroups.memory_limits(groups), [])
            (ram / "memory.limit_in_bytes").write_text(str(2 * GiB))
            self.assertEqual(_cgroups.memory_limits(groups), [(2 * GiB, GiB)])


class EnvironmentPolicyTests(unittest.TestCase):
    def test_shared_rank_budgets_and_visible_device_mapping(self):
        budget = ResourceBudget(ram_fraction=0.5, ram_limit_bytes=GiB)
        cuda = Mock()
        with patch.dict("os.environ", {"LOCAL_WORLD_SIZE": "4", "LOCAL_RANK": "3"}, clear=True):
            self.assertEqual(local_rank_count(budget), 4)
            self.assertEqual(host_allowance(10 * GiB, 2 * GiB, budget, 4), GiB)
            self.assertEqual(worker_limit(24, budget, 4), 5)
            cuda.device_count.return_value = 1
            self.assertEqual(cuda_ordinal(cuda), 0)
            cuda.device_count.return_value = 4
            self.assertEqual(cuda_ordinal(cuda), 3)
            cuda.device_count.return_value = 2
            with self.assertRaisesRegex(ValueError, "exceeds visible"):
                cuda_ordinal(cuda)
        with patch.dict("os.environ", {"SLURM_STEP_TASKS_PER_NODE": "2(x3),1"}, clear=True):
            self.assertEqual(local_rank_count(ResourceBudget()), 2)

    def test_mig_or_guest_device_capacity_is_the_driver_reported_slice(self):
        cuda = Mock()
        cuda.mem_get_info.return_value = (8 * GiB, 10 * GiB)
        cuda.memory_reserved.return_value = 0
        cuda.get_per_process_memory_fraction.return_value = 1.0
        budget = cuda_budget(cuda, "cuda:0", GiB, 0.5, 3 * GiB)
        self.assertEqual(budget.total, 10 * GiB)
        self.assertEqual(budget.available, 3 * GiB)
        budget.apply(cuda, "cuda:0")
        cuda.set_per_process_memory_fraction.assert_called_once_with(0.3, "cuda:0")

    def test_distributed_auto_loader_requires_a_common_batch_and_tuner_refuses_rank(self):
        with (
            patch.dict("os.environ", {"WORLD_SIZE": "8", "LOCAL_WORLD_SIZE": "2"}, clear=True),
            patch("efficientloader.auto.HostMonitor.sample", return_value=HostMemory(256 * MiB, 8 * GiB, None, None)),
        ):
            with self.assertRaisesRegex(MemoryPressureError, "common batch size"):
                AutoDataLoader(range(1000), 512, device="cpu", batch_bytes=512 * MiB, host_reserve_bytes=64 * MiB)
            with self.assertRaisesRegex(TuningError, "before launching distributed"):
                tune("tests.test_tuner:bounded_workload", device="cpu")

    def test_shm_process_slot_and_notebook_fallbacks(self):
        snapshots = [
            HostMemory(8 * GiB, 16 * GiB, None, None, shared_unavailable=True),
            HostMemory(8 * GiB, 16 * GiB, 64 * MiB, 64 * MiB, process_slots=1),
            HostMemory(8 * GiB, 16 * GiB, 64 * MiB, 64 * MiB, memory_usage_unknown=True),
        ]
        for host in snapshots:
            with (
                self.subTest(host=host),
                patch("efficientloader.auto.HostMonitor.sample", return_value=host),
                patch("efficientloader.auto._worker_memory", return_value=MiB),
                patch("efficientloader.auto.cpu_capacity", return_value=8),
            ):
                loader = AutoDataLoader(range(40), 5, device="cpu", batch_bytes=MiB, report=None)
                self.assertEqual(loader.num_workers, 0)
        with patch("__main__.__file__", "<stdin>", create=True):
            loader = AutoDataLoader(range(40), 5, device="cpu", batch_bytes=MiB, report=None)
            self.assertEqual(loader.num_workers, 0)
            with self.assertRaisesRegex(TuningError, "Python script"):
                tune("tests.test_tuner:bounded_workload")

    def test_auto_initialization_failure_can_fall_back_to_cpu_but_explicit_cuda_cannot(self):
        def simulate(factory, device, config, options, host, reserve, **kwargs):
            if device.startswith("cuda"):
                return Trial(config, "device_unavailable", "CUDA setup unavailable")
            return Trial(config, "ok", metrics=Metrics(5, 5, 0, 0, 0, MiB))

        options = TuneOptions(max_batch_size=16, max_workers=0)
        with (
            patch("efficientloader.tuner.run_trial", side_effect=simulate),
            patch("efficientloader.tuner._device_name", side_effect=lambda request: "cpu" if request == "cpu" else "cuda:0"),
        ):
            result = tune("tests.test_tuner:bounded_workload", options=options)
            self.assertEqual(result.device, "cpu")
            self.assertEqual([trial.status for trial in result.trials], ["device_unavailable", "ok"])
            with self.assertRaisesRegex(TuningError, "CUDA setup unavailable"):
                tune("tests.test_tuner:bounded_workload", device="cuda:0", options=options)


class ProbeBoundaryTests(unittest.TestCase):
    def test_ipc_uses_bounded_json_and_checks_result(self):
        receiver = Mock()
        receiver.recv_bytes.return_value = b'{"status":"ok","reason":"","metrics":{"samples_per_second":NaN}}'
        with self.assertRaises((ValueError, TypeError)):
            probe._read_result(receiver)
        receiver.recv_bytes.assert_called_once_with(probe._RESULT_LIMIT)
        receiver.recv.assert_not_called()

    def test_user_exception_message_is_not_copied_into_probe_report(self):
        sender = MagicMock()
        with patch.object(probe, "_benchmark", side_effect=ValueError("sensitive workload text")):
            probe._probe_entry(sender, "ignored:factory", "cpu", None, None)
        payload = json.loads(sender.send_bytes.call_args.args[0])
        self.assertEqual(payload["status"], "error")
        self.assertNotIn("sensitive workload text", payload["reason"])
        self.assertEqual(probe._failure_status(OSError(errno.EMFILE, "files")), "worker_failure")


if __name__ == "__main__":
    unittest.main()
