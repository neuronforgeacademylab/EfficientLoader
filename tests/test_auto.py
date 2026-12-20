import random
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset, TensorDataset

from efficientloader import AutoDataLoader, GpuBatchProfile, MemoryPressureError, ResourceBudget
from efficientloader.config import GiB, MiB
from efficientloader.resources import HostMemory


class RandomAugmentDataset(Dataset):
    def __init__(self) -> None:
        self.reads = []

    def __len__(self) -> int:
        return 12

    def __getitem__(self, index: int) -> torch.Tensor:
        self.reads.append(index)
        random.random()
        return torch.rand(4)


class NumberStream(IterableDataset):
    def __iter__(self):
        return iter(range(5))


class AutoDataLoaderTests(unittest.TestCase):
    def test_huge_request_shrinks_and_reports_remaining_ram_budget(self):
        host = HostMemory(256 * MiB, 8 * GiB, None, None)
        messages = []
        with patch("efficientloader.auto.HostMonitor.sample", return_value=host):
            loader = AutoDataLoader(
                range(4096), 512, batch_bytes=512 * MiB, num_workers=0, device="cpu",
                host_reserve_bytes=64 * MiB, budget=ResourceBudget(ram_fraction=0.5), report=messages.append,
            )
        self.assertEqual(loader.batch_size, 48)
        self.assertIn("requested batch 512; estimated ceiling 48", messages[0])
        self.assertIn("Using batch 48", messages[0])
        self.assertIn("RAM budget 96 MiB", messages[0])

    def test_fixed_batch_policies_and_no_safe_batch(self):
        host = HostMemory(256 * MiB, 8 * GiB, None, None)
        arguments = dict(num_workers=0, device="cpu", host_reserve_bytes=128 * MiB, report=None)
        with patch("efficientloader.auto.HostMonitor.sample", return_value=host):
            with self.assertRaisesRegex(MemoryPressureError, "ceiling of 64"):
                AutoDataLoader(range(2048), 512, batch_bytes=512 * MiB, batch_policy="error", **arguments)
            loader = AutoDataLoader(range(2048), 512, batch_bytes=512 * MiB, batch_policy="keep", **arguments)
            self.assertEqual(loader.batch_size, 512)
            with self.assertRaisesRegex(MemoryPressureError, "ceiling of 0"):
                AutoDataLoader(range(2048), 1, batch_bytes=128 * MiB, **arguments)

    def test_cpu_fraction_reserves_one_slot_for_the_training_process(self):
        with patch("efficientloader.auto.cpu_capacity", return_value=8):
            with self.assertRaisesRegex(ValueError, "up to 3 workers"):
                AutoDataLoader(range(10), 2, num_workers=4, budget=ResourceBudget(cpu_fraction=0.5))

    def test_dataset_smaller_than_batch_retains_partial_batch_or_caps_drop_last(self):
        host = HostMemory(192 * MiB, 8 * GiB, None, None)
        messages = []
        arguments = dict(
            num_workers=0, device="cpu", host_reserve_bytes=128 * MiB, report=messages.append,
        )
        with patch("efficientloader.auto.HostMonitor.sample", return_value=host):
            partial = AutoDataLoader(range(12), 512, batch_bytes=12 * MiB, **arguments)
            self.assertEqual(partial.batch_size, 512)
            self.assertIn("at most 12 samples available", messages[-1])
            full = AutoDataLoader(range(12), 512, batch_bytes=512 * MiB, drop_last=True, **arguments)
            self.assertEqual(full.batch_size, 12)
            self.assertEqual(len(full), 1)
            self.assertIn("dataset 12", messages[-1])

    def test_vram_profile_uses_free_memory_and_applies_only_explicit_allocator_limit(self):
        host = HostMemory(8 * GiB, 16 * GiB, None, None)
        arguments = dict(
            num_workers=0, batch_bytes=512 * MiB, gpu_reserve_bytes=2 * GiB, device="cuda:0",
            gpu_profile=GpuBatchProfile(bytes_per_sample=32 * MiB, additional_fixed_bytes=GiB),
            budget=ResourceBudget(vram_fraction=0.5),
        )
        messages = []
        with (
            patch("efficientloader.auto.HostMonitor.sample", return_value=host),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "mem_get_info", return_value=(8 * GiB, 16 * GiB)),
            patch.object(torch.cuda, "memory_reserved", return_value=GiB),
            patch.object(torch.cuda, "get_per_process_memory_fraction", return_value=1.0, create=True),
            patch.object(torch.cuda, "set_per_process_memory_fraction") as apply_limit,
        ):
            loader = AutoDataLoader(range(2048), 512, report=messages.append, **arguments)
            self.assertEqual(loader.batch_size, 64)
            self.assertIn("GPU 64", messages[0])
            self.assertIn("VRAM budget 3,072 MiB", messages[0])
            apply_limit.assert_not_called()
            AutoDataLoader(range(2048), 512, report=None, enforce_cuda_budget=True, **arguments)
            apply_limit.assert_called_once_with(0.25, "cuda:0")

    def test_vram_percentage_cannot_be_silently_ignored(self):
        with self.assertRaisesRegex(ValueError, "requires gpu_profile"):
            AutoDataLoader(range(10), 2, num_workers=0, budget=ResourceBudget(vram_fraction=0.5))

    def test_existing_cuda_allocator_limit_bounds_new_budget(self):
        host = HostMemory(8 * GiB, 16 * GiB, None, None)
        with (
            patch("efficientloader.auto.HostMonitor.sample", return_value=host),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "mem_get_info", return_value=(12 * GiB, 16 * GiB)),
            patch.object(torch.cuda, "memory_reserved", return_value=GiB),
            patch.object(torch.cuda, "get_per_process_memory_fraction", return_value=0.125, create=True),
            patch.object(torch.cuda, "set_per_process_memory_fraction") as apply_limit,
        ):
            loader = AutoDataLoader(
                range(2048), 512, num_workers=0, device="cuda:0", batch_bytes=512 * MiB,
                gpu_profile=GpuBatchProfile(32 * MiB), enforce_cuda_budget=True, report=None,
            )
        self.assertEqual(loader.batch_size, 32)
        apply_limit.assert_called_once_with(0.125, "cuda:0")

    def test_prefetch_budget_accounts_for_shared_memory_with_explicit_workers(self):
        host = HostMemory(8 * GiB, 16 * GiB, 64 * MiB, 64 * MiB)
        with (
            patch("efficientloader.auto.HostMonitor.sample", return_value=host),
            patch("efficientloader.auto._worker_memory", return_value=256 * MiB),
        ):
            loader = AutoDataLoader(range(2048), 512, num_workers=2, batch_bytes=512 * MiB, report=None)
        self.assertEqual(loader.batch_size, 14)
        self.assertEqual(loader.num_workers, 2)

    def test_returns_torch_loader_and_preserves_batch_and_user_sampler(self):
        dataset = RandomAugmentDataset()
        generator = torch.Generator().manual_seed(9)
        state = generator.get_state()
        loader = AutoDataLoader(dataset, 2, sampler=[1, 3, 5], drop_last=True, generator=generator)
        self.assertIsInstance(loader, DataLoader)
        self.assertEqual(loader.batch_size, 2)
        self.assertEqual(dataset.reads, [])
        self.assertTrue(torch.equal(generator.get_state(), state))
        self.assertEqual([batch.shape for batch in loader], [torch.Size([2, 4])])
        self.assertEqual(dataset.reads, [1, 3])

    def test_calibration_keeps_standard_rng_states(self):
        dataset = RandomAugmentDataset()
        torch_state = torch.get_rng_state()
        python_state = random.getstate()
        with patch("efficientloader.auto.HostMonitor.sample", return_value=HostMemory(4 * GiB, 8 * GiB, None, None)):
            with patch("efficientloader.auto.cpu_capacity", return_value=8):
                loader = AutoDataLoader(dataset, 8, device="cpu")
        self.assertEqual(dataset.reads, [0, 3, 7, 11])
        self.assertEqual(loader.batch_size, 8)
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_state))
        self.assertEqual(random.getstate(), python_state)

    def test_large_batch_budget_keeps_the_batch_size_and_avoids_prefetching(self):
        host = HostMemory(900 * MiB, 8 * GiB, None, None)
        with patch("efficientloader.auto.HostMonitor.sample", return_value=host):
            with patch("efficientloader.auto.cpu_capacity", return_value=20):
                loader = AutoDataLoader(
                    range(1024), batch_size=512, batch_bytes=294 * MiB, host_reserve_bytes=256 * MiB,
                    prefetch_factor=4, multiprocessing_context="spawn", persistent_workers=True,
                )
        self.assertEqual(loader.batch_size, 512)
        self.assertEqual(loader.num_workers, 0)
        self.assertIsNone(loader.prefetch_factor)
        self.assertIsNone(loader.multiprocessing_context)
        self.assertFalse(loader.persistent_workers)

    def test_headroom_enables_a_working_shallow_worker_queue(self):
        host = HostMemory(8 * GiB, 12 * GiB, None, None)
        dataset = TensorDataset(torch.arange(12))
        with patch("efficientloader.auto.HostMonitor.sample", return_value=host):
            with patch("efficientloader.auto.cpu_capacity", return_value=8):
                loader = AutoDataLoader(dataset, 4, batch_bytes=MiB, max_workers=1, device="cpu")
        self.assertEqual(loader.num_workers, 1)
        self.assertEqual(loader.prefetch_factor, 1)
        self.assertTrue(loader.persistent_workers)
        self.assertEqual([inputs.tolist() for inputs, in loader], [list(range(i, i + 4)) for i in range(0, 12, 4)])

    def test_streams_stay_serial_and_explicit_worker_settings_are_forwarded(self):
        loader = AutoDataLoader(NumberStream(), batch_size=2, batch_bytes=MiB)
        self.assertEqual(loader.num_workers, 0)
        self.assertEqual([batch.tolist() for batch in loader], [[0, 1], [2, 3], [4]])
        loader = AutoDataLoader(range(12), 4, num_workers=1, prefetch_factor=4, persistent_workers=False)
        self.assertEqual(loader.num_workers, 1)
        self.assertEqual(loader.prefetch_factor, 4)
        self.assertFalse(loader.persistent_workers)


if __name__ == "__main__":
    unittest.main()
