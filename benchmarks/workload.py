import time
from functools import partial

import torch
from torch import nn
from torch.utils.data import Dataset

from efficientloader import Workload

BATCH_SIZE = 512
STEPS_PER_EPOCH = 128
COLLATE_DELAY_SECONDS = 0.035


class ImageIndices(Dataset):
    def __len__(self) -> int:
        return BATCH_SIZE * STEPS_PER_EPOCH

    def __getitem__(self, index: int) -> int:
        return index


def collate_images(
    indices: list[int], *, delay: float = COLLATE_DELAY_SECONDS,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Fixed service time models a repeatable input-side delay without disk-cache variation.
    if delay:
        time.sleep(delay)
    images = torch.full((len(indices), 3, 224, 224), 0.125, dtype=torch.float32)
    return images, torch.tensor(indices, dtype=torch.long) % 10


class TrainingStep:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.model = nn.Sequential(nn.Linear(588, 256), nn.ReLU(), nn.Linear(256, 10)).to(device)
        self.optimizer = torch.optim.AdamW(self.model.parameters())

    def transfer(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        return tuple(tensor.to(self.device, non_blocking=True) for tensor in batch)

    def train(self, inputs: torch.Tensor, labels: torch.Tensor) -> int:
        self.optimizer.zero_grad(set_to_none=True)
        features = inputs[:, :, ::16, ::16].reshape(inputs.shape[0], -1)
        nn.functional.cross_entropy(self.model(features), labels).backward()
        self.optimizer.step()
        return len(labels)

    def __call__(self, batch, non_blocking: bool) -> int:
        return self.train(*self.transfer(batch))


def make_workload(device: torch.device, *, delay: float = COLLATE_DELAY_SECONDS) -> Workload:
    torch.set_num_threads(1)
    return Workload(
        ImageIndices(), TrainingStep(device),
        {"collate_fn": partial(collate_images, delay=delay), "drop_last": True},
    )
