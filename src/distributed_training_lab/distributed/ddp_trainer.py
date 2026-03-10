"""
Data Parallel (DDP) trainer using torch.distributed and DistributedDataParallel.
Supports single-process fallback when world_size=1.
"""

import os
from typing import Any

import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from ..trainers.base_trainer import BaseTrainer, _get_device
from ..trainers.data import SyntheticLMDataset
from .process_group import get_rank, get_world_size, is_distributed


class DDPTrainer(BaseTrainer):
    """
    Data Parallel trainer using DistributedDataParallel.
    When world_size=1, runs as single GPU (no DDP wrapper, no process group).
    """

    def __init__(
        self,
        model: nn.Module,
        train_dataloader: DataLoader,
        *,
        lr: float = 3e-4,
        weight_decay: float = 0.01,
        device: torch.device | None = None,
        use_ddp: bool = True,
        **kwargs: Any,
    ) -> None:
        self.lr = lr
        self.weight_decay = weight_decay
        self.use_ddp = use_ddp and is_distributed() and get_world_size() > 1
        self._ddp_model: nn.Module | None = None

        device = device or _get_device()
        if self.use_ddp and torch.cuda.is_available():
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            device = torch.device(f"cuda:{local_rank}")

        super().__init__(model, train_dataloader, device=device, **kwargs)

        if self.use_ddp:
            self._ddp_model = DDP(
                self.model,
                device_ids=[device.index] if device.type == "cuda" else None,
            )
            self.model = self._ddp_model

    def _create_optimizer(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )


def create_ddp_trainer(
    model: nn.Module,
    *,
    batch_size: int = 8,
    seq_len: int = 128,
    vocab_size: int = 50257,
    num_batches: int = 1000,
    lr: float = 3e-4,
    use_distributed_sampler: bool = False,
    dataset: torch.utils.data.Dataset | None = None,
    **kwargs: Any,
) -> DDPTrainer:
    """
    Factory to create a DDPTrainer.
    Uses synthetic data with rank-based offset by default.
    """
    rank = get_rank()
    world_size = get_world_size()

    if dataset is None:
        dataset = SyntheticLMDataset(
            vocab_size=vocab_size,
            seq_len=seq_len,
            batch_size=batch_size,
            num_batches=num_batches,
            rank=rank,
            world_size=world_size,
        )
        dataloader = DataLoader(dataset, batch_size=None)
    else:
        sampler = None
        if use_distributed_sampler and is_distributed() and world_size > 1:
            sampler = DistributedSampler(dataset, shuffle=True)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            shuffle=sampler is None,
            drop_last=True,
        )

    return DDPTrainer(model, dataloader, lr=lr, **kwargs)
