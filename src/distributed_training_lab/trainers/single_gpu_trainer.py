"""
Single GPU trainer for language modeling.
Uses CUDA when available, with graceful fallback to CPU (e.g., on Mac).
"""

from typing import Any

import torch
from torch.utils.data import DataLoader

from .base_trainer import BaseTrainer, _get_device
from .data import SyntheticLMDataset


class SingleGPUTrainer(BaseTrainer):
    """
    Single GPU (or CPU) trainer with AdamW optimizer and synthetic data.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        train_dataloader: DataLoader,
        *,
        lr: float = 3e-4,
        weight_decay: float = 0.01,
        device: torch.device | None = None,
        **kwargs: Any,
    ) -> None:
        self.lr = lr
        self.weight_decay = weight_decay
        super().__init__(
            model,
            train_dataloader,
            device=device or _get_device(),
            **kwargs,
        )

    def _create_optimizer(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )


def create_single_gpu_trainer(
    model: torch.nn.Module,
    *,
    batch_size: int = 8,
    seq_len: int = 128,
    vocab_size: int = 50257,
    num_batches: int = 1000,
    lr: float = 3e-4,
    **kwargs: Any,
) -> SingleGPUTrainer:
    """Factory to create a SingleGPUTrainer with synthetic data."""
    dataset = SyntheticLMDataset(
        vocab_size=vocab_size,
        seq_len=seq_len,
        batch_size=batch_size,
        num_batches=num_batches,
        rank=0,
        world_size=1,
    )
    dataloader = DataLoader(dataset, batch_size=None)
    return SingleGPUTrainer(model, dataloader, lr=lr, **kwargs)
