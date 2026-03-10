"""Shared synthetic datasets for language modeling."""

from typing import Any

import torch
from torch.utils.data import IterableDataset


class SyntheticLMDataset(IterableDataset):
    """
    Synthetic dataset for language modeling. Yields batches of (input_ids, targets).
    Supports rank/world_size for distributed training (each rank sees different data).
    """

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        batch_size: int,
        num_batches: int = 1000,
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.num_batches = num_batches
        self.seed = seed
        self.rank = rank
        self.world_size = world_size

    def __iter__(self) -> Any:
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            seed = self.seed + worker_info.id + self.rank * 10000
        else:
            seed = self.seed + self.rank * 10000
        rng = torch.Generator().manual_seed(seed)
        for _ in range(self.num_batches):
            input_ids = torch.randint(
                1, self.vocab_size, (self.batch_size, self.seq_len), generator=rng
            )
            targets = torch.zeros_like(input_ids, dtype=torch.long)
            targets[:, :-1] = input_ids[:, 1:]
            yield {"input_ids": input_ids, "targets": targets}
