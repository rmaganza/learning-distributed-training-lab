"""
Shared process group utilities for distributed training.

Used by DDP, FSDP, and DeepSpeed. Call setup_process_group() before creating
any distributed trainer; call cleanup_process_group() when done.
"""

import os

import torch
import torch.distributed as dist


def is_distributed() -> bool:
    """Return True if running in a distributed context."""
    return dist.is_initialized()


def get_rank() -> int:
    """Return current process rank. Returns 0 if not distributed."""
    return dist.get_rank() if dist.is_initialized() else 0


def get_world_size() -> int:
    """Return world size. Returns 1 if not distributed."""
    return dist.get_world_size() if dist.is_initialized() else 1


def setup_process_group(
    backend: str = "nccl" if torch.cuda.is_available() else "gloo",
) -> None:
    """Initialize the distributed process group. Call from each process."""
    if "RANK" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)


def cleanup_process_group() -> None:
    """Destroy the distributed process group."""
    if dist.is_initialized():
        dist.destroy_process_group()
