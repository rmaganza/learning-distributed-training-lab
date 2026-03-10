"""
Base trainer class with training loop, logging, profiling, and throughput tracking.
"""

import time
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import nullcontext
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def _get_device() -> torch.device:
    """Get best available device: CUDA if available, else CPU (graceful Mac fallback)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _get_memory_stats() -> dict[str, float]:
    """Get GPU memory stats when available; return empty dict on CPU/Mac."""
    if not torch.cuda.is_available():
        return {}
    return {
        "allocated_gb": torch.cuda.memory_allocated() / 1e9,
        "reserved_gb": torch.cuda.memory_reserved() / 1e9,
        "max_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
    }


def _profiler_context(
    use_profiler: bool,
    activities: tuple,
    schedule: Any,
    output_dir: str = "./profiler_logs",
):
    """Centralized profiler context. Use as context manager around training loop."""
    if not use_profiler:
        return nullcontext()
    return torch.profiler.profile(
        activities=activities,
        schedule=schedule,
        on_trace_ready=torch.profiler.tensorboard_trace_handler(output_dir),
    )


def _default_profiler_activities() -> tuple:
    """Default profiler activities (CPU, CUDA if available)."""
    if torch.cuda.is_available():
        return (torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA)
    return (torch.profiler.ProfilerActivity.CPU,)


def _default_profiler_schedule() -> Any:
    """Default profiler schedule."""
    return torch.profiler.schedule(wait=1, warmup=2, active=3, repeat=1)


def _default_get_batch(batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract input_ids and targets from batch. Handles dict or tuple."""
    if isinstance(batch, (tuple, list)):
        return batch[0], batch[1]
    input_ids = batch["input_ids"]
    targets = batch.get("targets", batch.get("labels", input_ids))
    return input_ids, targets


def _default_compute_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    batch: Any,
    ignore_index: int = 0,
) -> torch.Tensor:
    """Cross-entropy loss for language modeling (next-token prediction)."""
    logits_flat = logits.view(-1, logits.size(-1))
    targets_flat = targets.view(-1)
    return torch.nn.functional.cross_entropy(
        logits_flat, targets_flat, ignore_index=ignore_index, reduction="mean"
    )


class BaseTrainer(ABC):
    """
    Abstract base trainer with step counting, loss logging, optional profiling,
    GPU memory tracking, and throughput calculation.
    """

    def __init__(
        self,
        model: nn.Module,
        train_dataloader: DataLoader,
        *,
        use_profiler: bool = False,
        profiler_activities: tuple | None = None,
        profiler_schedule: Any | None = None,
        log_interval: int = 10,
        device: torch.device | None = None,
    ) -> None:
        self.model = model
        self.train_dataloader = train_dataloader
        self.use_profiler = use_profiler
        self.profiler_activities = profiler_activities or _default_profiler_activities()
        self.profiler_schedule = profiler_schedule or _default_profiler_schedule()
        self.log_interval = log_interval
        self.device = device or _get_device()

        self.model = self.model.to(self.device)
        self.optimizer = self._create_optimizer()
        self.global_step = 0
        self.epoch = 0

    def _init_distributed_attrs(
        self,
        model: nn.Module,
        train_dataloader: DataLoader,
        *,
        use_profiler: bool = False,
        profiler_activities: tuple | None = None,
        profiler_schedule: Any | None = None,
        log_interval: int = 10,
        device: torch.device | None = None,
    ) -> None:
        """Set common attributes for distributed trainers that bypass super().__init__."""
        self.model = model
        self.train_dataloader = train_dataloader
        self.use_profiler = use_profiler
        self.profiler_activities = profiler_activities or _default_profiler_activities()
        self.profiler_schedule = profiler_schedule or _default_profiler_schedule()
        self.log_interval = log_interval
        self.device = device or torch.device(f"cuda:{torch.distributed.get_rank()}")

    @abstractmethod
    def _create_optimizer(self) -> torch.optim.Optimizer:
        """Create and return the optimizer. Must be implemented by subclasses."""
        ...

    def _get_batch(self, batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract input_ids and targets from batch. Override for custom batch format."""
        return _default_get_batch(batch)

    def compute_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        batch: Any,
    ) -> torch.Tensor:
        """Compute loss from model output and targets. Override for custom loss."""
        return _default_compute_loss(logits, targets, batch)

    def train_step(self, batch: Any) -> torch.Tensor:
        """Single training step. Override if needed for custom behavior."""
        input_ids, targets = self._get_batch(batch)
        input_ids = input_ids.to(self.device, non_blocking=True)
        targets = targets.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)
        logits = self.model(input_ids)
        loss = self.compute_loss(logits, targets, batch)
        loss.backward()
        self.optimizer.step()

        return loss.detach()

    def _count_tokens(self, batch: Any) -> int:
        """Count tokens in batch for throughput calculation. Override if batch format differs."""
        input_ids, _ = self._get_batch(batch)
        return input_ids.numel()

    def train(
        self,
        max_steps: int | None = None,
        max_epochs: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """
        Training loop. Yields log dicts at each step.
        Stops when max_steps or max_epochs is reached (whichever comes first).
        """
        if max_steps is None and max_epochs is None:
            max_epochs = 1

        dataloader_iter = iter(self.train_dataloader)
        tokens_seen = 0
        use_cuda_events = torch.cuda.is_available()
        step_start = torch.cuda.Event(enable_timing=True) if use_cuda_events else None
        step_end = torch.cuda.Event(enable_timing=True) if use_cuda_events else None

        profiler_ctx = _profiler_context(
            self.use_profiler,
            self.profiler_activities,
            self.profiler_schedule,
        )

        with profiler_ctx as prof:
            while True:
                if max_steps is not None and self.global_step >= max_steps:
                    break
                if max_epochs is not None and self.epoch >= max_epochs:
                    break

                try:
                    batch = next(dataloader_iter)
                except StopIteration:
                    self.epoch += 1
                    dataloader_iter = iter(self.train_dataloader)
                    batch = next(dataloader_iter)

                if use_cuda_events:
                    torch.cuda.synchronize()
                    step_start.record()

                t0 = time.perf_counter()
                loss = self.train_step(batch)
                tokens = self._count_tokens(batch)
                tokens_seen += tokens
                self.global_step += 1

                if use_cuda_events and step_start is not None and step_end is not None:
                    step_end.record()
                    torch.cuda.synchronize()
                    step_time_sec = step_start.elapsed_time(step_end) / 1000.0
                else:
                    step_time_sec = time.perf_counter() - t0

                log_dict: dict[str, Any] = {
                    "step": self.global_step,
                    "epoch": self.epoch,
                    "loss": loss.item(),
                    "tokens": tokens,
                    "tokens_seen": tokens_seen,
                }

                if step_time_sec is not None and step_time_sec > 0:
                    log_dict["tokens_per_sec"] = tokens / step_time_sec
                    log_dict["step_time_sec"] = step_time_sec

                mem_stats = _get_memory_stats()
                log_dict.update(mem_stats)

                if self.use_profiler and prof is not None:
                    prof.step()

                if self.global_step % self.log_interval == 0:
                    yield log_dict
