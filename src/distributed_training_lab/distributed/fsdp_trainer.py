"""
Fully Sharded Data Parallel (FSDP) trainer.

Shards model parameters, gradients, and optimizer states across GPUs using
torch.distributed.fsdp. Uses transformer layer auto-wrap policy and mixed precision.
Falls back to single-GPU training when distributed is not available.
"""

import functools
from contextlib import nullcontext
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from distributed_training_lab.trainers.base_trainer import BaseTrainer

try:
    from distributed_training_lab.models import TransformerBlock

    _DEFAULT_TRANSFORMER_LAYER_CLS: set[type[nn.Module]] = {TransformerBlock}
except ImportError:
    _DEFAULT_TRANSFORMER_LAYER_CLS = set()

_DISTRIBUTED_AVAILABLE = False
_FSDP_AVAILABLE = False
try:
    if torch.distributed.is_available():
        torch.distributed.init_process_group  # type: ignore[attr-defined]
        _DISTRIBUTED_AVAILABLE = True
except (ImportError, AttributeError):
    pass

if _DISTRIBUTED_AVAILABLE:
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
        from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

        _FSDP_AVAILABLE = True
    except ImportError:
        pass


def _is_distributed_ready() -> bool:
    """Check if we can use FSDP (distributed initialized and FSDP available)."""
    return _FSDP_AVAILABLE and torch.distributed.is_initialized() and torch.cuda.is_available()


class FSDPTrainer(BaseTrainer):
    """
    FSDP trainer that shards model parameters, gradients, and optimizer states
    across GPUs. Uses transformer layer auto-wrap policy and optional mixed precision.
    Falls back to single-GPU training when distributed is not available.
    """

    def __init__(
        self,
        model: nn.Module,
        train_dataloader: DataLoader,
        *,
        transformer_layer_cls: set[type[nn.Module]] | None = None,
        use_mixed_precision: bool = True,
        use_profiler: bool = False,
        profiler_activities: tuple | None = None,
        profiler_schedule: Any | None = None,
        log_interval: int = 10,
        device: torch.device | None = None,
    ) -> None:
        self.use_mixed_precision = use_mixed_precision and torch.cuda.is_available()
        self.transformer_layer_cls = transformer_layer_cls or _DEFAULT_TRANSFORMER_LAYER_CLS
        self._use_fsdp = _is_distributed_ready()

        if not self._use_fsdp:
            device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
            super().__init__(
                model=model,
                train_dataloader=train_dataloader,
                use_profiler=use_profiler,
                profiler_activities=profiler_activities,
                profiler_schedule=profiler_schedule,
                log_interval=log_interval,
                device=device,
            )
            return

        self._init_distributed_attrs(
            model,
            train_dataloader,
            use_profiler=use_profiler,
            profiler_activities=profiler_activities,
            profiler_schedule=profiler_schedule,
            log_interval=log_interval,
            device=device,
        )

        if self.transformer_layer_cls:
            auto_wrap_policy = functools.partial(
                transformer_auto_wrap_policy,
                transformer_layer_cls=self.transformer_layer_cls,
            )
        else:
            auto_wrap_policy = None

        mixed_precision = None
        if self.use_mixed_precision:
            mixed_precision = MixedPrecision(
                param_dtype=torch.float16,
                reduce_dtype=torch.float16,
                buffer_dtype=torch.float16,
            )

        torch.cuda.set_device(self.device)
        self.model = FSDP(
            model,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            auto_wrap_policy=auto_wrap_policy,
            mixed_precision=mixed_precision,
            device_id=self.device,
            use_orig_params=True,
        )

        self.optimizer = self._create_optimizer()
        self.global_step = 0
        self.epoch = 0

    def _create_optimizer(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(self.model.parameters(), lr=1e-4)

    def train_step(self, batch: Any) -> torch.Tensor:
        """Single training step with optional AMP."""
        input_ids, targets = self._get_batch(batch)
        input_ids = input_ids.to(self.device, non_blocking=True)
        targets = targets.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)

        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.float16)
            if self.use_mixed_precision and hasattr(torch.amp, "autocast")
            else nullcontext()
        )
        with amp_ctx:
            logits = self.model(input_ids)
            loss = self.compute_loss(logits, targets, batch)

        loss.backward()
        self.optimizer.step()
        return loss.detach()
