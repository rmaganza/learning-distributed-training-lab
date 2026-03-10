"""
DeepSpeed ZeRO trainer.

Uses DeepSpeed for ZeRO optimization (ZeRO-2 or ZeRO-3). ZeRO-2 partitions
optimizer states and gradients; ZeRO-3 also partitions model parameters.
Returns metrics compatible with benchmark script.
"""

from pathlib import Path
from typing import Any

import deepspeed
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from distributed_training_lab.trainers.base_trainer import BaseTrainer


def _load_config(path: Path) -> dict[str, Any]:
    """Load config from YAML file."""
    from distributed_training_lab.configs import load_yaml_config

    return load_yaml_config(path)


def get_ds_config(
    zero_stage: int = 2,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Get DeepSpeed config for ZeRO-2 or ZeRO-3.

    Args:
        zero_stage: 2 for optimizer+gradient partitioning, 3 for +parameter partitioning.
        config_path: Optional path to YAML config file. If None, uses built-in configs.

    Returns:
        DeepSpeed config dict.
    """
    if config_path is not None:
        path = Path(config_path)
        if path.exists():
            return _load_config(path)
        raise FileNotFoundError(f"DeepSpeed config not found: {config_path}")

    config_dir = Path(__file__).parent
    for ext in (".yaml", ".yml"):
        if zero_stage == 2:
            config_file = config_dir / f"ds_config_zero2{ext}"
        else:
            config_file = config_dir / f"ds_config_zero3{ext}"
        if config_file.exists():
            return _load_config(config_file)

    raise FileNotFoundError(
        f"No DeepSpeed config found for ZeRO stage {zero_stage} "
        f"(looked for ds_config_zero{zero_stage}.yaml)"
    )


class DeepSpeedTrainer(BaseTrainer):
    """
    DeepSpeed ZeRO trainer. Supports ZeRO-2 (optimizer state partitioning) and
    ZeRO-3 (optimizer + parameter partitioning). Returns metrics compatible
    with benchmark script.
    """

    def __init__(
        self,
        model: nn.Module,
        train_dataloader: DataLoader,
        *,
        zero_stage: int = 2,
        ds_config: str | Path | dict | None = None,
        use_profiler: bool = False,
        profiler_activities: tuple | None = None,
        profiler_schedule: Any | None = None,
        log_interval: int = 10,
        device: torch.device | None = None,
    ) -> None:
        self.zero_stage = zero_stage
        self._use_deepspeed = False

        if not torch.distributed.is_initialized():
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

        if ds_config is None:
            config = get_ds_config(zero_stage=zero_stage)
        elif isinstance(ds_config, dict):
            config = ds_config
        else:
            config = get_ds_config(config_path=ds_config)

        self.model_engine, self.optimizer, _, _ = deepspeed.initialize(
            model=model,
            model_parameters=model.parameters(),
            config=config,
        )
        self.model = self.model_engine
        self._use_deepspeed = True
        self.global_step = 0
        self.epoch = 0

    def _create_optimizer(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(self.model.parameters(), lr=1e-4)

    def train_step(self, batch: Any) -> torch.Tensor:
        """Single training step with DeepSpeed engine."""
        input_ids, targets = self._get_batch(batch)
        input_ids = input_ids.to(self.device, non_blocking=True)
        targets = targets.to(self.device, non_blocking=True)

        logits = self.model(input_ids)
        loss = self.compute_loss(logits, targets, batch)
        self.model.backward(loss)
        self.model.step()
        return loss.detach()
