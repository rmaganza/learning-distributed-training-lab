"""Training logic and trainer implementations."""

from .base_trainer import BaseTrainer, _get_device
from .data import SyntheticLMDataset
from .single_gpu_trainer import SingleGPUTrainer, create_single_gpu_trainer

__all__ = [
    "BaseTrainer",
    "SingleGPUTrainer",
    "create_single_gpu_trainer",
    "SyntheticLMDataset",
    "_get_device",
]
