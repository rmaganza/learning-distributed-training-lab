#!/usr/bin/env python3
"""
Run FSDP (Fully Sharded Data Parallel) training.

Launch with torchrun for multi-GPU:
  torchrun --nproc_per_node=N python scripts/run_fsdp.py [--config configs/fsdp.yaml]

Requires distributed process group (use torchrun).
"""

import argparse
from pathlib import Path

from torch.utils.data import DataLoader

from distributed_training_lab.configs import (
    config_to_transformer_config,
    get_strategy_config,
    get_training_params,
    load_yaml_config,
    write_benchmark_output,
)
from distributed_training_lab.distributed import (
    cleanup_process_group,
    get_rank,
    get_world_size,
    setup_process_group,
)
from distributed_training_lab.distributed.fsdp_trainer import FSDPTrainer
from distributed_training_lab.models import TransformerLM
from distributed_training_lab.trainers import SyntheticLMDataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FSDP training")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parent.parent / "configs" / "fsdp.yaml",
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--benchmark-output",
        type=Path,
        default=None,
        help="Path to write benchmark metrics JSON",
    )
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    model_config = config_to_transformer_config(cfg)
    params = get_training_params(cfg)
    strategy_cfg = get_strategy_config(cfg)

    setup_process_group()

    rank = get_rank()
    world_size = get_world_size()

    dataset = SyntheticLMDataset(
        vocab_size=model_config.vocab_size,
        seq_len=params["seq_len"],
        batch_size=params["batch_size"],
        num_batches=params["num_batches"],
        rank=rank,
        world_size=world_size,
    )
    dataloader = DataLoader(dataset, batch_size=None)

    model = TransformerLM(model_config)
    trainer = FSDPTrainer(
        model,
        dataloader,
        use_mixed_precision=strategy_cfg.get("use_mixed_precision", True),
        log_interval=params["log_interval"],
    )

    last_log = None
    for log in trainer.train(max_steps=params["max_steps"]):
        last_log = log
        if rank == 0:
            print(
                f"step {log['step']}: loss={log['loss']:.4f} "
                f"tokens/sec={log.get('tokens_per_sec', 0):.0f}"
            )

    if args.benchmark_output and last_log and rank == 0:
        write_benchmark_output(args.benchmark_output, "fsdp", last_log)

    cleanup_process_group()
    if rank == 0:
        print("FSDP training complete.")


if __name__ == "__main__":
    main()
