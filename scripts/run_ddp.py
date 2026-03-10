#!/usr/bin/env python3
"""
Run DDP (Distributed Data Parallel) training.

Launch with torchrun for multi-GPU:
  torchrun --nproc_per_node=N python scripts/run_ddp.py [--config configs/ddp.yaml]

When N=1, runs as single GPU (DDP fallback).
"""

import argparse
from pathlib import Path

import torch

from distributed_training_lab.configs import (
    config_to_transformer_config,
    get_strategy_config,
    get_training_params,
    load_yaml_config,
    write_benchmark_output,
)
from distributed_training_lab.distributed import (
    cleanup_process_group,
    create_ddp_trainer,
    get_rank,
    setup_process_group,
)
from distributed_training_lab.models import TransformerLM


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DDP training")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parent.parent / "configs" / "ddp.yaml",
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

    backend = strategy_cfg.get("backend", "nccl" if torch.cuda.is_available() else "gloo")
    if not torch.cuda.is_available():
        backend = "gloo"  # NCCL requires CUDA
    setup_process_group(backend=backend)

    rank = get_rank()

    model = TransformerLM(model_config)
    trainer = create_ddp_trainer(
        model,
        batch_size=params["batch_size"],
        seq_len=params["seq_len"],
        vocab_size=model_config.vocab_size,
        num_batches=params["num_batches"],
        lr=params["lr"],
        use_distributed_sampler=strategy_cfg.get("use_distributed_sampler", False),
        log_interval=params["log_interval"],
    )

    last_log = None
    for log in trainer.train(max_steps=params["max_steps"]):
        last_log = log
        print(
            f"step {log['step']}: loss={log['loss']:.4f} "
            f"tokens/sec={log.get('tokens_per_sec', 0):.0f}"
        )

    if args.benchmark_output and last_log and rank == 0:
        write_benchmark_output(args.benchmark_output, "ddp", last_log)

    cleanup_process_group()
    print("DDP training complete.")
