#!/usr/bin/env python3
"""
Run single GPU training experiment.

Usage:
  python scripts/run_single_gpu.py [--config configs/single_gpu.yaml]
  python scripts/run_single_gpu.py --config configs/single_gpu.yaml --benchmark-output results.json
"""

import argparse
from pathlib import Path

from distributed_training_lab.configs import (
    config_to_transformer_config,
    get_training_params,
    load_yaml_config,
    write_benchmark_output,
)
from distributed_training_lab.models import TransformerLM
from distributed_training_lab.trainers.single_gpu_trainer import create_single_gpu_trainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single GPU training")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parent.parent / "configs" / "single_gpu.yaml",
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

    model = TransformerLM(model_config)
    trainer = create_single_gpu_trainer(
        model,
        batch_size=params["batch_size"],
        seq_len=params["seq_len"],
        vocab_size=model_config.vocab_size,
        num_batches=params["num_batches"],
        lr=params["lr"],
        log_interval=params["log_interval"],
    )

    last_log = None
    for log in trainer.train(max_steps=params["max_steps"]):
        last_log = log
        print(
            f"step {log['step']}: loss={log['loss']:.4f} "
            f"tokens/sec={log.get('tokens_per_sec', 0):.0f}"
        )

    if args.benchmark_output and last_log:
        write_benchmark_output(args.benchmark_output, "single_gpu", last_log)

    print("Single GPU training complete.")


if __name__ == "__main__":
    main()
