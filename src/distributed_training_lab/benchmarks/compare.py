#!/usr/bin/env python3
"""
Benchmark script comparing training strategies: single_gpu, ddp, fsdp, deepspeed_zero2, deepspeed_zero3.

Runs each strategy with the same model config and batch size for fair comparison.
Collects: tokens_per_sec, max_allocated_gb, step_time_sec, loss.
Handles Mac/CPU fallback gracefully when CUDA is not available.

Usage:
  python -m distributed_training_lab.benchmarks.compare [OPTIONS]
  torchrun --nproc_per_node=1 -m distributed_training_lab.benchmarks.compare --strategy ddp [OPTIONS]

Examples:
  python -m distributed_training_lab.benchmarks.compare --strategy single_gpu --steps 20
  python -m distributed_training_lab.benchmarks.compare --strategy all --steps 10 --batch-size 8
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import Any

# Strategy names
STRATEGIES = ["single_gpu", "ddp", "fsdp", "deepspeed_zero2", "deepspeed_zero3"]
DISTRIBUTED_STRATEGIES = ["ddp", "fsdp", "deepspeed_zero2", "deepspeed_zero3"]
# DDP and FSDP work on CPU with gloo; DeepSpeed requires CUDA
CPU_SUPPORTED_DISTRIBUTED = ["ddp", "fsdp"]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark training strategies with same model and batch size."
    )
    parser.add_argument(
        "--strategy",
        choices=STRATEGIES + ["all"],
        default="all",
        help="Strategy to run, or 'all' for all strategies (default: all)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=20,
        help="Number of training steps (default: 20)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size per device (default: 8)",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=128,
        help="Sequence length (default: 128)",
    )
    parser.add_argument(
        "--output-format",
        choices=["markdown", "text"],
        default="markdown",
        help="Output format for summary table (default: markdown)",
    )
    parser.add_argument(
        "--nproc",
        type=int,
        default=1,
        help="Number of processes for distributed strategies (default: 1)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save per-strategy JSON results and benchmark_summary.json",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def _get_model_config(seq_len: int) -> dict[str, Any]:
    """Small model config for quick benchmarking."""
    return {
        "vocab_size": 1000,
        "d_model": 64,
        "n_heads": 4,
        "n_layers": 2,
        "max_seq_len": seq_len,
    }


def _run_single_gpu(
    steps: int,
    batch_size: int,
    seq_len: int,
) -> dict[str, Any]:
    """Run single GPU strategy in-process."""
    from distributed_training_lab.models import TransformerConfig, TransformerLM
    from distributed_training_lab.trainers import create_single_gpu_trainer

    cfg = _get_model_config(seq_len)
    config = TransformerConfig(**cfg)
    model = TransformerLM(config)

    trainer = create_single_gpu_trainer(
        model,
        batch_size=batch_size,
        seq_len=seq_len,
        vocab_size=cfg["vocab_size"],
        num_batches=steps + 10,
        log_interval=1,
    )

    metrics: dict[str, Any] = {
        "tokens_per_sec": [],
        "max_allocated_gb": [],
        "step_time_sec": [],
        "loss": [],
    }

    for log in trainer.train(max_steps=steps):
        if "tokens_per_sec" in log:
            metrics["tokens_per_sec"].append(log["tokens_per_sec"])
        if "step_time_sec" in log:
            metrics["step_time_sec"].append(log["step_time_sec"])
        if "max_allocated_gb" in log:
            metrics["max_allocated_gb"].append(log["max_allocated_gb"])
        metrics["loss"].append(log["loss"])

    return _aggregate_metrics(metrics)


def _run_distributed_strategy(
    strategy: str,
    steps: int,
    batch_size: int,
    seq_len: int,
    nproc: int,
) -> dict[str, Any]:
    """Run a distributed strategy via subprocess (torchrun)."""
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        f"--nproc_per_node={nproc}",
        "-m",
        "distributed_training_lab.benchmarks.compare",
        "--strategy",
        strategy,
        "--steps",
        str(steps),
        "--batch-size",
        str(batch_size),
        "--seq-len",
        str(seq_len),
        "--worker",
    ]
    env = os.environ.copy()
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    if result.returncode != 0:
        return {
            "error": result.stderr or result.stdout or f"Exit code {result.returncode}",
            "tokens_per_sec": None,
            "max_allocated_gb": None,
            "step_time_sec": None,
            "loss": None,
        }
    # Parse JSON from last line of stdout
    lines = result.stdout.strip().split("\n")
    for line in reversed(lines):
        line = line.strip()
        if line.startswith("BENCHMARK_JSON:"):
            try:
                return json.loads(line.replace("BENCHMARK_JSON:", "", 1))
            except json.JSONDecodeError:
                pass
    return {
        "error": "No metrics in output",
        "tokens_per_sec": None,
        "max_allocated_gb": None,
        "step_time_sec": None,
        "loss": None,
    }


def _aggregate_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Aggregate step metrics into summary."""
    out: dict[str, Any] = {}
    for key in ["tokens_per_sec", "step_time_sec", "max_allocated_gb", "loss"]:
        vals = metrics.get(key, [])
        vals = [v for v in vals if v is not None]
        if not vals:
            out[key] = None
            continue
        if key == "max_allocated_gb":
            out[key] = max(vals) if vals else None
        elif key == "loss":
            out[key] = vals[-1] if vals else None
        else:
            out[key] = sum(vals) / len(vals) if vals else None
    return out


def _run_worker(
    strategy: str,
    steps: int,
    batch_size: int,
    seq_len: int,
) -> dict[str, Any]:
    """Run strategy in current process (invoked by torchrun)."""
    import torch
    from torch.utils.data import DataLoader

    from distributed_training_lab.distributed import (
        cleanup_process_group,
        create_ddp_trainer,
        setup_process_group,
    )
    from distributed_training_lab.distributed.deepspeed_trainer import (
        DeepSpeedTrainer,
        get_ds_config,
    )
    from distributed_training_lab.distributed.fsdp_trainer import FSDPTrainer
    from distributed_training_lab.models import TransformerConfig, TransformerLM
    from distributed_training_lab.trainers import SyntheticLMDataset

    setup_process_group()

    cfg = _get_model_config(seq_len)
    config = TransformerConfig(**cfg)
    model = TransformerLM(config)

    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    base_dataset = SyntheticLMDataset(
        vocab_size=cfg["vocab_size"],
        seq_len=seq_len,
        batch_size=batch_size,
        num_batches=steps + 10,
        rank=rank,
        world_size=world_size,
    )

    # Wrap to add "labels" for FSDP/DeepSpeed compatibility
    class DatasetWithLabels(torch.utils.data.IterableDataset):
        def __init__(self, base):
            self.base = base

        def __iter__(self):
            for batch in self.base:
                batch["labels"] = batch["targets"]
                yield batch

    dataset = DatasetWithLabels(base_dataset)
    dataloader = DataLoader(dataset, batch_size=None)

    metrics: dict[str, Any] = {
        "tokens_per_sec": [],
        "max_allocated_gb": [],
        "step_time_sec": [],
        "loss": [],
    }

    try:
        if strategy == "ddp":
            trainer = create_ddp_trainer(
                model,
                batch_size=batch_size,
                seq_len=seq_len,
                vocab_size=cfg["vocab_size"],
                num_batches=steps + 10,
                log_interval=1,
            )
        elif strategy == "fsdp":
            trainer = FSDPTrainer(model, dataloader, log_interval=1)
        elif strategy == "deepspeed_zero2":
            ds_config = get_ds_config(zero_stage=2)
            ds_config["train_micro_batch_size_per_gpu"] = batch_size
            trainer = DeepSpeedTrainer(
                model, dataloader, zero_stage=2, ds_config=ds_config, log_interval=1
            )
        elif strategy == "deepspeed_zero3":
            ds_config = get_ds_config(zero_stage=3)
            ds_config["train_micro_batch_size_per_gpu"] = batch_size
            trainer = DeepSpeedTrainer(
                model, dataloader, zero_stage=3, ds_config=ds_config, log_interval=1
            )
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        for log in trainer.train(max_steps=steps):
            if "tokens_per_sec" in log:
                metrics["tokens_per_sec"].append(log["tokens_per_sec"])
            if "step_time_sec" in log:
                metrics["step_time_sec"].append(log["step_time_sec"])
            if "max_allocated_gb" in log:
                metrics["max_allocated_gb"].append(log["max_allocated_gb"])
            metrics["loss"].append(log["loss"])
    except Exception as e:
        cleanup_process_group()
        return {
            "error": str(e),
            "tokens_per_sec": None,
            "max_allocated_gb": None,
            "step_time_sec": None,
            "loss": None,
        }

    cleanup_process_group()
    return _aggregate_metrics(metrics)


def _format_value(val: Any) -> str:
    """Format a metric value for display."""
    if val is None:
        return "N/A"
    if isinstance(val, float):
        if val >= 1:
            return f"{val:.2f}"
        return f"{val:.4f}"
    return str(val)


def _print_summary_table(
    results: dict[str, dict[str, Any]],
    output_format: str,
) -> None:
    """Print summary table in markdown or text format."""
    headers = ["Strategy", "tokens/sec", "max_alloc_gb", "step_time_sec", "loss"]
    rows = []
    for strategy, data in results.items():
        err = data.get("error")
        if err:
            rows.append(
                [
                    strategy,
                    "ERROR",
                    f"({err[:40]}...)" if len(err) > 40 else err,
                    "",
                    "",
                ]
            )
        else:
            rows.append(
                [
                    strategy,
                    _format_value(data.get("tokens_per_sec")),
                    _format_value(data.get("max_allocated_gb")),
                    _format_value(data.get("step_time_sec")),
                    _format_value(data.get("loss")),
                ]
            )

    if output_format == "markdown":
        sep = "|"
        print(f"\n{sep} " + f" {sep} ".join(headers) + f" {sep}")
        print(sep + (" --- " + sep) * len(headers))
        for row in rows:
            padded = [str(h)[:12] for h in row[:5]]
            while len(padded) < 5:
                padded.append("")
            print(f"{sep} " + f" {sep} ".join(padded) + f" {sep}")
    else:
        col_widths = [max(len(str(h)), 12) for h in headers]
        for i, row in enumerate(rows):
            for j, cell in enumerate(row[:5]):
                if j < len(col_widths):
                    col_widths[j] = max(col_widths[j], len(str(cell)[:30]))
        fmt = "  ".join([f"{{:<{w}}}" for w in col_widths[:5]])
        print(f"\n{fmt.format(*headers)}")
        print("-" * (sum(col_widths[:5]) + 2 * (len(headers) - 1)))
        for row in rows:
            padded = [str(h)[:30] for h in row[:5]]
            while len(padded) < 5:
                padded.append("")
            print(fmt.format(*padded))


def main() -> None:
    args = _parse_args()

    # Worker mode: run strategy and print JSON (invoked by torchrun)
    if args.worker:
        strategy = args.strategy
        if strategy not in DISTRIBUTED_STRATEGIES:
            print(json.dumps({"error": f"Invalid worker strategy: {strategy}"}))
            sys.exit(1)
        result = _run_worker(
            strategy=strategy,
            steps=args.steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
        )
        # Only rank 0 prints to avoid duplicate output when parsing
        rank = int(os.environ.get("RANK", 0))
        if rank == 0:
            print("BENCHMARK_JSON:" + json.dumps(result))
        return

    # Check CUDA for distributed strategies
    import torch

    cuda_available = torch.cuda.is_available()
    if not cuda_available:
        print("CUDA not available (Mac/CPU). DDP and FSDP will use gloo backend.")
        # DeepSpeed requires CUDA; DDP and FSDP work on CPU with gloo
        if args.strategy in ["deepspeed_zero2", "deepspeed_zero3"]:
            print(f"Skipping {args.strategy} (requires CUDA).")
            sys.exit(0)

    strategies_to_run = [args.strategy] if args.strategy != "all" else STRATEGIES
    # On CPU: exclude DeepSpeed (DDP and FSDP work with gloo)
    if not cuda_available:
        strategies_to_run = [
            s for s in strategies_to_run if s == "single_gpu" or s in CPU_SUPPORTED_DISTRIBUTED
        ]

    results: dict[str, dict[str, Any]] = {}

    for strategy in strategies_to_run:
        print(f"\nRunning {strategy}...", flush=True)
        try:
            if strategy == "single_gpu":
                result = _run_single_gpu(
                    steps=args.steps,
                    batch_size=args.batch_size,
                    seq_len=args.seq_len,
                )
            else:
                result = _run_distributed_strategy(
                    strategy=strategy,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    seq_len=args.seq_len,
                    nproc=args.nproc,
                )
            results[strategy] = result
        except Exception as e:
            results[strategy] = {"error": str(e)}
        status = results[strategy].get("error", "OK")
        print(f"  Done: {status}", flush=True)

    _print_summary_table(results, args.output_format)

    if args.output_dir:
        from datetime import datetime
        from pathlib import Path

        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for strategy, data in results.items():
            path = out_dir / f"{strategy}.json"
            with open(path, "w") as f:
                json.dump({"strategy": strategy, **data}, f, indent=2)
        summary = {
            "timestamp": datetime.now().isoformat(),
            "nproc": args.nproc,
            "strategies": list(results.keys()),
            "results": results,
        }
        with open(out_dir / "benchmark_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nResults saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
