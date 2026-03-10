#!/usr/bin/env python3
"""
Run full benchmark comparison across all training strategies.

Runs single GPU, DDP, FSDP, DeepSpeed ZeRO-2, and DeepSpeed ZeRO-3,
then saves aggregated results to experiments/results/.

Usage:
  python scripts/run_benchmark.py [--config-dir configs] [--output-dir experiments/results]
  python scripts/run_benchmark.py --strategies single_gpu ddp  # run subset only
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def get_project_root() -> Path:
    """Project root (parent of scripts/)."""
    return Path(__file__).resolve().parent.parent


def run_single_gpu(config_path: Path, output_path: Path, num_gpus: int = 1) -> dict | None:
    """Run single GPU benchmark (in-process)."""
    cmd = [
        sys.executable,
        str(get_project_root() / "scripts" / "run_single_gpu.py"),
        "--config",
        str(config_path),
        "--benchmark-output",
        str(output_path),
    ]
    result = subprocess.run(cmd, cwd=get_project_root())
    if result.returncode != 0:
        return None
    if output_path.exists():
        with open(output_path) as f:
            return json.load(f)
    return None


def run_distributed(
    script_name: str,
    config_path: Path,
    output_path: Path,
    num_gpus: int = 1,
) -> dict | None:
    """Run distributed strategy via torchrun."""
    script_path = get_project_root() / "scripts" / script_name
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        f"--nproc_per_node={num_gpus}",
        str(script_path),
        "--config",
        str(config_path),
        "--benchmark-output",
        str(output_path),
    ]
    result = subprocess.run(cmd, cwd=get_project_root())
    if result.returncode != 0:
        return None
    if output_path.exists():
        with open(output_path) as f:
            return json.load(f)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full benchmark comparison")
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=get_project_root() / "configs",
        help="Directory containing YAML configs",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=get_project_root() / "experiments" / "results",
        help="Directory to save benchmark results",
    )
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=1,
        help="Number of GPUs for distributed strategies (default: 1)",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["single_gpu", "ddp", "fsdp", "deepspeed_zero2", "deepspeed_zero3"],
        choices=["single_gpu", "ddp", "fsdp", "deepspeed_zero2", "deepspeed_zero3"],
        help="Strategies to benchmark",
    )
    args = parser.parse_args()

    config_dir = args.config_dir
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    benchmarks = {
        "single_gpu": (
            "run_single_gpu.py",
            config_dir / "single_gpu.yaml",
            lambda: run_single_gpu(config_dir / "single_gpu.yaml", output_dir / "single_gpu.json"),
        ),
        "ddp": (
            "run_ddp.py",
            config_dir / "ddp.yaml",
            lambda: run_distributed(
                "run_ddp.py",
                config_dir / "ddp.yaml",
                output_dir / "ddp.json",
                args.num_gpus,
            ),
        ),
        "fsdp": (
            "run_fsdp.py",
            config_dir / "fsdp.yaml",
            lambda: run_distributed(
                "run_fsdp.py",
                config_dir / "fsdp.yaml",
                output_dir / "fsdp.json",
                args.num_gpus,
            ),
        ),
        "deepspeed_zero2": (
            "run_deepspeed.py",
            config_dir / "deepspeed_zero2.yaml",
            lambda: run_distributed(
                "run_deepspeed.py",
                config_dir / "deepspeed_zero2.yaml",
                output_dir / "deepspeed_zero2.json",
                args.num_gpus,
            ),
        ),
        "deepspeed_zero3": (
            "run_deepspeed.py",
            config_dir / "deepspeed_zero3.yaml",
            lambda: run_distributed(
                "run_deepspeed.py",
                config_dir / "deepspeed_zero3.yaml",
                output_dir / "deepspeed_zero3.json",
                args.num_gpus,
            ),
        ),
    }

    results = {}
    for name in args.strategies:
        if name not in benchmarks:
            continue
        _, config_path, run_fn = benchmarks[name]
        if not config_path.exists():
            print(f"Skipping {name}: config not found at {config_path}")
            continue
        print(f"\n{'=' * 60}")
        print(f"Running benchmark: {name}")
        print(f"{'=' * 60}")
        data = run_fn()
        if data:
            results[name] = data
            loss = data.get("loss", 0)
            tps = data.get("tokens_per_sec", 0)
            print(f"  ✓ {name}: loss={loss:.4f} tokens/sec={tps:.0f}")
        else:
            print(f"  ✗ {name}: failed")
            results[name] = {"error": "run failed"}

    # Save aggregated results
    summary = {
        "timestamp": datetime.now().isoformat(),
        "num_gpus": args.num_gpus,
        "strategies": list(results.keys()),
        "results": results,
    }
    summary_path = output_dir / "benchmark_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"Benchmark complete. Results saved to {output_dir}")
    print(f"Summary: {summary_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
