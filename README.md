# Distributed Training Lab

Personal lab for learning distributed transformer training. Benchmarks **DDP**, **FSDP**, and **DeepSpeed ZeRO** — run experiments, compare strategies, and internalize the tradeoffs.

## What I'm Learning

- **Why** distributed training matters — memory and compute bottlenecks when scaling models
- **How** each strategy works — data parallelism vs sharding, communication patterns
- **When** to use which — DDP for speed, FSDP/ZeRO for memory
- **How to** run and benchmark — reproducible experiments on CPU or GPU

## Prerequisites

- Python 3.10+
- Basic PyTorch and transformer familiarity
- No GPU required — DDP and FSDP run on Mac/CPU via gloo

## Quick Start

```bash
uv sync

# Run a single-GPU baseline (works on Mac/CPU)
uv run distributed-training-lab --strategy single_gpu --steps 20

# Run DDP with 2 processes — see gradient synchronization in action
uv run distributed-training-lab --strategy ddp --nproc 2 --steps 20

# Run FSDP with 2 processes — compare to DDP
uv run distributed-training-lab --strategy fsdp --nproc 2 --steps 20

# Compare all strategies and save results
uv run distributed-training-lab --strategy all --nproc 2 --output-dir experiments/results --steps 20
```

## Learning Path

### 1. Read the concepts

**[docs/DISTRIBUTED_TRAINING.md](docs/DISTRIBUTED_TRAINING.md)** — Start here. Covers:

- Data parallelism vs model parallelism vs sharding
- How DDP, FSDP, and ZeRO work step-by-step
- Communication patterns (all-reduce, all-gather, reduce-scatter)

### 2. Run the benchmarks

Use the commands above. On CPU, DDP/FSDP add communication overhead — single process is often faster for small models. Expected. Goal is to understand the mechanics.

### 3. Compare tradeoffs

**[docs/TRADEOFFS.md](docs/TRADEOFFS.md)** — Memory vs speed vs complexity:

| Strategy   | Memory per GPU | Speed      | When to use                    |
|-----------|----------------|------------|--------------------------------|
| DDP       | Full model     | Fastest    | Model fits on 1 GPU            |
| FSDP      | ~1/N model     | Slower     | Model too large for 1 GPU      |
| ZeRO-2    | ~1/N opt+grad  | Similar    | Need larger batch size         |
| ZeRO-3    | ~1/N all       | Slowest    | Maximum memory savings         |

### 4. Explore the code

- **`src/distributed_training_lab/distributed/`** — Trainer implementations (DDP, FSDP, DeepSpeed)
- **`src/distributed_training_lab/models/`** — Transformer with SDPA and activation checkpointing
- **`configs/`** — YAML configs per strategy; tweak and re-run

## Key Concepts

| Strategy   | Idea                                      | Communication              |
|-----------|-------------------------------------------|----------------------------|
| **DDP**   | Replicate model, sync gradients            | All-reduce per step        |
| **FSDP**  | Shard params, gather when needed           | All-gather + reduce-scatter|
| **ZeRO-2**| Shard optimizer + gradients               | Reduce-scatter             |
| **ZeRO-3**| Shard params + optimizer + gradients      | All-gather + reduce-scatter|

## Platform Support

| Platform     | Single GPU | DDP | FSDP | DeepSpeed |
|-------------|------------|-----|------|-----------|
| Mac / CPU   | ✅         | ✅ (gloo) | ✅ (gloo) | ❌ |
| Linux + CUDA| ✅         | ✅ (NCCL) | ✅ | ✅ |

## Experiments & Results

**[docs/EXPERIMENT_RESULTS.md](docs/EXPERIMENT_RESULTS.md)** — Example results, how to reproduce, and how to interpret metrics (tokens/sec, memory, loss).

```bash
# Full benchmark, save to experiments/results
uv run distributed-training-lab --strategy all --nproc 2 --output-dir experiments/results --steps 20
```

## Repository Structure

```
distributed-training-lab/
├── configs/              # YAML configs per strategy
├── docs/                 # Learning material (start here)
│   ├── DISTRIBUTED_TRAINING.md   # Concepts
│   ├── TRADEOFFS.md             # Strategy comparison
│   └── EXPERIMENT_RESULTS.md    # Benchmarks
├── scripts/              # run_single_gpu, run_ddp, run_fsdp, run_deepspeed
├── src/distributed_training_lab/
│   ├── distributed/      # DDP, FSDP, DeepSpeed trainers
│   ├── models/           # Transformer (SDPA, activation checkpointing)
│   └── trainers/        # Base trainer, synthetic data
└── tests/
```

## TODO / Next

- [ ] Profile a run — `use_profiler=True`; `uv run tensorboard --logdir=./profiler_logs`
- [ ] Tweak configs and compare memory/speed
- [ ] Multi-GPU on CUDA machine: `uv run torchrun --nproc_per_node=4 scripts/run_ddp.py --config configs/ddp.yaml`

## Environment

```bash
uv sync
# Optional: GPU stats, wandb
uv sync --extra gpu --extra logging
# Dev: tests, lint
uv sync --extra dev
```
