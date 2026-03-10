# Experiment Results Summary

This document summarizes benchmark results from the Distributed Training Lab. Results depend on hardware (GPU type, count) and configuration.

## Benchmark Setup

- **Model:** Configurable transformer. Run scripts use configs (e.g. 6 layers, 256 d_model). The `compare` benchmark uses a smaller model (2 layers, 64 d_model) for quick iteration.
- **Task:** Next-token prediction (language modeling) on synthetic data
- **Metrics:** tokens/sec, max_allocated_gb, step_time_sec, loss

## Example Results (Mac M2 / CPU)

On systems without CUDA (e.g., Mac M2), **single_gpu**, **DDP**, and **FSDP** run on CPU (gloo backend). DeepSpeed requires CUDA.

| Strategy   | tokens/sec | max_alloc_gb | step_time_sec | loss   |
|------------|------------|--------------|---------------|--------|
| single_gpu | ~39,000    | N/A          | ~0.03         | ~6.9   |
| ddp (2 proc)| ~30,000   | N/A          | ~0.03         | ~6.9   |
| fsdp (2 proc)| ~32,000  | N/A          | ~0.03         | ~6.9   |

*Note: `max_alloc_gb` is N/A on CPU. DDP/FSDP on CPU add communication overhead; single process is often faster for small models.*

## Example Results (Single NVIDIA GPU)

With one CUDA GPU, all strategies run in single-process mode. DDP/FSDP/ZeRO add overhead without parallelism:

| Strategy        | tokens/sec | max_alloc_gb | step_time_sec | loss   |
|-----------------|------------|--------------|---------------|--------|
| single_gpu      | ~15,000    | ~0.5         | ~0.07         | ~10.5  |
| ddp             | ~14,500    | ~0.5         | ~0.07         | ~10.5  |
| fsdp            | ~12,000    | ~0.3         | ~0.09         | ~10.5  |
| deepspeed_zero2 | ~14,000    | ~0.4         | ~0.07         | ~10.5  |
| deepspeed_zero3 | ~10,000    | ~0.25        | ~0.10         | ~10.5  |

*Values are illustrative. Run benchmarks on your hardware for accurate numbers.*

## Multi-GPU (2–8 GPUs)

With multiple GPUs:

- **DDP:** Throughput scales roughly linearly with GPU count (batch size × N)
- **FSDP / ZeRO-3:** Memory per GPU drops, allowing larger per-GPU batch sizes
- **ZeRO-2:** Good balance; often similar speed to DDP with lower memory

## Reproducing Results

```bash
# Single GPU benchmark (works on Mac/CPU)
uv run distributed-training-lab --strategy single_gpu --steps 50

# DDP and FSDP on CPU with 2 processes
uv run distributed-training-lab --strategy ddp --nproc 2 --steps 20
uv run distributed-training-lab --strategy fsdp --nproc 2 --steps 20

# All strategies, save to experiments/results
uv run distributed-training-lab --strategy all --nproc 2 --output-dir experiments/results --steps 20

# Or use run_benchmark.py (invokes run_*.py scripts; GPU recommended)
uv run python scripts/run_benchmark.py --output-dir experiments/results
uv run python scripts/run_benchmark.py --strategies single_gpu ddp fsdp --num-gpus 2  # 2 processes on CPU or 2 GPUs
```

## Results Location

Benchmark outputs are written to:

- `experiments/results/benchmark_summary.json` — Aggregated results
- `experiments/results/single_gpu.json`, `ddp.json`, etc. — Per-strategy metrics

## Profiler Integration

To profile a run:

```python
trainer = create_single_gpu_trainer(model, ..., use_profiler=True)
# Traces saved to ./profiler_logs/
```

```bash
uv run tensorboard --logdir=./profiler_logs
```

Use the profiler to compare:

- Time in forward vs backward vs optimizer step
- Communication time (all-reduce, all-gather) in distributed runs
- GPU utilization and memory allocation patterns
