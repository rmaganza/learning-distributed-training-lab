# Tradeoffs: DDP vs FSDP vs ZeRO

This document compares the three main distributed training strategies in terms of memory, speed, complexity, and use cases.

## Summary Table


| Aspect             | DDP        | FSDP            | ZeRO-2         | ZeRO-3         |
| ------------------ | ---------- | --------------- | -------------- | -------------- |
| **Memory/GPU**     | Full model | ~1/N model      | ~1/N opt+grad  | ~1/N all       |
| **Communication**  | Low        | Medium–High     | Medium         | High           |
| **Complexity**     | Low        | Medium          | Low (config)   | Medium         |
| **Speed**          | Fast       | Slower than DDP | Similar to DDP | Slowest        |
| **Max model size** | 1 GPU      | N × GPU memory  | N × GPU memory | N × GPU memory |


---

## Memory

### DDP

- Each GPU holds: **full model + full optimizer state + full gradients + activations**
- Memory per GPU ≈ single-GPU training
- **Bottleneck:** Model must fit on one GPU

### FSDP

- Parameters, gradients, and optimizer states are **sharded** across N GPUs
- Memory per GPU ≈ (model + optimizer + gradients) / N + activations
- **Benefit:** Can train models N× larger than single-GPU capacity
- **Overhead:** All-gather temporaries during forward/backward

### ZeRO-2

- Partitions **optimizer states** and **gradients**
- Parameters remain replicated
- Memory savings: ~4× for Adam (2 optimizer states + gradients)
- **Benefit:** Larger batch sizes or slightly larger models

### ZeRO-3

- Partitions **parameters** as well
- Memory per GPU ≈ (model + optimizer + gradients) / N
- **Benefit:** Maximum memory reduction—train models that don’t fit on one GPU
- **Cost:** Parameter all-gather adds communication

---

## Throughput (Speed)

### DDP

- **Fastest** for small-to-medium models
- Single all-reduce per step
- Minimal overhead

### FSDP

- **Slower** than DDP due to all-gather/reduce-scatter per layer
- Overhead grows with model depth
- Can be faster than DDP when DDP is memory-bound (smaller batches)

### ZeRO-2

- **Similar to DDP** in speed
- Optimizer/gradient partitioning adds some communication
- Good balance of memory and speed

### ZeRO-3

- **Slowest** due to parameter all-gather
- Use when memory is the main constraint

---

## Implementation Complexity

### DDP

- **Simplest:** Wrap model in `DistributedDataParallel`
- Use `DistributedSampler` for data
- Well-supported in PyTorch

### FSDP

- **Medium:** Need wrap policy (e.g., `transformer_auto_wrap_policy`)
- Mixed precision and activation checkpointing require extra config
- Native PyTorch (no extra deps)

### ZeRO

- **Config-driven:** YAML config defines behavior (e.g. `ds_config_zero2.yaml`)
- DeepSpeed handles most details
- **Dependency:** DeepSpeed is in `pyproject.toml`; run `uv sync` to install

---

## Use Case Recommendations


| Scenario                                 | Recommended strategy |
| ---------------------------------------- | -------------------- |
| Model fits on 1 GPU, many GPUs           | DDP                  |
| Model barely fits, need batch size       | ZeRO-2               |
| Model does not fit on 1 GPU              | FSDP or ZeRO-3       |
| PyTorch-only, no DeepSpeed               | FSDP                 |
| Need DeepSpeed features (e.g. inference) | ZeRO-2/3             |
| Maximum memory savings                   | ZeRO-3 + CPU offload |


---

## Practical Notes

1. **Single GPU vs multi-GPU:** On 1 GPU, DDP/FSDP/ZeRO add overhead with no benefit. Use single-GPU training.
2. **Batch size:** With sharding (FSDP, ZeRO-3), you can increase batch size per GPU because memory per GPU is lower.
3. **Mac / CPU:** DDP and FSDP run on CPU via the gloo backend. DeepSpeed requires CUDA. On CPU, DDP/FSDP add communication overhead; single process is often faster for small models.
4. **Profiling:** Use `use_profiler=True` in the trainer to capture traces and identify communication vs compute bottlenecks.

