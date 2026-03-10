# How Distributed Training Works

This document explains the fundamentals of distributed deep learning and how each strategy in this lab operates.

## The Problem

Training large transformer models requires:

1. **Memory** — Model parameters, gradients, and optimizer states consume GPU memory
2. **Compute** — Forward and backward passes are compute-intensive
3. **Throughput** — Larger batch sizes often improve utilization but require more memory

A single GPU quickly becomes a bottleneck. Distributed training spreads the workload across multiple devices.

## Core Concepts

### Data Parallelism

Each GPU holds a **full copy** of the model. Different GPUs process different data batches. After each step, gradients are synchronized (e.g., averaged) so all replicas stay in sync.

- **Pros:** Simple, scales batch size linearly with GPU count
- **Cons:** Memory per GPU = full model + optimizer states + activations

### Model Parallelism

The model is **split** across GPUs. Each GPU holds a subset of layers. Data flows through the pipeline.

- **Pros:** Can fit very large models
- **Cons:** Complex, communication overhead, underutilization if not balanced

### Hybrid: Sharding

Sharding combines ideas from both. Parameters, gradients, and optimizer states are **partitioned** across GPUs. Each GPU holds only a fraction, reducing memory per device.

---

## Strategy Deep Dives

### 1. Single GPU (Baseline)

- One model on one device (GPU or CPU)
- No communication overhead
- Serves as the reference for speed and memory

### 2. DDP (Distributed Data Parallel)

**How it works:**

1. Each process launches a copy of the model on its GPU
2. Each process gets a different subset of the batch (via `DistributedSampler`)
3. Forward pass: each GPU computes loss on its batch
4. Backward pass: gradients are computed locally
5. **All-reduce:** Gradients are averaged across all GPUs (e.g., via NCCL)
6. Optimizer step: each GPU updates its copy identically

**Key point:** Every GPU holds the full model, full optimizer state, and full gradients. Memory is **not** reduced—only compute is parallelized.

**Communication:** One all-reduce per parameter per step (for gradients).

### 3. FSDP (Fully Sharded Data Parallel)

**How it works:**

1. Model parameters are **sharded** across GPUs—each GPU holds 1/N of each parameter
2. During forward: parameters are **all-gathered** for each layer, then freed after use
3. During backward: same all-gather, compute gradients, then **reduce-scatter** to shard gradients
4. Optimizer states are also sharded—each GPU only stores 1/N of the optimizer state

**Key point:** Memory per GPU ≈ (model + optimizer + gradients) / N. You can train much larger models or use larger batches.

**Communication:** All-gather and reduce-scatter per layer. More communication than DDP, but much less memory.

**Auto-wrap:** FSDP uses a "wrap policy" to decide which modules to shard. We use `transformer_auto_wrap_policy` so each `TransformerBlock` is a sharding unit.

### 4. DeepSpeed ZeRO (Zero Redundancy Optimizer)

**ZeRO-Stage 1:** Partition optimizer states across GPUs  
**ZeRO-Stage 2:** Partition optimizer states + gradients  
**ZeRO-Stage 3:** Partition optimizer states + gradients + parameters  

**How ZeRO-2 works:**

- Optimizer states (e.g., Adam’s momentum and variance) are partitioned
- Gradients are partitioned after backward
- Each GPU only stores 1/N of optimizer state and gradients
- Parameters remain replicated (full copy per GPU)

**How ZeRO-3 works:**

- Parameters are also partitioned
- Parameters are all-gathered on demand for forward/backward (similar to FSDP)
- Maximum memory savings—can train models that don’t fit on a single GPU

**Communication:** Similar to FSDP—gather when needed, reduce-scatter for gradients. ZeRO-3 adds parameter all-gather.

---

## Communication Patterns

| Strategy    | Per-step communication                    |
|------------|-------------------------------------------|
| DDP        | All-reduce (gradients)                    |
| FSDP       | All-gather + reduce-scatter per layer     |
| ZeRO-2     | Reduce-scatter (gradients, optimizer)     |
| ZeRO-3     | All-gather (params) + reduce-scatter       |

---

## When to Use What

- **Small model, many GPUs:** DDP is simplest and often fastest
- **Large model, memory-bound:** FSDP or ZeRO-3
- **Very large model, limited memory:** ZeRO-3 with CPU offload
- **Integration with other tools:** DeepSpeed has broader ecosystem (e.g., inference, compression)

See [TRADEOFFS.md](TRADEOFFS.md) for a detailed comparison.
