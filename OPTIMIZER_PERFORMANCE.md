# Optimizer Performance Validation

This document describes the optimizer work that is implemented in this branch and how to measure it on a real CUDA GPU.

## Implemented in this branch

- **Multi-tensor AdamW:** the training optimizer now builds one compact parameter descriptor table and launches one CUDA update kernel for all active parameters, instead of launching one kernel per parameter.
- **Multi-tensor global gradient norm:** a fused CUDA reduction processes all gradient spans in one reduction pass and copies only one scalar result back to the host.
- **Muon Newton-Schulz affine update:** the `1.5 * X - 0.5 * T` elementwise update is one CPU/CUDA operation rather than three separate operations.
- **Parity tests:** CPU scalar-vs-multi AdamW coverage, CUDA-vs-CPU AdamW/norm parity coverage, and CUDA-vs-CPU Muon affine-update coverage.
- **Microbenchmark:** `gai_optimizer_bench` compares scalar-per-parameter and fused multi-tensor AdamW, and scalar-per-parameter and fused gradient norm. It reports device, compute capability, per-step latency, and speedup as JSON.

The current Muon Newton-Schulz GEMMs intentionally remain FP32. The FP16/Tensor-Core path is not enabled for orthogonalization until numerical parity and stability have been checked on T4 hardware.

## Build

Use the repository Dockerfile to build for T4 (SM75):

```bash
docker build --pull --progress=plain --build-arg CUDA_ARCHITECTURES=75 -t ghassan-ai:optimizer-bench .
```

## Run on a host with an NVIDIA GPU and NVIDIA Container Toolkit

```bash
docker run --rm --gpus all ghassan-ai:optimizer-bench gai_optimizer_bench --params 64 --elements 65536 --warmup 50 --iters 200
```

For launch-overhead stress, compare several parameter counts while keeping the total number of elements approximately constant. For example:

```bash
docker run --rm --gpus all ghassan-ai:optimizer-bench gai_optimizer_bench --params 8 --elements 524288 --warmup 50 --iters 200
docker run --rm --gpus all ghassan-ai:optimizer-bench gai_optimizer_bench --params 64 --elements 65536 --warmup 50 --iters 200
docker run --rm --gpus all ghassan-ai:optimizer-bench gai_optimizer_bench --params 256 --elements 16384 --warmup 50 --iters 200
```

Keep the output JSON for each run. Compare runs on the same GPU, driver, power limit, and clock state. Do not compare a cold first run with a warmed run.

## What this benchmark does not claim

This is a **kernel/optimizer-step microbenchmark**, not a model-quality benchmark. It does not establish that AdamW-8bit, APOLLO-Mini, or Muon reaches a lower validation loss or better time-to-quality. Those optimizers are not enabled by this change.

A quality comparison must use the same model initialization, data order, tokenizer, effective batch size, token budget, and evaluation split. Tune each optimizer's learning rate independently, report validation loss/perplexity and wall-clock time, and include peak allocated/reserved VRAM. Do not select a default optimizer based only on raw step latency.

GitHub-hosted runners can compile the CUDA code, but normally do not provide a physical NVIDIA GPU. In that environment the CUDA runtime parity test is reported as **SKIPPED** (CTest return code 77), not as a passing hardware test. Run the parity test and the microbenchmark on a real T4 before treating runtime performance or numerical behavior as validated.
