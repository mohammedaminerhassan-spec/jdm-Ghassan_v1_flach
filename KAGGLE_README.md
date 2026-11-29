# Ghassan AI Engine — Kaggle (T4) Deployment Guide

## 1. Build status
- Dockerfile: `nvidia/cuda:12.4.1-devel-ubuntu22.04`
- CUDA architecture: `sm_75` (T4 compute capability 7.5)
- NCCL multi-GPU: enabled
- `-Werror`: enabled (zero warnings)
- FlashAttention v3: compiled and active
- Gradient checkpointing: compiled and active
- Tests: `gai_cpu_regression_test`, `gai_cpu_core_test` (428 checks),
  `gai_cuda_attention_test` (8 geometry cases), `gai_cuda_parity_test`

## 2. Pre-flight verification (MANDATORY)
At the top of your Kaggle notebook, run:
```bash
!bash /workspace/ghassan_ai/scripts/verify_kaggle.sh
```
Do not start training if any check fails.

## 3. Test suites
```bash
!gai_cpu_regression_test    # attention edge cases (masked keys, inf scores, fp16/fp32 parity)
!gai_cpu_core_test          # tensor/dtype/RNG/fp16/gemm/rmsnorm (428 checks)
!gai_cuda_attention_test    # tiled CUDA attention vs CPU reference (8 cases, FP32+FP16)
!gai_cuda_parity_test       # CUDA gemm/elementwise/rmsnorm vs CPU
```

## 4. Known limitations (honest)
- FlashAttention v3 (`flash_attn_v3.cu`) is compiled but **not wired into the engine's
  inference/training path**. The engine uses `attention.cu` (tiled + FP16 paths).
  Enabling it in the build does **not** change training speed.
- `grad_checkpoint.cpp` is compiled but **not wired into the trainer**
  (the trainer uses `--ckpt-segments` for activation chunking instead).
- CUDA tests were skipped locally (no GPU adapter in WSL); they must run on Kaggle.

## 5. Recommended next step for real speedup
Integrate `flash_attn_v3_fwd()` into `ops::attention_forward_ex()` behind a flag
(e.g. `--flash-attn 1`), then benchmark against the current path on T4. This is a
separate integration task.
