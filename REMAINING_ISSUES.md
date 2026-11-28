# Remaining Issues — Ghassan v1 Flash

Honest status of everything not fixed in this pass. Nothing here is claimed as done.
Severity is impact on the actual Kaggle T4 workload.

## GPU runtime validation — BLOCKING for performance claims

- **No NVIDIA driver in this environment.** `nvidia-smi` is absent and the Docker
  container prints "NVIDIA Driver was not detected." Every CUDA result is compile-time
  only. The tiled attention kernel, Mamba conv, and MoE kernels have **not** been
  numerically validated at runtime, and no prefill/decode throughput or peak-memory
  number is reported because none was measured.
- Next action on a real T4: `ctest -R cuda_attention_parity --output-on-failure`, then
  the benchmark procedure below. Do not treat a successful build as correctness.

## Attention scope limits

- **Training attention still materializes `B*H*T*T` scores.** `attention_forward_ex`
  in `cuda/attention.cu` (used by `model/model.cpp:2276`) keeps a hidden thread-local
  `g_attn_dsb` score buffer. The tiled kernel is only used in inference prefill via
  `attention_forward_kv_ex`. Implementing true training FlashAttention requires
  forward + backward recompute paths and is not done.
- **Dual score buffer on CUDA training** (`cuda/attention.cu:552-555`,
  `model/model.cpp:1665`): `g_attn_dsb` and `act.attn_probs_tmp` both of size
  `B*H*T^2`; `estimate_activation_bytes_for` counts one. Can inflate real VRAM beyond
  the plan. Fix: pass `attn_probs_tmp.f32()` as `probs` to the training forward, or
  account for both buffers.
- **`segment_ids` not supported in tiled kernel.** Packed-sequence and padding masks
  are absent from `k_attn_flash_tiled`; those cases fall outside its supported config.
- **`flash_decode.cu:172`** `num_splits = min(64, ceil(seq_len/128))` drops tokens past
  8192 if that path is ever enabled. Currently no in-tree caller.

## Mamba

- **No chunk-parallel SSD scan.** The selective scan is still largely sequential;
  only the channel-parallel Conv1D was optimized (verified correct). `mamba_chunk_size`
  is not used as a real chunk-parallel scan. Requires a careful numerical-equivalent
  rewrite with parity tests — not attempted here.
- **`model.cpp:343-375`** validates Mamba geometry only for `ArchGranite`; Qwen configs
  with zero/invalid Mamba dims pass silently.
- **`forward_backward()` hardcodes `reset_mamba_states=true`** (`model.cpp:2417`);
  chunked recurrent training cannot carry state across chunks.
- **`mamba2_backward` lacks `segment_ids` handling** in the scan path.

## Training / data

- **Stop-string leakage** (`generator.cpp:1084-1097`): completing token is suppressed
  but earlier tokens of a multi-token stop string were already emitted; `stream.flush()`
  can also emit U+FFFD on the stop path. Needs a small decode-token buffer.
- **`arch_match()` soft differences** (`checkpoint.cpp:331-347`): rope/eps/z/aux/jitter
  differences warn and return true with `strict=false`, while `same_architecture_as()`
  rejects them. Two checks disagree. Not changed to avoid breaking weight loading.
- **DDP resume for ranks>0** (`trainer.cpp:1110-1117`, `dataloader.cpp:750-824`):
  `fast_forward()` draws RNG differently from `next()`; resumed ranks may consume
  different batches. Needs persisted per-rank RNG state.
- **Dry-run uses fixed optimizer byte multipliers and ignores quant flags**
  (`tools/training_cli.cpp:437`, `price_recipe()`); the >800M-param batch=1/seq<=512
  guardrail lives in the `Trainer` constructor, which dry-run never reaches.
- **Optimizer `resume_mode: migrate`** (`optimizer.cpp:292-298,626-628,812-813`) mutates
  only some hyperparameters — a recipe/checkpoint hybrid.
- **Auto SFT detection** (`data_prep_cli.cpp:234-248`) reads only the first line.
- **Stale GBIN shards** from `ShardManager` (`data_prep_cli.cpp:252-256`) are not
  cleaned on re-run with less data.

## Formats / security

- **GGUF dequant allocation amplification** (`gguf_codec.cpp:1320-1350,1436-1462`):
  hostile dims up to 2^40 allocate a large F32 tensor before checking file size.
- **GGUF Windows publish** now has `.bak` rollback (fixed), but failure-injection
  testing was not possible here.
- **HF safetensors export rollback** (`hf_writer.cpp:619-645`) leaves newly created
  targets on partial publish; `write_file()` does not check `close()`.
- **Parquet data-page `num_values`** (`parquet.cpp:793-796,950-964`) unbounded by a
  1M cap (dictionary path has one).
- **Projector checkpoint writes** (`projector.cpp:605-645`) write straight to the final
  path and return true without checking `f.good()`; truncated loads accepted.

## Incomplete subsystems (advertised or partially wired)

- **Backends HIP/SYCL/XLA are not wired into runtime dispatch.** `backends/*.cpp` have
  no call sites outside themselves; `core/device.cpp` only dispatches CPU/CUDA. XLA
  `run_gemm`/`run_attention` are no-ops while `computation_save/load` return success.
  Also HIP fp16 GEMM leading dimension looks wrong (`backend_hip.cpp:57-64`) and SYCL
  attention indexing wastes 63/64 threads (`backend_sycl.cpp:78-92`). Either wire and
  test them or remove the misleading build-summary claims.
- **PagedKVCache** preallocates the full pool and is not integrated into Generator;
  it gives no lazy memory saving. Header is honest about this.
- **ActivationCheckpointManager** is dead code; trainer `activation_checkpointing`
  is microbatch splitting, not real layer recomputation.
- **VisionTower full backward** is not implemented — only the projector (and
  optionally the LLM) receive gradients; patch embed / ViT LayerNorm / QKV / attn out
  proj / MLP/GELU / pos/temporal embeddings have no gradients.
- **Temporal video learning** is only static learned per-timestep positional bias;
  there is no cross-frame attention or temporal mixer.

## Build / CI

- CI now registers and runs CTest, but the GitHub-hosted runner has no GPU: the CUDA
  parity test self-skips there. A self-hosted T4 runner is needed for real coverage.
- CUDA warnings-as-errors is only `--Werror=cross-execution-space-call`, not full nvcc
  `-Werror` (Docker enables the flag).
- Duplicate `sm90` append in CMake for CUDA>=11.8 (`:103,108`) and duplicate backend
  TU compilation. Low impact on the T4 target.

## Benchmark procedure (to run on a real T4, not performed here)

1. Warm up 20 iterations, synchronize after each measurement.
2. Attention microbenchmark: tiled `attention_forward_kv_ex` vs old score-buffer path,
   same `B,H,KV,hd,Tq,Tk`, FP16 KV, causal and window masks.
3. Prefill: `ghassan-ai --dump-prompt` over a fixed prompt at 128/512/2048 tokens;
   report tokens/sec from CUDA events only (exclude tokenization and H2D).
4. Decode: 100 generated tokens after a fixed prefill, tokens/sec from CUDA events.
5. Peak memory: `cudaResetPeakMemoryUsage` before, `cudaMemGetInfo` and
   `cudaDeviceGetMemoryInfo` after; report peak allocated and reserved separately.
6. End-to-end: wall-clock prompt-to-last-token including tokenization and D2H.
7. Correctness: max abs error and RMSE vs CPU reference; assert no NaN/Inf.

Record GPU model, CUDA version, compiler flags, dtype, B/H/KV/hd and context length.
Do not report estimated values as measured.
