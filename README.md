# Ghassan v1 Flash

**A native C++20 model runtime and training engine with CUDA acceleration, configurable Transformer/MoE layers, and a hybrid Mamba-2 + GQA architecture path.**

[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?style=flat-square&logo=cplusplus)](https://isocpp.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.4-76B900?style=flat-square&logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![Docker](https://img.shields.io/badge/Docker-build-blue?style=flat-square&logo=docker)](Dockerfile)
[![CMake](https://img.shields.io/badge/CMake-build-064F8C?style=flat-square&logo=cmake)](CMakeLists.txt)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square)](LICENSE)

> This README documents the implementation in this repository. It deliberately separates implemented code, CI-verified behavior, and hardware/runtime work that still needs validation. Architecture dimensions are configuration-driven: this repository does **not** define one immutable 6.94B/131K model preset.

---

## Contents

- [Project scope](#project-scope)
- [Implementation status](#implementation-status)
- [Architecture at a glance](#architecture-at-a-glance)
- [Model configuration](#model-configuration)
- [Mathematical foundations](#mathematical-foundations)
  - [Grouped-query causal attention](#1-grouped-query-causal-attention)
  - [Online/Flash-style softmax](#2-onlineflash-style-softmax)
  - [Recomputed attention backward](#3-recomputed-attention-backward)
  - [Mamba-2 selective recurrence](#4-mamba-2-selective-recurrence)
  - [RMSNorm, RoPE and SwiGLU](#5-rmsnorm-rope-and-swiglu)
  - [Sparse mixture of experts](#6-sparse-mixture-of-experts)
- [Memory and compute calculations](#memory-and-compute-calculations)
- [Training execution](#training-execution)
- [Optimizers](#optimizers)
- [Quantization and model formats](#quantization-and-model-formats)
- [Data pipeline](#data-pipeline)
- [Build and test](#build-and-test)
- [Benchmarking responsibly](#benchmarking-responsibly)
- [Repository map](#repository-map)
- [Known limitations and next validation steps](#known-limitations-and-next-validation-steps)
- [License](#license)

---

## Project scope

Ghassan v1 Flash is a native model runtime and training codebase. The host code is C++20; CMake configures CUDA translation units as CUDA C++17. Python is not required to run the compiled C++ executables.

The repository contains:

- A configurable Transformer path with grouped-query attention (GQA), RMS normalization, RoPE, dense SwiGLU feed-forward layers, and optional LoRA adapters.
- A Granite-style hybrid path in which <code>ModelConfig::layer_types</code> selects Mamba-2 or attention on a layer-by-layer basis.
- Optional sparse MoE feed-forward layers with top-k routing and an optional shared expert.
- CPU reference kernels and a CUDA backend with custom attention, Mamba, MoE, normalization, activation, quantization and optimizer kernels, plus cuBLAS-backed matrix operations.
- Training infrastructure for gradient accumulation, token-weighted gradient normalization, dynamic loss scaling, checkpointing, data prefetch, GBIN shards, optional sequence packing and optional distributed execution.
- GGUF reader/writer support, Hugging Face checkpoint loading/export code, tokenizer metadata handling, and quantization utilities.

The architecture is selected by configuration and checkpoint metadata. A layer is not automatically Mamba just because the model is described as hybrid: the Granite architecture and its layer-type metadata must select a Mamba layer, and the corresponding weights must be present.

## Implementation status

### What CI currently demonstrates

The GitHub Actions run for the code revision <code>62b576bc9f2929488ad913459e0f6b01a403cfb8</code> completed successfully on **30 November 2026**:

| Check | Result | What that result means |
|---|---|---|
| Docker build with CUDA 12.4.1 / target SM75 | Passed | C++ and CUDA sources, executables and test binaries compiled and linked |
| <code>cpu_regression</code> | Passed | CPU regression suite completed |
| <code>cpu_core</code> | Passed | CPU core tests completed, including the added attention and quantization regressions |
| <code>optimizer_bench_help</code> | Passed | Optimizer benchmark executable starts and prints help |
| <code>cuda_attention_parity</code> | Skipped | The GitHub runner did not expose a CUDA device |
| <code>cuda_optimizer_parity</code> | Skipped | The GitHub runner did not expose a CUDA device |

CTest reported **0 failed tests**; the two CUDA runtime tests were explicitly skipped. A successful CUDA compilation is not the same thing as a successful kernel run on a physical T4.

### Backend maturity

| Backend | Code in tree | Current evidence / status |
|---|---|---|
| CPU | Reference implementations and SIMD/OpenMP paths | Used by the CI regression tests |
| NVIDIA CUDA | Custom kernels and cuBLAS integration | CUDA 12.4 / SM75 build passed in CI; CUDA runtime parity still needs a real GPU run |
| AMD HIP / ROCm | HIP backend and HIP attention code | Present; no AMD runtime parity result is claimed here |
| Intel SYCL / oneAPI | SYCL backend and oneMKL path | Present; no Intel runtime parity result is claimed here |
| XLA / PjRt | Interface and program-generation code | Runtime execution still depends on external integration; do not treat it as a validated backend |

The CUDA attention parity executable is built by CMake when CUDA is enabled. Run it on a real CUDA device to validate numerical parity; the GitHub-hosted runner only verifies compilation and correctly reports the runtime test as skipped when no GPU is available.

---

## Architecture at a glance

The model loop is driven by <code>ModelConfig</code>. <code>ArchQwen</code> selects the standard attention layer path. <code>ArchGranite</code> can select Mamba-2 layers through <code>layer_types</code> (<code>0 = Mamba</code>, <code>1 = attention</code>); a layer must also have its Mamba parameters loaded.

~~~mermaid
flowchart TD
    A["Input token IDs [B,T]"] --> B["Token embedding"]
    B --> C["For each configured layer"]
    C --> D["Pre-layer RMSNorm"]
    D --> E{"Granite layer type is Mamba?"}
    E -->|Yes| F["Mamba-2: input projection → causal convolution → selective state scan → gated norm → output projection"]
    E -->|No| G["Q/K/V projections → optional QK norm → RoPE → causal GQA → output projection"]
    F --> H["Residual connection"]
    G --> H
    H --> I["FFN RMSNorm"]
    I --> J{"Layer has MoE weights?"}
    J -->|Yes| K["Top-k routed experts + optional shared expert"]
    J -->|No| L["Dense SwiGLU feed-forward"]
    K --> M["Residual connection"]
    L --> M
    M --> C
    M --> N["Final RMSNorm"]
    N --> O["Language-model head / logits"]
~~~

### Layer execution

For an attention layer, the implementation performs:

1. Pre-layer RMSNorm.
2. Q, K and V projections, with optional projection biases and LoRA additions.
3. Optional Q/K RMS normalization.
4. RoPE on Q and K unless the configured position-embedding mode disables it.
5. Causal GQA with optional sliding-window and packed-sequence segment masking.
6. Output projection and residual addition.
7. FFN RMSNorm, followed by either a dense SwiGLU block or an MoE block, then another residual addition.

For a selected Mamba layer, the attention mixer is replaced by the Mamba path: input projection, causal convolution with rolling convolution state, selective state recurrence, gated normalization and output projection. The surrounding residual and feed-forward structure remains in the layer loop.

The actual number of layers, attention heads, KV heads, experts, active top-k experts, Mamba heads and state dimensions is taken from the loaded configuration. The diagram describes the supported execution branches, not a fixed layer count.

## Model configuration

The following are the **C++ <code>ModelConfig</code> struct defaults**, not a claim about every checkpoint or a trained Ghassan release:

| Setting | Struct default | Meaning |
|---|---:|---|
| Architecture | <code>ArchQwen</code> | Standard attention path by default |
| Vocabulary size | 16,000 | Token ID range |
| Hidden size | 768 | Model width, \(d\) |
| Layers | 26 | Number of layer records |
| Query heads | 12 | \(H\) |
| KV heads | 4 | \(H_{KV}\) |
| Head dimension | 64 | <code>hidden_size / num_heads</code>, unless overridden |
| Intermediate size | 2,240 | Dense FFN width |
| Maximum sequence length | 4,096 | Checked by the forward path |
| Mamba heads / head dim / state dim | 16 / 128 / 64 | Mamba fields; used only by configured Mamba layers |
| Mamba groups / convolution width / expansion | 1 / 4 / 2 | Mamba state and convolution geometry |
| MoE | Disabled | <code>use_moe = false</code> |
| MoE experts / top-k / expert width | 8 / 2 / 768 | Used when MoE is enabled |
| Shared MoE expert | Enabled in config | Only used when the layer has shared-expert weights |
| LoRA rank | 0 | Adapters are disabled until a positive rank is configured |

Derived dimensions:

\[
d_q = H \cdot d_h
\qquad
d_{kv} = H_{KV} \cdot d_h
\qquad
N = B \cdot T
\]

With the struct defaults, \(d_q = 12 \cdot 64 = 768\) and \(d_{kv} = 4 \cdot 64 = 256\).

For a Granite hybrid checkpoint, <code>layer_types[i] == 0</code> denotes Mamba and <code>layer_types[i] == 1</code> denotes attention. The loader and checkpoint configuration must agree with these layer types and the corresponding weight tensors.

---

## Mathematical foundations

### 1. Grouped-query causal attention

For a token batch with \(B\) rows and sequence length \(T\), the model stores the projected tensors in token-major form:

- \(Q \in \mathbb{R}^{B \times T \times H \times d_h}\)
- \(K,V \in \mathbb{R}^{B \times T \times H_{KV} \times d_h}\)

Each group of \(H/H_{KV}\) query heads shares one key/value head. The query-head-to-KV-head mapping is:

\[
h_{kv} = \left\lfloor \frac{h_q}{H/H_{KV}} \right\rfloor
\]

For a query row \(t\), valid keys are causal (\(j \leq t\)), optionally restricted by a sliding window and by <code>segment_ids</code> when packed documents are used:

\[
s_{t,j} = \frac{q_t \cdot k_j}{\sqrt{d_h}}
\]

\[
p_{t,j} = \operatorname{softmax}_{j \in \mathcal{V}(t)}(s_{t,j})
\qquad
o_t = \sum_{j \in \mathcal{V}(t)} p_{t,j}v_j
\]

Here \(\mathcal{V}(t)\) is the set of keys that pass the causal, window and segment masks. The configured attention multiplier can override the default \(1/\sqrt{d_h}\) scaling, and the RoPE multiplier is included in the default scale calculation.

GQA reduces K/V storage relative to ordinary multi-head attention by approximately \(H/H_{KV}\), when comparing the same query-head count and head dimension. With the struct defaults, \(12/4 = 3\).

### 2. Online/Flash-style softmax

The CUDA tiled attention forward path processes a tile of query rows and reuses K/V tiles in shared memory. It does not need to write a global \(B \times H \times T \times T\) probability matrix when the caller passes <code>probs == nullptr</code>. The CPU reference also has an online-softmax path.

For each query row, the running maximum \(m\), normalization sum \(\ell\), and unnormalized output accumulator \(u\) are updated for a newly visited score \(s\):

\[
m' = \max(m,s)
\]

\[
\alpha = e^{m-m'}
\qquad
\beta = e^{s-m'}
\]

\[
\ell' = \alpha\ell + \beta
\qquad
u' = \alpha u + \beta v
\]

The final row output is:

\[
o = \frac{u}{\ell}
\]

This rescaling keeps the exponential values numerically stable while keys are consumed incrementally. The current CUDA forward launch uses 16 query rows per block and 32-lane warps; it is a custom tiled online-softmax implementation, not a claim that every backend uses the same kernel.

### 3. Recomputed attention backward

The model training path calls attention forward with <code>probs == nullptr</code>. It saves Q, K, V and the attention output \(O\), then recomputes row probabilities in backward instead of retaining a quadratic probability cache.

For a row, with upstream gradient \(dO\):

\[
dP_j = dO \cdot V_j
\]

\[
\Delta = \sum_j P_j dP_j = dO \cdot O
\]

\[
dS_j = P_j(dP_j-\Delta)
\]

\[
dQ \mathrel{+}= dS_j K_j \cdot \mathrm{scale}
\]

\[
dK_j \mathrel{+}= dS_j Q \cdot \mathrm{scale}
\qquad
dV_j \mathrel{+}= P_j dO
\]

The CUDA recompute kernel makes a first pass to recover a stable row softmax normalizer and a second pass to recompute probabilities and accumulate gradients. The current implementation uses atomic additions for shared \(dK/dV\) rows in GQA. This removes the global \(T \times T\) probability scratch from the primary training path, at the cost of recomputation and atomic accumulation. The actual speed trade-off must be measured on the target GPU.

The explicit API can still materialize probabilities when a caller passes a non-null <code>probs</code> buffer. The no-\(T^2\)-buffer statement applies to the model's normal <code>probs == nullptr</code> path.

### 4. Mamba-2 selective recurrence

The CUDA scan uses a per-head, per-channel recurrent state. The learned log parameter is transformed to a negative decay rate:

\[
a_h = -\exp(A_{\log,h})
\]

The input-dependent time step is a softplus of the projected input plus a learned bias:

\[
\Delta_{t,h} = \operatorname{softplus}(d_{t,h} + b_h)
\]

The per-token decay and state update are:

\[
\alpha_{t,h} = \exp(a_h \Delta_{t,h})
\]

\[
S_{t,h,i,:}
=
\alpha_{t,h}S_{t-1,h,i,:}
+
\Delta_{t,h} B_{t,g,:} x_{t,h,i}
\]

The output channel is the state projection plus the learned skip term:

\[
y_{t,h,i} = C_{t,g,:}\cdot S_{t,h,i,:} + D_h x_{t,h,i}
\]

The scan follows the configured segment boundaries: when packed data changes to a new non-negative segment, the recurrent state is reset so one document does not inherit another document's state. The causal convolution also maintains a rolling state of \(d_{conv}-1\) positions.

Mamba's recurrent state size depends on batch and model dimensions, not on the number of tokens already generated. This does **not** make the entire hybrid model constant-memory in context length: attention layers still maintain a growing K/V cache.

### 5. RMSNorm, RoPE and SwiGLU

RMSNorm:

\[
\operatorname{RMSNorm}(x)
=
\frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d}x_i^2+\epsilon}}
\odot \gamma
\]

RoPE rotates each even/odd channel pair by a position-dependent angle. The configured RoPE type, base and scaling fields control the actual frequency calculation; the common base-frequency form is:

\[
\theta_i = \text{base}^{-2i/d_h}
\]

SwiGLU is used by the dense gated feed-forward path:

\[
\operatorname{SwiGLU}(x)
=
\operatorname{SiLU}(xW_{gate}) \odot (xW_{up})
\]

\[
\operatorname{SiLU}(z) = \frac{z}{1+e^{-z}}
\]

The result is passed through the down projection back to the hidden width.

### 6. Sparse mixture of experts

When a layer has MoE weights, the router scores the configured expert set and selects <code>moe_top_k</code>. The selected experts are weighted by normalized router probabilities. A shared expert path is included only when the layer has shared-expert weights:

\[
y(x)
=
\sum_{e \in \operatorname{TopK}(r(x))}
g_e(x)\,E_e(x)
+
E_{shared}(x)
\]

The configuration controls <code>num_experts</code>, <code>moe_top_k</code>, routed expert width, shared expert width, auxiliary loss scaling, optional routing jitter and auxiliary-free bias behavior. There is no fixed “64 experts / top-6” assumption in the model code.

---

## Memory and compute calculations

These equations are intended to make memory planning understandable and reproducible. They are not benchmark results or a guarantee that a run will fit: actual allocation also depends on the loaded checkpoint, backend workspaces, allocator state and the rest of the process.

### Attention score-matrix example

A fully materialized FP32 attention probability matrix would require:

\[
M_{P} = B \cdot H \cdot T^2 \cdot 4 \text{ bytes}
\]

For the illustrative case \(B=1\), \(H=12\), \(T=4096\):

\[
M_{P}
= 1 \cdot 12 \cdot 4096^2 \cdot 4
= 805{,}306{,}368 \text{ bytes}
= 768 \text{ MiB}
\]

The model's main forward/backward path no longer allocates this matrix: forward is called with a null probability output, and backward recomputes the probabilities from Q/K and the saved attention output. This is why the old \(BHT^2\) activation reservation and training OOM guard were removed. A caller that explicitly requests a materialized probability output still needs a \(T^2\) workspace.

### K/V cache estimate

The model cache estimator counts K and V for attention layers and uses two bytes per cached value:

\[
M_{KV}
=
2 \cdot L_{attn} \cdot T_{cache} \cdot d_{kv} \cdot 2
\quad \text{bytes}
\]

where the first factor of 2 is for K and V, \(L_{attn}\) is the number of attention layers, and \(d_{kv}=H_{KV}d_h\).

Using the struct defaults as an example (26 attention layers, 4 KV heads, 64 channels per head, 4096 cached positions):

\[
M_{KV}
=
2 \cdot 26 \cdot 4096 \cdot (4\cdot64) \cdot 2
=
109{,}051{,}904 \text{ bytes}
=
104 \text{ MiB}
\]

For a hybrid Granite checkpoint, the cache estimator counts only layers whose <code>layer_types</code> entry selects attention.

### Mamba recurrent-state estimate

The code estimates FP32 state for each Mamba layer as:

\[
M_{Mamba}
=
4 \cdot L_{mamba} \cdot B
\left[
n_{heads}d_{head}d_{state}
+
d_{conv,dim}(d_{conv}-1)
\right]
\quad \text{bytes}
\]

with:

\[
d_{inner}=d_{expand}d
\qquad
d_{conv,dim}=d_{inner}+2n_{groups}d_{state}
\]

This includes the SSM state and the rolling convolution state. It is independent of the number of tokens already processed, for fixed batch and layer dimensions.

For the Mamba fields in the C++ struct defaults, one sequence and one Mamba layer require:

- SSM state: \(16 \cdot 128 \cdot 64 = 131{,}072\) FP32 values = 512 KiB.
- Convolution state: \((2\cdot768 + 2\cdot1\cdot64)\cdot(4-1)=4{,}992\) FP32 values = 19.5 KiB.
- Total: approximately **531.5 KiB per sequence per Mamba layer**.

Multiply by batch size and the actual number of Mamba layers in the loaded hybrid configuration.

### Training tokens per optimizer update

The nominal number of tokens consumed before masking is:

\[
N_{step}
=
B \cdot T \cdot G \cdot W
\]

where \(B\) is micro-batch size, \(T\) is sequence length, \(G\) is gradient-accumulation count and \(W\) is distributed world size (use \(W=1\) for a single process).

With the <code>TrainerConfig</code> struct defaults \(B=8\), \(T=1024\), \(G=16\), \(W=1\):

\[
N_{step}=8\cdot1024\cdot16=131{,}072
\]

This is the nominal count. Loss masks, packed rows and ignored targets can reduce the supervised-token count. The trainer accumulates the actual count and normalizes updates using the global supervised-token total.

### Optimizer-state memory

For one billion trainable parameters, excluding weights, gradients, temporary workspaces and allocator overhead:

| Optimizer state | Approximate state bytes / parameter | Approximate memory for 1B trainable parameters |
|---|---:|---:|
| AdamW | 8 bytes (two FP32 moments) | 8.0 GB = 7.45 GiB |
| Lion | 4 bytes (one FP32 momentum) | 4.0 GB = 3.73 GiB |
| Muon | Shape-dependent: first moment, vector state for non-matrix branches, and matrix scratch | Depends on the trainable parameter shapes |

The generic model memory plan reserves 8 bytes per trainable parameter for optimizer state. The trainer's recipe estimate adjusts the state estimate for the selected optimizer and includes Muon's Newton-Schulz scratch.

### Full memory-plan composition

<code>Model::plan_memory</code> and <code>Model::workspace_plan</code> account for these buckets:

\[
M_{plan}
=
M_{weights}
+M_{gradients}
+M_{fp16\ cache}
+M_{dequant\ scratch}
+M_{activations}
+M_{optimizer}
+M_{GEMM}
+M_{MoE}
+M_{Mamba}
\]

- **Weights:** based on configured storage/precision, with fragile tensors and embeddings handled separately for quantized storage.
- **Gradients:** FP32 gradient buffers for trainable parameters.
- **FP16 cache:** optional converted weight copies.
- **Dequant scratch:** temporary materialization for quantized weight paths.
- **Activations:** an estimate derived from \(B,T,d,d_q,d_{kv}\), FFN/MoE dimensions, vocabulary size, training mode and CE chunk count.
- **Optimizer:** optimizer moments and scratch buffers.
- **GEMM / MoE / Mamba:** estimated backend workspaces.

The estimator uses saturating arithmetic to avoid integer overflow. It is a planning estimate, not a runtime memory reservation and not a substitute for measuring peak device memory on the target configuration.

### Compute complexity

A matrix multiplication \(C=A B\), for \(A\in\mathbb{R}^{M\times K}\) and \(B\in\mathbb{R}^{K\times N}\), costs approximately:

\[
F_{GEMM} \approx 2MKN
\]

counting a multiply and an add as two floating-point operations.

For full causal attention without a sliding window, the number of query-key pairs is \(T(T+1)/2\). Ignoring projections, mask bookkeeping and softmax scalar operations, the QK dot products and weighted V accumulation cost approximately:

\[
F_{attn}
\approx
4BHd_h \frac{T(T+1)}{2}
=
2BHd_hT(T+1)
\]

With a sliding window \(W\), replace the pair count by:

\[
P(T,W)=\sum_{t=0}^{T-1}\min(t+1,W)
\]

and estimate the same dot-product and value-accumulation work as \(4BHd_hP(T,W)\).

Mamba scans process tokens sequentially while retaining fixed-size recurrent state per sequence. Attention prefill still has quadratic pair-count growth when no sliding window is configured; the hybrid layout reduces the number of attention layers only when the loaded layer map actually specifies Mamba layers.

---

## Training execution

At a high level, one optimizer update follows this sequence:

~~~mermaid
flowchart TD
    A["Prefetch next GBIN batch"] --> B["Copy IDs, targets and segment IDs to device"]
    B --> C["Zero accumulated gradients"]
    C --> D["Repeat for grad_accum micro-batches"]
    D --> E["Model forward: configured layers"]
    E --> F["Chunked LM-head projection and cross-entropy"]
    F --> G["Backward through layers in reverse order"]
    G --> H{"More micro-batches?"}
    H -->|Yes| D
    H -->|No| I["Synchronize gradients and global supervised-token count"]
    I --> J["Unscale and normalize gradients"]
    J --> K["Global norm / clipping and optimizer step"]
    K --> L["Update loss scaler and MoE auxiliary state"]
    L --> M["Log, evaluate and enqueue checkpoint when due"]
~~~

### Token normalization and loss scaling

The trainer first accumulates loss and gradients over micro-batches. After optional distributed gradient synchronization, it obtains the global supervised-token count \(N_{tok}\). The optimizer receives:

\[
g_{scale} = \frac{1}{N_{tok}\cdot d_{scale}}
\]

where \(d_{scale}\) is the active loss-scale multiplier. This converts accumulated scaled gradients into a token-normalized update. The optimizer then computes the global gradient norm and applies clipping when configured.

For FP16 GEMM training, the dynamic loss scaler halves its scale after a non-finite gradient norm. After the configured number of clean steps, it can grow the scale again up to its configured cap. In code, scaler updates are gated by the FP16 GEMM-enabled flag and a positive loss-scale setting.

### Chunked language-model head

<code>Model::forward_backward</code> processes the LM-head projection and cross-entropy over row chunks. The chunk size is represented by <code>Activations::ce_rows</code>, which is derived from the configured CE chunking. It accumulates the loss and valid-token count across chunks instead of requiring a full \(B \times T \times V\) logits/gradient buffer to be resident at once.

This is row chunking over token positions. It does not mean the vocabulary dimension is divided into independent models.

### Gradient accumulation, packing and the legacy checkpoint option

- <code>grad_accum</code> combines multiple micro-batches before the optimizer step.
- <code>pack_sequences</code> allows multiple documents to share a batch row. <code>segment_ids</code> are propagated to attention and Mamba so causal computation does not cross document boundaries.
- The configuration field <code>activation_checkpointing</code> is a legacy name. In the current trainer it splits batch rows into smaller independent micro-batches to reduce activation peak; the code comment explicitly says it does **not** recompute layers as conventional activation checkpointing would.

### Input prefetch and checkpointing

The trainer owns a data-prefetch thread and an asynchronous checkpoint writer. Checkpoint snapshots are queued for writing, while the training loop performs periodic logging, evaluation and save scheduling. Resume state includes optimizer/training metadata and loader state; exactness depends on the configured resume mode and available checkpoint metadata.

---

## Optimizers

### AdamW

AdamW maintains first and second moments and applies decoupled weight decay. With gradient \(g_t\):

\[
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t
\]

\[
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2
\]

\[
\theta_{t+1}
=
\theta_t
-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
-\eta\lambda\theta_t
\]

The CUDA path includes a multi-tensor AdamW update and a multi-tensor global-gradient-norm path.

### Lion

Lion keeps one momentum tensor and uses a sign update. Its state is smaller than AdamW's because it does not retain a second-moment tensor. The implementation also applies weight decay and the configured gradient scaling/clipping.

### Muon

Muon applies Newton-Schulz orthogonalization to eligible two-dimensional, decayed, non-MoE parameters. It normalizes the momentum matrix and iterates an update of the form:

\[
X_{k+1}
=
1.5X_k - 0.5X_k(X_k^\mathsf{T}X_k)
\]

The default configuration uses five iterations. One-dimensional parameters take the AdamW branch; other non-matrix parameters take the Lion branch. <code>min_ns_dim</code> can restrict which matrices are eligible. The implementation keeps these numerically sensitive GEMMs in FP32 and fuses the affine update into a separate kernel.

---

## Quantization and model formats

### Quantization APIs

The training/quantization module defines these modes:

| Mode | Description |
|---|---|
| FP8 E4M3 | FP8 encoding with configurable per-channel behavior |
| FP8 E5M2 | FP8 encoding with configurable per-channel behavior |
| INT8 symmetric | Signed symmetric quantization |
| INT8 asymmetric | Per-tensor affine quantization with a minimum-value anchor |
| INT4 symmetric | Group-wise packed four-bit quantization |

The model's inference weight dispatch also recognizes GGML-style <code>Q4_0</code>, <code>Q4_1</code> and <code>Q8_0</code> tensor dtypes. CUDA can use the fused Q4 path when it is enabled; otherwise quantized weights can be materialized into half-precision buffers for supported operations.

### INT4 group quantization

For each group:

\[
s = \frac{\max_i |w_i|}{7}
\qquad
q_i = \operatorname{clip}\left(\operatorname{round}(w_i/s),-8,7\right)
\]

Two signed four-bit values are packed into each byte. The original shape, element count, group size and per-group scales are retained for dequantization.

### INT8 asymmetric minimum-anchor representation

The asymmetric path stores the minimum source value \(x_{min}\) as an anchor. For a non-constant range:

\[
s = \frac{255}{x_{max}-x_{min}}
\]

\[
q = \operatorname{clip}
\left(
\operatorname{round}\left((x-x_{min})s-128\right),
-128,127
\right)
\]

Dequantization is:

\[
\hat x = x_{min} + \frac{q+128}{s}
\]

This avoids storing a very large floating offset for one-sided ranges. The API rejects <code>quantize_with_scales</code> and <code>update_quantization_scales</code> for this asymmetric mode because the minimum anchor is required in addition to the scale.

### Checkpoint and exchange formats

The source tree includes:

- GGUF reader/writer support, tensor metadata, model configuration metadata and tokenizer metadata (tokens, scores, token types, merges and special-token IDs).
- Hugging Face checkpoint loading and Safetensors writer code.
- Tokenizer and chat-template support.
- Native GBIN training shards described below.

Training expects trainable master weights in FP32. If half/quantized weight storage is selected, the training path checks that trainable parameters still have FP32 masters; frozen base weights with trainable LoRA adapters are a supported separate configuration. Do not assume that an inference quantized tensor is automatically a trainable master parameter.

---

## Data pipeline

The trainer consumes GBIN shards. The current shard header defines:

- GBIN magic and version (version 2 in <code>training/dataloader.h</code>).
- Token storage dtype, flags, token count and document count.
- Vocabulary size and tokenizer fingerprint.
- An optional loss-mask flag.

<code>ShardWriter</code> writes documents; <code>Shard</code> can load a shard or read windows in streaming mode. <code>DataLoader</code> can open explicit shard paths, a directory/prefix, or a domain mixture. Batches contain token IDs, targets and segment IDs, along with the number of supervised tokens.

When sequence packing is enabled, document boundaries are represented through segment IDs. The attention and Mamba kernels use these IDs to prevent information from one packed document from leaking into another. The target mask controls which tokens contribute to the loss.

The data pipeline expects token IDs that match the model vocabulary and tokenizer fingerprint. Keep the tokenizer, model config and training shards from the same data preparation run.

---

## Build and test

### Docker build for an NVIDIA T4 (SM75)

The repository Dockerfile uses NVIDIA CUDA 12.4.1 on Ubuntu 22.04, builds Release mode with Ninja, enables CUDA and OpenMP, and defaults to CUDA architecture 75:

~~~bash
docker build -t ghassan-ai:t4 --build-arg CUDA_ARCHITECTURES=75 .
~~~

Run the container with GPU access:

~~~bash
docker run --rm --gpus all -it ghassan-ai:t4
~~~

The image's default command is the inference CLI help. For an interactive shell:

~~~bash
docker run --rm --gpus all -it --entrypoint bash ghassan-ai:t4
~~~

### Native CMake build

For a machine with a compatible CUDA toolkit:

~~~bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGAI_ENABLE_CUDA=ON \
  -DGAI_ENABLE_OPENMP=ON \
  -DGAI_FAST_MATH=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=75

cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
~~~

For a CPU-only build:

~~~bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGAI_ENABLE_CUDA=OFF \
  -DGAI_ENABLE_OPENMP=ON

cmake --build build --parallel
ctest --test-dir build --output-on-failure
~~~

Useful CMake switches include:

| Option | Default | Purpose |
|---|---:|---|
| <code>GAI_ENABLE_CUDA</code> | ON | Enable NVIDIA CUDA backend if a compiler/toolkit is found |
| <code>GAI_ENABLE_HIP</code> | OFF | Enable HIP when ROCm tooling is present |
| <code>GAI_ENABLE_SYCL</code> | OFF | Enable SYCL when a suitable compiler is present |
| <code>GAI_ENABLE_XLA</code> | OFF | Enable XLA interface/program-generation code |
| <code>GAI_ENABLE_OPENMP</code> | ON | Enable OpenMP CPU parallelism when available |
| <code>GAI_FAST_MATH</code> | OFF | Enable CUDA fast-math options |
| <code>GAI_LTO</code> | OFF | Enable link-time optimization |
| <code>GAI_ENABLE_NCCL</code> | ON | Enable NCCL integration when dependencies are available |
| <code>GAI_ENABLE_MPI</code> | OFF | Enable MPI support when dependencies are available |
| <code>GAI_ENABLE_PARQUET</code> | OFF | Enable optional Arrow/Parquet integration |

### Built executables

The CMake project defines these main executables:

- <code>ghassan-ai</code> — inference and model inspection CLI.
- <code>gai_train</code> — training CLI.
- <code>gai_data</code> — data-preparation CLI.

Use the executable's <code>--help</code> output for the exact flags supported by the current build. Example:

~~~bash
./build/bin/ghassan-ai --help
./build/bin/gai_train --help
./build/bin/gai_data --help
~~~

### Registered tests

When the relevant backend and source files are present, CMake registers:

- <code>cpu_regression</code>
- <code>cpu_core</code>
- <code>cuda_attention_parity</code>
- <code>cuda_optimizer_parity</code>
- <code>optimizer_bench_help</code>

GPU tests return the configured skip code when no CUDA device is available. A CI green state with skipped GPU tests means the binary compiled and the no-device skip behavior worked; run the parity executables on a physical GPU to validate kernels.

On a CUDA device, run the attention test directly:

~~~bash
./build/bin/gai_cuda_attention_test
~~~

It compares CPU and CUDA forward/backward results across head dimensions 32, 64 and 128, grouped-query attention, packed segments and sliding-window masking. The CUDA optimizer parity test is also built when CUDA is enabled.

---

## Benchmarking responsibly

Do not publish a tokens-per-second or milliseconds-per-token number without recording the exact conditions. Performance depends on the checkpoint, layer map, vocabulary, batch size, prompt length, generated length, precision, KV-cache dtype, GPU, clocks, power limits and software versions.

For each benchmark run, record at least:

| Field | Record |
|---|---|
| Git commit | Full SHA |
| GPU / CPU | Exact device name and memory |
| Driver / CUDA | Exact versions |
| Build | Release/Debug, target SM, CMake options |
| Model | Checkpoint identifier and complete model config |
| Precision | Weight storage, GEMM mode and KV-cache dtype |
| Workload | Batch size, prompt tokens, generated tokens, context length |
| Warm-up | Number of warm-up iterations |
| Repetitions | Number of measured repetitions |
| Prefill | Prompt tokens/second and time to first token |
| Decode | Generated tokens/second and milliseconds/token |
| Memory | Peak allocated/reserved GPU memory |
| Correctness | Test result, output token count and any parity tolerance |

Report prefill and decode separately. Prefill processes many tokens at once; decode typically processes one new token while reading the existing K/V cache. A single average can hide this difference.

The repository includes <code>--bench</code> / profiling-related CLI paths and an optimizer benchmark executable; inspect each executable's help before relying on a particular command-line combination. No fixed performance figures are published here because a reproducible target-hardware measurement is required.

---

## Repository map

| Path | Responsibility |
|---|---|
| <code>core/</code> | Tensor/storage abstractions, device dispatch, data types and common operators |
| <code>cuda/</code> | CUDA kernels for attention, Mamba, MoE, optimizers and device utilities |
| <code>backends/</code> | HIP, SYCL and XLA backend code |
| <code>model/</code> | <code>ModelConfig</code>, parameter layout, activations, forward/backward, memory planning |
| <code>training/</code> | Trainer, optimizer, scheduler, GBIN dataloader, distributed support and checkpoints |
| <code>inference/</code> | Generation, sampling, KV cache and chat session |
| <code>tokenizer/</code> | Tokenizer and chat-template handling |
| <code>quantization/</code> | Quantization APIs and training/fake-quantization helpers |
| <code>format/</code> | GGUF, Hugging Face checkpoint/Safetensors and optional Parquet format code |
| <code>tools/</code> | Inference, training, data and benchmark command-line programs |
| <code>tests/</code> | CPU regressions, CUDA parity tests and core tests |

---

## Known limitations and next validation steps

1. **Run CUDA parity on a physical T4.** The current CI successfully compiles the CUDA code, but the CUDA attention and optimizer runtime tests are skipped on a runner without a GPU. T4 parity is the next required hardware validation.
2. **Benchmark the recompute backward path.** It removes the quadratic probability cache, but recomputes probabilities and uses atomic accumulation for dK/dV. Measure step time and peak memory on the target workload before claiming a speedup.
3. **Validate non-CUDA backends on their target devices.** HIP and SYCL code is present, but this README does not claim AMD/Intel runtime parity. XLA runtime integration remains incomplete.
4. **Do not confuse micro-batch splitting with activation recomputation.** The legacy <code>activation_checkpointing</code> setting currently splits the batch; it does not implement full layer-wise activation checkpoint/recompute.
5. **Treat memory-plan values as estimates.** Validate peak memory under the actual checkpoint, batch, context, optimizer, precision and device settings.
6. **Do not assume a universal context length or model size.** <code>max_seq_len</code>, layer count, layer types, vocabulary, Mamba dimensions and MoE dimensions come from the selected config/checkpoint. The default struct value is not a model card.
7. **True gradient checkpointing is not implemented.** <code>training/grad_checkpoint.cpp</code> contains fail-fast stub entry points. The trainer's legacy <code>activation_checkpointing</code> option only splits batch rows into micro-batches; it does not recompute transformer or Mamba blocks.
8. **Distributed parallelism is narrower than the folder name suggests.** The model-parallel context rejects tensor-parallel and pipeline-parallel sizes above one. The training distributed path provides data-parallel gradient synchronization. <code>training.ddp_grad_compression=true</code> is rejected during config parsing; do not enable it.
9. **Checkpoint drift has two modes.** Exact resume rejects compute-affecting recipe differences. Migration/non-strict checkpoint loading may accept numeric recipe drift with a warning; the trainer separately requires the explicit <code>allow_recipe_drift</code> opt-in before proceeding with the corresponding drift.
10. **GPU sampling has a guarded fast path.** CUDA greedy sampling performs argmax on-device; supported top-k sampling copies only the selected candidates to the host. Other cases use the host sampler and transfer the full logits vector. The fast path is bounded by supported vocabulary/top-k/history limits and falls back when those limits are exceeded; it also falls back to the full-vocabulary CPU sampler if the device reduction yields invalid candidate IDs or positive-infinite logits, preserving the CPU sampler's non-finite handling.
11. **GQA backward uses atomic accumulation for shared K/V gradients.** Multiple query heads can contribute to the same KV head, so the CUDA implementation uses atomic adds for correctness. This may create contention; quantify it on target hardware before claiming backward throughput.
12. **Initialization expects FP32 master weights.** <code>Model::init_weights()</code> intentionally refuses FP16/quantized weight storage rather than silently initializing inference-only representations as trainable masters.
13. **Some audit notes are not compiler defects.** The <code>device_alloc</code> <code>DType</code> argument is unnamed in the implementation, so it does not produce an unused-parameter warning. In CUDA <code>moe_backward_impl</code>, <code>s_dact</code> is explicitly cast to void; the CPU MoE backward implementation requires and uses that scratch buffer, so the shared argument must not be removed from the common API.
14. **The CPU <code>gemm_nn_half</code> fallback stages its FP16 right-hand matrix as FP32 before calling the optimized FP32 GEMM.** This is correct and amortizes conversion across the product, but costs a temporary allocation and an extra read/write pass. Size arithmetic and zero-inner-dimension behavior are guarded; a direct F16 CPU GEMM should only replace this path after representative benchmarks show a benefit.

These boundaries are intentional. The goal is to document what the source and current tests support, not to turn planned work into a claimed feature.

---

## License

The repository currently contains two license texts: [LICENSE](LICENSE) (Apache License 2.0) and [LICENSE-MIT](LICENSE-MIT) (MIT). The source tree does not state whether these are alternative project-wide licenses or apply to different files/components. Confirm the intended licensing relationship and file scope before making redistribution or relicensing claims.
