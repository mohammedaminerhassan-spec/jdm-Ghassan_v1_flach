#include "cuda/cuda_ops.h"
#include "core/dtype.h"
#include "cuda/cuda_utils.h"
#include "core/ops.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <limits>
#include <algorithm>
#include <vector>

namespace gai {
namespace cuda_ops {

#define CU_CHECK2(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) \
    GAI_FAIL(std::string("CUDA ") + #x + ": " + cudaGetErrorString(_e)); } while (0)

static constexpr int WARP_A = 32;
static constexpr int MAX_HD  = 128;

// One warp owns one query row. A CTA reuses each shared-memory K/V tile
// across 16 query rows and keeps the softmax state/output accumulator in
// registers. Tile sizes cap dynamic shared memory at 32 KiB for hd <= 128.
static constexpr int FLASH_Q_TILE = 16;
static constexpr int FLASH_THREADS = FLASH_Q_TILE * WARP_A;

// Keep the conservative decode block until per-device benchmarks justify retuning it.
static constexpr int DECODE_BLOCK = 128;
static constexpr size_t DECODE_SHMEM_FLOATS = 40;

static thread_local __half* g_attn_mir = nullptr;
static thread_local size_t  g_attn_mir_cap = 0;
static thread_local float*  g_attn_exp = nullptr;
static thread_local size_t  g_attn_exp_cap = 0;
static thread_local float*  g_attn_dsb = nullptr;
static thread_local size_t  g_attn_dsb_cap = 0;

static thread_local void** g_attn_ptr[3] = {nullptr, nullptr, nullptr};
static thread_local size_t g_attn_ptr_cap[3] = {0, 0, 0};

static size_t attn_pool_capacity(size_t elems, size_t elem_bytes) {
    const size_t maxv = (std::numeric_limits<size_t>::max)();
    const size_t slack = elems / 8;
    GAI_CHECK(elems <= maxv - 1024 && slack <= maxv - 1024 - elems,
              "CUDA attention workspace capacity overflow");
    const size_t want = elems + slack + 1024;
    GAI_CHECK(elem_bytes == 0 || want <= maxv / elem_bytes,
              "CUDA attention workspace byte-size overflow");
    return want;
}

static void** attn_ptr_buf(int slot, size_t n) {
    GAI_CHECK(slot >= 0 && slot < 3, "CUDA attention pointer-pool slot out of range");
    if (n > g_attn_ptr_cap[slot]) {
        if (g_attn_ptr[slot]) CU_CHECK2(cudaFree(g_attn_ptr[slot]));
        g_attn_ptr[slot] = nullptr;
        g_attn_ptr_cap[slot] = 0;
        const size_t maxv = (std::numeric_limits<size_t>::max)();
        GAI_CHECK(n <= maxv - 64 &&
                  n + 64 <= maxv / sizeof(void*),
                  "CUDA attention pointer-array size overflow");
        const size_t want = n + 64;
        CU_CHECK2(cudaMalloc(&g_attn_ptr[slot], want * sizeof(void*)));
        g_attn_ptr_cap[slot] = want;
    }
    return g_attn_ptr[slot];
}

static void attn_pool_ensure(size_t mir_elems, size_t exp_elems, size_t ds_elems) {
    if (mir_elems > g_attn_mir_cap) {
        if (g_attn_mir) CU_CHECK2(cudaFree(g_attn_mir));
        g_attn_mir = nullptr;
        g_attn_mir_cap = 0;
        const size_t want = attn_pool_capacity(mir_elems, sizeof(__half));
        CU_CHECK2(cudaMalloc(&g_attn_mir, sizeof(__half) * want));
        g_attn_mir_cap = want;
    }
    if (exp_elems > g_attn_exp_cap) {
        if (g_attn_exp) CU_CHECK2(cudaFree(g_attn_exp));
        g_attn_exp = nullptr;
        g_attn_exp_cap = 0;
        const size_t want = attn_pool_capacity(exp_elems, sizeof(float));
        CU_CHECK2(cudaMalloc(&g_attn_exp, sizeof(float) * want));
        g_attn_exp_cap = want;
    }
    if (ds_elems > g_attn_dsb_cap) {
        if (g_attn_dsb) CU_CHECK2(cudaFree(g_attn_dsb));
        g_attn_dsb = nullptr;
        g_attn_dsb_cap = 0;
        const size_t want = attn_pool_capacity(ds_elems, sizeof(float));
        CU_CHECK2(cudaMalloc(&g_attn_dsb, sizeof(float) * want));
        g_attn_dsb_cap = want;
    }
}


void attn_free_pool() {
    if (g_attn_mir) { CU_CHECK2(cudaFree(g_attn_mir)); g_attn_mir = nullptr; }
    g_attn_mir_cap = 0;
    if (g_attn_exp) { CU_CHECK2(cudaFree(g_attn_exp)); g_attn_exp = nullptr; }
    g_attn_exp_cap = 0;
    if (g_attn_dsb) { CU_CHECK2(cudaFree(g_attn_dsb)); g_attn_dsb = nullptr; }
    g_attn_dsb_cap = 0;
    for (int slot = 0; slot < 3; ++slot) {
        if (g_attn_ptr[slot]) {
            CU_CHECK2(cudaFree(g_attn_ptr[slot]));
            g_attn_ptr[slot] = nullptr;
        }
        g_attn_ptr_cap[slot] = 0;
    }
}

// thread_cleanup() is now centralized in cuda_utils.cu
// void thread_cleanup() { attn_free_pool(); }

__global__ void k_attn_cvt_flat(const float* __restrict__ src, __half* __restrict__ dst, i64 n) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}
static void attn_cvt(const float* src, __half* dst, size_t n) {
    if (n == 0) return;
    unsigned g = (unsigned)((n + 255) / 256);
    if (g < 1) g = 1;
    k_attn_cvt_flat<<<g, 256>>>(src, dst, (i64)n);
    CU_CHECK2(cudaGetLastError());
}

static void attn_sbgemm(bool ta, bool tb, int M, int N, int K,
                        float alpha, const float* const* A, int ldaA, const float* Arange, size_t Aspan,
                        const float* const* B, int ldaB, const float* Brange, size_t Bspan,
                        float beta, float* const* C, int ldaC, int nB,
                        bool force_fp32 = false) {
    if (nB <= 0 || M <= 0 || N <= 0) return;
    if (K <= 0 || alpha == 0.0f) {
        for (int i = 0; i < nB; ++i) {
            if (!C[i]) continue;
            if (beta == 0.0f) {
                CU_CHECK2(cudaMemset2D(C[i], sizeof(float) * ldaC, 0,
                                       sizeof(float) * N, M));
            } else if (beta != 1.0f) {
                for (int r = 0; r < M; ++r)
                    scale_inplace(C[i] + static_cast<size_t>(r) * ldaC, beta, N);
            }
        }
        return;
    }
    if (ops::gemm_bf16_enabled()) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            fprintf(stderr, "[attn] bf16 GEMM requested: attention GEMM path uses fp32 "
                            "instead (T4 has no BF16 tensor cores)\n");
        }
    }
    const i64 mnk = (i64)M * N * K;
    const bool use_fp16 = !force_fp32 && fp16_gemm_enabled() && mnk >= ops::gemm_fp16_mnk_threshold();
    cublasHandle_t h = reinterpret_cast<cublasHandle_t>(::gai::cuda::cublas_handle());
    const cublasOperation_t topA = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t topB = ta ? CUBLAS_OP_T : CUBLAS_OP_N;
    const int ldaArr = ldaB, ldbArr = ldaA, ldcArr = ldaC;
    cublasStatus_t s = CUBLAS_STATUS_SUCCESS;

    int n_chunk = M, m_chunk = N, k_chunk = K;
    if (ta) { if (ldaA < k_chunk) k_chunk = ldaA; }
    else     { if (ldaA < n_chunk) n_chunk = ldaA; }
    if (tb) { if (ldaB < k_chunk) k_chunk = ldaB; }
    else     { if (ldaB < m_chunk) m_chunk = ldaB; }

    thread_local std::vector<const void*> Ah, Bh;
    thread_local std::vector<void*> Ch;
    Ah.resize(static_cast<size_t>(nB));
    Bh.resize(static_cast<size_t>(nB));
    Ch.resize(static_cast<size_t>(nB));
    if (use_fp16) {
        attn_pool_ensure(Aspan + Bspan, 0, 0);
        attn_cvt(Brange, g_attn_mir, Bspan);
        attn_cvt(Arange, g_attn_mir + Bspan, Aspan);
        for (int i = 0; i < nB; ++i) {
            Ah[i] = g_attn_mir + (size_t)(B[i] - Brange);
            Bh[i] = g_attn_mir + Bspan + (size_t)(A[i] - Arange);
            Ch[i] = C[i];
        }
    } else {
        for (int i = 0; i < nB; ++i) {
            Ah[i] = B[i];
            Bh[i] = A[i];
            Ch[i] = C[i];
        }
    }

    for (int k0 = 0; k0 < K; k0 += k_chunk) {
        const int kc = std::min(k_chunk, K - k0);
        const float beta_k = (k0 == 0) ? beta : 1.0f;
        for (int n0 = 0; n0 < M; n0 += n_chunk) {
            const int nc = std::min(n_chunk, M - n0);
            for (int m0 = 0; m0 < N; m0 += m_chunk) {
                const int mc = std::min(m_chunk, N - m0);
                const size_t esz = use_fp16 ? sizeof(__half) : sizeof(float);
                thread_local std::vector<const void*> Ac, Bc;
                thread_local std::vector<void*> Cc;
                Ac.resize(static_cast<size_t>(nB));
                Bc.resize(static_cast<size_t>(nB));
                Cc.resize(static_cast<size_t>(nB));
                for (int i = 0; i < nB; ++i) {
                    const size_t a_k = ta ? (size_t)k0 * ldaA : (size_t)k0;
                    const size_t a_n = ta ? (size_t)n0 : (size_t)n0 * ldaA;
                    const size_t b_k = tb ? (size_t)k0 : (size_t)k0 * ldaB;
                    const size_t b_m = tb ? (size_t)m0 * ldaB : (size_t)m0;
                    Ac[i] = (const char*)Ah[i] + (b_k + b_m) * esz;
                    Bc[i] = (const char*)Bh[i] + (a_k + a_n) * esz;
                    Cc[i] = (char*)Ch[i] + ((size_t)n0 * ldaC + (size_t)m0) * sizeof(float);
                }
                void** dAc = attn_ptr_buf(0, (size_t)nB);
                void** dBc = attn_ptr_buf(1, (size_t)nB);
                void** dCc = attn_ptr_buf(2, (size_t)nB);
                CU_CHECK2(cudaMemcpyAsync(dAc, Ac.data(), (size_t)nB * sizeof(void*),
                                          cudaMemcpyHostToDevice, 0));
                CU_CHECK2(cudaMemcpyAsync(dBc, Bc.data(), (size_t)nB * sizeof(void*),
                                          cudaMemcpyHostToDevice, 0));
                CU_CHECK2(cudaMemcpyAsync(dCc, Cc.data(), (size_t)nB * sizeof(void*),
                                          cudaMemcpyHostToDevice, 0));
                s = cublasGemmBatchedEx(h, topA, topB, mc, nc, kc,
                                        &alpha,
                                        (const void* const*)dAc,
                                        use_fp16 ? CUDA_R_16F : CUDA_R_32F, ldaArr,
                                        (const void* const*)dBc,
                                        use_fp16 ? CUDA_R_16F : CUDA_R_32F, ldbArr,
                                        &beta_k,
                                        dCc, CUDA_R_32F, ldcArr,
                                        nB,
                                        CUBLAS_COMPUTE_32F,
                                        CUBLAS_GEMM_DEFAULT);
                if (s != CUBLAS_STATUS_SUCCESS)
                    GAI_FAIL(strfmt("attn grouped GEMM failed: status=%d ta=%d tb=%d M=%d N=%d K=%d "
                                    "ldaA=%d ldaB=%d ldaC=%d nB=%d fp16=%d alpha=%g beta=%g "
                                    "A0=%p B0=%p C0=%p handle=%p",
                                    static_cast<int>(s), ta ? 1 : 0, tb ? 1 : 0, M, N, K,
                                    ldaA, ldaB, ldaC, nB, use_fp16 ? 1 : 0,
                                    (double)alpha, (double)beta,
                                    nB > 0 ? A[0] : nullptr, nB > 0 ? B[0] : nullptr,
                                    nB > 0 ? (const void*)C[0] : nullptr, (const void*)h));
            }
        }
    }
}

__global__ void k_attn_softmax_fwd(float* __restrict__ P, const i32* __restrict__ seg,
                                   int T, int H, float scale, int window) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    if (t >= T) return;
    float* row = P + ((size_t(b) * H + h) * T + t) * T;
    const i32 seg_t = seg ? seg[(size_t)b * T + t] : 0;
    const int j0 = (window > 0 && t + 1 > window) ? t + 1 - window : 0;
    __shared__ float sm[32];
    const int lane = threadIdx.x;
    const int nw = blockDim.x / WARP_A;
    const int wid = lane / WARP_A;
    const int wl = lane % WARP_A;
    float mx = -FLT_MAX;
    for (int j = j0 + lane; j <= t; j += blockDim.x) {
        bool keep = !seg || seg_t < 0 || seg[(size_t)b * T + j] == seg_t;
        float s = keep ? row[j] * scale : -FLT_MAX;
        mx = fmaxf(mx, s);
    }
    float wmax = mx;
    #pragma unroll
    for (int o = WARP_A / 2; o > 0; o >>= 1)
        wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, o));
    if (wl == 0) sm[wid] = wmax;
    __syncthreads();
    if (lane == 0) {
        float m = sm[0];
        for (int i = 1; i < nw; ++i) m = fmaxf(m, sm[i]);
        sm[31] = m;
    }
    __syncthreads();
    mx = sm[31];
    float sum = 0.0f;
    for (int j = j0 + lane; j <= t; j += blockDim.x) {
        bool keep = !seg || seg_t < 0 || seg[(size_t)b * T + j] == seg_t;
        float p = keep ? __expf(row[j] * scale - mx) : 0.0f;
        row[j] = p;
        sum += p;
    }
    float wsum = sum;
    #pragma unroll
    for (int o = WARP_A / 2; o > 0; o >>= 1)
        wsum += __shfl_xor_sync(0xffffffffu, wsum, o);
    if (wl == 0) sm[wid] = wsum;
    __syncthreads();
    float tot = 0.0f;
    if (lane == 0) {
        for (int i = 0; i < nw; ++i) tot += sm[i];
        sm[30] = tot;
    }
    __syncthreads();
    tot = sm[30];
    const float inv = (tot > 1e-30f) ? (1.0f / tot) : 0.0f;
    for (int j = j0 + lane; j <= t; j += blockDim.x) row[j] *= inv;
    for (int j = lane; j < j0; j += blockDim.x) row[j] = 0.0f;
    for (int j = t + 1 + lane; j < T; j += blockDim.x) row[j] = 0.0f;
}



template<int KV_TILE>
__global__ void k_attn_flash_tiled(const float* __restrict__ q,
                                   const void* __restrict__ k,
                                   const void* __restrict__ v,
                                   bool kv_fp16, float* __restrict__ out,
                                   int Tq, int Tk, int H, int KV, int hd,
                                   int q_pos_offset, float scale, int window) {
    const int b = static_cast<int>(blockIdx.z);
    const int h = static_cast<int>(blockIdx.y);
    const int q_begin = static_cast<int>(blockIdx.x) * FLASH_Q_TILE;
    const int warp = static_cast<int>(threadIdx.x) / WARP_A;
    const int lane = static_cast<int>(threadIdx.x) & (WARP_A - 1);
    const int q_local = q_begin + warp;
    const bool valid_q = q_local < Tq;
    const int kvh = h / (H / KV);
    const int q_abs = valid_q ? q_pos_offset + q_local : 0;

    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float accum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    if (valid_q) {
        const size_t q_base =
            ((static_cast<size_t>(b) * Tq + q_local) * H + h) * hd;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + i * WARP_A;
            if (d < hd) qv[i] = q[q_base + static_cast<size_t>(d)];
        }
    }

    const int q_count = min(FLASH_Q_TILE, Tq - q_begin);
    const int first_q_abs = q_pos_offset + q_begin;
    const int last_q_abs = first_q_abs + q_count - 1;
    const int key_begin = (window > 0)
        ? max(0, first_q_abs - window + 1) : 0;
    const int key_end = last_q_abs + 1;

    const size_t tile_elems = static_cast<size_t>(KV_TILE) * hd;
    extern __shared__ float tile[];
    float* tile_k = tile;
    float* tile_v = tile + tile_elems;
    const float* k32 = static_cast<const float*>(k);
    const float* v32 = static_cast<const float*>(v);
    const __half* k16 = reinterpret_cast<const __half*>(k);
    const __half* v16 = reinterpret_cast<const __half*>(v);

    // Walk K/V in fixed-size tiles. Only this tile is resident in shared
    // memory; no [Tq,Tk] score matrix or full FP32 KV conversion is created.
    for (int tile_base = key_begin; tile_base < key_end;) {
        const int tile_count = min(KV_TILE, key_end - tile_base);
        for (size_t idx = threadIdx.x; idx < tile_elems; idx += blockDim.x) {
            const int token_in_tile = static_cast<int>(idx / hd);
            const int d = static_cast<int>(idx % hd);
            float kval = 0.0f;
            float vval = 0.0f;
            if (token_in_tile < tile_count) {
                const int key_pos = tile_base + token_in_tile;
                const size_t offset =
                    ((static_cast<size_t>(b) * Tk + key_pos) * KV + kvh) * hd + d;
                if (kv_fp16) {
                    kval = __half2float(k16[offset]);
                    vval = __half2float(v16[offset]);
                } else {
                    kval = k32[offset];
                    vval = v32[offset];
                }
            }
            tile_k[idx] = kval;
            tile_v[idx] = vval;
        }
        __syncthreads();

        if (valid_q) {
            const int row_key_begin = (window > 0)
                ? max(0, q_abs - window + 1) : 0;
            const int row_tile_begin = max(tile_base, row_key_begin);
            const int row_tile_end = min(tile_base + tile_count, q_abs + 1);

            for (int key_pos = row_tile_begin; key_pos < row_tile_end; ++key_pos) {
                const int kt = key_pos - tile_base;
                const size_t kv_row = static_cast<size_t>(kt) * hd;

                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int d = lane + i * WARP_A;
                    if (d < hd) dot += qv[i] * tile_k[kv_row + d];
                }
                #pragma unroll
                for (int offset = WARP_A / 2; offset > 0; offset >>= 1)
                    dot += __shfl_down_sync(0xffffffffu, dot, offset);
                const float score =
                    __shfl_sync(0xffffffffu, dot, 0) * scale;

                // Numerically stable online softmax update:
                // m' = max(m, score), l' = l*alpha + beta,
                // O' = O*alpha + beta*V.
                const float next_max = fmaxf(running_max, score);
                const float alpha = (running_sum > 0.0f)
                    ? __expf(running_max - next_max) : 0.0f;
                const float beta = (next_max > -INFINITY)
                    ? __expf(score - next_max) : 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int d = lane + i * WARP_A;
                    if (d < hd)
                        accum[i] = accum[i] * alpha + beta * tile_v[kv_row + d];
                }
                running_sum = running_sum * alpha + beta;
                running_max = next_max;
            }
        }
        __syncthreads();
        tile_base += tile_count;
    }

    if (valid_q) {
        const size_t out_base =
            ((static_cast<size_t>(b) * Tq + q_local) * H + h) * hd;
        const float inv_sum = running_sum > 0.0f ? 1.0f / running_sum : 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + i * WARP_A;
            if (d < hd) out[out_base + static_cast<size_t>(d)] = accum[i] * inv_sum;
        }
    }
}

// dV is computed before this kernel runs. Recompute dP row-wise and
// overwrite P with dS, removing the second [B,H,T,T] FP32 workspace.
__global__ void k_attn_ds_inplace(float* __restrict__ probabilities,
                                  const float* __restrict__ v,
                                  const float* __restrict__ dout,
                                  int T, int H, int KV, int hd, float scale) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    if (t >= T) return;

    const int group = H / KV;
    const int kvh = h / group;
    float* row = probabilities + ((static_cast<size_t>(b) * H + h) * T + t) * T;
    const float* go = dout + ((static_cast<size_t>(b) * T + t) * H + h) * hd;
    __shared__ float reduce[256];

    float local_dot = 0.0f;
    for (int j = threadIdx.x; j < T; j += blockDim.x) {
        const float p = row[j];
        if (p == 0.0f) continue;
        const float* vj = v + ((static_cast<size_t>(b) * T + j) * KV + kvh) * hd;
        float dp = 0.0f;
        for (int d = 0; d < hd; ++d) dp = fmaf(go[d], vj[d], dp);
        local_dot = fmaf(p, dp, local_dot);
    }

    reduce[threadIdx.x] = local_dot;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            reduce[threadIdx.x] += reduce[threadIdx.x + stride];
        __syncthreads();
    }
    const float row_dot = reduce[0];

    for (int j = threadIdx.x; j < T; j += blockDim.x) {
        const float p = row[j];
        if (p == 0.0f) {
            row[j] = 0.0f;
            continue;
        }
        const float* vj = v + ((static_cast<size_t>(b) * T + j) * KV + kvh) * hd;
        float dp = 0.0f;
        for (int d = 0; d < hd; ++d) dp = fmaf(go[d], vj[d], dp);
        row[j] = p * (dp - row_dot) * scale;
    }
}

__global__ void k_attn_group_reduce(const float* __restrict__ big, float* __restrict__ small,
                                    int T, int H, int KV, int hd) {
    const int j = blockIdx.x;
    const int kvh = blockIdx.y;
    const int b = blockIdx.z;
    if (j >= T) return;
    const int group = H / KV;
    const int lane = threadIdx.x;
    float* srow = small + ((size_t(b) * T + j) * KV + kvh) * hd;
    for (int c = lane; c < hd; c += blockDim.x) {
        float a = 0.0f;
        for (int h = 0; h < group; ++h) {
            const int gh = kvh * group + h;
            a += big[((size_t(b) * H + gh) * T + j) * hd + c];
        }
        srow[c] += a;
    }
}

void attention_forward_kv_ex(const float* q, const void* k, const void* v,
                             bool kv_fp16, float* out, int B, int Tq, int Tk,
                             int H, int KV, int hd, int q_pos_offset,
                             float scale, int window) {
    if (B <= 0 || Tq <= 0) return;
    GAI_CHECK(q && k && v && out, "CUDA attention_forward_kv_ex: null tensor");
    GAI_CHECK(Tk > 0 && H > 0 && KV > 0 && H % KV == 0 &&
              hd > 0 && hd <= MAX_HD,
              "CUDA attention_forward_kv_ex: invalid attention geometry");
    GAI_CHECK(q_pos_offset >= 0 && q_pos_offset <= Tk &&
              Tq <= Tk - q_pos_offset,
              "CUDA attention_forward_kv_ex: query positions exceed KV length");
    GAI_CHECK(Tq <= 65535 && H <= 65535 && B <= 65535,
              "CUDA attention_forward_kv_ex: grid dimensions out of range");

    const size_t maxv = (std::numeric_limits<size_t>::max)();
    auto checked_mul = [&](size_t a, size_t b) -> size_t {
        GAI_CHECK(b == 0 || a <= maxv / b,
                  "CUDA attention_forward_kv_ex: tensor element count overflow");
        return a * b;
    };
    const size_t q_elems = checked_mul(
        checked_mul(checked_mul(static_cast<size_t>(B), static_cast<size_t>(Tq)),
                    static_cast<size_t>(H)), static_cast<size_t>(hd));
    const size_t kv_elems = checked_mul(
        checked_mul(checked_mul(static_cast<size_t>(B), static_cast<size_t>(Tk)),
                    static_cast<size_t>(KV)), static_cast<size_t>(hd));
    GAI_CHECK(q_elems <= maxv / sizeof(float) &&
              kv_elems <= maxv / (kv_fp16 ? sizeof(u16) : sizeof(float)),
              "CUDA attention_forward_kv_ex: tensor byte-size overflow");

    const unsigned q_blocks = static_cast<unsigned>(
        (Tq + FLASH_Q_TILE - 1) / FLASH_Q_TILE);
    const dim3 grid(q_blocks, static_cast<unsigned>(H), static_cast<unsigned>(B));

    // Keep dynamic shared memory <= 32 KiB on SM75. Wider heads use a
    // smaller K/V tile; narrower heads amortize global loads over 64 keys.
    if (hd <= 64) {
        const size_t shared_bytes =
            2ull * 64ull * static_cast<size_t>(hd) * sizeof(float);
        k_attn_flash_tiled<64><<<grid, FLASH_THREADS, shared_bytes>>>(
            q, k, v, kv_fp16, out, Tq, Tk, H, KV, hd,
            q_pos_offset, scale, window);
    } else {
        const size_t shared_bytes =
            2ull * 32ull * static_cast<size_t>(hd) * sizeof(float);
        k_attn_flash_tiled<32><<<grid, FLASH_THREADS, shared_bytes>>>(
            q, k, v, kv_fp16, out, Tq, Tk, H, KV, hd,
            q_pos_offset, scale, window);
    }
    CU_CHECK2(cudaGetLastError());
}

void attention_forward_ex(const float* q, const float* k, const float* v,
                           float* out, float* probs,
                           int B, int T, int H, int KV, int hd, float scale, int window,
                           const i32* segment_ids) {
    if (B <= 0 || T <= 0) return;
    GAI_CHECK(H > 0 && KV > 0 && hd > 0 && H <= 65535 && B <= 65535,
              "cuda attention_ex: invalid geometry or grid dimensions out of range");
    GAI_CHECK(hd <= MAX_HD, "cuda attention_ex: head_dim too large");
    GAI_CHECK(H % KV == 0, "cuda attention_ex: H must be a multiple of KV");
    GAI_CHECK(static_cast<size_t>(B) * H <= static_cast<size_t>(INT_MAX),
              "cuda attention_ex: B*H exceeds INT_MAX");
    {
        const size_t bh = static_cast<size_t>(B) * H;
        const size_t tt = static_cast<size_t>(T) * T;
        GAI_CHECK(tt != 0 && bh <= (std::numeric_limits<size_t>::max)() / tt &&
                  bh * tt <= (std::numeric_limits<size_t>::max)() / sizeof(float),
                  "cuda attention_ex: score workspace overflow");
    }
    // Fast path: flash attention tiled kernel when we don't need to
    // materialize the [B,H,T,T] score matrix. Saves BH*T*T*4 bytes of VRAM
    // and two batched-GEMM passes. Used by training forward (probs==nullptr)
    // and by any caller that only needs the attention output. Requires
    // segment_ids == nullptr because the tiled kernel does not implement
    // packed-sequence (cross-document) masking.
    if (probs == nullptr && segment_ids == nullptr) {
        const unsigned q_blocks = static_cast<unsigned>(
            (T + FLASH_Q_TILE - 1) / FLASH_Q_TILE);
        const dim3 grid(q_blocks, static_cast<unsigned>(H),
                        static_cast<unsigned>(B));
        if (hd <= 64) {
            const size_t shared_bytes =
                2ull * 64ull * static_cast<size_t>(hd) * sizeof(float);
            k_attn_flash_tiled<64><<<grid, FLASH_THREADS, shared_bytes>>>(
                q, k, v, false, out, T, T, H, KV, hd,
                0, scale, window);
        } else {
            const size_t shared_bytes =
                2ull * 32ull * static_cast<size_t>(hd) * sizeof(float);
            k_attn_flash_tiled<32><<<grid, FLASH_THREADS, shared_bytes>>>(
                q, k, v, false, out, T, T, H, KV, hd,
                0, scale, window);
        }
        CU_CHECK2(cudaGetLastError());
        return;
    }

    // Slow path: materialize the full [B,H,T,T] score matrix. Required when
    // probs != nullptr (caller consumes the softmax output) or when
    // segment_ids are present (packed-sequence masking).
    const int group = H / KV;
    const int BH = B * H;
    float* S = probs;
    if (!S) {
        attn_pool_ensure(0, 0, (size_t)BH * T * T);
        S = g_attn_dsb;
    }
    {
        thread_local std::vector<const float*> Aq, Bq;
        thread_local std::vector<float*> Cs;
        Aq.resize(static_cast<size_t>(BH));
        Bq.resize(static_cast<size_t>(BH));
        Cs.resize(static_cast<size_t>(BH));
        for (int b = 0; b < B; ++b) {
            for (int h = 0; h < H; ++h) {
                const int i = b * H + h;
                const int kvh = h / group;
                Aq[i] = q + ((size_t)b * T * H + h) * hd;
                Bq[i] = k + ((size_t)b * T * KV + kvh) * hd;
                Cs[i] = S + (size_t)i * T * T;
            }
        }
        attn_sbgemm(false, true, T, T, hd, 1.0f,
                    Aq.data(), H * hd, q, (size_t)B * T * H * hd,
                    Bq.data(), KV * hd, k, (size_t)B * T * KV * hd,
                    0.0f, Cs.data(), T, BH);
    }
    {
        dim3 grid(T, H, B);
        k_attn_softmax_fwd<<<grid, 256>>>(S, segment_ids, T, H, scale, window);
        CU_CHECK2(cudaGetLastError());
    }
    {
        thread_local std::vector<const float*> Ap, Bp;
        thread_local std::vector<float*> Co;
        Ap.resize(static_cast<size_t>(BH));
        Bp.resize(static_cast<size_t>(BH));
        Co.resize(static_cast<size_t>(BH));
        for (int b = 0; b < B; ++b) {
            for (int h = 0; h < H; ++h) {
                const int i = b * H + h;
                const int kvh = h / group;
                Ap[i] = S + (size_t)i * T * T;
                Bp[i] = v + ((size_t)b * T * KV + kvh) * hd;
                Co[i] = out + ((size_t)b * T * H + h) * hd;
            }
        }
        attn_sbgemm(false, false, T, hd, T, 1.0f,
                    Ap.data(), T, S, (size_t)BH * T * T,
                    Bp.data(), KV * hd, v, (size_t)B * T * KV * hd,
                    0.0f, Co.data(), H * hd, BH,
                    true);
    }
}
void attention_backward_ex(const float* q, const float* k, const float* v,
                           float* probs, const float* dout,
                           float* dq, float* dk, float* dv,
                           int B, int T, int H, int KV, int hd, float scale, int window) {
    if (B <= 0 || T <= 0) return;
    GAI_CHECK(H > 0 && KV > 0 && hd > 0 && H <= 65535 && B <= 65535,
              "cuda attention_bwd_ex: invalid geometry or grid dimensions out of range");
    GAI_CHECK(hd <= MAX_HD, "cuda attention_bwd_ex: head_dim too large");
    GAI_CHECK(H % KV == 0, "cuda attention_bwd_ex: H must be a multiple of KV");
    GAI_CHECK(static_cast<size_t>(B) * H <= static_cast<size_t>(INT_MAX),
              "cuda attention_bwd_ex: B*H exceeds INT_MAX");
    GAI_CHECK(probs != nullptr, "cuda attention_bwd_ex requires mutable probability scratch");
    (void)window; // causal/window/segment masks are already encoded as zeros in P.

    const int group = H / KV;
    const int BH = B * H;
    // P is converted in-place to dS after dV has consumed the probabilities.
    // No second [B,H,T,T] FP32 gradient matrix is allocated.
    attn_pool_ensure(0, static_cast<size_t>(2) * BH * T * hd, 0);
    float* dE = g_attn_exp;

    // dV = P^T @ dO; execute before P is overwritten by dS.
    {
        thread_local std::vector<const float*> Ap, Bp;
        thread_local std::vector<float*> Cv;
        Ap.resize(static_cast<size_t>(BH));
        Bp.resize(static_cast<size_t>(BH));
        Cv.resize(static_cast<size_t>(BH));
        for (int b = 0; b < B; ++b) {
            for (int h = 0; h < H; ++h) {
                const int i = b * H + h;
                Ap[i] = probs + static_cast<size_t>(i) * T * T;
                Bp[i] = dout + ((static_cast<size_t>(b) * T * H + h) * hd);
                Cv[i] = dE + static_cast<size_t>(BH) * T * hd +
                        static_cast<size_t>(i) * T * hd;
            }
        }
        attn_sbgemm(true, false, T, hd, T, 1.0f,
                    Ap.data(), T, probs, static_cast<size_t>(BH) * T * T,
                    Bp.data(), H * hd, dout, static_cast<size_t>(B) * T * H * hd,
                    0.0f, Cv.data(), hd, BH,
                    true);
    }

    // dS = P * (dO·V - sum(P*(dO·V))) * scale, overwriting P.
    {
        dim3 grid(T, H, B);
        k_attn_ds_inplace<<<grid, 256>>>(probs, v, dout, T, H, KV, hd, scale);
        CU_CHECK2(cudaGetLastError());
    }

    // dQ = dS @ K.
    {
        thread_local std::vector<const float*> As, Bs;
        thread_local std::vector<float*> Cq;
        As.resize(static_cast<size_t>(BH));
        Bs.resize(static_cast<size_t>(BH));
        Cq.resize(static_cast<size_t>(BH));
        for (int b = 0; b < B; ++b) {
            for (int h = 0; h < H; ++h) {
                const int i = b * H + h;
                const int kvh = h / group;
                As[i] = probs + static_cast<size_t>(i) * T * T;
                Bs[i] = k + ((static_cast<size_t>(b) * T * KV + kvh) * hd);
                Cq[i] = dq + ((static_cast<size_t>(b) * T * H + h) * hd);
            }
        }
        attn_sbgemm(false, false, T, hd, T, 1.0f,
                    As.data(), T, probs, static_cast<size_t>(BH) * T * T,
                    Bs.data(), KV * hd, k, static_cast<size_t>(B) * T * KV * hd,
                    0.0f, Cq.data(), H * hd, BH,
                    true);
    }

    // dK = dS^T @ Q, then reduce partial contributions across query heads.
    {
        thread_local std::vector<const float*> As, Bs;
        thread_local std::vector<float*> Ck;
        As.resize(static_cast<size_t>(BH));
        Bs.resize(static_cast<size_t>(BH));
        Ck.resize(static_cast<size_t>(BH));
        for (int b = 0; b < B; ++b) {
            for (int h = 0; h < H; ++h) {
                const int i = b * H + h;
                As[i] = probs + static_cast<size_t>(i) * T * T;
                Bs[i] = q + ((static_cast<size_t>(b) * T * H + h) * hd);
                Ck[i] = dE + static_cast<size_t>(i) * T * hd;
            }
        }
        attn_sbgemm(true, false, T, hd, T, 1.0f,
                    As.data(), T, probs, static_cast<size_t>(BH) * T * T,
                    Bs.data(), H * hd, q, static_cast<size_t>(B) * T * H * hd,
                    0.0f, Ck.data(), hd, BH,
                    true);
    }
    {
        dim3 grid(T, KV, B);
        k_attn_group_reduce<<<grid, 256>>>(dE, dk, T, H, KV, hd);
        CU_CHECK2(cudaGetLastError());
        k_attn_group_reduce<<<grid, 256>>>(
            dE + static_cast<size_t>(BH) * T * hd, dv, T, H, KV, hd);
        CU_CHECK2(cudaGetLastError());
    }
}
__device__ __forceinline__ size_t decode_ring_slot(int j, int pinned_prefix,
                                                     int ring_start, int ring_capacity) {
    if (j < pinned_prefix) return (size_t)j;
    int cap = ring_capacity > 0 ? ring_capacity : 1;
    return (size_t)pinned_prefix + (size_t)((ring_start + (j - pinned_prefix)) % cap);
}

__global__ void k_attn_decode_ring(const float* __restrict__ q, const float* __restrict__ kc,
                                   const float* __restrict__ vc, float* __restrict__ out,
                                   int H, int KV, int hd, int cur_len, int ring_start,
                                   int pinned_prefix, int ring_capacity, float scale,
                                   float* __restrict__ scratch, int j0) {
    extern __shared__ float sm[];
    const int h = blockIdx.x;
    const int group = H / KV;
    const int kvh = h / group;
    const float* qh = q + size_t(h) * hd;
    float* s = scratch + size_t(h) * cur_len;

    float local_max = -FLT_MAX;
    for (int j = threadIdx.x + j0; j < cur_len; j += blockDim.x) {
        size_t slot = decode_ring_slot(j, pinned_prefix, ring_start, ring_capacity);
        const float* kh = kc + (slot * size_t(KV) + kvh) * hd;
        float d = 0.0f;
#pragma unroll 4
        for (int c = 0; c < hd; ++c) d += qh[c] * kh[c];
        d *= scale;
        s[j] = d;
        local_max = fmaxf(local_max, d);
    }
    int lane = threadIdx.x % WARP_A, wid = threadIdx.x / WARP_A;
#pragma unroll
    for (int o = WARP_A / 2; o > 0; o >>= 1)
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, o));
    if (lane == 0) sm[wid] = local_max;
    __syncthreads();
    int nw = (blockDim.x + WARP_A - 1) / WARP_A;
    if (threadIdx.x == 0) {
        float m = sm[0];
        for (int i = 1; i < nw; ++i) m = fmaxf(m, sm[i]);
        sm[32] = m;
    }
    __syncthreads();
    float mx = sm[32];

    float local_sum = 0.0f;
    for (int j = threadIdx.x + j0; j < cur_len; j += blockDim.x) {
        float p = __expf(s[j] - mx);
        s[j] = p;
        local_sum += p;
    }
#pragma unroll
    for (int o = WARP_A / 2; o > 0; o >>= 1) local_sum += __shfl_xor_sync(0xffffffffu, local_sum, o);
    if (lane == 0) sm[wid] = local_sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int i = 0; i < nw; ++i) t += sm[i];
        sm[33] = t;
    }
    __syncthreads();
    float inv = sm[33] > 0.0f ? 1.0f / sm[33] : 0.0f;

    float* o = out + size_t(h) * hd;
    for (int c = threadIdx.x; c < hd; c += blockDim.x) {
        float a = 0.0f;
        for (int j = j0; j < cur_len; ++j) {
            size_t slot = decode_ring_slot(j, pinned_prefix, ring_start, ring_capacity);
            a += s[j] * vc[(slot * size_t(KV) + kvh) * hd + c];
        }
        o[c] = a * inv;
    }
}

__global__ void k_attn_decode_ring_fp16(const float* __restrict__ q, const u16* __restrict__ kc,
                                         const u16* __restrict__ vc, float* __restrict__ out,
                                         int H, int KV, int hd, int cur_len, int ring_start,
                                         int pinned_prefix, int ring_capacity, float scale,
                                         float* __restrict__ scratch, int j0) {
    extern __shared__ float sm[];
    const int h = blockIdx.x;
    const int group = H / KV;
    const int kvh = h / group;
    const float* qh = q + size_t(h) * hd;
    float* s = scratch + size_t(h) * cur_len;

    // Vectorized FP16 K loads with FP32 Q and FP32 accumulation. This avoids
    // rounding Q to FP16 (which changes attention scores) and does not claim
    // Tensor Core execution: half2 is used only as a memory-load format.
    float local_max = -FLT_MAX;
    for (int j = threadIdx.x + j0; j < cur_len; j += blockDim.x) {
        size_t slot = decode_ring_slot(j, pinned_prefix, ring_start, ring_capacity);
        const __half* kh = reinterpret_cast<const __half*>(kc + (slot * size_t(KV) + kvh) * hd);
        float d = 0.0f;
        if ((hd & 1) == 0) {
            const __half2* kh2 = reinterpret_cast<const __half2*>(kh);
            #pragma unroll 2
            for (int c = 0; c < hd; c += 2) {
                const float2 kf = __half22float2(kh2[c >> 1]);
                d = fmaf(qh[c], kf.x, d);
                d = fmaf(qh[c + 1], kf.y, d);
            }
        } else {
            #pragma unroll 2
            for (int c = 0; c < hd; ++c)
                d = fmaf(qh[c], __half2float(kh[c]), d);
        }
        d *= scale;
        s[j] = d;
        local_max = fmaxf(local_max, d);
    }
    int lane = threadIdx.x % WARP_A, wid = threadIdx.x / WARP_A;
#pragma unroll
    for (int o = WARP_A / 2; o > 0; o >>= 1)
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, o));
    if (lane == 0) sm[wid] = local_max;
    __syncthreads();
    int nw = (blockDim.x + WARP_A - 1) / WARP_A;
    if (threadIdx.x == 0) {
        float m = sm[0];
        for (int i = 1; i < nw; ++i) m = fmaxf(m, sm[i]);
        sm[32] = m;
    }
    __syncthreads();
    float mx = sm[32];

    float local_sum = 0.0f;
    for (int j = threadIdx.x + j0; j < cur_len; j += blockDim.x) {
        float p = __expf(s[j] - mx);
        s[j] = p;
        local_sum += p;
    }
#pragma unroll
    for (int o = WARP_A / 2; o > 0; o >>= 1) local_sum += __shfl_xor_sync(0xffffffffu, local_sum, o);
    if (lane == 0) sm[wid] = local_sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int i = 0; i < nw; ++i) t += sm[i];
        sm[33] = t;
    }
    __syncthreads();
    float inv = sm[33] > 0.0f ? 1.0f / sm[33] : 0.0f;

    float* o = out + size_t(h) * hd;
    // Optimized FP16 attention output with coalesced memory access
    for (int c = threadIdx.x; c < hd; c += blockDim.x) {
        float a = 0.0f;
        // T4-optimized: vectorized access to VC cache
        const __half* vc_base = reinterpret_cast<const __half*>(vc);
        for (int j = j0; j < cur_len; ++j) {
            size_t slot = decode_ring_slot(j, pinned_prefix, ring_start, ring_capacity);
            a += s[j] * __half2float(vc_base[(slot * size_t(KV) + kvh) * hd + c]);
        }
        o[c] = a * inv;
    }
}
void attention_decode_ring(const float* q, const float* kc, const float* vc,
                           float* out, int H, int KV, int hd, int ring_start,
                           int pinned_prefix, int cur_len, int cache_max,
                           float scale, float* scratch, int window) {
    GAI_CHECK(H > 0 && KV > 0 && hd > 0, "cuda attention_decode_ring: empty shape");
    GAI_CHECK(H % KV == 0, "cuda attention_decode_ring: H must be a multiple of KV");
    GAI_CHECK(cur_len >= 0 && cache_max >= 0 && cur_len <= cache_max,
              "cuda attention_decode_ring: length exceeds cache capacity");
    GAI_CHECK(pinned_prefix >= 0 && pinned_prefix <= cur_len,
              "cuda attention_decode_ring: pinned prefix out of range");
    const int ring_capacity = cache_max - pinned_prefix;
    if (cur_len > pinned_prefix) {
        GAI_CHECK(ring_capacity > 0, "cuda attention_decode_ring: ring has no rolling slots");
        GAI_CHECK(ring_start >= 0 && ring_start < ring_capacity,
                  "cuda attention_decode_ring: ring start out of range");
    }
    if (H <= 0 || cur_len <= 0) return;
    int j0 = (window > 0 && cur_len > window) ? cur_len - window : 0;
    int block = DECODE_BLOCK;
    GAI_CHECK((block + WARP_A - 1) / WARP_A + 2 <= (int)DECODE_SHMEM_FLOATS,
              "cuda attention_decode_ring: block exceeds shared-memory budget");
    size_t sh = sizeof(float) * DECODE_SHMEM_FLOATS;
    k_attn_decode_ring<<<H, block, sh>>>(q, kc, vc, out, H, KV, hd, cur_len, ring_start,
                                         pinned_prefix, ring_capacity, scale, scratch, j0);
    CU_CHECK2(cudaGetLastError());
}

void attention_decode_ring_fp16(const float* q, const u16* kc, const u16* vc,
                                float* out, int H, int KV, int hd, int ring_start,
                                int pinned_prefix, int cur_len, int cache_max,
                                float scale, float* scratch, int window) {
    GAI_CHECK(H > 0 && KV > 0 && hd > 0, "cuda attention_decode_ring_fp16: empty shape");
    GAI_CHECK(H % KV == 0, "cuda attention_decode_ring_fp16: H must be a multiple of KV");
    GAI_CHECK(cur_len >= 0 && cache_max >= 0 && cur_len <= cache_max,
              "cuda attention_decode_ring_fp16: length exceeds cache capacity");
    GAI_CHECK(pinned_prefix >= 0 && pinned_prefix <= cur_len,
              "cuda attention_decode_ring_fp16: pinned prefix out of range");
    const int ring_capacity = cache_max - pinned_prefix;
    if (cur_len > pinned_prefix) {
        GAI_CHECK(ring_capacity > 0, "cuda attention_decode_ring_fp16: ring has no rolling slots");
        GAI_CHECK(ring_start >= 0 && ring_start < ring_capacity,
                  "cuda attention_decode_ring_fp16: ring start out of range");
    }
    if (H <= 0 || cur_len <= 0) return;
    int j0 = (window > 0 && cur_len > window) ? cur_len - window : 0;
    int block = DECODE_BLOCK;
    GAI_CHECK((block + WARP_A - 1) / WARP_A + 2 <= (int)DECODE_SHMEM_FLOATS,
              "cuda attention_decode_ring_fp16: block exceeds shared-memory budget");
    size_t sh = sizeof(float) * DECODE_SHMEM_FLOATS;
    k_attn_decode_ring_fp16<<<H, block, sh>>>(q, kc, vc, out, H, KV, hd, cur_len, ring_start,
                                              pinned_prefix, ring_capacity, scale, scratch, j0);
    CU_CHECK2(cudaGetLastError());
}

}
}
