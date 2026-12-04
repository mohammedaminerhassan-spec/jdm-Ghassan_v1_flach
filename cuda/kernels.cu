#include "cuda/cuda_ops.h"
#include "cuda/cuda_utils.h"
#include "core/ops.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#if __CUDACC_VER_MAJOR__ >= 11
#include <cuda_bf16.h>
#endif
#include <cfloat>
#include <cmath>
#include <algorithm>
#include <limits>
#include <vector>

namespace gai {
namespace cuda_ops {

#define CU_CHECK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) \
    GAI_FAIL(std::string("CUDA ") + #x + ": " + cudaGetErrorString(_e)); } while (0)

static constexpr int WARP = 32;

static inline int grid_for(i64 n, int block) {
    i64 g = (n + block - 1) / block;
    if (g < 1) g = 1;
    if (g > 65535 * 64) g = 65535 * 64;
    return static_cast<int>(g);
}

static thread_local void*  g_ws = nullptr;
static thread_local size_t g_ws_bytes = 0;

// Descriptor buffers and host snapshots are separate for optimizer updates and
// gradient-norm reductions: the two kernels may be queued back-to-back each step.
static thread_local void*  g_adamw_descs = nullptr;
static thread_local size_t g_adamw_descs_bytes = 0;
static thread_local int    g_adamw_descs_device = -1;
static thread_local void*  g_norm_descs = nullptr;
static thread_local size_t g_norm_descs_bytes = 0;
static thread_local int    g_norm_descs_device = -1;

struct AdamWDeviceParam {
    float* weight;
    const float* grad;
    float* first_moment;
    float* second_moment;
    i64 numel;
    i64 first_block;
    float weight_decay;
};

struct NormDeviceSpan {
    const float* grad;
    i64 numel;
    i64 first_block;
};

static thread_local std::vector<AdamWDeviceParam> g_adamw_host_descs;
static thread_local std::vector<AdamWDeviceParam> g_adamw_cached_descs;
static thread_local std::vector<NormDeviceSpan> g_norm_host_descs;
static thread_local std::vector<NormDeviceSpan> g_norm_cached_descs;

static void* ensure_desc_workspace(void*& ptr, size_t& capacity,
                                   int& allocated_device, size_t bytes,
                                   bool& storage_changed, const char* label) {
    storage_changed = false;
    if (bytes == 0) return nullptr;
    int current_device = -1;
    CU_CHECK(cudaGetDevice(&current_device));
    if (ptr && allocated_device != current_device) {
        CU_CHECK(cudaFree(ptr));
        ptr = nullptr;
        capacity = 0;
        allocated_device = -1;
        storage_changed = true;
    }
    if (bytes > capacity || !ptr) {
        void* fresh = nullptr;
        CU_CHECK(cudaMalloc(&fresh, bytes));
        if (ptr) CU_CHECK(cudaFree(ptr));
        ptr = fresh;
        capacity = bytes;
        allocated_device = current_device;
        storage_changed = true;
    }
    (void)label;
    return ptr;
}

static bool same_adamw_descs(const std::vector<AdamWDeviceParam>& a,
                             const std::vector<AdamWDeviceParam>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        const auto& x = a[i];
        const auto& y = b[i];
        if (x.weight != y.weight || x.grad != y.grad ||
            x.first_moment != y.first_moment ||
            x.second_moment != y.second_moment ||
            x.numel != y.numel || x.first_block != y.first_block ||
            x.weight_decay != y.weight_decay)
            return false;
    }
    return true;
}

static bool same_norm_descs(const std::vector<NormDeviceSpan>& a,
                            const std::vector<NormDeviceSpan>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].grad != b[i].grad || a[i].numel != b[i].numel ||
            a[i].first_block != b[i].first_block)
            return false;
    }
    return true;
}

struct SceAcc;
static thread_local SceAcc* g_sce_acc = nullptr;

static size_t round_ws(size_t bytes) {
    // 1 MiB granularity is enough to avoid frequent reallocation while not
    // wasting up to 63 MiB per small workspace on a 16 GB T4.
    const size_t chunk = (1ull << 20);
    return ((bytes + chunk - 1) / chunk) * chunk;
}

static void* workspace(size_t bytes) {
    if (bytes <= g_ws_bytes) return g_ws;
    size_t want = round_ws(bytes);
    if (want <= g_ws_bytes) return g_ws;
    // Allocate new buffer first, then free old. This ensures that if
    // cudaMalloc fails, the old buffer remains valid and no memory is leaked.
    gai::cuda::check_free_vram(want, "GEMM workspace");
    void* fresh = nullptr;
    CU_CHECK(cudaMalloc(&fresh, want));
    void* old = g_ws;
    g_ws = fresh;
    g_ws_bytes = want;
    if (old) CU_CHECK(cudaFree(old));
    return g_ws;
}

void reserve_workspaces(size_t gemm_bytes, size_t moe_bytes) {
    if (gemm_bytes > 0) workspace(gemm_bytes);
    if (moe_bytes > 0) moe_reserve_workspace(moe_bytes);
}

void free_sampling_workspace();
void attn_free_pool();
void free_workspace() {
    cudaDeviceSynchronize();
    if (g_ws) cudaFree(g_ws);
    g_ws = nullptr;
    g_ws_bytes = 0;
    if (g_adamw_descs) cudaFree(g_adamw_descs);
    g_adamw_descs = nullptr;
    g_adamw_descs_bytes = 0;
    g_adamw_descs_device = -1;
    if (g_norm_descs) cudaFree(g_norm_descs);
    g_norm_descs = nullptr;
    g_norm_descs_bytes = 0;
    g_norm_descs_device = -1;
    g_adamw_host_descs.clear();
    g_adamw_cached_descs.clear();
    g_norm_host_descs.clear();
    g_norm_cached_descs.clear();
    if (g_sce_acc) { cudaFree(g_sce_acc); g_sce_acc = nullptr; }
    free_sampling_workspace();
    moe_free_workspace();
    mamba_free_workspace();
    attn_free_pool();
    free_quant_scratch();
}

void free_workspaces() { free_workspace(); }

size_t pool_bytes() { return g_ws_bytes; }

static thread_local i32* g_pen_toks = nullptr;
static thread_local int* g_pen_cnt = nullptr;
static thread_local int g_pen_cap = 0;
static thread_local i32* g_argmax_id = nullptr;
static thread_local float* g_topk_tv = nullptr;
static thread_local i32* g_topk_ti = nullptr;
static thread_local int g_topk_cap = 0;

void free_sampling_workspace() {
    if (g_pen_toks) { cudaFree(g_pen_toks); g_pen_toks = nullptr; }
    if (g_pen_cnt) { cudaFree(g_pen_cnt); g_pen_cnt = nullptr; }
    g_pen_cap = 0;
    if (g_argmax_id) { cudaFree(g_argmax_id); g_argmax_id = nullptr; }
    if (g_topk_tv) { cudaFree(g_topk_tv); g_topk_tv = nullptr; }
    if (g_topk_ti) { cudaFree(g_topk_ti); g_topk_ti = nullptr; }
    g_topk_cap = 0;
}

// thread_cleanup() is now centralized in cuda_utils.cu
// void thread_cleanup() { free_sampling_workspace(); free_quant_scratch(); free_workspace(); attn_free_pool(); }

static bool g_fp16_gemm = true;
void set_fp16_gemm(bool on) { g_fp16_gemm = on; }
bool fp16_gemm_enabled() { return g_fp16_gemm; }

static bool g_bf16_gemm = false;
void set_bf16_gemm(bool on) { g_bf16_gemm = on; }
bool bf16_gemm_enabled() { return g_bf16_gemm; }

__global__ void k_f32_to_f16_strided(const float* src, __half* dst,
                                     int rows, int cols, int ld_src) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    i64 n = (i64)rows * cols;
    if (i >= n) return;
    int r = (int)(i / cols), c = (int)(i % cols);
    dst[i] = __float2half(src[(i64)r * ld_src + c]);
}

#if __CUDACC_VER_MAJOR__ >= 11
__global__ void k_f32_to_bf16_strided(const float* src, __nv_bfloat16* dst,
                                      int rows, int cols, int ld_src) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    i64 n = (i64)rows * cols;
    if (i >= n) return;
    int r = (int)(i / cols), c = (int)(i % cols);
    dst[i] = __float2bfloat16_rn(src[(i64)r * ld_src + c]);
}
#endif

struct GemmSplit {
    int m_chunk = 0;
    int n_chunk = 0;
    int k_chunk = 0;
};

static GemmSplit plan_split_raw(bool trans_a, bool trans_b,
                                int M, int N, int K, int lda, int ldb) {
    GemmSplit s{N, M, K};
    if (trans_a) { if (lda < s.k_chunk) s.k_chunk = lda; }
    else         { if (lda < s.n_chunk) s.n_chunk = lda; }
    if (trans_b) { if (ldb < s.k_chunk) s.k_chunk = ldb; }
    else         { if (ldb < s.m_chunk) s.m_chunk = ldb; }
    return s;
}

static GemmSplit plan_split_packed(bool trans_a, int M, int N, int K,
                                    int cA) {
    GemmSplit s{N, M, K};
    if (trans_a) { if (cA < s.k_chunk) s.k_chunk = cA; }
    else         { if (cA < s.n_chunk) s.n_chunk = cA; }
    return s;
}

static void gemm_fp16(bool trans_a, bool trans_b, int M, int N, int K,
                      float alpha, const float* A, int lda,
                      const float* B, int ldb, float beta, float* C, int ldc) {
    const int rA = trans_a ? K : M, cA = trans_a ? M : K;
    const int rB = trans_b ? N : K, cB = trans_b ? K : N;
    const size_t nA = (size_t)rA * cA, nB = (size_t)rB * cB;
    __half* Ah = (__half*)workspace(sizeof(__half) * (nA + nB));
    __half* Bh = Ah + nA;
    k_f32_to_f16_strided<<<grid_for((i64)nA, 256), 256>>>(A, Ah, rA, cA, lda);
    k_f32_to_f16_strided<<<grid_for((i64)nB, 256), 256>>>(B, Bh, rB, cB, ldb);
    CU_CHECK(cudaGetLastError());

    cublasHandle_t h = reinterpret_cast<cublasHandle_t>(cuda::cublas_handle());
    const cublasOperation_t opA = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t opB = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;

    const GemmSplit sp = plan_split_packed(trans_a, M, N, K, cA);

    for (int k0 = 0; k0 < K; k0 += sp.k_chunk) {
        const int kc = std::min(sp.k_chunk, K - k0);
        __half* Ak = Ah + (trans_a ? (size_t)k0 * cA : (size_t)k0);
        __half* Bk = Bh + (trans_b ? (size_t)k0 : (size_t)k0 * cB);
        const float beta_k = (k0 == 0) ? beta : 1.0f;
        for (int n0 = 0; n0 < M; n0 += sp.n_chunk) {
            const int nc = std::min(sp.n_chunk, M - n0);
            __half* Ac = Ak + (trans_a ? (size_t)n0 : (size_t)n0 * cA);
            cublasStatus_t s = cublasGemmEx(h,
                                           opA, opB,
                                           N, nc, kc,
                                           &alpha,
                                           Bk, CUDA_R_16F, cB,
                                           Ac, CUDA_R_16F, cA,
                                           &beta_k,
                                           C + (size_t)n0 * ldc, CUDA_R_32F, ldc,
                                           CUBLAS_COMPUTE_32F,
                                           CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (s != CUBLAS_STATUS_SUCCESS)
                GAI_FAIL(strfmt("cublasGemmEx fp16 failed (status=%d) | trans_a=%d trans_b=%d "
                                "M=%d N=%d K=%d lda=%d ldb=%d ldc=%d | chunk m=%d n=%d k=%d",
                                static_cast<int>(s), trans_a ? 1 : 0, trans_b ? 1 : 0,
                                M, N, K, lda, ldb, ldc,
                                sp.m_chunk, sp.n_chunk, sp.k_chunk));
        }
    }
}

#if __CUDACC_VER_MAJOR__ >= 11
static void gemm_bf16(bool trans_a, bool trans_b, int M, int N, int K,
                      float alpha, const float* A, int lda,
                      const float* B, int ldb, float beta, float* C, int ldc) {

    int dev = 0;
    cudaDeviceProp prop;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        if (prop.major < 8)
            GAI_FAIL("gemm_bf16 on sm_75 (T4): no BF16 tensor cores (need Ampere+). "
                     "Use fp32 masters + fp16 GEMMs instead.");
    }
    const int rA = trans_a ? K : M, cA = trans_a ? M : K;
    const int rB = trans_b ? N : K, cB = trans_b ? K : N;
    const size_t nA = (size_t)rA * cA, nB = (size_t)rB * cB;
    __nv_bfloat16* Ah = (__nv_bfloat16*)workspace(sizeof(__nv_bfloat16) * (nA + nB));
    __nv_bfloat16* Bh = Ah + nA;
    k_f32_to_bf16_strided<<<grid_for((i64)nA, 256), 256>>>(A, Ah, rA, cA, lda);
    k_f32_to_bf16_strided<<<grid_for((i64)nB, 256), 256>>>(B, Bh, rB, cB, ldb);
    CU_CHECK(cudaGetLastError());
    cublasHandle_t h = reinterpret_cast<cublasHandle_t>(cuda::cublas_handle());
    const cublasOperation_t opA = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t opB = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;

    const GemmSplit sp = plan_split_packed(trans_a, M, N, K, cA);

    for (int k0 = 0; k0 < K; k0 += sp.k_chunk) {
        const int kc = std::min(sp.k_chunk, K - k0);
        __nv_bfloat16* Ak = Ah + (trans_a ? (size_t)k0 * cA : (size_t)k0);
        __nv_bfloat16* Bk = Bh + (trans_b ? (size_t)k0 : (size_t)k0 * cB);
        const float beta_k = (k0 == 0) ? beta : 1.0f;
        for (int n0 = 0; n0 < M; n0 += sp.n_chunk) {
            const int nc = std::min(sp.n_chunk, M - n0);
            __nv_bfloat16* Ac = Ak + (trans_a ? (size_t)n0 : (size_t)n0 * cA);
            cublasStatus_t s = cublasGemmEx(h,
                                           opA, opB,
                                           N, nc, kc,
                                           &alpha,
                                           Bk, CUDA_R_16BF, cB,
                                           Ac, CUDA_R_16BF, cA,
                                           &beta_k,
                                           C + (size_t)n0 * ldc, CUDA_R_32F, ldc,
                                           CUBLAS_COMPUTE_32F,
                                           CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (s != CUBLAS_STATUS_SUCCESS)
                GAI_FAIL(strfmt("cublasGemmEx BF16 failed (status=%d) | trans_a=%d trans_b=%d "
                                "M=%d N=%d K=%d lda=%d ldb=%d ldc=%d | chunk m=%d n=%d k=%d",
                                static_cast<int>(s), trans_a ? 1 : 0, trans_b ? 1 : 0,
                                M, N, K, lda, ldb, ldc,
                                sp.m_chunk, sp.n_chunk, sp.k_chunk));
        }
    }
}
#endif

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = WARP / 2; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = WARP / 2; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* smem) {
    int lane = threadIdx.x % WARP;
    int wid  = threadIdx.x / WARP;
    v = warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    int nwarps = (blockDim.x + WARP - 1) / WARP;
    v = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) v = warp_sum(v);
    if (threadIdx.x == 0) smem[0] = v;
    __syncthreads();
    float r = smem[0];
    __syncthreads();
    return r;
}

__device__ __forceinline__ float block_max(float v, float* smem) {
    int lane = threadIdx.x % WARP;
    int wid  = threadIdx.x / WARP;
    v = warp_max(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    int nwarps = (blockDim.x + WARP - 1) / WARP;
    v = (threadIdx.x < nwarps) ? smem[threadIdx.x] : -FLT_MAX;
    if (wid == 0) v = warp_max(v);
    if (threadIdx.x == 0) smem[0] = v;
    __syncthreads();
    float r = smem[0];
    __syncthreads();
    return r;
}

static const char* cublas_status_name(cublasStatus_t s) {
    switch (s) {
        case CUBLAS_STATUS_SUCCESS:          return "SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED:  return "NOT_INITIALIZED";
        case CUBLAS_STATUS_ALLOC_FAILED:     return "ALLOC_FAILED";
        case CUBLAS_STATUS_INVALID_VALUE:    return "INVALID_VALUE";
        case CUBLAS_STATUS_ARCH_MISMATCH:    return "ARCH_MISMATCH";
        case CUBLAS_STATUS_MAPPING_ERROR:    return "MAPPING_ERROR";
        case CUBLAS_STATUS_EXECUTION_FAILED: return "EXECUTION_FAILED";
        case CUBLAS_STATUS_INTERNAL_ERROR:   return "INTERNAL_ERROR";
        case CUBLAS_STATUS_NOT_SUPPORTED:    return "NOT_SUPPORTED";
        default:                             return "UNKNOWN";
    }
}

void gemm(bool trans_a, bool trans_b, int M, int N, int K,
          float alpha, const float* A, int lda, const float* B, int ldb,
          float beta, float* C, int ldc, bool force_fp32) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0 || alpha == 0.0f) {
        if (beta == 0.0f) {
            CU_CHECK(cudaMemset2D(C, sizeof(float) * ldc, 0, sizeof(float) * N, M));
        } else if (beta != 1.0f) {
            for (int r = 0; r < M; ++r)
                scale_inplace(C + static_cast<size_t>(r) * ldc, beta, N);
        }
        return;
    }

    const i64 mnk = (i64)M * N * K;
    const i64 mnk_thr = ops::gemm_fp16_mnk_threshold();
    if (!force_fp32 && g_fp16_gemm && mnk >= mnk_thr) {
        ops::perf_note_fp16_gemm();
        gemm_fp16(trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }

#if __CUDACC_VER_MAJOR__ >= 11
    if (!force_fp32 && g_bf16_gemm && mnk >= mnk_thr) {
        ops::perf_note_fp16_gemm();
        gemm_bf16(trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }
#else
    (void)g_bf16_gemm;
#endif
    cublasHandle_t h = reinterpret_cast<cublasHandle_t>(cuda::cublas_handle());
    cublasOperation_t opA = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t opB = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;

    const GemmSplit sp = plan_split_raw(trans_a, trans_b, M, N, K, lda, ldb);
    for (int k0 = 0; k0 < K; k0 += sp.k_chunk) {
        const int kc = std::min(sp.k_chunk, K - k0);
        const float* Ak = A + (trans_a ? (size_t)k0 * lda : (size_t)k0);
        const float* Bk = B + (trans_b ? (size_t)k0 : (size_t)k0 * ldb);
        const float beta_k = (k0 == 0) ? beta : 1.0f;
        for (int n0 = 0; n0 < M; n0 += sp.n_chunk) {
            const int nc = std::min(sp.n_chunk, M - n0);
            const float* Ac = Ak + (trans_a ? (size_t)n0 : (size_t)n0 * lda);
            for (int m0 = 0; m0 < N; m0 += sp.m_chunk) {
                const int mc = std::min(sp.m_chunk, N - m0);
                const float* Bc = Bk + (trans_b ? (size_t)m0 * ldb : (size_t)m0);
                float* Cc = C + (size_t)n0 * ldc + (size_t)m0;
                cublasStatus_t s = cublasSgemm(h, opA, opB, mc, nc, kc,
                                               &alpha, Bc, ldb, Ac, lda,
                                               &beta_k, Cc, ldc);
                if (s != CUBLAS_STATUS_SUCCESS) {

                    int cur_dev = -1;
                    cudaGetDevice(&cur_dev);
                    GAI_FAIL(strfmt("cublasSgemm failed: status=%d (%s) | M=%d N=%d K=%d "
                                    "lda=%d ldb=%d ldc=%d | trans_a=%d trans_b=%d | "
                                    "chunk m=%d n=%d k=%d | "
                                    "handle-device=%d current-device=%d | "
                                    "hint: EXECUTION_FAILED with sane dims points at a wedged GPU "
                                    "(nvidia-smi -r or session restart) or a prior async fault; "
                                    "NOT_INITIALIZED with mismatched devices points at a device slip; "
                                    "INVALID_VALUE points at a host-side shape bug",
                                    static_cast<int>(s), cublas_status_name(s),
                                    M, N, K, lda, ldb, ldc,
                                    trans_a ? 1 : 0, trans_b ? 1 : 0,
                                    sp.m_chunk, sp.n_chunk, sp.k_chunk,
                                    cuda::cublas_device(), cur_dev));
                }
            }
        }
    }
}

void linear_forward(const float* x, const float* w, float* y, int M, int K, int N) {
    gemm(false, true, M, N, K, 1.0f, x, K, w, K, 0.0f, y, N);
}

void linear_forward_f32(const float* x, const float* w, float* y, int M, int K, int N) {
    gemm(false, true, M, N, K, 1.0f, x, K, w, K, 0.0f, y, N, true);
}

__global__ void k_f32_to_f16_flat(const float* src, __half* dst, i64 n) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    i64 stride = (i64)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] = __float2half(src[i]);
}

void convert_f32_to_f16(const float* src, u16* dst, i64 n) {
    if (n <= 0) return;
    k_f32_to_f16_flat<<<grid_for(n, 256), 256>>>(src, reinterpret_cast<__half*>(dst), n);
    CU_CHECK(cudaGetLastError());
}

__global__ void k_f16_to_f32_flat(const __half* src, float* dst, i64 n) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    i64 stride = (i64)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] = __half2float(src[i]);
}

void convert_f16_to_f32(const u16* src, float* dst, i64 n) {
    if (n <= 0) return;
    k_f16_to_f32_flat<<<grid_for(n, 256), 256>>>(reinterpret_cast<const __half*>(src), dst, n);
    CU_CHECK(cudaGetLastError());
}

__global__ void k_dequant_quant(const u16* __restrict__ src, __half* __restrict__ dst,
                                i64 n, int kind) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    const i64 stride = (i64)gridDim.x * blockDim.x;
    const i64 blocks_per_row = (kind == 0) ? 9 : (kind == 1) ? 10 : 17;
    for (; i < n; i += stride) {
        const i64 b = i >> 5;
        const int j = static_cast<int>(i & 31);
        const u8* blk = reinterpret_cast<const u8*>(src + b * blocks_per_row);
        const float d = __half2float(*reinterpret_cast<const __half*>(blk));
        float v;
        if (kind == 0) {
            const u8 byte = blk[2 + (j & 15)];
            const int q = (j < 16) ? (byte & 0x0F) : (byte >> 4);
            v = static_cast<float>(q - 8) * d;
        } else if (kind == 1) {
            const float m = __half2float(*reinterpret_cast<const __half*>(blk + 2));
            const u8 byte = blk[4 + (j & 15)];
            const int q = (j < 16) ? (byte & 0x0F) : (byte >> 4);
            v = static_cast<float>(q) * d + m;
        } else {
            v = static_cast<float>(reinterpret_cast<const i8*>(blk + 2)[j]) * d;
        }
        dst[i] = __float2half(v);
    }
}

void dequantize_quant(const u16* src, u16* dst, i64 n, int kind) {
    if (n <= 0) return;
    k_dequant_quant<<<grid_for(n, 256), 256>>>(src, reinterpret_cast<__half*>(dst), n, kind);
    CU_CHECK(cudaGetLastError());
}

static constexpr int kQuantSlots = 16;
static thread_local u16* g_qscratch[kQuantSlots] = {};
static thread_local size_t g_qscratch_cap[kQuantSlots] = {};

u16* quant_scratch(int slot, i64 n) {
    if (slot < 0 || slot >= kQuantSlots) slot = 0;
    const size_t need = static_cast<size_t>(n);
    if (need > g_qscratch_cap[slot]) {
        // Allocate new buffer first, then free old. This ensures that if
        // cudaMalloc fails, the old buffer remains valid and no memory is leaked.
        const size_t want = round_ws(need * sizeof(u16));
        gai::cuda::check_free_vram(want, "quant scratch");
        u16* fresh = nullptr;
        CU_CHECK(cudaMalloc(&fresh, want));
        if (g_qscratch[slot]) CU_CHECK(cudaFree(g_qscratch[slot]));
        g_qscratch[slot] = fresh;
        g_qscratch_cap[slot] = want / sizeof(u16);
    }
    return g_qscratch[slot];
}

void free_quant_scratch() {
    for (int i = 0; i < kQuantSlots; ++i) {
        if (g_qscratch[i]) cudaFree(g_qscratch[i]);
        g_qscratch[i] = nullptr;
        g_qscratch_cap[i] = 0;
    }
}

__device__ __forceinline__ float q4_val(const u8* blk, int j, int kind) {
    const float d = __half2float(*reinterpret_cast<const __half*>(blk));
    if (kind == 0) {
        const u8 b = blk[2 + (j & 15)];
        const int q = (j < 16) ? (b & 0x0F) : (b >> 4);
        return static_cast<float>(q - 8) * d;
    } else if (kind == 1) {
        const float m = __half2float(*reinterpret_cast<const __half*>(blk + 2));
        const u8 b = blk[4 + (j & 15)];
        const int q = (j < 16) ? (b & 0x0F) : (b >> 4);
        return static_cast<float>(q) * d + m;
    }
    return static_cast<float>(reinterpret_cast<const i8*>(blk + 2)[j]) * d;
}






__global__ void k_linear_q4_batched(const float* __restrict__ A, const u16* __restrict__ W,
                                     float* __restrict__ C, int M, int K, int N, int kind, int bpb) {
    __shared__ float sw[16][64];
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y * blockDim.y + threadIdx.y;
    const bool ok_n = (n < N);
    const bool ok_m = (m < M);
    const u8* wrow = ok_n
        ? reinterpret_cast<const u8*>(W + static_cast<size_t>(n) *
              (((static_cast<size_t>(K) + 31) / 32) * static_cast<size_t>(bpb)))
        : nullptr;
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 64) {
        if (ok_n) {
            for (int i = threadIdx.y; i < 64; i += blockDim.y) {
                const int k = k0 + i;
                sw[threadIdx.x][i] = (k < K)
                    ? q4_val(wrow + static_cast<size_t>(k >> 5) * static_cast<size_t>(bpb) * 2,
                             k & 31, kind)
                    : 0.0f;
            }
        }
        __syncthreads();
        if (ok_n && ok_m) {
            const float* a = A + static_cast<size_t>(m) * K + k0;
            float local = 0.0f;
            #pragma unroll
            for (int i = 0; i < 64; ++i) {
                if (k0 + i < K) local += a[i] * sw[threadIdx.x][i];
            }
            acc += local;
        }
        __syncthreads();
    }
    if (ok_n && ok_m) C[static_cast<size_t>(m) * N + n] = acc;
}

// Warp-parallel quantized GEMV for decode (M < 8): 1 warp (32 threads) per output (m, n),
// coalesced across the 32 elements of each Q4_0/Q4_1/Q8_0 block.
__global__ void k_linear_q4_fused(const float* __restrict__ A, const u16* __restrict__ W,
                                  float* __restrict__ C, int M, int K, int N, int kind,
                                  int m_offset) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    const int m = blockIdx.y + m_offset;
    if (m >= M || n >= N) return;
    const int bpb = (kind == 0) ? 9 : (kind == 1) ? 10 : 17;
    const int nblocks = K >> 5;
    const u8* wrow = reinterpret_cast<const u8*>(
        W + static_cast<size_t>(n) * static_cast<size_t>(nblocks) * bpb);
    const float* a = A + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (int b = 0; b < nblocks; ++b) {
        const u8* blk = wrow + static_cast<size_t>(b) * bpb * 2;
        acc = fmaf(a[(b << 5) + lane], q4_val(blk, lane, kind), acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) C[static_cast<size_t>(m) * N + n] = acc;
}

void linear_forward_q4(const float* x, const u16* w, float* y,
                       int M, int K, int N, int kind) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0) { CU_CHECK(cudaMemset(y, 0, sizeof(float) * static_cast<size_t>(M) * N)); return; }
    GAI_CHECK(K % 32 == 0, "linear_forward_q4: K must be a multiple of 32");
    if (M >= 8) {
        const int bpb = (kind == 0) ? 9 : (kind == 1) ? 10 : 17;
        dim3 block(16, 8);
        dim3 grid((N + 15) / 16, (M + 7) / 8);
        k_linear_q4_batched<<<grid, block>>>(x, w, y, M, K, N, kind, bpb);
        CU_CHECK(cudaGetLastError());
        return;
    }
    const int block = 256; // 8 warps per block -> 8 output columns per block
    const int warps_per_block = block >> 5;
    constexpr int kMaxGridY = 65535;
    const int64_t max_grid_cols = static_cast<int64_t>(65535 * 64) * warps_per_block;
    GAI_CHECK(static_cast<int64_t>(N) <= max_grid_cols,
              "linear_forward_q4: N exceeds max grid columns for quantized GEMV "
              "(reduce vocab size or use the fp32 linear path)");
    for (int m0 = 0; m0 < M; m0 += kMaxGridY) {
        const int rows = std::min(kMaxGridY, M - m0);
        dim3 grid(grid_for(N, warps_per_block), rows);
        k_linear_q4_fused<<<grid, block>>>(x, w, y, M, K, N, kind, m0);
        CU_CHECK(cudaGetLastError());
    }
}

void linear_forward_fp16(const float* x, const u16* w, float* y, int M, int K, int N) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0) {
        CU_CHECK(cudaMemset(y, 0, sizeof(float) * static_cast<size_t>(M) * N));
        return;
    }
    __half* xh = static_cast<__half*>(workspace(sizeof(__half) * static_cast<size_t>(M) * K));
    convert_f32_to_f16(x, reinterpret_cast<u16*>(xh), static_cast<i64>(M) * K);
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasHandle_t h = reinterpret_cast<cublasHandle_t>(cuda::cublas_handle());
    const int m_chunk = (K < M) ? K : M;
    for (int m0 = 0; m0 < M; m0 += m_chunk) {
        const int mc = std::min(m_chunk, M - m0);
        cublasStatus_t status = cublasGemmEx(h,
                                             CUBLAS_OP_T, CUBLAS_OP_N,
                                             N, mc, K,
                                             &alpha,
                                             w, CUDA_R_16F, K,
                                             xh + (size_t)m0 * K, CUDA_R_16F, K,
                                             &beta,
                                             y + (size_t)m0 * N, CUDA_R_32F, N,
                                             CUBLAS_COMPUTE_32F,
                                             CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (status != CUBLAS_STATUS_SUCCESS)
            GAI_FAIL(strfmt("cublasGemmEx fp16 linear failed (status=%d) | M=%d N=%d K=%d "
                            "| chunk m=%d", static_cast<int>(status), M, N, K, m_chunk));
    }
}

__global__ void k_split_qkv(const float* qkv, float* q, float* k, float* v,
                            i64 n, int qd, int kvd) {
    const i64 width = (i64)qd + 2 * kvd;
    i64 idx = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    i64 stride = (i64)gridDim.x * blockDim.x;
    for (; idx < n * width; idx += stride) {
        i64 t = idx / width;
        int c = (int)(idx % width);
        float value = qkv[idx];
        if (c < qd) {
            q[t * qd + c] = value;
        } else if (c < qd + kvd) {
            k[t * kvd + (c - qd)] = value;
        } else {
            v[t * kvd + (c - qd - kvd)] = value;
        }
    }
}

void split_qkv(const float* qkv, float* q, float* k, float* v, i64 n, int qd, int kvd) {
    if (n <= 0) return;
    k_split_qkv<<<grid_for(n * ((i64)qd + 2 * kvd), 256), 256>>>(qkv, q, k, v, n, qd, kvd);
    CU_CHECK(cudaGetLastError());
}

void linear_backward(const float* x, const float* w, const float* dy,
                     float* dx, float* dw, int M, int K, int N) {
    if (dx) gemm(false, false, M, K, N, 1.0f, dy, N, w, K, 1.0f, dx, K);
    if (dw) gemm(true,  false, N, K, M, 1.0f, dy, N, x, K, 1.0f, dw, K);
}

void gemm_nn_half(const float* A, const u16* B, float* C, int M, int N, int K) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0) {
        CU_CHECK(cudaMemset(C, 0, sizeof(float) * size_t(M) * N));
        return;
    }
    __half* Ah = (__half*)workspace(sizeof(__half) * size_t(M) * K);
    k_f32_to_f16_flat<<<grid_for((i64)M * K, 256), 256>>>(A, Ah, (i64)M * K);
    CU_CHECK(cudaGetLastError());
    cublasHandle_t h = reinterpret_cast<cublasHandle_t>(cuda::cublas_handle());
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t s = cublasGemmEx(h,
                                    CUBLAS_OP_N, CUBLAS_OP_N,
                                    N, M, K,
                                    &alpha,
                                    B, CUDA_R_16F, N,
                                    Ah, CUDA_R_16F, K,
                                    &beta,
                                    C, CUDA_R_32F, N,
                                    CUBLAS_COMPUTE_32F,
                                    CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (s != CUBLAS_STATUS_SUCCESS)
        GAI_FAIL(strfmt("cublasGemmEx nn-half failed (status=%d) | M=%d N=%d K=%d",
                        static_cast<int>(s), M, N, K));
}

void linear_backward_half(const float* x, const u16* w, const float* dy,
                          float* dx, float* dw, int M, int K, int N) {
    if (M <= 0 || K <= 0 || N <= 0) return;
    if (dx) {
        __half* dyh = (__half*)workspace(sizeof(__half) * (size_t)M * N);
        k_f32_to_f16_flat<<<grid_for((i64)M * N, 256), 256>>>(dy, dyh, (i64)M * N);
        CU_CHECK(cudaGetLastError());
        cublasHandle_t h = reinterpret_cast<cublasHandle_t>(cuda::cublas_handle());
        const float alpha = 1.0f, beta = 1.0f;
        cublasStatus_t s = cublasGemmEx(h,
                                        CUBLAS_OP_N, CUBLAS_OP_N,
                                        K, M, N,
                                        &alpha,
                                        w, CUDA_R_16F, K,
                                        dyh, CUDA_R_16F, N,
                                        &beta,
                                        dx, CUDA_R_32F, K,
                                        CUBLAS_COMPUTE_32F,
                                        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (s != CUBLAS_STATUS_SUCCESS)
            GAI_FAIL(strfmt("cublasGemmEx fp16 backward failed (status=%d) | M=%d N=%d K=%d",
                            static_cast<int>(s), M, N, K));
    }
    if (dw) gemm(true, false, N, K, M, 1.0f, dy, N, x, K, 1.0f, dw, K);
}

__global__ void k_add(const float* a, const float* b, float* o, i64 n) {
    i64 i = blockIdx.x * i64(blockDim.x) + threadIdx.x;
    i64 stride = i64(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) o[i] = a[i] + b[i];
}
__global__ void k_add_inplace(float* a, const float* b, i64 n) {
    i64 i = blockIdx.x * i64(blockDim.x) + threadIdx.x;
    i64 stride = i64(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) a[i] += b[i];
}
__global__ void k_scale(float* a, float s, i64 n) {
    i64 i = blockIdx.x * i64(blockDim.x) + threadIdx.x;
    i64 stride = i64(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) a[i] *= s;
}

void add(const float* a, const float* b, float* o, i64 n) {
    if (n <= 0) return;
    k_add<<<grid_for(n, 256), 256>>>(a, b, o, n);
    CU_CHECK(cudaGetLastError());
}
void add_inplace(float* a, const float* b, i64 n) {
    if (n <= 0) return;
    k_add_inplace<<<grid_for(n, 256), 256>>>(a, b, n);
    CU_CHECK(cudaGetLastError());
}

__global__ void k_muon_ns_update(float* x, const float* y,
                                 float alpha, float beta, i64 n) {
    i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (; i < n; i += stride)
        x[i] = alpha * x[i] + beta * y[i];
}

void muon_ns_update(float* x, const float* y, float alpha, float beta, i64 n) {
    if (n <= 0) return;
    GAI_CHECK(x && y, "muon_ns_update: null CUDA pointer");
    k_muon_ns_update<<<grid_for(n, 256), 256>>>(x, y, alpha, beta, n);
    CU_CHECK(cudaGetLastError());
}

void scale_inplace(float* a, float s, i64 n) {
    if (n <= 0) return;
    k_scale<<<grid_for(n, 256), 256>>>(a, s, n);
    CU_CHECK(cudaGetLastError());
}
void zero(float* a, i64 n) {
    if (n <= 0) return;
    CU_CHECK(cudaMemset(a, 0, sizeof(float) * size_t(n)));
}
void copy(float* dst, const float* src, i64 n) {
    if (n <= 0) return;
    CU_CHECK(cudaMemcpy(dst, src, sizeof(float) * size_t(n), cudaMemcpyDeviceToDevice));
}

__device__ __forceinline__ float embed_value(float v) { return v; }
__device__ __forceinline__ float embed_value(u16 v) {
    return __half2float(*reinterpret_cast<const __half*>(&v));
}

template <typename T>
__global__ void k_embed_fwd_t(const i32* ids, const T* table, float* out,
                             i64 ntok, int dim, int vocab) {
    i64 t = blockIdx.x;
    if (t >= ntok) return;
    i32 id = ids[t];
    float* o = out + t * dim;
    if (id < 0 || id >= vocab) {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) o[i] = 0.0f;
        return;
    }
    const T* src = table + i64(id) * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) o[i] = embed_value(src[i]);
}

__global__ void k_embed_bwd(const i32* ids, const float* dout, float* dtable,
                            i64 ntok, int dim, int vocab) {
    i64 t = blockIdx.x;
    if (t >= ntok) return;
    i32 id = ids[t];
    if (id < 0 || id >= vocab) return;
    float* d = dtable + i64(id) * dim;
    const float* g = dout + t * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) atomicAdd(d + i, g[i]);
}

void embedding_forward(const i32* ids, const float* table, float* out,
                       i64 ntok, int dim, int vocab) {
    if (ntok <= 0) return;

    GAI_CHECK(ntok <= 2147483647LL, "embedding_forward: ntok exceeds INT_MAX");
    int block = dim >= 256 ? 256 : ((dim + 31) / 32) * 32;
    if (block < 32) block = 32;
    k_embed_fwd_t<float><<<static_cast<int>(ntok), block>>>(ids, table, out, ntok, dim, vocab);
    CU_CHECK(cudaGetLastError());
}

void embedding_forward_half(const i32* ids, const u16* table, float* out,
                            i64 ntok, int dim, int vocab) {
    if (ntok <= 0) return;

    GAI_CHECK(ntok <= 2147483647LL, "embedding_forward_half: ntok exceeds INT_MAX");
    int block = dim >= 256 ? 256 : ((dim + 31) / 32) * 32;
    if (block < 32) block = 32;
    k_embed_fwd_t<u16><<<static_cast<int>(ntok), block>>>(ids, table, out, ntok, dim, vocab);
    CU_CHECK(cudaGetLastError());
}

void embedding_backward(const i32* ids, const float* dout, float* dtable,
                        i64 ntok, int dim, int vocab) {
    if (ntok <= 0) return;
    if (!dtable) return;
    GAI_CHECK(ntok <= 2147483647LL, "embedding_backward: ntok exceeds INT_MAX");
    int block = dim >= 256 ? 256 : ((dim + 31) / 32) * 32;
    if (block < 32) block = 32;
    k_embed_bwd<<<static_cast<int>(ntok), block>>>(ids, dout, dtable, ntok, dim, vocab);
    CU_CHECK(cudaGetLastError());
}

__global__ void k_rmsnorm_fwd(const float* x, const float* w, float* out, float* rrms,
                              int dim, float eps) {
    extern __shared__ float smem[];
    i64 r = blockIdx.x;
    const float* xr = x + r * dim;
    float* o = out + r * dim;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = xr[i];
        ss += v * v;
    }
    ss = block_sum(ss, smem);
    float inv = rsqrtf(ss / float(dim) + eps);

    if (!isfinite(inv)) inv = 0.0f;
    if (threadIdx.x == 0 && rrms) rrms[r] = inv;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) o[i] = xr[i] * inv * w[i];
}

__global__ void k_rmsnorm_bwd_dx(const float* x, const float* w, const float* dout,
                                 const float* rrms, float* dx, int dim) {
    extern __shared__ float smem[];
    i64 r = blockIdx.x;
    const float* xr = x + r * dim;
    const float* gr = dout + r * dim;
    float* dxr = dx + r * dim;
    float inv = rrms[r];

    float dot = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) dot += gr[i] * w[i] * xr[i];
    dot = block_sum(dot, smem);
    float coef = inv * inv * inv / float(dim) * dot;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        dxr[i] += gr[i] * w[i] * inv - xr[i] * coef;
    }
}

__global__ void k_rmsnorm_bwd_dw(const float* x, const float* dout, const float* rrms,
                                 float* dweight, i64 rows, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    double acc = 0.0;
    for (i64 r = 0; r < rows; ++r)
        acc += (double)dout[r * dim + i] * (double)x[r * dim + i] * (double)rrms[r];
    dweight[i] += (float)acc;
}

static int norm_block(int dim) {
    int b = 256;
    if (dim >= 1024) b = 512;
    if (dim < 128) b = 64;
    return b;
}

void rmsnorm_forward(const float* x, const float* w, float* out, float* rrms,
                     i64 rows, int dim, float eps) {
    if (rows <= 0) return;
    GAI_CHECK(rows <= 2147483647LL, "rmsnorm_forward: rows exceeds INT_MAX");
    int block = norm_block(dim);
    size_t sh = sizeof(float) * ((block + WARP - 1) / WARP + 1);
    k_rmsnorm_fwd<<<static_cast<int>(rows), block, sh>>>(x, w, out, rrms, dim, eps);
    CU_CHECK(cudaGetLastError());
}

void rmsnorm_backward(const float* x, const float* w, const float* dout,
                      const float* rrms, float* dx, float* dweight, i64 rows, int dim) {
    if (rows <= 0) return;
    GAI_CHECK(rows <= 2147483647LL, "rmsnorm_backward: rows exceeds INT_MAX");
    int block = norm_block(dim);
    size_t sh = sizeof(float) * ((block + WARP - 1) / WARP + 1);
    k_rmsnorm_bwd_dx<<<static_cast<int>(rows), block, sh>>>(x, w, dout, rrms, dx, dim);
    CU_CHECK(cudaGetLastError());
    if (dweight) {
        int b = 128;
        k_rmsnorm_bwd_dw<<<(dim + b - 1) / b, b>>>(x, dout, rrms, dweight, rows, dim);
        CU_CHECK(cudaGetLastError());
    }
}

__global__ void k_rope(float* q, float* k, const i32* pos, i64 ntok,
                       int n_heads, int n_kv, int hd, float theta, float sign) {
    int half = hd / 2;
    i64 t = blockIdx.x;
    if (t >= ntok) return;
    float p = float(pos[t]);

    int total = (n_heads + n_kv) * half;
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        int i = idx % half;
        int h = idx / half;

        double freq_d = pow((double)theta, -(2.0 * (double)i) / (double)hd);
        double ang_d  = (double)p * freq_d;
        float c, s;
        sincosf((float)ang_d, &s, &c);
        s *= sign;

        float* base;
        if (h < n_heads) {
            if (!q) continue;
            base = q + (t * n_heads + h) * hd;
        } else {
            if (!k) continue;
            base = k + (t * n_kv + (h - n_heads)) * hd;
        }
        float a = base[2 * i], b = base[2 * i + 1];
        base[2 * i]     = a * c - b * s;
        base[2 * i + 1] = a * s + b * c;
    }
}

void rope_backward(float* dq, float* dk, const i32* pos, i64 ntok,
                   int n_heads, int n_kv, int hd, float theta) {
    if (ntok <= 0) return;
    GAI_CHECK(ntok <= 2147483647LL, "rope_backward: ntok exceeds INT_MAX");
    k_rope<<<static_cast<int>(ntok), 256>>>(dq, dk, pos, ntok, n_heads, n_kv, hd, theta, -1.0f);
    CU_CHECK(cudaGetLastError());
}

__global__ void k_rope_ex(float* q, float* k, const i32* pos, i64 ntok,
                          int n_heads, int n_kv, int hd, float theta, float sign,
                          int rope_type, float yarn_low, float yarn_high, float yarn_scale) {
    int half = hd / 2;
    i64 t = blockIdx.x;
    if (t >= ntok) return;
    float p = float(pos[t]);

    int total = (n_heads + n_kv) * half;
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        int i = idx % half;
        int h = idx / half;
        double base_d = pow((double)theta, -(2.0 * (double)i) / (double)hd);
        if (yarn_scale > 1.0) {
            double wl = 6.28318530717959 / base_d;
            if (wl > (double)yarn_high) base_d /= (double)yarn_scale;
            else if (wl > (double)yarn_low) {
                double span = (double)yarn_high - (double)yarn_low;
                double tt = span > 0.0 ? (wl - (double)yarn_low) / span : 1.0;
                base_d *= (1.0 - tt + tt / (double)yarn_scale);
            }
        }
        double ang_d  = (double)p * base_d;
        float c, s;
        sincosf((float)ang_d, &s, &c);
        s *= sign;

        float* base;
        if (h < n_heads) {
            if (!q) continue;
            base = q + (t * n_heads + h) * hd;
        } else {
            if (!k) continue;
            base = k + (t * n_kv + (h - n_heads)) * hd;
        }
        if (rope_type == 1) {
            float a = base[i], b = base[i + half];
            base[i]        = a * c - b * s;
            base[i + half] = a * s + b * c;
        } else {
            float a = base[2 * i], b = base[2 * i + 1];
            base[2 * i]     = a * c - b * s;
            base[2 * i + 1] = a * s + b * c;
        }
    }
}

__global__ void k_rope_freq(float* q, float* k, const i32* pos, const float* inv_freq,
                            i64 ntok, int n_heads, int n_kv, int hd, int rope_type,
                            float sign) {
    const int half = hd / 2;
    i64 t = blockIdx.x;
    if (t >= ntok) return;
    const int total = (n_heads + n_kv) * half;
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        int i = idx % half;
        int h = idx / half;
        float angle = static_cast<float>(pos[t]) * inv_freq[i];
        float sn;
        float cs;
        sincosf(angle, &sn, &cs);
        sn *= sign;
        float* base;
        if (h < n_heads) {
            if (!q) continue;
            base = q + (t * n_heads + h) * hd;
        } else {
            if (!k) continue;
            base = k + (t * n_kv + (h - n_heads)) * hd;
        }
        if (rope_type == 1) {
            float a = base[i];
            float b = base[i + half];
            base[i] = a * cs - b * sn;
            base[i + half] = a * sn + b * cs;
        } else {
            float a = base[2 * i];
            float b = base[2 * i + 1];
            base[2 * i] = a * cs - b * sn;
            base[2 * i + 1] = a * sn + b * cs;
        }
    }
}

void rope_forward_ex(float* q, float* k, const i32* pos, i64 ntok,
                     int n_heads, int n_kv, int hd, float theta,
                     int rope_type, float yarn_low, float yarn_high, float yarn_scale) {
    if (ntok <= 0) return;
    GAI_CHECK(ntok <= 2147483647LL, "rope_forward_ex: ntok exceeds INT_MAX");
    k_rope_ex<<<static_cast<int>(ntok), 256>>>(q, k, pos, ntok, n_heads, n_kv, hd, theta, 1.0f,
                                               rope_type, yarn_low, yarn_high, yarn_scale);
    CU_CHECK(cudaGetLastError());
}

void rope_backward_ex(float* dq, float* dk, const i32* pos, i64 ntok,
                      int n_heads, int n_kv, int hd, float theta,
                      int rope_type, float yarn_low, float yarn_high, float yarn_scale) {
    if (ntok <= 0) return;
    GAI_CHECK(ntok <= 2147483647LL, "rope_backward_ex: ntok exceeds INT_MAX");
    k_rope_ex<<<static_cast<int>(ntok), 256>>>(dq, dk, pos, ntok, n_heads, n_kv, hd, theta, -1.0f,
                                               rope_type, yarn_low, yarn_high, yarn_scale);
    CU_CHECK(cudaGetLastError());
}

void rope_forward_cached(float* q, float* k, const i32* pos, const float* inv_freq,
                         i64 ntok, int n_heads, int n_kv, int hd, int rope_type) {
    if (ntok <= 0) return;
    GAI_CHECK(ntok <= 2147483647LL, "rope_forward_cached: ntok exceeds INT_MAX");
    k_rope_freq<<<static_cast<int>(ntok), 256>>>(q, k, pos, inv_freq, ntok,
                                                 n_heads, n_kv, hd, rope_type, 1.0f);
    CU_CHECK(cudaGetLastError());
}

void rope_backward_cached(float* dq, float* dk, const i32* pos, const float* inv_freq,
                          i64 ntok, int n_heads, int n_kv, int hd, int rope_type) {
    if (ntok <= 0) return;
    GAI_CHECK(ntok <= 2147483647LL, "rope_backward_cached: ntok exceeds INT_MAX");
    k_rope_freq<<<static_cast<int>(ntok), 256>>>(dq, dk, pos, inv_freq, ntok,
                                                 n_heads, n_kv, hd, rope_type, -1.0f);
    CU_CHECK(cudaGetLastError());
}

__global__ void k_swiglu_fwd(const float* g, const float* u, float* o, i64 n) {
    i64 i = blockIdx.x * i64(blockDim.x) + threadIdx.x;
    i64 stride = i64(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) {
        float gv = g[i];
        o[i] = (gv / (1.0f + __expf(-gv))) * u[i];
    }
}

__global__ void k_swiglu_bwd(const float* g, const float* u, const float* dout,
                             float* dg, float* du, i64 n) {
    i64 i = blockIdx.x * i64(blockDim.x) + threadIdx.x;
    i64 stride = i64(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) {
        float gv = g[i];
        float sg = 1.0f / (1.0f + __expf(-gv));
        float sl = gv * sg;
        float dsilu = sg * (1.0f + gv * (1.0f - sg));
        float d = dout[i];
        dg[i] += d * u[i] * dsilu;
        du[i] += d * sl;
    }
}

void swiglu_forward(const float* g, const float* u, float* o, i64 n) {
    if (n <= 0) return;
    k_swiglu_fwd<<<grid_for(n, 256), 256>>>(g, u, o, n);
    CU_CHECK(cudaGetLastError());
}

void swiglu_backward(const float* g, const float* u, const float* dout,
                     float* dg, float* du, i64 n) {
    if (n <= 0) return;
    k_swiglu_bwd<<<grid_for(n, 256), 256>>>(g, u, dout, dg, du, n);
    CU_CHECK(cudaGetLastError());
}

__device__ __forceinline__ float gelu_fwd_val(float x) {
    const float x3 = x * x * x;
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x3)));
}

__device__ __forceinline__ float gelu_bwd_val(float x, float dy) {
    const float k0 = 0.7978845608f;
    const float k1 = 0.044715f;
    const float u = k0 * (x + k1 * x * x * x);
    const float sech = 1.0f / coshf(u);
    const float tanh_u = tanhf(u);
    const float du_dx = k0 * (1.0f + 3.0f * k1 * x * x);
    const float dx = 0.5f * (1.0f + tanh_u) + 0.5f * x * sech * sech * du_dx;
    return dy * dx;
}

__global__ void k_gelu_fwd(const float* in, float* out, i64 n) {
    i64 i = blockIdx.x * i64(blockDim.x) + threadIdx.x;
    i64 stride = i64(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) {
        out[i] = gelu_fwd_val(in[i]);
    }
}

__global__ void k_gelu_bwd(const float* in, const float* dout, float* din, i64 n) {
    i64 i = blockIdx.x * i64(blockDim.x) + threadIdx.x;
    i64 stride = i64(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) {
        din[i] += gelu_bwd_val(in[i], dout[i]);
    }
}

void gelu_forward(const float* in, float* out, i64 n) {
    if (n <= 0) return;
    k_gelu_fwd<<<grid_for(n, 256), 256>>>(in, out, n);
    CU_CHECK(cudaGetLastError());
}

void gelu_backward(const float* in, const float* dout, float* din, i64 n) {
    if (n <= 0) return;
    k_gelu_bwd<<<grid_for(n, 256), 256>>>(in, dout, din, n);
    CU_CHECK(cudaGetLastError());
}

__global__ void k_ce(const float* logits, const i32* targets, float* dlogits,
                     int V, float* loss_out, int* d_count, float z_scale) {
    extern __shared__ float smem[];
    i64 r = blockIdx.x;
    const float* row = logits + r * V;
    i32 tgt = targets[r];
    float* d = dlogits ? dlogits + r * V : nullptr;

    if (tgt < 0 || tgt >= V) {
        if (d) for (int j = threadIdx.x; j < V; j += blockDim.x) d[j] = 0.0f;
        if (threadIdx.x == 0) loss_out[r] = 0.0f;
        return;
    }
    if (threadIdx.x == 0) atomicAdd(d_count, 1);

    float mx = -FLT_MAX;
    for (int j = threadIdx.x; j < V; j += blockDim.x) mx = fmaxf(mx, row[j]);
    mx = block_max(mx, smem);

    float sum = 0.0f;
    for (int j = threadIdx.x; j < V; j += blockDim.x) sum += __expf(row[j] - mx);
    sum = block_sum(sum, smem);

    float logZ = __logf(sum) + mx;
    if (threadIdx.x == 0) loss_out[r] = (logZ - row[tgt]) + z_scale * logZ * logZ;

    if (d) {
        float invsum = 1.0f / sum;
        float scale = 1.0f + ((z_scale != 0.0f) ? (2.0f * z_scale * logZ) : 0.0f);
        for (int j = threadIdx.x; j < V; j += blockDim.x) {
            d[j] = __expf(row[j] - mx) * invsum * scale;
        }
        __syncthreads();
        if (threadIdx.x == 0) d[tgt] -= 1.0f;
    }
}

__global__ void k_sum_partial(const float* x, i64 n, float* out) {
    extern __shared__ float smem[];
    i64 i = blockIdx.x * i64(blockDim.x) + threadIdx.x;
    i64 stride = i64(gridDim.x) * blockDim.x;
    float s = 0.0f;
    for (; i < n; i += stride) s += x[i];
    s = block_sum(s, smem);
    if (threadIdx.x == 0) out[blockIdx.x] = s;
}

void softmax_cross_entropy(const float* logits, const i32* targets, float* dlogits,
                           i64 n, int V, double* out_loss_sum, i64* out_count,
                           float z_scale) {
    if (n <= 0) {
        if (out_loss_sum) *out_loss_sum = 0.0;
        if (out_count) *out_count = 0;
        return;
    }

    GAI_CHECK(n <= 2147483647LL, "cuda sce: rows exceed INT_MAX");

    const int block = 256;
    const int red_grid = 64;
    struct CeReduce { int count; float partial[64]; };
    static_assert(sizeof(CeReduce) == sizeof(int) + 64 * sizeof(float), "CeReduce packing");
    size_t need = sizeof(float) * size_t(n) + sizeof(CeReduce);
    char* ws = static_cast<char*>(workspace(need));
    float* losses = reinterpret_cast<float*>(ws);
    CeReduce* red = reinterpret_cast<CeReduce*>(ws + sizeof(float) * size_t(n));

    CU_CHECK(cudaMemset(red, 0, sizeof(CeReduce)));

    int ce_block = V >= 2048 ? 512 : 256;
    size_t ce_sh = sizeof(float) * ((ce_block + WARP - 1) / WARP + 1);
    size_t sh = sizeof(float) * ((block + WARP - 1) / WARP + 1);
    k_ce<<<static_cast<int>(n), ce_block, ce_sh>>>(logits, targets, dlogits, V,
                                                   losses, &red->count, z_scale);
    CU_CHECK(cudaGetLastError());

    k_sum_partial<<<red_grid, block, sh>>>(losses, n, red->partial);
    CU_CHECK(cudaGetLastError());

    CeReduce hred;
    CU_CHECK(cudaMemcpy(&hred, red, sizeof(CeReduce), cudaMemcpyDeviceToHost));
    if (out_count) *out_count = hred.count;
    double total = 0.0;
    for (int i = 0; i < red_grid; ++i) total += hred.partial[i];
    if (out_loss_sum) *out_loss_sum = total;
}

struct SceAcc { double loss; long long count; };

static void sce_acc_ensure() {
    if (!g_sce_acc) CU_CHECK(cudaMalloc(&g_sce_acc, sizeof(SceAcc)));
}
void sce_acc_begin() {
    sce_acc_ensure();
    CU_CHECK(cudaMemset(g_sce_acc, 0, sizeof(SceAcc)));
}

__global__ void k_sce_fold(const float* partial, const int* count,
                           SceAcc* acc) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    double s = 0.0;
    for (int i = 0; i < 64; ++i) s += (double)partial[i];
    acc->loss += s;
    acc->count += (long long)*count;
}

void sce_accumulate(const float* logits, const i32* targets, float* dlogits,
                    i64 n, int V, float z_scale) {
    if (n <= 0) return;
    GAI_CHECK(n <= 2147483647LL, "cuda sce_accumulate: rows exceed INT_MAX");
    sce_acc_ensure();

    const int block = 256;
    const int red_grid = 64;
    struct CeReduce { int count; float partial[64]; };
    size_t need = sizeof(float) * size_t(n) + sizeof(CeReduce);
    char* ws = static_cast<char*>(workspace(need));
    float* losses = reinterpret_cast<float*>(ws);
    CeReduce* red = reinterpret_cast<CeReduce*>(ws + sizeof(float) * size_t(n));

    CU_CHECK(cudaMemset(red, 0, sizeof(CeReduce)));

    int ce_block = V >= 2048 ? 512 : 256;
    size_t ce_sh = sizeof(float) * ((ce_block + WARP - 1) / WARP + 1);
    size_t sh = sizeof(float) * ((block + WARP - 1) / WARP + 1);
    k_ce<<<static_cast<int>(n), ce_block, ce_sh>>>(logits, targets, dlogits, V,
                                                   losses, &red->count, z_scale);
    CU_CHECK(cudaGetLastError());

    k_sum_partial<<<red_grid, block, sh>>>(losses, n, red->partial);
    CU_CHECK(cudaGetLastError());

    k_sce_fold<<<1, 1>>>(red->partial, &red->count, g_sce_acc);
    CU_CHECK(cudaGetLastError());
}

void sce_acc_end(double* out_loss_sum, i64* out_count) {
    sce_acc_ensure();

    SceAcc hacc{0.0, 0};
    CU_CHECK(cudaMemcpy(&hacc, g_sce_acc, sizeof(SceAcc), cudaMemcpyDeviceToHost));
    if (out_loss_sum) *out_loss_sum = hacc.loss;
    if (out_count) *out_count = (i64)hacc.count;
}

__global__ void k_rep_apply_sparse(float* logits, int V, const i32* toks,
                                   const int* counts, int n,
                                   float rep, float freq_p, float pres) {
    int i = (int)((i64)blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    int t = toks[i];
    if (t < 0 || t >= V) return;
    int cnt = counts[i];
    float l = logits[t];
    if (rep > 0.0f && rep != 1.0f) l = (l > 0.0f) ? l / rep : l * rep;
    if (freq_p != 0.0f) l -= freq_p * (float)cnt;
    if (pres != 0.0f) l -= pres;
    logits[t] = l;
}

void apply_rep_penalties(float* logits, int V, const i32* hist, int hist_n,
                         float rep, float freq, float pres) {
    if (V <= 0 || hist_n <= 0) return;
    if (rep == 1.0f && freq == 0.0f && pres == 0.0f) return;

    thread_local std::vector<i32> toks;
    thread_local std::vector<int> cnts;
    toks.clear();
    cnts.clear();
    toks.reserve((size_t)hist_n);
    for (int i = 0; i < hist_n; ++i) {
        const i32 t = hist[i];
        if (t >= 0 && t < V) toks.push_back(t);
    }
    if (toks.empty()) return;
    std::sort(toks.begin(), toks.end());
    size_t w = 0;
    for (size_t i = 0; i < toks.size();) {
        size_t j = i + 1;
        while (j < toks.size() && toks[j] == toks[i]) ++j;
        toks[w] = toks[i];
        cnts.push_back(static_cast<int>(j - i));
        ++w;
        i = j;
    }
    toks.resize(w);
    const int n = static_cast<int>(w);

    if (g_pen_cap < n) {
        // Allocate new buffers first, then free old. This ensures that if
        // cudaMalloc fails, the old buffers remain valid and no memory is leaked.
        i32* fresh_toks = nullptr;
        int* fresh_cnt = nullptr;
        CU_CHECK(cudaMalloc(&fresh_toks, sizeof(i32) * (size_t)n));
        CU_CHECK(cudaMalloc(&fresh_cnt, sizeof(int) * (size_t)n));
        if (g_pen_toks) CU_CHECK(cudaFree(g_pen_toks));
        if (g_pen_cnt) CU_CHECK(cudaFree(g_pen_cnt));
        g_pen_toks = fresh_toks;
        g_pen_cnt = fresh_cnt;
        g_pen_cap = n;
    }
    CU_CHECK(cudaMemcpy(g_pen_toks, toks.data(), sizeof(i32) * (size_t)n,
                        cudaMemcpyHostToDevice));
    CU_CHECK(cudaMemcpy(g_pen_cnt, cnts.data(), sizeof(int) * (size_t)n,
                        cudaMemcpyHostToDevice));
    k_rep_apply_sparse<<<grid_for(n, 256), 256>>>(logits, V, g_pen_toks,
                                                  g_pen_cnt, n, rep, freq, pres);
    CU_CHECK(cudaGetLastError());
}

__global__ void k_argmax(const float* x, int V, i32* out_id) {
    __shared__ float sv[1024];
    __shared__ i32 si[1024];
    const int t = (int)threadIdx.x;
    const int nt = (int)blockDim.x;
    float bv = -FLT_MAX;
    i32 bi = 2147483647;
    for (int i = t; i < V; i += nt) {
        float v = x[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    sv[t] = bv;
    si[t] = bi;
    __syncthreads();
    for (int s = nt >> 1; s > 0; s >>= 1) {
        if (t < s) {
            float a = sv[t], b = sv[t + s];
            i32 ia = si[t], ib = si[t + s];
            if (b > a || (b == a && ib < ia)) { sv[t] = b; si[t] = ib; }
        }
        __syncthreads();
    }
    if (t == 0) *out_id = si[0];
}

i32 argmax_token(const float* logits, int V) {
    GAI_CHECK(V > 0, "argmax_token: empty vocabulary");
    if (!g_argmax_id) CU_CHECK(cudaMalloc(&g_argmax_id, sizeof(i32)));
    k_argmax<<<1, 1024>>>(logits, V, g_argmax_id);
    CU_CHECK(cudaGetLastError());
    i32 h = 0;
    CU_CHECK(cudaMemcpy(&h, g_argmax_id, sizeof(i32), cudaMemcpyDeviceToHost));
    return h;
}

__global__ void k_topk_s1(const float* x, int V, float* tvals, i32* tids, int K, int chunk) {
    extern __shared__ char smem_raw[];
    int chunk_pad = ((chunk + 31) / 32) * 32;
    float* s_val = reinterpret_cast<float*>(smem_raw);
    i32*   s_idx = reinterpret_cast<i32*>(s_val + chunk_pad);

    const int t = static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.x);
    const int lo = b * chunk;
    const int hi = lo + chunk < V ? lo + chunk : V;
    const int n = hi - lo;

    for (int i = t; i < chunk_pad; i += static_cast<int>(blockDim.x)) {
        if (i < n) {
            s_val[i] = x[lo + i];
            s_idx[i] = lo + i;
        } else {
            s_val[i] = -FLT_MAX;
            s_idx[i] = -1;
        }
    }
    __syncthreads();

    for (int k = 0; k < K; ++k) {
        float thread_max = -FLT_MAX;
        int thread_pos = -1;
        for (int i = t; i < chunk_pad; i += static_cast<int>(blockDim.x)) {
            float v = s_val[i];
            if (v > thread_max) {
                thread_max = v;
                thread_pos = i;
            }
        }

        for (int o = WARP / 2; o > 0; o >>= 1) {
            float other_v = __shfl_down_sync(0xffffffffu, thread_max, o);
            int   other_p = __shfl_down_sync(0xffffffffu, thread_pos, o);
            if (other_v > thread_max) {
                thread_max = other_v;
                thread_pos = other_p;
            }
        }

        __shared__ float warp_max_v[8];
        __shared__ int   warp_max_p[8];
        int lane = t % WARP;
        int wid  = t / WARP;
        if (lane == 0) {
            warp_max_v[wid] = thread_max;
            warp_max_p[wid] = thread_pos;
        }
        __syncthreads();

        if (t == 0) {
            float best_v = warp_max_v[0];
            int   best_p = warp_max_p[0];
            int num_warps = static_cast<int>(blockDim.x) / WARP;
            for (int w = 1; w < num_warps; ++w) {
                if (warp_max_v[w] > best_v) {
                    best_v = warp_max_v[w];
                    best_p = warp_max_p[w];
                }
            }
            tvals[b * K + k] = best_v;
            tids[b * K + k]  = (best_p >= 0 && best_p < n) ? s_idx[best_p] : -1;
            if (best_p >= 0) {
                s_val[best_p] = -FLT_MAX;
            }
        }
        __syncthreads();
    }
}

__global__ void k_topk_s2(float* tvals, i32* tids, int M,
                          float* ovals, i32* oids, int K) {
    const int t = static_cast<int>(threadIdx.x);
    for (int k = 0; k < K; ++k) {
        float thread_max = -FLT_MAX;
        int thread_pos = -1;
        for (int i = t; i < M; i += static_cast<int>(blockDim.x)) {
            float v = tvals[i];
            if (v > thread_max) {
                thread_max = v;
                thread_pos = i;
            }
        }

        for (int o = WARP / 2; o > 0; o >>= 1) {
            float other_v = __shfl_down_sync(0xffffffffu, thread_max, o);
            int   other_p = __shfl_down_sync(0xffffffffu, thread_pos, o);
            if (other_v > thread_max) {
                thread_max = other_v;
                thread_pos = other_p;
            }
        }

        __shared__ float warp_max_v[8];
        __shared__ int   warp_max_p[8];
        int lane = t % WARP;
        int wid  = t / WARP;
        if (lane == 0) {
            warp_max_v[wid] = thread_max;
            warp_max_p[wid] = thread_pos;
        }
        __syncthreads();

        if (t == 0) {
            float best_v = warp_max_v[0];
            int   best_p = warp_max_p[0];
            int num_warps = static_cast<int>(blockDim.x) / WARP;
            for (int w = 1; w < num_warps; ++w) {
                if (warp_max_v[w] > best_v) {
                    best_v = warp_max_v[w];
                    best_p = warp_max_p[w];
                }
            }
            ovals[k] = best_v;
            oids[k]  = (best_p >= 0) ? tids[best_p] : -1;
            if (best_p >= 0) {
                tvals[best_p] = -FLT_MAX;
            }
        }
        __syncthreads();
    }
}

void topk_select(const float* logits, int V, int K, float* out_vals, i32* out_ids) {
    GAI_CHECK(K >= 1 && K <= 128, "topk_select: K out of range [1,128]");
    GAI_CHECK(V >= K, "topk_select: vocab too small for K");
    GAI_CHECK(V <= 262144, "topk_select: vocab exceeds maximum supported size (262,144)");

    // Limit shared memory usage for T4 (48KB limit)
    // chunk_pad * (sizeof(float) + sizeof(i32)) <= 48KB
    int G = (V < 64) ? 1 : 64;
    int chunk = (V + G - 1) / G;
    int chunk_pad = ((chunk + 31) / 32) * 32;
    size_t shmem_bytes = static_cast<size_t>(chunk_pad) * (sizeof(float) + sizeof(i32));
    
    // Reduce G if shared memory would exceed 48KB (leaving margin for other uses)
    const size_t MAX_SHMEM = 48 * 1024;
    while (shmem_bytes > MAX_SHMEM && G > 1) {
        G /= 2;
        chunk = (V + G - 1) / G;
        chunk_pad = ((chunk + 31) / 32) * 32;
        shmem_bytes = static_cast<size_t>(chunk_pad) * (sizeof(float) + sizeof(i32));
    }
    
    const int need = G * K;

    if (!g_topk_tv || !g_topk_ti || g_topk_cap < need) {
        // Allocate new buffers first, then free old. This ensures that if
        // cudaMalloc fails, the old buffers remain valid and no memory is leaked.
        size_t cap = std::max(need, 64 * 128);
        float* fresh_tv = nullptr;
        i32* fresh_ti = nullptr;
        CU_CHECK(cudaMalloc(&fresh_tv, sizeof(float) * cap));
        CU_CHECK(cudaMalloc(&fresh_ti, sizeof(i32) * cap));
        if (g_topk_tv) cudaFree(g_topk_tv);
        if (g_topk_ti) cudaFree(g_topk_ti);
        g_topk_tv = fresh_tv;
        g_topk_ti = fresh_ti;
        g_topk_cap = static_cast<int>(cap);
    }
    k_topk_s1<<<G, 256, shmem_bytes>>>(logits, V, g_topk_tv, g_topk_ti, K, chunk);
    CU_CHECK(cudaGetLastError());
    k_topk_s2<<<1, 256>>>(g_topk_tv, g_topk_ti, need, out_vals, out_ids, K);
    CU_CHECK(cudaGetLastError());
}

__global__ void k_add_bias(float* y, const float* b, i64 rows, int cols) {
    i64 idx = blockIdx.x * i64(blockDim.x) + threadIdx.x;
    i64 total = rows * static_cast<i64>(cols);
    for (; idx < total; idx += static_cast<i64>(gridDim.x) * blockDim.x) {
        int c = static_cast<int>(idx % cols);
        y[idx] += b[c];
    }
}

void add_bias(const float* b, float* y, i64 rows, int cols) {
    if (!b || rows <= 0 || cols <= 0) return;
    i64 total = rows * static_cast<i64>(cols);
    k_add_bias<<<grid_for(total, 256), 256>>>(y, b, rows, cols);
    CU_CHECK(cudaGetLastError());
}

__global__ void k_bias_backward(const float* dy, float* db, i64 rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    double sum = 0.0;
    for (i64 r = 0; r < rows; ++r) {
        sum += static_cast<double>(dy[r * cols + c]);
    }
    db[c] += static_cast<float>(sum);
}

void bias_backward(const float* dy, float* db, i64 rows, int cols) {
    if (!db || rows <= 0 || cols <= 0) return;
    int block = 256;
    int grid = (cols + block - 1) / block;
    k_bias_backward<<<grid, block>>>(dy, db, rows, cols);
    CU_CHECK(cudaGetLastError());
}

__global__ void k_adamw(float* w, const float* g, float* m, float* v, i64 n,
                        float lr, float b1, float b2, float eps, float wd,
                        float bc1, float bc2, float gscale) {
    i64 i = blockIdx.x * i64(blockDim.x) + threadIdx.x;
    i64 stride = i64(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) {
        float gi = g[i] * gscale;
        float mi = b1 * m[i] + (1.0f - b1) * gi;
        float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        float upd = (mi / bc1) / (sqrtf(vi / bc2) + eps);
        if (wd != 0.0f) upd += wd * w[i];
        w[i] -= lr * upd;
    }
}

void adamw_step(float* w, const float* g, float* m, float* v, i64 n,
                float lr, float b1, float b2, float eps, float wd,
                float bc1, float bc2, float gscale) {
    if (n <= 0) return;
    k_adamw<<<grid_for(n, 256), 256>>>(w, g, m, v, n, lr, b1, b2, eps, wd, bc1, bc2, gscale);
    CU_CHECK(cudaGetLastError());
}

__global__ void k_adamw_multi(const AdamWDeviceParam* params, int count,
                              i64 total_blocks, float lr,
                              float b1, float b2, float eps,
                              float bc1, float bc2, float gscale) {
    const i64 grid_stride = static_cast<i64>(gridDim.x);
    for (i64 logical_block = static_cast<i64>(blockIdx.x);
         logical_block < total_blocks; logical_block += grid_stride) {
        // The prefix ranges are sorted. A binary search costs little compared
        // with launching a separate optimizer kernel for every Parameter.
        int lo = 0;
        int hi = count;
        while (lo < hi) {
            const int mid = lo + (hi - lo) / 2;
            if (params[mid].first_block <= logical_block) lo = mid + 1;
            else hi = mid;
        }
        const int param_index = lo - 1;
        if (param_index < 0) continue;
        const AdamWDeviceParam p = params[param_index];
        const i64 local_block = logical_block - p.first_block;
        const i64 begin = local_block * static_cast<i64>(blockDim.x) +
                          static_cast<i64>(threadIdx.x);
        if (begin >= p.numel) continue;
        const i64 i = begin;
        if (i < p.numel) {
            const float gi = p.grad[i] * gscale;
            const float mi = b1 * p.first_moment[i] + (1.0f - b1) * gi;
            const float vi = b2 * p.second_moment[i] + (1.0f - b2) * gi * gi;
            p.first_moment[i] = mi;
            p.second_moment[i] = vi;
            float update = (mi / bc1) / (sqrtf(vi / bc2) + eps);
            if (p.weight_decay != 0.0f) update += p.weight_decay * p.weight[i];
            p.weight[i] -= lr * update;
        }
    }
}

void adamw_step_multi(const std::vector<ops::AdamWParamView>& params,
                      float lr, float b1, float b2, float eps,
                      float bc1, float bc2, float gscale) {
    if (params.empty()) return;
    GAI_CHECK(params.size() <= static_cast<size_t>(std::numeric_limits<int>::max()),
              "adamw_step_multi: parameter count exceeds INT_MAX");

    g_adamw_host_descs.clear();
    g_adamw_host_descs.reserve(std::max(g_adamw_host_descs.capacity(), params.size()));
    i64 total_blocks = 0;
    constexpr i64 kBlock = 256;
    for (const ops::AdamWParamView& p : params) {
        if (p.numel <= 0) continue;
        GAI_CHECK(p.weight && p.grad && p.first_moment && p.second_moment,
                  "adamw_step_multi: null CUDA pointer for non-empty parameter");
        const i64 blocks = p.numel / kBlock + (p.numel % kBlock != 0 ? 1 : 0);
        GAI_CHECK(blocks > 0 && total_blocks <= std::numeric_limits<i64>::max() - blocks,
                  "adamw_step_multi: total block count overflow");
        g_adamw_host_descs.push_back(AdamWDeviceParam{
            p.weight, p.grad, p.first_moment, p.second_moment,
            p.numel, total_blocks, p.weight_decay
        });
        total_blocks += blocks;
    }
    if (g_adamw_host_descs.empty()) return;

    GAI_CHECK(g_adamw_host_descs.size() <= static_cast<size_t>(std::numeric_limits<int>::max()),
              "adamw_step_multi: active parameter count exceeds INT_MAX");
    const size_t bytes = g_adamw_host_descs.size() * sizeof(AdamWDeviceParam);
    bool adamw_storage_changed = false;
    auto* device_params = static_cast<AdamWDeviceParam*>(ensure_desc_workspace(
        g_adamw_descs, g_adamw_descs_bytes, g_adamw_descs_device,
        bytes, adamw_storage_changed, "AdamW descriptor table"));
    // Parameter/gradient/moment storage addresses are stable for the lifetime
    // of an optimizer. Avoid re-uploading an identical descriptor table every
    // step; refresh it only when the model's storage layout changes.
    if (adamw_storage_changed ||
        !same_adamw_descs(g_adamw_host_descs, g_adamw_cached_descs)) {
        CU_CHECK(cudaMemcpy(device_params, g_adamw_host_descs.data(),
                           bytes, cudaMemcpyHostToDevice));
        g_adamw_cached_descs.assign(g_adamw_host_descs.begin(),
                                    g_adamw_host_descs.end());
    }

    const int grid = static_cast<int>(std::min<i64>(total_blocks, 65535));
    k_adamw_multi<<<grid, 256>>>(device_params,
                                  static_cast<int>(g_adamw_host_descs.size()),
                                  total_blocks, lr, b1, b2, eps, bc1, bc2, gscale);
    CU_CHECK(cudaGetLastError());
}

__global__ void k_lion(float* w, const float* g, float* m, i64 n,
                       float lr, float b1, float b2, float wd, float gscale) {
    i64 i = blockIdx.x * i64(blockDim.x) + threadIdx.x;
    i64 stride = i64(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) {
        float gi = g[i] * gscale;
        float mi = m[i];
        float c = b1 * mi + (1.0f - b1) * gi;
        float upd = (c > 0.0f) ? 1.0f : ((c < 0.0f) ? -1.0f : 0.0f);
        if (wd != 0.0f) upd += wd * w[i];
        w[i] -= lr * upd;
        m[i] = b2 * mi + (1.0f - b2) * gi;
    }
}

void lion_step(float* w, const float* g, float* m, i64 n,
               float lr, float b1, float b2, float wd, float gscale) {
    if (n <= 0) return;
    k_lion<<<grid_for(n, 256), 256>>>(w, g, m, n, lr, b1, b2, wd, gscale);
    CU_CHECK(cudaGetLastError());
}

static std::vector<cuda_ops::LionDeviceParam> g_lion_host_descs;
static std::vector<cuda_ops::LionDeviceParam> g_lion_cached_descs;
static cuda_ops::LionDeviceParam* g_lion_descs_ptr = nullptr;
static size_t g_lion_descs_bytes = 0;
static int g_lion_descs_device = -1;

// Forward declaration for k_lion_multi kernel
__global__ void k_lion_multi(const cuda_ops::LionDeviceParam* params,
                             int num_params, i64 total_blocks,
                             float lr, float b1, float b2, float gscale);

void lion_step_multi(const std::vector<ops::LionParamView>& params,
                     float lr, float b1, float b2, float gscale) {
    if (params.empty()) return;
    GAI_CHECK(params.size() <= static_cast<size_t>(std::numeric_limits<int>::max()),
              "lion_step_multi: parameter count exceeds INT_MAX");

    g_lion_host_descs.clear();
    g_lion_host_descs.reserve(std::max(g_lion_host_descs.capacity(), params.size()));
    i64 total_blocks = 0;
    constexpr i64 kBlock = 256;
    for (const ops::LionParamView& p : params) {
        if (p.numel <= 0) continue;
        GAI_CHECK(p.weight && p.grad && p.momentum,
                  "lion_step_multi: null CUDA pointer for non-empty parameter");
        const i64 blocks = p.numel / kBlock + (p.numel % kBlock != 0 ? 1 : 0);
        GAI_CHECK(blocks > 0 && total_blocks <= std::numeric_limits<i64>::max() - blocks,
                  "lion_step_multi: total block count overflow");
        g_lion_host_descs.push_back(cuda_ops::LionDeviceParam{
            p.weight, p.grad, p.momentum, p.numel, p.weight_decay
        });
        total_blocks += blocks;
    }
    if (g_lion_host_descs.empty()) return;

    GAI_CHECK(g_lion_host_descs.size() <= static_cast<size_t>(std::numeric_limits<int>::max()),
              "lion_step_multi: active parameter count exceeds INT_MAX");
    const size_t bytes = g_lion_host_descs.size() * sizeof(cuda_ops::LionDeviceParam);
    bool lion_storage_changed = false;
    void* lion_workspace_ptr = g_lion_descs_ptr;
    void* lion_workspace_ref = lion_workspace_ptr;
    auto* device_params = static_cast<cuda_ops::LionDeviceParam*>(ensure_desc_workspace(
        lion_workspace_ref, g_lion_descs_bytes, g_lion_descs_device,
        bytes, lion_storage_changed, "Lion descriptor table"));
    g_lion_descs_ptr = static_cast<cuda_ops::LionDeviceParam*>(lion_workspace_ref);
    // Note: simplified workspace management - in production would use separate tracking variables
    if (lion_storage_changed ||
        !std::equal(g_lion_host_descs.begin(), g_lion_host_descs.end(), g_lion_cached_descs.begin())) {
        CU_CHECK(cudaMemcpy(device_params, g_lion_host_descs.data(),
                           bytes, cudaMemcpyHostToDevice));
        g_lion_cached_descs.assign(g_lion_host_descs.begin(), g_lion_host_descs.end());
    }

    const int grid = static_cast<int>(std::min<i64>(total_blocks, 65535));
    k_lion_multi<<<grid, 256>>>(device_params,
                                static_cast<int>(g_lion_host_descs.size()),
                                total_blocks, lr, b1, b2, gscale);
    CU_CHECK(cudaGetLastError());
}

__global__ void k_lion_multi(const cuda_ops::LionDeviceParam* params,
                             int num_params, i64 total_blocks,
                             float lr, float b1, float b2, float gscale) {
    i64 block_id = blockIdx.x;
    i64 stride = gridDim.x;
    i64 cumulative_blocks = 0;
    int param_idx = 0;
    for (int i = 0; i < num_params; ++i) {
        i64 p_blocks = params[i].numel / 256 + (params[i].numel % 256 != 0 ? 1 : 0);
        if (block_id < cumulative_blocks + p_blocks) {
            param_idx = i;
            break;
        }
        cumulative_blocks += p_blocks;
    }
    if (param_idx >= num_params) return;

    const LionDeviceParam& p = params[param_idx];
    i64 local_block = block_id - cumulative_blocks;
    i64 idx = local_block * 256 + threadIdx.x;
    if (idx >= p.numel) return;

    float gi = p.grad[idx] * gscale;
    float mi = p.momentum[idx];
    float c = b1 * mi + (1.0f - b1) * gi;
    float upd = (c > 0.0f) ? 1.0f : ((c < 0.0f) ? -1.0f : 0.0f);
    if (p.weight_decay != 0.0f) upd += p.weight_decay * p.weight[idx];
    p.weight[idx] -= lr * upd;
    p.momentum[idx] = b2 * mi + (1.0f - b2) * gi;
}

__global__ void k_sqnorm(const float* g, i64 n, float* out) {
    extern __shared__ float smem[];
    i64 i = blockIdx.x * i64(blockDim.x) + threadIdx.x;
    i64 stride = i64(gridDim.x) * blockDim.x;

    double s = 0.0;
    for (; i < n; i += stride) { double v = (double)g[i]; s += v * v; }

    float sf = (float)s;
    sf = block_sum(sf, smem);
    if (threadIdx.x == 0) out[blockIdx.x] = sf;
}

__global__ void k_scale_grad(float* g, i64 n, float scale) {
    i64 i = blockIdx.x * i64(blockDim.x) + threadIdx.x;
    i64 stride = i64(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) g[i] *= scale;
}

void scale_grad(float* g, i64 n, float scale) {
    if (n <= 0) return;
    k_scale_grad<<<grid_for(n, 256), 256>>>(g, n, scale);
    CU_CHECK(cudaGetLastError());
}

double global_sq_norm(const float* g, i64 n) {
    if (n <= 0) return 0.0;
    const int block = 256;
    const int grid = 64;
    float* partial = static_cast<float*>(workspace(sizeof(float) * grid));
    size_t sh = sizeof(float) * ((block + WARP - 1) / WARP + 1);
    k_sqnorm<<<grid, block, sh>>>(g, n, partial);
    CU_CHECK(cudaGetLastError());
    float hp[grid];
    CU_CHECK(cudaMemcpy(hp, partial, sizeof(float) * grid, cudaMemcpyDeviceToHost));
    double s = 0.0;
    for (int i = 0; i < grid; ++i) s += hp[i];
    return s;
}

__global__ void k_reduce_sq_partials(const float* values, i64 n, double* out) {
    extern __shared__ double shared[];
    double local = 0.0;
    for (i64 i = static_cast<i64>(threadIdx.x); i < n; i += blockDim.x)
        local += static_cast<double>(values[i]);
    shared[threadIdx.x] = local;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            shared[threadIdx.x] += shared[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[0] = shared[0];
}

__global__ void k_sqnorm_multi(const NormDeviceSpan* spans, int count,
                               i64 total_blocks, float* partial) {
    extern __shared__ float smem[];
    constexpr i64 kElementsPerBlock = 1024;
    for (i64 logical_block = static_cast<i64>(blockIdx.x);
         logical_block < total_blocks;
         logical_block += static_cast<i64>(gridDim.x)) {
        int lo = 0;
        int hi = count;
        while (lo < hi) {
            const int mid = lo + (hi - lo) / 2;
            if (spans[mid].first_block <= logical_block) lo = mid + 1;
            else hi = mid;
        }
        const int span_index = lo - 1;
        if (span_index < 0) continue;
        const NormDeviceSpan span = spans[span_index];
        const i64 local_block = logical_block - span.first_block;
        const i64 base = local_block * kElementsPerBlock +
                         static_cast<i64>(threadIdx.x);

        double sum = 0.0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const i64 index = base + static_cast<i64>(j) * blockDim.x;
            if (index < span.numel) {
                const double value = static_cast<double>(span.grad[index]);
                sum += value * value;
            }
        }
        const float reduced = block_sum(static_cast<float>(sum), smem);
        if (threadIdx.x == 0) partial[logical_block] = reduced;
    }
}

double global_sq_norm_multi(const std::vector<std::pair<const float*, i64>>& parts) {
    size_t active = 0;
    for (const auto& part : parts) {
        GAI_CHECK(part.second >= 0, "global_sq_norm_multi: negative tensor length");
        if (part.second > 0) {
            GAI_CHECK(part.first != nullptr, "global_sq_norm_multi: null tensor pointer");
            ++active;
        }
    }
    if (active == 0) return 0.0;
    GAI_CHECK(active <= static_cast<size_t>(std::numeric_limits<int>::max()),
              "global_sq_norm_multi: active tensor count exceeds INT_MAX");

    constexpr i64 kElementsPerBlock = 1024;
    g_norm_host_descs.clear();
    g_norm_host_descs.reserve(std::max(g_norm_host_descs.capacity(), active));
    i64 total_blocks = 0;
    for (const auto& part : parts) {
        if (part.second <= 0) continue;
        const i64 blocks = part.second / kElementsPerBlock +
                           (part.second % kElementsPerBlock != 0 ? 1 : 0);
        GAI_CHECK(blocks > 0 &&
                  total_blocks <= std::numeric_limits<i64>::max() - blocks,
                  "global_sq_norm_multi: total block count overflow");
        g_norm_host_descs.push_back(NormDeviceSpan{part.first, part.second, total_blocks});
        total_blocks += blocks;
    }

    GAI_CHECK(total_blocks <= static_cast<i64>(std::numeric_limits<int>::max()) * 1024,
              "global_sq_norm_multi: partial count is unreasonable");
    const size_t desc_bytes = g_norm_host_descs.size() * sizeof(NormDeviceSpan);
    bool norm_storage_changed = false;
    auto* device_spans = static_cast<NormDeviceSpan*>(ensure_desc_workspace(
        g_norm_descs, g_norm_descs_bytes, g_norm_descs_device,
        desc_bytes, norm_storage_changed, "gradient-norm descriptor table"));
    if (norm_storage_changed ||
        !same_norm_descs(g_norm_host_descs, g_norm_cached_descs)) {
        CU_CHECK(cudaMemcpy(device_spans, g_norm_host_descs.data(),
                           desc_bytes, cudaMemcpyHostToDevice));
        g_norm_cached_descs.assign(g_norm_host_descs.begin(),
                                    g_norm_host_descs.end());
    }

    // Use the existing thread-local workspace for partials and one double result.
    const size_t partial_count = static_cast<size_t>(total_blocks);
    GAI_CHECK(partial_count <=
              ((std::numeric_limits<size_t>::max)() - sizeof(double) - sizeof(float)) /
                  sizeof(float),
              "global_sq_norm_multi: workspace size overflow");
    const size_t result_offset_floats = (partial_count + 1u) & ~size_t(1u);
    const size_t required_bytes = result_offset_floats * sizeof(float) + sizeof(double);
    auto* base = static_cast<unsigned char*>(workspace(required_bytes));
    float* partial = reinterpret_cast<float*>(base);
    double* result = reinterpret_cast<double*>(base + result_offset_floats * sizeof(float));

    const int grid = static_cast<int>(std::min<i64>(total_blocks, 65535));
    const size_t sh = sizeof(float) * ((256 + WARP - 1) / WARP + 1);
    k_sqnorm_multi<<<grid, 256, sh>>>(device_spans, static_cast<int>(g_norm_host_descs.size()),
                                      total_blocks, partial);
    CU_CHECK(cudaGetLastError());

    // Accumulate per-block FP32 partials in FP64, then transfer only one scalar.
    // This preserves the old FP64 host accumulation while avoiding a large D2H copy.
    k_reduce_sq_partials<<<1, 256, 256 * sizeof(double)>>>(partial, total_blocks, result);
    CU_CHECK(cudaGetLastError());

    double host_result = 0.0;
    CU_CHECK(cudaMemcpy(&host_result, result, sizeof(double), cudaMemcpyDeviceToHost));
    return host_result;
}

} // namespace cuda_ops
} // namespace gai
