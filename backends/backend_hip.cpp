// ══════════════════════════════════════════════════════════════════════════════
// backend_hip.cpp — AMD GPU (ROCm/HIP) backend implementation
// ══════════════════════════════════════════════════════════════════════════════
#ifdef GAI_HIP

#include "backends/backend_hip.h"
#include "core/common.h"

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <cmath>

namespace gai {
namespace hip_backend {

static hipblasHandle_t g_hipblas = nullptr;

hipblasHandle_t& hipblas_handle() { return g_hipblas; }

void init() {
    if (g_hipblas) return;
    HIPBLAS_CHECK(hipblasCreate(&g_hipblas));
    int dev = 0;
    HIP_CHECK(hipGetDevice(&dev));
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, dev));
    log_info(strfmt("[hip] device: %s  gcnArchName: %s  VRAM: %.1f GB",
                    prop.name, prop.gcnArchName,
                    prop.totalGlobalMem / 1e9));
}

void finalize() {
    if (g_hipblas) { hipblasDestroy(g_hipblas); g_hipblas = nullptr; }
}

void gemm_fp32(bool trans_a, bool trans_b,
               int M, int N, int K, float alpha,
               const float* A, int lda,
               const float* B, int ldb,
               float beta, float* C, int ldc) {
    hipblasOperation_t opA = trans_a ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    hipblasOperation_t opB = trans_b ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    // hipBLAS is column-major; swap A↔B and M↔N
    HIPBLAS_CHECK(hipblasSgemm(g_hipblas,
        opB, opA,
        N, M, K,
        &alpha,
        B, ldb,
        A, lda,
        &beta,
        C, ldc));
}

void gemm_fp16(int M, int N, int K, float alpha,
               const __half* A, const __half* B,
               float beta, float* C) {
    // hipBLAS HGEMM: accumulate in FP32 via hipblasSgemmEx
    HIPBLAS_CHECK(hipblasSgemmEx(g_hipblas,
        HIPBLAS_OP_T, HIPBLAS_OP_N,
        N, M, K,
        &alpha,
        B, HIPBLAS_R_16F, K,
        A, HIPBLAS_R_16F, K,
        &beta,
        C, HIPBLAS_R_32F, N));
}

// ── Attention kernel: warp-parallel softmax (warpSize=64 on RDNA) ────────────
// Each wavefront (64 threads) handles one query token.
__global__ void k_flash_attn_hip(
        const float* __restrict__ q,   // [B, T, H, hd]
        const float* __restrict__ k_,  // [B, T, KV, hd]
        const float* __restrict__ v_,  // [B, T, KV, hd]
        float*       __restrict__ out, // [B, H, T, hd]
        int T, int H, int KV, int hd, float scale, int B)
{
    // One block = one (batch, head, query_token)
    const int bh  = blockIdx.x;
    const int tq  = blockIdx.y;
    const int b   = bh / H;
    const int h   = bh % H;
    const int kvh = h / (H / KV);
    const int tid = threadIdx.x; // 0..63 on RDNA (wavefront=64)

    if (b >= B || tq >= T) return;

    const size_t qs  = static_cast<size_t>(T) * H  * hd;
    const size_t kvs = static_cast<size_t>(T) * KV * hd;

    const float* qh = q   + b * qs  + (static_cast<size_t>(tq) * H  + h)   * hd;
    // Q/K/V use token-major model storage: [B,T,heads,hd].
    const float* kh = k_  + b * kvs + static_cast<size_t>(kvh) * hd;
    const float* vh = v_  + b * kvs + static_cast<size_t>(kvh) * hd;
    float*       oh = out + b * qs  + (static_cast<size_t>(tq) * H  + h)   * hd;

    // Online softmax per token (causal). Use an explicit shared-memory
    // reduction instead of CUDA's 32-lane shuffle mask: HIP may execute
    // 32- or 64-lane waves depending on architecture, while this CTA has
    // exactly WARP_SIZE logical workers.
    extern __shared__ float smem[];
    float* acc = smem;
    float* dot_smem = smem + hd;

    for (int d = tid; d < hd; d += blockDim.x)
        acc[d] = 0.0f;
    __syncthreads();

    float m = -INFINITY, lse = 0.f;

    for (int j = 0; j <= tq; ++j) {
        // Each worker computes a partial dot product over its strided dims.
        float partial = 0.0f;
        for (int d = tid; d < hd; d += blockDim.x)
            partial = fmaf(qh[d], kh[static_cast<size_t>(j) * KV * hd + d], partial);
        dot_smem[tid] = partial;
        __syncthreads();

        // One deterministic reduction across every logical CTA worker.
        if (tid == 0) {
            float sum = 0.0f;
            for (int lane = 0; lane < blockDim.x; ++lane)
                sum += dot_smem[lane];
            dot_smem[0] = sum;
        }
        __syncthreads();
        const float dot = dot_smem[0] * scale;

        const float m_new = fmaxf(m, dot);
        const float alpha = expf(m - m_new);
        const float beta = expf(dot - m_new);
        lse = lse * alpha + beta;
        for (int d = tid; d < hd; d += blockDim.x)
            acc[d] = acc[d] * alpha + beta * vh[static_cast<size_t>(j) * KV * hd + d];
        m = m_new;
    }
    __syncthreads();

    // Write normalised output
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        oh[d] = acc[d] / lse;
    }
}

void attention_forward_hip(
        const float* q, const float* k, const float* v, float* out,
        int B, int T, int H, int KV, int hd, float scale)
{
    GAI_CHECK(q && k && v && out, "HIP attention: null tensor");
    GAI_CHECK(B > 0 && T > 0 && H > 0 && KV > 0 && H % KV == 0 &&
              hd > 0 && std::isfinite(scale),
              "HIP attention: invalid geometry or scale");
    dim3 grid(static_cast<unsigned>(B * H), static_cast<unsigned>(T));
    dim3 block(WARP_SIZE); // 64 logical workers; reduction is wave-size independent
    const size_t shmem_size =
        static_cast<size_t>(hd + WARP_SIZE) * sizeof(float);
    hipLaunchKernelGGL(k_flash_attn_hip, grid, block, shmem_size, 0,
                       q, k, v, out, T, H, KV, hd, scale, B);
    HIP_CHECK(hipGetLastError());
}

} // namespace hip_backend
} // namespace gai

#endif // GAI_HIP
