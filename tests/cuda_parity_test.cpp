// CUDA parity tests: compare CUDA kernels against CPU reference implementations.
// Complements tests/cuda_attention_test.cpp (tiled attention parity).
// Runs only when a CUDA device is available; otherwise reports SKIP and exits 0.
// IMPORTANT: CUDA ops expect DEVICE pointers - all inputs/outputs are copied explicitly.

#include "core/common.h"
#include "core/ops.h"
#include "core/device.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace gai;

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool cond, const char* what) {
    ++g_checks;
    if (!cond) { ++g_failures; std::fprintf(stderr, "  [FAIL] %s\n", what); }
}

void cuda_check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// RAII device buffer
struct DevBuf {
    void* p = nullptr;
    explicit DevBuf(size_t bytes) { cuda_check(cudaMalloc(&p, bytes), "cudaMalloc"); }
    ~DevBuf() { if (p) cudaFree(p); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

void test_gemm_parity() {
    std::printf("[test] CUDA gemm parity\n");
    const int M = 32, N = 24, K = 48;
    std::vector<float> hA(M * K), hB(K * N), hC(M * N, 0.0f), c_cpu(M * N, 0.0f);
    for (int i = 0; i < M * K; ++i) hA[i] = 0.01f * static_cast<float>(i % 17);
    for (int i = 0; i < K * N; ++i) hB[i] = 0.02f * static_cast<float>(i % 13);

    ops::gemm(Device::CPU, false, false, M, N, K, 1.0f, hA.data(), K, hB.data(), N, 0.0f, c_cpu.data(), N);

    DevBuf dA(hA.size() * sizeof(float)), dB(hB.size() * sizeof(float)), dC(hC.size() * sizeof(float));
    cuda_check(cudaMemcpy(dA.p, hA.data(), hA.size() * sizeof(float), cudaMemcpyHostToDevice), "copy A");
    cuda_check(cudaMemcpy(dB.p, hB.data(), hB.size() * sizeof(float), cudaMemcpyHostToDevice), "copy B");
    // Force FP32 path to get a meaningful numerical comparison
    ops::gemm(Device::CUDA, false, false, M, N, K, 1.0f,
              static_cast<const float*>(dA.p), K, static_cast<const float*>(dB.p), N,
              0.0f, static_cast<float*>(dC.p), N);
    cuda_check(cudaDeviceSynchronize(), "sync gemm");
    cuda_check(cudaMemcpy(hC.data(), dC.p, hC.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy C");

    float max_err = 0.0f;
    for (int i = 0; i < M * N; ++i) max_err = fmaxf(max_err, std::fabs(c_cpu[i] - hC[i]));
    check(max_err < 2e-3f, "gemm CPU vs CUDA parity");
}

void test_elementwise_parity() {
    std::printf("[test] CUDA elementwise parity\n");
    const i64 n = 4096;
    std::vector<float> ha(n), hb(n), hout(n), out_cpu(n);
    for (i64 i = 0; i < n; ++i) { ha[i] = static_cast<float>(i % 100); hb[i] = 3.0f; }
    ops::add(Device::CPU, ha.data(), hb.data(), out_cpu.data(), n);

    DevBuf da(n * sizeof(float)), db(n * sizeof(float)), dout(n * sizeof(float));
    cuda_check(cudaMemcpy(da.p, ha.data(), n * sizeof(float), cudaMemcpyHostToDevice), "copy a");
    cuda_check(cudaMemcpy(db.p, hb.data(), n * sizeof(float), cudaMemcpyHostToDevice), "copy b");
    ops::add(Device::CUDA, static_cast<const float*>(da.p), static_cast<const float*>(db.p),
             static_cast<float*>(dout.p), n);
    cuda_check(cudaDeviceSynchronize(), "sync add");
    cuda_check(cudaMemcpy(hout.data(), dout.p, n * sizeof(float), cudaMemcpyDeviceToHost), "copy out");

    float max_err = 0.0f;
    for (i64 i = 0; i < n; ++i) max_err = fmaxf(max_err, std::fabs(out_cpu[i] - hout[i]));
    check(max_err < 1e-4f, "add CPU vs CUDA parity");
}

void test_rmsnorm_parity() {
    std::printf("[test] CUDA rmsnorm parity\n");
    const i64 rows = 16, dim = 64;
    std::vector<float> hx(rows * dim), hw(dim, 1.0f);
    std::vector<float> y_cpu(rows * dim), y_gpu(rows * dim);
    std::vector<float> r_cpu(rows), r_gpu(rows);
    for (i64 i = 0; i < rows * dim; ++i) hx[i] = 0.05f * static_cast<float>(i % dim);

    ops::rmsnorm_forward(Device::CPU, hx.data(), hw.data(), y_cpu.data(), r_cpu.data(), rows, dim, 1e-5f);

    DevBuf dx(hx.size() * sizeof(float)), dw(hw.size() * sizeof(float));
    DevBuf dy(y_gpu.size() * sizeof(float)), dr(r_gpu.size() * sizeof(float));
    cuda_check(cudaMemcpy(dx.p, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "copy x");
    cuda_check(cudaMemcpy(dw.p, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice), "copy w");
    ops::rmsnorm_forward(Device::CUDA, static_cast<const float*>(dx.p), static_cast<const float*>(dw.p),
                         static_cast<float*>(dy.p), static_cast<float*>(dr.p), rows, dim, 1e-5f);
    cuda_check(cudaDeviceSynchronize(), "sync rmsnorm");
    cuda_check(cudaMemcpy(y_gpu.data(), dy.p, y_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy y");

    float max_err = 0.0f;
    for (i64 i = 0; i < rows * dim; ++i) max_err = fmaxf(max_err, std::fabs(y_cpu[i] - y_gpu[i]));
    check(max_err < 5e-3f, "rmsnorm CPU vs CUDA parity");
}

} // namespace

int main() {
    std::printf("=== Ghassan AI CUDA parity tests ===\n");
    if (!gai::cuda_available()) {
        std::printf("CUDA device not available - SKIPPING CUDA tests (not a failure)\n");
        return 0;
    }
    try {
        cuda_check(cudaSetDevice(0), "select device 0");
        test_gemm_parity();
        test_elementwise_parity();
        test_rmsnorm_parity();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[FAIL] %s\n", e.what());
        return 1;
    }
    std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
    if (g_failures > 0) { std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures); return 1; }
    std::printf("ALL CUDA PARITY TESTS PASSED\n");
    return 0;
}
