// CUDA parity tests: compare CUDA kernels against CPU reference implementations.
// Complements tests/cuda_attention_test.cpp (tiled attention parity).
// Runs only when a CUDA device is available; otherwise reports SKIP and exits 0.

#include "core/common.h"
#include "core/ops.h"
#include "core/device.h"
#include "core/tensor.h"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace gai;

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool cond, const char* what) {
    ++g_checks;
    if (!cond) { ++g_failures; std::fprintf(stderr, "  [FAIL] %s\n", what); }
}

void test_gemm_parity() {
    std::printf("[test] CUDA gemm parity\n");
    const int M = 32, N = 24, K = 48;
    std::vector<float> A(M * K), B(K * N);
    for (int i = 0; i < M * K; ++i) A[i] = 0.01f * static_cast<float>(i % 17);
    for (int i = 0; i < K * N; ++i) B[i] = 0.02f * static_cast<float>(i % 13);
    std::vector<float> c_cpu(M * N, 0.0f), c_gpu(M * N, 0.0f);
    ops::gemm(Device::CPU, false, false, M, N, K, 1.0f, A.data(), K, B.data(), N, 0.0f, c_cpu.data(), N);
    ops::gemm(Device::CUDA, false, false, M, N, K, 1.0f, A.data(), K, B.data(), N, 0.0f, c_gpu.data(), N);
    float max_err = 0.0f;
    for (int i = 0; i < M * N; ++i) max_err = fmaxf(max_err, std::fabs(c_cpu[i] - c_gpu[i]));
    check(max_err < 2e-3f, "gemm CPU vs CUDA parity");
}

void test_elementwise_parity() {
    std::printf("[test] CUDA elementwise parity\n");
    const i64 n = 4096;
    std::vector<float> a(n), b(n), out_cpu(n), out_gpu(n);
    for (i64 i = 0; i < n; ++i) { a[i] = static_cast<float>(i % 100); b[i] = 3.0f; }
    ops::add(Device::CPU, a.data(), b.data(), out_cpu.data(), n);
    ops::add(Device::CUDA, a.data(), b.data(), out_gpu.data(), n);
    float max_err = 0.0f;
    for (i64 i = 0; i < n; ++i) max_err = fmaxf(max_err, std::fabs(out_cpu[i] - out_gpu[i]));
    check(max_err < 1e-4f, "add CPU vs CUDA parity");
}

void test_rmsnorm_parity() {
    std::printf("[test] CUDA rmsnorm parity\n");
    const i64 rows = 16, dim = 64;
    std::vector<float> x(rows * dim), w(dim, 1.0f);
    std::vector<float> y_cpu(rows * dim), y_gpu(rows * dim);
    std::vector<float> r_cpu(rows), r_gpu(rows);
    for (i64 i = 0; i < rows * dim; ++i) x[i] = 0.05f * static_cast<float>(i % dim);
    ops::rmsnorm_forward(Device::CPU, x.data(), w.data(), y_cpu.data(), r_cpu.data(), rows, dim, 1e-5f);
    ops::rmsnorm_forward(Device::CUDA, x.data(), w.data(), y_gpu.data(), r_gpu.data(), rows, dim, 1e-5f);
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
    test_gemm_parity();
    test_elementwise_parity();
    test_rmsnorm_parity();
    std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
    if (g_failures > 0) { std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures); return 1; }
    std::printf("ALL CUDA PARITY TESTS PASSED\n");
    return 0;
}
