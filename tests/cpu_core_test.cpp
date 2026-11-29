// Extended CPU regression tests for the Ghassan AI core ops (tensor, dtype, RNG, math).
// Complements tests/cpu_regression_test.cpp which focuses on attention edge cases.

#include "core/common.h"
#include "core/dtype.h"
#include "core/tensor.h"
#include "core/ops.h"
#include "core/rng.h"

#include <cmath>
#include <cstdio>
#include <cstring>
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

void check_close(float a, float b, float tol, const char* what) {
    ++g_checks;
    if (!std::isfinite(a) || !std::isfinite(b) || std::fabs(a - b) > tol) {
        ++g_failures;
        std::fprintf(stderr, "  [FAIL] %s (got %.6f, expected %.6f)\n", what, a, b);
    }
}

void test_tensor() {
    std::printf("[test] tensor basics\n");
    Tensor t({2, 3}, DType::F32, Device::CPU);
    check(t.defined(), "tensor is defined");
    check(t.numel() == 6, "tensor numel == 6");
    check(t.nbytes() == 6 * sizeof(float), "tensor nbytes == 24");
    check(t.ndim() == 2, "tensor ndim == 2");
    check(t.dim(0) == 2 && t.dim(1) == 3, "tensor dims");

    Tensor z = Tensor::zeros({4}, DType::F32, Device::CPU);
    for (i64 i = 0; i < z.numel(); ++i) check_close(z.f32()[i], 0.0f, 0.0f, "zeros");

    Tensor c = z.clone();
    c.f32()[0] = 1.0f;
    check_close(z.f32()[0], 0.0f, 0.0f, "clone is independent");
}

void test_dtype() {
    std::printf("[test] dtype helpers\n");
    check(std::string(dtype_name(DType::F32)) == "f32", "dtype_name F32");
    check(std::string(dtype_name(DType::U8)) == "u8", "dtype_name U8");
    check(dtype_from_name("f32") == DType::F32, "dtype_from_name f32");
    check(dtype_from_name("u8") == DType::U8, "dtype_from_name u8");
    check(dtype_block_bytes(DType::F32) == 4, "f32 block bytes");
    check(dtype_block_bytes(DType::U8) == 1, "u8 block bytes");
    check(dtype_nbytes(DType::F32, 10) == 40, "f32 nbytes");
    check(dtype_nbytes(DType::U8, 10) == 10, "u8 nbytes");
}

void test_fp16_roundtrip() {
    std::printf("[test] fp32<->fp16 roundtrip\n");
    const float vals[] = {0.0f, 1.0f, -1.0f, 0.5f, 3.14159f, -7.25f, 100.0f};
    for (float v : vals) {
        u16 h = fp32_to_fp16(v);
        float r = fp16_to_fp32(h);
        check_close(r, v, std::fabs(v) * 0.01f + 1e-3f, "fp16 roundtrip");
    }
    const float bf[] = {0.0f, 1.0f, -1.0f, 3.14159f, 100.0f};
    for (float v : bf) {
        u16 b = fp32_to_bf16(v);
        float r = bf16_to_fp32(b);
        check_close(r, v, std::fabs(v) * 0.02f + 1e-2f, "bf16 roundtrip");
    }
}

void test_rng() {
    std::printf("[test] rng determinism\n");
    Rng a(12345), b(12345);
    bool same = true;
    for (int i = 0; i < 100; ++i) if (a.next_u64() != b.next_u64()) same = false;
    check(same, "same seed yields same stream");
    std::vector<u64> st = Rng::global_state();
    check(st.size() == 4, "global state size");
    Rng::set_global_state(st);
    check(Rng::global_state() == st, "global state roundtrip");
}

void test_elementwise() {
    std::printf("[test] elementwise ops\n");
    const i64 n = 128;
    std::vector<float> a(n), b(n), out(n);
    for (i64 i = 0; i < n; ++i) { a[i] = static_cast<float>(i); b[i] = 2.0f; }
    ops::add(Device::CPU, a.data(), b.data(), out.data(), n);
    for (i64 i = 0; i < n; ++i) check_close(out[i], a[i] + 2.0f, 1e-5f, "add");
    ops::scale_inplace(Device::CPU, out.data(), 3.0f, n);
    for (i64 i = 0; i < n; ++i) check_close(out[i], (a[i] + 2.0f) * 3.0f, 1e-5f, "scale_inplace");
    ops::zero(Device::CPU, out.data(), n);
    for (i64 i = 0; i < n; ++i) check_close(out[i], 0.0f, 0.0f, "zero");
}

void test_gemm() {
    std::printf("[test] gemm\n");
    const float A[6] = {1, 2, 3, 4, 5, 6};
    const float B[6] = {7, 8, 9, 10, 11, 12};
    float C[4] = {0, 0, 0, 0};
    ops::gemm(Device::CPU, false, false, 2, 2, 3, 1.0f, A, 3, B, 2, 0.0f, C, 2);
    const float expected[4] = {58, 64, 139, 154};
    for (int i = 0; i < 4; ++i) check_close(C[i], expected[i], 1e-4f, "gemm result");
}

void test_swiglu_gelu() {
    std::printf("[test] swiglu / gelu\n");
    const i64 n = 64;
    std::vector<float> g(n), u(n), out(n), dg(n), du(n), dout(n, 1.0f);
    for (i64 i = 0; i < n; ++i) { g[i] = 0.01f * static_cast<float>(i) - 1.0f; u[i] = 0.02f * static_cast<float>(i); }
    ops::swiglu_forward(Device::CPU, g.data(), u.data(), out.data(), n);
    bool finite = true;
    for (i64 i = 0; i < n; ++i) if (!std::isfinite(out[i])) finite = false;
    check(finite, "swiglu_forward finite");
    ops::swiglu_backward(Device::CPU, g.data(), u.data(), dout.data(), dg.data(), du.data(), n);
    finite = true;
    for (i64 i = 0; i < n; ++i) if (!std::isfinite(dg[i]) || !std::isfinite(du[i])) finite = false;
    check(finite, "swiglu_backward finite");
    std::vector<float> gelu_in(n), gelu_out(n), gelu_din(n);
    for (i64 i = 0; i < n; ++i) gelu_in[i] = 0.1f * static_cast<float>(i) - 2.0f;
    ops::gelu_forward(Device::CPU, gelu_in.data(), gelu_out.data(), n);
    ops::gelu_backward(Device::CPU, gelu_in.data(), dout.data(), gelu_din.data(), n);
    finite = true;
    for (i64 i = 0; i < n; ++i) if (!std::isfinite(gelu_out[i]) || !std::isfinite(gelu_din[i])) finite = false;
    check(finite, "gelu finite");
}

void test_rmsnorm() {
    std::printf("[test] rmsnorm\n");
    const i64 rows = 4, dim = 16;
    std::vector<float> x(rows * dim), w(dim, 1.0f), y(rows * dim), rrms(rows);
    for (i64 i = 0; i < rows * dim; ++i) x[i] = 0.5f * static_cast<float>(i % dim);
    ops::rmsnorm_forward(Device::CPU, x.data(), w.data(), y.data(), rrms.data(), rows, dim, 1e-5f);
    for (i64 r = 0; r < rows; ++r) {
        float mean_sq = 0.0f;
        for (i64 d = 0; d < dim; ++d) mean_sq += y[r * dim + d] * y[r * dim + d];
        mean_sq /= static_cast<float>(dim);
        check_close(std::sqrt(mean_sq), 1.0f, 1e-3f, "rmsnorm row RMS ~ 1");
    }
}

} // namespace

int main() {
    std::printf("=== Ghassan AI extended CPU core tests ===\n");
    test_tensor(); test_dtype(); test_fp16_roundtrip(); test_rng();
    test_elementwise(); test_gemm(); test_swiglu_gelu(); test_rmsnorm();
    std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
    if (g_failures > 0) { std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures); return 1; }
    std::printf("ALL EXTENDED CPU TESTS PASSED\n");
    return 0;
}
