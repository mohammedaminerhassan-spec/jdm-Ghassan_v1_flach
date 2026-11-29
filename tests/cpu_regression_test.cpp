#include "core/ops.h"
#include "core/device.h"
#include "core/dtype.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* name) {
    if (ok) {
        std::printf("[PASS] %s\n", name);
    } else {
        std::printf("[FAIL] %s\n", name);
        ++failures;
    }
}

void test_attention_all_keys_masked() {
    const int B = 1, Tq = 1, Tk = 4, H = 2, KV = 1, hd = 8;
    std::vector<float> q(static_cast<size_t>(B) * Tq * H * hd, 0.0f);
    std::vector<float> k(static_cast<size_t>(B) * Tk * KV * hd, 0.0f);
    std::vector<float> v(static_cast<size_t>(B) * Tk * KV * hd, 0.0f);
    std::vector<float> out(static_cast<size_t>(B) * Tq * H * hd, 7.0f);
    const float scale = 1.0f;

    gai::ops::attention_forward_kv_ex(gai::Device::CPU, q.data(), k.data(), v.data(),
                                      false, out.data(), B, Tq, Tk, H, KV, hd,
                                      1, scale, 1);
    bool finite = true;
    for (float x : out) finite = finite && std::isfinite(x);
    check(finite, "cpu_attention_finite");
}

void test_attention_inf_score_row() {
    const int B = 1, Tq = 2, Tk = 3, H = 1, KV = 1, hd = 4;
    std::vector<float> q(static_cast<size_t>(B) * Tq * H * hd, 1.0f);
    std::vector<float> k(static_cast<size_t>(B) * Tk * KV * hd, 0.0f);
    std::vector<float> v(static_cast<size_t>(B) * Tk * KV * hd, 1.0f);
    std::vector<float> out(static_cast<size_t>(B) * Tq * H * hd, 0.0f);
    k[0] = -std::numeric_limits<float>::infinity();

    gai::ops::attention_forward_kv_ex(gai::Device::CPU, q.data(), k.data(), v.data(),
                                      false, out.data(), B, Tq, Tk, H, KV, hd,
                                      0, 1.0f, 0);
    bool finite = true;
    for (float x : out) finite = finite && std::isfinite(x);
    check(finite, "cpu_attention_inf_score_no_nan");
}

void test_attention_parity_fp16_kv() {
    const int B = 2, Tq = 5, Tk = 13, H = 4, KV = 2, hd = 16;
    const size_t qn = static_cast<size_t>(B) * Tq * H * hd;
    const size_t kn = static_cast<size_t>(B) * Tk * KV * hd;
    std::vector<float> q(qn), k32(kn), v32(kn);
    for (size_t i = 0; i < qn; ++i) q[i] = static_cast<float>((i % 7) - 3) * 0.1f;
    for (size_t i = 0; i < kn; ++i) {
        k32[i] = static_cast<float>((i % 11) - 5) * 0.05f;
        v32[i] = static_cast<float>((i % 5) - 2) * 0.2f;
    }
    std::vector<gai::u16> k16(kn), v16(kn);
    for (size_t i = 0; i < kn; ++i) {
        k16[i] = gai::fp32_to_fp16(k32[i]);
        v16[i] = gai::fp32_to_fp16(v32[i]);
    }
    std::vector<float> a(qn, 0.0f), b(qn, 0.0f);
    const float scale = 0.25f;
    gai::ops::attention_forward_kv_ex(gai::Device::CPU, q.data(), k16.data(), v16.data(),
                                      true, a.data(), B, Tq, Tk, H, KV, hd, 3, scale, 4);
    for (size_t i = 0; i < kn; ++i) { k32[i] = gai::fp16_to_fp32(k16[i]); v32[i] = gai::fp16_to_fp32(v16[i]); }
    gai::ops::attention_forward_kv_ex(gai::Device::CPU, q.data(), k32.data(), v32.data(),
                                      false, b.data(), B, Tq, Tk, H, KV, hd, 3, scale, 4);
    float max_err = 0.0f;
    for (size_t i = 0; i < qn; ++i) max_err = std::fmax(max_err, std::fabs(a[i] - b[i]));
    check(max_err < 1.0e-3f, "cpu_attention_fp16_matches_dequantized_fp32");
}

}  // namespace

int main() {
    test_attention_all_keys_masked();
    test_attention_inf_score_row();
    test_attention_parity_fp16_kv();
    if (failures != 0) {
        std::printf("[FAIL] %d regression test(s) failed\n", failures);
        return 1;
    }
    std::printf("[PASS] all CPU regression tests passed\n");
    return 0;
}
