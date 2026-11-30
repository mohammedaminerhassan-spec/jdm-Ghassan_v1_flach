#include "core/tensor.h"
#include "quantization/quantize.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace {
void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "cpu_core_test: %s\n", message);
        std::abort();
    }
}

double rmse(const float* a, const float* b, i64 n) {
    long double sum = 0.0L;
    for (i64 i = 0; i < n; ++i) {
        const long double d = static_cast<long double>(a[i]) -
                              static_cast<long double>(b[i]);
        sum += d * d;
    }
    return n > 0 ? std::sqrt(static_cast<double>(sum / n)) : 0.0;
}
}

int main() {
    using namespace gai;

    Tensor source({96}, DType::F32, Device::CPU);
    require(source.defined(), "could not allocate source tensor");
    for (i64 i = 0; i < source.numel(); ++i) {
        const double x = static_cast<double>(i) * 0.173;
        source.f32()[i] = static_cast<float>(0.75 * std::sin(x) +
                                              0.25 * std::cos(x * 0.37));
    }

    Tensor q8 = quant::quantize(source, DType::Q8_0);
    Tensor dq8 = quant::dequantize(q8, DType::F32);
    require(dq8.defined() && dq8.numel() == source.numel(),
            "Q8_0 round-trip shape mismatch");
    require(rmse(source.f32(), dq8.f32(), source.numel()) < 0.02,
            "Q8_0 round-trip error exceeded tolerance");

    Tensor q4 = quant::quantize(source, DType::Q4_0);
    Tensor dq4 = quant::dequantize(q4, DType::F32);
    require(dq4.defined() && dq4.numel() == source.numel(),
            "Q4_0 round-trip shape mismatch");
    require(rmse(source.f32(), dq4.f32(), source.numel()) < 0.20,
            "Q4_0 round-trip error exceeded tolerance");

    for (i64 i = 0; i < dq8.numel(); ++i)
        require(std::isfinite(dq8.f32()[i]), "Q8_0 produced a non-finite value");
    for (i64 i = 0; i < dq4.numel(); ++i)
        require(std::isfinite(dq4.f32()[i]), "Q4_0 produced a non-finite value");

    std::puts("cpu_core_test: quantization round-trips passed");
    return 0;
}
