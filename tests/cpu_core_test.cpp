#include "core/tensor.h"
#include "quantization/quantize.h"
#include "quantization/quant_train.h"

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

    // FP8 must use actual E4M3/E5M2 encodings and preserve shape metadata.
    quant::FP8Tensor fp8a = quant::to_fp8_e4m3(source, true, false);
    Tensor fp8a_back = quant::from_fp8_e4m3(fp8a);
    require(fp8a.data.dtype() == DType::U8, "FP8 E4M3 storage must be bytes");
    require(fp8a.original_shape == source.shape() && fp8a.per_channel,
            "FP8 E4M3 metadata was not preserved");
    require(fp8a_back.shape() == source.shape(), "FP8 E4M3 shape was not restored");
    require(rmse(source.f32(), fp8a_back.f32(), source.numel()) < 0.02,
            "FP8 E4M3 round-trip error exceeded tolerance");

    quant::FP8Tensor fp8b = quant::to_fp8_e5m2(source, false);
    Tensor fp8b_back = quant::from_fp8_e5m2(fp8b);
    require(!fp8b.per_channel && fp8b.scale.numel() == 1,
            "FP8 E5M2 per-tensor metadata mismatch");
    require(fp8b_back.shape() == source.shape(), "FP8 E5M2 shape was not restored");
    require(rmse(source.f32(), fp8b_back.f32(), source.numel()) < 0.06,
            "FP8 E5M2 round-trip error exceeded tolerance");

    quant::QuantConfig asym_cfg;
    asym_cfg.mode = quant::QuantMode::INT8_ASYMMETRIC;
    asym_cfg.per_channel = false;
    asym_cfg.stochastic_rounding = false;
    quant::QuantizedTensor asym = quant::quantize(source, asym_cfg);
    Tensor asym_back = quant::dequantize(asym);
    require(asym_back.shape() == source.shape(),
            "INT8 asymmetric shape was not restored");
    require(rmse(source.f32(), asym_back.f32(), source.numel()) < 0.02,
            "INT8 asymmetric scale/zero-point round-trip failed");

    // Odd group size and odd total element count exercise nibble packing boundaries.
    Tensor odd({15}, DType::F32, Device::CPU);
    for (i64 i = 0; i < odd.numel(); ++i)
        odd.f32()[i] = static_cast<float>(i - 7) / 7.0f;
    quant::INT4Tensor int4 = quant::to_int4_symmetric(odd, 7);
    Tensor int4_back = quant::from_int4_symmetric(int4);
    require(int4.original_numel == odd.numel() && int4.original_shape == odd.shape(),
            "INT4 shape/numel metadata was not preserved");
    require(int4_back.shape() == odd.shape(),
            "INT4 dequantization did not restore the original shape");
    require(rmse(odd.f32(), int4_back.f32(), odd.numel()) < 0.12,
            "INT4 symmetric round-trip error exceeded tolerance");

    std::puts("cpu_core_test: Q4/Q8/FP8/INT8/INT4 round-trips passed");
    return 0;
}
