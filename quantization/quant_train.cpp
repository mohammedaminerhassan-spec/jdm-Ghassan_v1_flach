#include "quantization/quant_train.h"
#include "core/ops.h"
#include "core/device.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>

namespace gai {
namespace quant {
namespace {

static Tensor host_copy(const Tensor& t) {
    GAI_CHECK(t.defined(), "quantization: undefined tensor");
    return t.device() == Device::CPU ? t : t.to(Device::CPU);
}

static Tensor on_device(Tensor t, Device dev) {
    return dev == Device::CPU ? t : t.to(dev);
}

static int channel_count(const std::vector<i64>& shape, bool per_channel) {
    GAI_CHECK(!shape.empty(), "quantization requires a tensor with at least one dimension");
    if (!per_channel) return 1;
    const i64 c = shape.back();
    GAI_CHECK(c > 0 && c <= std::numeric_limits<int>::max(),
              "quantization: invalid channel dimension");
    return static_cast<int>(c);
}

static void validate_source(const Tensor& src) {
    GAI_CHECK(src.defined() && src.dtype() == DType::F32,
              "quantization source must be a defined FP32 tensor");
    GAI_CHECK(src.numel() > 0, "quantization source must not be empty");
}

static void validate_finite(const float* p, i64 n, const char* what) {
    for (i64 i = 0; i < n; ++i) {
        GAI_CHECK(std::isfinite(p[i]),
                  std::string(what) + " contains NaN/Inf at element " + std::to_string(i));
    }
}

static float stochastic_round(float x) {
    const float lo = std::floor(x);
    const float fraction = x - lo;
    static thread_local std::mt19937 rng(std::random_device{}());
    static thread_local std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    return lo + (dist(rng) < fraction ? 1.0f : 0.0f);
}

static float fp8_decode_positive(uint8_t code, QuantMode mode) {
    const int exp_bits = mode == QuantMode::FP8_E4M3 ? 4 : 5;
    const int mant_bits = mode == QuantMode::FP8_E4M3 ? 3 : 2;
    const int bias = mode == QuantMode::FP8_E4M3 ? 7 : 15;
    const int exp_mask = (1 << exp_bits) - 1;
    const int mant_mask = (1 << mant_bits) - 1;
    const int exponent = (code >> mant_bits) & exp_mask;
    const int mantissa = code & mant_mask;

    if (mode == QuantMode::FP8_E4M3) {
        // E4M3FN reserves only 0x7F for NaN; exponent 0xF remains finite.
        if (exponent == exp_mask && mantissa == mant_mask)
            return std::numeric_limits<float>::quiet_NaN();
    } else {
        // E5M2 follows IEEE-like special exponent semantics.
        if (exponent == exp_mask)
            return mantissa == 0 ? std::numeric_limits<float>::infinity()
                                 : std::numeric_limits<float>::quiet_NaN();
    }

    if (exponent == 0) {
        return std::ldexp(static_cast<float>(mantissa) /
                          static_cast<float>(1 << mant_bits), 1 - bias);
    }
    const float significand = 1.0f +
        static_cast<float>(mantissa) / static_cast<float>(1 << mant_bits);
    return std::ldexp(significand, exponent - bias);
}

static uint8_t fp8_encode(float value, QuantMode mode, bool stochastic) {
    GAI_CHECK(mode == QuantMode::FP8_E4M3 || mode == QuantMode::FP8_E5M2,
              "fp8_encode: unsupported FP8 mode");
    GAI_CHECK(std::isfinite(value), "FP8 quantization does not accept NaN/Inf input");
    const bool negative = std::signbit(value);
    const float x = std::fabs(value);
    const uint8_t max_code = mode == QuantMode::FP8_E4M3 ? 0x7Eu : 0x7Bu;

    if (x == 0.0f) return negative ? 0x80u : 0u;
    if (x >= fp8_decode_positive(max_code, mode))
        return static_cast<uint8_t>((negative ? 0x80u : 0u) | max_code);

    // Positive FP8 encodings are monotonically ordered by their bit pattern.
    int lo = 0;
    int hi = max_code;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (fp8_decode_positive(static_cast<uint8_t>(mid), mode) < x)
            lo = mid + 1;
        else
            hi = mid;
    }

    uint8_t upper = static_cast<uint8_t>(lo);
    uint8_t lower = upper == 0 ? 0 : static_cast<uint8_t>(upper - 1);
    const float lower_value = fp8_decode_positive(lower, mode);
    const float upper_value = fp8_decode_positive(upper, mode);
    uint8_t chosen = upper;

    if (stochastic && upper_value > lower_value) {
        const float p_upper = (x - lower_value) / (upper_value - lower_value);
        static thread_local std::mt19937 rng(std::random_device{}());
        static thread_local std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        chosen = dist(rng) < p_upper ? upper : lower;
    } else {
        chosen = (x - lower_value <= upper_value - x) ? lower : upper;
    }

    return static_cast<uint8_t>((negative ? 0x80u : 0u) | chosen);
}

static float fp8_decode(uint8_t bits, QuantMode mode) {
    const bool negative = (bits & 0x80u) != 0;
    const float value = fp8_decode_positive(static_cast<uint8_t>(bits & 0x7Fu), mode);
    return negative ? -value : value;
}

static float fp8_max(QuantMode mode) {
    return mode == QuantMode::FP8_E4M3 ? 448.0f : 57344.0f;
}

static float quant_scale_max(QuantMode mode) {
    if (mode == QuantMode::FP8_E4M3 || mode == QuantMode::FP8_E5M2)
        return fp8_max(mode);
    return 127.0f;
}

static float compute_max_abs(const float* src, i64 begin, i64 count) {
    float maximum = 0.0f;
    for (i64 i = 0; i < count; ++i)
        maximum = std::max(maximum, std::fabs(src[begin + i]));
    return maximum;
}

static void validate_config(const QuantConfig& config) {
    GAI_CHECK(std::isfinite(config.clip_ratio) && config.clip_ratio > 0.0f &&
              config.clip_ratio <= 1.0f,
              "quantization clip_ratio must be in (0,1]");
    if (config.mode == QuantMode::INT4_SYMMETRIC)
        GAI_FAIL("INT4 uses to_int4_symmetric()/from_int4_symmetric(); it is not a QuantizedTensor mode");
    GAI_CHECK(config.mode == QuantMode::FP8_E4M3 ||
              config.mode == QuantMode::FP8_E5M2 ||
              config.mode == QuantMode::INT8_SYMMETRIC ||
              config.mode == QuantMode::INT8_ASYMMETRIC,
              "unsupported quantization mode");
}

} // namespace

QuantizedTensor quantize(const Tensor& src_fp32, const QuantConfig& config) {
    validate_source(src_fp32);
    validate_config(config);
    const Device destination = src_fp32.device();
    Tensor host = host_copy(src_fp32);
    const float* src = host.f32();
    const i64 n = host.numel();
    validate_finite(src, n, "quantization source");

    const int channels = channel_count(host.shape(), config.per_channel);
    GAI_CHECK(n % channels == 0, "quantization channel layout is not divisible");
    const i64 per_channel = n / channels;

    QuantizedTensor result;
    result.config = config;
    result.original_shape = host.shape();
    result.data = Tensor({n}, config.mode == QuantMode::INT8_SYMMETRIC ||
                              config.mode == QuantMode::INT8_ASYMMETRIC
                                  ? DType::I8 : DType::U8, Device::CPU);
    result.scales = Tensor({channels}, DType::F32, Device::CPU);
    if (config.mode == QuantMode::FP8_E4M3 || config.mode == QuantMode::FP8_E5M2 ||
        config.mode == QuantMode::INT8_ASYMMETRIC)
        result.zero_points = Tensor({channels}, DType::F32, Device::CPU);

    const float* maxmin_src = src;
    (void)maxmin_src;
    if (config.mode == QuantMode::INT8_ASYMMETRIC) {
        GAI_CHECK(channels == 1, "INT8 asymmetric quantization is per-tensor only");
        float minimum = src[0];
        float maximum = src[0];
        for (i64 i = 1; i < n; ++i) {
            minimum = std::min(minimum, src[i]);
            maximum = std::max(maximum, src[i]);
        }

        float scale = 1.0f;
        // In asymmetric mode this metadata stores the real-valued minimum
        // anchor. INT8 code -128 represents that minimum; this avoids forming
        // a huge floating zero-point and then subtracting nearly equal values.
        const float minimum_anchor = minimum;
        if (maximum > minimum) {
            // Compute in double: finite FP32 endpoints can overflow when
            // subtracted in FP32, and a narrow range can require a large scale.
            const double range = static_cast<double>(maximum) -
                                 static_cast<double>(minimum);
            const double inverse_step = 255.0 / range;
            GAI_CHECK(std::isfinite(inverse_step) && inverse_step > 0.0 &&
                      inverse_step <= static_cast<double>(std::numeric_limits<float>::max()),
                      "INT8 asymmetric range is too small for FP32 scale metadata");
            scale = static_cast<float>(inverse_step);
        }
        GAI_CHECK(std::isfinite(scale) && scale > 0.0f,
                  "INT8 asymmetric quantization produced an invalid scale");
        result.scales.f32()[0] = scale;
        result.zero_points.f32()[0] = minimum_anchor;

        int8_t* dst = result.data.ptr<int8_t>();
        for (i64 i = 0; i < n; ++i) {
            const double normalized =
                (static_cast<double>(src[i]) - static_cast<double>(minimum_anchor)) *
                static_cast<double>(scale) - 128.0;
            const float q = static_cast<float>(normalized);
            const float rounded = config.stochastic_rounding
                ? stochastic_round(q) : std::round(q);
            dst[i] = static_cast<int8_t>(std::clamp(static_cast<int>(rounded), -128, 127));
        }
    } else {
        const bool fp8 = config.mode == QuantMode::FP8_E4M3 ||
                         config.mode == QuantMode::FP8_E5M2;
        for (int c = 0; c < channels; ++c) {
            const i64 base = static_cast<i64>(c) * per_channel;
            const float maximum = compute_max_abs(src, base, per_channel);
            const float scale = maximum > 0.0f
                ? quant_scale_max(config.mode) / maximum : 1.0f;
            result.scales.f32()[c] = scale;
            if (result.zero_points.defined()) result.zero_points.f32()[c] = 0.0f;

            if (fp8) {
                uint8_t* dst = result.data.ptr<uint8_t>();
                for (i64 i = 0; i < per_channel; ++i)
                    dst[base + i] = fp8_encode(src[base + i] * scale,
                                               config.mode, config.stochastic_rounding);
            } else {
                int8_t* dst = result.data.ptr<int8_t>();
                for (i64 i = 0; i < per_channel; ++i) {
                    const float q = src[base + i] * scale;
                    const float rounded = config.stochastic_rounding ? stochastic_round(q) : std::round(q);
                    dst[base + i] = static_cast<int8_t>(std::clamp(static_cast<int>(rounded), -127, 127));
                }
            }
        }
    }

    result.data = on_device(std::move(result.data), destination);
    result.scales = on_device(std::move(result.scales), destination);
    if (result.zero_points.defined())
        result.zero_points = on_device(std::move(result.zero_points), destination);
    return result;
}

Tensor dequantize(const QuantizedTensor& src) {
    GAI_CHECK(src.data.defined() && src.scales.defined(),
              "dequantize: quantized data/scales are undefined");
    GAI_CHECK(!src.original_shape.empty(), "dequantize: original shape is missing");
    const i64 n = src.data.numel();
    GAI_CHECK(numel_of(src.original_shape) == n,
              "dequantize: shape does not match quantized element count");
    const Device destination = src.data.device();
    Tensor data = host_copy(src.data);
    Tensor scales = host_copy(src.scales);
    Tensor zero_points;
    if (src.zero_points.defined()) zero_points = host_copy(src.zero_points);
    Tensor out(src.original_shape, DType::F32, Device::CPU);
    float* dst = out.f32();

    const int channels = channel_count(src.original_shape, src.config.per_channel);
    GAI_CHECK(n % channels == 0, "dequantize: invalid channel layout");
    const i64 per_channel = n / channels;
    GAI_CHECK(scales.numel() == channels, "dequantize: scale count does not match channels");

    if (src.config.mode == QuantMode::FP8_E4M3 || src.config.mode == QuantMode::FP8_E5M2) {
        const uint8_t* q = data.ptr<uint8_t>();
        for (int c = 0; c < channels; ++c) {
            const float scale = scales.f32()[c];
            GAI_CHECK(std::isfinite(scale) && scale > 0.0f, "dequantize: invalid FP8 scale");
            for (i64 i = 0; i < per_channel; ++i)
                dst[static_cast<i64>(c) * per_channel + i] =
                    fp8_decode(q[static_cast<i64>(c) * per_channel + i], src.config.mode) / scale;
        }
    } else if (src.config.mode == QuantMode::INT8_SYMMETRIC) {
        const int8_t* q = data.ptr<int8_t>();
        for (int c = 0; c < channels; ++c) {
            const float scale = scales.f32()[c];
            GAI_CHECK(std::isfinite(scale) && scale > 0.0f, "dequantize: invalid INT8 scale");
            for (i64 i = 0; i < per_channel; ++i)
                dst[static_cast<i64>(c) * per_channel + i] =
                    static_cast<float>(q[static_cast<i64>(c) * per_channel + i]) / scale;
        }
    } else if (src.config.mode == QuantMode::INT8_ASYMMETRIC) {
        GAI_CHECK(channels == 1 && zero_points.defined() && zero_points.numel() == 1,
                  "dequantize: invalid asymmetric INT8 metadata");
        const int8_t* q = data.ptr<int8_t>();
        const float scale = scales.f32()[0];
        const float minimum_anchor = zero_points.f32()[0];
        GAI_CHECK(std::isfinite(scale) && scale > 0.0f &&
                  std::isfinite(minimum_anchor),
                  "dequantize: invalid asymmetric INT8 scale/minimum anchor");
        for (i64 i = 0; i < n; ++i) {
            const double value = static_cast<double>(minimum_anchor) +
                (static_cast<double>(q[i]) + 128.0) / static_cast<double>(scale);
            dst[i] = static_cast<float>(value);
        }
    } else {
        GAI_FAIL("dequantize: unsupported quantization mode");
    }

    return on_device(std::move(out), destination);
}

QuantizedTensor quantize_with_scales(const Tensor& src_fp32, const Tensor& scales,
                                     const QuantConfig& config) {
    validate_source(src_fp32);
    validate_config(config);
    GAI_CHECK(config.mode != QuantMode::INT8_ASYMMETRIC,
              "quantize_with_scales: asymmetric INT8 requires minimum-anchor metadata; use quantize()");
    GAI_CHECK(scales.defined() && scales.dtype() == DType::F32,
              "quantize_with_scales: scales must be a defined FP32 tensor");
    GAI_CHECK(config.mode != QuantMode::INT8_ASYMMETRIC,
              "quantize_with_scales: asymmetric INT8 requires min/max-derived zero point");

    const Device destination = src_fp32.device();
    Tensor host = host_copy(src_fp32);
    Tensor host_scales = host_copy(scales);
    const int channels = channel_count(host.shape(), config.per_channel);
    const i64 n = host.numel();
    GAI_CHECK(n % channels == 0, "quantize_with_scales: invalid channel layout");
    GAI_CHECK(host_scales.numel() == channels,
              "quantize_with_scales: scale count does not match channels");
    validate_finite(host.f32(), n, "quantization source");

    QuantizedTensor result;
    result.config = config;
    result.original_shape = host.shape();
    const bool fp8 = config.mode == QuantMode::FP8_E4M3 || config.mode == QuantMode::FP8_E5M2;
    result.data = Tensor({n}, fp8 ? DType::U8 : DType::I8, Device::CPU);
    result.scales = host_scales.clone();

    const i64 per_channel = n / channels;
    for (int c = 0; c < channels; ++c) {
        const float scale = host_scales.f32()[c];
        GAI_CHECK(std::isfinite(scale) && scale > 0.0f,
                  "quantize_with_scales: scales must be finite and positive");
        const i64 base = static_cast<i64>(c) * per_channel;
        if (fp8) {
            uint8_t* dst = result.data.ptr<uint8_t>();
            for (i64 i = 0; i < per_channel; ++i)
                dst[base + i] = fp8_encode(host.f32()[base + i] * scale,
                                           config.mode, config.stochastic_rounding);
        } else {
            int8_t* dst = result.data.ptr<int8_t>();
            for (i64 i = 0; i < per_channel; ++i) {
                const float q = host.f32()[base + i] * scale;
                const float rounded = config.stochastic_rounding ? stochastic_round(q) : std::round(q);
                dst[base + i] = static_cast<int8_t>(std::clamp(static_cast<int>(rounded), -127, 127));
            }
        }
    }

    result.data = on_device(std::move(result.data), destination);
    result.scales = on_device(std::move(result.scales), destination);
    return result;
}

void update_quantization_scales(const Tensor& src_fp32, Tensor& scales,
                                const QuantConfig& config) {
    validate_source(src_fp32);
    validate_config(config);
    GAI_CHECK(config.mode != QuantMode::INT8_ASYMMETRIC,
              "update_quantization_scales: asymmetric INT8 also requires a minimum anchor; use quantize()");
    GAI_CHECK(scales.defined() && scales.dtype() == DType::F32,
              "update_quantization_scales: scales must be a defined FP32 tensor");
    Tensor host = host_copy(src_fp32);
    Tensor host_scales = host_copy(scales);
    const int channels = channel_count(host.shape(), config.per_channel);
    const i64 n = host.numel();
    GAI_CHECK(n % channels == 0 && host_scales.numel() == channels,
              "update_quantization_scales: scales shape mismatch");
    validate_finite(host.f32(), n, "quantization source");

    const i64 per_channel = n / channels;
    for (int c = 0; c < channels; ++c) {
        const float max_abs = compute_max_abs(host.f32(),
                                              static_cast<i64>(c) * per_channel,
                                              per_channel);
        if (config.mode == QuantMode::INT8_ASYMMETRIC) {
            GAI_CHECK(channels == 1, "asymmetric INT8 is per-tensor only");
            const float minimum = *std::min_element(host.f32(), host.f32() + n);
            const float maximum = *std::max_element(host.f32(), host.f32() + n);
            host_scales.f32()[c] = maximum > minimum ? 255.0f / (maximum - minimum) : 1.0f;
        } else {
            host_scales.f32()[c] = max_abs > 0.0f
                ? quant_scale_max(config.mode) / max_abs : 1.0f;
        }
    }
    if (scales.device() == Device::CPU) scales.copy_from(host_scales);
    else scales.copy_from(host_scales.to(scales.device()));
}

Tensor fake_quantize_forward(const Tensor& x, const QuantConfig& config) {
    return dequantize(quantize(x, config));
}

Tensor fake_quantize_backward(const Tensor& grad_output, const Tensor& x,
                              const QuantConfig& config) {
    validate_source(grad_output);
    validate_source(x);
    GAI_CHECK(grad_output.shape() == x.shape(),
              "fake_quantize_backward: gradient and input shapes differ");
    validate_config(config);
    // Identity straight-through estimator. Quantization range clipping belongs
    // in the forward activation path, not on gradient values.
    return grad_output.clone();
}

FP8Tensor to_fp8_e4m3(const Tensor& src, bool per_channel, bool stochastic) {
    QuantConfig cfg;
    cfg.mode = QuantMode::FP8_E4M3;
    cfg.per_channel = per_channel;
    cfg.stochastic_rounding = stochastic;
    QuantizedTensor q = quantize(src, cfg);
    FP8Tensor out;
    out.data = q.data;
    out.scale = q.scales;
    out.original_shape = q.original_shape;
    out.per_channel = per_channel;
    return out;
}

Tensor from_fp8_e4m3(const FP8Tensor& src) {
    GAI_CHECK(!src.original_shape.empty(), "from_fp8_e4m3: original shape is missing");
    QuantizedTensor q;
    q.data = src.data;
    q.scales = src.scale;
    q.config.mode = QuantMode::FP8_E4M3;
    q.config.per_channel = src.per_channel;
    q.original_shape = src.original_shape;
    return dequantize(q);
}

FP8Tensor to_fp8_e5m2(const Tensor& src, bool per_channel) {
    QuantConfig cfg;
    cfg.mode = QuantMode::FP8_E5M2;
    cfg.per_channel = per_channel;
    QuantizedTensor q = quantize(src, cfg);
    FP8Tensor out;
    out.data = q.data;
    out.scale = q.scales;
    out.original_shape = q.original_shape;
    out.per_channel = per_channel;
    return out;
}

Tensor from_fp8_e5m2(const FP8Tensor& src) {
    GAI_CHECK(!src.original_shape.empty(), "from_fp8_e5m2: original shape is missing");
    QuantizedTensor q;
    q.data = src.data;
    q.scales = src.scale;
    q.config.mode = QuantMode::FP8_E5M2;
    q.config.per_channel = src.per_channel;
    q.original_shape = src.original_shape;
    return dequantize(q);
}

INT8Tensor to_int8_symmetric(const Tensor& src, bool per_channel) {
    QuantConfig cfg;
    cfg.mode = QuantMode::INT8_SYMMETRIC;
    cfg.per_channel = per_channel;
    QuantizedTensor q = quantize(src, cfg);
    INT8Tensor out;
    out.data = q.data;
    out.scale = q.scales;
    out.original_shape = q.original_shape;
    out.per_channel = per_channel;
    return out;
}

Tensor from_int8_symmetric(const INT8Tensor& src) {
    GAI_CHECK(!src.original_shape.empty(), "from_int8_symmetric: original shape is missing");
    QuantizedTensor q;
    q.data = src.data;
    q.scales = src.scale;
    q.config.mode = QuantMode::INT8_SYMMETRIC;
    q.config.per_channel = src.per_channel;
    q.original_shape = src.original_shape;
    return dequantize(q);
}

INT8Tensor to_int8_asymmetric(const Tensor& src) {
    QuantConfig cfg;
    cfg.mode = QuantMode::INT8_ASYMMETRIC;
    cfg.per_channel = false;
    QuantizedTensor q = quantize(src, cfg);
    INT8Tensor out;
    out.data = q.data;
    out.scale = q.scales;
    out.zero_point = q.zero_points;
    out.original_shape = q.original_shape;
    out.per_channel = false;
    return out;
}

Tensor from_int8_asymmetric(const INT8Tensor& src) {
    GAI_CHECK(!src.original_shape.empty(), "from_int8_asymmetric: original shape is missing");
    QuantizedTensor q;
    q.data = src.data;
    q.scales = src.scale;
    q.zero_points = src.zero_point;
    q.config.mode = QuantMode::INT8_ASYMMETRIC;
    q.config.per_channel = false;
    q.original_shape = src.original_shape;
    return dequantize(q);
}

INT4Tensor to_int4_symmetric(const Tensor& src, int group_size) {
    GAI_CHECK(src.defined() && src.dtype() == DType::F32 && src.numel() > 0,
              "to_int4_symmetric: source must be a non-empty FP32 tensor");
    GAI_CHECK(group_size > 0, "to_int4_symmetric: group_size must be positive");
    const Device destination = src.device();
    Tensor host = host_copy(src);
    validate_finite(host.f32(), host.numel(), "INT4 source");
    const i64 n = host.numel();
    const i64 groups = (n + group_size - 1) / group_size;

    INT4Tensor result;
    result.data = Tensor({(n + 1) / 2}, DType::U8, Device::CPU);
    result.data.zero_();
    result.scale = Tensor({groups}, DType::F32, Device::CPU);
    result.zero_point = Tensor({groups}, DType::U8, Device::CPU);
    result.zero_point.zero_();
    result.group_size = group_size;
    result.original_numel = n;
    result.original_shape = host.shape();

    uint8_t* packed = result.data.ptr<uint8_t>();
    const float* source = host.f32();
    for (i64 g = 0; g < groups; ++g) {
        const i64 begin = g * group_size;
        const i64 end = std::min<i64>(begin + group_size, n);
        float max_abs = 0.0f;
        for (i64 i = begin; i < end; ++i)
            max_abs = std::max(max_abs, std::fabs(source[i]));
        const float scale = max_abs > 0.0f ? max_abs / 7.0f : 1.0f;
        result.scale.f32()[g] = scale;

        for (i64 i = begin; i < end; ++i) {
            const int q = std::clamp(static_cast<int>(std::round(source[i] / scale)), -8, 7);
            const uint8_t nibble = static_cast<uint8_t>(q & 0x0F);
            const i64 byte_index = i / 2;
            if ((i & 1) == 0)
                packed[byte_index] = static_cast<uint8_t>((packed[byte_index] & 0xF0u) | nibble);
            else
                packed[byte_index] = static_cast<uint8_t>((packed[byte_index] & 0x0Fu) | (nibble << 4));
        }
    }

    result.data = on_device(std::move(result.data), destination);
    result.scale = on_device(std::move(result.scale), destination);
    result.zero_point = on_device(std::move(result.zero_point), destination);
    return result;
}

Tensor from_int4_symmetric(const INT4Tensor& src) {
    GAI_CHECK(src.data.defined() && src.scale.defined() &&
              src.group_size > 0 && src.original_numel > 0 &&
              !src.original_shape.empty(),
              "from_int4_symmetric: invalid or incomplete metadata");
    GAI_CHECK(numel_of(src.original_shape) == src.original_numel,
              "from_int4_symmetric: original shape/numel mismatch");
    const i64 groups = (src.original_numel + src.group_size - 1) / src.group_size;
    GAI_CHECK(src.scale.numel() == groups &&
              src.data.numel() == (src.original_numel + 1) / 2,
              "from_int4_symmetric: packed tensor size mismatch");

    const Device destination = src.data.device();
    Tensor packed = host_copy(src.data);
    Tensor scales = host_copy(src.scale);
    Tensor out(src.original_shape, DType::F32, Device::CPU);
    const uint8_t* q = packed.ptr<uint8_t>();
    float* dst = out.f32();

    for (i64 i = 0; i < src.original_numel; ++i) {
        const uint8_t byte = q[i / 2];
        int value = (i & 1) ? static_cast<int>((byte >> 4) & 0x0F)
                            : static_cast<int>(byte & 0x0F);
        if (value & 0x8) value -= 16;
        const i64 group = i / src.group_size;
        const float scale = scales.f32()[group];
        GAI_CHECK(std::isfinite(scale) && scale > 0.0f, "from_int4_symmetric: invalid scale");
        dst[i] = static_cast<float>(value) * scale;
    }
    return on_device(std::move(out), destination);
}

void quantized_linear_forward(const Tensor& x, const QuantizedTensor& w,
                              Tensor& y, const QuantConfig& config) {
    (void)config;
    GAI_CHECK(x.defined() && y.defined() && x.dtype() == DType::F32 &&
              y.dtype() == DType::F32 && x.ndim() == 2 && w.data.defined() &&
              w.original_shape.size() == 2 && y.ndim() == 2,
              "quantized_linear_forward: expected x/y matrices and a rank-2 quantized weight");
    const i64 M = x.shape()[0], K = x.shape()[1], N = w.original_shape[0];
    GAI_CHECK(w.original_shape[1] == K && y.shape()[0] == M && y.shape()[1] == N,
              "quantized_linear_forward: matrix shape mismatch");
    Tensor w_fp32 = dequantize(w);
    GAI_CHECK(w_fp32.device() == x.device() && y.device() == x.device(),
              "quantized_linear_forward: x, y and weight devices must match");
    ops::linear_forward(x.device(), x.f32(), w_fp32.f32(), y.f32(),
                        static_cast<int>(M), static_cast<int>(K), static_cast<int>(N));
}

void quantized_linear_backward(const Tensor& x, const QuantizedTensor& w,
                               const Tensor& dy, Tensor& dx, Tensor& dw,
                               const QuantConfig& config) {
    (void)config;
    GAI_CHECK(x.defined() && dy.defined() && dx.defined() && dw.defined() &&
              x.dtype() == DType::F32 && dy.dtype() == DType::F32 &&
              dx.dtype() == DType::F32 && dw.dtype() == DType::F32 &&
              x.ndim() == 2 && w.original_shape.size() == 2,
              "quantized_linear_backward: invalid tensor types/shapes");
    const i64 M = x.shape()[0], K = x.shape()[1], N = w.original_shape[0];
    const std::vector<i64> expected_dy_shape{M, N};
    const std::vector<i64> expected_dx_shape{M, K};
    const std::vector<i64> expected_dw_shape{N, K};
    GAI_CHECK(w.original_shape[1] == K && dy.shape() == expected_dy_shape &&
              dx.shape() == expected_dx_shape && dw.shape() == expected_dw_shape,
              "quantized_linear_backward: matrix shape mismatch");
    Tensor w_fp32 = dequantize(w);
    Tensor dw_fp32({N, K}, DType::F32, x.device());
    ops::linear_backward(x.device(), x.f32(), w_fp32.f32(), dy.f32(),
                         dx.f32(), dw_fp32.f32(),
                         static_cast<int>(M), static_cast<int>(K), static_cast<int>(N));
    dw.copy_from(dw_fp32);
}

LearnableQuantScale::LearnableQuantScale(const std::vector<int64_t>& scale_shape, Device dev)
    : scale_(scale_shape, DType::F32, Device::CPU) {
    float* s = scale_.f32();
    for (int64_t i = 0; i < scale_.numel(); ++i) s[i] = 1.0f;
    scale_ = scale_.to(dev);
}

void LearnableQuantScale::update_from_weights(const Tensor& weights,
                                               const QuantConfig& config) {
    update_quantization_scales(weights, scale_, config);
}

void LearnableQuantScale::clamp_scales(float min_scale, float max_scale) {
    GAI_CHECK(std::isfinite(min_scale) && std::isfinite(max_scale) &&
              min_scale > 0.0f && max_scale >= min_scale,
              "clamp_scales: invalid scale bounds");
    Tensor host = host_copy(scale_);
    float* s = host.f32();
    for (i64 i = 0; i < host.numel(); ++i)
        s[i] = std::clamp(s[i], min_scale, max_scale);
    if (scale_.device() == Device::CPU) scale_.copy_from(host);
    else scale_.copy_from(host.to(scale_.device()));
}

} // namespace quant
} // namespace
