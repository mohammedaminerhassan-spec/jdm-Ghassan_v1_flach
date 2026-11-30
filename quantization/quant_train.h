#pragma once

#include "core/common.h"
#include "core/tensor.h"
#include "cuda/cuda_utils.cuh"

#include <cstdint>
#include <vector>

namespace gai {
namespace quant {

enum class QuantMode : uint8_t {
    NONE = 0,
    FP8_E4M3 = 1,
    FP8_E5M2 = 2,
    INT8_SYMMETRIC = 3,
    INT8_ASYMMETRIC = 4,
    INT4_SYMMETRIC = 5,
};

struct QuantConfig {
    QuantMode mode = QuantMode::FP8_E4M3;
    bool per_channel = true;
    bool stochastic_rounding = true;
    float clip_ratio = 1.0f;
    int group_size = 128;
};

struct QuantizedTensor {
    Tensor data;
    Tensor scales;
    Tensor zero_points; // INT8_ASYMMETRIC: FP32 minimum anchor (code -128)
    QuantConfig config;
    std::vector<int64_t> original_shape;

    size_t numel() const { return data.numel(); }
    size_t nbytes() const { return data.nbytes() + scales.nbytes() + zero_points.nbytes(); }
    float compression_ratio() const {
        const float bytes = static_cast<float>(nbytes());
        return bytes > 0.0f ? static_cast<float>(numel()) * 4.0f / bytes : 0.0f;
    }
};

QuantizedTensor quantize(const Tensor& src_fp32, const QuantConfig& config);
Tensor dequantize(const QuantizedTensor& src);
QuantizedTensor quantize_with_scales(const Tensor& src_fp32, const Tensor& scales,
                                     const QuantConfig& config);
void update_quantization_scales(const Tensor& src_fp32, Tensor& scales,
                                const QuantConfig& config);

Tensor fake_quantize_forward(const Tensor& x, const QuantConfig& config);
Tensor fake_quantize_backward(const Tensor& grad_output, const Tensor& x,
                              const QuantConfig& config);

struct FP8Tensor {
    Tensor data;
    Tensor scale;
    int8_t scale_shift = 0;
    std::vector<int64_t> original_shape;
    bool per_channel = true;
};

FP8Tensor to_fp8_e4m3(const Tensor& src, bool per_channel, bool stochastic);
Tensor from_fp8_e4m3(const FP8Tensor& src);
FP8Tensor to_fp8_e5m2(const Tensor& src, bool per_channel);
Tensor from_fp8_e5m2(const FP8Tensor& src);

struct INT8Tensor {
    Tensor data;
    Tensor scale;
    Tensor zero_point; // asymmetric: FP32 minimum anchor represented by code -128
    std::vector<int64_t> original_shape;
    bool per_channel = true;
};

INT8Tensor to_int8_symmetric(const Tensor& src, bool per_channel);
Tensor from_int8_symmetric(const INT8Tensor& src);
INT8Tensor to_int8_asymmetric(const Tensor& src);
Tensor from_int8_asymmetric(const INT8Tensor& src);

struct INT4Tensor {
    Tensor data;
    Tensor scale;
    Tensor zero_point;
    int group_size = 128;
    int64_t original_numel = 0;
    std::vector<int64_t> original_shape;
};

INT4Tensor to_int4_symmetric(const Tensor& src, int group_size);
Tensor from_int4_symmetric(const INT4Tensor& src);

void quantized_linear_forward(const Tensor& x, const QuantizedTensor& w,
                              Tensor& y, const QuantConfig& config);
void quantized_linear_backward(const Tensor& x, const QuantizedTensor& w,
                               const Tensor& dy, Tensor& dx, Tensor& dw,
                               const QuantConfig& config);

class LearnableQuantScale {
public:
    explicit LearnableQuantScale(const std::vector<int64_t>& scale_shape, Device dev);
    Tensor& scale() { return scale_; }
    const Tensor& scale() const { return scale_; }
    void update_from_weights(const Tensor& weights, const QuantConfig& config);
    void clamp_scales(float min_scale = 1e-8f, float max_scale = 1000.0f);
private:
    Tensor scale_;
};

} // namespace quant
} // namespace gai
