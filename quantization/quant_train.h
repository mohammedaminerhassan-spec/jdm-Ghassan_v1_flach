#pragma once

#include "core/common.h"
#include "core/tensor.h"
#include "cuda/cuda_utils.cuh"

#include <cstdint>
#include <vector>

namespace gai {
namespace quant {

// Quantization modes for training
enum class QuantMode : uint8_t {
    NONE = 0,
    FP8_E4M3 = 1,      // FP8 E4M3 (Hopper)
    FP8_E5M2 = 2,      // FP8 E5M2 (Hopper)
    INT8_SYMMETRIC = 3, // INT8 symmetric per-channel
    INT8_ASYMMETRIC = 4, // INT8 asymmetric per-tensor
    INT4_SYMMETRIC = 5,  // INT4 symmetric per-channel (for inference)
};

struct QuantConfig {
    QuantMode mode = QuantMode::FP8_E4M3;
    bool per_channel = true;        // Per-channel vs per-tensor scaling
    bool stochastic_rounding = true; // Stochastic rounding for FP8
    float clip_ratio = 1.0f;        // Clipping ratio for outliers
    int group_size = 128;           // Group size for grouped quantization (INT4)
};

struct QuantizedTensor {
    Tensor data;          // Quantized data (FP8/INT8/INT4)
    Tensor scales;        // Per-channel or per-group scales
    Tensor zero_points;   // Zero points (for asymmetric)
    QuantConfig config;
    std::vector<int64_t> original_shape;
    
    size_t numel() const { return data.numel(); }
    size_t nbytes() const { return data.nbytes() + scales.nbytes() + zero_points.nbytes(); }
    
    // Memory compression ratio vs FP32
    float compression_ratio() const {
        const float original_bytes = static_cast<float>(numel()) * 4.0f;
        return original_bytes / static_cast<float>(nbytes());
    }
};

// ==================== Quantization API ====================

// Quantize FP32 tensor to target quantization mode
QuantizedTensor quantize(const Tensor& src_fp32, const QuantConfig& config);

// Dequantize back to FP32 (for STE backward)
Tensor dequantize(const QuantizedTensor& src);

// Quantize with custom scales (for training with learned scales)
QuantizedTensor quantize_with_scales(const Tensor& src_fp32, const Tensor& scales,
                                     const QuantConfig& config);

// Update scales based on current weight statistics (for dynamic quantization)
void update_quantization_scales(const Tensor& src_fp32, Tensor& scales,
                                const QuantConfig& config);

// ==================== Fake-Quantize Forward (for training) ====================

// Forward: quantize -> dequantize (straight-through estimator in backward)
// This simulates quantization noise during training
Tensor fake_quantize_forward(const Tensor& x, const QuantConfig& config);

// Backward: straight-through estimator (STE) with gradient clipping
Tensor fake_quantize_backward(const Tensor& grad_output, const Tensor& x,
                              const QuantConfig& config);

// ==================== FP8 Specific (Hopper) ====================

// FP8 E4M3 quantization (weights/activations)
struct FP8Tensor {
    Tensor data;        // uint8_t (E4M3)
    Tensor scale;       // float32 per-channel
    int8_t scale_shift = 0; // For E4M3 dynamic range
};

FP8Tensor to_fp8_e4m3(const Tensor& src, bool per_channel, bool stochastic);
Tensor from_fp8_e4m3(const FP8Tensor& src);

FP8Tensor to_fp8_e5m2(const Tensor& src, bool per_channel);
Tensor from_fp8_e5m2(const FP8Tensor& src);

// ==================== INT8 Specific ====================

struct INT8Tensor {
    Tensor data;        // int8_t
    Tensor scale;       // float32 per-channel
    Tensor zero_point;  // int32 per-channel (optional)
};

INT8Tensor to_int8_symmetric(const Tensor& src, bool per_channel);
Tensor from_int8_symmetric(const INT8Tensor& src);

INT8Tensor to_int8_asymmetric(const Tensor& src);
Tensor from_int8_asymmetric(const INT8Tensor& src);

// ==================== INT4 Specific (Inference) ====================

struct INT4Tensor {
    Tensor data;        // uint8_t (packed 2x INT4)
    Tensor scale;       // float32 per-group
    Tensor zero_point;  // uint8_t per-group (optional)
    int group_size = 128;
};

INT4Tensor to_int4_symmetric(const Tensor& src, int group_size);
Tensor from_int4_symmetric(const INT4Tensor& src);

// ==================== Quantized Linear (for training) ====================

// Forward: x @ W_q^T with fake quantization
void quantized_linear_forward(const Tensor& x, const QuantizedTensor& w,
                              Tensor& y, const QuantConfig& config);

// Backward with STE
void quantized_linear_backward(const Tensor& x, const QuantizedTensor& w,
                               const Tensor& dy, Tensor& dx, Tensor& dw,
                               const QuantConfig& config);

// ==================== Learned Scale Quantization ====================

// For Quantization-Aware Training (QAT): scales are learnable parameters
class LearnableQuantScale {
public:
    explicit LearnableQuantScale(const std::vector<int64_t>& scale_shape, Device dev);
    
    Tensor& scale() { return scale_; }
    const Tensor& scale() const { return scale_; }
    
    // Update scales based on weight statistics
    void update_from_weights(const Tensor& weights, const QuantConfig& config);
    
    // Clamp scales to valid range
    void clamp_scales(float min_scale = 1e-8f, float max_scale = 1000.0f);

private:
    Tensor scale_;
};

} // namespace quant
} // namespace gai