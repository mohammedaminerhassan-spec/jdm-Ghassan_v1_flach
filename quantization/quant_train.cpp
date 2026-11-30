#include "quantization/quant_train.h"
#include "core/ops.h"
#include "core/device.h"
#include "cuda/cuda_utils.h"

#ifdef GAI_CUDA
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

namespace gai {
namespace quant {

// ==================== Helpers ====================

static float stochastic_round(float x) {
    float floor_x = std::floor(x);
    float frac = x - floor_x;
    static thread_local std::mt19937 rng(std::random_device{}());
    static thread_local std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    return floor_x + (dist(rng) < frac ? 1.0f : 0.0f);
}

static int8_t clamp_int8(int32_t x) {
    return static_cast<int8_t>(std::max(-128, std::min(127, x)));
}

[[maybe_unused]] static uint8_t clamp_uint8(int32_t x) {
    return static_cast<uint8_t>(std::max(0, std::min(255, x)));
}

// ==================== Quantization API ====================

QuantizedTensor quantize(const Tensor& src_fp32, const QuantConfig& config) {
    GAI_CHECK(src_fp32.dtype() == DType::F32, "Source must be FP32");
    
    QuantizedTensor result;
    result.config = config;
    result.original_shape = src_fp32.shape();
    
    const int64_t numel = src_fp32.numel();
    const float* src = src_fp32.f32();
    
    if (config.mode == QuantMode::FP8_E4M3 || config.mode == QuantMode::FP8_E5M2) {
        // FP8 quantization
        const int channels = config.per_channel ? src_fp32.shape().back() : 1;
        const int64_t per_channel = numel / channels;
        
        result.data = Tensor({numel}, DType::U8, src_fp32.device());
        result.scales = Tensor({channels}, DType::F32, src_fp32.device());
        result.zero_points = Tensor({channels}, DType::F32, src_fp32.device());
        
        uint8_t* dst = result.data.ptr<uint8_t>();
        float* scales = result.scales.f32();
        float* zero_points = result.zero_points.f32();
        
        for (int c = 0; c < channels; ++c) {
            float max_abs = 0.0f;
            for (int64_t i = 0; i < per_channel; ++i) {
                float val = src[c * per_channel + i];
                max_abs = std::max(max_abs, std::abs(val));
            }
            
            // FP8 E4M3 max = 240, E5M2 max = 57344
            float fp8_max = (config.mode == QuantMode::FP8_E4M3) ? 240.0f : 57344.0f;
            float scale = max_abs > 0 ? fp8_max / max_abs : 1.0f;
            scales[c] = scale;
            zero_points[c] = 0.0f;
            
            for (int64_t i = 0; i < per_channel; ++i) {
                float val = src[c * per_channel + i] * scale;
                if (config.stochastic_rounding) {
                    val = stochastic_round(val);
                } else {
                    val = std::round(val);
                }
                int32_t q = static_cast<int32_t>(val);
                if (config.mode == QuantMode::FP8_E4M3) {
                    q = std::max(-240, std::min(240, q));
                } else {
                    q = std::max(-57344, std::min(57344, q));
                }
                dst[c * per_channel + i] = static_cast<uint8_t>(q & 0xFF);
            }
        }
    } else if (config.mode == QuantMode::INT8_SYMMETRIC) {
        // INT8 symmetric per-channel
        const int channels = config.per_channel ? src_fp32.shape().back() : 1;
        const int64_t per_channel = numel / channels;
        
        result.data = Tensor({numel}, DType::I8, src_fp32.device());
        result.scales = Tensor({channels}, DType::F32, src_fp32.device());
        
        int8_t* dst = result.data.ptr<int8_t>();
        float* scales = result.scales.f32();
        
        for (int c = 0; c < channels; ++c) {
            float max_abs = 0.0f;
            for (int64_t i = 0; i < per_channel; ++i) {
                max_abs = std::max(max_abs, std::abs(src[c * per_channel + i]));
            }
            
            float scale = max_abs > 0 ? 127.0f / max_abs : 1.0f;
            scales[c] = scale;
            
            for (int64_t i = 0; i < per_channel; ++i) {
                float val = src[c * per_channel + i] * scale;
                int32_t q = static_cast<int32_t>(config.stochastic_rounding ? stochastic_round(val) : std::round(val));
                dst[c * per_channel + i] = clamp_int8(q);
            }
        }
    } else if (config.mode == QuantMode::INT8_ASYMMETRIC) {
        // INT8 asymmetric per-tensor (maps to full int8_t range [-128, 127])
        float min_val = src[0], max_val = src[0];
        for (int64_t i = 1; i < numel; ++i) {
            min_val = std::min(min_val, src[i]);
            max_val = std::max(max_val, src[i]);
        }
        
        float scale = (max_val - min_val) / 255.0f;
        float zero_point = -min_val / scale - 128.0f;  // Maps min_val -> -128
        
        result.data = Tensor({numel}, DType::I8, src_fp32.device());
        result.scales = Tensor({1}, DType::F32, src_fp32.device());
        result.zero_points = Tensor({1}, DType::F32, src_fp32.device());
        
        int8_t* dst = result.data.ptr<int8_t>();
        result.scales.f32()[0] = scale;
        result.zero_points.f32()[0] = zero_point;
        
        for (int64_t i = 0; i < numel; ++i) {
            float val = src[i] * scale + zero_point;
            int32_t q = static_cast<int32_t>(config.stochastic_rounding ? stochastic_round(val) : std::round(val));
            dst[i] = clamp_int8(q);
        }
    }
    
    return result;
}

Tensor dequantize(const QuantizedTensor& src) {
    Tensor dst(src.original_shape, DType::F32, src.data.device());
    float* out = dst.f32();
    
    const int64_t numel = src.numel();
    
    if (src.config.mode == QuantMode::FP8_E4M3 || src.config.mode == QuantMode::FP8_E5M2) {
        const int channels = src.config.per_channel ? src.original_shape.back() : 1;
        const int64_t per_channel = numel / channels;
        
        const uint8_t* data = src.data.ptr<uint8_t>();
        const float* scales = src.scales.f32();
        
        for (int c = 0; c < channels; ++c) {
            float scale = scales[c];  // Dequantize: x = q / scale
            for (int64_t i = 0; i < per_channel; ++i) {
                int8_t q = static_cast<int8_t>(data[c * per_channel + i]);
                out[c * per_channel + i] = static_cast<float>(q) / scale;
            }
        }
    } else if (src.config.mode == QuantMode::INT8_SYMMETRIC) {
        const int channels = src.config.per_channel ? src.original_shape.back() : 1;
        const int64_t per_channel = numel / channels;
        
        const int8_t* data = src.data.ptr<int8_t>();
        const float* scales = src.scales.f32();
        
        for (int c = 0; c < channels; ++c) {
            float scale = scales[c];  // Dequantize: x = q / scale
            for (int64_t i = 0; i < per_channel; ++i) {
                out[c * per_channel + i] = static_cast<float>(data[c * per_channel + i]) / scale;
            }
        }
    } else if (src.config.mode == QuantMode::INT8_ASYMMETRIC) {
        const int64_t numel = src.numel();
        const int8_t* data = src.data.ptr<int8_t>();
        float scale = src.scales.f32()[0];  // Dequantize: x = (q - zp) / scale
        float zero_point = src.zero_points.f32()[0];
        
        for (int64_t i = 0; i < numel; ++i) {
            out[i] = (static_cast<float>(data[i]) - zero_point) / scale;
        }
    }
    
    return dst;
}

QuantizedTensor quantize_with_scales(const Tensor& src_fp32, const Tensor& scales,
                                     const QuantConfig& config) {
    // Use provided scales instead of computing them
    GAI_CHECK(scales.dtype() == DType::F32, "Scales must be FP32");
    
    QuantConfig cfg = config;
    cfg.per_channel = true; // Scales imply per-channel
    
    QuantizedTensor result;
    result.config = cfg;
    result.original_shape = src_fp32.shape();
    
    const int64_t numel = src_fp32.numel();
    const float* scale_ptr = scales.f32();
    
    if (config.mode == QuantMode::FP8_E4M3 || config.mode == QuantMode::FP8_E5M2) {
        const int channels = src_fp32.shape().back();
        const int64_t per_channel = numel / channels;
        
        result.data = Tensor({numel}, DType::U8, src_fp32.device());
        result.scales = scales.clone();
        
        uint8_t* dst = result.data.ptr<uint8_t>();
        const float* src = src_fp32.f32();
        
        for (int c = 0; c < channels; ++c) {
            float scale = scale_ptr[c];
            for (int64_t i = 0; i < per_channel; ++i) {
                float val = src[c * per_channel + i] * scale;
                int32_t q = static_cast<int32_t>(config.stochastic_rounding ? stochastic_round(val) : std::round(val));
                if (config.mode == QuantMode::FP8_E4M3) {
                    q = std::max(-128, std::min(127, q));
                } else {
                    q = std::max(-128, std::min(127, q));
                }
                dst[c * per_channel + i] = static_cast<uint8_t>(q & 0xFF);
            }
        }
    }
    
    return result;
}

void update_quantization_scales(const Tensor& src_fp32, Tensor& scales, const QuantConfig& config) {
    GAI_CHECK(scales.dtype() == DType::F32, "Scales must be FP32");
    
    const int64_t numel = src_fp32.numel();
    const float* src = src_fp32.f32();
    float* scale_ptr = scales.f32();
    
    if (config.per_channel) {
        const int channels = src_fp32.shape().back();
        const int64_t per_channel = numel / channels;
        
        for (int c = 0; c < channels; ++c) {
            float max_abs = 0.0f;
            for (int64_t i = 0; i < per_channel; ++i) {
                max_abs = std::max(max_abs, std::abs(src[c * per_channel + i]));
            }
            
            if (config.mode == QuantMode::FP8_E4M3) {
                scale_ptr[c] = max_abs > 0 ? 240.0f / max_abs : 1.0f;
            } else if (config.mode == QuantMode::FP8_E5M2) {
                scale_ptr[c] = max_abs > 0 ? 57344.0f / max_abs : 1.0f;
            } else {
                scale_ptr[c] = max_abs > 0 ? 127.0f / max_abs : 1.0f;
            }
        }
    } else {
        // Per-tensor
        float max_abs = 0.0f;
        for (int64_t i = 0; i < numel; ++i) {
            max_abs = std::max(max_abs, std::abs(src[i]));
        }
        
        if (config.mode == QuantMode::FP8_E4M3) {
            scale_ptr[0] = max_abs > 0 ? 240.0f / max_abs : 1.0f;
        } else if (config.mode == QuantMode::FP8_E5M2) {
            scale_ptr[0] = max_abs > 0 ? 57344.0f / max_abs : 1.0f;
        } else {
            scale_ptr[0] = max_abs > 0 ? 127.0f / max_abs : 1.0f;
        }
    }
}

// ==================== Fake-Quantize Forward/Backward ====================

Tensor fake_quantize_forward(const Tensor& x, const QuantConfig& config) {
    // Quantize -> Dequantize (simulates quantization noise)
    QuantizedTensor q = quantize(x, config);
    return dequantize(q);
}

Tensor fake_quantize_backward(const Tensor& grad_output, const Tensor& x,
                              const QuantConfig& config) {
    // STE: gradient passes through unchanged, but clipped to quantization range
    Tensor grad = grad_output.clone();
    
    // Clip gradient to prevent explosion from quantization noise
    float* g = grad.f32();
    int64_t n = grad.numel();
    
    // Clip to range that would not overflow quantization
    float clip_val = 0.0f;
    if (config.mode == QuantMode::FP8_E4M3) clip_val = 240.0f;
    else if (config.mode == QuantMode::FP8_E5M2) clip_val = 57344.0f;
    else clip_val = 127.0f;
    
    // Also clip to FLT_MAX to prevent FP32 overflow in downstream ops
    const float max_fp32 = std::numeric_limits<float>::max();
    
    for (int64_t i = 0; i < n; ++i) {
        float val = g[i];
        val = std::max(-clip_val, std::min(clip_val, val));
        val = std::max(-max_fp32, std::min(max_fp32, val));
        g[i] = val;
    }
    
    return grad;
}

// ==================== FP8 Specific ====================

FP8Tensor to_fp8_e4m3(const Tensor& src, bool per_channel, bool stochastic) {
    QuantConfig cfg;
    cfg.mode = QuantMode::FP8_E4M3;
    cfg.per_channel = per_channel;
    cfg.stochastic_rounding = stochastic;
    
    QuantizedTensor q = quantize(src, cfg);
    
    FP8Tensor result;
    result.data = q.data;
    result.scale = q.scales;
    return result;
}

Tensor from_fp8_e4m3(const FP8Tensor& src) {
    QuantizedTensor q;
    q.data = src.data;
    q.scales = src.scale;
    q.config.mode = QuantMode::FP8_E4M3;
    q.config.per_channel = true;
    return dequantize(q);
}

FP8Tensor to_fp8_e5m2(const Tensor& src, bool per_channel) {
    QuantConfig cfg;
    cfg.mode = QuantMode::FP8_E5M2;
    cfg.per_channel = per_channel;
    
    QuantizedTensor q = quantize(src, cfg);
    
    FP8Tensor result;
    result.data = q.data;
    result.scale = q.scales;
    return result;
}

Tensor from_fp8_e5m2(const FP8Tensor& src) {
    QuantizedTensor q;
    q.data = src.data;
    q.scales = src.scale;
    q.config.mode = QuantMode::FP8_E5M2;
    q.config.per_channel = true;
    return dequantize(q);
}

// ==================== INT8 Specific ====================

INT8Tensor to_int8_symmetric(const Tensor& src, bool per_channel) {
    QuantConfig cfg;
    cfg.mode = QuantMode::INT8_SYMMETRIC;
    cfg.per_channel = per_channel;
    
    QuantizedTensor q = quantize(src, cfg);
    
    INT8Tensor result;
    result.data = q.data;
    result.scale = q.scales;
    return result;
}

Tensor from_int8_symmetric(const INT8Tensor& src) {
    QuantizedTensor q;
    q.data = src.data;
    q.scales = src.scale;
    q.config.mode = QuantMode::INT8_SYMMETRIC;
    q.config.per_channel = true;
    return dequantize(q);
}

INT8Tensor to_int8_asymmetric(const Tensor& src) {
    QuantConfig cfg;
    cfg.mode = QuantMode::INT8_ASYMMETRIC;
    cfg.per_channel = false;
    
    QuantizedTensor q = quantize(src, cfg);
    
    INT8Tensor result;
    result.data = q.data;
    result.scale = q.scales;
    result.zero_point = q.zero_points;
    return result;
}

Tensor from_int8_asymmetric(const INT8Tensor& src) {
    QuantizedTensor q;
    q.data = src.data;
    q.scales = src.scale;
    q.zero_points = src.zero_point;
    q.config.mode = QuantMode::INT8_ASYMMETRIC;
    q.config.per_channel = false;
    return dequantize(q);
}

// ==================== INT4 Specific ====================

INT4Tensor to_int4_symmetric(const Tensor& src, int group_size) {
    const int64_t numel = src.numel();
    
    int num_groups = (numel + group_size - 1) / group_size;
    
    INT4Tensor result;
    result.data = Tensor({(numel + 1) / 2}, DType::U8, src.device());
    result.scale = Tensor({num_groups}, DType::F32, src.device());
    result.zero_point = Tensor({num_groups}, DType::U8, src.device());
    result.group_size = group_size;
    
    uint8_t* packed = result.data.ptr<uint8_t>();
    float* scales = result.scale.f32();
    uint8_t* zero_points = result.zero_point.ptr<uint8_t>();
    
    for (int g = 0; g < num_groups; ++g) {
        int start = g * group_size;
        int end = std::min(start + group_size, static_cast<int>(numel));
        int group_len = end - start;
        
        float min_val = src.f32()[start];
        float max_val = src.f32()[start];
        for (int i = start + 1; i < end; ++i) {
            min_val = std::min(min_val, src.f32()[i]);
            max_val = std::max(max_val, src.f32()[i]);
        }
        
        float scale = (max_val - min_val) / 15.0f;
        float zero_point = -min_val / scale;
        
        scales[g] = scale;
        zero_points[g] = static_cast<uint8_t>(std::round(zero_point));
        
        for (int i = 0; i < group_len; i += 2) {
            int idx = start + i;
            int8_t q1 = static_cast<int8_t>(std::round((src.f32()[idx] - min_val) / scale));
            int8_t q2 = (i + 1 < group_len) ? static_cast<int8_t>(std::round((src.f32()[idx + 1] - min_val) / scale)) : 0;
            
            q1 = std::max(int8_t(-8), std::min(int8_t(7), q1));
            q2 = std::max(int8_t(-8), std::min(int8_t(7), q2));
            
            packed[g * (group_size / 2) + i / 2] = static_cast<uint8_t>((q1 & 0xF) | ((q2 & 0xF) << 4));
        }
    }
    
    return result;
}

Tensor from_int4_symmetric(const INT4Tensor& src) {
    int num_groups = src.scale.numel();
    int group_size = src.group_size;
    int numel = num_groups * group_size;
    
    Tensor dst({numel}, DType::F32, src.data.device());
    float* out = dst.f32();
    
    const uint8_t* packed = src.data.ptr<uint8_t>();
    const float* scales = src.scale.f32();
    const uint8_t* zero_points = src.zero_point.ptr<uint8_t>();
    
    for (int g = 0; g < num_groups; ++g) {
        float scale = scales[g];
        float zero_point = static_cast<float>(zero_points[g]);
        
        for (int i = 0; i < group_size; i += 2) {
            int idx = g * group_size + i;
            if (idx >= numel) break;
            
            uint8_t byte = packed[g * (group_size / 2) + i / 2];
            int8_t q1 = byte & 0xF;
            int8_t q2 = (byte >> 4) & 0xF;
            
            // Sign extend from 4 bits
            if (q1 & 0x8) q1 |= 0xF0;
            if (q2 & 0x8) q2 |= 0xF0;
            
            // Dequantize: x = (q - zero_point) * scale
            out[idx] = (static_cast<float>(q1) - zero_point) * scale;
            if (i + 1 < group_size && idx + 1 < numel) {
                out[idx + 1] = (static_cast<float>(q2) - zero_point) * scale;
            }
        }
    }
    
    return dst;
}

// ==================== Quantized Linear ====================

void quantized_linear_forward(const Tensor& x, const QuantizedTensor& w,
                              Tensor& y, const QuantConfig& config) {
    // Dequantize weight on-the-fly (or keep quantized and use INT8 GEMM)
    Tensor w_fp32 = dequantize(w);
    ops::linear_forward(x.device(), x.f32(), w_fp32.f32(), y.f32(),
                        x.shape()[0], x.shape()[1], w.data.shape()[0]);
}

void quantized_linear_backward(const Tensor& x, const QuantizedTensor& w,
                               const Tensor& dy, Tensor& dx, Tensor& dw,
                               const QuantConfig& config) {
    // Dequantize weight
    Tensor w_fp32 = dequantize(w);
    
    // dx = dy @ W
    ops::linear_backward(x.device(), x.f32(), w_fp32.f32(), dy.f32(),
                         dx.f32(), nullptr, x.shape()[0], x.shape()[1], w.data.shape()[0]);
    
    // dw = dy^T @ X (accumulate in FP32, then quantize)
    Tensor dw_fp32(dw.shape(), DType::F32, dw.device());
    ops::linear_backward(x.device(), x.f32(), w_fp32.f32(), dy.f32(),
                         nullptr, dw_fp32.f32(), x.shape()[0], x.shape()[1], w.data.shape()[0]);
    
    // Quantize dw back
    QuantizedTensor dw_q = quantize(dw_fp32, config);
    dw.copy_from(dw_q.data);
}

// ==================== LearnableQuantScale ====================

LearnableQuantScale::LearnableQuantScale(const std::vector<int64_t>& scale_shape, Device dev)
    : scale_(scale_shape, DType::F32, Device::CPU) {
    // Fill on CPU, then transfer to the requested device
    float* s = scale_.f32();
    for (int64_t i = 0; i < scale_.numel(); ++i) s[i] = 1.0f;
    if (dev != Device::CPU) {
        scale_ = scale_.to(dev);   // nodiscard: capture the result
    }
}

void LearnableQuantScale::update_from_weights(const Tensor& weights, const QuantConfig& config) {
    quant::update_quantization_scales(weights, scale_, config);
}

void LearnableQuantScale::clamp_scales(float min_scale, float max_scale) {
    float* s = scale_.f32();
    for (int64_t i = 0; i < scale_.numel(); ++i) {
        s[i] = std::max(min_scale, std::min(max_scale, s[i]));
    }
}

} // namespace quant
} // namespace gai