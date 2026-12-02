#include "core/tensor.h"
#include "core/ops.h"
#include "format/gguf_codec.h"
#include "quantization/quantize.h"
#include "quantization/quant_train.h"
#include "native_vision/image_video_loader.h"
#include "inference/sampler.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <vector>
#include <filesystem>
#include <fstream>
#include <limits>

namespace {
void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "cpu_core_test: %s\n", message);
        std::abort();
    }
}

double rmse(const float* a, const float* b, gai::i64 n) {
    long double sum = 0.0L;
    for (gai::i64 i = 0; i < n; ++i) {
        const long double d = static_cast<long double>(a[i]) -
                              static_cast<long double>(b[i]);
        sum += d * d;
    }
    return n > 0 ? std::sqrt(static_cast<double>(sum / n)) : 0.0;
}
}

int main() {
    using namespace gai;

    // Multi-tensor AdamW must match the established scalar update exactly on CPU.
    float mw1[7] = {0.1f, -0.2f, 0.3f, -0.4f, 0.5f, -0.6f, 0.7f};
    float mg1[7] = {0.2f, 0.1f, -0.3f, 0.4f, -0.5f, 0.6f, -0.7f};
    float mm1[7] = {}, mv1[7] = {};
    float mw2[5] = {-0.9f, 0.8f, -0.7f, 0.6f, -0.5f};
    float mg2[5] = {0.05f, -0.04f, 0.03f, -0.02f, 0.01f};
    float mm2[5] = {}, mv2[5] = {};
    float rw1[7], rg1[7], rm1[7] = {}, rv1[7] = {};
    float rw2[5], rg2[5], rm2[5] = {}, rv2[5] = {};
    std::copy(std::begin(mw1), std::end(mw1), std::begin(rw1));
    std::copy(std::begin(mg1), std::end(mg1), std::begin(rg1));
    std::copy(std::begin(mw2), std::end(mw2), std::begin(rw2));
    std::copy(std::begin(mg2), std::end(mg2), std::begin(rg2));
    std::vector<ops::AdamWParamView> adamw_views{
        {mw1, mg1, mm1, mv1, 7, 0.0f},
        {mw2, mg2, mm2, mv2, 5, 0.025f}
    };
    ops::adamw_step_multi(Device::CPU, adamw_views,
                          2.5e-4f, 0.9f, 0.95f, 1e-8f,
                          0.1f, 0.05f, 0.75f);
    ops::adamw_step(Device::CPU, rw1, rg1, rm1, rv1, 7,
                    2.5e-4f, 0.9f, 0.95f, 1e-8f, 0.0f,
                    0.1f, 0.05f, 0.75f);
    ops::adamw_step(Device::CPU, rw2, rg2, rm2, rv2, 5,
                    2.5e-4f, 0.9f, 0.95f, 1e-8f, 0.025f,
                    0.1f, 0.05f, 0.75f);
    for (int i = 0; i < 7; ++i) {
        require(std::fabs(mw1[i] - rw1[i]) < 1e-7f &&
                std::fabs(mm1[i] - rm1[i]) < 1e-7f &&
                std::fabs(mv1[i] - rv1[i]) < 1e-7f,
                "multi-tensor AdamW disagrees with scalar update for tensor 1");
    }
    for (int i = 0; i < 5; ++i) {
        require(std::fabs(mw2[i] - rw2[i]) < 1e-7f &&
                std::fabs(mm2[i] - rm2[i]) < 1e-7f &&
                std::fabs(mv2[i] - rv2[i]) < 1e-7f,
                "multi-tensor AdamW disagrees with scalar update for tensor 2");
    }

    // Candidate sampling must preserve the CPU path's NaN/+infinity rules.
    {
        SamplingConfig sampling;
        sampling.temperature = 0.0f;
        sampling.top_k = 0;
        sampling.top_p = 1.0f;
        sampling.min_p = 0.0f;
        sampling.seed = 123;
        Sampler candidate_sampler(sampling);
        const float inf_values[] = {
            std::numeric_limits<float>::infinity(), 1.0f,
            std::numeric_limits<float>::infinity()
        };
        const i32 inf_ids[] = {3, 4, 7};
        const i32 chosen_inf =
            candidate_sampler.sample_candidates(inf_values, inf_ids, 3);
        require(chosen_inf == 3 || chosen_inf == 7,
                "candidate sampler did not choose among all positive infinities");

        const float nan_values[] = {
            std::numeric_limits<float>::quiet_NaN(), 2.0f, 1.0f
        };
        const i32 finite_ids[] = {5, 6, 8};
        require(candidate_sampler.sample_candidates(nan_values, finite_ids, 3) == 6,
                "candidate sampler did not ignore NaN logits");
        const float invalid_values[] = {
            -std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN()
        };
        const i32 invalid_fallback_ids[] = {9, 10};
        require(candidate_sampler.sample_candidates(invalid_values,
                                                     invalid_fallback_ids, 2) == 9,
                "candidate sampler did not handle an all-nonfinite set");

        SamplingConfig penalty_sampling;
        penalty_sampling.temperature = 0.0f;
        penalty_sampling.greedy = true;
        penalty_sampling.top_k = 0;
        penalty_sampling.repetition_penalty = 2.0f;
        penalty_sampling.repetition_window = 0;
        Sampler penalty_sampler(penalty_sampling);
        float raw_logits[] = {10.0f, 4.0f};
        const std::vector<i32> penalty_history{0};
        require(penalty_sampler.sample(raw_logits, 2, penalty_history) == 0,
                "normal sampler did not apply repetition penalty exactly once");
        float gpu_penalized_logits[] = {5.0f, 4.0f};
        require(penalty_sampler.sample_preprocessed(gpu_penalized_logits, 2) == 0,
                "preprocessed sampler changed a GPU-applied repetition penalty");

        SamplingConfig ngram_sampling;
        ngram_sampling.temperature = 0.0f;
        ngram_sampling.greedy = true;
        ngram_sampling.no_repeat_ngram = 2;
        Sampler ngram_sampler(ngram_sampling);
        float positive_infinity_logits[] = {
            0.0f, 0.0f, std::numeric_limits<float>::infinity()
        };
        const std::vector<i32> ngram_history{1, 2, 1};
        require(ngram_sampler.sample(positive_infinity_logits, 3, ngram_history) == 2,
                "sampler changed positive-infinity handling order relative to no-repeat-ngram");
    }

    // FP16 B staging in the CPU GEMM fallback must preserve row-major GEMM
    // semantics, and K==0 must clear C exactly like the CUDA implementation.
    {
        const float a[] = {1.0f, 2.0f, 3.0f,
                           4.0f, 5.0f, 6.0f};
        const float b_f32[] = {7.0f, 8.0f,
                               9.0f, 10.0f,
                               11.0f, 12.0f};
        u16 b_f16[6]{};
        ops::convert_f32_to_f16(Device::CPU, b_f32, b_f16, 6);
        float c_out[4] = {};
        ops::gemm_nn_half(Device::CPU, a, b_f16, c_out, 2, 2, 3);
        const float expected[] = {58.0f, 64.0f, 139.0f, 154.0f};
        for (int i = 0; i < 4; ++i)
            require(std::fabs(c_out[i] - expected[i]) < 1e-4f,
                    "FP16 CPU GEMM fallback differs from row-major reference");

        std::fill(std::begin(c_out), std::end(c_out), 123.0f);
        ops::gemm_nn_half(Device::CPU, nullptr, nullptr, c_out, 2, 2, 0);
        for (float value : c_out)
            require(value == 0.0f, "FP16 CPU GEMM K==0 must zero the output");
    }

    float muon_x[19], muon_y[19], muon_reference[19];
    for (int i = 0; i < 19; ++i) {
        muon_x[i] = std::sin(static_cast<float>(i) * 0.31f);
        muon_y[i] = std::cos(static_cast<float>(i) * 0.17f);
        muon_reference[i] = 1.5f * muon_x[i] - 0.5f * muon_y[i];
    }
    ops::muon_ns_update(Device::CPU, muon_x, muon_y, 1.5f, -0.5f, 19);
    for (int i = 0; i < 19; ++i)
        require(std::fabs(muon_x[i] - muon_reference[i]) < 1e-7f,
                "fused Muon Newton-Schulz update differs from reference");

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

    // INT8 asymmetric must preserve one-sided ranges and constant tensors.
    auto check_asymmetric_round_trip = [&](const std::vector<float>& values,
                                           const char* message) {
        Tensor input({static_cast<i64>(values.size())}, DType::F32, Device::CPU);
        for (i64 i = 0; i < input.numel(); ++i)
            input.f32()[i] = values[static_cast<size_t>(i)];
        quant::QuantizedTensor packed = quant::quantize(input, asym_cfg);
        Tensor restored = quant::dequantize(packed);
        require(restored.defined() && restored.numel() == input.numel(), message);
        const auto bounds = std::minmax_element(values.begin(), values.end());
        const float range = *bounds.second - *bounds.first;
        const float tolerance = range > 0.0f
            ? (range * (0.51f / 255.0f) + 1e-6f) : 1e-5f;
        for (i64 i = 0; i < input.numel(); ++i) {
            const float expected = input.f32()[i];
            const float actual = restored.f32()[i];
            require(std::isfinite(actual) && std::fabs(actual - expected) <= tolerance,
                    message);
        }
    };
    check_asymmetric_round_trip({10.0f, 20.0f, 30.0f, 40.0f},
                                "INT8 asymmetric positive-only range failed");
    check_asymmetric_round_trip({-40.0f, -30.0f, -20.0f, -10.0f},
                                "INT8 asymmetric negative-only range failed");
    check_asymmetric_round_trip({1000.0f, 1000.0f, 1000.0f},
                                "INT8 asymmetric positive constant failed");
    check_asymmetric_round_trip({-1000.0f, -1000.0f, -1000.0f},
                                "INT8 asymmetric negative constant failed");
    check_asymmetric_round_trip({1000000.0f, 1000000.125f, 1000000.25f,
                                 1000000.375f, 1000000.5f},
                                "INT8 asymmetric large positive anchor lost precision");
    check_asymmetric_round_trip({-1000000.5f, -1000000.375f, -1000000.25f,
                                 -1000000.125f, -1000000.0f},
                                "INT8 asymmetric large negative anchor lost precision");
    check_asymmetric_round_trip({0.0f, 0.0f, 0.0f},
                                "INT8 asymmetric zero constant failed");

    // Recompute attention backward retains no T×T probability scratch.
    // Verify packed/windowed dQ, dK and dV against finite differences.
    {
        constexpr int B = 1, T = 4, H = 2, KV = 1, HD = 2;
        constexpr float scale = 0.7f, eps = 2e-3f;
        const i32 segments[B * T] = {0, 0, 1, 1};
        Tensor q({B * T * H * HD}, DType::F32, Device::CPU);
        Tensor k({B * T * KV * HD}, DType::F32, Device::CPU);
        Tensor v({B * T * KV * HD}, DType::F32, Device::CPU);
        Tensor dout({B * T * H * HD}, DType::F32, Device::CPU);
        Tensor out({B * T * H * HD}, DType::F32, Device::CPU);
        Tensor dq({B * T * H * HD}, DType::F32, Device::CPU);
        Tensor dk({B * T * KV * HD}, DType::F32, Device::CPU);
        Tensor dv({B * T * KV * HD}, DType::F32, Device::CPU);
        for (i64 i = 0; i < q.numel(); ++i) {
            q.f32()[i] = 0.2f * std::sin(static_cast<float>(i) * 0.31f);
            dout.f32()[i] = 0.3f * std::cos(static_cast<float>(i) * 0.23f);
        }
        for (i64 i = 0; i < k.numel(); ++i) {
            k.f32()[i] = 0.25f * std::cos(static_cast<float>(i) * 0.19f);
            v.f32()[i] = 0.4f * std::sin(static_cast<float>(i) * 0.27f);
        }
        auto objective = [&]() {
            Tensor y({B * T * H * HD}, DType::F32, Device::CPU);
            ops::attention_forward_ex(Device::CPU, q.f32(), k.f32(), v.f32(),
                                      y.f32(), nullptr, B, T, H, KV, HD, scale, 2,
                                      segments);
            long double sum = 0.0L;
            for (i64 i = 0; i < y.numel(); ++i)
                sum += static_cast<long double>(y.f32()[i]) * dout.f32()[i];
            return static_cast<double>(sum);
        };
        ops::attention_forward_ex(Device::CPU, q.f32(), k.f32(), v.f32(),
                                  out.f32(), nullptr, B, T, H, KV, HD,
                                  scale, 2, segments);
        Tensor reference_out({B * T * H * HD}, DType::F32, Device::CPU);
        Tensor reference_probs({B * H * T * T}, DType::F32, Device::CPU);
        ops::attention_forward_ex(Device::CPU, q.f32(), k.f32(), v.f32(),
                                  reference_out.f32(), reference_probs.f32(),
                                  B, T, H, KV, HD, scale, 2, segments);
        require(rmse(out.f32(), reference_out.f32(), out.numel()) < 1e-6,
                "CPU online-softmax output differs from materialized attention reference");
        dq.zero_(); dk.zero_(); dv.zero_();
        ops::attention_backward_ex(Device::CPU, q.f32(), k.f32(), v.f32(),
                                   out.f32(), dout.f32(), dq.f32(), dk.f32(), dv.f32(),
                                   B, T, H, KV, HD, scale, 2, segments);
        auto check_finite_difference = [&](Tensor& parameter, Tensor& gradient,
                                           const char* message) {
            for (i64 i = 0; i < parameter.numel(); ++i) {
                const float saved = parameter.f32()[i];
                parameter.f32()[i] = saved + eps;
                const double plus = objective();
                parameter.f32()[i] = saved - eps;
                const double minus = objective();
                parameter.f32()[i] = saved;
                const double numeric = (plus - minus) / (2.0 * eps);
                const double analytic = gradient.f32()[i];
                const double tolerance = 2e-3 + 2e-2 * std::fabs(numeric);
                require(std::isfinite(analytic) &&
                        std::fabs(analytic - numeric) <= tolerance, message);
            }
        };
        check_finite_difference(q, dq, "attention dq finite-difference mismatch");
        check_finite_difference(k, dk, "attention dk finite-difference mismatch");
        check_finite_difference(v, dv, "attention dv finite-difference mismatch");
    }

    // P5/P6 are binary Netpbm formats; cover grayscale, RGB and 16-bit samples.
    const std::filesystem::path ppm_dir =
        std::filesystem::temp_directory_path() / "ghassan_ppm_regression";
    std::error_code fs_ec;
    std::filesystem::create_directories(ppm_dir, fs_ec);
    require(!fs_ec, "could not create PPM test directory");

    const auto p6_path = ppm_dir / "rgb8.ppm";
    {
        std::ofstream out(p6_path, std::ios::binary | std::ios::trunc);
        const unsigned char bytes[] = {'P','6','\n','1',' ','1','\n','2','5','5','\n',255,0,0};
        out.write(reinterpret_cast<const char*>(bytes), sizeof(bytes));
        require(out.good(), "could not write P6 RGB test image");
    }
    float rgb[3] = {-1.0f, -1.0f, -1.0f};
    require(load_ppm_raw(p6_path.string(), rgb, 3, 1, 1),
            "P6 RGB image failed to decode");
    require(std::fabs(rgb[0] - 1.0f) < 1e-6f &&
            std::fabs(rgb[1]) < 1e-6f && std::fabs(rgb[2]) < 1e-6f,
            "P6 RGB planar channel conversion is wrong");
    float gray_from_rgb = 0.0f;
    require(load_ppm_raw(p6_path.string(), &gray_from_rgb, 1, 1, 1),
            "P6 to grayscale conversion failed");
    require(std::fabs(gray_from_rgb - 0.299f) < 1e-4f,
            "P6 luminance conversion is wrong");

    const auto p5_path = ppm_dir / "gray8.pgm";
    {
        std::ofstream out(p5_path, std::ios::binary | std::ios::trunc);
        const unsigned char bytes[] = {'P','5','\n','1',' ','1','\n','2','5','5','\n',128};
        out.write(reinterpret_cast<const char*>(bytes), sizeof(bytes));
        require(out.good(), "could not write P5 grayscale test image");
    }
    float replicated[3] = {};
    require(load_ppm_raw(p5_path.string(), replicated, 3, 1, 1),
            "P5 grayscale image failed to decode");
    require(std::fabs(replicated[0] - 128.0f / 255.0f) < 1e-6f &&
            std::fabs(replicated[1] - replicated[0]) < 1e-6f &&
            std::fabs(replicated[2] - replicated[0]) < 1e-6f,
            "P5 grayscale replication into RGB is wrong");

    const auto p6_16_path = ppm_dir / "rgb16.ppm";
    {
        std::ofstream out(p6_16_path, std::ios::binary | std::ios::trunc);
        const unsigned char bytes[] = {
            'P','6','\n','1',' ','1','\n','1','0','2','3','\n',
            0x03,0xFF, 0x02,0x00, 0x00,0x01
        };
        out.write(reinterpret_cast<const char*>(bytes), sizeof(bytes));
        require(out.good(), "could not write P6 16-bit test image");
    }
    float rgb16[3] = {};
    require(load_ppm_raw(p6_16_path.string(), rgb16, 3, 1, 1),
            "P6 16-bit RGB image failed to decode");
    require(std::fabs(rgb16[0] - 1.0f) < 1e-6f &&
            std::fabs(rgb16[1] - 512.0f / 1023.0f) < 1e-6f &&
            std::fabs(rgb16[2] - 1.0f / 1023.0f) < 1e-6f,
            "P6 16-bit big-endian sample decoding is wrong");

    const auto short_path = ppm_dir / "short.pgm";
    {
        std::ofstream out(short_path, std::ios::binary | std::ios::trunc);
        const unsigned char bytes[] = {'P','5','\n','1',' ','1','\n','2','5','5','\n'};
        out.write(reinterpret_cast<const char*>(bytes), sizeof(bytes));
    }
    require(!load_ppm_raw(short_path.string(), replicated, 3, 1, 1),
            "truncated P5 raster should be rejected");
    std::filesystem::remove_all(ppm_dir, fs_ec);

    const std::filesystem::path gguf_dir =
        std::filesystem::temp_directory_path() / "ghassan_gguf_reader_reuse";
    fs_ec.clear();
    std::filesystem::create_directories(gguf_dir, fs_ec);
    require(!fs_ec, "could not create GGUF regression directory");
    const auto first_gguf = gguf_dir / "first.gguf";
    const auto second_gguf = gguf_dir / "second.gguf";
    {
        Tensor weight({1}, DType::F32, Device::CPU);
        require(weight.defined(), "could not allocate GGUF test tensor");
        weight.f32()[0] = 1.25f;
        GGUFWriter writer(first_gguf.string());
        writer.add_custom_metadata("test.only_first", static_cast<uint64_t>(17));
        writer.set_tokenizer_tokens(std::vector<std::string>{"<unk>"});
        writer.add_tensor("first.weight", weight, GGMLType::F32);
        Tensor q4_1_tail({35}, DType::F32, Device::CPU);
        require(q4_1_tail.defined(), "could not allocate Q4_1 tail-block tensor");
        for (i64 i = 0; i < q4_1_tail.numel(); ++i)
            q4_1_tail.f32()[i] = -3.4f + 0.21f * static_cast<float>(i);
        writer.add_tensor("tail.q4_1", q4_1_tail, GGMLType::Q4_1);
        writer.write();
    }
    {
        Tensor weight({1}, DType::F32, Device::CPU);
        require(weight.defined(), "could not allocate second GGUF test tensor");
        weight.f32()[0] = -0.5f;
        GGUFWriter writer(second_gguf.string());
        writer.add_custom_metadata("test.only_second", static_cast<uint64_t>(29));
        writer.add_tensor("second.weight", weight, GGMLType::F32);
        writer.write();
    }
    GGUFReader reused_reader;
    require(reused_reader.open(first_gguf.string()),
            "first GGUF open failed");
    require(reused_reader.get_uint("test.only_first", 0) == 17 &&
            reused_reader.has_tokenizer() &&
            reused_reader.find_tensor("first.weight") != nullptr &&
            reused_reader.find_tensor("tail.q4_1") != nullptr,
            "first GGUF metadata/tensor state was not loaded");
    Tensor q4_1_tail_back = reused_reader.read_tensor_f32("tail.q4_1");
    require(q4_1_tail_back.defined() && q4_1_tail_back.numel() == 35,
            "GGUF Q4_1 partial-block tensor shape was not restored");
    for (i64 i = 0; i < q4_1_tail_back.numel(); ++i) {
        const float expected = -3.4f + 0.21f * static_cast<float>(i);
        require(std::isfinite(q4_1_tail_back.f32()[i]) &&
                std::fabs(q4_1_tail_back.f32()[i] - expected) < 0.25f,
                "GGUF Q4_1 partial-block round-trip failed");
    }
    require(reused_reader.open(second_gguf.string()),
            "reusing GGUFReader for second file failed");
    require(reused_reader.get_uint("test.only_first", 0) == 0 &&
            reused_reader.get_uint("test.only_second", 0) == 29 &&
            !reused_reader.has_tokenizer() &&
            reused_reader.find_tensor("first.weight") == nullptr &&
            reused_reader.find_tensor("second.weight") != nullptr,
            "GGUFReader leaked metadata, tokenizer or tensor state between files");
    std::filesystem::remove_all(gguf_dir, fs_ec);

    std::puts("cpu_core_test: quantization, image decoding and GGUF reader reuse passed");
    return 0;
}
