#include "core/ops.h"
#include "core/tensor.h"
#include "tools/cli_common.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

struct ParamBuffers {
    gai::Tensor scalar_w, scalar_g, scalar_m, scalar_v;
    gai::Tensor fused_w, fused_g, fused_m, fused_v;
    float weight_decay = 0.0f;
};

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n",
                     operation, cudaGetErrorString(status));
        std::exit(2);
    }
}

template <typename Fn>
double measure_ms(Fn&& fn, int warmup, int iterations) {
    for (int i = 0; i < warmup; ++i) fn();
    check_cuda(cudaDeviceSynchronize(), "warmup synchronization");
    const auto begin = Clock::now();
    for (int i = 0; i < iterations; ++i) fn();
    check_cuda(cudaDeviceSynchronize(), "benchmark synchronization");
    const auto end = Clock::now();
    return std::chrono::duration<double, std::milli>(end - begin).count() /
           static_cast<double>(iterations);
}

void usage(const char* program) {
    std::printf(
        "Ghassan optimizer microbenchmark (CUDA required)\n"
        "Usage: %s [--params N] [--elements N] [--warmup N] [--iters N]\n"
        "\n"
        "Measures end-to-end host wall time for scalar-per-parameter AdamW vs "
        "fused multi-tensor AdamW, and per-parameter vs fused global gradient norm.\n"
        "Defaults: --params 64 --elements 65536 --warmup 20 --iters 100\n"
        "Example: %s --params 128 --elements 32768 --warmup 30 --iters 150\n",
        program, program);
}
}

int main(int argc, char** argv) {
    using namespace gai;
    try {
        Args args(argc, argv);
        args.reject_unknown({"params", "elements", "warmup", "iters", "help"});
        if (args.flag("help")) {
            usage(argv[0]);
            return 0;
        }

        const int parameter_count = args.num_int("params", 64);
        const i64 elements_per_parameter = args.num("elements", 65536);
        const int warmup = args.num_int("warmup", 20);
        const int iterations = args.num_int("iters", 100);
        GAI_CHECK(parameter_count >= 1 && parameter_count <= 4096,
                  "--params must be within 1..4096");
        GAI_CHECK(elements_per_parameter >= 256 &&
                  elements_per_parameter <= (1LL << 22),
                  "--elements must be within 256..4194304");
        GAI_CHECK(warmup >= 0 && warmup <= 500,
                  "--warmup must be within 0..500");
        GAI_CHECK(iterations >= 5 && iterations <= 2000,
                  "--iters must be within 5..2000");
        GAI_CHECK(static_cast<u64>(parameter_count) <=
                  (64ull << 20) / static_cast<u64>(elements_per_parameter),
                  "requested benchmark exceeds the 64M-element safety limit");

        int device_count = 0;
        const cudaError_t probe = cudaGetDeviceCount(&device_count);
        if (probe != cudaSuccess || device_count <= 0) {
            (void)cudaGetLastError();
            std::fprintf(stderr,
                         "No CUDA device is visible. Run this benchmark on a CUDA GPU "
                         "(for example, Kaggle Tesla T4).\n");
            return 2;
        }
        check_cuda(cudaSetDevice(0), "cudaSetDevice");

        cudaDeviceProp properties{};
        check_cuda(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");

        std::vector<ParamBuffers> buffers;
        std::vector<ops::AdamWParamView> scalar_params;
        std::vector<ops::AdamWParamView> fused_params;
        std::vector<std::pair<const float*, i64>> norm_parts;
        buffers.reserve(static_cast<size_t>(parameter_count));
        scalar_params.reserve(static_cast<size_t>(parameter_count));
        fused_params.reserve(static_cast<size_t>(parameter_count));
        norm_parts.reserve(static_cast<size_t>(parameter_count));

        const Device cpu = Device::CPU;
        const Device gpu = Device::CUDA;
        for (int p = 0; p < parameter_count; ++p) {
            ParamBuffers item;
            item.weight_decay = (p % 3 == 0) ? 0.01f : 0.0f;

            Tensor w({elements_per_parameter}, DType::F32, cpu);
            Tensor g({elements_per_parameter}, DType::F32, cpu);
            Tensor m({elements_per_parameter}, DType::F32, cpu);
            Tensor v({elements_per_parameter}, DType::F32, cpu);
            GAI_CHECK(w.defined() && g.defined() && m.defined() && v.defined(),
                      "CPU benchmark tensor allocation failed");

            for (i64 i = 0; i < elements_per_parameter; ++i) {
                const float x = static_cast<float>((i % 4093) + 1) * 0.001f +
                                static_cast<float>(p) * 0.03125f;
                w.f32()[i] = 0.2f * std::sin(x);
                g.f32()[i] = 0.01f * std::cos(x * 0.7f);
                m.f32()[i] = 0.001f * std::sin(x * 0.3f);
                v.f32()[i] = 0.0001f + 0.001f * std::fabs(std::cos(x * 0.2f));
            }

            item.scalar_w = w.to(gpu);
            item.scalar_g = g.to(gpu);
            item.scalar_m = m.to(gpu);
            item.scalar_v = v.to(gpu);
            item.fused_w = w.to(gpu);
            item.fused_g = g.to(gpu);
            item.fused_m = m.to(gpu);
            item.fused_v = v.to(gpu);
            GAI_CHECK(item.scalar_w.defined() && item.scalar_g.defined() &&
                      item.scalar_m.defined() && item.scalar_v.defined() &&
                      item.fused_w.defined() && item.fused_g.defined() &&
                      item.fused_m.defined() && item.fused_v.defined(),
                      "CUDA benchmark tensor allocation failed");

            scalar_params.push_back(ops::AdamWParamView{
                item.scalar_w.f32(), item.scalar_g.f32(),
                item.scalar_m.f32(), item.scalar_v.f32(),
                elements_per_parameter, item.weight_decay
            });
            fused_params.push_back(ops::AdamWParamView{
                item.fused_w.f32(), item.fused_g.f32(),
                item.fused_m.f32(), item.fused_v.f32(),
                elements_per_parameter, item.weight_decay
            });
            norm_parts.emplace_back(item.fused_g.f32(), elements_per_parameter);
            buffers.push_back(std::move(item));
        }

        constexpr float lr = 1.0e-4f;
        constexpr float beta1 = 0.9f;
        constexpr float beta2 = 0.999f;
        constexpr float eps = 1.0e-8f;
        constexpr float bias_correction1 = 0.1f;
        constexpr float bias_correction2 = 0.01f;
        constexpr float grad_scale = 1.0f;

        auto scalar_step = [&]() {
            for (const auto& p : scalar_params) {
                ops::adamw_step(gpu, p.weight, p.grad, p.first_moment,
                                p.second_moment, p.numel, lr, beta1, beta2,
                                eps, p.weight_decay, bias_correction1,
                                bias_correction2, grad_scale);
            }
        };
        auto fused_step = [&]() {
            ops::adamw_step_multi(gpu, fused_params, lr, beta1, beta2,
                                  eps, bias_correction1, bias_correction2,
                                  grad_scale);
        };
        auto scalar_norm = [&]() {
            double total = 0.0;
            for (const auto& p : norm_parts)
                total += ops::global_sq_norm(gpu, p.first, p.second);
            return total;
        };
        auto fused_norm = [&]() {
            return ops::global_sq_norm_multi(gpu, norm_parts);
        };

        // One synchronization boundary per timed batch makes these end-to-end
        // step measurements: host dispatch, descriptor transfer and GPU work.
        const double scalar_adamw_ms =
            measure_ms(scalar_step, warmup, iterations);
        const double fused_adamw_ms =
            measure_ms(fused_step, warmup, iterations);
        const double scalar_norm_ms =
            measure_ms(scalar_norm, std::max(1, warmup / 2), iterations);
        const double fused_norm_ms =
            measure_ms(fused_norm, std::max(1, warmup / 2), iterations);

        const double elements =
            static_cast<double>(parameter_count) *
            static_cast<double>(elements_per_parameter);
        const double adamw_speedup =
            fused_adamw_ms > 0.0 ? scalar_adamw_ms / fused_adamw_ms : 0.0;
        const double norm_speedup =
            fused_norm_ms > 0.0 ? scalar_norm_ms / fused_norm_ms : 0.0;

        std::printf("{\n");
        std::printf("  \"device\": \"%s\",\n", json_escape(properties.name).c_str());
        std::printf("  \"compute_capability\": \"%d.%d\",\n",
                    properties.major, properties.minor);
        std::printf("  \"parameters\": %d,\n", parameter_count);
        std::printf("  \"elements_per_parameter\": %lld,\n",
                    static_cast<long long>(elements_per_parameter));
        std::printf("  \"total_elements\": %.0f,\n", elements);
        std::printf("  \"warmup\": %d,\n", warmup);
        std::printf("  \"iterations\": %d,\n", iterations);
        std::printf("  \"scalar_adamw_ms_per_step\": %.6f,\n", scalar_adamw_ms);
        std::printf("  \"fused_adamw_ms_per_step\": %.6f,\n", fused_adamw_ms);
        std::printf("  \"adamw_speedup\": %.4f,\n", adamw_speedup);
        std::printf("  \"scalar_norm_ms_per_pass\": %.6f,\n", scalar_norm_ms);
        std::printf("  \"fused_norm_ms_per_pass\": %.6f,\n", fused_norm_ms);
        std::printf("  \"norm_speedup\": %.4f\n", norm_speedup);
        std::printf("}\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "optimizer benchmark failed: %s\n", e.what());
        return 2;
    }
}
