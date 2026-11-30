#include "core/ops.h"
#include "core/tensor.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

namespace {
void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "cuda_optimizer_test: %s\n", message);
        std::abort();
    }
}

struct ParamCase {
    gai::Tensor cpu_w, cpu_g, cpu_m, cpu_v;
    gai::Tensor gpu_w, gpu_g, gpu_m, gpu_v;
    float weight_decay = 0.0f;
};

float max_abs_diff(const gai::Tensor& a, const gai::Tensor& b) {
    require(a.defined() && b.defined() && a.numel() == b.numel(),
            "comparison tensor shape mismatch");
    float result = 0.0f;
    for (gai::i64 i = 0; i < a.numel(); ++i)
        result = std::max(result, std::fabs(a.f32()[i] - b.f32()[i]));
    return result;
}
}

int main() {
    using namespace gai;

    int device_count = 0;
    const cudaError_t probe = cudaGetDeviceCount(&device_count);
    if (probe != cudaSuccess || device_count == 0) {
        (void)cudaGetLastError();
        std::puts("cuda_optimizer_test: skipped (no CUDA device available)");
        return 77;
    }
    require(cudaSetDevice(0) == cudaSuccess, "cudaSetDevice(0) failed");

    constexpr std::array<i64, 5> lengths{1, 17, 1025, 2049, 4097};
    constexpr float lr = 2.5e-4f;
    constexpr float beta1 = 0.9f;
    constexpr float beta2 = 0.95f;
    constexpr float eps = 1e-8f;
    constexpr float bc1 = 0.1f;
    constexpr float bc2 = 0.05f;
    constexpr float grad_scale = 0.75f;

    std::vector<ParamCase> tensors;
    std::vector<ops::AdamWParamView> gpu_params;
    std::vector<std::pair<const float*, i64>> cpu_grads;
    std::vector<std::pair<const float*, i64>> gpu_grads;
    tensors.reserve(lengths.size());
    gpu_params.reserve(lengths.size());
    cpu_grads.reserve(lengths.size());
    gpu_grads.reserve(lengths.size());

    for (size_t p = 0; p < lengths.size(); ++p) {
        const i64 n = lengths[p];
        ParamCase item;
        item.weight_decay = (p % 2 == 0) ? 0.0f : 0.025f;
        item.cpu_w = Tensor({n}, DType::F32, Device::CPU);
        item.cpu_g = Tensor({n}, DType::F32, Device::CPU);
        item.cpu_m = Tensor({n}, DType::F32, Device::CPU);
        item.cpu_v = Tensor({n}, DType::F32, Device::CPU);
        require(item.cpu_w.defined() && item.cpu_g.defined() &&
                item.cpu_m.defined() && item.cpu_v.defined(),
                "CPU reference tensor allocation failed");

        for (i64 i = 0; i < n; ++i) {
            const float x = static_cast<float>(i + 1) * 0.013f +
                            static_cast<float>(p) * 0.17f;
            item.cpu_w.f32()[i] = std::sin(x) * 0.4f;
            item.cpu_g.f32()[i] = std::cos(x * 0.7f) * 0.03f;
            item.cpu_m.f32()[i] = std::sin(x * 0.3f) * 0.01f;
            item.cpu_v.f32()[i] = std::fabs(std::cos(x * 0.2f)) * 0.002f;
        }

        item.gpu_w = item.cpu_w.to(Device::CUDA);
        item.gpu_g = item.cpu_g.to(Device::CUDA);
        item.gpu_m = item.cpu_m.to(Device::CUDA);
        item.gpu_v = item.cpu_v.to(Device::CUDA);
        require(item.gpu_w.defined() && item.gpu_g.defined() &&
                item.gpu_m.defined() && item.gpu_v.defined(),
                "CUDA tensor transfer/allocation failed");

        cpu_grads.emplace_back(item.cpu_g.f32(), n);
        gpu_grads.emplace_back(item.gpu_g.f32(), n);
        gpu_params.push_back(ops::AdamWParamView{
            item.gpu_w.f32(), item.gpu_g.f32(), item.gpu_m.f32(),
            item.gpu_v.f32(), n, item.weight_decay
        });
        tensors.push_back(std::move(item));
    }

    const double cpu_sq = ops::global_sq_norm_multi(Device::CPU, cpu_grads);
    const double gpu_sq = ops::global_sq_norm_multi(Device::CUDA, gpu_grads);
    require(std::isfinite(gpu_sq) &&
            std::fabs(cpu_sq - gpu_sq) <= 2e-5 * std::max(1.0, std::fabs(cpu_sq)),
            "multi-tensor CUDA gradient norm differs from CPU reference");

    // Scalar CPU updates are the numerical reference for the fused CUDA path.
    for (ParamCase& item : tensors) {
        ops::adamw_step(Device::CPU, item.cpu_w.f32(), item.cpu_g.f32(),
                        item.cpu_m.f32(), item.cpu_v.f32(), item.cpu_w.numel(),
                        lr, beta1, beta2, eps, item.weight_decay,
                        bc1, bc2, grad_scale);
    }

    ops::adamw_step_multi(Device::CUDA, gpu_params, lr, beta1, beta2, eps,
                          bc1, bc2, grad_scale);
    require(cudaDeviceSynchronize() == cudaSuccess,
            "CUDA AdamW kernel execution failed");

    for (size_t i = 0; i < tensors.size(); ++i) {
        Tensor weight = tensors[i].gpu_w.to(Device::CPU);
        Tensor first = tensors[i].gpu_m.to(Device::CPU);
        Tensor second = tensors[i].gpu_v.to(Device::CPU);
        require(max_abs_diff(weight, tensors[i].cpu_w) < 3e-6f,
                "fused CUDA AdamW weights differ from scalar CPU reference");
        require(max_abs_diff(first, tensors[i].cpu_m) < 3e-6f,
                "fused CUDA AdamW first moments differ from scalar CPU reference");
        require(max_abs_diff(second, tensors[i].cpu_v) < 3e-6f,
                "fused CUDA AdamW second moments differ from scalar CPU reference");
    }

    ops::adamw_step_multi(Device::CUDA, {}, lr, beta1, beta2, eps,
                          bc1, bc2, grad_scale);

    Tensor muon_x({2051}, DType::F32, Device::CPU);
    Tensor muon_y({2051}, DType::F32, Device::CPU);
    Tensor muon_expected({2051}, DType::F32, Device::CPU);
    for (i64 i = 0; i < muon_x.numel(); ++i) {
        const float x = std::sin(static_cast<float>(i) * 0.013f);
        const float y = std::cos(static_cast<float>(i) * 0.021f);
        muon_x.f32()[i] = x;
        muon_y.f32()[i] = y;
        muon_expected.f32()[i] = 1.5f * x - 0.5f * y;
    }
    Tensor gx = muon_x.to(Device::CUDA);
    Tensor gy = muon_y.to(Device::CUDA);
    ops::muon_ns_update(Device::CUDA, gx.f32(), gy.f32(), 1.5f, -0.5f, gx.numel());
    require(cudaDeviceSynchronize() == cudaSuccess,
            "CUDA fused Muon update execution failed");
    Tensor gx_cpu = gx.to(Device::CPU);
    require(max_abs_diff(gx_cpu, muon_expected) < 2e-7f,
            "CUDA fused Muon update differs from CPU reference");

    std::puts("cuda_optimizer_test: multi-tensor AdamW/norm and fused Muon parity passed");
    return 0;
}
