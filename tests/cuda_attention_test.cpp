#include "core/ops.h"
#include "core/tensor.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

namespace {
void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "cuda_attention_test: %s\n", message);
        std::abort();
    }
}

float max_abs_diff(const gai::Tensor& cpu, const gai::Tensor& other) {
    gai::Tensor host = other.device() == gai::Device::CPU
        ? other : other.to(gai::Device::CPU);
    require(cpu.defined() && host.defined() && cpu.numel() == host.numel(),
            "comparison tensor shape mismatch");
    float result = 0.0f;
    for (gai::i64 i = 0; i < cpu.numel(); ++i) {
        const float a = cpu.f32()[i];
        const float b = host.f32()[i];
        require(std::isfinite(a) && std::isfinite(b),
                "attention produced a non-finite value");
        result = std::max(result, std::fabs(a - b));
    }
    return result;
}

void run_case(int hd, bool packed) {
    using namespace gai;
    constexpr int B = 2;
    constexpr int T = 7;
    constexpr int H = 4;
    constexpr int KV = 2;
    constexpr float scale = 0.37f;
    constexpr int window = 4;
    const i64 q_count = static_cast<i64>(B) * T * H * hd;
    const i64 kv_count = static_cast<i64>(B) * T * KV * hd;

    Tensor q({q_count}, DType::F32, Device::CPU);
    Tensor k({kv_count}, DType::F32, Device::CPU);
    Tensor v({kv_count}, DType::F32, Device::CPU);
    Tensor dout({q_count}, DType::F32, Device::CPU);
    require(q.defined() && k.defined() && v.defined() && dout.defined(),
            "CPU input allocation failed");

    for (i64 i = 0; i < q_count; ++i) {
        q.f32()[i] = 0.2f * std::sin(static_cast<float>(i) * 0.13f);
        dout.f32()[i] = 0.3f * std::cos(static_cast<float>(i) * 0.07f);
    }
    for (i64 i = 0; i < kv_count; ++i) {
        k.f32()[i] = 0.15f * std::cos(static_cast<float>(i) * 0.17f);
        v.f32()[i] = 0.25f * std::sin(static_cast<float>(i) * 0.09f + 0.2f);
    }

    Tensor segments;
    Tensor gpu_segments;
    const i32* segment_ptr = nullptr;
    const i32* gpu_segment_ptr = nullptr;
    if (packed) {
        segments = Tensor({static_cast<i64>(B) * T}, DType::I32, Device::CPU);
        require(segments.defined(), "segment-id allocation failed");
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < T; ++t)
                segments.i32p()[b * T + t] = (t < 3) ? 0 : 1;
        }
        gpu_segments = segments.to(Device::CUDA);
        require(gpu_segments.defined(), "segment-id CUDA transfer failed");
        segment_ptr = segments.i32p();
        gpu_segment_ptr = gpu_segments.i32p();
    }

    Tensor cpu_out({q_count}, DType::F32, Device::CPU);
    Tensor gpu_out({q_count}, DType::F32, Device::CUDA);
    require(cpu_out.defined() && gpu_out.defined(),
            "attention output allocation failed");

    ops::attention_forward_ex(Device::CPU, q.f32(), k.f32(), v.f32(),
                              cpu_out.f32(), nullptr, B, T, H, KV, hd,
                              scale, window, segment_ptr);

    Tensor gpu_q = q.to(Device::CUDA);
    Tensor gpu_k = k.to(Device::CUDA);
    Tensor gpu_v = v.to(Device::CUDA);
    Tensor gpu_dout = dout.to(Device::CUDA);
    require(gpu_q.defined() && gpu_k.defined() && gpu_v.defined() &&
            gpu_dout.defined(), "CUDA input transfer failed");

    ops::attention_forward_ex(Device::CUDA, gpu_q.f32(), gpu_k.f32(), gpu_v.f32(),
                              gpu_out.f32(), nullptr, B, T, H, KV, hd,
                              scale, window, gpu_segment_ptr);
    require(cudaDeviceSynchronize() == cudaSuccess,
            "CUDA attention forward failed");
    const float forward_error = max_abs_diff(cpu_out, gpu_out);
    require(forward_error < 8e-4f,
            "tiled CUDA forward differs from CPU online-softmax reference");

    Tensor cpu_dq({q_count}, DType::F32, Device::CPU);
    Tensor cpu_dk({kv_count}, DType::F32, Device::CPU);
    Tensor cpu_dv({kv_count}, DType::F32, Device::CPU);
    Tensor gpu_dq({q_count}, DType::F32, Device::CUDA);
    Tensor gpu_dk({kv_count}, DType::F32, Device::CUDA);
    Tensor gpu_dv({kv_count}, DType::F32, Device::CUDA);
    require(gpu_dq.defined() && gpu_dk.defined() && gpu_dv.defined(),
            "gradient allocation failed");
    cpu_dq.zero_(); cpu_dk.zero_(); cpu_dv.zero_();
    gpu_dq.zero_(); gpu_dk.zero_(); gpu_dv.zero_();

    ops::attention_backward_ex(Device::CPU, q.f32(), k.f32(), v.f32(),
                               cpu_out.f32(), dout.f32(),
                               cpu_dq.f32(), cpu_dk.f32(), cpu_dv.f32(),
                               B, T, H, KV, hd, scale, window, segment_ptr);
    ops::attention_backward_ex(Device::CUDA, gpu_q.f32(), gpu_k.f32(), gpu_v.f32(),
                               gpu_out.f32(), gpu_dout.f32(),
                               gpu_dq.f32(), gpu_dk.f32(), gpu_dv.f32(),
                               B, T, H, KV, hd, scale, window, gpu_segment_ptr);
    require(cudaDeviceSynchronize() == cudaSuccess,
            "CUDA attention backward failed");

    require(max_abs_diff(cpu_dq, gpu_dq) < 2e-3f,
            "CUDA attention dQ differs from CPU recompute reference");
    require(max_abs_diff(cpu_dk, gpu_dk) < 3e-3f,
            "CUDA attention dK differs from CPU recompute reference");
    require(max_abs_diff(cpu_dv, gpu_dv) < 3e-3f,
            "CUDA attention dV differs from CPU recompute reference");

    std::printf("cuda_attention_test: hd=%d packed=%d forward_err=%g passed\n",
                hd, packed ? 1 : 0, static_cast<double>(forward_error));
}
} // namespace

int main() {
    int device_count = 0;
    const cudaError_t probe = cudaGetDeviceCount(&device_count);
    if (probe != cudaSuccess || device_count == 0) {
        (void)cudaGetLastError();
        std::puts("cuda_attention_test: skipped (no CUDA device available)");
        return 77;
    }
    require(cudaSetDevice(0) == cudaSuccess, "cudaSetDevice(0) failed");

    // SM75 exercises the T4 path; hd=128 covers the maximum supported head.
    for (int hd : {32, 64, 128}) {
        run_case(hd, false);
        run_case(hd, true);
    }
    std::puts("cuda_attention_test: forward/backward CPU-CUDA parity passed");
    return 0;
}
