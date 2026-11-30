#pragma once

#include "core/common.h"

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

namespace gai {
namespace cuda {

class CudaGraphRunner {
public:
    CudaGraphRunner();
    ~CudaGraphRunner();

    CudaGraphRunner(CudaGraphRunner&& other) noexcept;
    CudaGraphRunner& operator=(CudaGraphRunner&& other) noexcept;
    CudaGraphRunner(const CudaGraphRunner&) = delete;
    CudaGraphRunner& operator=(const CudaGraphRunner&) = delete;

    static bool is_supported();

    bool begin_capture(void* stream_handle);

    bool end_capture(void* stream_handle);

    bool instantiate();

    bool launch(void* stream_handle);

    void reset();

    bool is_ready() const { return ready_; }

    size_t node_count() const;

private:
#ifdef __CUDACC__
    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t instance_ = nullptr;
#else
    void* graph_ = nullptr;
    void* instance_ = nullptr;
#endif
    bool capturing_ = false;
    bool ready_ = false;
};

// CUDA architecture support for graphs
// SM75: Turing (T4, RTX 20xx)
// SM80: Ampere (A100, RTX 30xx)
// SM89: Ada Lovelace (RTX 40xx)
// SM90: Hopper (H100, H200)
// SM120: Hopper B200/Superchip (future)

struct CudaArchInfo {
    int major;
    int minor;
    const char* name;
    bool supports_cudagraphs;
};

// Get CUDA architecture info for the current device
inline CudaArchInfo get_cuda_arch_info(int device_id = 0) {
    CudaArchInfo info = {0, 0, "unknown", false};
#ifdef __CUDACC__
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device_id) == cudaSuccess) {
        info.major = prop.major;
        info.minor = prop.minor;
        info.name = prop.name;
        
        // CUDA Graphs require SM75+ (Turing or newer)
        info.supports_cudagraphs = (prop.major >= 6);
    }
#endif
    return info;
}

// Check if the current device supports CUDA Graphs with specific architecture features
inline bool supports_cudagraphs_with_arch() {
#ifdef __CUDACC__
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return false;
    
    int major = prop.major;
    
    // SM75: Turing - basic CUDA Graphs
    // SM80: Ampere - enhanced CUDA Graphs
    // SM89: Ada - optimized CUDA Graphs
    // SM90: Hopper - full CUDA Graphs with cooperative groups
    // SM120: Future architectures (B200/Superchip) - advanced features
    return major >= 7 || (major == 6 && prop.minor >= 5);
#else
    return false;
#endif
}

// Get CUDA compute capability as a single integer (e.g., 75 for SM7.5)
inline int get_compute_capability(int device_id = 0) {
#ifdef __CUDACC__
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device_id) == cudaSuccess) {
        return prop.major * 10 + prop.minor;
    }
#endif
    return 0;
}

} // namespace cuda
} // namespace gai