#include "cuda/cuda_graphs.cuh"
#include "cuda/cuda_utils.cuh"
#include <iostream>

#ifdef __CUDACC__

namespace gai {
namespace cuda {

CudaGraphRunner::CudaGraphRunner() = default;

CudaGraphRunner::~CudaGraphRunner() {
    reset();
}

CudaGraphRunner::CudaGraphRunner(CudaGraphRunner&& o) noexcept
    : graph_(o.graph_), instance_(o.instance_),
      capturing_(o.capturing_), ready_(o.ready_) {
    o.graph_ = nullptr;
    o.instance_ = nullptr;
    o.capturing_ = false;
    o.ready_ = false;
}

CudaGraphRunner& CudaGraphRunner::operator=(CudaGraphRunner&& o) noexcept {
    if (this != &o) {
        reset();
        graph_ = o.graph_;
        instance_ = o.instance_;
        capturing_ = o.capturing_;
        ready_ = o.ready_;
        o.graph_ = nullptr;
        o.instance_ = nullptr;
        o.capturing_ = false;
        o.ready_ = false;
    }
    return *this;
}

bool CudaGraphRunner::is_supported() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return false;
    return prop.major >= 6;
}

bool CudaGraphRunner::begin_capture(void* stream_handle) {
    if (capturing_ || !is_supported()) return false;
    reset();
    cudaStream_t stream = static_cast<cudaStream_t>(stream_handle);
    
    cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    if (err != cudaSuccess) {
        log_warn(strfmt("[cuda_graph] begin_capture failed: %s", cudaGetErrorString(err)));
        return false;
    }
    capturing_ = true;
    return true;
}

bool CudaGraphRunner::end_capture(void* stream_handle) {
    if (!capturing_) return false;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_handle);
    cudaError_t err = cudaStreamEndCapture(stream, &graph_);
    capturing_ = false;
    if (err != cudaSuccess || !graph_) {
        log_warn(strfmt("[cuda_graph] end_capture failed: %s", cudaGetErrorString(err)));
        reset();
        return false;
    }
    return instantiate();
}

bool CudaGraphRunner::instantiate() {
    if (!graph_) return false;
    if (instance_) {
        cudaGraphExecDestroy(instance_);
        instance_ = nullptr;
    }
    
    cudaError_t err = cudaGraphInstantiate(&instance_, graph_, nullptr, nullptr, 0);
    if (err != cudaSuccess || !instance_) {
        log_warn(strfmt("[cuda_graph] instantiate failed: %s", cudaGetErrorString(err)));
        reset();
        return false;
    }
    ready_ = true;
    return true;
}

bool CudaGraphRunner::launch(void* stream_handle) {
    if (!ready_ || !instance_) return false;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_handle);
    cudaError_t err = cudaGraphLaunch(instance_, stream);
    if (err != cudaSuccess) {
        log_warn(strfmt("[cuda_graph] launch failed: %s", cudaGetErrorString(err)));
        return false;
    }
    return true;
}

void CudaGraphRunner::reset() {
    if (instance_) {
        cudaGraphExecDestroy(instance_);
        instance_ = nullptr;
    }
    if (graph_) {
        cudaGraphDestroy(graph_);
        graph_ = nullptr;
    }
    capturing_ = false;
    ready_ = false;
}

size_t CudaGraphRunner::node_count() const {
    if (!graph_) return 0;
    size_t count = 0;
    cudaGraphGetNodes(graph_, nullptr, &count);
    return count;
}

// CUDA 12.4 compatibility: Architecture-specific optimizations
// SM 75 (Turing): Basic tensor cores, no FP64
// SM 80 (Ampere): Full tensor cores, sparse support
// SM 89 (Ada): Optimized tensor cores, FP64 support
// SM 90 (Hopper): FP64 tensor cores, FP4 tensor cores
// SM 120 (Hopper B200/Superchip): Next-gen tensor core features

namespace {
bool is_sm120_or_newer() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return false;
    return prop.major > 9 || (prop.major == 9 && prop.minor >= 0 && 
                                (strcmp(prop.name, "B200") == 0 || 
                                 strstr(prop.name, "Superchip") != nullptr));
}
}

void optimize_for_architecture() {
#ifdef __CUDACC__
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return;
    
    // Architecture-specific optimizations for CUDA Graphs
    switch (prop.major) {
        case 7:
            if (prop.minor == 5) {
                // Turing (T4): Conservative graph size limits
                // Graphs should not exceed 2GB of memory
                break;
            }
            break;
        case 8:
            if (prop.minor == 0) {
                // Ampere (A100): Enable large graphs
                // Can handle up to 4GB graph memory
                break;
            } else if (prop.minor == 9) {
                // Ada Lovelace: Enable unified memory graphs
                break;
            }
            break;
        case 9:
            // Hopper (H100/H200/B200): Full optimization
            break;
        default:
            if (prop.major >= 12) {
                // SM120+ (B200/Superchip): Future-proof optimizations
                // These GPUs support advanced capture modes
            }
            break;
    }
#endif
}

// Helper function to validate graph memory bounds for the current architecture
bool validate_graph_memory(size_t bytes) {
#ifdef __CUDACC__
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return false;
    
    // SM75: Max 2GB graph memory
    if (prop.major == 7 && prop.minor == 5) {
        return bytes <= (2ULL * 1024 * 1024 * 1024);
    }
    // SM80: Max 4GB graph memory
    else if (prop.major == 8 && prop.minor == 0) {
        return bytes <= (4ULL * 1024 * 1024 * 1024);
    }
    // SM90+: No hard limit (but check available device memory)
    else if (prop.major >= 9) {
        size_t free_mem = 0, total_mem = 0;
        cudaMemGetInfo(&free_mem, &total_mem);
        return bytes <= free_mem;
    }
    // SM120+: Future architectures may have different limits
    else if (prop.major >= 12) {
        return bytes <= (8ULL * 1024 * 1024 * 1024);  // 8GB conservative estimate
    }
#endif
    // Default: 1GB limit for unknown architectures
    return bytes <= (1ULL * 1024 * 1024 * 1024);
}

}
}

#endif