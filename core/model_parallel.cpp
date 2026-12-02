#include "core/model_parallel.h"
#include "core/common.h"
#include "core/device.h"
#include "core/ops.h"

#if defined(GAI_CUDA) || defined(GAI_NCCL)
#include <cuda_runtime.h>
#endif

#ifdef GAI_NCCL
#include <nccl.h>
#include <cuda_runtime.h>
#define MP_NCCL_CHECK(expr) do { \
    ncclResult_t _r = (expr); \
    if (_r != ncclSuccess) GAI_FAIL(std::string("NCCL ") + #expr + ": " + ncclGetErrorString(_r)); \
} while (0)
#define MP_CUDA_CHECK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) GAI_FAIL(std::string("CUDA ") + #expr + ": " + cudaGetErrorString(_e)); \
} while (0)
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>
#endif

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <vector>
#include <numeric>

namespace gai {

ModelParallelContext& model_parallel_context() {
    static ModelParallelContext ctx;
    return ctx;
}

bool model_parallel_initialized() {
    return model_parallel_context().initialized();
}

ModelParallelContext::~ModelParallelContext() {
    finalize();
}

#ifdef GAI_NCCL



#endif

bool ModelParallelContext::init(const ModelParallelConfig& cfg) {
    if (initialized_) return true;
    
    config_ = cfg;
    
    // Parse environment
    int global_rank = 0;
    int world_size = 1;
    int local_rank = 0;
    
    if (const char* env_rank = std::getenv("RANK")) global_rank = std::atoi(env_rank);
    if (const char* env_ws = std::getenv("WORLD_SIZE")) world_size = std::atoi(env_ws);
    if (const char* env_lr = std::getenv("LOCAL_RANK")) local_rank = std::atoi(env_lr);
    (void)local_rank;
    
    GAI_CHECK(world_size == cfg.world_size(),
              strfmt("WORLD_SIZE (%d) != tp*pp*dp (%d)", world_size, cfg.world_size()));
    
    // Compute ranks
    const int tp_size = cfg.tensor_parallel_size;
    const int pp_size = cfg.pipeline_parallel_size;
    const int dp_size = cfg.data_parallel_size;
    GAI_CHECK(tp_size >= 1 && pp_size >= 1 && dp_size >= 1,
              "model parallel sizes must all be positive");
    GAI_CHECK(global_rank >= 0 && global_rank < world_size,
              strfmt("RANK=%d is outside WORLD_SIZE=%d", global_rank, world_size));
    GAI_CHECK(tp_size == 1,
              "Tensor Parallel is not implemented end-to-end; use TENSOR_PARALLEL_SIZE=1");
    GAI_CHECK(pp_size == 1,
              "Pipeline Parallel layer partitioning is not implemented; use PIPELINE_PARALLEL_SIZE=1");
    
    group_.tp_size = tp_size;
    group_.pp_size = pp_size;
    group_.dp_size = dp_size;
    group_.world_size = world_size;
    group_.global_rank = global_rank;
    
    // 3D decomposition: rank = (dp * pp + pp_rank) * tp + tp_rank
    group_.tp_rank = global_rank % tp_size;
    group_.pp_rank = (global_rank / tp_size) % pp_size;
    group_.dp_rank = global_rank / (tp_size * pp_size);
    
    log_info(strfmt("[model_parallel] rank=%d: tp=%d/%d pp=%d/%d dp=%d/%d",
                    global_rank, group_.tp_rank, tp_size,
                    group_.pp_rank, pp_size, group_.dp_rank, dp_size));
    
#ifdef GAI_NCCL
    // Set device
    GAI_CHECK(local_rank >= 0, "LOCAL_RANK must be non-negative");
    MP_CUDA_CHECK(cudaSetDevice(local_rank));
    create_communicators();
#elif defined(GAI_MPI)
    GAI_FAIL("ModelParallelContext multi-process communicators require NCCL; use the dedicated MPI DDP path instead");
#endif
    
    initialized_ = true;
    return true;
}

void ModelParallelContext::finalize() {
    if (!initialized_) return;
    
#ifdef GAI_NCCL
    destroy_communicators();
#endif
    
    initialized_ = false;
}

#ifdef GAI_NCCL

void ModelParallelContext::create_communicators() {
    const int tp_size = group_.tp_size;
    const int pp_size = group_.pp_size;
    const int dp_size = group_.dp_size;
    const int world_size = group_.world_size;
    const int global_rank = group_.global_rank;
    
    // This context has its own four communicators. Use a distinct rendezvous
    // file from DistributedContext, whose GAI_NCCL_ID_FILE contains only one ID.
    ncclUniqueId ids[4]{};
    const char* env_file = std::getenv("GAI_NCCL_ID_FILE");
    std::string id_file = env_file && *env_file
        ? std::string(env_file) + ".model_parallel"
        : ("/tmp/ghassan_mp_nccl_" + std::to_string(group_.world_size) + "_" +
           std::to_string(group_.tp_size) + "_" + std::to_string(group_.pp_size) + "_" +
           std::to_string(group_.dp_size) + "_" +
           (std::getenv("MASTER_PORT") ? std::getenv("MASTER_PORT") : "29500"));

    if (global_rank == 0) {
        for (auto& id : ids) MP_NCCL_CHECK(ncclGetUniqueId(&id));
        const std::string tmp_file = id_file + ".tmp";
        std::error_code ec;
        std::filesystem::remove(id_file, ec);
        ec.clear();
        std::filesystem::remove(tmp_file, ec);
        {
            std::ofstream f(tmp_file, std::ios::binary | std::ios::trunc);
            GAI_CHECK(f.good(), "NCCL: cannot create model-parallel ID file " + tmp_file);
            f.write(reinterpret_cast<const char*>(ids), sizeof(ids));
            f.flush();
            GAI_CHECK(f.good(), "NCCL: failed writing model-parallel ID file " + tmp_file);
        }
        std::filesystem::rename(tmp_file, id_file, ec);
        GAI_CHECK(!ec, "NCCL: cannot atomically publish model-parallel IDs: " + ec.message());
    } else {
        bool ready = false;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (std::chrono::steady_clock::now() < deadline) {
            std::error_code ec;
            if (std::filesystem::exists(id_file, ec) && !ec &&
                std::filesystem::file_size(id_file, ec) == sizeof(ids) && !ec) {
                ready = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        GAI_CHECK(ready, "NCCL: timed out waiting for model-parallel ID file " + id_file);
        std::ifstream f(id_file, std::ios::binary);
        GAI_CHECK(f.good(), "NCCL: cannot read model-parallel ID file " + id_file);
        f.read(reinterpret_cast<char*>(ids), sizeof(ids));
        GAI_CHECK(f.gcount() == static_cast<std::streamsize>(sizeof(ids)),
                  "NCCL: truncated model-parallel ID file " + id_file);
    }
    ncclUniqueId& tp_id = ids[0];
    ncclUniqueId& pp_id = ids[1];
    ncclUniqueId& dp_id = ids[2];
    ncclUniqueId& world_id = ids[3];
    
    // Tensor Parallel communicators: one per (dp, pp) group
    {
        int tp_group_id = group_.dp_rank * pp_size + group_.pp_rank;
        std::vector<int> tp_ranks;
        tp_ranks.reserve(tp_size);
        for (int t = 0; t < tp_size; ++t) {
            tp_ranks.push_back((tp_group_id * tp_size) + t);
        }
        group_.tp_comm = create_group_comm(tp_ranks, tp_id, global_rank);
    }
    
    // Pipeline Parallel communicators: one per (dp, tp) group
    {
        std::vector<int> pp_ranks;
        pp_ranks.reserve(pp_size);
        for (int p = 0; p < pp_size; ++p) {
            pp_ranks.push_back((group_.dp_rank * pp_size + p) * tp_size +
                               group_.tp_rank);
        }
        group_.pp_comm = create_group_comm(pp_ranks, pp_id, global_rank);
    }
    
    // Data Parallel communicators: one per (tp, pp) group
    {
        int dp_group_id = group_.pp_rank * tp_size + group_.tp_rank;
        std::vector<int> dp_ranks;
        dp_ranks.reserve(dp_size);
        for (int d = 0; d < dp_size; ++d) {
            dp_ranks.push_back((dp_group_id + d * tp_size * pp_size) % world_size);
        }
        group_.dp_comm = create_group_comm(dp_ranks, dp_id, global_rank);
    }
    
    // World communicator (for collective ops across all)
    {
        std::vector<int> all_ranks(world_size);
        std::iota(all_ranks.begin(), all_ranks.end(), 0);
        group_.world_comm = create_group_comm(all_ranks, world_id, global_rank);
    }
}

ncclComm_t ModelParallelContext::create_group_comm(const std::vector<int>& ranks, ncclUniqueId uid, int my_rank) {
    // Find my index in the group
    int my_group_rank = -1;
    for (size_t i = 0; i < ranks.size(); ++i) {
        if (ranks[i] == my_rank) { my_group_rank = static_cast<int>(i); break; }
    }
    GAI_CHECK(my_group_rank >= 0, "Rank not found in communicator group");
    
    ncclComm_t comm = nullptr;
    MP_NCCL_CHECK(ncclCommInitRank(&comm, static_cast<int>(ranks.size()), uid, my_group_rank));
    return comm;
}

void ModelParallelContext::destroy_communicators() {
    if (group_.tp_comm) ncclCommDestroy(group_.tp_comm);
    if (group_.pp_comm) ncclCommDestroy(group_.pp_comm);
    if (group_.dp_comm) ncclCommDestroy(group_.dp_comm);
    if (group_.world_comm) ncclCommDestroy(group_.world_comm);
    group_.tp_comm = group_.pp_comm = group_.dp_comm = group_.world_comm = nullptr;
}

#endif // GAI_NCCL

// ==================== Tensor Parallel Operations ====================

void ModelParallelContext::linear_column(const float* x, const float* w, float* y,
                                         int M, int K, int N_per_tp) {
    // Y_local = X @ W_local^T
    // X: [M, K] replicated, W_local: [N_per_tp, K], Y_local: [M, N_per_tp]
    gai::ops::gemm(Device::CUDA, false, true, M, N_per_tp, K,
              1.0f, x, K, w, K, 0.0f, y, N_per_tp);
}

void ModelParallelContext::linear_row(const float* x, const float* w, float* y,
                                      int M, int K_per_tp, int N) {
#if defined(GAI_CUDA) || defined(GAI_NCCL)
    // Y_local = X_local @ W_local^T, then all-reduce
    // X_local: [M, K_per_tp], W_local: [N, K_per_tp], Y_local: [M, N]
    static thread_local float* tp_buffer = nullptr;
    static thread_local size_t tp_buffer_size = 0;
    
    const size_t need = static_cast<size_t>(M) * N * sizeof(float);
    if (need > tp_buffer_size) {
        if (tp_buffer) cudaFree(tp_buffer);
        cudaMalloc(&tp_buffer, need);
        tp_buffer_size = need;
    }
    
    // Compute local result
    gai::ops::gemm(Device::CUDA, false, true, M, N, K_per_tp,
              1.0f, x, K_per_tp, w, K_per_tp, 0.0f, tp_buffer, N);
    
    // All-reduce across TP group
    tp_all_reduce_sum(tp_buffer, static_cast<size_t>(M) * N);
    
    // Copy to output
    cudaMemcpy(y, tp_buffer, need, cudaMemcpyDeviceToDevice);
#else
    (void)x; (void)w; (void)y; (void)M; (void)K_per_tp; (void)N;
    GAI_FAIL("ModelParallelContext::linear_row requires a CUDA build");
#endif
}

void ModelParallelContext::tp_all_reduce_sum(float* buffer, size_t numel) {
#ifdef GAI_NCCL
    if (group_.tp_size <= 1) return;
    MP_NCCL_CHECK(ncclAllReduce(buffer, buffer, numel, ncclFloat, ncclSum, group_.tp_comm, 0));
    cudaStreamSynchronize(0);
#else
    (void)buffer; (void)numel;
#endif
}

void ModelParallelContext::tp_all_reduce_sum(void* buffer, size_t numel, int dtype_size) {
#ifdef GAI_NCCL
    if (group_.tp_size <= 1) return;
    ncclDataType_t dt = (dtype_size == 2) ? ncclFloat16 : ncclFloat32;
    MP_NCCL_CHECK(ncclAllReduce(buffer, buffer, numel, dt, ncclSum, group_.tp_comm, 0));
    cudaStreamSynchronize(0);
#else
    (void)buffer; (void)numel; (void)dtype_size;
#endif
}

void ModelParallelContext::tp_all_gather(const float* input, float* output, size_t numel_per_rank) {
#ifdef GAI_NCCL
    if (group_.tp_size <= 1) {
        cudaMemcpy(output, input, numel_per_rank * sizeof(float), cudaMemcpyDeviceToDevice);
        return;
    }
    MP_NCCL_CHECK(ncclAllGather(input, output, numel_per_rank, ncclFloat, group_.tp_comm, 0));
    cudaStreamSynchronize(0);
#else
    (void)input; (void)output; (void)numel_per_rank;
#endif
}

void ModelParallelContext::tp_reduce_scatter(const float* input, float* output, size_t numel_per_rank) {
#ifdef GAI_NCCL
    if (group_.tp_size <= 1) {
        cudaMemcpy(output, input, numel_per_rank * sizeof(float), cudaMemcpyDeviceToDevice);
        return;
    }
    MP_NCCL_CHECK(ncclReduceScatter(input, output, numel_per_rank, ncclFloat, ncclSum, group_.tp_comm, 0));
    cudaStreamSynchronize(0);
#else
    (void)input; (void)output; (void)numel_per_rank;
#endif
}

// ==================== Pipeline Parallel Operations ====================

void ModelParallelContext::pp_send_next(const void* data, size_t numel, int dtype_size) {
#ifdef GAI_NCCL
    if (group_.pp_size <= 1 || group_.pp_rank == group_.pp_size - 1) return;
    int dst = group_.pp_rank + 1;
    MP_NCCL_CHECK(ncclSend(data, numel, (dtype_size == 2) ? ncclFloat16 : ncclFloat32, dst, group_.pp_comm, 0));
    cudaStreamSynchronize(0);
#else
    (void)data; (void)numel; (void)dtype_size;
#endif
}

void ModelParallelContext::pp_recv_prev(void* data, size_t numel, int dtype_size) {
#ifdef GAI_NCCL
    if (group_.pp_size <= 1 || group_.pp_rank == 0) return;
    int src = group_.pp_rank - 1;
    MP_NCCL_CHECK(ncclRecv(data, numel, (dtype_size == 2) ? ncclFloat16 : ncclFloat32, src, group_.pp_comm, 0));
    cudaStreamSynchronize(0);
#else
    (void)data; (void)numel; (void)dtype_size;
#endif
}

void ModelParallelContext::pp_send_prev(const void* data, size_t numel, int dtype_size) {
#ifdef GAI_NCCL
    if (group_.pp_size <= 1 || group_.pp_rank == 0) return;
    int dst = group_.pp_rank - 1;
    MP_NCCL_CHECK(ncclSend(data, numel, (dtype_size == 2) ? ncclFloat16 : ncclFloat32, dst, group_.pp_comm, 0));
    cudaStreamSynchronize(0);
#else
    (void)data; (void)numel; (void)dtype_size;
#endif
}

void ModelParallelContext::pp_recv_next(void* data, size_t numel, int dtype_size) {
#ifdef GAI_NCCL
    if (group_.pp_size <= 1 || group_.pp_rank == group_.pp_size - 1) return;
    int src = group_.pp_rank + 1;
    MP_NCCL_CHECK(ncclRecv(data, numel, (dtype_size == 2) ? ncclFloat16 : ncclFloat32, src, group_.pp_comm, 0));
    cudaStreamSynchronize(0);
#else
    (void)data; (void)numel; (void)dtype_size;
#endif
}

// ==================== Data Parallel Operations ====================

void ModelParallelContext::dp_all_reduce_grads(float* buffer, size_t numel) {
#ifdef GAI_NCCL
    if (group_.dp_size <= 1) return;
    MP_NCCL_CHECK(ncclAllReduce(buffer, buffer, numel, ncclFloat, ncclSum, group_.dp_comm, 0));
    cudaStreamSynchronize(0);
#else
    (void)buffer; (void)numel;
#endif
}

void ModelParallelContext::dp_broadcast_params(void* buffer, size_t numel, int dtype_size) {
#ifdef GAI_NCCL
    if (group_.dp_size <= 1) return;
    ncclDataType_t dt = (dtype_size == 2) ? ncclFloat16 : ncclFloat32;
    MP_NCCL_CHECK(ncclBroadcast(buffer, buffer, numel, dt, 0, group_.dp_comm, 0));
    cudaStreamSynchronize(0);
#else
    (void)buffer; (void)numel; (void)dtype_size;
#endif
}

void ModelParallelContext::synchronize_all() {
#ifdef GAI_NCCL
    if (group_.world_comm) {
        // Dummy all-reduce for barrier
        static int dummy = 0;
        MP_NCCL_CHECK(ncclAllReduce(&dummy, &dummy, 1, ncclInt, ncclSum, group_.world_comm, 0));
        MP_CUDA_CHECK(cudaStreamSynchronize(0));
    }
#endif
}

} // namespace gai