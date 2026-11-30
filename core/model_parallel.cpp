#include "core/model_parallel.h"
#include "core/common.h"
#include "core/device.h"
#include "core/ops.h"

#ifdef GAI_NCCL
#include <nccl.h>
#include <cuda_runtime.h>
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

[[maybe_unused]] static ncclComm_t nccl_comm_init_rank(int nranks, ncclUniqueId comm_id, int rank) {
    ncclComm_t comm;
    ncclCommInitRank(&comm, nranks, comm_id, rank);
    return comm;
}

[[maybe_unused]] static ncclUniqueId nccl_get_unique_id(int root_rank) {
    ncclUniqueId id;
    // In practice, use MPI_Bcast or NCCL's built-in bootstrap
    // For now, only root generates the ID; others must receive it via broadcast
    return id;
}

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
    
    GAI_CHECK(world_size == cfg.world_size(),
              strfmt("WORLD_SIZE (%d) != tp*pp*dp (%d)", world_size, cfg.world_size()));
    
    // Compute ranks
    const int tp_size = cfg.tensor_parallel_size;
    const int pp_size = cfg.pipeline_parallel_size;
    const int dp_size = cfg.data_parallel_size;
    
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
    cudaSetDevice(local_rank);
    
    create_communicators();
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
    
    // Generate unique IDs for each communicator type
    ncclUniqueId tp_id, pp_id, dp_id, world_id;
    ncclGetUniqueId(&tp_id);
    ncclGetUniqueId(&pp_id);
    ncclGetUniqueId(&dp_id);
    ncclGetUniqueId(&world_id);
    
    // Broadcast IDs to all ranks (using MPI or shared file)
    // Use fixed path from environment or default
    std::string id_file = std::getenv("GAI_NCCL_ID_FILE")
        ? std::string(std::getenv("GAI_NCCL_ID_FILE"))
        : ("/tmp/nccl_ids_" + std::to_string(group_.world_size) + "_" + std::to_string(group_.tp_size) + "_" + std::to_string(group_.pp_size));
    if (global_rank == 0) {
        FILE* f = fopen(id_file.c_str(), "wb");
        size_t w = fwrite(&tp_id, sizeof(tp_id), 1, f); (void)w;
        w = fwrite(&pp_id, sizeof(pp_id), 1, f); (void)w;
        w = fwrite(&dp_id, sizeof(dp_id), 1, f); (void)w;
        w = fwrite(&world_id, sizeof(world_id), 1, f); (void)w;
        fclose(f);
    }
    // Wait for file (simplified - use proper barrier in production)
    sleep(1);
    if (global_rank != 0) {
        FILE* f = fopen(id_file.c_str(), "rb");
        size_t r = fread(&tp_id, sizeof(tp_id), 1, f); (void)r;
        r = fread(&pp_id, sizeof(pp_id), 1, f); (void)r;
        r = fread(&dp_id, sizeof(dp_id), 1, f); (void)r;
        r = fread(&world_id, sizeof(world_id), 1, f); (void)r;
        fclose(f);
    }
    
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
        int pp_group_id = group_.dp_rank * tp_size + group_.tp_rank;
        std::vector<int> pp_ranks;
        pp_ranks.reserve(pp_size);
        for (int p = 0; p < pp_size; ++p) {
            pp_ranks.push_back((pp_group_id + p * tp_size * dp_size) % world_size);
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
    
    ncclComm_t comm;
    ncclCommInitRank(&comm, static_cast<int>(ranks.size()), uid, my_group_rank);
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
}

void ModelParallelContext::tp_all_reduce_sum(float* buffer, size_t numel) {
#ifdef GAI_NCCL
    if (group_.tp_size <= 1) return;
    ncclAllReduce(buffer, buffer, numel, ncclFloat, ncclSum, group_.tp_comm, 0);
    cudaStreamSynchronize(0);
#else
    (void)buffer; (void)numel;
#endif
}

void ModelParallelContext::tp_all_reduce_sum(void* buffer, size_t numel, int dtype_size) {
#ifdef GAI_NCCL
    if (group_.tp_size <= 1) return;
    ncclDataType_t dt = (dtype_size == 2) ? ncclFloat16 : ncclFloat32;
    ncclAllReduce(buffer, buffer, numel, dt, ncclSum, group_.tp_comm, 0);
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
    ncclAllGather(input, output, numel_per_rank, ncclFloat, group_.tp_comm, 0);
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
    ncclReduceScatter(input, output, numel_per_rank, ncclFloat, ncclSum, group_.tp_comm, 0);
    cudaStreamSynchronize(0);
#else
    (void)input; (void)output; (void)numel_per_rank;
#endif
}

// ==================== Pipeline Parallel Operations ====================

void ModelParallelContext::pp_send_next(const void* data, size_t numel, int dtype_size) {
#ifdef GAI_NCCL
    if (group_.pp_size <= 1 || group_.pp_rank == group_.pp_size - 1) return;
    int dst = group_.global_rank + group_.tp_size;
    ncclSend(data, numel, (dtype_size == 2) ? ncclFloat16 : ncclFloat32, dst, group_.pp_comm, 0);
    cudaStreamSynchronize(0);
#else
    (void)data; (void)numel; (void)dtype_size;
#endif
}

void ModelParallelContext::pp_recv_prev(void* data, size_t numel, int dtype_size) {
#ifdef GAI_NCCL
    if (group_.pp_size <= 1 || group_.pp_rank == 0) return;
    int src = group_.global_rank - group_.tp_size;
    ncclRecv(data, numel, (dtype_size == 2) ? ncclFloat16 : ncclFloat32, src, group_.pp_comm, 0);
    cudaStreamSynchronize(0);
#else
    (void)data; (void)numel; (void)dtype_size;
#endif
}

void ModelParallelContext::pp_send_prev(const void* data, size_t numel, int dtype_size) {
#ifdef GAI_NCCL
    if (group_.pp_size <= 1 || group_.pp_rank == 0) return;
    int dst = group_.global_rank - group_.tp_size;
    ncclSend(data, numel, (dtype_size == 2) ? ncclFloat16 : ncclFloat32, dst, group_.pp_comm, 0);
    cudaStreamSynchronize(0);
#else
    (void)data; (void)numel; (void)dtype_size;
#endif
}

void ModelParallelContext::pp_recv_next(void* data, size_t numel, int dtype_size) {
#ifdef GAI_NCCL
    if (group_.pp_size <= 1 || group_.pp_rank == group_.pp_size - 1) return;
    int src = group_.global_rank + group_.tp_size;
    ncclRecv(data, numel, (dtype_size == 2) ? ncclFloat16 : ncclFloat32, src, group_.pp_comm, 0);
    cudaStreamSynchronize(0);
#else
    (void)data; (void)numel; (void)dtype_size;
#endif
}

// ==================== Data Parallel Operations ====================

void ModelParallelContext::dp_all_reduce_grads(float* buffer, size_t numel) {
#ifdef GAI_NCCL
    if (group_.dp_size <= 1) return;
    ncclAllReduce(buffer, buffer, numel, ncclFloat, ncclSum, group_.dp_comm, 0);
    cudaStreamSynchronize(0);
#else
    (void)buffer; (void)numel;
#endif
}

void ModelParallelContext::dp_broadcast_params(void* buffer, size_t numel, int dtype_size) {
#ifdef GAI_NCCL
    if (group_.dp_size <= 1) return;
    ncclDataType_t dt = (dtype_size == 2) ? ncclFloat16 : ncclFloat32;
    ncclBroadcast(buffer, buffer, numel, dt, 0, group_.dp_comm, 0);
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
        ncclAllReduce(&dummy, &dummy, 1, ncclInt, ncclSum, group_.world_comm, 0);
        cudaStreamSynchronize(0);
    }
#endif
}

} // namespace gai