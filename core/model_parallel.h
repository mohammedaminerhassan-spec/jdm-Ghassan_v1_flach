#pragma once

#include "core/common.h"
#include "core/tensor.h"
#include "core/device.h"

#ifdef GAI_NCCL
#include <nccl.h>
#include <cuda_runtime.h>
#endif

#include <vector>
#include <memory>
#include <mutex>

namespace gai {

struct ModelParallelConfig {
    int tensor_parallel_size = 1;   // Split attention/MLP across GPUs
    int pipeline_parallel_size = 1; // Split layers across GPUs
    int data_parallel_size = 1;     // DDP replicas
    
    // Derived: total GPUs = tp * pp * dp
    int world_size() const { return tensor_parallel_size * pipeline_parallel_size * data_parallel_size; }
    
    bool enabled() const { return world_size() > 1; }
    bool tensor_parallel_enabled() const { return tensor_parallel_size > 1; }
    bool pipeline_parallel_enabled() const { return pipeline_parallel_size > 1; }
};

class ModelParallelContext {
public:
    struct GroupInfo {
        int tp_rank = 0;          // Rank within tensor parallel group
        int tp_size = 1;          // Tensor parallel group size
        int pp_rank = 0;          // Pipeline stage rank
        int pp_size = 1;          // Pipeline stages
        int dp_rank = 0;          // Data parallel rank
        int dp_size = 1;          // Data parallel replicas
        
        int global_rank = 0;      // Global rank across all GPUs
        int world_size = 1;       // Total GPUs
        
        // Communicators
#ifdef GAI_NCCL
        ncclComm_t tp_comm = nullptr;
        ncclComm_t pp_comm = nullptr;
        ncclComm_t dp_comm = nullptr;
        ncclComm_t world_comm = nullptr;
#endif
    };
    
    ModelParallelContext() = default;
    ~ModelParallelContext();
    
    // Initialize from environment (torchrun/mpirun sets RANK, WORLD_SIZE, LOCAL_RANK)
    // tp_size * pp_size * dp_size must == world_size
    bool init(const ModelParallelConfig& cfg);
    void finalize();
    
    bool initialized() const { return initialized_; }
    const GroupInfo& info() const { return group_; }
    const ModelParallelConfig& config() const { return config_; }
    
    // ==================== Tensor Parallel Primitives ====================
    
    // Column-parallel linear: Y = X @ W^T, W split along output dim (columns)
    // Input:  X [M, K] (replicated)
    // Weight: W [N/tp, K] (sharded)
    // Output: Y [M, N/tp] (sharded)
    void linear_column(const float* x, const float* w, float* y,
                       int M, int K, int N_per_tp);
    
    // Row-parallel linear: Y = X @ W^T, W split along input dim (rows)
    // Input:  X [M, K/tp] (sharded)
    // Weight: W [N, K/tp] (sharded)
    // Output: Y [M, N] (replicated after all-reduce)
    void linear_row(const float* x, const float* w, float* y,
                    int M, int K_per_tp, int N);
    
    // All-reduce within tensor parallel group (for row-parallel outputs)
    void tp_all_reduce_sum(float* buffer, size_t numel);
    void tp_all_reduce_sum(void* buffer, size_t numel, int dtype_size);
    
    // All-gather within tensor parallel group (for column-parallel inputs)
    void tp_all_gather(const float* input, float* output, size_t numel_per_rank);
    
    // Reduce-scatter within tensor parallel group (for gradient of column-parallel)
    void tp_reduce_scatter(const float* input, float* output, size_t numel_per_rank);
    
    // ==================== Pipeline Parallel Primitives ====================
    
    // Send tensor to next pipeline stage (pp_rank + 1)
    void pp_send_next(const void* data, size_t numel, int dtype_size);
    
    // Recv tensor from previous pipeline stage (pp_rank - 1)
    void pp_recv_prev(void* data, size_t numel, int dtype_size);
    
    // Send tensor to previous pipeline stage (for backward)
    void pp_send_prev(const void* data, size_t numel, int dtype_size);
    
    // Recv tensor from next pipeline stage (for backward)
    void pp_recv_next(void* data, size_t numel, int dtype_size);
    
    // ==================== Data Parallel (DDP) ====================
    
    // All-reduce gradients across data parallel group
    void dp_all_reduce_grads(float* buffer, size_t numel);
    
    // Broadcast parameters from dp_rank 0
    void dp_broadcast_params(void* buffer, size_t numel, int dtype_size);
    
    // ==================== Utilities ====================
    
    bool is_tp_first() const { return group_.tp_rank == 0; }
    bool is_tp_last() const { return group_.tp_rank == group_.tp_size - 1; }
    bool is_pp_first() const { return group_.pp_rank == 0; }
    bool is_pp_last() const { return group_.pp_rank == group_.pp_size - 1; }
    bool is_dp_root() const { return group_.dp_rank == 0; }
    
    // Synchronize all groups
    void synchronize_all();

private:
    ModelParallelConfig config_;
    GroupInfo group_;
    bool initialized_ = false;
    
#ifdef GAI_NCCL
    void create_communicators();
    void destroy_communicators();
    ncclComm_t create_group_comm(const std::vector<int>& ranks, ncclUniqueId uid, int my_rank);
#endif
};

// Global accessor (initialized once per process)
ModelParallelContext& model_parallel_context();
bool model_parallel_initialized();

} // namespace gai