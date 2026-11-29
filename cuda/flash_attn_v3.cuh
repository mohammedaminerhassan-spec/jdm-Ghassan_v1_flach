#pragma once

#include "core/common.h"
#include "cuda/cuda_utils.cuh"

#ifdef __CUDACC__

// Required headers for device/tensor types and host-side STL usage
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <vector>
#include <mutex>
#include <cstdint>

// CUDA error-checking macro used by the launchers
#ifndef CUDA_CHECK
#define CUDA_CHECK(x)                                                          \
    do {                                                                       \
        cudaError_t _e = (x);                                                  \
        if (_e != cudaSuccess) {                                               \
            GAI_FAIL(std::string("CUDA error: ") + cudaGetErrorString(_e));    \
        }                                                                      \
    } while (0)
#endif

namespace gai {
namespace cuda_ops {

// Flash Attention v3 for Hopper (H100) with TMA + Warp Specialization
// Supports: BF16/FP16, causal masking, variable sequence lengths, Paged KV Cache

// ==================== Configuration ====================
// Block sizes: tune for architecture (T4=SM75 needs smaller blocks)
static constexpr int FA3_BLOCK_M = 64;       // Q tiles per block (64 for SM75/T4, 128 for SM80+)
static constexpr int FA3_BLOCK_N = 128;      // K/V tiles per block  
static constexpr int FA3_HEAD_DIM_MAX = 128; // Max head dimension
static constexpr int FA3_WARPS_PER_BLOCK = 8;
static constexpr int FA3_THREADS_PER_BLOCK = FA3_WARPS_PER_BLOCK * 32;
static constexpr int FA3_MMA_M = 16;
static constexpr int FA3_MMA_N = 8;
static constexpr int FA3_MMA_K = 16;

// TMA async copy stages
static constexpr int FA3_K_STAGE = 4;  // K-dimension pipeline stages
static constexpr int FA3_NUM_CONSUMER_WARPS = 4;
static constexpr int FA3_NUM_PRODUCER_WARPS = 4;

// ==================== Kernel Launch Config ====================
struct FlashAttnV3Params {
    // Input tensors
    const __nv_bfloat16* __restrict__ Q;      // [B, H, T, D]
    const __nv_bfloat16* __restrict__ K;      // [B, H, T, D] or paged
    const __nv_bfloat16* __restrict__ V;      // [B, H, T, D] or paged
    __nv_bfloat16* __restrict__ O;            // [B, H, T, D]
    
    // Paged KV cache (optional)
    const int32_t* __restrict__ block_table;  // [B, num_blocks]
    const int32_t* __restrict__ seq_lens;     // [B]
    int32_t block_size = 256;                 // Tokens per block
    int32_t num_blocks = 0;
    
    // Dimensions
    int B = 0;      // Batch size
    int H = 0;      // Num heads
    int T = 0;      // Query sequence length
    int T_kv = 0;   // KV sequence length
    int D = 0;      // Head dimension
    
    // Attention params
    float softmax_scale = 1.0f;
    int window_size = -1;     // -1 = full attention
    bool causal = true;
    bool is_bf16 = true;
    
    // Dropout
    float dropout_p = 0.0f;
    uint64_t dropout_seed = 0;
    uint64_t dropout_offset = 0;
    
    // Output
    float* __restrict__ softmax_lse = nullptr;  // [B, H, T] for backward
};

// ==================== Shared Memory Layout ====================
// Dynamic shared memory per block:
// - Q tile: BLOCK_M * D * sizeof(bf16)
// - K/V tiles: K_STAGE * BLOCK_N * D * sizeof(bf16) * 2
// - SMEM for softmax: BLOCK_M * BLOCK_N * sizeof(float) (in registers)
// - Async copy barriers

// ==================== Forward Kernel ====================
__global__ void flash_attn_v3_fwd_kernel(const FlashAttnV3Params params);

// ==================== Backward Kernel ====================
struct FlashAttnV3BwdParams {
    const __nv_bfloat16* __restrict__ Q;
    const __nv_bfloat16* __restrict__ K;
    const __nv_bfloat16* __restrict__ V;
    const __nv_bfloat16* __restrict__ O;
    const float* __restrict__ LSE;
    const __nv_bfloat16* __restrict__ dO;
    __nv_bfloat16* __restrict__ dQ;
    __nv_bfloat16* __restrict__ dK;
    __nv_bfloat16* __restrict__ dV;
    
    const int32_t* __restrict__ block_table;
    const int32_t* __restrict__ seq_lens;
    int32_t block_size;
    
    int B, H, T, T_kv, D;
    float softmax_scale;
    int window_size;
    bool causal;
    float dropout_p;
    uint64_t dropout_seed;
    uint64_t dropout_offset;
};

__global__ void flash_attn_v3_bwd_kernel(const FlashAttnV3BwdParams params);

// ==================== Host Launchers ====================
void flash_attn_v3_fwd(const FlashAttnV3Params& params, cudaStream_t stream = 0);
void flash_attn_v3_bwd(const FlashAttnV3BwdParams& params, cudaStream_t stream = 0);

// ==================== Paged KV Cache Manager ====================
class PagedKVCacheManager {
public:
    struct Block {
        __nv_bfloat16* k_data = nullptr;  // [num_kv_heads, block_size, head_dim]
        __nv_bfloat16* v_data = nullptr;
        int ref_count = 0;
        int seq_id = -1;
        int block_idx = -1;  // Position in sequence
    };
    
    struct SequenceBlocks {
        std::vector<int> block_indices;  // Indices into blocks_ vector
        int num_tokens = 0;
    };
    
    PagedKVCacheManager(int max_blocks, int num_layers, int num_kv_heads, 
                        int block_size, int head_dim, int max_batch);
    ~PagedKVCacheManager();
    
    // Allocate blocks for a new sequence
    // Returns: block_table indices for this sequence
    std::vector<int> allocate_sequence(int num_tokens, int num_kv_heads, int head_dim);
    
    // Free sequence blocks
    void free_sequence(int seq_id);
    
    // Append tokens to sequence (for incremental decoding)
    int append_tokens(int seq_id, int num_new_tokens);
    
    // Get block table for kernel launch
    void get_block_table(int seq_id, int32_t* block_table, int32_t* seq_len) const;
    
    // Get pointers to K/V data for a block
    __nv_bfloat16* get_k_ptr(int block_idx, int layer, int kv_head, int head_dim) const;
    __nv_bfloat16* get_v_ptr(int block_idx, int layer, int kv_head, int head_dim) const;
    
    // Statistics
    int free_blocks() const { return free_list_.size(); }
    int used_blocks() const { return static_cast<int>(blocks_.size()) - free_blocks(); }
    float utilization() const { return 1.0f - static_cast<float>(free_blocks()) / blocks_.size(); }
    
    // Prefetch next blocks to L2
    void prefetch_blocks(int seq_id, int start_pos, int num_blocks);

private:
    std::vector<Block> blocks_;
    std::vector<int> free_list_;
    std::vector<SequenceBlocks> sequences_;
    int num_layers_;
    int block_size_;
    int head_dim_;
    int max_batch_;
    
    // Memory pool
    __nv_bfloat16* k_pool_ = nullptr;
    __nv_bfloat16* v_pool_ = nullptr;
    size_t pool_size_ = 0;
    
    mutable std::mutex mutex_;
    
    int allocate_block();
    void free_block(int idx);
};

} // namespace cuda_ops
} // namespace gai

#endif // __CUDACC__