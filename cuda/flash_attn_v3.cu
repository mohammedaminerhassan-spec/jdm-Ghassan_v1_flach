#include "cuda/flash_attn_v3.cuh"
#include "cuda/cuda_utils.cuh"
#include "cuda/warp_primitives.cuh"

#ifdef __CUDACC__

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>

namespace cg = cooperative_groups;

namespace gai {
namespace cuda_ops {

// ==================== MMA PTX for Hopper ====================
#if __CUDA_ARCH__ >= 900

// BF16 MMA: D = A * B + C
// A: [16, 16] row-major, B: [16, 8] col-major, C/D: [16, 8] row-major
__device__ __forceinline__ void mma_bf16_16x8x16(
    const __nv_bfloat16* A, const __nv_bfloat16* B, float* C) {
    
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(C[0]), "=f"(C[1]), "=f"(C[2]), "=f"(C[3]),
          "=f"(C[4]), "=f"(C[5]), "=f"(C[6]), "=f"(C[7])
        : "r"(*reinterpret_cast<const uint32_t*>(A + 0)),
          "r"(*reinterpret_cast<const uint32_t*>(A + 8)),
          "r"(*reinterpret_cast<const uint32_t*>(A + 16)),
          "r"(*reinterpret_cast<const uint32_t*>(A + 24)),
          "r"(*reinterpret_cast<const uint32_t*>(B + 0)),
          "r"(*reinterpret_cast<const uint32_t*>(B + 8)),
          "f"(C[0]), "f"(C[1]), "f"(C[2]), "f"(C[3]),
          "f"(C[4]), "f"(C[5]), "f"(C[6]), "f"(C[7])
    );
}

#else

// Fallback for Ampere: use WMMA or FP32 accumulation
__device__ __forceinline__ void mma_bf16_16x8x16(
    const __nv_bfloat16* A, const __nv_bfloat16* B, float* C) {
    // Software fallback: FP32 GEMM
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 8; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < 16; ++k) {
                sum += __bfloat162float(A[i * 16 + k]) * __bfloat162float(B[k * 8 + j]);
            }
            C[i * 8 + j] += sum;
        }
    }
}

#endif

// ==================== TMA Async Copy ====================
__device__ __forceinline__ void tma_cp_async_shared_global(
    void* smem_ptr, const void* global_ptr, size_t bytes,
    cg::thread_block_tile<32> warp) {
    
#if __CUDA_ARCH__ >= 900
    // Use cp.async for TMA on Hopper
    // Simplified: actual TMA requires cluster launch and shared memory descriptors
    // This is a placeholder for the real TMA implementation
    uint32_t* dst = reinterpret_cast<uint32_t*>(smem_ptr);
    const uint32_t* src = reinterpret_cast<const uint32_t*>(global_ptr);
    int num_words = bytes / 4;
    
    for (int i = warp.thread_rank(); i < num_words; i += warp.size()) {
        dst[i] = src[i];
    }
#else
    // Ampere: use cp.async
    uint32_t* dst = reinterpret_cast<uint32_t*>(smem_ptr);
    const uint32_t* src = reinterpret_cast<const uint32_t*>(global_ptr);
    int num_words = bytes / 4;
    
    for (int i = warp.thread_rank(); i < num_words; i += warp.size()) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], %2;" 
                    : : "l"(dst + i), "l"(src + i), "n"(4));
    }
#endif
}

__device__ __forceinline__ void tma_wait(int stages) {
#if __CUDA_ARCH__ >= 900
    asm volatile("tma.wait %0;" : : "n"(stages));
#else
    asm volatile("cp.async.wait_all;");
#endif
}

__device__ __forceinline__ void tma_commit() {
#if __CUDA_ARCH__ >= 900
    asm volatile("tma.commit;");
#else
    asm volatile("cp.async.commit_group;");
#endif
}

// ==================== Online Softmax ====================
struct OnlineSoftmax {
    float max_val = -FLT_MAX;
    float sum_exp = 0.0f;
    
    __device__ __forceinline__ void update(float x) {
        float old_max = max_val;
        max_val = fmaxf(max_val, x);
        float exp_x = expf(x - max_val);
        float exp_old = expf(old_max - max_val);
        sum_exp = sum_exp * exp_old + exp_x;
    }
    
    __device__ __forceinline__ float normalize(float x) const {
        return expf(x - max_val) / sum_exp;
    }
    
    __device__ __forceinline__ float log_sum_exp() const {
        return max_val + logf(sum_exp);
    }
};

// Warp-level reduction for softmax
__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float tmp = __shfl_down_sync(0xFFFFFFFF, val, offset);
        val = fmaxf(val, tmp);
    }
    return __shfl_sync(0xFFFFFFFF, val, 0);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return __shfl_sync(0xFFFFFFFF, val, 0);
}

// ==================== Flash Attention V3 Forward Kernel ====================
__global__ void flash_attn_v3_fwd_kernel(const FlashAttnV3Params params) {
    const int tid = threadIdx.x;
    const int B = params.B;
    const int H = params.H;
    const int T = params.T;
    const int T_kv = params.T_kv > 0 ? params.T_kv : T;
    const int D = params.D;
    const float scale = params.softmax_scale;
    const int window = params.window_size;
    const bool causal = params.causal;

    const int b = blockIdx.x / H;
    const int h = blockIdx.x % H;
    if (b >= B || h >= H) return;

    extern __shared__ __nv_bfloat16 smem[];
    __nv_bfloat16* Q_smem = smem;
    __nv_bfloat16* KV_smem = smem + FA3_BLOCK_M * D;

    // Q tile pointers
    const __nv_bfloat16* Q_ptr = params.Q + ((b * H + h) * T) * D;
    
    // K/V pointers (contiguous or paged)
    const bool use_paged = params.block_table != nullptr;
    const __nv_bfloat16* K_ptr = use_paged ? nullptr : params.K + ((b * H + h) * T_kv) * D;
    const __nv_bfloat16* V_ptr = use_paged ? nullptr : params.V + ((b * H + h) * T_kv) * D;
    
    // Paged KV: block table for this batch
    const int32_t* block_table = use_paged ? params.block_table + b * params.num_blocks : nullptr;
    const int32_t seq_len = use_paged ? params.seq_lens[b] : T_kv;
    
    // One thread owns one query row (BLOCK_M <= threads-per-block).
    // All threads participate in every __syncthreads() to avoid divergence deadlocks.
    for (int q_tile_start = 0; q_tile_start < T; q_tile_start += FA3_BLOCK_M) {
        const int q_tile_end = min(q_tile_start + FA3_BLOCK_M, T);
        const int q_tile_len = q_tile_end - q_tile_start;
        const int q_local = tid;                  // 0 .. blockDim.x-1
        const int q_global = q_tile_start + q_local;
        const bool active = (q_local < q_tile_len);

        // Load Q tile into shared memory (coalesced)
        for (int i = tid; i < q_tile_len * D; i += blockDim.x) {
            int q_idx = i / D, d = i % D;
            Q_smem[q_idx * D + d] = Q_ptr[(q_tile_start + q_idx) * D + d];
        }
        __syncthreads();

        // Per-query accumulators held in registers across the whole KV stream
        float q_acc[FA3_HEAD_DIM_MAX] = {0.0f};
        float q_max = -FLT_MAX;
        float q_sum = 0.0f;

        for (int kv_tile = 0; kv_tile < seq_len; kv_tile += FA3_BLOCK_N) {
            const int kv_len = min(FA3_BLOCK_N, seq_len - kv_tile);

            // Cooperatively load K/V tile into shared memory (all threads)
            for (int i = tid; i < kv_len * D * 2; i += blockDim.x) {
                if (i < kv_len * D) {
                    int kv = i / D, d = i % D;
                    int g = kv_tile + kv;
                    const __nv_bfloat16* src = (!use_paged)
                        ? K_ptr + g * D
                        : K_ptr + (block_table[g / params.block_size] * params.block_size
                                   + g % params.block_size) * D;
                    KV_smem[i] = src[d];
                } else {
                    int j = i - kv_len * D;
                    int kv = j / D, d = j % D;
                    int g = kv_tile + kv;
                    const __nv_bfloat16* src = (!use_paged)
                        ? V_ptr + g * D
                        : V_ptr + (block_table[g / params.block_size] * params.block_size
                                   + g % params.block_size) * D;
                    KV_smem[kv_len * D + j] = src[d];
                }
            }
            __syncthreads();

            // This block has no syncthreads() below, so branching is safe
            if (active) {
                for (int kv = 0; kv < kv_len; ++kv) {
                    const int kv_global = kv_tile + kv;
                    if ((causal && kv_global > q_global) ||
                        (window > 0 && kv_global < q_global - window + 1)) continue;

                    float score = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        score += __bfloat162float(Q_smem[q_local * D + d]) *
                                 __bfloat162float(KV_smem[kv * D + d]);
                    }
                    score *= scale;

                    const float new_max = fmaxf(q_max, score);
                    const float alpha = expf(q_max - new_max);   // rescale old accumulator
                    const float p = expf(score - new_max);
                    for (int d = 0; d < D; ++d) q_acc[d] *= alpha;
                    q_sum = q_sum * alpha + p;
                    q_max = new_max;
                    for (int d = 0; d < D; ++d) {
                        q_acc[d] += p * __bfloat162float(KV_smem[kv_len * D + kv * D + d]);
                    }
                }
            }
            __syncthreads();
        }

        // Normalize and write output exactly once per query
        if (active) {
            const float inv_sum = (q_sum > 0.0f) ? (1.0f / q_sum) : 0.0f;
            for (int d = 0; d < D; ++d) {
                int out_idx = ((b * H + h) * T + q_global) * D + d;
                params.O[out_idx] = __float2bfloat16_rn(q_acc[d] * inv_sum);
            }
            if (params.softmax_lse) {
                params.softmax_lse[(b * H + h) * T + q_global] =
                    (q_sum > 0.0f) ? (q_max + logf(q_sum)) : -FLT_MAX;
            }
        }
        __syncthreads();
    }
}

// ==================== Host Launchers ====================
void flash_attn_v3_fwd(const FlashAttnV3Params& params, cudaStream_t stream) {
    const int B = params.B;
    const int H = params.H;
    const int T = params.T;
    const int D = params.D;
    
    GAI_CHECK(B > 0 && H > 0 && T > 0 && D > 0, "Invalid dimensions");
    GAI_CHECK(D <= FA3_HEAD_DIM_MAX, "Head dim exceeds maximum");
    GAI_CHECK(D % 16 == 0, "Head dim must be multiple of 16 for MMA");
    
    // Grid: one block per (batch, head)
    const dim3 grid(B * H);
    const dim3 block(FA3_THREADS_PER_BLOCK);
    
    // Shared memory size
    size_t smem_size = (FA3_BLOCK_M + 2 * FA3_BLOCK_N) * D * sizeof(__nv_bfloat16);
    
    flash_attn_v3_fwd_kernel<<<grid, block, smem_size, stream>>>(params);
    CUDA_CHECK(cudaGetLastError());
}

void flash_attn_v3_bwd(const FlashAttnV3BwdParams& params, cudaStream_t stream) {
    // Backward kernel implementation would go here
    // For now, placeholder
    (void)params; (void)stream;
}

// ==================== Paged KV Cache Manager ====================
PagedKVCacheManager::PagedKVCacheManager(int max_blocks, int num_layers, int num_kv_heads,
                                         int block_size, int head_dim, int max_batch)
    : num_layers_(num_layers)
    , block_size_(block_size)
    , head_dim_(head_dim)
    , max_batch_(max_batch) {
    
    blocks_.reserve(max_blocks);
    free_list_.reserve(max_blocks);
    sequences_.resize(max_batch);
    
    // Allocate memory pool for K/V
    size_t block_kv_bytes = static_cast<size_t>(num_kv_heads) * block_size * head_dim;
    pool_size_ = static_cast<size_t>(max_blocks) * block_kv_bytes * 2;  // K + V
    
    cudaMalloc(&k_pool_, pool_size_);
    cudaMalloc(&v_pool_, pool_size_);
    
    // Initialize free list
    for (int i = 0; i < max_blocks; ++i) {
        free_list_.push_back(i);
        blocks_.push_back(Block());
    }
}

PagedKVCacheManager::~PagedKVCacheManager() {
    if (k_pool_) cudaFree(k_pool_);
    if (v_pool_) cudaFree(v_pool_);
}

std::vector<int> PagedKVCacheManager::allocate_sequence(int num_tokens, int num_kv_heads, int head_dim) {
    std::lock_guard<std::mutex> lock(mutex_);
    
    int num_blocks = (num_tokens + block_size_ - 1) / block_size_;
    GAI_CHECK(free_list_.size() >= static_cast<size_t>(num_blocks),
              "Not enough free blocks for sequence");
    
    int seq_id = -1;
    for (int i = 0; i < max_batch_; ++i) {
        if (sequences_[i].block_indices.empty()) {
            seq_id = i;
            break;
        }
    }
    GAI_CHECK(seq_id >= 0, "Max batch size reached");
    
    std::vector<int> block_indices;
    block_indices.reserve(num_blocks);
    
    for (int b = 0; b < num_blocks; ++b) {
        int block_idx = allocate_block();
        blocks_[block_idx].seq_id = seq_id;
        blocks_[block_idx].block_idx = b;
        blocks_[block_idx].ref_count = 1;
        block_indices.push_back(block_idx);
    }
    
    sequences_[seq_id].block_indices = std::move(block_indices);
    sequences_[seq_id].num_tokens = num_tokens;
    
    return sequences_[seq_id].block_indices;
}

void PagedKVCacheManager::free_sequence(int seq_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    
    GAI_CHECK(seq_id >= 0 && seq_id < max_batch_, "Invalid sequence ID");
    auto& seq = sequences_[seq_id];
    
    for (int block_idx : seq.block_indices) {
        blocks_[block_idx].ref_count--;
        if (blocks_[block_idx].ref_count <= 0) {
            free_block(block_idx);
        }
    }
    
    seq.block_indices.clear();
    seq.num_tokens = 0;
}

int PagedKVCacheManager::append_tokens(int seq_id, int num_new_tokens) {
    std::lock_guard<std::mutex> lock(mutex_);
    
    GAI_CHECK(seq_id >= 0 && seq_id < max_batch_, "Invalid sequence ID");
    auto& seq = sequences_[seq_id];
    GAI_CHECK(!seq.block_indices.empty(), "Sequence not allocated");
    
    int current_tokens = seq.num_tokens;
    int new_tokens = current_tokens + num_new_tokens;
    int new_blocks = (new_tokens + block_size_ - 1) / block_size_;
    int old_blocks = (current_tokens + block_size_ - 1) / block_size_;
    
    int added = 0;
    for (int b = old_blocks; b < new_blocks; ++b) {
        if (free_list_.empty()) break;
        int block_idx = allocate_block();
        blocks_[block_idx].seq_id = seq_id;
        blocks_[block_idx].block_idx = b;
        blocks_[block_idx].ref_count = 1;
        seq.block_indices.push_back(block_idx);
        added++;
    }
    
    seq.num_tokens = new_tokens;
    return added;
}

void PagedKVCacheManager::get_block_table(int seq_id, int32_t* block_table, int32_t* seq_len) const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    GAI_CHECK(seq_id >= 0 && seq_id < max_batch_, "Invalid sequence ID");
    const auto& seq = sequences_[seq_id];
    
    for (size_t i = 0; i < seq.block_indices.size(); ++i) {
        block_table[i] = seq.block_indices[i];
    }
    *seq_len = seq.num_tokens;
}

__nv_bfloat16* PagedKVCacheManager::get_k_ptr(int block_idx, int layer, int kv_head, int head_dim) const {
    GAI_CHECK(block_idx >= 0 && block_idx < static_cast<int>(blocks_.size()), "Invalid block index");
    GAI_CHECK(k_pool_, "K pool not allocated");
    
    size_t block_kv_bytes = static_cast<size_t>(head_dim) * block_size_;
    size_t layer_offset = static_cast<size_t>(layer) * blocks_.size() * block_kv_bytes * 2;
    size_t block_offset = static_cast<size_t>(block_idx) * block_kv_bytes;
    size_t head_offset = static_cast<size_t>(kv_head) * block_kv_bytes;
    
    return k_pool_ + (layer_offset + block_offset + head_offset) / sizeof(__nv_bfloat16);
}

__nv_bfloat16* PagedKVCacheManager::get_v_ptr(int block_idx, int layer, int kv_head, int head_dim) const {
    GAI_CHECK(block_idx >= 0 && block_idx < static_cast<int>(blocks_.size()), "Invalid block index");
    GAI_CHECK(v_pool_, "V pool not allocated");
    
    size_t block_kv_bytes = static_cast<size_t>(head_dim) * block_size_;
    size_t layer_offset = static_cast<size_t>(layer) * blocks_.size() * block_kv_bytes * 2;
    size_t block_offset = static_cast<size_t>(block_idx) * block_kv_bytes;
    size_t head_offset = static_cast<size_t>(kv_head) * block_kv_bytes;
    size_t k_pool_size = blocks_.size() * block_kv_bytes;
    
    return v_pool_ + (layer_offset + k_pool_size + block_offset + head_offset) / sizeof(__nv_bfloat16);
}

int PagedKVCacheManager::allocate_block() {
    GAI_CHECK(!free_list_.empty(), "No free blocks");
    int idx = free_list_.back();
    free_list_.pop_back();
    return idx;
}

void PagedKVCacheManager::free_block(int idx) {
    GAI_CHECK(idx >= 0 && idx < static_cast<int>(blocks_.size()), "Invalid block index");
    blocks_[idx] = Block();
    free_list_.push_back(idx);
}

} // namespace cuda_ops
} // namespace gai

#endif // __CUDACC__