#include "training/grad_checkpoint.h"
#include "core/ops.h"
#include "core/device.h"
#include "core/rng.h"
#include "model/model.h"

#include <mutex>
#include <stack>

namespace gai {

bool GradientCheckpoint::s_enabled = false;
size_t GradientCheckpoint::s_saved_bytes = 0;

// Simplified backward hook stack (in production, integrate with autograd engine)
static std::mutex g_bwd_mutex;
static std::stack<std::function<void()>> g_backward_hooks;

RNGState GradientCheckpoint::save_rng_state() {
    RNGState state;
    // Save CUDA RNG state (philox)
    // In practice, use cudaRNGGetState / curandGetState
    // For now, save host RNG
    state.state = Rng::global_state();
    return state;
}

void GradientCheckpoint::restore_rng_state(const RNGState& state) {
    Rng::set_global_state(state.state);
}

void GradientCheckpoint::register_backward(std::function<void()>&& fn) {
    std::lock_guard<std::mutex> lock(g_bwd_mutex);
    g_backward_hooks.push(std::move(fn));
}

// Called during backward pass to execute recomputation
void GradientCheckpoint::run_backward_hooks() {
    std::lock_guard<std::mutex> lock(g_bwd_mutex);
    while (!g_backward_hooks.empty()) {
        g_backward_hooks.top()();
        g_backward_hooks.pop();
    }
}

Tensor GradientCheckpoint::transformer_block_checkpoint(
    const Tensor& x,
    const LayerParams& layer,
    const ModelConfig& cfg,
    const Tensor& pos,
    const Tensor* segment_ids,
    Device dev,
    bool is_granite_mamba) {
    if (!s_enabled) return Tensor();
    GAI_FAIL("GradientCheckpoint::transformer_block_checkpoint: activation recomputation "
             "is not implemented. Disable activation_checkpointing (set ckpt_segments<=1) "
             "or implement recomputation in training/grad_checkpoint.cpp.");
}

Tensor GradientCheckpoint::mamba_layer_checkpoint(
    const Tensor& x,
    const LayerParams& layer,
    const ModelConfig& cfg,
    const Tensor& pos,
    const Tensor* segment_ids,
    Device dev) {
    if (!s_enabled) return Tensor();
    GAI_FAIL("GradientCheckpoint::mamba_layer_checkpoint: activation recomputation "
             "is not implemented. Disable activation_checkpointing (set ckpt_segments<=1) "
             "or implement recomputation in training/grad_checkpoint.cpp.");
}

// Specialized checkpoint for attention + FFN/MoE + Mamba sub-blocks
// This is more granular and saves more memory
struct BlockCheckpoint {
    // Attention sub-block
    static Tensor attention_checkpoint(
        const Tensor& x, const LayerParams& layer,
        const ModelConfig& cfg, const Tensor& pos,
        const Tensor* segment_ids, Device dev);
    
    // FFN/MoE sub-block
    static Tensor ffn_checkpoint(
        const Tensor& x, const LayerParams& layer,
        const ModelConfig& cfg, Device dev);
    
    // Mamba sub-block
    static Tensor mamba_checkpoint(
        const Tensor& x, const LayerParams& layer,
        const ModelConfig& cfg, const Tensor& pos,
        const Tensor* segment_ids, Device dev);
};

} // namespace gai