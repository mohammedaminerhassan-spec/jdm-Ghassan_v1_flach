#pragma once

#include "core/tensor.h"
#include "core/device.h"
#include "model/model.h"

#include <functional>
#include <vector>
#include <memory>

namespace gai {

// NOTE (stub): Gradient checkpointing / activation recomputation is NOT implemented.
// s_enabled defaults to false; the trainer uses micro-batch segments (ckpt_segments)
// instead of true recomputation. If s_enabled is set to true, transformer_block_checkpoint
// and mamba_layer_checkpoint will GAI_FAIL rather than silently returning an empty tensor.
// Implement recomputation here before enabling checkpointing.

// RNG state for deterministic recomputation
struct RNGState {
    std::vector<uint64_t> state;  // philox/counter state
    int offset = 0;
};

class GradientCheckpoint {
public:
    static bool s_enabled;
    static size_t s_saved_bytes;

    static void set_enabled(bool on) { s_enabled = on; }
    static bool is_enabled() { return s_enabled; }
    
    static size_t saved_memory_bytes() { return s_saved_bytes; }
    static void reset_memory_stats() { s_saved_bytes = 0; }

    // Transformer block checkpointing — unimplemented stub; GAI_FAILs when s_enabled.
    static Tensor transformer_block_checkpoint(
        const Tensor& x,
        const LayerParams& layer,
        const ModelConfig& cfg,
        const Tensor& pos,
        const Tensor* segment_ids,
        Device dev,
        bool is_granite_mamba);
    
    // Mamba layer checkpointing — unimplemented stub; GAI_FAILs when s_enabled.
    static Tensor mamba_layer_checkpoint(
        const Tensor& x,
        const LayerParams& layer,
        const ModelConfig& cfg,
        const Tensor& pos,
        const Tensor* segment_ids,
        Device dev);

private:
    static void run_backward_hooks();
    static RNGState save_rng_state();
    static void restore_rng_state(const RNGState& state);
    static void register_backward(std::function<void()>&& fn);
    static Tensor save_to_cpu(const Tensor& t);
    static Tensor restore_to_device(const Tensor& t, Device dev);
};

// RAII guard for checkpointing context
class CheckpointContext {
public:
    explicit CheckpointContext(bool enabled = true) : prev_enabled_(GradientCheckpoint::is_enabled()) {
        GradientCheckpoint::set_enabled(enabled);
    }
    ~CheckpointContext() {
        GradientCheckpoint::set_enabled(prev_enabled_);
    }
private:
    bool prev_enabled_;
};

} // namespace gai