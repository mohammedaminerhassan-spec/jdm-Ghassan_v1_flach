#pragma once

#include "core/tensor.h"
#include "core/device.h"
#include "model/model.h"

#include <functional>
#include <vector>
#include <memory>

namespace gai {

// RNG state for deterministic recomputation
struct RNGState {
    std::vector<uint64_t> state;  // philox/counter state
    int offset = 0;
};

class GradientCheckpoint {
public:
    // Checkpoint a function: saves inputs + RNG, recomputes during backward
    // fn: (inputs...) -> outputs
    // Returns outputs, registers backward hook for recomputation
    template<typename Fn, typename... Args>
    static auto checkpoint(Fn&& fn, Args&&... args) 
        -> decltype(fn(std::forward<Args>(args)...)) {
        
        // Save inputs and RNG state
        std::vector<Tensor> saved_inputs = {std::forward<Args>(args)...};
        RNGState rng_state = save_rng_state();
        
        // Run forward without grad (but track for recomputation)
        auto outputs = fn(std::forward<Args>(args)...);
        
        // Register backward function that will recompute
        register_backward([fn, saved_inputs = std::move(saved_inputs), rng_state]() mutable {
            restore_rng_state(rng_state);
            // Recompute forward with grad enabled
            return fn(saved_inputs[0], saved_inputs[1] /* ... */);
        });
        
        return outputs;
    }
    
    // Execute all registered backward hooks (call at start of backward pass)
    static void run_backward_hooks();

    // Transformer block checkpointing
    // Saves: input x, position, segment_ids
    // Recomputes: entire block forward during backward
    static Tensor transformer_block_checkpoint(
        const Tensor& x,
        const LayerParams& layer,
        const ModelConfig& cfg,
        const Tensor& pos,
        const Tensor* segment_ids,
        Device dev,
        bool is_granite_mamba);
    
    // Mamba layer checkpointing (if needed)
    static Tensor mamba_layer_checkpoint(
        const Tensor& x,
        const LayerParams& layer,
        const ModelConfig& cfg,
        const Tensor& pos,
        const Tensor* segment_ids,
        Device dev);

    // Enable/disable checkpointing globally
    static void set_enabled(bool on) { s_enabled = on; }
    static bool is_enabled() { return s_enabled; }
    
    // Memory tracking
    static size_t saved_memory_bytes() { return s_saved_bytes; }
    static void reset_memory_stats() { s_saved_bytes = 0; }

private:
    static bool s_enabled;
    static size_t s_saved_bytes;
    
    static RNGState save_rng_state();
    static void restore_rng_state(const RNGState& state);
    
    // Backward hook registration (simplified - in practice integrate with autograd)
    static void register_backward(std::function<void()>&& fn);
    
    // Helper: save tensor to CPU for checkpointing
    static Tensor save_to_cpu(const Tensor& t) {
        if (!t.defined()) return Tensor();
        if (t.device() == Device::CPU) return t.clone();
        Tensor cpu(t.shape(), t.dtype(), Device::CPU);
        device_copy(cpu.data_ptr(), Device::CPU, t.data_ptr(), t.device(), t.nbytes());
        return cpu;
    }
    
    // Helper: restore tensor to device
    static Tensor restore_to_device(const Tensor& t, Device dev) {
        if (!t.defined()) return Tensor();
        if (t.device() == dev) return t;
        Tensor gpu(t.shape(), t.dtype(), dev);
        device_copy(gpu.data_ptr(), dev, t.data_ptr(), Device::CPU, t.nbytes());
        return gpu;
    }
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