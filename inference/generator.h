#pragma once

#include "model/model.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/chat_template.h"
#include "inference/kv_cache.h"
#include "inference/sampler.h"
#include "cuda/cuda_graphs.cuh"
#include <functional>

namespace gai {

struct GenerationConfig {
    int  max_new_tokens = 256;
    int  max_context    = 0;
    std::vector<i32>         stop_tokens;
    std::vector<std::string> stop_strings;
    bool echo_prompt = false;
    bool native_thinking = false;
    SamplingConfig sampling{};
};

struct GenerationStats {
    int    prompt_tokens = 0;
    int    new_tokens    = 0;
    double prefill_sec   = 0;
    double decode_sec    = 0;
    double prefill_tps() const { return prefill_sec > 0 ? prompt_tokens / prefill_sec : 0; }
    double decode_tps()  const { return decode_sec  > 0 ? new_tokens / decode_sec : 0; }
    std::string summary() const;
};

class Generator {
public:
    Generator(Model& model, const Tokenizer& tok, int max_context = 0);

    using StreamFn = std::function<bool(const std::string& piece, i32 token)>;

    void reset();

    void prefill(const std::vector<i32>& tokens, int front_drop = 0,
                 const float* embed_override = nullptr,
                 const int* override_pos = nullptr,
                 int n_override = 0);

    std::vector<i32> generate(const GenerationConfig& cfg, StreamFn on_token = nullptr);

    std::vector<std::pair<i32, float>> top_candidates(int n);

    std::string complete(const std::string& prompt, const GenerationConfig& cfg,
                         StreamFn on_token = nullptr,
                         std::function<void()> after_prefill = nullptr);

    std::string chat(const std::vector<Message>& msgs, const GenerationConfig& cfg,
                     StreamFn on_token = nullptr,
                     std::function<void()> after_prefill = nullptr,
                     bool thinking = false,
                     std::string* reasoning_out = nullptr);

    std::string complete_multimodal(const std::string& prompt,
                                    const float* visual_embeds,
                                    int num_visual_tokens,
                                    const GenerationConfig& cfg,
                                    StreamFn on_token = nullptr,
                                    std::function<void()> after_prefill = nullptr);

    std::string chat_multimodal(const std::vector<Message>& msgs,
                                const float* visual_embeds,
                                int num_visual_tokens,
                                const GenerationConfig& cfg,
                                StreamFn on_token = nullptr,
                                std::function<void()> after_prefill = nullptr,
                                bool thinking = false,
                                std::string* reasoning_out = nullptr);

    double score_tokens(const std::vector<i32>& tokens, const std::vector<u8>* mask = nullptr,
                        i64* out_ntok = nullptr,
                        const std::vector<i32>* segment_ids = nullptr);

    const GenerationStats& stats() const { return stats_; }
    KVCache& cache() { return cache_; }
    int context_used() const { return cache_.length(); }
    int vocab_size() const { return model_.config().vocab_size; }
    u64 tokenizer_fingerprint() const { return tok_.fingerprint(); }
    bool has_attention_layers() const;

private:

    float* decode_step(i32 token, int position,
                       const float* token_embed = nullptr);

    float* decode_step_logits(i32 token, int position,
                              const float* token_embed = nullptr);

    void decode_mamba_layer(int layer_index, const float* x_in, float* out);
    void forward_prefill(const std::vector<i32>& tokens, int start_pos,
                           const float* embed_override = nullptr,
                           const int* override_pos = nullptr,
                           int n_override = 0,
                           int position_offset = 0,
                           bool produce_logits = true);

    static constexpr int FAST_TOPK_MAX = 128;
    static constexpr int FAST_HIST_MAX = 2048;

    static constexpr size_t HIST_MAX = 8192;
    void push_history(i32 tok) {
        if (history_.size() >= HIST_MAX)
            history_.erase(history_.begin(),
                           history_.begin() + (history_.size() - HIST_MAX + 1));
        history_.push_back(tok);
    }

    Model&           model_;
    const Tokenizer& tok_;
    KVCache          cache_;
    int              max_context_;
    Device           expected_device_ = Device::CPU;

    int64_t          absolute_pos_ = 0;

    Tensor x_, xb_, q_, k_, v_, qkv_, attn_, proj_, gate_, up_, act_, logits_dev_, scores_;
    Tensor tok_dev_, pos_dev_;
    Tensor hlast_;
    Tensor topk_vals_dev_, topk_ids_dev_;
    std::vector<float> topk_vals_host_;
    std::vector<i32>   topk_ids_host_;

    Tensor moe_gate_, moe_up_, moe_act_;

    struct MambaState {
        std::vector<float> conv_host;
        std::vector<float> ssm_host;
        Tensor conv_dev;
        Tensor ssm_dev;
    };
    std::vector<MambaState> mamba_states_;
    bool mamba_states_ready_ = false;
    bool last_stop_string_hit_ = false;

    Tensor mamba_proj_dev_;
    Tensor mamba_norm_dev_;
    std::vector<float> mamba_proj_host_;
    std::vector<float> mamba_normed_host_;
    std::vector<float> mamba_bc_out_host_;
    std::vector<float> mamba_y_host_;
    std::vector<std::vector<float>> mamba_host_conv_w_;
    std::vector<std::vector<float>> mamba_host_conv_b_;
    std::vector<std::vector<float>> mamba_host_dt_bias_;
    std::vector<std::vector<float>> mamba_host_a_log_;
    std::vector<std::vector<float>> mamba_host_D_;
    std::vector<std::vector<float>> mamba_host_norm_;

    std::vector<float> logits_host_;
    std::vector<i32>   history_;
    GenerationStats    stats_;

    // CUDA Graph capture for fast decode (Groq-style)
    #ifdef GAI_CUDA
    std::unique_ptr<cuda::CudaGraphRunner> cudagraph_;
    #else
    struct CudaGraphRunnerStub { bool is_ready() const { return false; } };
    std::unique_ptr<CudaGraphRunnerStub> cudagraph_;
    #endif
    bool cudagraph_captured_ = false;
    bool cudagraph_enabled_ = true;

    void maybe_capture_cudagraph();
    void replay_cudagraph(i32 token, int position);
};

}
