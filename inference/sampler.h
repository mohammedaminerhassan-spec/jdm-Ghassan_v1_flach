#pragma once

#include "core/common.h"
#include "core/rng.h"
#include <vector>

namespace gai {

struct SamplingConfig {
    float temperature       = 0.8f;
    int   top_k             = 40;
    float top_p             = 0.92f;
    float min_p             = 0.05f;
    float repetition_penalty= 1.12f;
    int   repetition_window = 128;
    float frequency_penalty = 0.0f;
    float presence_penalty  = 0.0f;
    int   no_repeat_ngram   = 0;
    bool  greedy            = false;
    bool  gpu_fast_sample   = true;
    u64   seed              = 0;


    void validate();
};

class Sampler {
public:
    explicit Sampler(SamplingConfig cfg);

    const SamplingConfig& config() const { return cfg_; }

    i32 sample(float* logits, int vocab, const std::vector<i32>& history);
    // Sample logits after the caller has already applied repetition/frequency penalties.
    // Pass history to apply configured no-repeat-ngram filtering in normal sampler order.
    // Omit history only when no-repeat-ngram is disabled (the GPU fast path).
    i32 sample_preprocessed(float* logits, int vocab,
                            const std::vector<i32>* history = nullptr);

    i32 sample_candidates(const float* vals, const i32* ids, int K);


private:
    void apply_penalties(float* logits, int vocab, const std::vector<i32>& history) const;

    i32 draw_from_scratch();

    SamplingConfig cfg_;
    Rng rng_;
    std::vector<std::pair<float, i32>> scratch_;

    std::vector<double> probs_buf_;
};

}
