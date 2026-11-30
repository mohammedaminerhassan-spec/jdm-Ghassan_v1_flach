#include "inference/kv_cache.h"
#include "core/device.h"

#include <cstring>
#include <limits>
#include <vector>

namespace gai {

KVCache::KVCache(const ModelConfig& cfg, int max_len, Device dev)
    : max_len_(max_len), kv_dim_(0), len_(0),
      pinned_(0), start_(0) {
    GAI_CHECK(max_len > 0 && cfg.num_layers > 0 &&
              cfg.num_kv_heads > 0 && cfg.head_dim() > 0,
              "KVCache: invalid cache geometry");
    const i64 kv_dim64 = static_cast<i64>(cfg.num_kv_heads) * cfg.head_dim();
    GAI_CHECK(kv_dim64 > 0 && kv_dim64 <= std::numeric_limits<int>::max(),
              "KVCache: kv_dim exceeds the supported int range");
    kv_dim_ = static_cast<int>(kv_dim64);
    const int L = cfg.num_layers;
    GAI_CHECK(L <= 100000, "KVCache: implausible layer count");
    layer_to_cache_.assign(static_cast<size_t>(L), -1);
    int kv = 0;
    for (int i = 0; i < L; ++i) {
        bool attention = true;
        if (cfg.arch == ModelConfig::ArchGranite &&
            i < static_cast<int>(cfg.layer_types.size())) {
            attention = cfg.layer_types[static_cast<size_t>(i)] != 0;
        }
        if (attention) {
            layer_to_cache_[static_cast<size_t>(i)] = kv;
            ++kv;
        }
    }
    layers_ = kv;
    const size_t element_bytes = fp16_ ? sizeof(u16) : sizeof(float);
    size_t total_bytes = static_cast<size_t>(layers_);
    auto checked_mul = [&](size_t factor) {
        GAI_CHECK(factor == 0 ||
                  total_bytes <= (std::numeric_limits<size_t>::max)() / factor,
                  "KVCache: total allocation byte count overflow");
        total_bytes *= factor;
    };
    checked_mul(static_cast<size_t>(max_len_));
    checked_mul(static_cast<size_t>(kv_dim_));
    checked_mul(2u);
    checked_mul(element_bytes);
    k_.resize(static_cast<size_t>(layers_));
    v_.resize(static_cast<size_t>(layers_));
    for (int i = 0; i < layers_; ++i) {
        if (fp16_) {
            k_[static_cast<size_t>(i)] = Tensor::zeros({max_len_, kv_dim_}, DType::F16, dev);
            v_[static_cast<size_t>(i)] = Tensor::zeros({max_len_, kv_dim_}, DType::F16, dev);
        } else {
            k_[static_cast<size_t>(i)] = Tensor::zeros({max_len_, kv_dim_}, DType::F32, dev);
            v_[static_cast<size_t>(i)] = Tensor::zeros({max_len_, kv_dim_}, DType::F32, dev);
        }
    }
}

int KVCache::cache_index(int layer) const {
    GAI_CHECK(layer >= 0 && layer < static_cast<int>(layer_to_cache_.size()),
              "KVCache: layer index out of range");
    const int idx = layer_to_cache_[static_cast<size_t>(layer)];
    GAI_CHECK(idx >= 0,
              strfmt("KVCache: layer %d keeps no KV cache (a granite mamba layer)",
                     layer));
    return idx;
}

size_t KVCache::bytes() const {
    size_t n = 0;
    auto accumulate = [&](const Tensor& tensor) {
        const size_t bytes = tensor.nbytes();
        GAI_CHECK(bytes <= (std::numeric_limits<size_t>::max)() - n,
                  "KVCache::bytes: allocation total overflow");
        n += bytes;
    };
    for (const auto& t : k_) accumulate(t);
    for (const auto& t : v_) accumulate(t);
    return n;
}

}
