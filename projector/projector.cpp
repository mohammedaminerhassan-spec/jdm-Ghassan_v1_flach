#include "projector/projector.h"
#include "projector/image_video_loader.h"
#include "core/ops.h"
#include "core/device.h"
#include "format/gguf_codec.h"

#ifdef GAI_CUDA
#include "cuda/cuda_utils.h"
#endif

#ifdef GAI_OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <iostream>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <vector>

#if defined(_MSC_VER) || defined(__MINGW32__)
#include <malloc.h>
#define gai_aligned_alloc(alignment, size) _aligned_malloc((size), (alignment))
#define gai_aligned_free(ptr) _aligned_free(ptr)
#else
#include <stdlib.h>
static inline void* gai_aligned_alloc(size_t alignment, size_t size) {
    void* ptr = nullptr;
    if (posix_memalign(&ptr, alignment, size) != 0) return nullptr;
    return ptr;
}
#define gai_aligned_free(ptr) free(ptr)
#endif

namespace gai {

namespace {

void linear_bias(Device dev, const float* x, const float* w, const float* b,
                 float* y, int M, int K, int N) {
    ops::linear_forward(dev, x, w, y, M, K, N);
    if (b) ops::add_bias(dev, b, y, M, N);
}

bool has_shape(const Tensor& t, i64 n) {
    return t.defined() && t.numel() == n;
}

bool valid_vision_config(const VisionConfig& cfg) {
    if (cfg.image_size <= 0 || cfg.image_size > 8192 ||
        cfg.patch_size <= 0 || cfg.patch_size > cfg.image_size ||
        cfg.image_size % cfg.patch_size != 0 ||
        cfg.dim <= 0 || cfg.dim > 8192 ||
        cfg.layers < 0 || cfg.layers > 64 ||
        cfg.heads <= 0 || cfg.heads > 256 || cfg.dim % cfg.heads != 0 ||
        cfg.mlp_ratio <= 0 || cfg.mlp_ratio > 64 ||
        cfg.out_dim <= 0 || cfg.out_dim > 8192 ||
        cfg.proj_hidden < 0 || cfg.proj_hidden > 16384 ||
        cfg.channels != 3 ||
        cfg.max_frames <= 0 || cfg.max_frames > 4096)
        return false;

    const u64 side = static_cast<u64>(cfg.image_size / cfg.patch_size);
    const u64 patch_count = side * side;
    const u64 dim = static_cast<u64>(cfg.dim);
    const u64 hidden = dim * static_cast<u64>(cfg.mlp_ratio);
    const u64 inter = static_cast<u64>(cfg.proj_hidden > 0 ? cfg.proj_hidden : cfg.out_dim);
    if (patch_count == 0 || patch_count > 65536 ||
        patch_count * dim > (1ull << 28) ||
        patch_count * patch_count * static_cast<u64>(cfg.heads) > (1ull << 28) ||
        3ull * dim * dim > (1ull << 28) ||
        hidden * dim > (1ull << 28) ||
        inter * dim > (1ull << 28) ||
        static_cast<u64>(cfg.out_dim) * inter > (1ull << 28))
        return false;
    if (cfg.spatial_pool && (side % 2u) != 0u) return false;
    return true;
}

}

VisionWorkspace::VisionWorkspace(size_t capacity_bytes) {
    constexpr size_t kAlignment = 64;
    if (capacity_bytes == 0) return;
    if (capacity_bytes > (std::numeric_limits<size_t>::max)() - (kAlignment - 1))
        return;
    const size_t rounded_bytes =
        (capacity_bytes + (kAlignment - 1)) & ~(kAlignment - 1);
    capacity_ = rounded_bytes / sizeof(float);
    buffer_ = static_cast<float*>(gai_aligned_alloc(kAlignment, rounded_bytes));
    if (!buffer_) capacity_ = 0;
    offset_ = 0;
}

VisionWorkspace::~VisionWorkspace() {
    for (float* p : overflow_) {
        if (p) gai_aligned_free(p);
    }
    overflow_.clear();
    if (buffer_) {
        gai_aligned_free(buffer_);
        buffer_ = nullptr;
    }
}

float* VisionWorkspace::alloc(size_t num_floats) {
    if (num_floats == 0 ||
        num_floats > (std::numeric_limits<size_t>::max)() / sizeof(float) ||
        num_floats > (std::numeric_limits<size_t>::max)() - 15)
        return nullptr;

    const size_t aligned_floats = (num_floats + 15) & ~static_cast<size_t>(15);
    if (buffer_ && offset_ <= capacity_ &&
        aligned_floats <= capacity_ - offset_) {
        float* ptr = buffer_ + offset_;
        offset_ += aligned_floats;
        return ptr;
    }

    const size_t bytes = num_floats * sizeof(float);
    if (bytes > (std::numeric_limits<size_t>::max)() - 63) return nullptr;
    const size_t aligned_bytes = (bytes + 63) & ~static_cast<size_t>(63);
    float* p = static_cast<float*>(gai_aligned_alloc(64, aligned_bytes));
    if (p) overflow_.push_back(p);
    return p;
}

std::vector<std::string> VisionTower::weight_names(const VisionConfig& cfg) {
    std::vector<std::string> names;
    names.push_back("vision.patch_embed.weight");
    names.push_back("vision.pos_embed.weight");
    names.push_back("vision.time_embed.weight");
    names.push_back("vision.post_ln.weight");
    names.push_back("vision.post_ln.bias");
    for (int i = 0; i < cfg.layers; ++i) {
        const std::string p = "vision.layers." + std::to_string(i) + ".";
        names.push_back(p + "norm1.weight");
        names.push_back(p + "norm1.bias");
        names.push_back(p + "qkv.weight");
        names.push_back(p + "qkv.bias");
        names.push_back(p + "proj.weight");
        names.push_back(p + "proj.bias");
        names.push_back(p + "norm2.weight");
        names.push_back(p + "norm2.bias");
        names.push_back(p + "fc1.weight");
        names.push_back(p + "fc1.bias");
        names.push_back(p + "fc2.weight");
        names.push_back(p + "fc2.bias");
    }
    names.push_back("vision.projector.weight");
    names.push_back("vision.projector.bias");
    if (cfg.proj_hidden > 0) {
        names.push_back("vision.projector.2.weight");
        names.push_back("vision.projector.2.bias");
    }
    return names;
}

VisionTower::VisionTower(VisionConfig cfg, const std::map<std::string, Tensor>& weights, Device dev)
    : cfg_(cfg), dev_(Device::CPU), workspace_(64ULL << 20) {
    if (!valid_vision_config(cfg_)) return;

    auto get = [&](const std::string& n, Tensor* dst) {
        auto it = weights.find(n);
        if (it == weights.end()) return false;
        if (!it->second.defined()) return false;
        *dst = it->second;
        return true;
    };

    if (!get("vision.patch_embed.weight", &patch_embed_)) return;
    if (!get("vision.pos_embed.weight", &pos_embed_)) return;
    get("vision.time_embed.weight", &time_embed_);
    if (!get("vision.post_ln.weight", &post_ln_)) return;
    get("vision.post_ln.bias", &post_ln_b_);

    norm1_.resize(static_cast<size_t>(cfg_.layers));
    norm2_.resize(static_cast<size_t>(cfg_.layers));
    qkv_.resize(static_cast<size_t>(cfg_.layers));
    proj_.resize(static_cast<size_t>(cfg_.layers));
    fc1_.resize(static_cast<size_t>(cfg_.layers));
    fc2_.resize(static_cast<size_t>(cfg_.layers));
    norm1_b_.resize(static_cast<size_t>(cfg_.layers));
    norm2_b_.resize(static_cast<size_t>(cfg_.layers));
    qkv_b_.resize(static_cast<size_t>(cfg_.layers));
    proj_b_.resize(static_cast<size_t>(cfg_.layers));
    fc1_b_.resize(static_cast<size_t>(cfg_.layers));
    fc2_b_.resize(static_cast<size_t>(cfg_.layers));

    for (int i = 0; i < cfg_.layers; ++i) {
        const size_t k = static_cast<size_t>(i);
        const std::string p = "vision.layers." + std::to_string(i) + ".";
        const bool ok =
            get(p + "norm1.weight", &norm1_[k]) &&
            get(p + "norm1.bias", &norm1_b_[k]) &&
            get(p + "qkv.weight", &qkv_[k]) &&
            get(p + "qkv.bias", &qkv_b_[k]) &&
            get(p + "proj.weight", &proj_[k]) &&
            get(p + "proj.bias", &proj_b_[k]) &&
            get(p + "norm2.weight", &norm2_[k]) &&
            get(p + "norm2.bias", &norm2_b_[k]) &&
            get(p + "fc1.weight", &fc1_[k]) &&
            get(p + "fc1.bias", &fc1_b_[k]) &&
            get(p + "fc2.weight", &fc2_[k]) &&
            get(p + "fc2.bias", &fc2_b_[k]);
        if (!ok) return;
    }

    if (!get("vision.projector.weight", &proj_w_)) return;
    if (!get("vision.projector.bias", &proj_bias_)) return;
    if (cfg_.proj_hidden > 0) {
        if (!get("vision.projector.2.weight", &proj2_w_)) return;
        if (!get("vision.projector.2.bias", &proj2_bias_)) return;
    }

    const i64 D = cfg_.dim;
    const i64 P = cfg_.n_patches();
    const i64 hidden = cfg_.mlp_hidden();
    const i64 O = cfg_.out_dim;
    const i64 inter = (cfg_.proj_hidden > 0) ? cfg_.proj_hidden : O;

    if (!has_shape(patch_embed_, D * cfg_.patch_dim())) return;
    if (!has_shape(pos_embed_, P * D)) return;
    if (!has_shape(post_ln_, D)) return;
    if (post_ln_b_.defined() && !has_shape(post_ln_b_, D)) return;
    if (time_embed_.defined() &&
        !has_shape(time_embed_, static_cast<i64>(cfg_.max_frames) * D))
        return;
    if (!has_shape(proj_w_, inter * D)) return;
    if (!has_shape(proj_bias_, inter)) return;

    for (int i = 0; i < cfg_.layers; ++i) {
        const size_t k = static_cast<size_t>(i);
        if (!has_shape(norm1_[k], D) || !has_shape(norm1_b_[k], D)) return;
        if (!has_shape(qkv_[k], 3 * D * D) || !has_shape(qkv_b_[k], 3 * D)) return;
        if (!has_shape(proj_[k], D * D) || !has_shape(proj_b_[k], D)) return;
        if (!has_shape(norm2_[k], D) || !has_shape(norm2_b_[k], D)) return;
        if (!has_shape(fc1_[k], hidden * D) || !has_shape(fc1_b_[k], hidden)) return;
        if (!has_shape(fc2_[k], D * hidden) || !has_shape(fc2_b_[k], D)) return;
    }

    if (cfg_.proj_hidden > 0) {
        if (!has_shape(proj2_w_, O * inter)) return;
        if (!has_shape(proj2_bias_, O)) return;
    }

    valid_ = true;
    if (dev != Device::CPU) {
        to(dev);
    }
}

void VisionTower::to(Device dev) {
#ifndef GAI_CUDA
    if (dev == Device::CUDA) {
        log_warn("[vision] CUDA support not compiled into this binary; keeping vision tower on CPU");
        return;
    }
#endif
    if (dev_ == dev) return;
    dev_ = dev;

    auto move_t = [dev](Tensor& t) {
        if (t.defined() && t.device() != dev) t = t.to(dev);
    };
    move_t(patch_embed_);
    move_t(pos_embed_);
    move_t(time_embed_);
    move_t(post_ln_);
    move_t(post_ln_b_);
    for (size_t i = 0; i < norm1_.size(); ++i) {
        move_t(norm1_[i]);  move_t(norm1_b_[i]);
        move_t(qkv_[i]);    move_t(qkv_b_[i]);
        move_t(proj_[i]);   move_t(proj_b_[i]);
        move_t(norm2_[i]);  move_t(norm2_b_[i]);
        move_t(fc1_[i]);    move_t(fc1_b_[i]);
        move_t(fc2_[i]);    move_t(fc2_b_[i]);
    }
    move_t(proj_w_);
    move_t(proj_bias_);
    move_t(proj2_w_);
    move_t(proj2_bias_);
}

void VisionTower::apply_spatial_pooling(const float* in_patches, float* out_pooled, int num_patches) const {
    const int D = cfg_.dim;
    const int S = cfg_.patches_per_side();
    if (!cfg_.spatial_pool || S % 2 != 0 || num_patches != S * S) {
        device_copy(out_pooled, dev_, in_patches, dev_,
                    static_cast<size_t>(num_patches) * D * sizeof(float));
        return;
    }
    ops::vit_spatial_pool_2x2(dev_, in_patches, out_pooled, S, D);
}

void VisionTower::encode_patches_tensor(const float* pixels, Tensor& out) const {
    GAI_CHECK(valid_ && pixels != nullptr,
              "VisionTower::encode_patches_tensor requires a valid model and non-null pixels");
    const int P      = cfg_.n_patches();
    const int D      = cfg_.dim;
    const int pd     = cfg_.patch_dim();
    const int ps     = cfg_.patch_size;
    const int C      = cfg_.channels;
    const int H      = cfg_.heads;
    const int hd     = cfg_.head_dim();
    const int hidden = cfg_.mlp_hidden();

    Tensor pixels_dev;
    const float* pix_ptr = pixels;
    if (dev_ == Device::CUDA) {
#ifdef GAI_CUDA
        if (!cuda::is_device_memory(pixels)) {
            const i64 pix_n = static_cast<i64>(C) * cfg_.image_size * cfg_.image_size;
            pixels_dev = Tensor::empty({pix_n}, DType::F32, Device::CUDA);
            device_copy(pixels_dev.f32(), Device::CUDA, pixels, Device::CPU,
                        static_cast<size_t>(pix_n) * sizeof(float));
            pix_ptr = pixels_dev.f32();
        }
#endif
    }

    Tensor patches_t  = Tensor::empty({static_cast<i64>(P), pd}, DType::F32, dev_);
    Tensor x_t        = Tensor::empty({static_cast<i64>(P), D}, DType::F32, dev_);
    Tensor h_t        = Tensor::empty({static_cast<i64>(P), D}, DType::F32, dev_);
    Tensor qkv_t      = Tensor::empty({static_cast<i64>(P), 3 * D}, DType::F32, dev_);
    Tensor ctx_t      = Tensor::empty({static_cast<i64>(P), D}, DType::F32, dev_);
    Tensor proj_out_t = Tensor::empty({static_cast<i64>(P), D}, DType::F32, dev_);
    Tensor mlp_t      = Tensor::empty({static_cast<i64>(P), hidden}, DType::F32, dev_);
    Tensor scores_t   = Tensor::empty({static_cast<i64>(H), P, P}, DType::F32, dev_);

    float* patches  = patches_t.f32();
    float* x        = x_t.f32();
    float* h        = h_t.f32();
    float* qkv      = qkv_t.f32();
    float* ctx      = ctx_t.f32();
    float* proj_out = proj_out_t.f32();
    float* mlp      = mlp_t.f32();
    float* scores   = scores_t.f32();

    ops::vit_extract_patches(dev_, pix_ptr, patches, cfg_.image_size, ps, C);
    linear_bias(dev_, patches, patch_embed_.f32(), nullptr, x, P, pd, D);
    ops::add_inplace(dev_, x, pos_embed_.f32(), static_cast<i64>(P) * D);

    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    for (int l = 0; l < cfg_.layers; ++l) {
        const size_t k = static_cast<size_t>(l);
        ops::layernorm_forward(dev_, x, norm1_[k].f32(), norm1_b_[k].f32(), h, P, D, 1e-5f);
        linear_bias(dev_, h, qkv_[k].f32(), qkv_b_[k].f32(), qkv, P, D, 3 * D);
        ops::vit_attention_forward(dev_, qkv, scores, ctx, P, H, hd, scale);
        linear_bias(dev_, ctx, proj_[k].f32(), proj_b_[k].f32(), proj_out, P, D, D);
        ops::add_inplace(dev_, x, proj_out, static_cast<i64>(P) * D);

        ops::layernorm_forward(dev_, x, norm2_[k].f32(), norm2_b_[k].f32(), h, P, D, 1e-5f);
        linear_bias(dev_, h, fc1_[k].f32(), fc1_b_[k].f32(), mlp, P, D, hidden);
        ops::gelu_forward(dev_, mlp, mlp, static_cast<i64>(P) * hidden);
        linear_bias(dev_, mlp, fc2_[k].f32(), fc2_b_[k].f32(), proj_out, P, hidden, D);
        ops::add_inplace(dev_, x, proj_out, static_cast<i64>(P) * D);
    }

    out = Tensor::empty({static_cast<i64>(P), D}, DType::F32, dev_);
    ops::layernorm_forward(dev_, x, post_ln_.f32(),
                           post_ln_b_.defined() ? post_ln_b_.f32() : nullptr,
                           out.f32(), P, D, 1e-5f);
}

void VisionTower::encode_patches(const float* pixels, std::vector<float>& out) const {
    out.clear();
    GAI_CHECK(valid_ && pixels != nullptr,
              "VisionTower::encode_patches requires a valid model and non-null pixels");
    Tensor patches_dev;
    encode_patches_tensor(pixels, patches_dev);
    const size_t n = static_cast<size_t>(patches_dev.numel());
    out.resize(n);
    device_copy(out.data(), Device::CPU, patches_dev.f32(), dev_, n * sizeof(float));
}

void VisionTower::encode_pooled_features(const float* pixels, Tensor& out_pooled) const {
    out_pooled = Tensor();
    GAI_CHECK(valid_ && pixels != nullptr,
              "VisionTower::encode_pooled_features requires a valid model and non-null pixels");
    const u64 pooled_elements = static_cast<u64>(cfg_.pooled_patches()) *
                               static_cast<u64>(cfg_.dim);
    GAI_CHECK(pooled_elements > 0 && pooled_elements <= (1ull << 28),
              "VisionTower::encode_pooled_features output exceeds 1 GiB");
    Tensor patches_dev;
    encode_patches_tensor(pixels, patches_dev);
    const int P_out = cfg_.pooled_patches();
    const int D = cfg_.dim;
    out_pooled = Tensor::empty({static_cast<i64>(P_out), D}, DType::F32, dev_);
    apply_spatial_pooling(patches_dev.f32(), out_pooled.f32(), cfg_.n_patches());
}

void VisionTower::encode_video_pooled_features(const std::vector<const float*>& frames_chw, Tensor& out_pooled) const {
    out_pooled = Tensor();
    if (frames_chw.empty()) return;
    GAI_CHECK(valid_ && frames_chw.size() <= static_cast<size_t>(cfg_.max_frames),
              "VisionTower::encode_video_pooled_features received invalid frame count");
    for (const float* frame : frames_chw)
        GAI_CHECK(frame != nullptr, "VisionTower::encode_video_pooled_features received a null frame");
    const int F = static_cast<int>(frames_chw.size());
    const int P_out = cfg_.pooled_patches();
    const int P_all = cfg_.n_patches();
    const int D     = cfg_.dim;
    const u64 output_elements = static_cast<u64>(F) *
                                static_cast<u64>(P_out) *
                                static_cast<u64>(D);
    GAI_CHECK(output_elements > 0 && output_elements <= (1ull << 28),
              "VisionTower::encode_video_pooled_features output exceeds 1 GiB");
    const float* te = time_embed_.defined() ? time_embed_.f32() : nullptr;

    out_pooled = Tensor::empty({static_cast<i64>(F) * P_out, D}, DType::F32, dev_);
    for (int f = 0; f < F; ++f) {
        Tensor frame_patches;
        encode_patches_tensor(frames_chw[static_cast<size_t>(f)], frame_patches);
        if (te) {
            const int ti = std::min(f, cfg_.max_frames - 1);
            const float* t_vec = te + static_cast<size_t>(ti) * D;
            ops::add_bias(dev_, t_vec, frame_patches.f32(), P_all, D);
        }
        float* dst = out_pooled.f32() + static_cast<size_t>(f) * P_out * D;
        apply_spatial_pooling(frame_patches.f32(), dst, P_all);
    }
}

void VisionTower::encode_tensor(const float* pixels, Tensor& out) const {
    out = Tensor();
    GAI_CHECK(valid_ && pixels != nullptr,
              "VisionTower::encode_tensor requires a valid model and non-null pixels");
    Tensor pooled;
    encode_pooled_features(pixels, pooled);
    const int P_out = cfg_.pooled_patches();
    const int O = cfg_.out_dim;
    out = Tensor::empty({static_cast<i64>(P_out), O}, DType::F32, dev_);
    forward_projector(dev_, pooled.f32(), out.f32(), P_out);
}

void VisionTower::encode_video_tensor(const std::vector<const float*>& frames_chw, Tensor& out) const {
    out = Tensor();
    if (frames_chw.empty()) return;
    GAI_CHECK(valid_ && frames_chw.size() <= static_cast<size_t>(cfg_.max_frames),
              "VisionTower::encode_video_tensor received invalid frame count");
    const u64 total_tokens64 =
        static_cast<u64>(frames_chw.size()) * static_cast<u64>(cfg_.pooled_patches());
    GAI_CHECK(total_tokens64 > 0 &&
              total_tokens64 <= static_cast<u64>(std::numeric_limits<int>::max()) &&
              total_tokens64 * static_cast<u64>(cfg_.out_dim) <= (1ull << 28),
              "VisionTower::encode_video_tensor token/output size exceeds safe bounds");
    const int F = static_cast<int>(frames_chw.size());
    for (const float* frame : frames_chw)
        GAI_CHECK(frame != nullptr, "VisionTower::encode_video_tensor received a null frame");
    Tensor pooled;
    encode_video_pooled_features(frames_chw, pooled);
    const int total_tokens = F * cfg_.pooled_patches();
    const int O = cfg_.out_dim;
    out = Tensor::empty({static_cast<i64>(total_tokens), O}, DType::F32, dev_);
    forward_projector(dev_, pooled.f32(), out.f32(), total_tokens);
}

void VisionTower::encode(const float* pixels, std::vector<float>& out) const {
    Tensor out_t;
    encode_tensor(pixels, out_t);
    const size_t n = static_cast<size_t>(out_t.numel());
    out.resize(n);
    device_copy(out.data(), Device::CPU, out_t.f32(), dev_, n * sizeof(float));
}

void VisionTower::encode_video(const std::vector<const float*>& frames_chw, std::vector<float>& out) const {
    out.clear();
    if (frames_chw.empty()) return;
    Tensor out_t;
    encode_video_tensor(frames_chw, out_t);
    const size_t n = static_cast<size_t>(out_t.numel());
    out.resize(n);
    device_copy(out.data(), Device::CPU, out_t.f32(), dev_, n * sizeof(float));
}

bool VisionTower::encode_image_file(const std::string& path, std::vector<float>& out) const {
    out.clear();
    if (!valid_) return false;
    ImageBuffer img = load_image_any(path, cfg_.image_size, cfg_.image_size);
    if (!img.valid) return false;
    encode(img.chw_data.data(), out);
    return true;
}

bool VisionTower::encode_video_file(const std::string& path, int max_frames, std::vector<float>& out) const {
    out.clear();
    if (!valid_ || max_frames <= 0 || max_frames > cfg_.max_frames) return false;
    VideoBuffer vid = load_video_any(path, max_frames, cfg_.image_size, cfg_.image_size);
    if (!vid.valid || vid.frames.empty()) return false;
    std::vector<const float*> ptrs;
    ptrs.reserve(vid.frames.size());
    for (const auto& f : vid.frames) ptrs.push_back(f.data());
    encode_video(ptrs, out);
    return true;
}

void VisionTower::forward_projector(Device dev, const float* in_features, float* out_tokens, int num_tokens) const {
    GAI_CHECK(valid_ && in_features && out_tokens && num_tokens > 0,
              "VisionTower::forward_projector requires valid model, pointers and positive token count");
    GAI_CHECK(static_cast<u64>(num_tokens) * static_cast<u64>(cfg_.out_dim) <= (1ull << 28),
              "VisionTower::forward_projector output exceeds 1 GiB");
    const int D = cfg_.dim;
    const int O = cfg_.out_dim;
    const int inter = (cfg_.proj_hidden > 0) ? cfg_.proj_hidden : O;

    Tensor pw1 = proj_w_.device() == dev ? proj_w_ : proj_w_.to(dev);
    Tensor pb1 = proj_bias_.device() == dev ? proj_bias_ : proj_bias_.to(dev);

    if (cfg_.proj_hidden > 0) {
        Tensor pw2 = proj2_w_.device() == dev ? proj2_w_ : proj2_w_.to(dev);
        Tensor pb2 = proj2_bias_.device() == dev ? proj2_bias_ : proj2_bias_.to(dev);

        if (dev == Device::CUDA) {
            Tensor in_dev;
            const float* in_ptr = in_features;
#ifdef GAI_CUDA
            if (!cuda::is_device_memory(in_features)) {
                in_dev = Tensor({static_cast<i64>(num_tokens) * D}, DType::F32, Device::CUDA);
                device_copy(in_dev.f32(), Device::CUDA, in_features, Device::CPU,
                            sizeof(float) * static_cast<size_t>(num_tokens) * D);
                in_ptr = in_dev.f32();
            }
#endif
            Tensor tmp_dev = Tensor::empty({static_cast<i64>(num_tokens) * inter}, DType::F32, Device::CUDA);
            linear_bias(Device::CUDA, in_ptr, pw1.f32(), pb1.defined() ? pb1.f32() : nullptr,
                        tmp_dev.f32(), num_tokens, D, inter);
            ops::gelu_forward(Device::CUDA, tmp_dev.f32(), tmp_dev.f32(), static_cast<i64>(num_tokens) * inter);
#ifdef GAI_CUDA
            const bool out_is_dev = cuda::is_device_memory(out_tokens);
#else
            const bool out_is_dev = false;
#endif
            if (out_is_dev) {
                linear_bias(Device::CUDA, tmp_dev.f32(), pw2.f32(), pb2.defined() ? pb2.f32() : nullptr,
                            out_tokens, num_tokens, inter, O);
            } else {
                Tensor out_dev = Tensor::empty({static_cast<i64>(num_tokens) * O}, DType::F32, Device::CUDA);
                linear_bias(Device::CUDA, tmp_dev.f32(), pw2.f32(), pb2.defined() ? pb2.f32() : nullptr,
                            out_dev.f32(), num_tokens, inter, O);
                device_copy(out_tokens, Device::CPU, out_dev.f32(), Device::CUDA,
                            sizeof(float) * static_cast<size_t>(num_tokens) * O);
            }
        } else {
            std::vector<float> tmp(static_cast<size_t>(num_tokens) * inter);
            linear_bias(Device::CPU, in_features, pw1.f32(), pb1.defined() ? pb1.f32() : nullptr,
                        tmp.data(), num_tokens, D, inter);
            ops::gelu_forward(Device::CPU, tmp.data(), tmp.data(), static_cast<i64>(num_tokens) * inter);
            linear_bias(Device::CPU, tmp.data(), pw2.f32(), pb2.defined() ? pb2.f32() : nullptr,
                        out_tokens, num_tokens, inter, O);
        }
    } else {
        linear_bias(dev, in_features, pw1.f32(), pb1.defined() ? pb1.f32() : nullptr,
                    out_tokens, num_tokens, D, O);
    }
}

void VisionTower::projector_forward_train(const float* in_features, int num_tokens,
                                          float* out_tokens, float* saved_h1, float* saved_act) const {
    const int D = cfg_.dim;
    const int O = cfg_.out_dim;
    const int inter = cfg_.proj_hidden;

    Tensor pw1 = proj_w_.device() == Device::CPU ? proj_w_ : proj_w_.to(Device::CPU);
    Tensor pb1 = proj_bias_.device() == Device::CPU ? proj_bias_ : proj_bias_.to(Device::CPU);
    Tensor pw2 = proj2_w_.device() == Device::CPU ? proj2_w_ : proj2_w_.to(Device::CPU);
    Tensor pb2 = proj2_bias_.device() == Device::CPU ? proj2_bias_ : proj2_bias_.to(Device::CPU);

    linear_bias(Device::CPU, in_features, pw1.f32(), pb1.defined() ? pb1.f32() : nullptr,
                saved_h1, num_tokens, D, inter);
    ops::gelu_forward(Device::CPU, saved_h1, saved_act, static_cast<i64>(num_tokens) * inter);
    linear_bias(Device::CPU, saved_act, pw2.f32(), pb2.defined() ? pb2.f32() : nullptr,
                out_tokens, num_tokens, inter, O);
}

void VisionTower::projector_backward(const float* in_features, const float* saved_h1, const float* saved_act,
                                     const float* d_out, int num_tokens, ProjectorGradients& grads) const {
    const int D = cfg_.dim;
    const int O = cfg_.out_dim;
    const int inter = cfg_.proj_hidden;

    if (!grads.d_w2.defined()) grads.d_w2 = Tensor({O, inter}, DType::F32, Device::CPU);
    if (!grads.d_b2.defined()) grads.d_b2 = Tensor({O}, DType::F32, Device::CPU);
    if (!grads.d_w1.defined()) grads.d_w1 = Tensor({inter, D}, DType::F32, Device::CPU);
    if (!grads.d_b1.defined()) grads.d_b1 = Tensor({inter}, DType::F32, Device::CPU);

    float* dw2 = grads.d_w2.f32();
    float* db2 = grads.d_b2.f32();
    float* dw1 = grads.d_w1.f32();
    float* db1 = grads.d_b1.f32();

    grads.d_w2.zero_();
    grads.d_b2.zero_();
    grads.d_w1.zero_();
    grads.d_b1.zero_();

    ops::gemm(Device::CPU, true, false, O, inter, num_tokens, 1.0f,
              d_out, O, saved_act, inter, 0.0f, dw2, inter);
    ops::bias_backward(Device::CPU, d_out, db2, num_tokens, O);

    Tensor pw2 = proj2_w_.device() == Device::CPU ? proj2_w_ : proj2_w_.to(Device::CPU);
    std::vector<float> d_act(static_cast<size_t>(num_tokens) * inter);
    ops::gemm(Device::CPU, false, false, num_tokens, inter, O, 1.0f,
              d_out, O, pw2.f32(), inter, 0.0f, d_act.data(), inter);

    std::vector<float> d_h1(static_cast<size_t>(num_tokens) * inter, 0.0f);
    ops::gelu_backward(Device::CPU, saved_h1, d_act.data(), d_h1.data(), static_cast<i64>(num_tokens) * inter);

    ops::gemm(Device::CPU, true, false, inter, D, num_tokens, 1.0f,
              d_h1.data(), inter, in_features, D, 0.0f, dw1, D);
    ops::bias_backward(Device::CPU, d_h1.data(), db1, num_tokens, inter);
}

void VisionTower::projector_forward_train_dev(const float* in_features, int num_tokens,
                                              float* out_tokens, float* saved_h1, float* saved_act) const {
    const int D = cfg_.dim;
    const int O = cfg_.out_dim;
    const int inter = (cfg_.proj_hidden > 0) ? cfg_.proj_hidden : O;

    linear_bias(dev_, in_features, proj_w_.f32(),
                proj_bias_.defined() ? proj_bias_.f32() : nullptr,
                saved_h1, num_tokens, D, inter);
    if (cfg_.proj_hidden > 0) {
        ops::gelu_forward(dev_, saved_h1, saved_act, static_cast<i64>(num_tokens) * inter);
        linear_bias(dev_, saved_act, proj2_w_.f32(),
                    proj2_bias_.defined() ? proj2_bias_.f32() : nullptr,
                    out_tokens, num_tokens, inter, O);
    } else {
        device_copy(out_tokens, dev_, saved_h1, dev_,
                    static_cast<size_t>(num_tokens) * O * sizeof(float));
    }
}

void VisionTower::projector_backward_dev(const float* in_features, const float* saved_h1, const float* saved_act,
                                         const float* d_out, int num_tokens, ProjectorGradients& grads) const {
    const int D = cfg_.dim;
    const int O = cfg_.out_dim;
    const int inter = (cfg_.proj_hidden > 0) ? cfg_.proj_hidden : O;

    if (!grads.d_w1.defined() || grads.d_w1.device() != dev_) grads.d_w1 = Tensor({inter, D}, DType::F32, dev_);
    if (!grads.d_b1.defined() || grads.d_b1.device() != dev_) grads.d_b1 = Tensor({inter}, DType::F32, dev_);
    grads.d_w1.zero_();
    grads.d_b1.zero_();

    if (cfg_.proj_hidden > 0) {
        if (!grads.d_w2.defined() || grads.d_w2.device() != dev_) grads.d_w2 = Tensor({O, inter}, DType::F32, dev_);
        if (!grads.d_b2.defined() || grads.d_b2.device() != dev_) grads.d_b2 = Tensor({O}, DType::F32, dev_);
        grads.d_w2.zero_();
        grads.d_b2.zero_();

        ops::gemm(dev_, true, false, O, inter, num_tokens, 1.0f,
                  d_out, O, saved_act, inter, 0.0f, grads.d_w2.f32(), inter);
        ops::bias_backward(dev_, d_out, grads.d_b2.f32(), num_tokens, O);

        Tensor d_act = Tensor::empty({static_cast<i64>(num_tokens), inter}, DType::F32, dev_);
        ops::gemm(dev_, false, false, num_tokens, inter, O, 1.0f,
                  d_out, O, proj2_w_.f32(), inter, 0.0f, d_act.f32(), inter);

        Tensor d_h1 = Tensor::empty({static_cast<i64>(num_tokens), inter}, DType::F32, dev_);
        ops::gelu_backward(dev_, saved_h1, d_act.f32(), d_h1.f32(), static_cast<i64>(num_tokens) * inter);

        ops::gemm(dev_, true, false, inter, D, num_tokens, 1.0f,
                  d_h1.f32(), inter, in_features, D, 0.0f, grads.d_w1.f32(), D);
        ops::bias_backward(dev_, d_h1.f32(), grads.d_b1.f32(), num_tokens, inter);
    } else {
        ops::gemm(dev_, true, false, O, D, num_tokens, 1.0f,
                  d_out, O, in_features, D, 0.0f, grads.d_w1.f32(), D);
        ops::bias_backward(dev_, d_out, grads.d_b1.f32(), num_tokens, O);
    }
}

void VisionTower::projector_adamw_step(ProjectorGradients& grads, ProjectorAdamWState& opt,
                                      float lr, float beta1, float beta2, float eps, float weight_decay) {
    ++opt.step;
    const float bc1 = 1.0f - std::pow(beta1, static_cast<float>(opt.step));
    const float bc2 = 1.0f - std::pow(beta2, static_cast<float>(opt.step));

    auto update_param = [&](Tensor& w, Tensor& dw, Tensor& m, Tensor& v, bool decay) {
        if (!w.defined() || !dw.defined()) return;
        if (dw.device() != w.device()) dw = dw.to(w.device());
        if (!m.defined() || m.device() != w.device()) m = Tensor::zeros(w.shape(), DType::F32, w.device());
        if (!v.defined() || v.device() != w.device()) v = Tensor::zeros(w.shape(), DType::F32, w.device());

        ops::adamw_step(w.device(), w.f32(), dw.f32(), m.f32(), v.f32(),
                        w.numel(), lr, beta1, beta2, eps,
                        decay ? weight_decay : 0.0f, bc1, bc2, 1.0f);
    };

    update_param(proj_w_, grads.d_w1, opt.m_w1, opt.v_w1, true);
    update_param(proj_bias_, grads.d_b1, opt.m_b1, opt.v_b1, false);
    if (cfg_.proj_hidden > 0) {
        update_param(proj2_w_, grads.d_w2, opt.m_w2, opt.v_w2, true);
        update_param(proj2_bias_, grads.d_b2, opt.m_b2, opt.v_b2, false);
    }
}

bool VisionTower::save_projector_checkpoint(const std::string& path) const {
    if (!valid_ || path.empty()) return false;
    const std::filesystem::path target(path);
    const std::filesystem::path temporary = target.string() + ".tmp";
    std::error_code ec;
    std::filesystem::remove(temporary, ec);

    std::ofstream f(temporary, std::ios::binary | std::ios::trunc);
    if (!f.good()) return false;
    auto write_tensor = [&](const Tensor& t) -> bool {
        if (!t.defined() || t.dtype() != DType::F32) return false;
        Tensor cpu_t = (t.device() == Device::CPU) ? t : t.to(Device::CPU);
        const i64 n = cpu_t.numel();
        if (n <= 0 || static_cast<u64>(n) >
            static_cast<u64>((std::numeric_limits<std::streamsize>::max)()) / sizeof(float))
            return false;
        f.write(reinterpret_cast<const char*>(&n), sizeof(n));
        f.write(reinterpret_cast<const char*>(cpu_t.f32()),
                static_cast<std::streamsize>(n * sizeof(float)));
        return f.good();
    };

    bool ok = write_tensor(proj_w_) && write_tensor(proj_bias_);
    if (ok && cfg_.proj_hidden > 0)
        ok = write_tensor(proj2_w_) && write_tensor(proj2_bias_);
    f.flush();
    ok = ok && f.good();
    f.close();
    ok = ok && !f.fail();
    if (!ok) {
        std::filesystem::remove(temporary, ec);
        return false;
    }

    std::filesystem::rename(temporary, target, ec);
    if (ec) {
        // Windows does not replace an existing target with rename().
        std::error_code remove_ec;
        std::filesystem::remove(target, remove_ec);
        ec.clear();
        std::filesystem::rename(temporary, target, ec);
    }
    if (ec) {
        std::filesystem::remove(temporary, ec);
        return false;
    }
    return true;
}

bool VisionTower::load_projector_checkpoint(const std::string& path) {
    if (!valid_ || path.empty()) return false;
    std::ifstream f(path, std::ios::binary);
    if (!f.good()) return false;

    auto read_tensor = [&](const Tensor& expected, Tensor& cpu_out) -> bool {
        if (!expected.defined() || expected.dtype() != DType::F32) return false;
        i64 n = 0;
        if (!f.read(reinterpret_cast<char*>(&n), sizeof(n)) ||
            n != expected.numel() || n <= 0 ||
            static_cast<u64>(n) >
                static_cast<u64>((std::numeric_limits<std::streamsize>::max)()) / sizeof(float))
            return false;
        cpu_out = Tensor::empty(expected.shape(), DType::F32, Device::CPU);
        if (!f.read(reinterpret_cast<char*>(cpu_out.f32()),
                    static_cast<std::streamsize>(n * sizeof(float))))
            return false;
        const float* values = cpu_out.f32();
        for (i64 i = 0; i < n; ++i)
            if (!std::isfinite(values[i])) return false;
        return true;
    };

    Tensor cpu_w1, cpu_b1, cpu_w2, cpu_b2;
    if (!read_tensor(proj_w_, cpu_w1) || !read_tensor(proj_bias_, cpu_b1))
        return false;
    if (cfg_.proj_hidden > 0 &&
        (!read_tensor(proj2_w_, cpu_w2) || !read_tensor(proj2_bias_, cpu_b2)))
        return false;

    char trailing = 0;
    if (f.read(&trailing, 1)) return false;
    if (!f.eof()) return false;

    proj_w_ = dev_ == Device::CPU ? std::move(cpu_w1) : cpu_w1.to(dev_);
    proj_bias_ = dev_ == Device::CPU ? std::move(cpu_b1) : cpu_b1.to(dev_);
    if (cfg_.proj_hidden > 0) {
        proj2_w_ = dev_ == Device::CPU ? std::move(cpu_w2) : cpu_w2.to(dev_);
        proj2_bias_ = dev_ == Device::CPU ? std::move(cpu_b2) : cpu_b2.to(dev_);
    }
    return true;
}

std::unique_ptr<VisionTower> load_vision_from_gguf(const std::string& path, Device dev) {
    GGUFReader r;
    if (!r.open(path)) return nullptr;

    VisionConfig cfg;
    auto read_int = [&](const char* key, int fallback, int& out) -> bool {
        const i64 value = r.get_int(key, fallback);
        if (value < std::numeric_limits<int>::min() ||
            value > std::numeric_limits<int>::max())
            return false;
        out = static_cast<int>(value);
        return true;
    };
    if (!read_int("vision.image_size", cfg.image_size, cfg.image_size) ||
        !read_int("vision.patch_size", cfg.patch_size, cfg.patch_size) ||
        !read_int("vision.hidden_size", cfg.dim, cfg.dim) ||
        !read_int("vision.num_hidden_layers", cfg.layers, cfg.layers) ||
        !read_int("vision.num_attention_heads", cfg.heads, cfg.heads) ||
        !read_int("vision.mlp_ratio", cfg.mlp_ratio, cfg.mlp_ratio) ||
        !read_int("vision.projection_dim", cfg.out_dim, cfg.out_dim) ||
        !read_int("vision.proj_hidden", cfg.proj_hidden, cfg.proj_hidden) ||
        !read_int("vision.num_channels", cfg.channels, cfg.channels) ||
        !read_int("vision.max_frames", cfg.max_frames, cfg.max_frames) ||
        !valid_vision_config(cfg))
        return nullptr;

    std::map<std::string, Tensor> weights;
    const auto needed = VisionTower::weight_names(cfg);
    for (const auto& name : needed) {
        if (r.find_tensor(name)) {
            weights[name] = r.read_tensor_f32(name);
        }
    }

    if (weights.empty()) return nullptr;

    auto vt = std::make_unique<VisionTower>(cfg, weights, dev);
    if (!vt->valid()) return nullptr;
    return vt;
}

}
