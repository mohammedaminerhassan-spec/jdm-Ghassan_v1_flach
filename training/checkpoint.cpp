#include "training/checkpoint.h"
#include "quantization/quantize.h"

#include <fstream>
#include <filesystem>
#include <algorithm>
#include <unordered_set>
#include <cmath>

namespace fs = std::filesystem;

namespace gai {

static constexpr u32 CKPT_MAGIC   = 0x54504B47u;

static constexpr u32 CKPT_VERSION = 17u;
static constexpr u8 OPT_ADAMW = 0u;
static constexpr u8 OPT_LION  = 1u;
static constexpr u8 OPT_MUON  = 2u;

static bool checkpoint_version_supported(u32 version) {
    return version >= 3u && version <= CKPT_VERSION;
}

static bool rd_tok_fp_v11(std::istream& f, TrainState& state, u32 version);

template <typename T> static void wr(std::ostream& o, const T& v) {
    o.write(reinterpret_cast<const char*>(&v), sizeof(T));
}
template <typename T> static bool rd(std::istream& i, T& v) {
    return static_cast<bool>(i.read(reinterpret_cast<char*>(&v), sizeof(T)));
}

static bool rd_tok_fp_v11(std::istream& f, TrainState& state, u32 version) {
    if (version >= 11u) {
        if (!rd(f, state.tok_fingerprint)) return false;
    } else {
        state.tok_fingerprint = 0;
    }
    return true;
}

static bool rd_loader_v5(std::istream& i, DataLoader::State& s);
static bool rd_loader_legacy(std::istream& i, DataLoader::State& s);
static bool rd_sched_v8(std::istream& f, TrainState& state);
static bool rd_state_prefix(std::istream& f, TrainState& state, u32 version) {
    if (!rd(f, state.step)) return false;
    if (!rd(f, state.tokens_seen)) return false;
    if (!rd(f, state.best_val)) return false;
    if (!rd(f, state.last_loss)) return false;
    if (!rd(f, state.seed)) return false;
    if (version >= 5u) {
        if (!rd_loader_v5(f, state.loader)) return false;
    } else {
        if (!rd_loader_legacy(f, state.loader)) return false;
    }
    if (!rd(f, state.loss_scale)) return false;
    if (!rd(f, state.clean_steps)) return false;
    if (!rd(f, state.tok_vocab)) return false;
    if (version >= 8u) {
        if (!rd_sched_v8(f, state)) return false;
    } else {
        state.sched_total = 0; state.sched_warmup = 0; state.sched_peak = 0.0f; state.ddp_world = 1;
        state.sched_min_ratio = 0.1f; state.sched_decay_frac = 0.2f; state.sched_kind = 0;
    }
    if (!rd_tok_fp_v11(f, state, version)) return false;
    if (version >= 12u) {
        if (!rd_loader_v5(f, state.val_loader)) return false;
    } else {

        state.val_loader = DataLoader::State{};
        state.val_loader.batches = -1;
    }
    return true;
}

static void wr_config(std::ostream& o, const ModelConfig& c) {
    wr(o, c.vocab_size); wr(o, c.hidden_size); wr(o, c.num_layers);
    wr(o, c.num_heads); wr(o, c.num_kv_heads); wr(o, c.intermediate_size);
    wr(o, c.max_seq_len);
    wr(o, c.rope_theta); wr(o, c.rms_eps); wr(o, c.init_std);
    wr(o, c.moe_aux_scale); wr(o, c.z_loss_scale); wr(o, c.rope_scale);
    u8 tie = c.tie_embeddings ? 1 : 0, moe = c.use_moe ? 1 : 0;
    u8 sh = c.moe_shared ? 1 : 0, qk = c.use_qk_norm ? 1 : 0;
    wr(o, tie); wr(o, moe); wr(o, sh); wr(o, qk);
    wr(o, c.num_experts); wr(o, c.moe_top_k); wr(o, c.moe_expert_dim);
    wr(o, c.moe_jitter); wr(o, c.rope_yarn_mscale);
    u8 auxfree = c.moe_aux_free ? 1 : 0;
    wr(o, auxfree);
    wr(o, c.rope_yarn_low); wr(o, c.rope_yarn_high);
    wr(o, c.sliding_window); wr(o, c.rope_type);
    u8 dense_ok = c.moe_allow_dense ? 1 : 0;
    wr(o, dense_ok);
    u8 qkv_bias = c.use_qkv_bias ? 1 : 0;
    wr(o, qkv_bias);
    wr(o, c.shared_expert_intermediate_size);
    wr(o, c.head_dim_override);
    wr(o, c.position_embedding);
    u8 arch = static_cast<u8>(c.arch);
    wr(o, arch);
    wr(o, c.embedding_multiplier);
    wr(o, c.residual_multiplier);
    wr(o, c.attention_multiplier);
    wr(o, c.logits_scaling);
    wr(o, c.mamba_n_heads);
    wr(o, c.mamba_d_head);
    wr(o, c.mamba_d_state);
    wr(o, c.mamba_n_groups);
    wr(o, c.mamba_d_conv);
    wr(o, c.mamba_expand);
    u32 n_lt = static_cast<u32>(c.layer_types.size());
    wr(o, n_lt);
    for (int lt : c.layer_types) wr(o, lt);
    u8 conv_bias = c.mamba_conv_bias ? 1 : 0, proj_bias = c.mamba_proj_bias ? 1 : 0;
    wr(o, conv_bias); wr(o, proj_bias);
    wr(o, c.mamba_chunk_size);
    wr(o, c.lora_rank);
    wr(o, c.lora_alpha);
    u8 tq = c.lora_target_q ? 1 : 0, tk = c.lora_target_k ? 1 : 0;
    u8 tv = c.lora_target_v ? 1 : 0, to = c.lora_target_o ? 1 : 0;
    u8 tg = c.lora_target_gate ? 1 : 0, tu = c.lora_target_up ? 1 : 0;
    u8 td = c.lora_target_down ? 1 : 0;
    wr(o, tq); wr(o, tk); wr(o, tv); wr(o, to);
    wr(o, tg); wr(o, tu); wr(o, td);
}
static bool rd_config_v16(std::istream& i, ModelConfig& c);
static bool rd_config_v17(std::istream& i, ModelConfig& c) {
    if (!rd_config_v16(i, c)) return false;
    if (!rd(i, c.lora_rank) || !rd(i, c.lora_alpha)) return false;
    u8 tq = 0, tk = 0, tv = 0, to = 0, tg = 0, tu = 0, td = 0;
    if (!rd(i, tq) || !rd(i, tk) || !rd(i, tv) || !rd(i, to) ||
        !rd(i, tg) || !rd(i, tu) || !rd(i, td)) return false;
    c.lora_target_q = tq != 0; c.lora_target_k = tk != 0;
    c.lora_target_v = tv != 0; c.lora_target_o = to != 0;
    c.lora_target_gate = tg != 0; c.lora_target_up = tu != 0;
    c.lora_target_down = td != 0;
    return true;
}

static bool rd_config_v6(std::istream& i, ModelConfig& c) {
    u8 tie = 0, moe = 0, sh = 0, qk = 0;
    if (!rd(i, c.vocab_size)) return false;
    if (!rd(i, c.hidden_size)) return false;
    if (!rd(i, c.num_layers)) return false;
    if (!rd(i, c.num_heads)) return false;
    if (!rd(i, c.num_kv_heads)) return false;
    if (!rd(i, c.intermediate_size)) return false;
    if (!rd(i, c.max_seq_len)) return false;
    if (!rd(i, c.rope_theta)) return false;
    if (!rd(i, c.rms_eps)) return false;
    if (!rd(i, c.init_std)) return false;
    if (!rd(i, c.moe_aux_scale)) return false;
    if (!rd(i, c.z_loss_scale)) return false;
    if (!rd(i, c.rope_scale)) return false;
    if (!rd(i, tie)) return false;
    if (!rd(i, moe)) return false;
    if (!rd(i, sh)) return false;
    if (!rd(i, qk)) return false;
    if (!rd(i, c.num_experts)) return false;
    if (!rd(i, c.moe_top_k)) return false;
    if (!rd(i, c.moe_expert_dim)) return false;
    if (!rd(i, c.moe_jitter)) return false;
    if (!rd(i, c.rope_yarn_mscale)) return false;
    c.tie_embeddings = tie != 0; c.use_moe = moe != 0;
    c.moe_shared = sh != 0; c.use_qk_norm = qk != 0;
    return true;
}

static bool rd_config_v9(std::istream& i, ModelConfig& c) {
    if (!rd_config_v6(i, c)) return false;
    u8 auxfree = 0;
    if (!rd(i, auxfree)) return false;
    if (!rd(i, c.rope_yarn_low)) return false;
    if (!rd(i, c.rope_yarn_high)) return false;
    if (!rd(i, c.sliding_window)) return false;
    if (!rd(i, c.rope_type)) return false;
    c.moe_aux_free = auxfree != 0;
    return true;
}

static bool rd_config_v13(std::istream& i, ModelConfig& c) {
    if (!rd_config_v9(i, c)) return false;
    u8 dense_ok = 0;
    if (!rd(i, dense_ok)) return false;
    c.moe_allow_dense = dense_ok != 0;
    return true;
}

static bool rd_config_v14(std::istream& i, ModelConfig& c) {
    if (!rd_config_v13(i, c)) return false;
    u8 qkv_bias = 0;
    if (!rd(i, qkv_bias)) return false;
    c.use_qkv_bias = qkv_bias != 0;
    return true;
}

static bool rd_config_v15(std::istream& i, ModelConfig& c) {
    if (!rd_config_v14(i, c)) return false;
    if (!rd(i, c.shared_expert_intermediate_size)) return false;
    if (!rd(i, c.head_dim_override)) return false;
    if (!rd(i, c.position_embedding)) return false;
    u8 arch = 0;
    if (!rd(i, arch)) return false;
    c.arch = static_cast<ModelConfig::Arch>(arch);
    if (!rd(i, c.embedding_multiplier)) return false;
    if (!rd(i, c.residual_multiplier)) return false;
    if (!rd(i, c.attention_multiplier)) return false;
    if (!rd(i, c.logits_scaling)) return false;
    if (!rd(i, c.mamba_n_heads)) return false;
    if (!rd(i, c.mamba_d_head)) return false;
    if (!rd(i, c.mamba_d_state)) return false;
    if (!rd(i, c.mamba_n_groups)) return false;
    if (!rd(i, c.mamba_d_conv)) return false;
    if (!rd(i, c.mamba_expand)) return false;
    u32 n_lt = 0;
    if (!rd(i, n_lt)) return false;
    if (c.num_layers <= 0 || n_lt > 10000u ||
        n_lt > static_cast<u32>(c.num_layers)) {
        log_error("checkpoint layer_types count exceeds the model layer count");
        return false;
    }
    c.layer_types.resize(n_lt);
    for (u32 idx = 0; idx < n_lt; ++idx) {
        if (!rd(i, c.layer_types[idx])) return false;
    }
    return true;
}
static bool rd_config_v16(std::istream& i, ModelConfig& c) {
    if (!rd_config_v15(i, c)) return false;
    u8 conv_bias = 0, proj_bias = 0;
    if (!rd(i, conv_bias) || !rd(i, proj_bias)) return false;
    if (!rd(i, c.mamba_chunk_size)) return false;
    c.mamba_conv_bias = conv_bias != 0;
    c.mamba_proj_bias = proj_bias != 0;
    return true;
}
static bool rd_config_v5(std::istream& i, ModelConfig& c) {
    u8 tie = 0, moe = 0, sh = 0, qk = 0;
    if (!rd(i, c.vocab_size)) return false;
    if (!rd(i, c.hidden_size)) return false;
    if (!rd(i, c.num_layers)) return false;
    if (!rd(i, c.num_heads)) return false;
    if (!rd(i, c.num_kv_heads)) return false;
    if (!rd(i, c.intermediate_size)) return false;
    if (!rd(i, c.max_seq_len)) return false;
    if (!rd(i, c.rope_theta)) return false;
    if (!rd(i, c.rms_eps)) return false;
    if (!rd(i, c.init_std)) return false;
    if (!rd(i, c.moe_aux_scale)) return false;
    if (!rd(i, c.z_loss_scale)) return false;
    if (!rd(i, c.rope_scale)) return false;
    if (!rd(i, tie)) return false;
    if (!rd(i, moe)) return false;
    if (!rd(i, sh)) return false;
    if (!rd(i, qk)) return false;
    if (!rd(i, c.num_experts)) return false;
    if (!rd(i, c.moe_top_k)) return false;
    if (!rd(i, c.moe_expert_dim)) return false;
    c.tie_embeddings = tie != 0; c.use_moe = moe != 0;
    c.moe_shared = sh != 0; c.use_qk_norm = qk != 0;
    c.moe_jitter = 0.0f; c.rope_yarn_mscale = 0.0f;
    return true;
}
static void wr_loader_v5(std::ostream& o, const DataLoader::State& s) {
    for (int k = 0; k < 4; ++k) wr(o, s.rng[k]);
    wr(o, s.batches);
    wr(o, s.rng_spare);
    wr(o, s.rng_has_spare);
}

static void wr_sched_v8(std::ostream& o, const TrainState& s) {
    wr(o, s.sched_total);
    wr(o, s.sched_warmup);
    wr(o, s.sched_peak);
    wr(o, s.sched_min_ratio);
    wr(o, s.sched_decay_frac);
    wr(o, s.sched_kind);
    wr(o, s.ddp_world);
}
static bool rd_sched_v8(std::istream& i, TrainState& s) {
    if (!rd(i, s.sched_total)) return false;
    if (!rd(i, s.sched_warmup)) return false;
    if (!rd(i, s.sched_peak)) return false;
    if (!rd(i, s.sched_min_ratio)) return false;
    if (!rd(i, s.sched_decay_frac)) return false;
    if (!rd(i, s.sched_kind)) return false;
    if (!rd(i, s.ddp_world)) return false;
    return true;
}
static bool rd_loader_v5(std::istream& i, DataLoader::State& s) {
    for (int k = 0; k < 4; ++k) if (!rd(i, s.rng[k])) return false;
    if (!rd(i, s.batches)) return false;
    if (!rd(i, s.rng_spare)) return false;
    if (!rd(i, s.rng_has_spare)) return false;
    return true;
}

static bool rd_loader_legacy(std::istream& i, DataLoader::State& s) {
    s = DataLoader::State{};
    for (int k = 0; k < 4; ++k) if (!rd(i, s.rng[k])) return false;
    if (!rd(i, s.batches)) return false;
    return true;
}

static bool valid_train_state(const TrainState& s) {
    if (s.step < 0 || s.tokens_seen < 0 || s.clean_steps < 0 || s.tok_vocab < 0)
        return false;
    if (!std::isfinite(s.best_val) || !std::isfinite(s.last_loss) ||
        !std::isfinite(s.loss_scale) || s.loss_scale <= 0.0)
        return false;
    if (s.sched_total < 0 || s.sched_warmup < 0 ||
        (s.sched_total > 0 && s.sched_warmup > s.sched_total) ||
        !std::isfinite(s.sched_peak) || !std::isfinite(s.sched_min_ratio) ||
        !std::isfinite(s.sched_decay_frac) ||
        s.sched_min_ratio < 0.0f || s.sched_min_ratio > 1.0f ||
        s.sched_decay_frac < 0.0f || s.sched_decay_frac > 1.0f ||
        s.ddp_world < 1)
        return false;
    return true;
}

static bool arch_match(const ModelConfig& a, const ModelConfig& b, bool strict = false) {

    if (!(a.vocab_size == b.vocab_size && a.hidden_size == b.hidden_size &&
          a.num_layers == b.num_layers && a.num_heads == b.num_heads &&
          a.num_kv_heads == b.num_kv_heads && a.intermediate_size == b.intermediate_size &&
          a.tie_embeddings == b.tie_embeddings && a.use_moe == b.use_moe &&
          a.num_experts == b.num_experts && a.moe_top_k == b.moe_top_k &&
          a.moe_expert_dim == b.moe_expert_dim && a.moe_shared == b.moe_shared &&
          a.use_qk_norm == b.use_qk_norm && a.use_qkv_bias == b.use_qkv_bias))
        return false;
    if (a.arch != b.arch || a.shared_expert_intermediate_size != b.shared_expert_intermediate_size ||
        a.position_embedding != b.position_embedding || a.head_dim_override != b.head_dim_override ||
        a.embedding_multiplier != b.embedding_multiplier ||
        a.residual_multiplier != b.residual_multiplier ||
        a.attention_multiplier != b.attention_multiplier ||
        a.logits_scaling != b.logits_scaling ||
        (a.arch == ModelConfig::ArchGranite &&
         (a.mamba_n_heads != b.mamba_n_heads || a.mamba_d_head != b.mamba_d_head ||
          a.mamba_d_state != b.mamba_d_state || a.mamba_n_groups != b.mamba_n_groups ||
          a.mamba_d_conv != b.mamba_d_conv || a.mamba_expand != b.mamba_expand ||
          a.mamba_chunk_size != b.mamba_chunk_size ||
          a.mamba_conv_bias != b.mamba_conv_bias || a.mamba_proj_bias != b.mamba_proj_bias)))
        return false;
    if (a.layer_types != b.layer_types || a.mamba_chunk_size != b.mamba_chunk_size)
        return false;
    if (a.lora_rank != b.lora_rank || a.lora_alpha != b.lora_alpha ||
        a.lora_target_q != b.lora_target_q || a.lora_target_k != b.lora_target_k ||
        a.lora_target_v != b.lora_target_v || a.lora_target_o != b.lora_target_o ||
        a.lora_target_gate != b.lora_target_gate || a.lora_target_up != b.lora_target_up ||
        a.lora_target_down != b.lora_target_down)
        return false;
    const bool soft_differs =
        a.max_seq_len != b.max_seq_len || a.rope_theta != b.rope_theta ||
        a.rope_scale != b.rope_scale || a.rope_yarn_mscale != b.rope_yarn_mscale ||
        a.rope_yarn_low != b.rope_yarn_low || a.rope_yarn_high != b.rope_yarn_high ||
        a.sliding_window != b.sliding_window || a.rope_type != b.rope_type ||
        a.moe_aux_free != b.moe_aux_free ||
        a.rms_eps != b.rms_eps || a.z_loss_scale != b.z_loss_scale ||
        a.moe_aux_scale != b.moe_aux_scale || a.moe_jitter != b.moe_jitter;
    if (soft_differs) {
        if (strict) {
            log_error("checkpoint recipe differs in compute-affecting settings "
                      "(rope/eps/z/aux/jitter/pro); exact resume refuses it");
            return false;
        }
        log_warn("checkpoint recipe differs (rope/eps/z/aux/jitter/pro); weights match, continuing");
    }
    return true;
}

static CheckpointSnapshot capture_common(const Model& model, const TrainState& state) {
    CheckpointSnapshot snapshot;
    snapshot.config = model.config();
    snapshot.state = state;
    snapshot.weights.reserve(model.parameters().size());
    snapshot.parameter_names.reserve(model.parameters().size());
    for (const Parameter* p : model.parameters()) {
        Tensor cpu = p->w.device() == Device::CPU ? p->w.clone() : p->w.to(Device::CPU);
        if (cpu.dtype() != DType::F32) {
            cpu = quant::dequantize(cpu, DType::F32);
        }
        snapshot.weights.push_back(std::move(cpu));
        snapshot.parameter_names.push_back(p->name);
    }
    snapshot.moe_bias = model.moe_bias_all();
    return snapshot;
}

CheckpointSnapshot Checkpoint::capture(const Model& model,
                                       const AdamW& opt,
                                       const TrainState& state) {
    CheckpointSnapshot snapshot = capture_common(model, state);
    snapshot.optimizer = opt.snapshot_state();
    return snapshot;
}

CheckpointSnapshot Checkpoint::capture(const Model& model,
                                       const Lion& opt,
                                       const TrainState& state) {
    CheckpointSnapshot snapshot = capture_common(model, state);
    snapshot.optimizer = opt.snapshot_state();
    return snapshot;
}

CheckpointSnapshot Checkpoint::capture(const Model& model,
                                       const Muon& opt,
                                       const TrainState& state) {
    CheckpointSnapshot snapshot = capture_common(model, state);
    snapshot.optimizer = opt.snapshot_state();
    return snapshot;
}

static void write_optimizer_snapshot(std::ostream& f, const OptimizerStateSnapshot& opt) {
    const u8 fmt = 1;
    const i64 step = opt.step;

    const u64 count = static_cast<u64>(opt.first.size());
    switch (opt.kind) {
        case OptimizerSnapshotKind::AdamW:
            f.write(reinterpret_cast<const char*>(&count), sizeof(count));
            f.write(reinterpret_cast<const char*>(&step), sizeof(step));
            f.write(reinterpret_cast<const char*>(&fmt), sizeof(fmt));
            wr(f, opt.adamw.lr); wr(f, opt.adamw.beta1); wr(f, opt.adamw.beta2);
            wr(f, opt.adamw.eps); wr(f, opt.adamw.weight_decay); wr(f, opt.adamw.grad_clip);
            for (size_t i = 0; i < count; ++i) {
                u8 has = (opt.first[i].defined() && i < opt.second.size() &&
                          opt.second[i].defined()) ? 1 : 0;
                wr(f, has);
                if (!has) continue;
                u64 ne = static_cast<u64>(opt.first[i].numel());
                wr(f, ne);
                f.write(reinterpret_cast<const char*>(opt.first[i].data_ptr()),
                        static_cast<std::streamsize>(opt.first[i].nbytes()));
                f.write(reinterpret_cast<const char*>(opt.second[i].data_ptr()),
                        static_cast<std::streamsize>(opt.second[i].nbytes()));
            }
            break;
        case OptimizerSnapshotKind::Lion:
            f.write(reinterpret_cast<const char*>(&count), sizeof(count));
            f.write(reinterpret_cast<const char*>(&step), sizeof(step));
            f.write(reinterpret_cast<const char*>(&fmt), sizeof(fmt));
            wr(f, opt.lion.lr); wr(f, opt.lion.beta1); wr(f, opt.lion.beta2);
            wr(f, opt.lion.weight_decay); wr(f, opt.lion.grad_clip);
            for (const Tensor& t : opt.first) {
                u8 has = t.defined() ? 1 : 0;
                wr(f, has);
                if (!has) continue;
                u64 ne = static_cast<u64>(t.numel());
                wr(f, ne);
                f.write(reinterpret_cast<const char*>(t.data_ptr()),
                        static_cast<std::streamsize>(t.nbytes()));
            }
            break;
        case OptimizerSnapshotKind::Muon:
            f.write(reinterpret_cast<const char*>(&count), sizeof(count));
            f.write(reinterpret_cast<const char*>(&step), sizeof(step));
            {
                const u8 fmt_muon = 2;
                f.write(reinterpret_cast<const char*>(&fmt_muon), sizeof(fmt_muon));
            }
            wr(f, opt.muon.lr); wr(f, opt.muon.vec_lr_ratio); wr(f, opt.muon.beta1);
            wr(f, opt.muon.beta2); wr(f, opt.muon.eps); wr(f, opt.muon.weight_decay);
            wr(f, opt.muon.grad_clip);
            {
                i32 ns = opt.muon.ns_steps;
                wr(f, ns);
                i32 min_ns = opt.muon.min_ns_dim;
                wr(f, min_ns);
            }
            for (size_t i = 0; i < count; ++i) {
                u8 mask = 0;
                if (opt.first[i].defined()) mask |= 1u;
                if (i < opt.second.size() && opt.second[i].defined()) mask |= 2u;
                wr(f, mask);
                if (mask & 1u) {
                    u64 ne = static_cast<u64>(opt.first[i].numel());
                    wr(f, ne);
                    f.write(reinterpret_cast<const char*>(opt.first[i].data_ptr()),
                            static_cast<std::streamsize>(opt.first[i].nbytes()));
                }
                if (mask & 2u) {
                    u64 ne = static_cast<u64>(opt.second[i].numel());
                    wr(f, ne);
                    f.write(reinterpret_cast<const char*>(opt.second[i].data_ptr()),
                            static_cast<std::streamsize>(opt.second[i].nbytes()));
                }
            }
            break;
        case OptimizerSnapshotKind::None:
            break;
    }
}

static void publish_file(const std::string& path, const std::string& tmp) {
    const fs::path target(path);
    const fs::path staged(tmp);
    const fs::path backup(path + ".bak");
    GAI_CHECK(target != staged, "checkpoint temp path aliases destination");
    std::error_code ec;
    if (fs::exists(target, ec) && !ec) {
        GAI_CHECK(!fs::is_directory(target, ec), "checkpoint path is a directory: " + path);
        if (fs::exists(backup, ec) && !ec) {
            fs::remove(backup, ec);
            GAI_CHECK(!ec, "cannot clear stale checkpoint backup: " + ec.message());
        }
        fs::rename(target, backup, ec);
        GAI_CHECK(!ec, "cannot stage previous checkpoint: " + ec.message());
    }
    fs::rename(staged, target, ec);
    if (ec) {
        const std::string reason = ec.message();
        std::error_code restore_ec;
        if (fs::exists(backup, restore_ec) && !restore_ec) fs::rename(backup, target, restore_ec);
        GAI_CHECK(false, "cannot finalise checkpoint: " + reason);
    }

    std::error_code cleanup_ec;
    if (fs::exists(backup, cleanup_ec) && !cleanup_ec) {
        fs::remove(backup, cleanup_ec);
        if (cleanup_ec)
            log_warn("checkpoint backup cleanup failed: " + cleanup_ec.message());
    }
}

size_t unique_snapshot_bytes(const std::vector<std::shared_ptr<CheckpointSnapshot>>& refs) {
    size_t total = 0;
    std::vector<const CheckpointSnapshot*> seen;
    for (const auto& s : refs) {
        if (!s) continue;
        const CheckpointSnapshot* ptr = s.get();
        if (std::find(seen.begin(), seen.end(), ptr) == seen.end()) {
            seen.push_back(ptr);
            total += s->bytes();
        }
    }
    return total;
}

void Checkpoint::save(const std::string& path, const Model& model,
                      const AdamW& opt, const TrainState& state) {
    save(capture(model, opt, state), path);
}

void Checkpoint::save(const std::string& path, const Model& model,
                      const Lion& opt, const TrainState& state) {
    save(capture(model, opt, state), path);
}

void Checkpoint::save(const std::string& path, const Model& model,
                      const Muon& opt, const TrainState& state) {
    save(capture(model, opt, state), path);
}

void Checkpoint::save(const CheckpointSnapshot& snapshot, const std::string& path) {
    GAI_CHECK(snapshot.config.num_layers > 0,
              "checkpoint snapshot has invalid model layer count");
    GAI_CHECK(snapshot.weights.size() == snapshot.parameter_names.size(),
              "checkpoint snapshot parameter count mismatch");
    GAI_CHECK(snapshot.weights.size() <= 10000,
              "checkpoint snapshot has an implausible parameter count");
    GAI_CHECK(snapshot.moe_bias.size() <= static_cast<size_t>(snapshot.config.num_layers),
              "checkpoint snapshot has more MoE-bias layers than model layers");
    for (size_t i = 0; i < snapshot.parameter_names.size(); ++i) {
        GAI_CHECK(!snapshot.parameter_names[i].empty() &&
                  snapshot.parameter_names[i].size() <= 512,
                  "checkpoint snapshot has an invalid parameter name");
        GAI_CHECK(snapshot.weights[i].defined() &&
                  snapshot.weights[i].dtype() == DType::F32 &&
                  snapshot.weights[i].device() == Device::CPU,
                  "checkpoint snapshots must contain CPU FP32 weights");
    }
    fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    std::error_code pre_ec;
    if (fs::exists(p, pre_ec) && !pre_ec) {
        GAI_CHECK(!fs::is_directory(p, pre_ec), "checkpoint path is a directory: " + path);
    }
    std::string tmp = path + ".tmp";
    struct TmpGuard {
        std::string path;
        bool keep = false;
        ~TmpGuard() {
            if (!keep && !path.empty()) {
                std::error_code ec;
                fs::remove(path, ec);
            }
        }
    } guard{tmp, false};
    {
        std::ofstream f(tmp, std::ios::binary);
        GAI_CHECK(f.good(), "cannot write checkpoint: " + tmp);
        wr(f, CKPT_MAGIC);
        wr(f, CKPT_VERSION);
        wr_config(f, snapshot.config);
        const TrainState& state = snapshot.state;
        wr(f, state.step);
        wr(f, state.tokens_seen);
        wr(f, state.best_val);
        wr(f, state.last_loss);
        wr(f, state.seed);
        wr_loader_v5(f, state.loader);
        wr(f, state.loss_scale);
        wr(f, state.clean_steps);
        wr(f, state.tok_vocab);
        wr_sched_v8(f, state);
        wr(f, state.tok_fingerprint);
        wr_loader_v5(f, state.val_loader);

        u64 bias_layers = snapshot.moe_bias.size();
        wr(f, bias_layers);
        for (const auto& bias : snapshot.moe_bias) {
            u32 count = static_cast<u32>(bias.size());
            wr(f, count);
            f.write(reinterpret_cast<const char*>(bias.data()),
                    static_cast<std::streamsize>(bias.size() * sizeof(float)));
        }

        u64 n = snapshot.weights.size();
        GAI_CHECK(n == snapshot.parameter_names.size(), "checkpoint snapshot parameter count mismatch");
        wr(f, n);
        for (size_t i = 0; i < snapshot.weights.size(); ++i) {
            const std::string& name = snapshot.parameter_names[i];
            u32 len = static_cast<u32>(name.size());
            wr(f, len);
            f.write(name.data(), len);
            u64 ne = static_cast<u64>(snapshot.weights[i].numel());
            wr(f, ne);
            f.write(reinterpret_cast<const char*>(snapshot.weights[i].data_ptr()),
                    static_cast<std::streamsize>(snapshot.weights[i].nbytes()));
        }

        u8 has_opt = snapshot.optimizer.kind == OptimizerSnapshotKind::None ? 0 : 1;
        wr(f, has_opt);
        if (has_opt) {
            u8 kind = snapshot.optimizer.kind == OptimizerSnapshotKind::Lion ? OPT_LION :
                      snapshot.optimizer.kind == OptimizerSnapshotKind::Muon ? OPT_MUON : OPT_ADAMW;
            wr(f, kind);
            write_optimizer_snapshot(f, snapshot.optimizer);
        }
        f.flush();
        GAI_CHECK(f.good(), "checkpoint write/flush failed");
    }
    publish_file(path, tmp);
    guard.keep = true;
}

static bool read_moe_bias(std::istream& f, Model& model, bool present) {
    if (!present) return true;
    u64 layers = 0;
    if (!rd(f, layers) || layers > static_cast<u64>(model.config().num_layers)) return false;
    const int ne = model.config().num_experts;
    for (u64 l = 0; l < layers; ++l) {
        u32 count = 0;
        if (!rd(f, count) || count != static_cast<u32>(ne)) return false;
        std::vector<float> bias(count);
        if (count && !f.read(reinterpret_cast<char*>(bias.data()),
                             static_cast<std::streamsize>(count * sizeof(float)))) return false;
        for (float v : bias) if (!std::isfinite(v)) return false;
        model.set_moe_bias(static_cast<int>(l), bias.data(), bias.size());
    }
    return true;
}

static bool check_no_trailing(std::istream& f, bool strict) {
    if (f.peek() != std::char_traits<char>::eof()) {
        if (strict) {
            log_error("exact resume: checkpoint has trailing bytes after the "
                      "optimizer state (concatenated/corrupt file)");
            return false;
        }
        log_warn("[ckpt] checkpoint has trailing bytes after the optimizer state (ignored)");
    }
    return true;
}

bool Checkpoint::load(const std::string& path, Model& model, AdamW* opt, TrainState& state,
                      bool* out_moments_restored, bool strict) {
    if (out_moments_restored) *out_moments_restored = false;
    std::ifstream f(path, std::ios::binary);
    if (!f.good()) return false;

    u32 magic = 0, version = 0;
    if (!rd(f, magic) || magic != CKPT_MAGIC) return false;
    if (!rd(f, version) || !checkpoint_version_supported(version)) return false;

    ModelConfig cfg{};
    if (version >= 17u) {
        if (!rd_config_v17(f, cfg)) { log_error("[peek] v17 config read failed"); return false; }
    } else if (version == 16u) {
        if (!rd_config_v16(f, cfg)) return false;
    } else if (version >= 15u) {
        if (!rd_config_v15(f, cfg)) return false;
    } else if (version >= 14u) {
        if (!rd_config_v14(f, cfg)) return false;
    } else if (version >= 13u) {
        if (!rd_config_v13(f, cfg)) return false;
    } else if (version >= 9u) {
        if (!rd_config_v9(f, cfg)) return false;
    } else if (version >= 6u) {
        if (!rd_config_v6(f, cfg)) return false;
    } else if (version == 5u) {
        if (!rd_config_v5(f, cfg)) return false;
    } else {
        if (!rd(f, cfg)) return false;
    }
    const ModelConfig& mc = model.config();
    if (!arch_match(cfg, mc, strict)) {
        log_error("checkpoint architecture does not match the current model config");
        return false;
    }

    if (!rd_state_prefix(f, state, version) || !valid_train_state(state)) {
        log_error("checkpoint contains a truncated or invalid training state");
        return false;
    }

    if (!read_moe_bias(f, model, version >= 10u)) return false;
    if (state.tok_vocab != 0 && state.tok_vocab != model.config().vocab_size) {
        log_error(strfmt("checkpoint vocab %d != model vocab %d; refusing resume",
                         state.tok_vocab, model.config().vocab_size));
        return false;
    }

    u64 n = 0;
    if (!rd(f, n)) return false;

    if (n > 10000) { log_error("checkpoint corrupt: param count implausible"); return false; }
    std::unordered_set<std::string> seen;
    for (u64 i = 0; i < n; ++i) {
        u32 len = 0;
        if (!rd(f, len) || len > 512) return false;
        if (len == 0) return false;
        std::string name(len, '\0');
        if (!f.read(name.data(), len)) return false;
        if (!seen.insert(name).second) {
            log_error("checkpoint contains duplicate parameter name: " + name);
            return false;
        }
        u64 ne = 0;
        if (!rd(f, ne)) return false;
        Parameter* pp = model.find_parameter(name);
        if (!pp || static_cast<u64>(pp->numel()) != ne) {
            log_error("checkpoint tensor mismatch: " + name);
            return false;
        }
        Tensor cpu(pp->shape, DType::F32, Device::CPU);
        if (!f.read(reinterpret_cast<char*>(cpu.data_ptr()),
                    static_cast<std::streamsize>(cpu.nbytes()))) return false;
        {
            const float* d = cpu.f32();
            const i64 ne = cpu.numel();
            for (i64 j = 0; j < ne; ++j) {
                if (!std::isfinite(d[static_cast<size_t>(j)])) {
                    log_error("checkpoint tensor '" + name +
                              "' contains non-finite payload (corrupt file); refusing load");
                    return false;
                }
            }
        }
        pp->w.copy_from_f32(cpu);
        seen.insert(name);
    }

    for (Parameter* pp : model.parameters()) {
        if (seen.find(pp->name) == seen.end()) {
            if (strict) {
                log_error("exact resume: checkpoint lacks param " + pp->name);
                return false;
            }
            log_warn("checkpoint lacks param " + pp->name + "; keeping fresh init");
        }
    }

    u8 has_opt = 0;
    if (!rd(f, has_opt)) return false;
    if (!has_opt && opt && strict) {
        log_error("exact resume: checkpoint carries no optimizer state; "
                  "use resume_mode: migrate to accept a weights-only resume");
        return false;
    }
    if (version == 3u) {

        if (has_opt && opt) {
            if (!opt->load_state(f, version >= 7u ? OPT_STATE_CURRENT : OPT_STATE_LEGACY, strict)) {
                if (strict) { log_error("exact resume: legacy v3 optimizer state unreadable"); return false; }
                log_warn("optimizer state could not be restored; continuing with fresh moments");
            } else if (out_moments_restored) *out_moments_restored = true;
        }
        return check_no_trailing(f, strict);
    }
    u8 kind = OPT_ADAMW;
    if (has_opt && !rd(f, kind)) return false;
    if (has_opt && opt) {
        if (kind != OPT_ADAMW) {
            if (strict) {
                log_error("exact resume: checkpoint holds a different optimizer kind");
                return false;
            }
            log_warn("checkpoint holds lion moments but trainer uses adamw; starting fresh moments");
            return true;
        }
        if (!opt->load_state(f, version >= 7u ? OPT_STATE_CURRENT : OPT_STATE_LEGACY, strict)) {
            if (strict) { log_error("exact resume: adamw state unreadable"); return false; }
            log_warn("optimizer state could not be restored; continuing with fresh moments");
        } else if (out_moments_restored) *out_moments_restored = true;
    } else if (has_opt && !opt && strict) {
        log_error("exact resume: checkpoint carries optimizer state but no optimizer was supplied");
        return false;
    } else if (has_opt && !opt) {
        f.seekg(0, std::ios::end);
    }
    return check_no_trailing(f, strict);
}

bool Checkpoint::load(const std::string& path, Model& model, Lion* opt, TrainState& state,
                      bool* out_moments_restored, bool strict) {
    if (out_moments_restored) *out_moments_restored = false;
    std::ifstream f(path, std::ios::binary);
    if (!f.good()) return false;

    u32 magic = 0, version = 0;
    if (!rd(f, magic) || magic != CKPT_MAGIC) return false;

    if (!rd(f, version) || !checkpoint_version_supported(version)) return false;
    bool is_legacy = (version < 5u);

    ModelConfig cfg{};
    if (version >= 17u) {
        if (!rd_config_v17(f, cfg)) { log_error("[peek] v17 config read failed"); return false; }
    } else if (version == 16u) {
        if (!rd_config_v16(f, cfg)) return false;
    } else if (version >= 15u) {
        if (!rd_config_v15(f, cfg)) return false;
    } else if (version >= 14u) {
        if (!rd_config_v14(f, cfg)) return false;
    } else if (version >= 13u) {
        if (!rd_config_v13(f, cfg)) return false;
    } else if (version >= 9u) {
        if (!rd_config_v9(f, cfg)) return false;
    } else if (version >= 6u) {
        if (!rd_config_v6(f, cfg)) return false;
    } else if (version == 5u) {
        if (!rd_config_v5(f, cfg)) return false;
    } else {
        if (!rd(f, cfg)) return false;
    }
    const ModelConfig& mc = model.config();
    if (!arch_match(cfg, mc, strict)) {
        log_error("checkpoint architecture does not match the current model config");
        return false;
    }

    if (!rd_state_prefix(f, state, version) || !valid_train_state(state)) {
        log_error("checkpoint contains a truncated or invalid training state");
        return false;
    }
    if (!read_moe_bias(f, model, version >= 10u)) return false;
    if (state.tok_vocab != 0 && state.tok_vocab != model.config().vocab_size) {
        log_error(strfmt("checkpoint vocab %d != model vocab %d; refusing resume",
                         state.tok_vocab, model.config().vocab_size));
        return false;
    }

    u64 n = 0;
    if (!rd(f, n)) return false;

    if (n > 10000) { log_error("checkpoint corrupt: param count implausible"); return false; }
    std::unordered_set<std::string> seen_lion;
    for (u64 i = 0; i < n; ++i) {
        u32 len = 0;
        if (!rd(f, len) || len > 512) return false;
        if (len == 0) return false;
        std::string name(len, '\0');
        if (!f.read(name.data(), len)) return false;
        if (!seen_lion.insert(name).second) {
            log_error("checkpoint contains duplicate parameter name: " + name);
            return false;
        }
        u64 ne = 0;
        if (!rd(f, ne)) return false;
        Parameter* pp = model.find_parameter(name);
        if (!pp || static_cast<u64>(pp->numel()) != ne) {
            log_error("checkpoint tensor mismatch: " + name);
            return false;
        }
        Tensor cpu(pp->shape, DType::F32, Device::CPU);
        if (!f.read(reinterpret_cast<char*>(cpu.data_ptr()),
                    static_cast<std::streamsize>(cpu.nbytes()))) return false;
        {
            const float* d = cpu.f32();
            const i64 ne = cpu.numel();
            for (i64 j = 0; j < ne; ++j) {
                if (!std::isfinite(d[static_cast<size_t>(j)])) {
                    log_error("checkpoint tensor '" + name +
                              "' contains non-finite payload (corrupt file); refusing load");
                    return false;
                }
            }
        }
        pp->w.copy_from_f32(cpu);
        seen_lion.insert(name);
    }
    for (Parameter* pp : model.parameters()) {
        if (seen_lion.find(pp->name) == seen_lion.end()) {
            if (strict) {
                log_error("exact resume: checkpoint lacks param " + pp->name);
                return false;
            }
            log_warn("checkpoint lacks param " + pp->name + "; keeping fresh init");
        }
    }

    u8 has_opt = 0;
    if (!rd(f, has_opt)) return false;
    if (is_legacy) {

        if (has_opt) {
            if (strict) {
                log_error("exact resume: legacy checkpoint cannot supply lion moments");
                return false;
            }
            log_warn("checkpoint is legacy (v3/v4) but trainer uses lion; "
                     "weights/schedule restored, moments restart fresh");
        }
        return true;
    }
    u8 kind = OPT_ADAMW;
    if (has_opt && !rd(f, kind)) return false;
    if (has_opt && opt) {
        if (kind != OPT_LION) {
            if (strict) {
                log_error("exact resume: checkpoint holds a different optimizer kind");
                return false;
            }
            log_warn("checkpoint holds adamw moments but trainer uses lion; starting fresh moments");
            return true;
        }
        if (!opt->load_state(f, version >= 7u ? OPT_STATE_CURRENT : OPT_STATE_LEGACY, strict)) {
            if (strict) { log_error("exact resume: lion state unreadable"); return false; }
            log_warn("lion state could not be restored; continuing with fresh moments");
        } else if (out_moments_restored) *out_moments_restored = true;
    } else if (has_opt && !opt && strict) {
        log_error("exact resume: checkpoint carries optimizer state but no optimizer was supplied");
        return false;
    } else if (has_opt && !opt) {
        f.seekg(0, std::ios::end);
    }
    return check_no_trailing(f, strict);
}

bool Checkpoint::load(const std::string& path, Model& model, Muon* opt, TrainState& state,
                      bool* out_moments_restored, bool strict) {
    if (out_moments_restored) *out_moments_restored = false;

    std::ifstream f(path, std::ios::binary);
    if (!f.good()) return false;

    u32 magic = 0, version = 0;
    if (!rd(f, magic) || magic != CKPT_MAGIC) return false;
    if (!rd(f, version) || !checkpoint_version_supported(version)) return false;

    bool is_legacy = (version < 5u);

    ModelConfig cfg{};
    if (version >= 17u) {
        if (!rd_config_v17(f, cfg)) { log_error("[peek] v17 config read failed"); return false; }
    } else if (version == 16u) {
        if (!rd_config_v16(f, cfg)) return false;
    } else if (version >= 15u) {
        if (!rd_config_v15(f, cfg)) return false;
    } else if (version >= 14u) {
        if (!rd_config_v14(f, cfg)) return false;
    } else if (version >= 13u) {
        if (!rd_config_v13(f, cfg)) return false;
    } else if (version >= 9u) {
        if (!rd_config_v9(f, cfg)) return false;
    } else if (version >= 6u) {
        if (!rd_config_v6(f, cfg)) return false;
    } else if (version == 5u) {
        if (!rd_config_v5(f, cfg)) return false;
    } else {
        if (!rd(f, cfg)) return false;
    }
    const ModelConfig& mc = model.config();
    if (!arch_match(cfg, mc, strict)) {
        log_error("checkpoint architecture does not match the current model config");
        return false;
    }

    if (!rd_state_prefix(f, state, version) || !valid_train_state(state)) {
        log_error("checkpoint contains a truncated or invalid training state");
        return false;
    }
    if (!read_moe_bias(f, model, version >= 10u)) return false;
    if (state.tok_vocab != 0 && state.tok_vocab != model.config().vocab_size) {
        log_error(strfmt("checkpoint vocab %d != model vocab %d; refusing resume",
                         state.tok_vocab, model.config().vocab_size));
        return false;
    }

    u64 n = 0;
    if (!rd(f, n)) return false;

    if (n > 10000) { log_error("checkpoint corrupt: param count implausible"); return false; }
    std::unordered_set<std::string> seen_muon;
    for (u64 i = 0; i < n; ++i) {
        u32 len = 0;
        if (!rd(f, len) || len > 512) return false;
        if (len == 0) return false;
        std::string name(len, '\0');
        if (!f.read(name.data(), len)) return false;
        if (!seen_muon.insert(name).second) {
            log_error("checkpoint contains duplicate parameter name: " + name);
            return false;
        }
        u64 ne = 0;
        if (!rd(f, ne)) return false;
        Parameter* pp = model.find_parameter(name);
        if (!pp || static_cast<u64>(pp->numel()) != ne) {
            log_error("checkpoint tensor mismatch: " + name);
            return false;
        }
        Tensor cpu(pp->shape, DType::F32, Device::CPU);
        if (!f.read(reinterpret_cast<char*>(cpu.data_ptr()),
                    static_cast<std::streamsize>(cpu.nbytes()))) return false;
        {
            const float* d = cpu.f32();
            const i64 ne = cpu.numel();
            for (i64 j = 0; j < ne; ++j) {
                if (!std::isfinite(d[static_cast<size_t>(j)])) {
                    log_error("checkpoint tensor '" + name +
                              "' contains non-finite payload (corrupt file); refusing load");
                    return false;
                }
            }
        }
        pp->w.copy_from_f32(cpu);
        seen_muon.insert(name);
    }
    for (Parameter* pp : model.parameters()) {
        if (seen_muon.find(pp->name) == seen_muon.end()) {
            if (strict) {
                log_error("exact resume: checkpoint lacks param " + pp->name);
                return false;
            }
            log_warn("checkpoint lacks param " + pp->name + "; keeping fresh init");
        }
    }

    u8 has_opt = 0;
    if (!rd(f, has_opt)) return false;
    if (is_legacy) {

        if (has_opt) {
            if (strict) {
                log_error("exact resume: legacy checkpoint cannot supply muon moments");
                return false;
            }
            log_warn("checkpoint is legacy but trainer uses muon; "
                     "weights/schedule restored, moments restart fresh");
        }
        return true;
    }
    u8 kind = OPT_ADAMW;
    if (has_opt && !rd(f, kind)) return false;
    if (has_opt && opt) {
        if (kind != OPT_MUON) {
            if (strict) {
                log_error("exact resume: checkpoint holds a different optimizer kind");
                return false;
            }
            log_warn("checkpoint holds other-optimizer moments but trainer uses muon; starting fresh moments");
            return true;
        }
        if (!opt->load_state(f, version >= 7u ? OPT_STATE_CURRENT : OPT_STATE_LEGACY, strict)) {
            if (strict) { log_error("exact resume: muon state unreadable"); return false; }
            log_warn("muon state could not be restored; continuing with fresh moments");
        } else if (out_moments_restored) *out_moments_restored = true;
    } else if (has_opt && !opt && strict) {
        log_error("exact resume: checkpoint carries optimizer state but no optimizer was supplied");
        return false;
    } else if (has_opt && !opt) {
        f.seekg(0, std::ios::end);
    }
    return check_no_trailing(f, strict);
}

bool Checkpoint::peek(const std::string& path, ModelConfig& cfg, TrainState& state) {
    std::ifstream f(path, std::ios::binary);
    if (!f.good()) { log_error("[peek] cannot open: " + path); return false; }
    u32 magic = 0, version = 0;
    if (!rd(f, magic) || magic != CKPT_MAGIC) { log_error("[peek] bad magic in " + path); return false; }
    if (!rd(f, version) || !checkpoint_version_supported(version)) { log_error("[peek] unsupported version " + std::to_string(version) + " in " + path); return false; }
    log_info(strfmt("[peek] version=%u path=%s", version, path.c_str()));
    if (version >= 17u) {
        if (!rd_config_v17(f, cfg)) { log_error("[peek] v17 config read failed"); return false; }
    } else if (version == 16u) {
        if (!rd_config_v16(f, cfg)) return false;
    } else if (version >= 15u) {
        if (!rd_config_v15(f, cfg)) return false;
    } else if (version >= 14u) {
        if (!rd_config_v14(f, cfg)) return false;
    } else if (version >= 13u) {
        if (!rd_config_v13(f, cfg)) return false;
    } else if (version >= 9u) {
        if (!rd_config_v9(f, cfg)) return false;
    } else if (version >= 6u) {
        if (!rd_config_v6(f, cfg)) return false;
    } else if (version == 5u) {
        if (!rd_config_v5(f, cfg)) return false;
    } else {
        if (!rd(f, cfg)) return false;
    }

    if (!rd_state_prefix(f, state, version) || !valid_train_state(state)) {
        log_error("[peek] truncated or invalid training state in " + path);
        return false;
    }
    return true;
}

std::string Checkpoint::latest_in(const std::string& dir) {
    std::error_code ec;
    if (!fs::exists(dir, ec)) return "";
    std::string last = (fs::path(dir) / "last.ckpt").string();
    if (fs::exists(last, ec)) return last;
    const std::string backup = last + ".bak";
    if (fs::exists(backup, ec)) return backup;

    std::vector<std::string> found;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        if (ec) break;
        std::error_code file_ec;
        if (!e.is_regular_file(file_ec) || file_ec) continue;
        if (e.path().extension() == ".ckpt") found.push_back(e.path().string());
    }
    if (found.empty()) return "";
    std::sort(found.begin(), found.end());
    return found.back();
}

}
