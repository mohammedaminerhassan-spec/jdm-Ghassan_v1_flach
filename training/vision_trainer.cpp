#include "training/vision_trainer.h"
#include "core/json.h"
#include "core/ops.h"
#include "core/device.h"
#include "tokenizer/chat_template.h"
#include "native_vision/image_video_loader.h"
#include <unordered_set>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <filesystem>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

namespace gai {

namespace fs = std::filesystem;

std::vector<VisionSample> load_vision_jsonl(const std::string& path) {
    std::ifstream f(path);
    GAI_CHECK(f.good(), "cannot open vision JSONL dataset: " + path);

    std::vector<VisionSample> samples;
    const fs::path dataset_dir = fs::absolute(fs::path(path)).parent_path();
    auto resolve_media_path = [&](std::string& media_path) {
        if (media_path.empty()) return;
        fs::path resolved(media_path);
        if (resolved.is_relative()) resolved = dataset_dir / resolved;
        std::error_code ec;
        const fs::path absolute_path = fs::absolute(resolved, ec);
        if (!ec) media_path = absolute_path.lexically_normal().string();
    };
    std::string line;
    int line_no = 0;
    while (std::getline(f, line)) {
        ++line_no;
        if (line.empty()) continue;
        size_t first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) continue;

        Json j;
        std::string err;
        GAI_CHECK(Json::parse(line, j, &err),
                  strfmt("vision JSONL parse error at %s:%d: %s", path.c_str(), line_no, err.c_str()));
        GAI_CHECK(j.is_object(), strfmt("vision JSONL line %d must be a JSON object", line_no));

        VisionSample s;
        if (j.has("image")) s.image_path = j.at("image").as_string();
        if (j.has("video")) s.video_path = j.at("video").as_string();
        resolve_media_path(s.image_path);
        resolve_media_path(s.video_path);
        GAI_CHECK(s.image_path.empty() != s.video_path.empty(),
                  strfmt("vision JSONL line %d must specify exactly one of 'image' or 'video'", line_no));

        if (j.has("prompt"))        s.prompt = j.at("prompt").as_string();
        else if (j.has("question")) s.prompt = j.at("question").as_string();
        else if (j.has("user"))     s.prompt = j.at("user").as_string();

        if (j.has("response"))        s.response = j.at("response").as_string();
        else if (j.has("answer"))     s.response = j.at("answer").as_string();
        else if (j.has("assistant"))  s.response = j.at("assistant").as_string();
        else if (j.has("text"))       s.response = j.at("text").as_string();
        if (j.has("thinking")) s.thinking = j.at("thinking").as_string();

        GAI_CHECK(!s.response.empty(), strfmt("vision JSONL line %d has empty response/text", line_no));
        samples.push_back(std::move(s));
    }
    GAI_CHECK(!samples.empty(), "vision JSONL dataset is empty: " + path);
    return samples;
}

// ── Native vision ─────────────────────────────────────────────────────────────
VisionTrainStats run_native_vision_training(Model& model,
                                             const Tokenizer& tok,
                                             const VisionTrainConfig& cfg) {
    GAI_CHECK(model.has_native_vision(),
              "run_native_vision_training: model.native_vision is disabled");
    GAI_CHECK(cfg.max_steps > 0 && cfg.seq_len > 8,
              "run_native_vision_training: invalid max_steps / seq_len");

    const Device dev = model.device();
    const std::vector<VisionSample> samples = load_vision_jsonl(cfg.jsonl_path);
    const int d = model.config().hidden_size;
    const int max_frames = std::max(1, std::min(cfg.max_frames,
                                     model.config().vision_max_frames));

    std::vector<Parameter*> frozen_params;
    std::vector<bool> was_frozen;
    std::vector<Tensor> saved_grads;

    auto vp = model.vision_params();
    const std::unordered_set<Parameter*> vision_params(vp.begin(), vp.end());

    if (!cfg.train_llm) {
        for (Parameter* p : model.parameters()) {
            if (vision_params.count(p)) continue;
            frozen_params.push_back(p);
            was_frozen.push_back(p->frozen);
            saved_grads.push_back(std::move(p->g));
            p->frozen = true;
        }
    }
    model.enable_grad(true);

    AdamWConfig vision_ocfg;
    vision_ocfg.lr = cfg.vision_lr;
    vision_ocfg.weight_decay = cfg.weight_decay;
    AdamWConfig llm_ocfg;
    llm_ocfg.lr = cfg.llm_lr;
    llm_ocfg.weight_decay = cfg.weight_decay;

    std::vector<Parameter*> vision_param_list, llm_param_list;
    for (Parameter* p : model.parameters()) {
        if (p->frozen) continue;
        if (vision_params.count(p)) vision_param_list.push_back(p);
        else llm_param_list.push_back(p);
    }

    std::unique_ptr<AdamW> vision_opt, llm_opt;
    if (!vision_param_list.empty()) {
        for (Parameter* p : llm_param_list) p->frozen = true;
        vision_opt = std::make_unique<AdamW>(model, vision_ocfg);
        for (Parameter* p : llm_param_list) p->frozen = false;
    }
    if (!llm_param_list.empty() && cfg.train_llm) {
        for (Parameter* p : vision_param_list) p->frozen = true;
        llm_opt = std::make_unique<AdamW>(model, llm_ocfg);
        for (Parameter* p : vision_param_list) p->frozen = false;
    }

    Activations act = model.make_activations(1, cfg.seq_len, true);
    std::mt19937_64 rng(cfg.seed);
    std::vector<size_t> order(samples.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::shuffle(order.begin(), order.end(), rng);

    const i32 pad_id = std::max<i32>(0, tok.pad_id());
    Tensor ids_t = Tensor::empty({1, cfg.seq_len}, DType::I32, dev);
    Tensor tgt_t = Tensor::empty({1, cfg.seq_len}, DType::I32, dev);

    VisionTrainStats stats;
    auto t0 = std::chrono::steady_clock::now();

    for (int step = 1; step <= cfg.max_steps; ++step) {
        const size_t pos = static_cast<size_t>(step - 1) % order.size();
        if (step > 1 && pos == 0) std::shuffle(order.begin(), order.end(), rng);
        const VisionSample& s = samples[order[pos]];

        Tensor vis;
        std::vector<VisualAct> saved;
        if (!s.video_path.empty()) {
            VideoBuffer vid = load_video_any(s.video_path, max_frames,
                                             model.config().vision_image_size,
                                             model.config().vision_image_size);
            GAI_CHECK(vid.valid && !vid.frames.empty(),
                      "native vision: failed to decode video: " + s.video_path);
            std::vector<const float*> ptrs;
            ptrs.reserve(vid.frames.size());
            for (const auto& fr : vid.frames) ptrs.push_back(fr.data());
            vis = model.embed_visual_video(ptrs, &saved);
        } else {
            ImageBuffer img = load_image_any(s.image_path,
                                             model.config().vision_image_size,
                                             model.config().vision_image_size);
            GAI_CHECK(img.valid, "native vision: failed to decode image: " + s.image_path);
            VisualAct a;
            vis = model.embed_visual(img.chw_data.data(), &a);
            saved.push_back(std::move(a));
        }
        const int n_vis = static_cast<int>(vis.numel()) / d;
        GAI_CHECK(n_vis > 0, "native vision: no visual tokens produced");

        Message umsg;
        umsg.role = Role::User;
        umsg.content = s.prompt;
        Message amsg;
        amsg.role = Role::Assistant;
        amsg.content = s.response;
        amsg.thinking = s.thinking;
        const ChatTemplate ct = chat_template_from_vocab(tok, !s.thinking.empty());
        std::vector<u8> mask;
        const std::vector<i32> prompt_ids = encode_chat(tok, ct, {umsg}, true, nullptr);
        const std::vector<i32> full_ids  = encode_chat(tok, ct, {umsg, amsg}, false, &mask);
        GAI_CHECK(full_ids.size() >= prompt_ids.size() &&
                  std::equal(prompt_ids.begin(), prompt_ids.end(), full_ids.begin()),
                  "native vision: chat template prefix mismatch");

        std::vector<i32> ids(prompt_ids.begin(), prompt_ids.end());
        const int vis_pos = static_cast<int>(ids.size());
        for (int i = 0; i < n_vis; ++i) ids.push_back(pad_id);
        const size_t rest_start = prompt_ids.size();
        std::vector<u8> sup(ids.size(), 0);
        for (size_t i = rest_start; i < full_ids.size(); ++i) {
            ids.push_back(full_ids[i]);
            sup.push_back(mask[i] ? 1 : 0);
        }
        GAI_CHECK(static_cast<int>(ids.size()) <= cfg.seq_len,
                  "native vision: prompt + visual tokens + response exceed seq_len");

        std::vector<i32> h_ids(static_cast<size_t>(cfg.seq_len), pad_id);
        std::vector<i32> h_tgt(static_cast<size_t>(cfg.seq_len), -100);
        for (int t = 0; t < cfg.seq_len; ++t) {
            if (t < static_cast<int>(ids.size())) h_ids[static_cast<size_t>(t)] = ids[static_cast<size_t>(t)];
            if (t + 1 < static_cast<int>(ids.size()) && sup[static_cast<size_t>(t + 1)])
                h_tgt[static_cast<size_t>(t)] = ids[static_cast<size_t>(t + 1)];
        }
        device_copy(ids_t.ptr<i32>(), dev, h_ids.data(), Device::CPU, sizeof(i32) * static_cast<size_t>(cfg.seq_len));
        device_copy(tgt_t.ptr<i32>(), dev, h_tgt.data(), Device::CPU, sizeof(i32) * static_cast<size_t>(cfg.seq_len));

        Tensor d_vis = Tensor::empty({static_cast<i64>(n_vis), static_cast<i64>(d)}, DType::F32, dev);
        i64 ntok = 0;
        const double loss = model.forward_backward(
            ids_t.ptr<i32>(), tgt_t.ptr<i32>(), 1, cfg.seq_len, act, &ntok,
            1.0f, false, nullptr, nullptr, vis.f32(), vis_pos, n_vis, d_vis.f32());

        size_t off = 0;
        for (const VisualAct& a : saved) {
            const int nt = static_cast<int>(a.patches.dim(0));
            model.visual_backward(a, d_vis.f32() + off * d);
            off += static_cast<size_t>(nt);
        }
        if (vision_opt) vision_opt->step(cfg.vision_lr, 1.0f);
        if (llm_opt) llm_opt->step(cfg.llm_lr, 1.0f);

        if (step == 1) stats.first_loss = loss;
        stats.last_loss = loss;
        stats.steps_done = step;
        if (cfg.log_every > 0 &&
            (step == 1 || step % cfg.log_every == 0 || step == cfg.max_steps)) {
            auto now = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(now - t0).count();
            log_info(strfmt("[native-vision] step %4d/%d | loss %.4f | vis_tok=%d | think=%s | %.2fs",
                            step, cfg.max_steps, loss, n_vis,
                            s.thinking.empty() ? "no" : "yes", sec));
        }
    }

    for (size_t i = 0; i < frozen_params.size(); ++i) {
        frozen_params[i]->frozen = was_frozen[i];
        frozen_params[i]->g = std::move(saved_grads[i]);
    }
    return stats;
}

}
