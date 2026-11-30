#include "core/ops_cpu.h"
#include "core/dtype.h"
#include "core/simd_cpu.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#include <limits>

#ifdef GAI_OPENMP
#include <omp.h>
#endif

namespace gai {
namespace cpu {

// ══════════════════════════════════════════════════════════════════════════════
// Flash Attention — CPU Implementation (Online Softmax)
// ──────────────────────────────────────────────────────────────────────────────
// Algorithm: Dao et al. "FlashAttention" (2022) adapted for CPU.
// Key idea: process K/V in BLOCKS → never materialise the full T×T score matrix.
// Memory: O(T·hd) instead of O(T²) — critical for long contexts.
//
// When probs == nullptr, forward uses online softmax and does not retain a
// T×T matrix. Training backward recomputes row probabilities from Q/K and the
// saved attention output, so the full matrix is not required.
// Materialize probabilities only for callers that explicitly request them.
// ══════════════════════════════════════════════════════════════════════════════

// Block size: chosen to fit one KV block in L1/L2 cache.
// 64 tokens × 128 head_dim × 4 bytes = 32 KB (fits in 32 KB L1D on most CPUs)
static constexpr int FA_BLOCK = 64;

// flash_attn_head: computes one (batch, head) output using online softmax.
// No T×T buffer; only FA_BLOCK scratch per thread.
static void flash_attn_head(
        const float* q_bh,   // [T, hd]  — query for this (b,h)
        const float* k_bkv,  // [T, hd]  — key for this (b, kvh)
        const float* v_bkv,  // [T, hd]  — value for this (b, kvh)
        float*       o_bh,   // [T, hd]  — output for this (b,h)
        int T, int hd, int q_stride, int kv_stride, int out_stride,
        float scale, int window,
        const i32* seg_b,    // [T] segment ids for batch b (nullable)
        int t_query)         // which query token (-1 = all tokens)
{
    const int t_start = (t_query >= 0) ? t_query : 0;
    const int t_end   = (t_query >= 0) ? t_query + 1 : T;

    for (int tq = t_start; tq < t_end; ++tq) {
        const float* qh = q_bh + static_cast<size_t>(tq) * q_stride;
        float*       oh = o_bh + static_cast<size_t>(tq) * out_stride;

        // Online softmax state
        float m = -std::numeric_limits<float>::infinity();  // running max
        float lse = 0.f;                                    // ∑ exp(s - m)
        std::memset(oh, 0, sizeof(float) * static_cast<size_t>(hd));

        const int j_end = tq + 1; // causal: only attend to j <= tq
        const int j_start = (window > 0) ? std::max(0, tq - window + 1) : 0;
        const i32 seg_tq = seg_b ? seg_b[tq] : 0;

        // ── Iterate over KV blocks ─────────────────────────────────────────
        for (int jb = j_start; jb < j_end; jb += FA_BLOCK) {
            const int jb_end = std::min(jb + FA_BLOCK, j_end);

            // Compute scores for this block
            float s_buf[FA_BLOCK];
            float m_new = m;
            for (int j = jb; j < jb_end; ++j) {
                // Segment mask
                if (seg_b) {
                    i32 seg_j = seg_b[j];
                    if (seg_tq >= 0 && seg_j != seg_tq) {
                        s_buf[j - jb] = -std::numeric_limits<float>::infinity();
                        continue;
                    }
                }
                s_buf[j - jb] = dot_f32(qh, k_bkv + static_cast<size_t>(j) * kv_stride, hd) * scale;
                m_new = std::max(m_new, s_buf[j - jb]);
            }

            // A packed-sequence block can be entirely masked. Skipping it avoids
            // exp(-inf - -inf), which would otherwise inject NaNs into the output.
            if (m_new == -std::numeric_limits<float>::infinity()) continue;

            // Rescale accumulated output with new max
            if (m_new > m) {
                const float alpha = std::exp(m - m_new);
                for (int d = 0; d < hd; ++d) oh[d] *= alpha;
                lse *= alpha;
                m = m_new;
            }

            // Accumulate: o += softmax_weights * V
            for (int j = jb; j < jb_end; ++j) {
                const float ej = std::exp(s_buf[j - jb] - m);
                lse += ej;
                axpy_f32(oh, v_bkv + static_cast<size_t>(j) * kv_stride, ej, hd);
            }
        }

        // Normalise
        if (lse > 0.f) {
            const float inv_lse = 1.f / lse;
            for (int d = 0; d < hd; ++d) oh[d] *= inv_lse;
        }
    }
}

// Incremental causal attention over a KV prefix and the current query chunk.
// This CPU reference uses online softmax and supports both F32 and F16 KV storage.
void attention_forward_kv_ex(const float* q, const void* k, const void* v,
                             bool kv_fp16, float* out, int B, int Tq, int Tk,
                             int H, int KV, int hd, int q_pos_offset,
                             float scale, int window) {
    if (B <= 0 || Tq <= 0) return;
    GAI_CHECK(q && k && v && out, "attention_forward_kv_ex: null tensor");
    GAI_CHECK(Tk > 0 && H > 0 && KV > 0 && H % KV == 0 && hd > 0 &&
              window >= 0 && std::isfinite(scale),
              "attention_forward_kv_ex: invalid attention geometry/window/scale");
    GAI_CHECK(B <= std::numeric_limits<int>::max() / H,
              "attention_forward_kv_ex: B*H exceeds INT_MAX");
    GAI_CHECK(q_pos_offset >= 0 && q_pos_offset <= Tk &&
              Tq <= Tk - q_pos_offset,
              "attention_forward_kv_ex: query positions exceed KV length");

    const int group = H / KV;
    const float* k32 = kv_fp16 ? nullptr : static_cast<const float*>(k);
    const float* v32 = kv_fp16 ? nullptr : static_cast<const float*>(v);
    const u16* k16 = kv_fp16 ? static_cast<const u16*>(k) : nullptr;
    const u16* v16 = kv_fp16 ? static_cast<const u16*>(v) : nullptr;

#ifdef GAI_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int bh = 0; bh < B * H; ++bh) {
        const int b = bh / H;
        const int h = bh % H;
        const int kvh = h / group;
        for (int tq = 0; tq < Tq; ++tq) {
            const int q_abs = q_pos_offset + tq;
            const int j0 = (window > 0) ? std::max(0, q_abs - window + 1) : 0;
            const float* qrow =
                q + ((static_cast<size_t>(b) * Tq + tq) * H + h) * hd;
            float* outrow =
                out + ((static_cast<size_t>(b) * Tq + tq) * H + h) * hd;
            std::fill(outrow, outrow + hd, 0.0f);

            float m = -std::numeric_limits<float>::infinity();
            float l = 0.0f;
            for (int j = j0; j <= q_abs; ++j) {
                const size_t base =
                    ((static_cast<size_t>(b) * Tk + j) * KV + kvh) * hd;
                double dot = 0.0;
                for (int c = 0; c < hd; ++c) {
                    const float kval = kv_fp16 ? fp16_to_fp32(k16[base + c])
                                               : k32[base + c];
                    dot += static_cast<double>(qrow[c]) * kval;
                }
                const float score = static_cast<float>(dot) * scale;
                const float m_next = std::max(m, score);
                const float alpha = std::isfinite(m) ? std::exp(m - m_next) : 0.0f;
                const float beta = std::isfinite(m_next) ? std::exp(score - m_next) : 0.0f;
                l = l * alpha + beta;
                for (int c = 0; c < hd; ++c) {
                    const float vval = kv_fp16 ? fp16_to_fp32(v16[base + c])
                                               : v32[base + c];
                    outrow[c] = outrow[c] * alpha + beta * vval;
                }
                m = m_next;
            }
            if (l > 0.0f) {
                const float inv = 1.0f / l;
                for (int c = 0; c < hd; ++c) outrow[c] *= inv;
            }
        }
    }
}

// ── attention_forward_ex: Flash path when probs==nullptr, standard otherwise ─
void attention_forward_ex(const float* q, const float* k, const float* v,
                          float* out, float* probs,
                          int B, int T, int H, int KV, int hd, float scale, int window,
                          const i32* segment_ids) {
    if (B <= 0 || T <= 0) return;
    GAI_CHECK(q && k && v && out, "attention_forward_ex: null tensor");
    GAI_CHECK(H > 0 && KV > 0 && H % KV == 0 && hd > 0 &&
              window >= 0 && std::isfinite(scale),
              "attention_forward_ex: invalid attention geometry/window/scale");
    GAI_CHECK(B <= std::numeric_limits<int>::max() / H,
              "attention_forward_ex: B*H exceeds INT_MAX");
    const int group = H / KV;
    const size_t qs  = static_cast<size_t>(T) * H  * hd;
    const size_t kvs = static_cast<size_t>(T) * KV * hd;

    // ── Flash Attention path (inference / no-grad eval) ─────────────────────
    if (!probs) {
#ifdef GAI_OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (int bh = 0; bh < B * H; ++bh) {
            const int b   = bh / H;
            const int h   = bh % H;
            const int kvh = h / group;
            const i32* seg_b = segment_ids ? segment_ids + static_cast<size_t>(b) * T : nullptr;

            flash_attn_head(
                q   + static_cast<size_t>(b) * qs  + static_cast<size_t>(h) * hd,
                k   + static_cast<size_t>(b) * kvs + static_cast<size_t>(kvh) * hd,
                v   + static_cast<size_t>(b) * kvs + static_cast<size_t>(kvh) * hd,
                out + static_cast<size_t>(b) * qs  + static_cast<size_t>(h) * hd,
                T, hd, H * hd, KV * hd, H * hd,
                scale, window, seg_b, -1);
        }
        return;
    }

    // ── Standard path (training: needs full probs matrix for backward) ───────
    // Keeps the original O(T²) but with the same numerical stability.
#ifdef GAI_OPENMP
    #pragma omp parallel
#endif
    {
        thread_local std::vector<float> tls;
        if (tls.size() < static_cast<size_t>(T)) tls.resize(static_cast<size_t>(T));
        float* s = tls.data();
#ifdef GAI_OPENMP
        #pragma omp for schedule(static)
#endif
    for (int bh = 0; bh < B * H; ++bh) {
        {
            int b = bh / H;
            int h = bh % H;
            int kvh = h / group;
            for (int t = 0; t < T; ++t) {
                const float* qh = q + static_cast<size_t>(b) * qs + (static_cast<size_t>(t) * H + h) * hd;
                int j0 = (window > 0) ? (t - window + 1 > 0 ? t - window + 1 : 0) : 0;
                int len = t + 1 - j0;
                const i32 seg_t = segment_ids ? segment_ids[static_cast<size_t>(b) * T + t] : 0;
                float mx = -3.4e38f;
                for (int j = j0; j <= t; ++j) {
                    i32 seg_j = segment_ids ? segment_ids[static_cast<size_t>(b) * T + j] : 0;
                    if (segment_ids && seg_t >= 0 && seg_j != seg_t) {
                        s[static_cast<size_t>(j - j0)] = -3.4e38f;
                        continue;
                    }
                    const float* kh = k + static_cast<size_t>(b) * kvs + (static_cast<size_t>(j) * KV + kvh) * hd;
                    float d = dot_f32(qh, kh, hd) * scale;
                    s[static_cast<size_t>(j - j0)] = d;
                    mx = std::max(mx, d);
                }
                float sum = 0.f;
                for (int j = 0; j < len; ++j) {
                    float value = s[static_cast<size_t>(j)];
                    value = value < -3.0e38f ? 0.0f : std::exp(value - mx);
                    s[static_cast<size_t>(j)] = value;
                    sum += s[static_cast<size_t>(j)];
                }
                float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
                float* o = out + static_cast<size_t>(b) * qs + (static_cast<size_t>(t) * H + h) * hd;
                std::memset(o, 0, sizeof(float) * static_cast<size_t>(hd));
                for (int j = 0; j < len; ++j) {
                    float p = s[static_cast<size_t>(j)] * inv;
                    s[static_cast<size_t>(j)] = p;
                    const float* vh = v + static_cast<size_t>(b) * kvs + (static_cast<size_t>(j + j0) * KV + kvh) * hd;
                    axpy_f32(o, vh, p, hd);
                }
                if (probs) {
                    float* pr = probs + ((static_cast<size_t>(b) * H + h) * T + t) * T;
                    std::memset(pr, 0, sizeof(float) * static_cast<size_t>(T));
                    std::memcpy(pr + j0, s, sizeof(float) * static_cast<size_t>(len));
                }
            }
        }
    }
    }
}

void attention_backward_ex(const float* q, const float* k, const float* v,
                           const float* attn_out, const float* dout,
                           float* dq, float* dk, float* dv,
                           int B, int T, int H, int KV, int hd, float scale, int window,
                           const i32* segment_ids) {
    if (B <= 0 || T <= 0) return;
    GAI_CHECK(q && k && v && attn_out && dout && dq && dk && dv,
              "attention_backward_ex: null tensor");
    GAI_CHECK(H > 0 && KV > 0 && H % KV == 0 && hd > 0 &&
              window >= 0 && std::isfinite(scale),
              "attention_backward_ex: invalid attention geometry/window/scale");
    GAI_CHECK(B <= std::numeric_limits<int>::max() / H &&
              B <= std::numeric_limits<int>::max() / KV,
              "attention_backward_ex: batch/head geometry exceeds INT_MAX");

    const int group = H / KV;
    const size_t qs = static_cast<size_t>(T) * H * hd;
    const size_t kvs = static_cast<size_t>(T) * KV * hd;

#ifdef GAI_OPENMP
    #pragma omp parallel
#endif
    {
        thread_local std::vector<float> scores;
        if (scores.size() < static_cast<size_t>(T))
            scores.resize(static_cast<size_t>(T));
#ifdef GAI_OPENMP
        #pragma omp for schedule(static)
#endif
        // One worker owns a complete KV head. This avoids races while
        // accumulating dK/dV from all query heads in the GQA group.
        for (int bkv = 0; bkv < B * KV; ++bkv) {
            const int b = bkv / KV;
            const int kvh = bkv % KV;
            const i32* seg_b = segment_ids
                ? segment_ids + static_cast<size_t>(b) * T : nullptr;

            for (int hg = 0; hg < group; ++hg) {
                const int h = kvh * group + hg;
                for (int t = 0; t < T; ++t) {
                    const int j0 = (window > 0) ? std::max(0, t - window + 1) : 0;
                    const i32 seg_t = seg_b ? seg_b[t] : 0;
                    const float* qrow =
                        q + static_cast<size_t>(b) * qs +
                        (static_cast<size_t>(t) * H + h) * hd;
                    const float* orow =
                        attn_out + static_cast<size_t>(b) * qs +
                        (static_cast<size_t>(t) * H + h) * hd;
                    const float* gorow =
                        dout + static_cast<size_t>(b) * qs +
                        (static_cast<size_t>(t) * H + h) * hd;
                    float* dqrow =
                        dq + static_cast<size_t>(b) * qs +
                        (static_cast<size_t>(t) * H + h) * hd;

                    // Recompute the row's softmax normalizer; no [T,T]
                    // probability cache is retained from the forward pass.
                    float row_max = -std::numeric_limits<float>::infinity();
                    for (int j = j0; j <= t; ++j) {
                        if (seg_b && seg_t >= 0 && seg_b[j] != seg_t) {
                            scores[static_cast<size_t>(j)] =
                                -std::numeric_limits<float>::infinity();
                            continue;
                        }
                        const float* kj =
                            k + static_cast<size_t>(b) * kvs +
                            (static_cast<size_t>(j) * KV + kvh) * hd;
                        const float score = dot_f32(qrow, kj, hd) * scale;
                        scores[static_cast<size_t>(j)] = score;
                        row_max = std::max(row_max, score);
                    }
                    if (!std::isfinite(row_max)) continue;

                    float row_sum = 0.0f;
                    for (int j = j0; j <= t; ++j) {
                        const float score = scores[static_cast<size_t>(j)];
                        if (!std::isfinite(score)) continue;
                        row_sum += std::exp(score - row_max);
                    }
                    if (!(row_sum > 0.0f) || !std::isfinite(row_sum)) continue;

                    // Delta = sum_j(P_j * dP_j) = dot(dO, O), where O is
                    // the saved forward attention output for this query.
                    const float delta = dot_f32(gorow, orow, hd);
                    const float inv_sum = 1.0f / row_sum;
                    for (int j = j0; j <= t; ++j) {
                        const float score = scores[static_cast<size_t>(j)];
                        if (!std::isfinite(score)) continue;
                        const float p = std::exp(score - row_max) * inv_sum;
                        const float* kj =
                            k + static_cast<size_t>(b) * kvs +
                            (static_cast<size_t>(j) * KV + kvh) * hd;
                        const float* vj =
                            v + static_cast<size_t>(b) * kvs +
                            (static_cast<size_t>(j) * KV + kvh) * hd;
                        const float dp = dot_f32(gorow, vj, hd);
                        const float ds = p * (dp - delta) * scale;

                        float* dkj =
                            dk + static_cast<size_t>(b) * kvs +
                            (static_cast<size_t>(j) * KV + kvh) * hd;
                        float* dvj =
                            dv + static_cast<size_t>(b) * kvs +
                            (static_cast<size_t>(j) * KV + kvh) * hd;
                        axpy_f32(dqrow, kj, ds, hd);
                        axpy_f32(dkj, qrow, ds, hd);
                        axpy_f32(dvj, gorow, p, hd);
                    }
                }
            }
        }
    }
}

static inline size_t decode_ring_slot(int j, int pinned_prefix, int ring_start, int ring_capacity) {
    if (j < pinned_prefix) return static_cast<size_t>(j);
    const int cap = ring_capacity > 0 ? ring_capacity : 1;
    return static_cast<size_t>(pinned_prefix) +
           static_cast<size_t>((ring_start + (j - pinned_prefix)) % cap);
}

void attention_decode_ring(const float* q, const float* kcache, const float* vcache,
                           float* out, int H, int KV, int hd, int ring_start,
                           int pinned_prefix, int cur_len, int cache_max,
                           float scale, float* scratch, int window) {
    GAI_CHECK(H > 0 && KV > 0 && hd > 0, "attention_decode_ring: empty shape");
    GAI_CHECK(q && kcache && vcache && out,
              "attention_decode_ring: null tensor");
    GAI_CHECK(scratch || cur_len == 0,
              "attention_decode_ring: null scratch for non-empty cache");
    GAI_CHECK(window >= 0 && std::isfinite(scale),
              "attention_decode_ring: invalid window or scale");
    GAI_CHECK(H % KV == 0, "attention_decode_ring: H must be a multiple of KV");
    GAI_CHECK(cur_len >= 0 && cache_max >= 0 && cur_len <= cache_max,
              "attention_decode_ring: length exceeds cache capacity");
    GAI_CHECK(pinned_prefix >= 0 && pinned_prefix <= cur_len,
              "attention_decode_ring: pinned prefix out of range");
    const int ring_capacity = cache_max - pinned_prefix;
    if (cur_len > pinned_prefix) {
        GAI_CHECK(ring_capacity > 0, "attention_decode_ring: ring has no rolling slots");
        GAI_CHECK(ring_start >= 0 && ring_start < ring_capacity,
                  "attention_decode_ring: ring start out of range");
    }
    const int group = H / KV;
#ifdef GAI_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int h = 0; h < H; ++h) {
        int kvh = h / group;
        float* s = scratch + static_cast<size_t>(h) * static_cast<size_t>(cur_len);
        const float* qh = q + static_cast<size_t>(h) * hd;
        int j0 = (window > 0 && cur_len > window) ? cur_len - window : 0;
        float mx = -3.4e38f;
        for (int j = j0; j < cur_len; ++j) {
            size_t slot = decode_ring_slot(j, pinned_prefix, ring_start, ring_capacity);
            const float* kh = kcache + (slot * static_cast<size_t>(KV) + kvh) * hd;
            float d = dot_f32(qh, kh, hd) * scale;
            s[j] = d;
            mx = std::max(mx, d);
        }
        float sum = 0.f;
        for (int j = j0; j < cur_len; ++j) { s[j] = std::exp(s[j] - mx); sum += s[j]; }
        float inv = sum > 0.f ? 1.0f / sum : 0.0f;
        float* o = out + static_cast<size_t>(h) * hd;
        std::memset(o, 0, sizeof(float) * static_cast<size_t>(hd));
        for (int j = j0; j < cur_len; ++j) {
            size_t slot = decode_ring_slot(j, pinned_prefix, ring_start, ring_capacity);
            const float* vh = vcache + (slot * static_cast<size_t>(KV) + kvh) * hd;
            axpy_f32(o, vh, s[j] * inv, hd);
        }
    }
}

void attention_decode_ring_fp16(const float* q, const u16* kcache, const u16* vcache,
                                float* out, int H, int KV, int hd, int ring_start,
                                int pinned_prefix, int cur_len, int cache_max,
                                float scale, float* scratch, int window) {
    GAI_CHECK(H > 0 && KV > 0 && hd > 0, "attention_decode_ring_fp16: empty shape");
    GAI_CHECK(q && kcache && vcache && out,
              "attention_decode_ring_fp16: null tensor");
    GAI_CHECK(scratch || cur_len == 0,
              "attention_decode_ring_fp16: null scratch for non-empty cache");
    GAI_CHECK(window >= 0 && std::isfinite(scale),
              "attention_decode_ring_fp16: invalid window or scale");
    GAI_CHECK(H % KV == 0, "attention_decode_ring_fp16: H must be a multiple of KV");
    GAI_CHECK(cur_len >= 0 && cache_max >= 0 && cur_len <= cache_max,
              "attention_decode_ring_fp16: length exceeds cache capacity");
    GAI_CHECK(pinned_prefix >= 0 && pinned_prefix <= cur_len,
              "attention_decode_ring_fp16: pinned prefix out of range");
    const int ring_capacity = cache_max - pinned_prefix;
    if (cur_len > pinned_prefix) {
        GAI_CHECK(ring_capacity > 0, "attention_decode_ring_fp16: ring has no rolling slots");
        GAI_CHECK(ring_start >= 0 && ring_start < ring_capacity,
                  "attention_decode_ring_fp16: ring start out of range");
    }
    const int group = H / KV;
#ifdef GAI_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int h = 0; h < H; ++h) {
        int kvh = h / group;
        float* s = scratch + static_cast<size_t>(h) * static_cast<size_t>(cur_len);
        const float* qh = q + static_cast<size_t>(h) * hd;
        int j0 = (window > 0 && cur_len > window) ? cur_len - window : 0;
        float mx = -3.4e38f;
        for (int j = j0; j < cur_len; ++j) {
            size_t slot = decode_ring_slot(j, pinned_prefix, ring_start, ring_capacity);
            const u16* kh = kcache + (slot * static_cast<size_t>(KV) + kvh) * hd;
            float d = 0.0f;
            for (int c = 0; c < hd; ++c) d += qh[c] * fp16_to_fp32(kh[c]);
            d *= scale;
            s[j] = d;
            mx = std::max(mx, d);
        }
        float sum = 0.f;
        for (int j = j0; j < cur_len; ++j) { s[j] = std::exp(s[j] - mx); sum += s[j]; }
        float inv = sum > 0.f ? 1.0f / sum : 0.0f;
        float* o = out + static_cast<size_t>(h) * hd;
        std::memset(o, 0, sizeof(float) * static_cast<size_t>(hd));
        for (int j = j0; j < cur_len; ++j) {
            size_t slot = decode_ring_slot(j, pinned_prefix, ring_start, ring_capacity);
            const u16* vh = vcache + (slot * static_cast<size_t>(KV) + kvh) * hd;
            const float w = s[j] * inv;
            for (int c = 0; c < hd; ++c) o[c] += w * fp16_to_fp32(vh[c]);
        }
    }
}
}
}
