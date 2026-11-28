#include "training/dataloader.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <type_traits>

namespace fs = std::filesystem;

namespace gai {

namespace {
bool checked_mul_u64(u64 a, u64 b, u64& out) {
    if (b != 0 && a > std::numeric_limits<u64>::max() / b) return false;
    out = a * b;
    return true;
}

bool checked_add_u64(u64 a, u64 b, u64& out) {
    if (a > std::numeric_limits<u64>::max() - b) return false;
    out = a + b;
    return true;
}

// ---- GBIN on-disk format -------------------------------------------------
// All integer fields are fixed-width and stored little-endian, independent of
// host ABI. Header layout:
//   v1 (32 B): magic u32, version u32, dtype u32, flags u32,
//              n_tokens u64, n_docs u64
//   v2 (+16 B): vocab_size u32 @32, reserved u32 @36 (always zero),
//              tok_fingerprint u64 @40
// The v2 field offsets are identical to the historical native-struct layout
// on little-endian hosts, so existing shards remain byte-compatible. Unlike
// the old raw-struct write, the four reserved bytes are always zero instead of
// leaking uninitialized padding, and reads never dereference an unaligned
// pointer (the old `reinterpret_cast<u64*>(img + 40)` was formally UB).
static constexpr size_t kShardHeaderV1 = 32;
static constexpr size_t kShardHeaderV2 = 48;

constexpr bool kHostLittleEndian = (std::endian::native == std::endian::little);

template <typename T>
void store_le(unsigned char* dst, T v) {
    using U = std::make_unsigned_t<T>;
    const U uv = static_cast<U>(v);
    for (size_t i = 0; i < sizeof(T); ++i)
        dst[i] = static_cast<unsigned char>((uv >> (8 * i)) & 0xFFu);
}

template <typename T>
T load_le(const unsigned char* src) {
    using U = std::make_unsigned_t<T>;
    U v = 0;
    for (size_t i = 0; i < sizeof(T); ++i) v |= static_cast<U>(src[i]) << (8 * i);
    return static_cast<T>(v);
}

static bool read_shard_header(std::istream& f, ShardHeader& h) {
    unsigned char img[kShardHeaderV2]{};
    if (!f.read(reinterpret_cast<char*>(img), static_cast<std::streamsize>(kShardHeaderV1)))
        return false;
    h.magic    = load_le<u32>(img + 0);
    h.version  = load_le<u32>(img + 4);
    h.dtype    = load_le<u32>(img + 8);
    h.flags    = load_le<u32>(img + 12);
    h.n_tokens = load_le<u64>(img + 16);
    h.n_docs   = load_le<u64>(img + 24);
    if (h.version >= 2) {
        if (!f.read(reinterpret_cast<char*>(img + kShardHeaderV1),
                    static_cast<std::streamsize>(kShardHeaderV2 - kShardHeaderV1))) return false;
        h.vocab_size = load_le<u32>(img + 32);
        // img[36..39] is reserved; ignore whatever it contains.
        h.tok_fingerprint = load_le<u64>(img + 40);
    } else {
        h.vocab_size = 0;
        h.tok_fingerprint = 0;
    }
    return true;
}

static size_t shard_header_size(u32 version);

static void write_shard_header(std::ostream& f, const ShardHeader& h) {
    unsigned char img[kShardHeaderV2]{};
    store_le<u32>(img + 0,  h.magic);
    store_le<u32>(img + 4,  h.version);
    store_le<u32>(img + 8,  h.dtype);
    store_le<u32>(img + 12, h.flags);
    store_le<u64>(img + 16, h.n_tokens);
    store_le<u64>(img + 24, h.n_docs);
    if (h.version >= 2) {
        store_le<u32>(img + 32, h.vocab_size);
        store_le<u32>(img + 36, 0);  // reserved: must be zero
        store_le<u64>(img + 40, h.tok_fingerprint);
    }
    f.write(reinterpret_cast<const char*>(img),
            static_cast<std::streamsize>(shard_header_size(h.version)));
}

// Bulk array I/O with explicit little-endian byte order. On the supported
// little-endian hosts this is a single zero-copy read/write; on a big-endian
// host the elements are converted to/from an explicit byte buffer.
template <typename T>
bool write_array_le(std::ostream& f, const std::vector<T>& v) {
    if (v.empty()) return true;
    if constexpr (kHostLittleEndian) {
        f.write(reinterpret_cast<const char*>(v.data()),
                static_cast<std::streamsize>(v.size() * sizeof(T)));
    } else {
        std::vector<unsigned char> buf(v.size() * sizeof(T));
        for (size_t i = 0; i < v.size(); ++i) store_le<T>(buf.data() + i * sizeof(T), v[i]);
        f.write(reinterpret_cast<const char*>(buf.data()),
                static_cast<std::streamsize>(buf.size()));
    }
    return static_cast<bool>(f);
}

template <typename T>
bool read_array_le(std::istream& f, std::vector<T>& v) {
    if (v.empty()) return true;
    if constexpr (kHostLittleEndian) {
        return static_cast<bool>(f.read(reinterpret_cast<char*>(v.data()),
                                        static_cast<std::streamsize>(v.size() * sizeof(T))));
    } else {
        std::vector<unsigned char> buf(v.size() * sizeof(T));
        if (!f.read(reinterpret_cast<char*>(buf.data()),
                    static_cast<std::streamsize>(buf.size()))) return false;
        for (size_t i = 0; i < v.size(); ++i) v[i] = load_le<T>(buf.data() + i * sizeof(T));
        return true;
    }
}

static size_t shard_header_size(u32 version) {
    return version >= 2 ? kShardHeaderV2 : kShardHeaderV1;
}

bool valid_shard_size(const std::string& path, const ShardHeader& h) {
    if (h.magic != GBIN_MAGIC || h.version < 1 || h.version > GBIN_VERSION || h.dtype > 1 ||
        (h.flags & ~GBIN_FLAG_MASK) != 0 || h.n_docs > h.n_tokens)
        return false;
    if (h.n_tokens > (8ull << 30) / 2 || h.n_docs > (1ull << 30)) return false;

    u64 token_bytes = 0;
    u64 doc_bytes = 0;
    u64 mask_bytes = 0;
    if (!checked_mul_u64(h.n_tokens, h.dtype == 0 ? 2ull : 4ull, token_bytes) ||
        !checked_mul_u64(h.n_docs, sizeof(u64), doc_bytes))
        return false;
    if ((h.flags & GBIN_FLAG_MASK) != 0 &&
        !checked_mul_u64(h.n_tokens, 1ull, mask_bytes))
        return false;
    u64 need = shard_header_size(h.version);
    if (!checked_add_u64(need, token_bytes, need) ||
        !checked_add_u64(need, doc_bytes, need) ||
        !checked_add_u64(need, mask_bytes, need))
        return false;

    std::error_code ec;
    const auto fsize = fs::file_size(path, ec);
    if (ec || fsize > std::numeric_limits<u64>::max()) return false;
    return static_cast<u64>(fsize) == need;
}

bool valid_doc_offsets(const std::vector<u64>& offsets, u64 n_tokens) {
    if (offsets.empty()) return n_tokens == 0;
    if (offsets.front() != 0 || offsets.front() >= n_tokens) return false;
    for (size_t i = 1; i < offsets.size(); ++i) {
        if (offsets[i] <= offsets[i - 1] || offsets[i] >= n_tokens) return false;
    }
    return true;
}
}

ShardWriter::ShardWriter(const std::string& path, int vocab_size, bool with_loss_mask,
                         u64 tok_fingerprint)
    : path_(path), u16_mode_(vocab_size <= 65535), with_mask_(with_loss_mask),
      vocab_size_(vocab_size), tok_fingerprint_(tok_fingerprint) {
    GAI_CHECK(vocab_size > 0, "shard writer needs a positive vocabulary size");
}

ShardWriter::~ShardWriter() {
    if (!closed_) {
        std::error_code ec;
        fs::remove(path_ + ".tmp", ec);
        fs::remove(path_ + ".bak", ec);
        log_error("[shard] ShardWriter destroyed without close(); partial shard discarded: " + path_);
        closed_ = true;
    }
}

void ShardWriter::add_document(const std::vector<i32>& tokens, const std::vector<u8>* mask) {
    if (tokens.empty()) return;
    if (!with_mask_ && mask) {
        GAI_CHECK(false, "loss mask supplied to a shard writer created without a mask");
    }
    if (mask) {
        GAI_CHECK(mask->size() == tokens.size(),
                  strfmt("loss mask length %zu != token length %zu", mask->size(), tokens.size()));
        for (size_t i = 0; i < mask->size(); ++i) {
            GAI_CHECK((*mask)[i] <= 1,
                      strfmt("loss mask must be 0/1, got %u at position %zu",
                             (unsigned)(*mask)[i], i));
        }
    }
    for (size_t i = 0; i < tokens.size(); ++i) {
        GAI_CHECK(tokens[i] >= 0 && tokens[i] < vocab_size_,
                  strfmt("token id %d out of writing-vocab range [0,%d)",
                         tokens[i], vocab_size_));
    }
    doc_offsets_.push_back(static_cast<u64>(tokens_.size()));
    for (size_t i = 0; i < tokens.size(); ++i) {
        tokens_.push_back(static_cast<u32>(tokens[i]));
        if (with_mask_) mask_.push_back(mask ? (*mask)[i] : 1);
    }
}

void ShardWriter::close() {
    if (closed_) return;

    fs::path p(path_);
    if (p.has_parent_path()) {
        std::error_code mk_ec;
        fs::create_directories(p.parent_path(), mk_ec);
        GAI_CHECK(!mk_ec, "cannot create shard directory: " + mk_ec.message());
    }

    const std::string tmp = path_ + ".tmp";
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
        GAI_CHECK(f.good(), "cannot write shard: " + tmp);

        ShardHeader h{};
        h.dtype    = u16_mode_ ? 0u : 1u;
        h.flags    = with_mask_ ? GBIN_FLAG_MASK : 0u;
        h.n_tokens = tokens_.size();
        h.n_docs   = doc_offsets_.size();
        h.vocab_size = static_cast<u32>(vocab_size_);
        h.tok_fingerprint = tok_fingerprint_;
        write_shard_header(f, h);

        if (u16_mode_) {
            std::vector<u16> buf(tokens_.size());
            for (size_t i = 0; i < tokens_.size(); ++i) buf[i] = static_cast<u16>(tokens_[i]);
            if (!write_array_le(f, buf)) GAI_FAIL("shard write failed: " + tmp);
        } else {
            if (!write_array_le(f, tokens_)) GAI_FAIL("shard write failed: " + tmp);
        }
        if (!write_array_le(f, doc_offsets_)) GAI_FAIL("shard write failed: " + tmp);
        if (with_mask_ && !write_array_le(f, mask_)) GAI_FAIL("shard write failed: " + tmp);
        f.flush();
        GAI_CHECK(f.good(), "shard write failed: " + tmp);
        f.close();
        GAI_CHECK(!f.fail(), "shard close failed: " + tmp);
    }

    const fs::path target(path_);
    const fs::path staged(tmp);
    const fs::path backup(path_ + ".bak");
    std::error_code ec;
    if (fs::exists(target, ec) && !ec) {
        if (fs::exists(backup, ec) && !ec) {
            fs::remove(backup, ec);
        }
        fs::rename(target, backup, ec);
        GAI_CHECK(!ec, "cannot stage previous shard: " + ec.message());
    }
    fs::rename(staged, target, ec);
    if (ec) {
        const std::string reason = ec.message();
        std::error_code restore_ec;
        if (fs::exists(backup, restore_ec) && !restore_ec) {
            fs::rename(backup, target, restore_ec);
        }
        GAI_CHECK(false, "cannot publish shard " + path_ + ": " + reason);
    }
    std::error_code cleanup_ec;
    if (fs::exists(backup, cleanup_ec) && !cleanup_ec) {
        fs::remove(backup, cleanup_ec);
    }
    guard.keep = true;
    closed_ = true;
}

bool Shard::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f.good()) return false;
    tokens_.clear();
    mask_.clear();
    doc_offsets_.clear();
    header_ = ShardHeader{};
    path_.clear();
    streaming_ = false;
    ShardHeader h{};
    if (!read_shard_header(f, h)) return false;
    if (h.magic != GBIN_MAGIC || h.version != GBIN_VERSION) return false;
    if (!valid_shard_size(path, h)) return false;
    if (h.n_tokens > (128ull << 20)) return false;

    tokens_.resize(static_cast<size_t>(h.n_tokens));
    if (h.dtype == 0) {
        std::vector<u16> buf(static_cast<size_t>(h.n_tokens));
        if (!read_array_le(f, buf)) return false;
        for (size_t i = 0; i < buf.size(); ++i) tokens_[i] = buf[i];
    } else {
        if (!read_array_le(f, tokens_)) return false;
    }

    doc_offsets_.resize(static_cast<size_t>(h.n_docs));
    if (!read_array_le(f, doc_offsets_)) return false;

    if (h.flags & GBIN_FLAG_MASK) {
        mask_.resize(static_cast<size_t>(h.n_tokens));
        if (!read_array_le(f, mask_)) return false;
        for (size_t i = 0; i < mask_.size(); ++i) {
            if (mask_[i] > 1) return false;
        }
    }
    if (!valid_doc_offsets(doc_offsets_, h.n_tokens)) return false;
    header_ = h;
    path_ = path;
    streaming_ = false;
    return true;
}

bool Shard::load_header(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f.good()) return false;
    tokens_.clear();
    mask_.clear();
    doc_offsets_.clear();
    header_ = ShardHeader{};
    path_.clear();
    streaming_ = false;
    ShardHeader h{};
    if (!read_shard_header(f, h)) return false;
    if (h.n_tokens == 0 || !valid_shard_size(path, h)) return false;

    u64 tok_bytes = 0;
    if (!checked_mul_u64(h.n_tokens, h.dtype == 0 ? 2ull : 4ull, tok_bytes))
        return false;
    f.seekg(static_cast<std::streamoff>(shard_header_size(h.version) +
                                        static_cast<std::streamoff>(tok_bytes)), std::ios::beg);
    if (!f.good()) return false;
    std::vector<u64> offs(static_cast<size_t>(h.n_docs));
    if (!read_array_le(f, offs)) return false;
    if (!valid_doc_offsets(offs, h.n_tokens)) return false;

    header_ = h;
    doc_offsets_ = std::move(offs);
    path_ = path;
    streaming_ = true;
    return true;
}

namespace {
struct ShardFdCache {
    std::ifstream f;
    std::string path;
    std::ifstream& open(const std::string& p) {
        if (!f.is_open() || path != p) {
            if (f.is_open()) f.close();
            f.open(p, std::ios::binary);
            path = p;
        } else {
            f.clear();
        }
        return f;
    }
};
thread_local ShardFdCache t_fd_cache;
}

bool Shard::read_window(u64 start, u64 len, std::vector<u32>& tok_out, std::vector<u8>& mask_out) const {
    tok_out.assign(static_cast<size_t>(len), 0);
    bool want_mask = has_mask();
    if (want_mask) mask_out.assign(static_cast<size_t>(len), 1);
    else mask_out.clear();
    if (len == 0) return true;

    const u64 total = n_tokens();
    GAI_CHECK(start <= total,
              strfmt("Shard::read_window OOB: start=%llu > ntok=%llu",
                     (unsigned long long)start, (unsigned long long)total));
    GAI_CHECK(len <= total - start,
              strfmt("Shard::read_window OOB: start=%llu + len=%llu > ntok=%llu",
                     (unsigned long long)start, (unsigned long long)len,
                     (unsigned long long)total));
    if (!streaming_) {

        for (u64 i = 0; i < len; ++i) {
            u64 ti = start + i;
            tok_out[static_cast<size_t>(i)] = tokens_[static_cast<size_t>(ti)];
            if (want_mask && !mask_.empty()) mask_out[static_cast<size_t>(i)] = mask_[static_cast<size_t>(ti)];
        }
        return true;
    }

    std::ifstream& f = t_fd_cache.open(path_);
    if (!f.good()) return false;
    size_t tok_sz = (header_.dtype == 0 ? sizeof(u16) : sizeof(u32));
    size_t tok_off = shard_header_size(header_.version) + static_cast<size_t>(start) * tok_sz;
    f.seekg(static_cast<std::streamoff>(tok_off), std::ios::beg);
    if (!f.good()) return false;
    if (header_.dtype == 0) {
        // u16 on disk, u32 in memory: stage one window and widen it.
        thread_local std::vector<u16> t_u16_stage;
        t_u16_stage.resize(static_cast<size_t>(len));
        if (!read_array_le(f, t_u16_stage)) return false;
        for (size_t i = 0; i < static_cast<size_t>(len); ++i)
            tok_out[i] = static_cast<u32>(t_u16_stage[i]);
    } else {
        if (!read_array_le(f, tok_out)) return false;
    }
    if (want_mask) {
        size_t tok_bytes = static_cast<size_t>(header_.n_tokens) * tok_sz;
        size_t doc_bytes = static_cast<size_t>(header_.n_docs) * sizeof(u64);
        size_t mask_off = shard_header_size(header_.version) + tok_bytes + doc_bytes + static_cast<size_t>(start);
        f.clear();
        f.seekg(static_cast<std::streamoff>(mask_off), std::ios::beg);
        if (!f.good()) return false;
        if (!read_array_le(f, mask_out)) return false;
        for (size_t i = 0; i < mask_out.size(); ++i) {
            if (mask_out[i] > 1) return false;
        }
    }
    return true;
}

u64 Shard::doc_end(u64 i) const {
    u64 total = streaming_ ? header_.n_tokens : static_cast<u64>(tokens_.size());
    if (doc_offsets_.empty()) return total;
    auto it = std::upper_bound(doc_offsets_.begin(), doc_offsets_.end(), i);
    return it == doc_offsets_.end() ? total : *it;
}

u64 Shard::doc_index_of(u64 pos) const {
    if (doc_offsets_.empty()) return 0;
    auto it = std::upper_bound(doc_offsets_.begin(), doc_offsets_.end(), pos);
    if (it == doc_offsets_.begin()) return 0;
    return static_cast<u64>(it - doc_offsets_.begin()) - 1;
}

std::vector<std::string> list_shards(const std::string& dir, const std::string& prefix) {
    std::vector<std::string> out;
    std::error_code ec;
    if (!fs::exists(dir, ec)) return out;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        if (ec) break;
        std::error_code file_ec;
        if (!e.is_regular_file(file_ec) || file_ec) continue;
        std::string name = e.path().filename().string();
        if (name.size() < 5 || name.substr(name.size() - 5) != ".gbin") continue;
        if (!prefix.empty() && name.rfind(prefix, 0) != 0) continue;
        out.push_back(e.path().string());
    }
    std::sort(out.begin(), out.end());
    return out;
}

bool DataLoader::open(const std::vector<std::string>& paths, BatchSpec spec, u64 seed) {
    if (spec.batch_size <= 0 || spec.seq_len <= 0) return false;
    spec_ = spec;
    if (tok_fingerprint_ == 0)
        log_warn("[data] no tokenizer fingerprint pinned: GBIN tokenizer identity is NOT verified");
    rng_.seed_with(seed);
    shards_.clear();
    groups_.clear();
    use_mix_ = false;
    total_tokens_ = 0;
    batches_ = 0;
    committed_batches_ = 0;
    pack_sequences_ = spec.pack_sequences;
    committed_state_ = capture_current_state();

    for (const auto& p : paths) {
        Shard s;

        if (!s.load_header(p) && !s.load(p)) {
            log_warn("dataloader: cannot load shard " + p);
            continue;
        }
        if (vocab_size_ > 0 && s.header().vocab_size != 0 &&
            s.header().vocab_size != static_cast<u32>(vocab_size_))
            GAI_FAIL("dataloader: shard " + p + " was built with vocab_size " +
                     std::to_string(s.header().vocab_size) + " but the model uses " +
                     std::to_string(vocab_size_) + "; rebuild the dataset");
        if (tok_fingerprint_ != 0) {
            if (s.header().tok_fingerprint == 0)
                GAI_FAIL("dataloader: shard " + p + " has no tokenizer fingerprint, but this run "
                         "pins " + fingerprint_hex(tok_fingerprint_) +
                         "; rebuild the dataset with the current tokenizer");
            if (s.header().tok_fingerprint != tok_fingerprint_)
                GAI_FAIL("dataloader: shard " + p + " was built with a different tokenizer " +
                         "(fingerprint " + fingerprint_hex(s.header().tok_fingerprint) +
                         " != " + fingerprint_hex(tok_fingerprint_) +
                         "); rebuild the dataset");
        }
        const u64 min_tokens = spec.pack_sequences ? 2u : static_cast<u64>(spec.seq_len) + 1u;
        if (s.n_tokens() < min_tokens) {
            log_warn("dataloader: shard too small, skipped: " + p);
            continue;
        }
        u64 next_total = 0;
        if (!checked_add_u64(total_tokens_, s.n_tokens(), next_total)) return false;
        total_tokens_ = next_total;
        shards_.push_back(std::move(s));
    }
    return !shards_.empty();
}

bool DataLoader::open_glob(const std::string& dir, const std::string& prefix,
                           BatchSpec spec, u64 seed) {
    return open(list_shards(dir, prefix), spec, seed);
}

bool DataLoader::open_mix(const std::string& dir, const std::map<std::string, double>& mix,
                           BatchSpec spec, u64 seed) {
    if (spec.batch_size <= 0 || spec.seq_len <= 0) return false;
    spec_ = spec;
    if (tok_fingerprint_ == 0)
        log_warn("[data] no tokenizer fingerprint pinned: GBIN tokenizer identity is NOT verified");
    rng_.seed_with(seed);
    shards_.clear();
    groups_.clear();
    use_mix_ = false;
    total_tokens_ = 0;
    batches_ = 0;
    committed_batches_ = 0;
    pack_sequences_ = spec.pack_sequences;
    committed_state_ = capture_current_state();
    if (mix.empty()) return false;

    double wsum = 0.0;
    std::vector<std::string> missing;
    for (const auto& [domain, w] : mix) {
        if (!std::isfinite(w) || !(w > 0.0)) continue;

        std::string prefix = std::string("train_") + domain;
        std::vector<std::string> paths = list_shards(dir, prefix);
        const std::string exact_prefix = prefix + "_";
        paths.erase(std::remove_if(paths.begin(), paths.end(), [&](const std::string& path) {
            const std::string name = fs::path(path).filename().string();
            return name.rfind(exact_prefix, 0) != 0;
        }), paths.end());
        if (paths.empty()) {
            missing.push_back(domain);
            continue;
        }
        DomainGroup g;
        g.domain = domain;
        g.weight = w;
        for (const auto& p : paths) {
            Shard s;
            if (!s.load_header(p) && !s.load(p)) {
                log_warn("dataloader: cannot load shard " + p);
                continue;
            }
            if (vocab_size_ > 0 && s.header().vocab_size != 0 &&
                s.header().vocab_size != static_cast<u32>(vocab_size_))
                GAI_FAIL("dataloader: shard " + p + " was built with vocab_size " +
                         std::to_string(s.header().vocab_size) + " but the model uses " +
                         std::to_string(vocab_size_) + "; rebuild the dataset");
            if (tok_fingerprint_ != 0 && s.header().tok_fingerprint != 0 &&
                s.header().tok_fingerprint != tok_fingerprint_)
                GAI_FAIL("dataloader: shard " + p + " was built with a different tokenizer " +
                         "(fingerprint mismatch); rebuild the dataset");
            const u64 min_tokens = spec.pack_sequences ? 2u : static_cast<u64>(spec.seq_len) + 1u;
            if (s.n_tokens() < min_tokens) {
                log_warn("dataloader: shard too small, skipped: " + p);
                continue;
            }
            u64 next_group_total = 0;
            if (!checked_add_u64(g.total_tokens, s.n_tokens(), next_group_total)) return false;
            g.total_tokens = next_group_total;
            g.shards.push_back(std::move(s));
        }
        if (g.shards.empty()) continue;
        wsum += w;
        u64 next_total = 0;
        if (!checked_add_u64(total_tokens_, g.total_tokens, next_total)) return false;
        total_tokens_ = next_total;
        groups_.push_back(std::move(g));
    }
    if (groups_.empty()) {
        total_tokens_ = 0;
        return false;
    }

    if (!missing.empty()) {
        std::string list;
        for (size_t i = 0; i < missing.size(); ++i) {
            if (i) list += ", ";
            list += missing[i];
        }
        log_error("dataloader: the mixture declares the domain(s) [" + list +
                  "] but there are no shards for them in " + dir +
                  " (expected train_<domain>_*.gbin). Build the shards with "
                  "tools/py/prepare_dataset.py, or fix data.mix in the config.");
        total_tokens_ = 0;
        return false;
    }

    for (auto& g : groups_) g.weight /= wsum;
    use_mix_ = true;
    return true;
}

int DataLoader::num_shards() const {
    if (use_mix_) {
        int n = 0;
        for (const auto& g : groups_) n += static_cast<int>(g.shards.size());
        return n;
    }
    return static_cast<int>(shards_.size());
}

bool DataLoader::all_shards_have_mask() const {
    if (use_mix_) {
        for (const auto& g : groups_) {
            for (const Shard& s : g.shards) if (!s.has_mask()) return false;
        }
        return !groups_.empty();
    }
    for (const Shard& s : shards_) if (!s.has_mask()) return false;
    return !shards_.empty();
}

std::string DataLoader::mix_report() const {
    if (!use_mix_ || groups_.empty()) return "";
    std::string s = "mix:";
    char buf[128];
    for (const auto& g : groups_) {
        std::snprintf(buf, sizeof(buf), " %s=%.2f(%llu tok)", g.domain.c_str(), g.weight,
                      (unsigned long long)g.total_tokens);
        s += buf;
    }
    return s;
}

static inline bool token_valid(i32 tok, int vocab_size) {
    return vocab_size <= 0 || (tok >= 0 && tok < vocab_size);
}

bool DataLoader::fill_from_shard(const Shard& sh, Batch& out, int b) {
    const int T = spec_.seq_len;
    u64 best_start = 0, best_end = 0, best_avail = 0;
    for (int attempt = 0; attempt < 16; ++attempt) {
        u64 max_start = sh.n_tokens() > 0 ? sh.n_tokens() - 1 : 0;
        u64 start = max_start > 0 ? rng_.below(max_start + 1) : 0;
        u64 doc_end_idx = sh.doc_end(start);
        u64 avail = (doc_end_idx > start) ? (doc_end_idx - start) : 0;
        if (avail == 0) {
            u64 nd = sh.n_docs();
            start = (nd > 0) ? sh.doc_start_at(rng_.below(nd)) : 0;
            doc_end_idx = sh.doc_end(start);
            avail = (doc_end_idx > start) ? (doc_end_idx - start) : 0;
        }
        if (avail > best_avail) {
            best_avail = avail;
            best_start = start;
            best_end = doc_end_idx;
            if (best_avail >= static_cast<u64>(T) + 1) break;
        }
    }
    if (best_avail == 0 || best_start >= sh.n_tokens()) return false;
    u64 want = std::min<u64>(best_avail, static_cast<u64>(T) + 1);
    if (best_start + want > sh.n_tokens()) want = sh.n_tokens() - best_start;
    if (want == 0) return false;
    thread_local std::vector<u32> toks;
    thread_local std::vector<u8> masks;
    if (!sh.read_window(best_start, want, toks, masks)) return false;
    int filled = static_cast<int>(std::min<u64>(toks.size(), static_cast<u64>(T)));
    for (int i = 0; i < filled; ++i) {
        size_t o = static_cast<size_t>(b) * T + static_cast<size_t>(i);
        u64 ti = best_start + static_cast<u64>(i);
        i32 tok = static_cast<i32>(toks[static_cast<size_t>(i)]);
        if (!token_valid(tok, vocab_size_))
            GAI_FAIL(strfmt("dataloader: token id %d out of range [0,%d) at shard %s pos %llu "
                            "(corrupt shard or vocab mismatch)",
                            tok, vocab_size_, sh.path().c_str(),
                            (unsigned long long)ti));
        out.ids[o] = tok;
        out.segment_ids[o] = 0;
        bool has_next = (static_cast<size_t>(i) + 1 < toks.size()) && (ti + 1 < best_end);
        if (has_next) {
            u8 m = masks.empty() ? 1 : masks[static_cast<size_t>(i) + 1];
            if (m) {
                i32 next_tok = static_cast<i32>(toks[static_cast<size_t>(i) + 1]);
                if (!token_valid(next_tok, vocab_size_))
                    GAI_FAIL(strfmt("dataloader: token id %d out of range [0,%d) at shard %s pos %llu "
                                    "(corrupt shard or vocab mismatch)",
                                    next_tok, vocab_size_, sh.path().c_str(),
                                    (unsigned long long)(ti + 1)));
                out.targets[o] = next_tok;
                ++out.tokens_supervised;
            }
        }
    }
    return filled > 0;
}

bool DataLoader::fill_packed_row(const Shard& sh, Batch& out, int b) {
    const int T = spec_.seq_len;
    const size_t row_off = static_cast<size_t>(b) * static_cast<size_t>(T);
    int pos = 0;
    i32 segment = 0;
    thread_local std::vector<u32> toks;
    thread_local std::vector<u8> masks;

    while (pos < T) {
        u64 nd = sh.n_docs();
        if (nd == 0 || sh.n_tokens() == 0) return pos > 0;
        u64 doc_start = sh.doc_start_at(rng_.below(nd));
        u64 doc_end = sh.doc_end(doc_start);
        u64 doc_len = doc_end > doc_start ? doc_end - doc_start : 0;
        if (doc_len == 0) continue;
        u64 want = std::min<u64>(doc_len, static_cast<u64>(T - pos) + 1);
        if (doc_start + want > sh.n_tokens()) want = sh.n_tokens() - doc_start;
        if (want == 0) break;
        if (!sh.read_window(doc_start, want, toks, masks)) return false;
        int filled = static_cast<int>(std::min<u64>(toks.size(), static_cast<u64>(T - pos)));
        for (int i = 0; i < filled; ++i) {
            size_t o = row_off + static_cast<size_t>(pos + i);
            i32 tok = static_cast<i32>(toks[static_cast<size_t>(i)]);
            if (!token_valid(tok, vocab_size_))
                GAI_FAIL(strfmt("dataloader: token id %d out of range [0,%d) at shard %s pos %llu "
                                "(corrupt shard or vocab mismatch)",
                                tok, vocab_size_, sh.path().c_str(),
                                (unsigned long long)(doc_start + i)));
            out.ids[o] = tok;
            out.segment_ids[o] = segment;
            bool has_next = static_cast<size_t>(i + 1) < toks.size() &&
                            static_cast<u64>(i + 1) < doc_len;
            if (has_next) {
                u8 m = masks.empty() ? 1 : masks[static_cast<size_t>(i) + 1];
                if (m) {
                    i32 next_tok = static_cast<i32>(toks[static_cast<size_t>(i) + 1]);
                    if (!token_valid(next_tok, vocab_size_))
                        GAI_FAIL(strfmt("dataloader: token id %d out of range [0,%d) at shard %s pos %llu "
                                        "(corrupt shard or vocab mismatch)",
                                        next_tok, vocab_size_, sh.path().c_str(),
                                        (unsigned long long)(doc_start + i + 1)));
                    out.targets[o] = next_tok;
                    ++out.tokens_supervised;
                }
            }
        }
        pos += filled;
        ++segment;
    }
    return true;
}

bool DataLoader::next(Batch& out) {
    if (use_mix_ ? groups_.empty() : shards_.empty()) return false;
    const int B = spec_.batch_size;
    const int T = spec_.seq_len;

    out.B = B;
    out.T = T;

    const size_t need = static_cast<size_t>(B) * static_cast<size_t>(T);
    if (out.ids.capacity() < need) {
        out.ids.reserve(need);
        out.targets.reserve(need);
        out.segment_ids.reserve(need);
    }
    out.ids.assign(static_cast<size_t>(B) * T, 0);
    out.targets.assign(static_cast<size_t>(B) * T, -100);
    out.segment_ids.assign(static_cast<size_t>(B) * T, 0);
    out.tokens_supervised = 0;

    for (int b = 0; b < B; ++b) {

        bool row_ok = false;
        std::string last_path;
        for (int attempt = 0; attempt < 8 && !row_ok; ++attempt) {
            const Shard* shp = nullptr;
            if (use_mix_) {
                double r = (double)rng_.uniform();
                double acc = 0.0;
                size_t gi = groups_.size() - 1;
                for (size_t i = 0; i < groups_.size(); ++i) {
                    acc += groups_[i].weight;
                    if (r < acc) { gi = i; break; }
                }
                const DomainGroup& g = groups_[gi];
                u64 pick = rng_.below(g.total_tokens);
                size_t si = 0;
                for (; si + 1 < g.shards.size(); ++si) {
                    if (pick < g.shards[si].n_tokens()) break;
                    pick -= g.shards[si].n_tokens();
                }
                shp = &g.shards[si];
            } else {
                u64 pick = rng_.below(total_tokens_);
                size_t si = 0;
                for (; si + 1 < shards_.size(); ++si) {
                    if (pick < shards_[si].n_tokens()) break;
                    pick -= shards_[si].n_tokens();
                }
                shp = &shards_[si];
            }
            last_path = shp->path();

            row_ok = pack_sequences_ ? fill_packed_row(*shp, out, b)
                                     : fill_from_shard(*shp, out, b);
        }
        if (!row_ok)
            GAI_FAIL("dataloader: shard read failed 8x in a row at " + last_path +
                     " (corrupt shard or dying disk - refusing silent padded training)");
    }
    ++batches_;
    ++committed_batches_;
    committed_state_ = capture_current_state();
    return true;
}

void DataLoader::skip_batches(i64 n) {

    fast_forward(n);
}

void DataLoader::fast_forward(i64 n) {
    if (n <= 0) return;
    if (use_mix_ ? groups_.empty() : shards_.empty()) return;
    const int B = spec_.batch_size;
    const int T = spec_.seq_len;
    for (i64 step = 0; step < n; ++step) {
        for (int b = 0; b < B; ++b) {
            for (int attempt = 0; attempt < 8; ++attempt) {
                const Shard* shp = nullptr;
                if (use_mix_) {
                    double r = (double)rng_.uniform();
                    double acc = 0.0;
                    size_t gi = groups_.size() - 1;
                    for (size_t i = 0; i < groups_.size(); ++i) {
                        acc += groups_[i].weight;
                        if (r < acc) { gi = i; break; }
                    }
                    const DomainGroup& g = groups_[gi];
                    u64 pick = rng_.below(g.total_tokens);
                    size_t si = 0;
                    for (; si + 1 < g.shards.size(); ++si) {
                        if (pick < g.shards[si].n_tokens()) break;
                        pick -= g.shards[si].n_tokens();
                    }
                    shp = &g.shards[si];
                } else {
                    u64 pick = rng_.below(total_tokens_);
                    size_t si = 0;
                    for (; si + 1 < shards_.size(); ++si) {
                        if (pick < shards_[si].n_tokens()) break;
                        pick -= shards_[si].n_tokens();
                    }
                    shp = &shards_[si];
                }
                if (pack_sequences_) {
                    int pos = 0;
                    while (pos < T) {
                        u64 nd = shp->n_docs();
                        if (nd == 0) break;
                        u64 doc_start = shp->doc_start_at(rng_.below(nd));
                        u64 doc_end = shp->doc_end(doc_start);
                        u64 doc_len = doc_end > doc_start ? doc_end - doc_start : 0;
                        if (doc_len == 0) continue;
                        u64 want = std::min<u64>(doc_len, static_cast<u64>(T - pos) + 1);
                        if (doc_start + want > shp->n_tokens()) want = shp->n_tokens() - doc_start;
                        if (want == 0) break;
                        pos += static_cast<int>(std::min<u64>(want, static_cast<u64>(T - pos)));
                    }
                } else {
                    u64 best_avail = 0;
                    for (int fa = 0; fa < 4; ++fa) {
                        u64 max_start = shp->n_tokens() > 0 ? shp->n_tokens() - 1 : 0;
                        u64 start = max_start > 0 ? rng_.below(max_start + 1) : 0;
                        u64 doc_end_idx = shp->doc_end(start);
                        u64 avail = (doc_end_idx > start) ? (doc_end_idx - start) : 0;
                        if (avail == 0) {
                            u64 nd = shp->n_docs();
                            start = (nd > 0) ? shp->doc_start_at(rng_.below(nd)) : 0;
                            doc_end_idx = shp->doc_end(start);
                            avail = (doc_end_idx > start) ? (doc_end_idx - start) : 0;
                        }
                        if (avail > best_avail) {
                            best_avail = avail;
                            if (best_avail >= static_cast<u64>(T) + 1) break;
                        }
                    }
                }
                break;
            }
        }
        ++batches_;
        ++committed_batches_;
    }
    committed_state_ = capture_current_state();
}

void DataLoader::reseed(u64 seed) {
    rng_.seed_with(seed);
    batches_ = 0;
    committed_batches_ = 0;
    committed_state_ = capture_current_state();
}

DataLoader::State DataLoader::capture_current_state() const {
    State s{};
    bool hs = false;
    rng_.get_full_state(s.rng, s.rng_spare, hs);
    s.rng_has_spare = hs ? 1 : 0;
    s.batches = committed_batches_;
    return s;
}

DataLoader::State DataLoader::get_state() const { return committed_state_; }

void DataLoader::set_state(const State& s) {
    rng_.set_full_state(s.rng, s.rng_spare, s.rng_has_spare != 0);
    batches_ = s.batches;
    committed_batches_ = s.batches;
    committed_state_ = s;
}

}
