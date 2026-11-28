// Regression test for explicit little-endian GBIN serialization (Phase 2 / item D).
// Build: g++ -std=c++20 -I. tests/test_gbin.cpp training/dataloader.cpp core/common.cpp -o test_gbin

#include "training/dataloader.h"
#include "core/common.h"

#include <array>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace gai;

namespace fs = std::filesystem;

int failures = 0;
void check(bool ok, const char* name) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) ++failures;
}

std::vector<unsigned char> slurp(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return std::vector<unsigned char>((std::istreambuf_iterator<char>(f)),
                                      std::istreambuf_iterator<char>());
}

void poke(fs::path p, size_t off, const std::vector<unsigned char>& bytes) {
    auto data = slurp(p);
    for (size_t i = 0; i < bytes.size() && off + i < data.size(); ++i) data[off + i] = bytes[i];
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(data.data()), data.size());
}

void make_shard(const fs::path& p, int vocab, u64 fp) {
    ShardWriter w(p.string(), vocab, true, fp);
    const std::vector<u8> m1{1, 0, 1}, m2{1, 0};
    w.add_document({1, 2, 3}, &m1);
    w.add_document({4, 5}, &m2);
    w.close();
}

bool roundtrip(const fs::path& p, bool expect_u16) {
    Shard s;
    if (!s.load(p.string())) return false;
    if (s.n_tokens() != 5 || s.n_docs() != 2) return false;
    const std::vector<i32> want = {1, 2, 3, 4, 5};
    for (size_t i = 0; i < want.size(); ++i) if (s.token(i) != want[i]) return false;
    const std::vector<u8> wm = {1, 0, 1, 1, 0};
    for (size_t i = 0; i < wm.size(); ++i) if (s.mask(i) != wm[i]) return false;
    if (s.doc_end(0) != 3 || s.doc_end(3) != 5) return false;
    if (s.header().dtype != (expect_u16 ? 0u : 1u)) return false;
    if (s.header().vocab_size == 0) return false;
    return true;
}

int main() {
    const fs::path dir = fs::temp_directory_path() / "gai_gbin_test";
    fs::create_directories(dir);
    const fs::path p16 = dir / "u16.gbin";
    const fs::path p32 = dir / "u32.gbin";

    make_shard(p16, 100, 0xDEADBEEFCAFEF00Dull);  // u16 tokens
    make_shard(p32, 100000, 42);                   // u32 tokens

    check(roundtrip(p16, true), "u16 shard round-trip (tokens/mask/docs/dtype)");
    check(roundtrip(p32, false), "u32 shard round-trip (tokens/mask/docs/dtype)");

    // Reserved padding bytes 36..39 must be zero, not uninitialized stack data.
    const auto raw = slurp(p16);
    bool reserved_zero = raw.size() >= 40;
    for (size_t i = 36; reserved_zero && i < 40; ++i) reserved_zero = (raw[i] == 0);
    check(reserved_zero, "v2 reserved bytes 36..39 are zero (no padding leak)");
    check(raw.size() >= 48 && raw[0] == 'G' && raw[1] == 'B' && raw[2] == 'I' && raw[3] == 'N',
          "magic is stored little-endian as 'GBIN'");

    // Streaming header path + window reads.
    {
        Shard s;
        bool ok = s.load_header(p16.string());
        ok = ok && s.is_streaming() && s.n_tokens() == 5 && s.n_docs() == 2;
        std::vector<u32> tok;
        std::vector<u8> mask;
        ok = ok && s.read_window(1, 3, tok, mask);
        ok = ok && tok == std::vector<u32>({2, 3, 4});
        check(ok, "streaming load_header + read_window");
    }

    // Backward compatibility: legacy writers left uninitialized padding at
    // bytes 36..39; the new reader must ignore it, not reject the shard.
    {
        const fs::path legacy = dir / "legacy_padding.gbin";
        fs::copy_file(p16, legacy, fs::copy_options::overwrite_existing);
        poke(legacy, 36, std::vector<unsigned char>{0xAB, 0xCD, 0xEF, 0x12});
        check(roundtrip(legacy, true), "legacy v2 with garbage padding still loads");
    }

    // Truncated header must be rejected.
    {
        const fs::path bad = dir / "truncated.gbin";
        const auto d = slurp(p16);
        std::ofstream f(bad, std::ios::binary);
        f.write(reinterpret_cast<const char*>(d.data()), 20);
        Shard s;
        check(!s.load(bad.string()), "truncated header is rejected");
    }

    // Bogus (huge) token count must fail the exact-size check.
    {
        const fs::path bad = dir / "bogus_len.gbin";
        fs::copy_file(p16, bad, fs::copy_options::overwrite_existing);
        poke(bad, 16, std::vector<unsigned char>{0xFF, 0xFF, 0xFF, 0xFF, 0x7F, 0, 0, 0});
        Shard s;
        check(!s.load(bad.string()), "corrupted n_tokens is rejected");
    }

    // Unsupported header version must be rejected.
    {
        const fs::path bad = dir / "bad_version.gbin";
        fs::copy_file(p16, bad, fs::copy_options::overwrite_existing);
        poke(bad, 4, std::vector<unsigned char>{99, 0, 0, 0});
        Shard s;
        check(!s.load(bad.string()), "unsupported version is rejected");
    }

    std::printf("\n%s (%d failure(s))\n", failures ? "FAILED" : "ALL PASSED", failures);
    // Shard::read_window keeps a thread_local ifstream open; Windows refuses to
    // delete an open file. Cleanup is best-effort only.
    std::error_code ec;
    fs::remove_all(dir, ec);
    return failures ? 1 : 0;
}
