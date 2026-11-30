#include "training/dataloader.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {
void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "cpu_regression_test: %s\n", message);
        std::abort();
    }
}

void write_u32_le(std::ostream& out, gai::u32 value) {
    unsigned char b[4] = {
        static_cast<unsigned char>(value & 0xffu),
        static_cast<unsigned char>((value >> 8) & 0xffu),
        static_cast<unsigned char>((value >> 16) & 0xffu),
        static_cast<unsigned char>((value >> 24) & 0xffu)
    };
    out.write(reinterpret_cast<const char*>(b), 4);
}

void write_u64_le(std::ostream& out, gai::u64 value) {
    unsigned char b[8];
    for (int i = 0; i < 8; ++i)
        b[i] = static_cast<unsigned char>((value >> (8 * i)) & 0xffu);
    out.write(reinterpret_cast<const char*>(b), 8);
}

bool same_batch(const gai::Batch& a, const gai::Batch& b) {
    return a.B == b.B && a.T == b.T &&
           a.ids == b.ids && a.targets == b.targets &&
           a.segment_ids == b.segment_ids &&
           a.tokens_supervised == b.tokens_supervised;
}
}

int main() {
    using namespace gai;
    const fs::path root = fs::temp_directory_path() / "ghassan_ai_cpu_regression";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root, ec);
    require(!ec, "could not create temporary test directory");

    // GBIN v1 remains readable even though the current writer emits v2.
    const fs::path v1_path = root / "legacy-v1.gbin";
    {
        std::ofstream out(v1_path, std::ios::binary | std::ios::trunc);
        require(out.good(), "could not create v1 shard");
        write_u32_le(out, GBIN_MAGIC);
        write_u32_le(out, 1u);
        write_u32_le(out, 1u); // u32 token storage
        write_u32_le(out, 0u); // no mask
        write_u64_le(out, 6u);
        write_u64_le(out, 2u);
        for (u32 token : std::array<u32, 6>{1, 2, 3, 4, 5, 6})
            write_u32_le(out, token);
        write_u64_le(out, 0u);
        write_u64_le(out, 3u);
        out.close();
        require(!out.fail(), "could not finish v1 shard");
    }
    Shard legacy;
    require(legacy.load(v1_path.string()), "GBIN v1 full load failed");
    require(legacy.n_tokens() == 6 && legacy.n_docs() == 2,
            "GBIN v1 metadata was not preserved");

    // Compare a fast-forwarded loader with a loader that consumed the same
    // skipped batch through next(). Their subsequent batches must be identical.
    const fs::path v2_path = root / "train.gbin";
    {
        ShardWriter writer(v2_path.string(), 128, false, 0);
        for (int doc = 0; doc < 8; ++doc) {
            std::vector<i32> tokens;
            for (int i = 0; i < 48; ++i)
                tokens.push_back(static_cast<i32>((doc * 13 + i) % 127));
            writer.add_document(tokens);
        }
        writer.close();
        require(writer.token_count() == 8u * 48u, "v2 writer lost tokens");
    }

    const BatchSpec spec{3, 5, false};
    DataLoader skipped;
    DataLoader sequential;
    skipped.set_vocab_size(128);
    sequential.set_vocab_size(128);
    require(skipped.open({v2_path.string()}, spec, 991827u),
            "could not open fast-forward loader");
    require(sequential.open({v2_path.string()}, spec, 991827u),
            "could not open sequential loader");

    Batch discarded;
    Batch expected;
    Batch actual;
    require(sequential.next(discarded), "could not consume reference batch");
    require(sequential.next(expected), "could not obtain reference batch");
    skipped.fast_forward(1);
    require(skipped.next(actual), "could not obtain fast-forwarded batch");
    require(same_batch(expected, actual),
            "fast_forward did not preserve next() RNG/state progression");

    fs::remove_all(root, ec);
    std::puts("cpu_regression_test: GBIN v1 compatibility and loader replay passed");
    return 0;
}
