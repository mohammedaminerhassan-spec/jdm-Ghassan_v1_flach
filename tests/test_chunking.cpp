// Regression test for the long-document chunking fix (Phase 2 / item C).
// Build: g++ -std=c++20 -I. tests/test_chunking.cpp -o test_chunking && ./test_chunking

#include "training/chunking.h"
#include "core/common.h"

#include <cstdio>
#include <vector>

using namespace gai;

namespace {

struct RecordingWriter {
    std::vector<std::vector<i32>> docs;
    std::vector<std::vector<u8>> masks;

    void add_document(const std::vector<i32>& t, const std::vector<u8>* m = nullptr) {
        docs.push_back(t);
        masks.push_back(m ? *m : std::vector<u8>{});
    }
};

int failures = 0;

void check(bool ok, const char* name) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) ++failures;
}

void run_case(const std::vector<i32>& tokens, int max_len, size_t expect_docs,
              const char* name) {
    RecordingWriter w;
    const size_t written = add_document_chunked(w, tokens, nullptr, max_len);

    std::vector<i32> joined;
    for (const auto& d : w.docs) joined.insert(joined.end(), d.begin(), d.end());

    bool all_bounded = true;
    if (max_len > 0) {
        for (const auto& d : w.docs) {
            if (d.empty() || static_cast<int>(d.size()) > max_len) all_bounded = false;
        }
    }

    check(written == expect_docs && w.docs.size() == expect_docs && joined == tokens &&
              all_bounded,
          name);
}

} // namespace

int main() {
    std::vector<i32> seq;
    for (i32 i = 0; i < 64; ++i) seq.push_back(i);

    run_case(std::vector<i32>(seq.begin(), seq.begin() + 10), 16, 1,
             "shorter than seq -> 1 doc, tokens intact");
    run_case(std::vector<i32>(seq.begin(), seq.begin() + 16), 16, 1,
             "exactly seq -> 1 doc, tokens intact");
    run_case(std::vector<i32>(seq.begin(), seq.begin() + 19), 16, 2,
             "slightly longer (seq+3) -> 2 docs, tail preserved");
    run_case(seq, 16, 4, "4x seq -> 4 docs, full concatenation");
    run_case(seq, 7, 10, "non-divisible length -> ceil(N/seq) docs");
    run_case(seq, 0, 1, "max_len<=0 disables chunking -> 1 doc");

    // Loss mask must be sliced in lockstep with the tokens.
    {
        RecordingWriter w;
        std::vector<u8> mask;
        for (size_t i = 0; i < seq.size(); ++i) mask.push_back((i % 3) ? 1 : 0);
        add_document_chunked(w, seq, &mask, 16);

        std::vector<i32> joined_t;
        std::vector<u8> joined_m;
        for (size_t d = 0; d < w.docs.size(); ++d) {
            joined_t.insert(joined_t.end(), w.docs[d].begin(), w.docs[d].end());
            joined_m.insert(joined_m.end(), w.masks[d].begin(), w.masks[d].end());
        }
        bool masks_ok = (joined_m == mask) && (joined_t == seq) && w.docs.size() == 4;
        for (size_t d = 0; d < w.docs.size(); ++d) {
            if (w.masks[d].size() != w.docs[d].size()) masks_ok = false;
        }
        check(masks_ok, "loss mask sliced in lockstep, no label drift");
    }

    std::printf("\n%s (%d failure(s))\n", failures ? "FAILED" : "ALL PASSED", failures);
    return failures ? 1 : 0;
}
