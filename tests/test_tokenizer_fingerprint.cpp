// Regression test for the canonical tokenizer fingerprint (Phase 2 / item B).
// Build: g++ -std=c++20 -I. tests/test_tokenizer_fingerprint.cpp tokenizer/tokenizer.cpp core/common.cpp core/unicode.cpp -o test_tf

#include "tokenizer/tokenizer.h"
#include "core/common.h"

#include <cstdio>
#include <string>
#include <vector>

using namespace gai;

int failures = 0;
void check(bool ok, const char* name) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) ++failures;
}

Tokenizer make(const VocabOptions& opts = {}, int vocab_extra = 0) {
    std::vector<std::string> vocab;
    for (int i = 0; i < 260 + vocab_extra; ++i) vocab.push_back("t" + std::to_string(i));
    std::vector<std::pair<std::string, std::string>> merges;
    merges.push_back({"t0", "t1"});
    merges.push_back({"t2", "t3"});
    merges.push_back({"t100", "t101"});  // left id >= 100: catches the old (key<<32) truncation
    Tokenizer tk;
    tk.build(vocab, merges, opts);
    return tk;
}

int main() {
    const u64 base = make().fingerprint();
    check(base == make().fingerprint(), "identical tokenizers -> identical fingerprint");
    check(base != 0, "fingerprint is non-zero");

    VocabOptions o1; o1.special_ids = {1, 2, 3};
    check(make(o1).fingerprint() != base, "special-token ids change the fingerprint");

    VocabOptions o2; o2.bos_id = 9; o2.eos_id = 10;
    check(make(o2).fingerprint() != base, "bos/eos ids change the fingerprint");

    VocabOptions o3; o3.pretok = PreTokKind::Qwen;
    check(make(o3).fingerprint() != base, "pretokenizer kind changes the fingerprint");

    check(make(VocabOptions{}, 1).fingerprint() != base, "vocabulary size changes the fingerprint");

    std::printf("\n%s (%d failure(s))\n", failures ? "FAILED" : "ALL PASSED", failures);
    return failures ? 1 : 0;
}
