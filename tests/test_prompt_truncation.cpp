// Regression test for multimodal-aware prompt truncation (Phase 2 / item I).
// Build: g++ -std=c++20 -I. tests/test_prompt_truncation.cpp core/common.cpp -o test_pt && ./test_pt

#include "inference/prompt_truncation.h"
#include "core/common.h"

#include <cstdio>
#include <vector>

using namespace gai;

int failures = 0;
void check(bool ok, const char* name) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) ++failures;
}

std::vector<i32> make_tokens(int n, i32 visual_id) {
    std::vector<i32> v;
    for (int i = 0; i < n; ++i) v.push_back(i < 4 ? visual_id : 100 + i);
    return v;
}

int main() {
    const i32 VIS = 7;  // distinct visual placeholder id

    // No truncation: everything is unchanged.
    {
        auto t = make_tokens(10, VIS);
        int ov[4] = {0, 1, 2, 3};
        auto p = prompt_trunc::make(t, 100, ov, 4);
        check(p.tokens == t && p.override_pos == std::vector<int>({0, 1, 2, 3}) && p.drop == 0,
              "short prompt: tokens and overrides unchanged");
    }

    // Long prompt, visual prefix at the front: all visual tokens survive and
    // their overrides are remapped to the same leading indices.
    {
        auto t = make_tokens(40, VIS);
        int ov[4] = {0, 1, 2, 3};
        auto p = prompt_trunc::make(t, 16, ov, 4);
        bool ok = p.drop == 24 && p.tokens.size() == 16;
        ok = ok && p.override_pos == std::vector<int>({0, 1, 2, 3});
        for (int i = 0; i < 4; ++i) ok = ok && p.tokens[i] == VIS;
        // tail of the text must be preserved, not the head
        ok = ok && p.tokens.back() == t.back();
        check(ok, "long prompt: visual prefix pinned, text tail preserved");
    }

    // Overrides in the middle of the prompt survive with correct remapping.
    {
        auto t = make_tokens(40, VIS);
        t[5] = VIS; t[9] = VIS;
        int ov[2] = {5, 9};
        auto p = prompt_trunc::make(t, 20, ov, 2);
        bool ok = p.tokens.size() == 20 && p.drop == 20;
        // Verify overrides point at surviving visual tokens after remapping.
        ok = ok && p.override_pos.size() == 2;
        for (int q : p.override_pos) ok = ok && q >= 0 && q < (int)p.tokens.size() &&
                                             p.tokens[q] == VIS;
        check(ok, "overrides in mid-prompt: pinned and remapped to surviving tokens");
    }

    // No overrides: behaviour matches the old "keep first, drop from index 1" rule.
    {
        auto t = make_tokens(40, VIS);
        auto p = prompt_trunc::make(t, 16, nullptr, 0);
        bool ok = p.drop == 24 && p.tokens.size() == 16 && p.tokens[0] == t[0] &&
                  p.tokens.back() == t.back();
        check(ok, "text-only prompt: first token + tail preserved");
    }

    // Impossible request fails loudly instead of silently deleting an image.
    {
        auto t = make_tokens(20, VIS);
        int ov[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        bool threw = false;
        try {
            (void)prompt_trunc::make(t, 4, ov, 8);
        } catch (const gai::Error&) {
            threw = true;
        }
        check(threw, "too many pinned tokens: fails loudly");
    }

    std::printf("\n%s (%d failure(s))\n", failures ? "FAILED" : "ALL PASSED", failures);
    return failures ? 1 : 0;
}
