// Regression test for malformed Mamba geometry rejection (Phase 2 / item L).
// Build: see tests/run_phase2_tests.ps1

#include "core/ops_cpu.h"
#include "core/common.h"

#include <cstdio>
#include <vector>

using namespace gai;

int failures = 0;
void check(bool ok, const char* name) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) ++failures;
}

template <typename Fn>
bool throws(Fn fn) {
    try { fn(); } catch (const gai::Error&) { return true; }
    return false;
}

int main() {
    // All pointers may be null: validation must fire before any dereference.
    auto call = [](int d, int d_inner, int conv_dim, int n_heads,
                   int d_head, int d_state, int k) {
        cpu::mamba2_forward(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                            nullptr, nullptr, nullptr, nullptr, nullptr,
                            1, 1, d, d_inner, conv_dim, n_heads, d_head, d_state,
                            k, 1e-5f, nullptr, nullptr);
    };

    check(throws([&] { call(16, 16, 32, 4, 4, 0, 4); }),
          "d_state=0 rejected (no division by zero)");
    check(throws([&] { call(16, 16, 8, 4, 4, 16, 4); }),
          "conv_dim < d_inner rejected");
    check(throws([&] { call(16, 16, 32, 4, 3, 16, 4); }),
          "heads*d_head != d_inner rejected");
    check(throws([&] { call(16, 16, 32, 0, 4, 16, 4); }),
          "n_heads=0 rejected");
    check(throws([&] { call(16, 16, 32, 4, 4, 16, 0); }),
          "k=0 rejected");

    std::printf("\n%s (%d failure(s))\n", failures ? "FAILED" : "ALL PASSED", failures);
    return failures ? 1 : 0;
}
