#pragma once

// Prompt truncation that respects multimodal embedding overrides.

#include "core/common.h"

#include <vector>

namespace gai {
namespace prompt_trunc {

struct Plan {
    std::vector<i32> tokens;       // possibly truncated prompt
    std::vector<int> override_pos; // indices into `tokens` carrying embeddings
    int drop = 0;                  // number of tokens removed
};

// Build a prompt of at most max_context tokens without ever dropping a token
// that carries a visual embedding. `override_pos` are indices into `tokens`.
// The returned override_pos values are indices into Plan::tokens.
//
// Tokens are removed from the first non-pinned positions after index 0, which
// preserves the leading BOS/visual prefix and the tail of the text - the same
// shape as the old `erase(begin()+1, ...)` but without destroying images.
inline Plan make(const std::vector<i32>& tokens, int max_context,
                 const int* override_pos, int n_override) {
    Plan p;
    if (n_override > 0) {
        GAI_CHECK(override_pos != nullptr, "prompt_trunc: null override_pos with n_override > 0");
        p.override_pos.assign(override_pos, override_pos + n_override);
        for (int q : p.override_pos)
            GAI_CHECK(q >= 0 && q < static_cast<int>(tokens.size()),
                      "prompt_trunc: visual override position out of range");
    }
    if (max_context <= 0 || static_cast<int>(tokens.size()) <= max_context) {
        p.tokens = tokens;
        return p;
    }

    const int drop = static_cast<int>(tokens.size()) - max_context;
    std::vector<char> pinned(tokens.size(), 0);
    pinned[0] = 1;  // preserve the old BOS/first-token behaviour
    for (int q : p.override_pos) pinned[static_cast<size_t>(q)] = 1;

    size_t droppable = 0;
    for (char c : pinned) if (!c) ++droppable;
    GAI_CHECK(droppable >= static_cast<size_t>(drop),
              "prompt_trunc: prompt exceeds max_context but too many tokens carry "
              "visual embeddings; raise max_context or reduce the visual token count");

    std::vector<int> remap(tokens.size(), -1);
    p.tokens.clear();
    p.tokens.reserve(tokens.size() - static_cast<size_t>(drop));
    int removed = 0;
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (!pinned[i] && removed < drop) { ++removed; continue; }
        remap[i] = static_cast<int>(p.tokens.size());
        p.tokens.push_back(tokens[i]);
    }
    for (int& q : p.override_pos) q = remap[static_cast<size_t>(q)];
    p.drop = drop;
    return p;
}

} // namespace prompt_trunc
} // namespace gai
