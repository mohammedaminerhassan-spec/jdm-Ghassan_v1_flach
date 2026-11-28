#pragma once

// Shared document-chunking helper used by every GBIN shard producer.

#include "core/common.h"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace gai {

// Split an over-long document into sequences of at most max_len tokens and add
// each piece through `writer.add_document(...)`.
//
// Why: resizing a document to its first max_len tokens silently discarded the
// tail. Chunking keeps every token. The loss mask is sliced in lockstep so
// supervised labels stay attached to their tokens, and every chunk is added as
// its own document so no training target ever crosses a document boundary.
//
// `Writer` only needs:
//   void add_document(const std::vector<i32>&, const std::vector<u8>*);
// which both ShardWriter and tools::ShardManager satisfy.
//
// Returns the number of documents written (1 for the no-chunk path).
template <typename Writer>
size_t add_document_chunked(Writer& writer,
                            const std::vector<i32>& tokens,
                            const std::vector<u8>* mask,
                            int max_len) {
    if (max_len <= 0 || static_cast<int>(tokens.size()) <= max_len) {
        writer.add_document(tokens, mask);
        return 1;
    }
    const size_t chunk = static_cast<size_t>(max_len);
    size_t written = 0;
    for (size_t start = 0; start < tokens.size(); start += chunk) {
        const size_t n = std::min(chunk, tokens.size() - start);
        std::vector<i32> part(tokens.begin() + start, tokens.begin() + start + n);
        if (mask && mask->size() == tokens.size()) {
            std::vector<u8> part_mask(mask->begin() + start, mask->begin() + start + n);
            writer.add_document(part, &part_mask);
        } else {
            writer.add_document(part, nullptr);
        }
        ++written;
    }
    return written;
}

} // namespace gai
