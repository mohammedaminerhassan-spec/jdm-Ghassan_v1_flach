// Regression test for Parquet dictionary encoding IDs (Phase 2 / item A).
// Build: g++ -std=c++20 -I. tests/test_parquet_encoding.cpp -o test_pe && ./test_pe

#include "format/parquet.h"

#include <cstdio>

using namespace gai;

int failures = 0;
void check(bool ok, const char* name) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) ++failures;
}

int main() {
    check(parquet_encoding::PLAIN == 0, "PLAIN encoding id is 0");
    check(parquet_encoding::PLAIN_DICTIONARY == 2, "PLAIN_DICTIONARY id is 2 (was wrongly 1)");
    check(parquet_encoding::RLE_DICTIONARY == 8, "RLE_DICTIONARY id is 8 (was wrongly 7)");
    check(parquet_encoding::is_dictionary(2) && parquet_encoding::is_dictionary(8),
          "both dictionary ids are recognised");
    check(!parquet_encoding::is_dictionary(1) && !parquet_encoding::is_dictionary(7),
          "legacy wrong ids 1 and 7 and DELTA_BYTE_ARRAY are NOT dictionaries");
    check(parquet_encoding::is_plain(0) && !parquet_encoding::is_plain(7),
          "PLAIN classification is exact");
    std::printf("\n%s (%d failure(s))\n", failures ? "FAILED" : "ALL PASSED", failures);
    return failures ? 1 : 0;
}
