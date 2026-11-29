#include "core/dtype.h"
#include <limits>

namespace gai {

const char* dtype_name(DType t) {
    switch (t) {
        case DType::F32:  return "f32";
        case DType::F16:  return "f16";
        case DType::BF16: return "bf16";
        case DType::I32:  return "i32";
        case DType::I8:   return "i8";
        case DType::U8:   return "u8";
        case DType::Q8_0: return "q8_0";
        case DType::Q4_0: return "q4_0";
        case DType::Q4_1: return "q4_1";
        case DType::U16:  return "u16";
        case DType::I64:  return "i64";
    }
    return "?";
}

DType dtype_from_name(const std::string& s) {
    if (s == "f32"  || s == "fp32")  return DType::F32;
    if (s == "f16"  || s == "fp16")  return DType::F16;
    if (s == "bf16")                 return DType::BF16;
    if (s == "i32")                  return DType::I32;
    if (s == "i8"   || s == "int8")  return DType::I8;
    if (s == "u8"   || s == "uint8")  return DType::U8;
    if (s == "q8_0" || s == "q8")    return DType::Q8_0;
    if (s == "q4_0" || s == "q4")    return DType::Q4_0;
    if (s == "q4_1")                 return DType::Q4_1;
    if (s == "u16")                  return DType::U16;
    if (s == "i64")                  return DType::I64;
    GAI_FAIL("unknown dtype: " + s);
}

int dtype_block_size(DType t) {
    switch (t) {
        case DType::Q8_0: return Q8_BLOCK;
        case DType::Q4_0:
        case DType::Q4_1: return Q4_BLOCK;
        default:          return 1;
    }
}

size_t dtype_block_bytes(DType t) {
    switch (t) {
        case DType::F32:  return 4;
        case DType::I32:  return 4;
        case DType::F16:  return 2;
        case DType::BF16: return 2;
        case DType::U16:  return 2;
        case DType::I8:   return 1;
        case DType::U8:   return 1;
        case DType::I64:  return 8;
        case DType::Q8_0: return sizeof(BlockQ8_0);
        case DType::Q4_0: return sizeof(BlockQ4_0);
        case DType::Q4_1: return sizeof(BlockQ4_1);
    }
    GAI_FAIL("unknown DType in dtype_block_bytes");
}

size_t dtype_nbytes(DType t, size_t numel) {
    int bs = dtype_block_size(t);
    size_t bb = dtype_block_bytes(t);
    if (bs == 1) {
        if (bb > 0 && numel > (std::numeric_limits<size_t>::max)() / bb) {
            GAI_FAIL("dtype_nbytes: size_t overflow in numel calculation");
        }
        return numel * bb;
    }

    const size_t bsu = static_cast<size_t>(bs);
    if (numel > (std::numeric_limits<size_t>::max)() - bsu) {
        GAI_FAIL("dtype_nbytes: size_t overflow in quantized block calculation");
    }
    size_t num_blocks = (numel + bsu - 1) / bsu;
    if (bb > 0 && num_blocks > (std::numeric_limits<size_t>::max)() / bb) {
        GAI_FAIL("dtype_nbytes: size_t overflow in quantized bytes calculation");
    }
    return num_blocks * bb;
}

}
