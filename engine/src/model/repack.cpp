#include "model/repack.h"

#include <cstring>

namespace qwen4 {

namespace {
enum class Kind { Same, PadAfterD, PadAtEnd };

Kind kind_of(gguf::Type t) {
    using gguf::Type;
    switch (t) {
        case Type::Q8_0:
        case Type::IQ2_XXS:
        case Type::IQ2_XS:
        case Type::IQ2_S:
        case Type::IQ3_XXS:
        case Type::IQ3_S: return Kind::PadAfterD;
        case Type::Q6_K: return Kind::PadAtEnd;
        default: return Kind::Same;
    }
}
}  // namespace

uint32_t packed_block_bytes(gguf::Type t) {
    const uint32_t b = gguf::type_info(t).block_bytes;
    return kind_of(t) == Kind::Same ? b : b + 2;
}

uint64_t packed_row_bytes(gguf::Type t, uint64_t K) {
    return K / gguf::type_info(t).block_elems * packed_block_bytes(t);
}

void repack_blocks(gguf::Type t, const uint8_t* src, uint8_t* dst, uint64_t n_blocks) {
    const uint32_t sb = gguf::type_info(t).block_bytes;
    const uint32_t db = packed_block_bytes(t);
    switch (kind_of(t)) {
        case Kind::Same:
            std::memcpy(dst, src, sb * n_blocks);
            return;
        case Kind::PadAfterD:
            for (uint64_t i = 0; i < n_blocks; ++i, src += sb, dst += db) {
                std::memcpy(dst, src, 2);              // f16 d
                dst[2] = dst[3] = 0;                   // padding
                std::memcpy(dst + 4, src + 2, sb - 2); // payload
            }
            return;
        case Kind::PadAtEnd:
            for (uint64_t i = 0; i < n_blocks; ++i, src += sb, dst += db) {
                std::memcpy(dst, src, sb);
                dst[sb] = dst[sb + 1] = 0;
            }
            return;
    }
}

}  // namespace qwen4
