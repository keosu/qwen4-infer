// Load-time repacking of ggml blocks into a 4-byte aligned GPU layout.
//
// Several ggml block sizes are not multiples of 4 (Q8_0 = 34 bytes, IQ3_S =
// 110, ...), so the kernels could only use byte loads. Repacking inserts two
// padding bytes so every block - and every field inside it - is 4-byte
// aligned; kernels then read 32-bit words. Field order is otherwise unchanged:
//
//   leading f16 d (Q8_0, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S):
//       [d | pad pad | rest...]           -> payload starts at byte 4
//   Q6_K (d is the last field):  [ql | qh | scales | d | pad pad]
//   Q4_K, Q5_K, IQ4_XS, IQ1_M, BF16, F32: unchanged (already aligned)
//
// The shader block sizes / offsets in shaders/matvec_*.comp follow this layout.
#pragma once

#include "gguf/gguf.h"

#include <cstdint>

namespace qwen4 {

// Bytes of one block after repacking.
uint32_t packed_block_bytes(gguf::Type t);
// Bytes of one row of K elements after repacking.
uint64_t packed_row_bytes(gguf::Type t, uint64_t K);
// Repacks `n_blocks` consecutive blocks from ggml layout (src) to GPU layout (dst).
void repack_blocks(gguf::Type t, const uint8_t* src, uint8_t* dst, uint64_t n_blocks);

}  // namespace qwen4
