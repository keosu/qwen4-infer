// Kernel arguments of the HIP MoE matmuls, shared by the kernels
// (engine/hip/moe_matmul.hip, compiled by clang) and the host side
// (engine/src/model/hip_moe.cpp in hybrid-integration.patch, compiled by MSVC):
// plain integers only, so the layout is the same for both compilers.
#ifndef QWEN4_HIP_MOE_ARGS_H
#define QWEN4_HIP_MOE_ARGS_H

#include <stdint.h>

// Tile of one workgroup: QWEN4_MOE_WAVES waves of 32 lanes, 16 weight rows per
// wave; up to 16 * QWEN4_MOE_TOKEN_GROUPS assignments (tokens), in groups of 16
// (empty groups are skipped). Measured best on the 890M (engine/tools/bench_matmul).
#define QWEN4_MOE_WAVES 8
#define QWEN4_MOE_TOKEN_GROUPS 4
#define QWEN4_MOE_BM (16 * QWEN4_MOE_WAVES)
#define QWEN4_MOE_BN (16 * QWEN4_MOE_TOKEN_GROUPS)

struct MoeArgs {
    uint64_t w;        // device address of expert 0 (gate matrices with gate+up)
    uint64_t x;        // f32 activations; row r at x + r * x_stride floats
    uint64_t y;        // f32 output; assignment a at y + a * y_stride floats
    uint64_t groups;   // u32 offs[n_expert + 1], then the assignments ordered by expert
    uint64_t grid;     // u32 codebook of the weight format (iq_tables.h layout)
    uint32_t K, N;     // columns (multiple of 256), rows of one expert matrix
    uint32_t x_stride, y_stride;
    uint32_t expert_stride;     // bytes per expert matrix
    uint32_t n_used;            // experts per token
    uint32_t x_per_assignment;  // 1: X row = assignment (down); 0: X row = assignment / n_used
    uint32_t up_offset;         // gate+up: bytes from the gate matrices to the up matrices
    uint32_t n_expert;
};

#endif
