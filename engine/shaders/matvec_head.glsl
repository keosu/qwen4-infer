// Shared declarations for the quantized matrix-vector kernels  y = W x.
//
// Weights are in the repacked, 4-byte aligned layout (engine/src/model/repack.h)
// and read as 32-bit words; x is read as vec4.
//
// Each matvec_<type>.comp file:
//   1. includes this header,
//   0. optionally defines SHMEM_BASE / SHMEM_WORDS (a codebook range of the grid
//      buffer copied to shared memory; decoders read codebooks via gridw()),
//   2. defines BLOCK_ELEMS / BLOCK_BYTES (repacked size) and
//        float dot32(uint blk, uint sub)
//      = dot product of the 32 weights of sub-block `sub` of the block starting
//        at byte `blk` with this thread's 32 x values xs[0..7] (vec4),
//   3. includes matvec_main.glsl.
//
// Compiled twice: plain, and with -DMUL_MAT_ID (MoE): workgroup row y = slot,
// the expert of each slot is read from the `ids` buffer on the GPU.
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_clustered : require
#extension GL_EXT_control_flow_attributes : require

#include "iq_grid_layout.h"

#ifndef DIRECT  // (matmul_direct.glsl: a specialization constant)
layout(local_size_x = 256) in;  // one sub-block per thread, see matvec_main.glsl
#endif

layout(std430, binding = 0) readonly buffer Weights { uint wq[]; };
layout(std430, binding = 1) readonly buffer X { vec4 x4[]; };
layout(std430, binding = 2) buffer Y { float y[]; };
layout(std430, binding = 3) readonly buffer Grids { uint grid[]; };
#if defined(MUL_MAT_ID) && !defined(MATMUL)
layout(std430, binding = 4) readonly buffer Ids { uint ids[]; };
#endif

#ifndef MATMUL  // the batched matmul has its own push constants (matmul_main.glsl)
layout(push_constant) uniform Push {
    uint K;              // columns (input features)
    uint N;              // rows (output features)
    uint w_offset;       // byte offset of row 0 (of expert 0) inside the weight binding
    uint x_offset;       // float offset of x (multiple of 4)
    uint y_offset;       // float offset of y
    uint expert_stride;  // MUL_MAT_ID: bytes per expert matrix
    uint ids_offset;     // MUL_MAT_ID: first id in `ids`
    uint x_stride;       // MUL_MAT_ID: floats between the x of consecutive slots (0 = shared x)
    uint y_stride;       // MUL_MAT_ID: floats between the y of consecutive slots
    uint up_offset;      // GATE_UP: bytes from the gate matrices to the up matrices
    uint x_group;        // MUL_MAT_ID: slots sharing one x row (x row = slot / x_group)
    uint x_tok, y_tok;   // NT > 1: floats between the x / y of consecutive tokens
} pc;
#endif

#if defined(SHMEM_WORDS) && !defined(MATMUL)  // the matmul needs shared memory for its tiles
shared uint sgrid[SHMEM_WORDS];
uint gridw(uint i) { return sgrid[i - SHMEM_BASE]; }
#else
uint gridw(uint i) { return grid[i]; }
#endif

#ifdef DIRECT  // matmul_direct.glsl: the codebook as 4 f16 per entry in shared memory, f16 decoding
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
shared uvec2 quads[SHMEM_WORDS];
// codebook entry i (4 bytes) as 4 f16
uvec2 grid_quad(uint i) {
    const uint g = grid[SHMEM_BASE + i];
    return uvec2(packFloat2x16(f16vec2(float(g & 0xFFu), float((g >> 8) & 0xFFu))),
                 packFloat2x16(f16vec2(float((g >> 16) & 0xFFu), float(g >> 24))));
}
// value j of q negated where bit j of s is set (flips the f16 sign bits)
uvec2 signs4(uvec2 q, uint s) {
    return q ^ uvec2(((s & 1u) << 15) | ((s & 2u) << 30), ((s & 4u) << 13) | ((s & 8u) << 28));
}
// the 8 values of two quads times d into w[o .. o+3] (f16 pairs)
void put8(inout uint w[8], uint o, uvec2 g1, uvec2 g2, float16_t d) {
    const f16vec2 s = f16vec2(d);
    w[o] = packFloat2x16(unpackFloat2x16(g1.x) * s);
    w[o + 1] = packFloat2x16(unpackFloat2x16(g1.y) * s);
    w[o + 2] = packFloat2x16(unpackFloat2x16(g2.x) * s);
    w[o + 3] = packFloat2x16(unpackFloat2x16(g2.y) * s);
}
#endif

// This thread's 32 x values (8 vec4), loaded once by matvec_main.glsl and
// reused for every row the thread computes.
vec4 xs[8];

// ---- weight access --------------------------------------------------------------
uint w32(uint o) { return wq[o >> 2]; }                                   // o 4-byte aligned
uint byte_of(uint o) { return (wq[o >> 2] >> (8u * (o & 3u))) & 0xFFu; }  // any o
int sbyte_of(uint o) { return int(byte_of(o) << 24) >> 24; }               // signed byte
float f16_lo(uint o) { return unpackHalf2x16(w32(o)).x; }                 // f16 in the low half of a word

// ---- word -> 4 lanes ----------------------------------------------------------
vec4 u8x4(uint w) { return vec4(w & 0xFFu, (w >> 8) & 0xFFu, (w >> 16) & 0xFFu, w >> 24); }
vec4 s8x4(uint w) {
    const int i = int(w);
    return vec4(bitfieldExtract(i, 0, 8), bitfieldExtract(i, 8, 8), bitfieldExtract(i, 16, 8), bitfieldExtract(i, 24, 8));
}
// +-1 for the 4 lowest bits of `bits` (bit set -> -1)
vec4 sign4(uint bits) {
    return vec4(1.0) - 2.0 * vec4(bits & 1u, (bits >> 1) & 1u, (bits >> 2) & 1u, (bits >> 3) & 1u);
}
// ggml ksigns_iq2xs: a 7-bit sign index plus its parity as the 8th sign bit
// (computed instead of looked up: saves a dependent memory read)
uint ksign(uint s7) { return s7 | ((uint(bitCount(s7)) & 1u) << 7); }
// byte j (0..7) of the 8 bytes held in words (lo, hi)
uint byte8(uint lo, uint hi, uint j) { return ((j < 4u ? lo : hi) >> (8u * (j & 3u))) & 0xFFu; }
