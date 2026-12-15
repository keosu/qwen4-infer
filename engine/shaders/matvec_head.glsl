// Shared declarations for the quantized matrix-vector kernels  y = W x.
//
// Each matvec_<type>.comp file:
//   1. includes this header,
//   2. defines BLOCK_ELEMS / BLOCK_BYTES and
//        float dot32(uint blk, uint sub, uint xb)
//      = dot product of the 32 weights of sub-block `sub` of the block starting
//        at byte `blk` of the weight buffer with x[xb .. xb+31],
//   3. includes matvec_main.glsl.
//
// Compiled twice: plain, and with -DMUL_MAT_ID (MoE): workgroup row y = slot,
// the expert of each slot is read from the `ids` buffer on the GPU.
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_EXT_control_flow_attributes : require

#include "iq_grid_layout.h"

layout(local_size_x_id = 0) in;           // = subgroup size (one subgroup per workgroup)
layout(constant_id = 1) const uint NUM_ROWS = 1;  // rows computed per workgroup

layout(std430, binding = 0) readonly buffer Weights { uint8_t wq[]; };
layout(std430, binding = 1) readonly buffer X { float x[]; };
layout(std430, binding = 2) buffer Y { float y[]; };
layout(std430, binding = 3) readonly buffer Grids { uint grid[]; };
#ifdef MUL_MAT_ID
layout(std430, binding = 4) readonly buffer Ids { uint ids[]; };
#endif

layout(push_constant) uniform Push {
    uint K;              // columns (input features)
    uint N;              // rows (output features)
    uint w_offset;       // byte offset of row 0 (of expert 0) inside the weight binding
    uint x_offset;       // float offset of x
    uint y_offset;       // float offset of y
    uint expert_stride;  // MUL_MAT_ID: bytes per expert matrix
    uint ids_offset;     // MUL_MAT_ID: first id in `ids`
    uint x_stride;       // MUL_MAT_ID: floats between the x of consecutive slots (0 = shared x)
    uint y_stride;       // MUL_MAT_ID: floats between the y of consecutive slots
} pc;

// ---- byte-level access to the weight buffer ---------------------------------
uint u8(uint o) { return uint(wq[o]); }
int i8(uint o) { return int(int8_t(wq[o])); }
uint u16(uint o) { return u8(o) | (u8(o + 1) << 8); }
uint u32(uint o) { return u16(o) | (u16(o + 2) << 16); }
float f16(uint o) { return unpackHalf2x16(u16(o)).x; }

// ---- codebooks ----------------------------------------------------------------
// byte j (0..7) of 64-bit grid entry k of the table at word offset `base`
uint grid8(uint base, uint k, uint j) { return (grid[base + 2 * k + (j >> 2)] >> (8 * (j & 3))) & 0xffu; }
// byte j (0..3) of 32-bit grid entry k
uint grid4(uint base, uint k, uint j) { return (grid[base + k] >> (8 * j)) & 0xffu; }
// signed byte j of a 64-bit entry (IQ1 grids hold int8 values)
int grid8s(uint base, uint k, uint j) { return int(grid8(base, k, j) << 24) >> 24; }
float sgn(uint bits, uint j) { return (bits & (1u << j)) != 0u ? -1.0 : 1.0; }
