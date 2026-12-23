// MoE expert matmuls of a prefill chunk on the matrix units (WMMA), in HIP.
//
// Same contract as the Vulkan grouped matmul (shaders/matmul_coop.glsl with
// MUL_MAT_ID): the chunk's assignments a = token * n_used + slot are grouped by
// expert (shaders/moe_group.comp writes groups = offs[n_expert + 1] followed by
// the assignment list); workgroup (x, y, z) computes rows [x*BM, x*BM + BM) of
// expert y for the z-th tile of BN of that expert's assignments:
//     down:     Y[a][row] = W_e[row] . X[a]
//     gate+up:  Y[a][row] = silu(G_e[row] . X[a / n_used]) * (U_e[row] . X[a / n_used])
//
// Why HIP for this: on gfx11 the WMMA register layouts are documented, so each
// lane decodes the quantized weights of *its own* row straight into a WMMA B
// fragment. The Vulkan cooperative-matrix version has to store every decoded
// tile to shared memory and coopMatLoad it back (the fragment layout is opaque
// there); here only the activations go through shared memory.
//
// gfx11 WMMA (wave32), D = A x B + C, 16 x 16 x 16, f16 inputs, f32 accumulators:
//   A (M x K): lane l holds row l % 16, 16 consecutive k   (lanes 16-31: copy of 0-15)
//   B (K x N): lane l holds column l % 16, 16 consecutive k (lanes 16-31: copy of 0-15)
//   C (M x N): lane l holds column l % 16, rows 2i + l / 16 (i = 0..7)
// with M = tokens (A: activations, from shared memory) and N = weight rows
// (B: decoded weights), so a lane's accumulators are one weight row x 8 tokens.
//
// A 32-weight sub-block of a row is decoded half by lane l (k 0..15) and half
// by lane l + 16 (k 16..31); v_permlanex16 swaps the halves, so both lanes get
// the B fragments of both 16-k steps (the replication WMMA needs) and nothing
// is decoded twice.
#include <hip/hip_runtime.h>

#include "moe_args.h"

typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef _Float16 half2v __attribute__((ext_vector_type(2)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));

namespace {

constexpr uint32_t kBlockElems = 256;
constexpr uint32_t kChunkK = 256;             // activations staged per k step (one block)
constexpr uint32_t kXStride = kChunkK + 8;    // halves per staged token row (+8: no bank conflicts)

__device__ inline uint32_t pack_half2(float a, float b) {
    return __builtin_bit_cast(uint32_t, half2v{(_Float16)a, (_Float16)b});
}
// 4 grid bytes -> 4 f16 (two words)
__device__ inline uint2 bytes_to_halves(uint32_t g) {
    return make_uint2(pack_half2((float)(g & 0xFFu), (float)((g >> 8) & 0xFFu)),
                      pack_half2((float)((g >> 16) & 0xFFu), (float)(g >> 24)));
}
// Negates value j of the 4 f16 in q when bit j of s is set (flips the sign bits).
__device__ inline uint2 apply_signs(uint2 q, uint32_t s) {
    return make_uint2(q.x ^ (((s & 1u) << 15) | ((s & 2u) << 30)), q.y ^ (((s & 4u) << 13) | ((s & 8u) << 28)));
}
__device__ inline uint32_t scale_half2(uint32_t v, half2v s) {
    return __builtin_bit_cast(uint32_t, __builtin_bit_cast(half2v, v) * s);
}
// Writes 8 grid values (two quads, already signed) times the scale into out[o..o+3].
__device__ inline void put8(u32x8& out, int o, uint2 g1, uint2 g2, _Float16 d) {
    const half2v s = {d, d};
    out[o + 0] = scale_half2(g1.x, s);
    out[o + 1] = scale_half2(g1.y, s);
    out[o + 2] = scale_half2(g2.x, s);
    out[o + 3] = scale_half2(g2.y, s);
}
__device__ inline _Float16 f16_lo(uint32_t w) { return __builtin_bit_cast(_Float16, (uint16_t)(w & 0xFFFFu)); }
// ggml ksigns_iq2xs: 7 sign bits plus their parity as the 8th
__device__ inline uint32_t ksign(uint32_t s7) { return s7 | ((__builtin_popcount(s7) & 1u) << 7); }

// ---- weight formats (repacked layouts, see src/model/repack.h) --------------
// Each format: kBlockBytes, kWords (32-bit words per block), kQuads (codebook
// entries of 4 values, kept in shared memory as 4 f16), quad(grid, i) to build
// them, and decode<S>(b, hf, quads): the 16 weights k = 16*hf .. 16*hf + 15 of
// sub-block S of the block held in b[] as 8 words of f16 pairs.
// S is a template parameter so b[] is only indexed by constants (stays in VGPRs).

// IQ3_S (112 bytes): { f16 d; pad; u8 qs[64] at 4; u8 qh[8] at 68; u8 signs[32] at 76;
// u8 scales[4] at 108 }; sub-block scale d * (1 + 2 * nibble); 9-bit grid index.
struct Iq3S {
    static constexpr uint32_t kBlockBytes = 112, kWords = 28, kQuads = 512;
    static __device__ uint2 quad(const uint32_t* grid, uint32_t i) { return bytes_to_halves(grid[i]); }
    template <int S>
    static __device__ u32x8 decode(const uint32_t* b, uint32_t hf, const uint2* quads) {
        const uint32_t nib = (b[27] >> (4 * S)) & 0xFu;
        const _Float16 d = (_Float16)((float)f16_lo(b[0]) * (float)(1u + 2u * nib));
        const uint32_t qw = hf ? b[2 + 2 * S] : b[1 + 2 * S];                         // 4 low index bytes
        const uint32_t qh = ((b[17 + S / 4] >> (8 * (S & 3))) & 0xFFu) >> (4 * hf);  // their 9th bits
        const uint32_t sw = hf ? (b[19 + S] >> 16) : b[19 + S];                       // 2 sign bytes
        u32x8 out;
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const uint32_t i1 = ((qw >> (16 * l)) & 0xFFu) | ((qh << (8 - 2 * l)) & 256u);
            const uint32_t i2 = ((qw >> (16 * l + 8)) & 0xFFu) | ((qh << (7 - 2 * l)) & 256u);
            const uint32_t sb = (sw >> (8 * l)) & 0xFFu;
            put8(out, 4 * l, apply_signs(quads[i1], sb), apply_signs(quads[i2], sb >> 4), d);
        }
        return out;
    }
};

// IQ3_XXS (100 bytes): { f16 d; pad; u8 grid_idx[64] at 4; u32 scales_signs[8] at 68 };
// sub-block word a: four 7-bit sign indices + 4-bit scale (d * (0.5 + a >> 28) / 2).
struct Iq3Xxs {
    static constexpr uint32_t kBlockBytes = 100, kWords = 25, kQuads = 256;
    static __device__ uint2 quad(const uint32_t* grid, uint32_t i) { return bytes_to_halves(grid[i]); }
    template <int S>
    static __device__ u32x8 decode(const uint32_t* b, uint32_t hf, const uint2* quads) {
        const uint32_t a = b[17 + S];
        const _Float16 d = (_Float16)((float)f16_lo(b[0]) * (0.5f + (float)(a >> 28)) * 0.5f);
        const uint32_t qw = hf ? b[2 + 2 * S] : b[1 + 2 * S];
        u32x8 out;
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const uint32_t sb = ksign((a >> (7 * (2 * hf + l))) & 127u);
            put8(out, 4 * l, apply_signs(quads[(qw >> (16 * l)) & 0xFFu], sb),
                 apply_signs(quads[(qw >> (16 * l + 8)) & 0xFFu], sb >> 4), d);
        }
        return out;
    }
};

// Lane l <-> lane l ^ 16 (the other half of the wave32)
__device__ inline u32x8 swap_halves(u32x8 v) {
    u32x8 r;
#pragma unroll
    for (int i = 0; i < 8; ++i) r[i] = __builtin_amdgcn_permlanex16(v[i], v[i], 0x76543210u, 0xfedcba98u, false, false);
    return r;
}

template <class F>
__device__ inline void load_block(uint32_t* b, const uint8_t* p) {
    if constexpr (F::kBlockBytes % 16 == 0) {
#pragma unroll
        for (uint32_t i = 0; i < F::kWords / 4; ++i) *(uint4*)(b + 4 * i) = ((const uint4*)p)[i];
    } else {
#pragma unroll
        for (uint32_t i = 0; i < F::kWords; ++i) b[i] = ((const uint32_t*)p)[i];
    }
}

template <class F, int NW, int NTG, bool GU>
__device__ void moe_mm(const MoeArgs& a) {
    constexpr uint32_t BM = 16 * NW, BN = 16 * NTG, kW = F::kWords;
    __shared__ uint2 quads[F::kQuads];
    __shared__ _Float16 xs[BN * kXStride];
    __shared__ uint32_t xrow[BN];

    const uint32_t tid = threadIdx.x, wave = tid / 32, lane = tid % 32, l16 = lane % 16, hi = lane / 16;
    const uint32_t* groups = (const uint32_t*)a.groups;
    const uint32_t e = blockIdx.y, tile0 = blockIdx.z * BN;
    const uint32_t first = groups[e], n_group = groups[e + 1] - first;
    if (tile0 >= n_group) return;  // uniform: this expert has no assignments in this tile
    const uint32_t n_items = min(BN, n_group - tile0);
    const uint32_t* list = groups + a.n_expert + 1 + first + tile0;

    for (uint32_t i = tid; i < F::kQuads; i += NW * 32) quads[i] = F::quad((const uint32_t*)a.grid, i);
    for (uint32_t i = tid; i < BN; i += NW * 32)
        xrow[i] = i < n_items ? (a.x_per_assignment ? list[i] : list[i] / a.n_used) : ~0u;

    // this lane's weight row (clamped: rows past N compute garbage that is not stored)
    const uint32_t row = blockIdx.x * BM + wave * 16 + l16;
    const uint32_t row_bytes = (a.K / kBlockElems) * F::kBlockBytes;
    const uint8_t* wrow = (const uint8_t*)a.w + (size_t)e * a.expert_stride + (size_t)min(row, a.N - 1) * row_bytes;
    const float* x = (const float*)a.x;

    float8 acc[NTG], accu[NTG];
#pragma unroll
    for (int t = 0; t < NTG; ++t) acc[t] = float8{}, accu[t] = float8{};

    const uint32_t n_kb = a.K / kBlockElems;
    const uint32_t n_tg = (n_items + 15) / 16;  // token groups with assignments (the rest are skipped)
    for (uint32_t kb = 0; kb < n_kb; ++kb) {
        __syncthreads();  // previous activations consumed (and xrow / quads written, first time)
        // stage the tile's activations of this k step as f16 (empty token groups are not read)
        for (uint32_t i = tid; i < n_tg * 16 * (kChunkK / 4); i += NW * 32) {
            const uint32_t j = i / (kChunkK / 4), q = i % (kChunkK / 4);
            const uint32_t xr = xrow[j];
            const float4 v = xr != ~0u ? *(const float4*)(x + (size_t)xr * a.x_stride + kb * kChunkK + q * 4) : float4{};
            *(uint2*)(xs + j * kXStride + q * 4) = make_uint2(pack_half2(v.x, v.y), pack_half2(v.z, v.w));
        }
        uint32_t b[kW], bu[kW];
        load_block<F>(b, wrow + kb * F::kBlockBytes);
        if constexpr (GU) load_block<F>(bu, wrow + a.up_offset + kb * F::kBlockBytes);
        __syncthreads();

        auto sub = [&]<int S>() {
            const u32x8 own = F::template decode<S>(b, hi, quads);
            const u32x8 oth = swap_halves(own);
            const half16 b0 = __builtin_bit_cast(half16, hi ? oth : own);  // k 0..15 of the sub-block
            const half16 b1 = __builtin_bit_cast(half16, hi ? own : oth);  // k 16..31
            half16 u0, u1;
            if constexpr (GU) {
                const u32x8 ownu = F::template decode<S>(bu, hi, quads);
                const u32x8 othu = swap_halves(ownu);
                u0 = __builtin_bit_cast(half16, hi ? othu : ownu);
                u1 = __builtin_bit_cast(half16, hi ? ownu : othu);
            }
#pragma unroll
            for (int t = 0; t < NTG; ++t) {
                if (t > 0 && (uint32_t)t >= n_tg) break;  // uniform
                const _Float16* xp = xs + (t * 16 + l16) * kXStride + S * 32;
                const half16 a0 = *(const half16*)xp, a1 = *(const half16*)(xp + 16);
                acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[t]);
                acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[t]);
                if constexpr (GU) {
                    accu[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, u0, accu[t]);
                    accu[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, u1, accu[t]);
                }
            }
        };
        sub.template operator()<0>();
        sub.template operator()<1>();
        sub.template operator()<2>();
        sub.template operator()<3>();
        sub.template operator()<4>();
        sub.template operator()<5>();
        sub.template operator()<6>();
        sub.template operator()<7>();
    }

    // lane: weight row `row`, tokens t*16 + 2i + hi; 16 lanes write 16 consecutive floats
    if (row >= a.N) return;
    float* y = (float*)a.y;
#pragma unroll
    for (int t = 0; t < NTG; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t m = t * 16 + 2 * i + hi;
            if (m >= n_items) continue;
            float v = acc[t][i];
            if constexpr (GU) v = v / (1.0f + __expf(-v)) * accu[t][i];
            y[(size_t)list[m] * a.y_stride + row] = v;
        }
}

}  // namespace

// Entry points (looked up by name from the host): moe_<format>[_gu]
#define QWEN4_MOE_ENTRY(name, F)                                                                                     \
    extern "C" __global__ void __launch_bounds__(QWEN4_MOE_WAVES * 32) moe_##name(MoeArgs a) {                      \
        moe_mm<F, QWEN4_MOE_WAVES, QWEN4_MOE_TOKEN_GROUPS, false>(a);                                               \
    }                                                                                                                \
    extern "C" __global__ void __launch_bounds__(QWEN4_MOE_WAVES * 32) moe_##name##_gu(MoeArgs a) {                 \
        moe_mm<F, QWEN4_MOE_WAVES, QWEN4_MOE_TOKEN_GROUPS, true>(a);                                                \
    }

#ifndef QWEN4_MOE_NO_ENTRIES
QWEN4_MOE_ENTRY(iq3_s, Iq3S)
QWEN4_MOE_ENTRY(iq3_xxs, Iq3Xxs)
#endif
