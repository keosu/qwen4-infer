// MoE expert matmuls (prefill, tokens grouped by expert) on cooperative
// matrices, with the weights decoded straight into the B matrices.
//
// Same contract as matmul_coop.glsl with MUL_MAT_ID (push constants, groups
// buffer, GATE_UP): workgroup (x, y, z) computes rows [x*BM, x*BM + BM) of
// expert y for its z-th tile of BN assignments.
//
// Why: matmul_coop.glsl decodes a weight tile into shared memory and loads it
// back with coopMatLoad. On this GPU (AMD, subgroup size 32) a coopmat's
// elements are laid out per invocation exactly like the RDNA3 WMMA registers
// (lane l holds, for 16 x 16 tiles,
//   A: row l % 16, columns 0..15;   B: column l % 16, rows 0..15;
//   C: column l % 16, rows 2i + l / 16, i = 0..7;  lanes 16-31 repeat 0-15 for A / B),
// so each invocation can decode the weights of *its* row and write them into
// its B elements directly: no shared-memory round trip for the weights, and
// each weight is decoded once (dequant16: half a 32-weight sub-block per lane;
// a subgroup shuffle gives the lane l ^ 16 the other half). With M = tokens
// (A: activations, staged in shared memory as f16) and N = weight rows (B),
// a lane's accumulator elements are one weight row for 8 tokens.
// IQ3_S: gate+up 11.0 -> 7.8 ms, down 6.1 -> 5.1 ms per layer and 1024-token
// chunk vs matmul_coop.glsl (tools/bench_matmul). The design comes from a HIP
// prototype (experiments/hip/), where the WMMA layout is documented.
//
// The layout is implementation-defined: Matvec::init checks it once
// (coop_layout.comp) and falls back to matmul_coop.glsl if it differs. The
// pipeline must run with subgroup size 32.
//
// Each format provides
//   void dequant16(uint blk, uint sub, uint hf, out uint w[8])
// = weights k = 16*hf .. 16*hf + 15 of sub-block `sub` as 8 packed f16 pairs,
// with its codebook in quads[] (matvec_head.glsl, DIRECT).

#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_shuffle : require

#define SUBS_PER_BLOCK (BLOCK_ELEMS / 32)
#define BK 128                     // k per staging step (64 tokens x 128 as f16: 17 KB of the 32 KB)
#define XSTRIDE4 ((BK + 8) / 4)    // f16vec4 per staged token row (+8 halfs: fewer bank conflicts)

layout(constant_id = 0) const uint NSG = 8;  // subgroups of 32 invocations, 16 weight rows each
layout(constant_id = 1) const uint NTG = 4;  // token groups of 16 per tile (empty ones are skipped)
layout(local_size_x_id = 2) in;              // = 32 * NSG
const uint WG = 32 * NSG;
const uint BM = 16 * NSG;                    // weight rows per workgroup
const uint BN = 16 * NTG;                    // assignments per workgroup

layout(push_constant) uniform PushMM {
    uint K, N;
    uint T;           // (unused: MUL_MAT_ID only)
    uint x_offset, x_stride;  // floats: X row r starts at x_offset + r * x_stride
    uint y_offset, y_stride;
    uint expert_stride, n_used, x_per_assignment, up_offset;
    uint n_expert;    // groups = offs[n_expert + 1] followed by the assignment list
} pm;

layout(std430, binding = 5) readonly buffer Groups { uint groups[]; };

shared f16vec4 xsh[BN * XSTRIDE4];
shared uint xrow_sh[BN];  // X row of each assignment slot of the tile (~0u: empty)

#define MatA coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MatB coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define MatC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>

// B fragments of both 16-k halves of a sub-block from this lane's half (own)
// and the other lane's (oth): lanes 0-15 own k 0..15, lanes 16-31 own k 16..31.
void fragments(uint own[8], bool hi, out MatB b0, out MatB b1) {
    uint oth[8];
    [[unroll]] for (uint i = 0; i < 8; ++i) oth[i] = subgroupShuffleXor(own[i], 16);
    [[unroll]] for (uint i = 0; i < 8; ++i) {
        const f16vec2 lo = unpackFloat2x16(hi ? oth[i] : own[i]), up = unpackFloat2x16(hi ? own[i] : oth[i]);
        b0[2 * i] = lo.x;
        b0[2 * i + 1] = lo.y;
        b1[2 * i] = up.x;
        b1[2 * i + 1] = up.y;
    }
}

void main() {
    const uint tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    const uint l16 = lane % 16;
    const bool hi = lane >= 16;

    const uint e = gl_WorkGroupID.y, tile0 = gl_WorkGroupID.z * BN;
    const uint first = groups[e], n_group = groups[e + 1] - first;
    if (tile0 >= n_group) return;  // uniform: no assignments for this tile
    const uint n_items = min(BN, n_group - tile0);
    const uint n_tg = (n_items + 15) / 16;
    const uint list = pm.n_expert + 1 + first + tile0;

    for (uint i = tid; i < SHMEM_WORDS; i += WG) quads[i] = grid_quad(i);
    if (tid < BN) {
        if (tid < n_items) {
            const uint a = groups[list + tid];
            xrow_sh[tid] = pm.x_per_assignment != 0u ? a : a / pm.n_used;
        } else {
            xrow_sh[tid] = ~0u;
        }
    }

    // this lane's weight row (rows past N are clamped: computed, not stored)
    const uint row = gl_WorkGroupID.x * BM + sg * 16 + l16;
    const uint row_bytes = (pm.K / BLOCK_ELEMS) * BLOCK_BYTES;
    const uint w_row = e * pm.expert_stride + min(row, pm.N - 1) * row_bytes;

    MatC acc[NTG];
#ifdef GATE_UP
    MatC accu[NTG];
#endif
    [[unroll]] for (uint t = 0; t < NTG; ++t) {
        acc[t] = MatC(0.0);
#ifdef GATE_UP
        accu[t] = MatC(0.0);
#endif
    }

    for (uint k0 = 0; k0 < pm.K; k0 += BK) {
        barrier();  // previous activations consumed (and xrow_sh / quads written, first time)
        // the tile's activations of this step as f16 (empty token groups are not read)
        for (uint i = tid; i < n_tg * 16 * (BK / 4); i += WG) {
            const uint j = i / (BK / 4), q = i % (BK / 4);
            const uint xr = xrow_sh[j];
            const vec4 v = xr != ~0u ? x4[(pm.x_offset + xr * pm.x_stride + k0) / 4 + q] : vec4(0.0);
            xsh[j * XSTRIDE4 + q] = f16vec4(v);
        }
        barrier();
        [[unroll]] for (uint s = 0; s < BK / 32; ++s) {
            const uint k = k0 + s * 32;
            const uint blk = w_row + (k / BLOCK_ELEMS) * BLOCK_BYTES, sub = (k / 32) % SUBS_PER_BLOCK;
            uint w[8];
            MatB b0, b1;
            dequant16(blk, sub, hi ? 1u : 0u, w);
            fragments(w, hi, b0, b1);
#ifdef GATE_UP
            MatB u0, u1;
            dequant16(blk + pm.up_offset, sub, hi ? 1u : 0u, w);
            fragments(w, hi, u0, u1);
#endif
            [[unroll]] for (uint t = 0; t < NTG; ++t) {
                if (t >= n_tg) break;  // uniform
                MatA a0, a1;
                coopMatLoad(a0, xsh, t * 16 * XSTRIDE4 + s * 8, XSTRIDE4, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(a1, xsh, t * 16 * XSTRIDE4 + s * 8 + 4, XSTRIDE4, gl_CooperativeMatrixLayoutRowMajor);
                acc[t] = coopMatMulAdd(a0, b0, acc[t]);
                acc[t] = coopMatMulAdd(a1, b1, acc[t]);
#ifdef GATE_UP
                accu[t] = coopMatMulAdd(a0, u0, accu[t]);
                accu[t] = coopMatMulAdd(a1, u1, accu[t]);
#endif
            }
        }
    }

    // lane: weight row `row`, assignments t*16 + 2i + (lane / 16)
    if (row >= pm.N) return;
    [[unroll]] for (uint t = 0; t < NTG; ++t) {
        if (t >= n_tg) break;
        [[unroll]] for (uint i = 0; i < 8; ++i) {
            const uint m = t * 16 + 2 * i + (hi ? 1u : 0u);
            if (m >= n_items) continue;
            float v = acc[t][i];
#ifdef GATE_UP
            v = v / (1.0 + exp(-v)) * accu[t][i];
#endif
            y[pm.y_offset + groups[list + m] * pm.y_stride + row] = v;
        }
    }
}
