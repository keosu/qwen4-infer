// Batched matmul driver on cooperative matrices (WMMA): Y[t] = W X[t].
//
// Same contract as matmul_main.glsl (push constants, MUL_MAT_ID grouping,
// GATE_UP), but the multiply-adds run on the GPU's matrix units:
//   C (rows x tokens) += A (rows x k, weights) * B (k x tokens, activations)
// in 16 x 16 x 16 f16 blocks with f32 accumulation.
//
// Workgroup = 4 subgroups arranged SG_M (along rows) x 4/SG_M (along tokens);
// each subgroup owns TMT x TNT accumulator blocks, so a workgroup computes
//   BM = 16 * TMT * SG_M rows  x  BN = 16 * TNT * (4 / SG_M) tokens.
// K is walked in steps of BK = 64:
//   1. the BM x BK weights (twice with GATE_UP) are decoded by dequant32, one
//      32-weight sub-block per task, spread over all threads, into shared
//      memory as f16, row-major  (A);
//   2. the BN tokens' 64 x values are converted to f16 into shared memory,
//      token-major (B, column-major);
//   3. every subgroup loads its A / B blocks and multiply-adds.
// The accumulators go through a small shared staging block per subgroup to
// be written row by row (bounds, scattered MoE rows, silu(gate) * up).

#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require

#define SUBS_PER_BLOCK (BLOCK_ELEMS / 32)
#define WG 256
#define BK 64
#define STRIDE4 ((BK + 8) / 4)   // f16vec4 per shared row (+8 halfs of padding)

layout(constant_id = 0) const uint SG_M = 2;  // subgroups along rows (1, 2 or 4)
layout(constant_id = 1) const uint TMT = 4;   // 16-row blocks per subgroup
layout(constant_id = 2) const uint TNT = 2;   // 16-token blocks per subgroup

layout(push_constant) uniform PushMM {
    uint K, N;
    uint T;           // tokens (plain); MUL_MAT_ID: unused
    uint x_offset, x_stride;  // floats: X row t starts at x_offset + t * x_stride
    uint y_offset, y_stride;
    uint expert_stride, n_used, x_per_assignment, up_offset;
    uint n_expert;    // MUL_MAT_ID: groups = offs[n_expert + 1] followed by the assignment list
} pm;

#ifdef MUL_MAT_ID
layout(std430, binding = 5) readonly buffer Groups { uint groups[]; };  // offs[n_expert + 1] | list[...]
#endif

const uint SG_N = 4 / SG_M;
const uint BM = 16 * TMT * SG_M;
const uint BN = 16 * TNT * SG_N;

shared f16vec4 Ash[BM * STRIDE4];
#ifdef GATE_UP
shared f16vec4 Ush[BM * STRIDE4];
#endif
shared f16vec4 Bsh[BN * STRIDE4];
shared float stage[4 * 256];  // one 16 x 16 block per subgroup
shared uint xrow_sh[BN];      // x row of each token slot of the tile (~0u: empty)

#define MatA coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MatB coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define MatC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>

void main() {
    const uint tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    const uint sg_m = sg % SG_M, sg_n = sg / SG_M;
    const uint row_base = gl_WorkGroupID.x * BM;
    const uint row_bytes = (pm.K / BLOCK_ELEMS) * BLOCK_BYTES;

#ifdef MUL_MAT_ID
    const uint e = gl_WorkGroupID.y;
    const uint tile0 = gl_WorkGroupID.z * BN;
    const uint first = groups[e], n_group = groups[e + 1] - first;
    if (tile0 >= n_group) return;  // uniform: no items for this tile
    const uint n_items = min(BN, n_group - tile0);
    const uint w_base = e * pm.expert_stride;
    if (tid < BN) {
        if (tid < n_items) {
            const uint a = groups[pm.n_expert + 1 + first + tile0 + tid];
            xrow_sh[tid] = pm.x_per_assignment != 0u ? a : a / pm.n_used;
        } else {
            xrow_sh[tid] = ~0u;
        }
    }
#else
    const uint tile0 = gl_WorkGroupID.y * BN;
    const uint n_items = min(BN, pm.T - tile0);
    const uint w_base = 0;
    if (tid < BN) xrow_sh[tid] = tid < n_items ? tile0 + tid : ~0u;
#endif

    MatC acc[TMT * TNT];
#ifdef GATE_UP
    MatC accu[TMT * TNT];
    const uint n_tasks = 2 * BM * (BK / 32);
#else
    const uint n_tasks = BM * (BK / 32);
#endif
    [[unroll]] for (uint i = 0; i < TMT * TNT; ++i) {
        acc[i] = MatC(0.0);
#ifdef GATE_UP
        accu[i] = MatC(0.0);
#endif
    }

    for (uint k0 = 0; k0 < pm.K; k0 += BK) {
        barrier();  // previous tile consumed (and xrow_sh written, first time)
        // 1. weights: task = (matrix, sub-block, row)
        for (uint task = tid; task < n_tasks; task += WG) {
            const uint r = task % BM, sl = (task / BM) % (BK / 32);
            const uint row = min(row_base + r, pm.N - 1);
            const uint k = k0 + sl * 32;
            uint blk = w_base + row * row_bytes + (k / BLOCK_ELEMS) * BLOCK_BYTES;
#ifdef GATE_UP
            const bool is_up = task >= BM * (BK / 32);
            if (is_up) blk += pm.up_offset;
#endif
            vec4 w[8];
            dequant32(blk, (k / 32) % SUBS_PER_BLOCK, w);
            const uint dst = r * STRIDE4 + sl * 8;
#ifdef GATE_UP
            if (is_up) {
                [[unroll]] for (uint q = 0; q < 8; ++q) Ush[dst + q] = f16vec4(w[q]);
            } else
#endif
            {
                [[unroll]] for (uint q = 0; q < 8; ++q) Ash[dst + q] = f16vec4(w[q]);
            }
        }
        // 2. activations: BN tokens x 16 vec4
        for (uint i = tid; i < BN * (BK / 4); i += WG) {
            const uint j = i / (BK / 4), q = i % (BK / 4);
            const uint xr = xrow_sh[j];
            const vec4 v = xr != ~0u ? x4[(pm.x_offset + xr * pm.x_stride + k0) / 4 + q] : vec4(0.0);
            Bsh[j * STRIDE4 + q] = f16vec4(v);
        }
        barrier();
        // 3. multiply-add
        [[unroll]] for (uint kk = 0; kk < BK; kk += 16) {
            MatB b[TNT];
            [[unroll]] for (uint j = 0; j < TNT; ++j)
                coopMatLoad(b[j], Bsh, ((sg_n * TNT + j) * 16) * STRIDE4 + kk / 4, STRIDE4,
                            gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint i = 0; i < TMT; ++i) {
                MatA a;
                coopMatLoad(a, Ash, ((sg_m * TMT + i) * 16) * STRIDE4 + kk / 4, STRIDE4,
                            gl_CooperativeMatrixLayoutRowMajor);
                [[unroll]] for (uint j = 0; j < TNT; ++j) acc[i * TNT + j] = coopMatMulAdd(a, b[j], acc[i * TNT + j]);
#ifdef GATE_UP
                coopMatLoad(a, Ush, ((sg_m * TMT + i) * 16) * STRIDE4 + kk / 4, STRIDE4,
                            gl_CooperativeMatrixLayoutRowMajor);
                [[unroll]] for (uint j = 0; j < TNT; ++j) accu[i * TNT + j] = coopMatMulAdd(a, b[j], accu[i * TNT + j]);
#endif
            }
        }
    }

    // write: each block through the subgroup's staging area (column-major:
    // element (r, c) at c * 16 + r, so consecutive lanes write consecutive rows)
    const uint sbase = sg * 256;
    [[unroll]] for (uint i = 0; i < TMT; ++i) {
        [[unroll]] for (uint j = 0; j < TNT; ++j) {
            const uint r0 = row_base + (sg_m * TMT + i) * 16, c0 = (sg_n * TNT + j) * 16;
            coopMatStore(acc[i * TNT + j], stage, sbase, 16, gl_CooperativeMatrixLayoutColumnMajor);
            subgroupBarrier();
            float v[256 / 32];  // up to 8 values per lane (wave32); wave64 uses 4
            const uint per_lane = 256 / gl_SubgroupSize;
            for (uint u = 0; u < per_lane; ++u) v[u] = stage[sbase + lane + u * gl_SubgroupSize];
#ifdef GATE_UP
            subgroupBarrier();
            coopMatStore(accu[i * TNT + j], stage, sbase, 16, gl_CooperativeMatrixLayoutColumnMajor);
            subgroupBarrier();
            for (uint u = 0; u < per_lane; ++u) {
                const float g = v[u];
                v[u] = g / (1.0 + exp(-g)) * stage[sbase + lane + u * gl_SubgroupSize];
            }
#endif
            for (uint u = 0; u < per_lane; ++u) {
                const uint idx = lane + u * gl_SubgroupSize, r = idx % 16, c = idx / 16;
                const uint row = r0 + r, slot = c0 + c;
                if (row >= pm.N || slot >= n_items) continue;
#ifdef MUL_MAT_ID
                const uint yrow = groups[pm.n_expert + 1 + first + tile0 + slot];
#else
                const uint yrow = tile0 + slot;
#endif
                y[pm.y_offset + yrow * pm.y_stride + row] = v[u];
            }
            subgroupBarrier();  // staging reused by the next block
        }
    }
}
