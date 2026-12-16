// Batched matmul driver (prompt prefill): Y[t] = W X[t] for many tokens t.
//
// Classic tiled GEMM. A workgroup (256 threads = 16 x 16) computes a tile of
// BM = 16*TM weight rows x BN = 16*TN tokens. It walks K in steps of KC = 32:
//   1. the BM sub-blocks of 32 weights (2*BM with GATE_UP) are decoded
//      (dequant32), spread over all threads, into shared memory  Ws[k][row];
//   2. the 32 x values of the BN tokens are staged in  Xs[k][token];
//   3. thread (tr, tc) accumulates rows tr*TM .. +TM x tokens tc*TN .. +TN,
//      reading both from shared memory as vec4.
// Every weight is decoded once per token tile, every x value is read from
// memory once per row tile; no cross-lane reductions.
//
// -DMUL_MAT_ID (MoE, tokens grouped by expert): workgroup y = expert e, z =
// token tile; the tile's items are assignments list[offs[e] + ...] (assignment
// a = token * n_used + slot); x row = a (x_per_assignment) or a / n_used, y row = a.
// -DGATE_UP: the up matrices follow the gate matrices at up_offset bytes;
// output = silu(gate . x) * (up . x).
//
// Codebooks are read from the grid buffer directly (cached): shared memory
// (32 KB on this GPU) is reserved for the tiles.

#define SUBS_PER_BLOCK (BLOCK_ELEMS / 32)
#define WG 256
#define KC 32

layout(constant_id = 0) const uint TM = 4;  // rows per thread (multiple of 4)  BM = 16 * TM
layout(constant_id = 1) const uint TN = 4;  // tokens per thread (1, 2 or 4k)   BN = 16 * TN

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

shared vec4 Ws[KC * 4 * TM];   // [k][BM / 4]
#ifdef GATE_UP
shared vec4 Wu[KC * 4 * TM];
#endif
shared float Xs[KC * 16 * TN];  // [k][BN]
shared uint xrow_sh[16 * TN];   // x row of each token slot of the tile (~0u: empty)

void main() {
    const uint tid = gl_LocalInvocationID.x;
    const uint BM = 16 * TM, BN = 16 * TN;
    const uint tr = tid % 16, tc = tid / 16;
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
    const bool has_work = tc * TN < n_items;  // this thread has at least one real token

    vec4 acc[TM / 4][TN];
#ifdef GATE_UP
    vec4 accu[TM / 4][TN];
    const uint n_tasks = 2 * BM;
#else
    const uint n_tasks = BM;
#endif
    [[unroll]] for (uint i = 0; i < TM / 4; ++i)
        [[unroll]] for (uint j = 0; j < TN; ++j) {
            acc[i][j] = vec4(0.0);
#ifdef GATE_UP
            accu[i][j] = vec4(0.0);
#endif
        }

    for (uint k0 = 0; k0 < pm.K; k0 += KC) {
        barrier();  // previous tile consumed (and xrow_sh written, first time)
        // 1. decode: task = (matrix, row) -> one 32-weight sub-block
        const uint blk0 = (k0 / BLOCK_ELEMS) * BLOCK_BYTES, sub = (k0 / 32) % SUBS_PER_BLOCK;
        for (uint task = tid; task < n_tasks; task += WG) {
            const uint r = task % BM;
            const uint row = min(row_base + r, pm.N - 1);
            uint blk = w_base + row * row_bytes + blk0;
#ifdef GATE_UP
            if (task >= BM) blk += pm.up_offset;
#endif
            vec4 w[8];
            dequant32(blk, sub, w);
#ifdef GATE_UP
            if (task >= BM) {
                [[unroll]] for (uint q = 0; q < 8; ++q)
                    [[unroll]] for (uint c = 0; c < 4; ++c) Wu[(4 * q + c) * (BM / 4) + r / 4][r % 4] = w[q][c];
            } else
#endif
            {
                [[unroll]] for (uint q = 0; q < 8; ++q)
                    [[unroll]] for (uint c = 0; c < 4; ++c) Ws[(4 * q + c) * (BM / 4) + r / 4][r % 4] = w[q][c];
            }
        }
        // 2. stage x: BN tokens x 8 vec4 (token fastest: conflict-free stores)
        for (uint i = tid; i < BN * (KC / 4); i += WG) {
            const uint j = i % BN, q = i / BN;
            const uint xr = xrow_sh[j];
            const vec4 v = xr != ~0u ? x4[(pm.x_offset + xr * pm.x_stride + k0) / 4 + q] : vec4(0.0);
            [[unroll]] for (uint c = 0; c < 4; ++c) Xs[(4 * q + c) * BN + j] = v[c];
        }
        barrier();
        // 3. accumulate
        if (has_work) {
            [[unroll]] for (uint k = 0; k < KC; ++k) {
                vec4 wv[TM / 4];
#ifdef GATE_UP
                vec4 uv[TM / 4];
#endif
                [[unroll]] for (uint i = 0; i < TM / 4; ++i) {
                    wv[i] = Ws[k * (BM / 4) + tr * (TM / 4) + i];
#ifdef GATE_UP
                    uv[i] = Wu[k * (BM / 4) + tr * (TM / 4) + i];
#endif
                }
                [[unroll]] for (uint j = 0; j < TN; ++j) {
                    const float xv = Xs[k * BN + tc * TN + j];
                    [[unroll]] for (uint i = 0; i < TM / 4; ++i) {
                        acc[i][j] += wv[i] * xv;
#ifdef GATE_UP
                        accu[i][j] += uv[i] * xv;
#endif
                    }
                }
            }
        }
    }

    // write
    [[unroll]] for (uint j = 0; j < TN; ++j) {
        const uint slot = tc * TN + j;
        if (slot >= n_items) continue;
#ifdef MUL_MAT_ID
        const uint yrow = groups[pm.n_expert + 1 + first + tile0 + slot];
#else
        const uint yrow = tile0 + slot;
#endif
        [[unroll]] for (uint i = 0; i < TM; ++i) {
            const uint row = row_base + tr * TM + i;
            if (row >= pm.N) continue;
#ifdef GATE_UP
            const float g = acc[i / 4][j][i % 4];
            y[pm.y_offset + yrow * pm.y_stride + row] = g / (1.0 + exp(-g)) * accu[i / 4][j][i % 4];
#else
            y[pm.y_offset + yrow * pm.y_stride + row] = acc[i / 4][j][i % 4];
#endif
        }
    }
}
