// Batched matmul driver (prompt prefill): Y[t] = W X[t] for many tokens t.
//
// Same thread layout as the matvec (256 threads; thread = sub-block s of ROWS
// rows), but each thread decodes its ROWS weight sub-blocks ONCE into registers
// (dequant32) and then streams every token of the chunk through them, TT tokens
// at a time. The weights are therefore read once per chunk, not once per token.
//
// -DMUL_MAT_ID (MoE, tokens grouped by expert): workgroup y = expert e; it
// processes the assignments list[offs[e] .. offs[e+1]) (assignment a = token *
// n_used + slot); x row = a (x_per_assignment) or a / n_used, y row = a.
// -DGATE_UP: the up matrices follow the gate matrices at up_offset bytes;
// output = silu(gate . x) * (up . x).

#define SUBS_PER_BLOCK (BLOCK_ELEMS / 32)
#define WG 256

layout(constant_id = 0) const uint ROWS = 1;  // rows per thread
layout(constant_id = 1) const uint TT = 8;    // tokens per tile

layout(push_constant) uniform PushMM {
    uint K, N;
    uint T;           // tokens (plain) - ignored with MUL_MAT_ID
    uint x_offset, x_stride;  // floats: X row t starts at x_offset + t * x_stride
    uint y_offset, y_stride;
    uint expert_stride, n_used, x_per_assignment, up_offset;
    uint n_expert;    // MUL_MAT_ID: groups = offs[n_expert + 1] followed by the assignment list
} pm;

#ifdef MUL_MAT_ID
layout(std430, binding = 5) readonly buffer Groups { uint groups[]; };  // offs[n_expert + 1] | list[...]
#endif

shared float red_mm[ROWS * TT * (WG / 32)];

float cluster_sum_mm(float v, uint subs) {
    switch (subs) {
        case 1: return v;
        case 2: return subgroupClusteredAdd(v, 2);
        case 4: return subgroupClusteredAdd(v, 4);
        case 8: return subgroupClusteredAdd(v, 8);
        case 16: return subgroupClusteredAdd(v, 16);
        case 32: return subgroupClusteredAdd(v, 32);
        default: return subgroupAdd(v);
    }
}

void main() {
#ifdef SHMEM_WORDS
    for (uint i = gl_LocalInvocationID.x; i < SHMEM_WORDS; i += WG) sgrid[i] = grid[SHMEM_BASE + i];
    barrier();
#endif
    const uint t_id = gl_LocalInvocationID.x;
    const uint subs = pm.K / 32;
    const uint s = t_id % subs;
    const uint row0 = gl_WorkGroupID.x * (WG / subs) * ROWS + (t_id / subs) * ROWS;
    const uint row_bytes = (pm.K / BLOCK_ELEMS) * BLOCK_BYTES;
    const uint blk_in_row = (s / SUBS_PER_BLOCK) * BLOCK_BYTES, sub = s % SUBS_PER_BLOCK;

#ifdef MUL_MAT_ID
    const uint e = gl_WorkGroupID.y;
    const uint first = groups[e], n_items = groups[e + 1] - first;
    if (n_items == 0) return;  // uniform: nothing routed to this expert
    const uint w_base = e * pm.expert_stride;
#else
    const uint n_items = pm.T;
    const uint w_base = 0;
#endif

    // decode this thread's weights once
    vec4 w[ROWS][8];
#ifdef GATE_UP
    vec4 wu[ROWS][8];
#endif
    [[unroll]] for (uint r = 0; r < ROWS; ++r) {
        const uint row = min(row0 + r, pm.N - 1);
        const uint blk = w_base + row * row_bytes + blk_in_row;
        vec4 tmp[8];
        dequant32(blk, sub, tmp);
        [[unroll]] for (uint i = 0; i < 8; ++i) w[r][i] = tmp[i];
#ifdef GATE_UP
        dequant32(blk + pm.up_offset, sub, tmp);
        [[unroll]] for (uint i = 0; i < 8; ++i) wu[r][i] = tmp[i];
#endif
    }

    for (uint t0 = 0; t0 < n_items; t0 += TT) {
        float acc[ROWS][TT];
#ifdef GATE_UP
        float accu[ROWS][TT];
#endif
        [[unroll]] for (uint tt = 0; tt < TT; ++tt) {
            [[unroll]] for (uint r = 0; r < ROWS; ++r) {
                acc[r][tt] = 0.0;
#ifdef GATE_UP
                accu[r][tt] = 0.0;
#endif
            }
            if (t0 + tt >= n_items) continue;
#ifdef MUL_MAT_ID
            const uint a = groups[pm.n_expert + 1 + first + t0 + tt];
            const uint xrow = pm.x_per_assignment != 0u ? a : a / pm.n_used;
#else
            const uint xrow = t0 + tt;
#endif
            const uint xb4 = (pm.x_offset + xrow * pm.x_stride + s * 32) >> 2;
            [[unroll]] for (uint i = 0; i < 8; ++i) xs[i] = x4[xb4 + i];
            [[unroll]] for (uint r = 0; r < ROWS; ++r) {
                float d = 0.0;
                [[unroll]] for (uint i = 0; i < 8; ++i) d += dot(w[r][i], xs[i]);
                acc[r][tt] = d;
#ifdef GATE_UP
                float du = 0.0;
                [[unroll]] for (uint i = 0; i < 8; ++i) du += dot(wu[r][i], xs[i]);
                accu[r][tt] = du;
#endif
            }
        }

        [[unroll]] for (uint tt = 0; tt < TT; ++tt) {
            [[unroll]] for (uint r = 0; r < ROWS; ++r) {
                float sum;
#ifdef GATE_UP
                float sum_u;
#endif
                if (subs <= gl_SubgroupSize) {
                    sum = cluster_sum_mm(acc[r][tt], subs);
#ifdef GATE_UP
                    sum_u = cluster_sum_mm(accu[r][tt], subs);
#endif
                } else {  // a row spans several subgroups (never with GATE_UP: K <= 2048 there)
                    const float part = subgroupAdd(acc[r][tt]);
                    const uint slot = (r * TT + tt) * (WG / 32);
                    if (subgroupElect()) red_mm[slot + gl_SubgroupID] = part;
                    barrier();
                    const uint per_row = subs / gl_SubgroupSize, fsg = (gl_SubgroupID / per_row) * per_row;
                    sum = 0.0;
                    for (uint i = 0; i < per_row; ++i) sum += red_mm[slot + fsg + i];
                    barrier();
#ifdef GATE_UP
                    sum_u = 0.0;
#endif
                }
                const uint row = row0 + r;
                if (s == 0 && row < pm.N && t0 + tt < n_items) {
#ifdef MUL_MAT_ID
                    const uint yrow = groups[pm.n_expert + 1 + first + t0 + tt];
#else
                    const uint yrow = t0 + tt;
#endif
#ifdef GATE_UP
                    y[pm.y_offset + yrow * pm.y_stride + row] = sum / (1.0 + exp(-sum)) * sum_u;
#else
                    y[pm.y_offset + yrow * pm.y_stride + row] = sum;
#endif
                }
            }
        }
    }
}
