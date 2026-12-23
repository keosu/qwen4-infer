#if defined(MATMUL) && defined(DIRECT)
#include "matmul_direct.glsl"
#elif defined(MATMUL) && defined(COOPMAT)
#include "matmul_coop.glsl"
#elif defined(MATMUL)
#include "matmul_main.glsl"
#else
// Generic matvec driver.
//
// A workgroup has WG = 256 threads. With subs = K/32 sub-blocks per row (a
// power of two <= 256, checked on the host), thread t owns sub-block
// s = t % subs and a group of ROWS consecutive rows:
//     rows  base + (t / subs) * ROWS + k,   k = 0 .. ROWS-1
// It loads its 32 x values once (xs[]) and reuses them for all ROWS rows, so x
// traffic drops by ROWS and each thread has ROWS independent dot products in
// flight. A workgroup covers (256 / subs) * ROWS rows.
//
// NT > 1 (small batches, e.g. speculative verification): every weight
// sub-block is decoded once (dequant32) and multiplied with the x of NT tokens,
// so the weights are read once for all of them.
//
// Codebooks (if the type defines SHMEM_BASE / SHMEM_WORDS) are copied into
// shared memory once per workgroup; decoders read them through gridw().
//
// The `subs` partial sums of a row sit in consecutive threads and are reduced
// with a clustered subgroup add (subs <= 64) or a subgroup add plus a small
// shared-memory pass across subgroups (subs = 128 / 256).

#define SUBS_PER_BLOCK (BLOCK_ELEMS / 32)
#define WG 256

layout(constant_id = 0) const uint ROWS = 1;  // rows per thread
layout(constant_id = 1) const uint NT = 1;    // tokens per dispatch

shared float red_sh[ROWS * NT * (WG / 32)];

float cluster_sum(float v, uint subs) {
    switch (subs) {  // cluster sizes must be compile-time constants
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
    const uint t = gl_LocalInvocationID.x;
    const uint subs = pc.K / 32;
    const uint s = t % subs;
    const uint row0 = gl_WorkGroupID.x * (WG / subs) * ROWS + (t / subs) * ROWS;
    const uint row_bytes = (pc.K / BLOCK_ELEMS) * BLOCK_BYTES;

#ifdef MUL_MAT_ID
    const uint slot = gl_WorkGroupID.y;
    const uint w_base = pc.w_offset + ids[pc.ids_offset + slot] * pc.expert_stride;
    const uint x_base = pc.x_offset + (slot / pc.x_group) * pc.x_stride;
    const uint y_base = pc.y_offset + slot * pc.y_stride;
#else
    const uint w_base = pc.w_offset;
    const uint x_base = pc.x_offset;
    const uint y_base = pc.y_offset;
#endif

    const uint xb4 = (x_base + s * 32) >> 2;
    vec4 xt[NT][8];  // NT > 1: this thread's 32 x values of every token
    if (NT == 1) {
        [[unroll]] for (uint i = 0; i < 8; ++i) xs[i] = x4[xb4 + i];
    } else {
        [[unroll]] for (uint t = 0; t < NT; ++t)
            [[unroll]] for (uint i = 0; i < 8; ++i) xt[t][i] = x4[xb4 + t * (pc.x_tok >> 2) + i];
    }

    const uint blk_in_row = (s / SUBS_PER_BLOCK) * BLOCK_BYTES, sub = s % SUBS_PER_BLOCK;
    float v[ROWS][NT];
#ifdef GATE_UP
    // Fused MoE gate+up: the up matrices follow the gate matrices at
    // pc.up_offset bytes; output = silu(gate . x) * (up . x). (NT == 1 only.)
    float vu[ROWS];
#endif
    [[unroll]] for (uint k = 0; k < ROWS; ++k) {
        [[unroll]] for (uint t = 0; t < NT; ++t) v[k][t] = 0.0;
#ifdef GATE_UP
        vu[k] = 0.0;
#endif
        if (row0 + k < pc.N) {
            const uint blk = w_base + (row0 + k) * row_bytes + blk_in_row;
            if (NT == 1) {
                v[k][0] = dot32(blk, sub);
#ifdef GATE_UP
                vu[k] = dot32(blk + pc.up_offset, sub);
#endif
            } else {  // decode once, use for every token
                vec4 w[8];
                dequant32(blk, sub, w);
                [[unroll]] for (uint t = 0; t < NT; ++t) {
                    float d = 0.0;
                    [[unroll]] for (uint i = 0; i < 8; ++i) d += dot(w[i], xt[t][i]);
                    v[k][t] = d;
                }
            }
        }
    }

    if (subs > gl_SubgroupSize) {  // rows span several subgroups: one shared-memory pass for all sums
        [[unroll]] for (uint k = 0; k < ROWS; ++k)
            [[unroll]] for (uint t = 0; t < NT; ++t) {
                const float part = subgroupAdd(v[k][t]);
                if (subgroupElect()) red_sh[(k * NT + t) * (WG / 32) + gl_SubgroupID] = part;
            }
        barrier();
    }
    [[unroll]] for (uint k = 0; k < ROWS; ++k) {
        const uint row = row0 + k;
        [[unroll]] for (uint t = 0; t < NT; ++t) {
            float sum;
#ifdef GATE_UP
            float sum_u;
#endif
            if (subs <= gl_SubgroupSize) {
                sum = cluster_sum(v[k][t], subs);
#ifdef GATE_UP
                sum_u = cluster_sum(vu[k], subs);
#endif
            } else {  // (GATE_UP never takes this path)
                sum = 0.0;
                const uint per_row = subs / gl_SubgroupSize, first = (gl_SubgroupID / per_row) * per_row;
                for (uint i = 0; i < per_row; ++i) sum += red_sh[(k * NT + t) * (WG / 32) + first + i];
#ifdef GATE_UP
                sum_u = 0.0;
#endif
            }
            if (s == 0 && row < pc.N) {
#ifdef GATE_UP
                y[y_base + row] = sum / (1.0 + exp(-sum)) * sum_u;
#else
                y[y_base + t * pc.y_tok + row] = sum;
#endif
            }
        }
    }
}

#endif  // MATMUL
