// Generic matvec driver.
//
// A workgroup has WG = 256 threads; every thread computes exactly one 32-element
// sub-block: thread t -> row r = t / subs, sub-block s = t % subs, where
// subs = K/32 (a power of two <= 256, checked on the host), so a workgroup
// covers 256/subs consecutive rows.
//
// Codebooks (if the type defines SHMEM_BASE / SHMEM_WORDS) are copied into
// shared memory once per workgroup; decoders read them through gridw().
//
// The `subs` partial sums of a row sit in consecutive threads and are reduced
// with a clustered subgroup add (subs <= 64) or a subgroup add plus a small
// shared-memory pass across subgroups (subs = 128 / 256).

#define SUBS_PER_BLOCK (BLOCK_ELEMS / 32)
#define WG 256

shared float red_sh[WG / 32];

void main() {
#ifdef SHMEM_WORDS
    for (uint i = gl_LocalInvocationID.x; i < SHMEM_WORDS; i += WG) sgrid[i] = grid[SHMEM_BASE + i];
    barrier();
#endif
    const uint t = gl_LocalInvocationID.x;
    const uint subs = pc.K / 32;
    const uint rows_per_wg = WG / subs;
    const uint row = gl_WorkGroupID.x * rows_per_wg + t / subs;
    const uint s = t % subs;
    const uint row_bytes = (pc.K / BLOCK_ELEMS) * BLOCK_BYTES;

#ifdef MUL_MAT_ID
    const uint slot = gl_WorkGroupID.y;
    const uint w_base = pc.w_offset + ids[pc.ids_offset + slot] * pc.expert_stride;
    const uint x_base = pc.x_offset + slot * pc.x_stride;
    const uint y_base = pc.y_offset + slot * pc.y_stride;
#else
    const uint w_base = pc.w_offset;
    const uint x_base = pc.x_offset;
    const uint y_base = pc.y_offset;
#endif

    float v = 0.0;
#ifdef GATE_UP
    // Fused MoE gate+up: the up matrix follows the gate matrix at pc.up_offset
    // bytes; both use the same x. Output = silu(gate . x) * (up . x).
    float vu = 0.0;
#endif
    if (row < pc.N) {
        const uint blk = w_base + row * row_bytes + (s / SUBS_PER_BLOCK) * BLOCK_BYTES;
        v = dot32(blk, s % SUBS_PER_BLOCK, (x_base + s * 32) >> 2);
#ifdef GATE_UP
        vu = dot32(blk + pc.up_offset, s % SUBS_PER_BLOCK, (x_base + s * 32) >> 2);
#endif
    }

    if (subs <= gl_SubgroupSize) {
        switch (subs) {  // cluster sizes must be compile-time constants
            case 1: break;
            case 2: v = subgroupClusteredAdd(v, 2); break;
            case 4: v = subgroupClusteredAdd(v, 4); break;
            case 8: v = subgroupClusteredAdd(v, 8); break;
            case 16: v = subgroupClusteredAdd(v, 16); break;
            case 32: v = subgroupClusteredAdd(v, 32); break;
            default: v = subgroupAdd(v); break;
        }
#ifdef GATE_UP
        switch (subs) {
            case 1: break;
            case 2: vu = subgroupClusteredAdd(vu, 2); break;
            case 4: vu = subgroupClusteredAdd(vu, 4); break;
            case 8: vu = subgroupClusteredAdd(vu, 8); break;
            case 16: vu = subgroupClusteredAdd(vu, 16); break;
            case 32: vu = subgroupClusteredAdd(vu, 32); break;
            default: vu = subgroupAdd(vu); break;
        }
        if (s == 0 && row < pc.N) y[y_base + row] = v / (1.0 + exp(-v)) * vu;
#else
        if (s == 0 && row < pc.N) y[y_base + row] = v;
#endif
    } else {
        v = subgroupAdd(v);
        if (subgroupElect()) red_sh[gl_SubgroupID] = v;
        barrier();
        if (s == 0 && row < pc.N) {
            const uint per_row = subs / gl_SubgroupSize, first = gl_SubgroupID;
            float sum = 0.0;
            for (uint k = 0; k < per_row; ++k) sum += red_sh[first + k];
            y[y_base + row] = sum;
        }
    }
}
