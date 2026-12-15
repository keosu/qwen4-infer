// Generic matvec driver. A workgroup (one subgroup) computes NUM_ROWS rows.
// Work items are 32-element sub-blocks: item i -> (row r, sub-block s); the
// threads stride over all NUM_ROWS * K/32 items (consecutive threads take
// consecutive sub-blocks of a row, so weight reads are contiguous), then each
// row's partial sums are reduced with subgroupAdd.

#define SUBS_PER_BLOCK (BLOCK_ELEMS / 32)

void main() {
    const uint row0 = gl_WorkGroupID.x * NUM_ROWS;
    const uint subs_per_row = pc.K / 32;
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

    float acc[NUM_ROWS];
    [[unroll]] for (uint r = 0; r < NUM_ROWS; ++r) acc[r] = 0.0;

    for (uint i = gl_LocalInvocationID.x; i < NUM_ROWS * subs_per_row; i += gl_WorkGroupSize.x) {
        const uint r = i / subs_per_row;
        const uint s = i % subs_per_row;
        const uint row = row0 + r;
        if (row >= pc.N) continue;
        const uint blk = w_base + row * row_bytes + (s / SUBS_PER_BLOCK) * BLOCK_BYTES;
        acc[r] += dot32(blk, s % SUBS_PER_BLOCK, (x_base + s * 32) >> 2);
    }

    [[unroll]] for (uint r = 0; r < NUM_ROWS; ++r) {
        const float sum = subgroupAdd(acc[r]);
        if (gl_LocalInvocationID.x == 0 && row0 + r < pc.N) y[y_base + row0 + r] = sum;
    }
}
