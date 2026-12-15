// Generic matvec driver. A workgroup (one subgroup) computes NUM_ROWS rows.
// Work items are 32-element sub-blocks: item i -> (row r, sub-block s); the
// threads stride over all NUM_ROWS * K/32 items, then each row's partial sums
// are reduced with subgroupAdd.

#define SUBS_PER_BLOCK (BLOCK_ELEMS / 32)

void main() {
    const uint row0 = gl_WorkGroupID.x * NUM_ROWS;
    const uint subs_per_row = pc.K / 32;
    const uint row_bytes = (pc.K / BLOCK_ELEMS) * BLOCK_BYTES;

    float acc[NUM_ROWS];
    [[unroll]] for (uint r = 0; r < NUM_ROWS; ++r) acc[r] = 0.0;

    for (uint i = gl_LocalInvocationID.x; i < NUM_ROWS * subs_per_row; i += gl_WorkGroupSize.x) {
        const uint r = i / subs_per_row;
        const uint s = i % subs_per_row;
        const uint row = row0 + r;
        if (row >= pc.N) continue;
        const uint blk = pc.w_offset + row * row_bytes + (s / SUBS_PER_BLOCK) * BLOCK_BYTES;
        acc[r] += dot32(blk, s % SUBS_PER_BLOCK, pc.x_offset + s * 32);
    }

    [[unroll]] for (uint r = 0; r < NUM_ROWS; ++r) {
        const float sum = subgroupAdd(acc[r]);
        if (gl_LocalInvocationID.x == 0 && row0 + r < pc.N) y[pc.y_offset + row0 + r] = sum;
    }
}
