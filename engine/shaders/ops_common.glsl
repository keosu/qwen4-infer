// Shared helpers for the non-matvec kernels. Pipelines run with a required
// subgroup size of 64; workgroups are 64..256 threads (1..4 subgroups).
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_EXT_control_flow_attributes : require

shared float wg_red_[16];

// Sum of `v` over the whole workgroup (every thread gets the result).
float wg_sum(float v) {
    const float s = subgroupAdd(v);
    if (subgroupElect()) wg_red_[gl_SubgroupID] = s;
    barrier();
    float t = 0.0;
    for (uint i = 0; i < gl_NumSubgroups; ++i) t += wg_red_[i];
    barrier();
    return t;
}

float wg_max(float v) {
    const float s = subgroupMax(v);
    if (subgroupElect()) wg_red_[gl_SubgroupID] = s;
    barrier();
    float t = -3.402823e38;
    for (uint i = 0; i < gl_NumSubgroups; ++i) t = max(t, wg_red_[i]);
    barrier();
    return t;
}

float sigmoid(float x) { return 1.0 / (1.0 + exp(-x)); }
float silu(float x) { return x / (1.0 + exp(-x)); }
float softplus(float x) { return log(1.0 + exp(-abs(x))) + max(x, 0.0); }
