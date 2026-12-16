// NEOX-style RoPE of element d of a head held in shared `rope_buf[]` at position
// `pos`: rotates pairs (i, i + n_rot/2) of the first n_rot dims; the rest pass
// through. (Qwen4's IMRoPE with text positions [p,p,p,0] reduces to this.)
float rope_at(uint d, float pos, uint n_rot, float base) {
    const uint half_rot = n_rot / 2;
    if (d >= n_rot) return rope_buf[d];
    const uint i = d % half_rot;
    const float ang = pos * exp2(-2.0 * float(i) / float(n_rot) * log2(base));
    const float c = cos(ang), s = sin(ang);
    return d < half_rot ? rope_buf[d] * c - rope_buf[d + half_rot] * s
                        : rope_buf[d - half_rot] * s + rope_buf[d] * c;
}
