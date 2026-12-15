// 6-bit (scale, min) pair j (0..7) of a Q4_K / Q5_K block; `q` is the byte
// offset of the 12-byte scales[] array (ggml get_scale_min_k4).
void scale_min_k4(uint j, uint q, out float sc, out float m) {
    if (j < 4) {
        sc = float(byte_of(q + j) & 63u);
        m = float(byte_of(q + j + 4) & 63u);
    } else {
        sc = float((byte_of(q + j + 4) & 0xFu) | ((byte_of(q + j - 4) >> 6) << 4));
        m = float((byte_of(q + j + 4) >> 4) | ((byte_of(q + j) >> 6) << 4));
    }
}
