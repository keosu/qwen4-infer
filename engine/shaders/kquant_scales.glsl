// 6-bit (scale, min) pair j (0..7) of a Q4_K / Q5_K block; `q` is the byte
// offset of the 12-byte scales[] array (ggml get_scale_min_k4).
void scale_min_k4(uint j, uint q, out float sc, out float m) {
    if (j < 4) {
        sc = float(u8(q + j) & 63u);
        m = float(u8(q + j + 4) & 63u);
    } else {
        sc = float((u8(q + j + 4) & 0xFu) | ((u8(q + j - 4) >> 6) << 4));
        m = float((u8(q + j + 4) >> 4) | ((u8(q + j) >> 6) << 4));
    }
}
