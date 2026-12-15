// Layout of the IQ codebook buffer, shared by C++ (engine/src/model/quant.cpp)
// and GLSL (matvec_head.glsl). Offsets/sizes are in 32-bit words. 64-bit grid
// entries take two words (low 4 bytes first).
#ifndef IQ_GRID_LAYOUT_H
#define IQ_GRID_LAYOUT_H

#define GRID_KSIGNS 0         // 128 entries, one word each (7-bit sign index -> 8 sign bits)
#define GRID_IQ2XXS 128       // 256 x u64
#define GRID_IQ2XS 640        // 512 x u64
#define GRID_IQ2S 1664        // 1024 x u64
#define GRID_IQ3XXS 3712      // 256 x u32
#define GRID_IQ3S 3968        // 512 x u32
#define GRID_KVALUES_IQ4NL 4480  // 16 entries, one (signed) word each
#define GRID_IQ1S 4496        // 2048 x u64 (int8 values)
#define GRID_IQ4NL_PAIRS 8592 // 256 entries: byte b -> packHalf2x16(kvalues[b & 15], kvalues[b >> 4])
#define GRID_WORDS 8848

#endif
