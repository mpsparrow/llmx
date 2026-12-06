// mi50-qwen4: Q6_K rows at a 2048-value width (Qwen4-35B-A3B's LM head, 248320 rows, and the draft head's first rows) for 1 to
// 4 generated columns, on gfx906 (64-lane waves, the 8-bit dot). Included inside int16.gpu's namespace after k_rows, which
// supplies RowCall, row_of and store_sums; tools/mi50/headk.gpu includes it the same way for headbench.
//
// Why: k_rows' Q6_K lane (Q6KLane) loads its 32 bytes as sixteen 16-bit loads (a block is 210 bytes, 2-byte aligned), and every
// lane re-reads its twin values from cache for every row: the head runs at 290 GB/s at 4 columns, ~400 at one.
// Here lane l of a wave owns 8 positions of all four quarters of one half-block of every row (block l / 8, half (l / 4) % 2,
// positions 8 (l % 4) to + 8): 24 bytes of ql and qh as three 8-byte runs, read exactly once, and its twin values (four 8-value
// runs a column) stay in registers for the whole call. A wave takes R rows a step, all their loads issued before any product,
// and sums the R x C values by one transposed tree (store_sums). Every row's arithmetic is the same at every column count.
// tools/mi50/headbench: 248320 rows, 1 column 600 us (694 GB/s), 4 columns 776 us; in the model 1437 -> 712 us at 4 columns.
#pragma once

// Eight bytes at a 2-byte aligned p: V 0 as one 8-byte load (gfx9 runs unaligned loads), V 1 as three aligned dwords and byte_align.
template <int V>
__device__ __forceinline__ uint2 load8(const unsigned char* p) {
    if constexpr (V == 0) {
        return *(const uint2*)p;
    } else {
        const unsigned long long a = (unsigned long long)p;
        const unsigned* w = (const unsigned*)(a & ~3ull);
        const unsigned sh = (unsigned)a & 3u, w0 = w[0], w1 = w[1], w2 = w[2];
        return uint2{byte_align(w1, w0, sh), byte_align(w2, w1, sh)};
    }
}
struct Q6Run {
    uint2 lo, hi, h, sc;
    unsigned short d;
};
template <int V>
__device__ __forceinline__ Q6Run q6_run(const unsigned char* b, unsigned n, unsigned m) {
    Q6Run r;
    r.lo = load8<V>(b + 64 * n + 8 * m);
    r.hi = load8<V>(b + 64 * n + 32 + 8 * m);
    r.h = load8<V>(b + 128 + 32 * n + 8 * m);
    r.sc = load8<V>(b + 192 + 8 * n);
    r.d = *(const unsigned short*)(b + 208);
    return r;
}
template <int C, int R, int V>
__device__ void q6k_head(const RowCall& rc, const signed char* q, const float* dx, unsigned long long nin, int ncols, int add) {
    const unsigned long long blocks = nin / 32;   // the twin's column stride in 32-value blocks; a row is 2048 values
    const unsigned lane = threadIdx.x & 63u, k = lane >> 3, n = (lane >> 2) & 1u, m = lane & 3u;
    int xw[C][4][2], xo[C][4];
    float xd[C][4];
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
            const unsigned long long xb = (unsigned long long)(c < ncols ? c : 0) * blocks + 8 * k + 4 * n + qq;
            const int2 v = *(const int2*)(q + xb * 32 + 8 * m);
            xw[c][qq][0] = v.x, xw[c][qq][1] = v.y;
            xo[c][qq] = 32 * dot4_i8(0x01010101, v.x, dot4_i8(0x01010101, v.y, 0));
            xd[c][qq] = dx[xb];
        }
    const unsigned long long waves = (unsigned long long)gridDim.x * (kThreads / 64), wave = (unsigned long long)blockIdx.x * (kThreads / 64) + threadIdx.x / 64;
    const unsigned sel = 8 * (m >> 1);
    for (unsigned long long o = R * wave; o < rc.total; o += R * waves) {
        Row r[R];
        Q6Run w[R];
#pragma unroll
        for (int j = 0; j < R; ++j) {
            r[j] = row_of(rc, o + j < rc.total ? o + j : rc.total - 1, 8 * 210);
            w[j] = q6_run<V>(r[j].w + 210 * k, n, m);
        }
        float acc[R][C];
#pragma unroll
        for (int j = 0; j < R; ++j) {
            const float d = __half2float(__ushort_as_half(w[j].d));
            const unsigned s0 = w[j].sc.x >> sel, s1 = w[j].sc.y >> sel;
            // The sub-scales as floats: is * sc is exact in F32 (|is| < 2^15, |sc| <= 128), so the product has the integer product's bits.
            const float sc[4] = {(float)(signed char)(s0 & 0xffu), (float)(signed char)((s0 >> 16) & 0xffu), (float)(signed char)(s1 & 0xffu), (float)(signed char)((s1 >> 16) & 0xffu)};
            int v[4][2];
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
                const uint2 l = (qq & 1) ? w[j].hi : w[j].lo;
                const unsigned ls = 4 * (qq >> 1), hs = 2 * qq;
                v[qq][0] = (int)(((l.x >> ls) & 0x0F0F0F0Fu) | (((w[j].h.x >> hs) & 0x03030303u) << 4));
                v[qq][1] = (int)(((l.y >> ls) & 0x0F0F0F0Fu) | (((w[j].h.y >> hs) & 0x03030303u) << 4));
            }
#pragma unroll
            for (int c = 0; c < C; ++c) {
                float a = 0.0f;
#pragma unroll
                for (int qq = 0; qq < 4; ++qq) {
                    const int is = dot4_i8(v[qq][0], xw[c][qq][0], dot4_i8(v[qq][1], xw[c][qq][1], 0)) - xo[c][qq];
                    a = fmaf(xd[c][qq], (float)is * sc[qq], a);
                }
                acc[j][c] = a * d;
            }
        }
        store_sums<R, C>(acc, r, (int)lane, o, rc.total, ncols, add);
    }
}
