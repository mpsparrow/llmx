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

// ---- mi50-qwen4: 512-wide K-quant rows on a 16-lane team (the fused step's down, kernels/int16.gpu down_pre) ----
// Q6_K: lane p laid out as q6k_head's lane p (block p / 8, half (p / 4) % 2, positions 8 (p % 4) .. + 8 of all four quarters),
// against one int8 twin column in shared memory (xq its 512 codes, xd its 16 block scales): the team's sum, in every lane of it.
__device__ __forceinline__ float q6_team_dot(const Q6Run& w, unsigned p, const signed char* xq, const float* xd) {
    const unsigned k = p >> 3, n = (p >> 2) & 1u, m = p & 3u, sel = 8 * (m >> 1);
    const unsigned s0 = w.sc.x >> sel, s1 = w.sc.y >> sel;
    const float sc[4] = {(float)(signed char)(s0 & 0xffu), (float)(signed char)((s0 >> 16) & 0xffu), (float)(signed char)(s1 & 0xffu), (float)(signed char)((s1 >> 16) & 0xffu)};
    float a = 0.0f;
#pragma unroll
    for (int qq = 0; qq < 4; ++qq) {
        const uint2 l = (qq & 1) ? w.hi : w.lo;
        const unsigned ls = 4 * (qq >> 1), hs = 2 * qq, xb = 8 * k + 4 * n + qq;
        const int v0 = (int)(((l.x >> ls) & 0x0F0F0F0Fu) | (((w.h.x >> hs) & 0x03030303u) << 4));
        const int v1 = (int)(((l.y >> ls) & 0x0F0F0F0Fu) | (((w.h.y >> hs) & 0x03030303u) << 4));
        const int2 x = *(const int2*)(xq + xb * 32 + 8 * m);
        const int is = dot4_i8(v0, x.x, dot4_i8(v1, x.y, 0)) - 32 * dot4_i8(0x01010101, x.x, dot4_i8(0x01010101, x.y, 0));
        a = fmaf(xd[xb], (float)is * sc[qq], a);
    }
    return wave_sum(a * __half2float(__ushort_as_half(w.d)), 8);
}
// Q5_K (176-byte blocks: d, dmin, 12 scale bytes, 32 bytes of fifth bits, 128 of nibbles; 16-byte aligned in an expert's rows):
// lane p = (block p / 8, sub-block group h = (p / 4) % 2 of sub-blocks 4h .. 4h + 3, positions 8 (p % 4) .. + 8 of each): its
// header, the nibble bytes of sub-blocks 4h, 4h + 1 and of 4h + 2, 4h + 3 at its positions, and the fifth bits at its positions.
struct Q5Run {
    uint4 hd;
    uint2 q0, q1, h;
};
__device__ __forceinline__ Q5Run q5_run(const unsigned char* b, unsigned p) {
    const unsigned hh = (p >> 2) & 1u, m = p & 3u;
    Q5Run r;
    r.hd = *(const uint4*)b;
    r.q0 = *(const uint2*)(b + 48 + 64 * hh + 8 * m);
    r.q1 = *(const uint2*)(b + 48 + 64 * hh + 32 + 8 * m);
    r.h = *(const uint2*)(b + 16 + 8 * m);
    return r;
}
__device__ __forceinline__ float q5_team_dot(const Q5Run& w, unsigned p, const signed char* xq, const float* xd) {
    const unsigned kb = p >> 3, hh = (p >> 2) & 1u, m = p & 3u;
    // A scale byte selected, not indexed: a register array indexed by a lane's value goes to scratch (as k45_scale_min).
    const auto byte = [&](unsigned i) { return ((i < 4 ? w.hd.y : i < 8 ? w.hd.z : w.hd.w) >> (8 * (i & 3))) & 0xffu; };
    const float d = __half2float(__ushort_as_half((unsigned short)(w.hd.x & 0xffff))), dmin = __half2float(__ushort_as_half((unsigned short)(w.hd.x >> 16)));
    float a = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const unsigned j = 4 * hh + e;
        unsigned sc, mn;
        if (j < 4) sc = byte(j) & 63, mn = byte(j + 4) & 63;
        else sc = (byte(j + 4) & 0xF) | ((byte(j - 4) >> 6) << 4), mn = (byte(j + 4) >> 4) | ((byte(j) >> 6) << 4);
        const uint2 q = e < 2 ? w.q0 : w.q1;
        const unsigned ns = 4 * (e & 1);
        const int v0 = (int)(((q.x >> ns) & 0x0F0F0F0Fu) | (((w.h.x >> j) & 0x01010101u) << 4));
        const int v1 = (int)(((q.y >> ns) & 0x0F0F0F0Fu) | (((w.h.y >> j) & 0x01010101u) << 4));
        const unsigned xb = 8 * kb + j;
        const int2 x = *(const int2*)(xq + xb * 32 + 8 * m);
        const int is = dot4_i8(v0, x.x, dot4_i8(v1, x.y, 0)), xs = dot4_i8(0x01010101, x.x, dot4_i8(0x01010101, x.y, 0));
        const float term = fmaf(d, (float)(is * (int)sc), -(dmin * (float)(xs * (int)mn)));
        a = fmaf(xd[xb], term, a);
    }
    return wave_sum(a, 8);
}
