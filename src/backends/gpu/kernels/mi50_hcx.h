// mi50-qwen4 (kernels/mi50_hcx.h): the hyper-connection entry (an optional pending inject, then the mix) for Qwen4-35B-A3B's shape, 4 streams x 2048,
// low rank 256, on gfx906 (64-lane waves), for up to C generated rows a launch (a decode row, or an MTP verify window's rows).
// Same argument and results as int16.gpu's llmx_hc_entry (sums in another order); every row's arithmetic is the one-row build's, so a
// row has the same bits whatever the launch holds (drafting on and off give the same text).
//
// Why a new kernel: llmx_hc_entry loads each lane's two Q8_0 blocks (68 bytes) as 17 dword loads at a 68-byte lane stride, so
// every load instruction touches ~17 cache lines for 64 useful bytes, and its 64 blocks leave 4 of the MI50's 60 CUs with two:
// 24.6 us a call at one row (181 GB/s of its 4.46 MB of weights), 47 us at three. Here every weight byte is read once by a fully
// coalesced dword load (lane l reads dword l + 64 j of a contiguous run), all of a wave's loads are issued before the first is used,
// the bytes go through LDS where a lane reads its 68-byte pair, and each staged pair serves every row. Work is cut in equal units
// over every wave of a resident grid:
//   phase 1: 2048 down units (a row's 1024-value K group, 1088 bytes): the inject (one row with a pending block), y = x' * norm_w
//            and its 8-bit twin for the block's K groups, each unit's dot for every row; a K group's first block also its sums of
//            squares, the next part's inject partials and x' (scratch). The up rows of phase 2 start loading as the grid arrives.
//   phase 2: every block makes each row's low = silu(scale * sum_h rr_h * down_h) and its twin; 512 up units (16 rows of one stream
//            and 32-value chunk, 4352 bytes) over the grid; a chunk's last unit to finish (a counter a chunk) mixes it for every row
//            and writes out and its twin. No second grid barrier.
// Included inside a namespace by int16.gpu (mi50_hcx, after rows.h) and by tools/mi50/hcx.gpu (hcbench), each defining the kernels
// (llmx_hcx_entry, llmx_hcx_entry4) around hcx<>; the same text in both, so the harness times the engine's code.
#pragma once
// HCX_STAMPS (harness only): thread 0 of each block writes s_memrealtime (the device's wall clock, one for the whole device) at the phase
// ends into the scratch 1 MB past part, 8 stamps a block (hcbench stamps).
#ifdef HCX_STAMPS
#define HCX_STAMP(i) do { if (threadIdx.x == 0) ((unsigned long long*)(a.part + 262144))[blockIdx.x * 8 + (i)] = __builtin_amdgcn_s_memrealtime(); } while (0)
#else
#define HCX_STAMP(i) do {} while (0)
#endif
constexpr int kT = 256;                                   // threads a block, 4 waves
constexpr unsigned kH = 4, kE = 2048, kR = kH * kE, kL = 256;
constexpr unsigned kKG = 1024, kNG = kR / kKG;            // K groups of the down product: 8
constexpr unsigned kDUnits = kNG * kL;                    // 2048 down units
constexpr unsigned kDSegW = kKG / 32 * 34 / 4;           // a down unit's dwords: 272
constexpr unsigned kDRowB = kR / 32 * 34;                 // a down row's bytes: 8704
constexpr unsigned kURowW = kL / 32 * 34 / 4;            // an up row's dwords: 68
constexpr unsigned kUChunk = 32, kNChunk = kE / kUChunk;  // 64 mix chunks of 32 values
constexpr unsigned kURows = 16, kUUnits = kH * kE / kURows;   // 512 up units of 16 rows
constexpr unsigned kUUnitW = kURows * kURowW;             // an up unit's dwords: 1088 = 17 a lane
constexpr unsigned kUArrive = kH * kUChunk / kURows;      // units a chunk: 8
// The scratch (HcEntry::part), in floats: the chunk counters (unsigned) and each build's 64-bit grid counter first, then a row's
// down partials [g][o], squares [g], inject partials [g][r], gates [h * E + d] and x' [R] a row; counters zero between launches.
constexpr unsigned kPCnt = 0, kPBar = 64, kPRow0 = 128;  // kPBar + 2 * build: a build's grid counter (its grid never changes)
constexpr unsigned kRDown = 0, kRSs = kRDown + kNG * kL, kRInj = kRSs + kNG, kRGate = kRInj + kNG * kH + 24, kRXs = kRGate + kR,
                   kRow = kRXs + kR;                      // a row's floats

struct HcEntry {
    float* x;
    const float* blk;
    const float* gin;
    const float* nw;
    const unsigned char* down;
    const unsigned char* up;
    const float* inj;
    float* part;
    float* low;
    float* injg;
    float* out;
    signed char* oq;
    float* od;
    unsigned* bar;
    const void* peers;
    unsigned long long half_at, cap, timeout, tick;
    unsigned streams, dim, lowr, members, rank, cols;
    float eps, scale;
};

// Two Q8_0 blocks (17 dwords, the pair 4-byte aligned) against their twin blocks: (d0 xd0) i0, then fmaf with (d1 xd1) i1.
__device__ inline float pair_dot(const unsigned* w, const int* xq, const float* xd) {
    int s0 = 0, s1 = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s0 = dot4_i8((int)byte_align(w[i + 1], w[i], 2), xq[i], s0);
#pragma unroll
    for (int i = 0; i < 8; ++i) s1 = dot4_i8((int)w[i + 9], xq[8 + i], s1);
    const float d0 = __half2float(__ushort_as_half((unsigned short)(w[0] & 0xffff)));
    const float d1 = __half2float(__ushort_as_half((unsigned short)(w[8] >> 16)));
    return fmaf(d1 * xd[1], (float)s1, (d0 * xd[0]) * (float)s0);
}
// A staged pair's weights in registers, read and aligned once for every row of a launch (pair_dot's operands, the same bits).
struct Pair {
    int q[16];
    float d0, d1;
};
__device__ inline Pair load_pair(const unsigned* w) {
    Pair p;
#pragma unroll
    for (int i = 0; i < 8; ++i) p.q[i] = (int)byte_align(w[i + 1], w[i], 2);
#pragma unroll
    for (int i = 0; i < 8; ++i) p.q[8 + i] = (int)w[i + 9];
    p.d0 = __half2float(__ushort_as_half((unsigned short)(w[0] & 0xffff)));
    p.d1 = __half2float(__ushort_as_half((unsigned short)(w[8] >> 16)));
    return p;
}
__device__ inline float pair_dot2(const Pair& p, const int* xq, const float* xd) {
    int s0 = 0, s1 = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s0 = dot4_i8(p.q[i], xq[i], s0);
#pragma unroll
    for (int i = 0; i < 8; ++i) s1 = dot4_i8(p.q[8 + i], xq[8 + i], s1);
    return fmaf(p.d1 * xd[1], (float)s1, (p.d0 * xd[0]) * (float)s0);
}
__device__ inline float xsum(float v, int from) {
    for (int o = from; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    return v;
}
__device__ inline float xmax(float v, int from) {
    for (int o = from; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 64));
    return v;
}
__device__ inline float sigm(float v) { return 1.0f / (1.0f + expf(-v)); }
// twin_value<signed char, 127>'s code with the block's 127 / amax made once (the same bits where amax is a normal scale).
__device__ inline signed char twin_q(float v, float inv) {
    const float r = v * inv;
    const float t = fminf(floorf(fabsf(r) + 0.5f), 127.0f);
    return (signed char)(r < 0.0f ? -t : t);
}
__device__ inline bool twin_fast(float amax) { return amax >= 0x1p-100f && amax <= 0x1p100f; }
__device__ inline void wave_lds() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}
// The grid barrier on a 64-bit counter that only grows: launch k's blocks see k * NB .. (k + 1) * NB - 1 when they arrive, so the
// target comes from the arrival itself and nothing resets the counter (a build keeps its grid, and its own counter).
__device__ inline void grid_sync64(unsigned long long* bar, unsigned nb, unsigned wave) {
    if (wave == 0) {
        unsigned long long old = 1ull;
        asm volatile("s_atomic_add_x2 %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)" : "+s"(old) : "s"(bar) : "memory");
        const unsigned long long target = (old / nb + 1) * nb;
        unsigned long long cur;
        do asm volatile("s_load_dwordx2 %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)" : "=s"(cur) : "s"(bar) : "memory");
        while (cur < target);
    }
    acquire_sync();
}

// C rows at most, a wave at most MAXDU down units (a grid of at least 2048 / (4 MAXDU) blocks), BUILD the grid counter's index.
template <unsigned C, unsigned MAXDU, unsigned BUILD>
__device__ inline void hcx(const HcEntry& a, unsigned pf) {
    __shared__ unsigned stage[4][MAXDU * kDSegW > kUUnitW ? MAXDU * kDSegW : kUUnitW];   // a wave's staged weights
    __shared__ __attribute__((aligned(16))) signed char yq[C][2][kKG];   // each row's twin of y for the block's (at most two) K groups
    __shared__ float yd[C][2][kKG / 32];
    __shared__ __attribute__((aligned(16))) signed char lq[C][kL];      // each row's twin of low
    __shared__ float ldd[C][kL / 32];
    __shared__ float red[4][C][8];
    __shared__ float rr[C][kH];
    HCX_STAMP(0);
    const unsigned NB = gridDim.x, b = blockIdx.x, t = threadIdx.x, wave = t / 64, lane = t % 64;
    const unsigned W = NB * 4, gw = b * 4 + wave, N = C == 1 ? 1u : a.cols;
    float* const P = a.part;
    float* const PR = P + kPRow0;
    unsigned* const cnt = (unsigned*)(P + kPCnt);
    // The block's units, its K groups, and whether it starts one (then it also makes the group's sums).
    const unsigned u0 = gw * kDUnits / W, u1 = (gw + 1) * kDUnits / W;
    const unsigned bu0 = b * 4 * kDUnits / W, bu1 = (b * 4 + 4) * kDUnits / W;
    const unsigned g0 = bu0 / kL, ng = (bu1 - 1) / kL - g0 + 1;
    const int lead = bu0 % kL == 0 ? 0 : (bu0 / kL + 1) * kL < bu1 ? 1 : -1;   // which of the block's groups it starts, if any
    const unsigned i4 = t * 4;
    // ---- loads, activations first (a wave's loads return in issue order).
    float4 xv[C][2], wv[2], bv[2];
#pragma unroll
    for (unsigned gi = 0; gi < 2; ++gi) {
        const unsigned g = g0 + (gi < ng ? gi : 0), gbase = g * kKG, dbase = (g % 2) * kKG;
#pragma unroll
        for (unsigned c = 0; c < C; ++c) xv[c][gi] = *(const float4*)(a.x + (unsigned long long)(c < N ? c : 0) * kR + gbase + i4);
        wv[gi] = *(const float4*)(a.nw + gbase + i4);
        bv[gi] = a.blk ? *(const float4*)(a.blk + dbase + i4) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    const bool injl = lead >= 0 && a.inj;
    float4 iv[kH];
    {
        const unsigned gbase = (g0 + (lead > 0 ? 1 : 0)) * kKG;
#pragma unroll
        for (unsigned r = 0; r < kH; ++r) iv[r] = injl ? *(const float4*)(a.inj + (unsigned long long)r * kR + gbase + i4) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float ginv[kH];
#pragma unroll
    for (unsigned h = 0; h < kH; ++h) ginv[h] = a.blk ? a.gin[h] : 0.0f;
    // The wave's down units, always MAXDU of them (a unit past the wave's range reloads its first), so the count is fixed.
    unsigned wr[MAXDU][5];
#pragma unroll
    for (unsigned k = 0; k < MAXDU; ++k) {
        const unsigned u = u0 + k < u1 ? u0 + k : u0, g = u / kL, o = u % kL;
        const unsigned* src = (const unsigned*)(a.down + (unsigned long long)o * kDRowB + g * (kKG / 32 * 34));
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) wr[k][j] = src[lane + 64 * j];
        wr[k][4] = src[256 + (lane & 15)];
    }
    // ---- each row's twin of y = x' * norm_w, x' = x + 2 sigmoid(gin / H) blk with a pending block (one row), else x.
#pragma unroll
    for (unsigned c = 0; c < C; ++c) {
        if (c >= N) break;
#pragma unroll
        for (unsigned gi = 0; gi < 2; ++gi) {
            if (gi >= ng) break;
            const unsigned g = g0 + gi, h = g / 2;
            const float4 X = xv[c][gi], Wn = wv[gi];
            float xs[4] = {X.x, X.y, X.z, X.w};
            if (a.blk) {
                const float wgt = 2.0f * sigm(ginv[h] / (float)kH);
                const float4 Bv = bv[gi];
                xs[0] = fmaf(Bv.x, wgt, X.x), xs[1] = fmaf(Bv.y, wgt, X.y), xs[2] = fmaf(Bv.z, wgt, X.z), xs[3] = fmaf(Bv.w, wgt, X.w);
            }
            const float y[4] = {xs[0] * Wn.x, xs[1] * Wn.y, xs[2] * Wn.z, xs[3] * Wn.w};
            const float am = xmax(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))), 4);
            if (twin_fast(am)) {
                const float inv = 127.0f / am;
                char4 q;
                q.x = twin_q(y[0], inv), q.y = twin_q(y[1], inv), q.z = twin_q(y[2], inv), q.w = twin_q(y[3], inv);
                *(char4*)(yq[c][gi] + i4) = q;
                if (i4 % 32 == 0) yd[c][gi][i4 / 32] = am / 127.0f;
            } else {
#pragma unroll
                for (unsigned j = 0; j < 4; ++j)
                    (void)twin_value<signed char, 127>(y[j], am, yq[c][gi] + i4 + j, yd[c][gi] + (i4 + j) / 32, (int)((i4 + j) % 32));
            }
            if ((int)gi == lead) {
                // The group's squares, the next part's inject partials, and x' for the mix and the write back.
                float v[5] = {xs[0] * xs[0] + xs[1] * xs[1] + xs[2] * xs[2] + xs[3] * xs[3], 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (unsigned r = 0; r < kH; ++r) v[1 + r] = iv[r].x * y[0] + iv[r].y * y[1] + iv[r].z * y[2] + iv[r].w * y[3];
#pragma unroll
                for (unsigned k = 0; k < 5; ++k) v[k] = xsum(v[k], 32);
                if (lane < 5) red[wave][c][lane] = lane == 0 ? v[0] : lane == 1 ? v[1] : lane == 2 ? v[2] : lane == 3 ? v[3] : v[4];
                *(float4*)(PR + c * kRow + kRXs + g * kKG + i4) = make_float4(xs[0], xs[1], xs[2], xs[3]);
            }
        }
    }
    HCX_STAMP(6);
    __syncthreads();
    HCX_STAMP(1);
    if (lead >= 0 && t < 5 * N) {
        const unsigned g = g0 + lead, c = t / 5, k = t % 5;
        const float s = red[0][c][k] + red[1][c][k] + red[2][c][k] + red[3][c][k];
        if (k == 0) PR[c * kRow + kRSs + g] = s;
        else if (injl) PR[c * kRow + kRInj + g * kH + k - 1] = s;
    }
    // ---- each down unit's dot for every row: the wave stages its units, a 16-lane quarter a unit, a lane a pair of its 16.
#pragma unroll
    for (unsigned k = 0; k < MAXDU; ++k) {
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) stage[wave][k * kDSegW + lane + 64 * j] = wr[k][j];
        if (lane < kDSegW - 256) stage[wave][k * kDSegW + 256 + lane] = wr[k][4];
    }
    wave_lds();
#pragma unroll
    for (unsigned k0 = 0; k0 < MAXDU; k0 += 4) {
        const unsigned q = lane / 16, p = lane % 16, k = k0 + q, u = u0 + k;
        const bool on = k < MAXDU && u < u1;
        const unsigned gi = on ? u / kL - g0 : 0;
        const Pair wp = load_pair(&stage[wave][(on ? k : 0) * kDSegW + 17 * p]);
#pragma unroll
        for (unsigned c = 0; c < C; ++c) {
            if (c >= N) break;
            float v = 0.0f;
            if (on) v = pair_dot2(wp, (const int*)(yq[c][gi] + 64 * p), yd[c][gi] + 2 * p);
            v = xsum(v, 8);
            if (p == 0 && on) PR[c * kRow + kRDown + u] = v;   // unit u = g * L + o is down partial [g][o]
        }
    }
    code_keep(pf);
    HCX_STAMP(2);
    // ---- the grid barrier, the wave's up unit loading as it arrives (unit v on wave v * W / kUUnits, over every block).
    stores_sync();
    // The wave's up units: v0 .. v1 - 1 of 512 over W waves (one or none a wave from 512 waves, up to two below).
    const unsigned v0 = gw * kUUnits / W, v1 = (gw + 1) * kUUnits / W;
    unsigned ur[kUUnitW / 64];
    const auto up_load = [&](unsigned v) {   // rows v * 16 .. + 15, contiguous
        const unsigned* src = (const unsigned*)(a.up + (unsigned long long)v * kURows * (kURowW * 4));
#pragma unroll
        for (unsigned j = 0; j < kUUnitW / 64; ++j) ur[j] = src[lane + 64 * j];
    };
    up_load(v0 < kUUnits ? v0 : 0);
    grid_sync64((unsigned long long*)(P + kPBar) + BUILD, NB, wave);
    HCX_STAMP(3);
    // ---- each row's roots, low and its twin, inject gates; x written back by the groups' first blocks.
    // Every row's partials and squares are loaded before the first row's math (a row past N reloads row 0's), so the rows' L2 round
    // trips overlap instead of chaining one row after another; each row's arithmetic is unchanged.
    float pda[C][kNG], ssa[C][kNG];
#pragma unroll
    for (unsigned c = 0; c < C; ++c) {
        const float* R0 = PR + (c < N ? c : 0u) * kRow;
#pragma unroll
        for (unsigned g = 0; g < kNG; ++g) pda[c][g] = R0[kRDown + g * kL + t];
#pragma unroll
        for (unsigned g = 0; g < kNG; ++g) ssa[c][g] = R0[kRSs + g];
    }
#pragma unroll
    for (unsigned c = 0; c < C; ++c) {
        if (c >= N) break;
        const float* R0 = PR + c * kRow;
        const float* pd = pda[c];
        const float* ss = ssa[c];
        float rrv[kH];
#pragma unroll
        for (unsigned h = 0; h < kH; ++h) rrv[h] = 1.0f / sqrtf((ss[2 * h] + ss[2 * h + 1]) / (float)kE + a.eps);
        if (t < kH) rr[c][t] = rrv[t];
        float v = 0.0f;
#pragma unroll
        for (unsigned h = 0; h < kH; ++h) v = fmaf(rrv[h], pd[2 * h] + pd[2 * h + 1], v);
        v = v * a.scale;
        const float y = v / (1.0f + expf(-v));
        if (b == 0) a.low[c * kL + t] = y;
        const float am = xmax(fabsf(y), 16);
        if (twin_fast(am)) {
            lq[c][t] = twin_q(y, 127.0f / am);
            if (t % 32 == 0) ldd[c][t / 32] = am / 127.0f;
        } else {
            (void)twin_value<signed char, 127>(y, am, lq[c] + t, ldd[c] + t / 32, (int)(t % 32));
        }
        if (a.inj && b == 0 && t < kH) {
            float w = 0.0f;
            for (unsigned h = 0; h < kH; ++h) w = fmaf(rrv[h], R0[kRInj + (2 * h) * kH + t] + R0[kRInj + (2 * h + 1) * kH + t], w);
            a.injg[c * kH + t] = w;
        }
        if (lead >= 0 && a.blk) {
            const unsigned gbase = (g0 + (lead > 0 ? 1 : 0)) * kKG;
            *(float4*)(a.x + (unsigned long long)c * kR + gbase + i4) = *(const float4*)(R0 + kRXs + gbase + i4);
        }
    }
    lds_sync();
    HCX_STAMP(4);
    for (unsigned v = v0; v < v1; ++v) {
        if (v != v0) up_load(v);
        // ---- the up unit for every row: 16 rows, a lane a (row, pair), 4 lanes a row.
#pragma unroll
        for (unsigned j = 0; j < kUUnitW / 64; ++j) stage[wave][lane + 64 * j] = ur[j];
        wave_lds();
        const unsigned row0 = v * kURows, ch = (row0 % kE) / kUChunk;   // row0 = h * E + d0
        const Pair up_p = load_pair(&stage[wave][(lane / 4) * kURowW + 17 * (lane % 4)]);
#pragma unroll
        for (unsigned c = 0; c < C; ++c) {
            if (c >= N) break;
            const unsigned r = lane / 4, p = lane % 4;
            float v = pair_dot2(up_p, (const int*)(lq[c] + 64 * p), ldd[c] + 2 * p);
            v = xsum(v, 2);
            if (p == 0) PR[c * kRow + kRGate + row0 + r] = v;
        }
        // ---- the chunk's arrival: its last unit mixes it for every row.
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        unsigned old = 0;
        if (lane == 0) old = atomicAdd(cnt + ch, 1u);
        old = __shfl(old, 0, 64);
        if (old != kUArrive - 1) continue;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        // Every row's gates and x first (a row past N reloads row 0's), then each row's mix.
        float gsa[C][kH], xsa[C][kH], ws[kH];
        {
            const unsigned d = ch * kUChunk + (lane < kUChunk ? lane : 0u);
#pragma unroll
            for (unsigned c = 0; c < C; ++c) {
                const unsigned cc = c < N ? c : 0u;
                const float* R0 = PR + cc * kRow;
#pragma unroll
                for (unsigned s = 0; s < kH; ++s) {
                    gsa[c][s] = R0[kRGate + s * kE + d];
                    xsa[c][s] = a.blk ? R0[kRXs + s * kE + d] : a.x[(unsigned long long)cc * kR + s * kE + d];
                }
            }
#pragma unroll
            for (unsigned s = 0; s < kH; ++s) ws[s] = a.nw[s * kE + d];
        }
#pragma unroll
        for (unsigned c = 0; c < C; ++c) {
            if (c >= N) break;
            if (lane < kUChunk) {
                const unsigned d = ch * kUChunk + lane;
                const float* gs = gsa[c];
                const float* xs = xsa[c];
                float sum = 0.0f;
#pragma unroll
                for (unsigned s = 0; s < kH; ++s) sum = fmaf(xs[s] * (rr[c][s] * ws[s]), sigm(gs[s]), sum);
                const float o = sum / (float)kH;
                const unsigned long long oi = (unsigned long long)c * kE + d;
                a.out[oi] = o;
                if (a.oq) {
                    const float am = xmax(fabsf(o), 16);
                    if (twin_fast(am)) {
                        a.oq[oi] = twin_q(o, 127.0f / am);
                        if (lane == 0) a.od[oi / 32] = am / 127.0f;
                    } else {
                        (void)twin_value<signed char, 127>(o, am, a.oq + oi, a.od + oi / 32, (int)lane);
                    }
                }
            }
        }
        if (lane == 0) atomicExch(cnt + ch, 0u);
        wave_lds();
    }
    HCX_STAMP(5);
}
