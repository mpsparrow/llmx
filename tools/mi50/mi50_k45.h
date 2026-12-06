// mi50-qwen4: Q4_K / Q5_K rows against a block-int8 twin on gfx906, for the MoE gate/up rows (tools/mi50/moebench).
// A 2048-wide row is 72 (Q4_K) or 88 (Q5_K) 16-byte chunks, a superblock 9 or 11 of them: a header (d, dmin, the 12 scale
// bytes), Q5_K's two high-bit chunks, then 8 chunks of nibbles, chunk m holding values 16 (m % 2) .. + 15 of sub-blocks
// 2 (m / 2) (low nibbles) and 2 (m / 2) + 1 (high nibbles). A team of 16 lanes takes a row: lane p loads chunks p, p + 16, ...
// (a team reads 256 contiguous bytes a load, every load issued before the first is used); header and high-bit chunks are
// passed through the team's slots in shared memory; each nibble chunk is two sub-block halves of 8 integer dots, then
//   acc += dx_j (d sc_j (q . x) - dmin m_j sum(x))
// for its two sub-blocks j, in the lane's chunk order, and the team's 16 sums by an xor tree: a row's sum is the row's alone.
#pragma once
#include "backends/gpu/kernels/port.h"

namespace mi50_k45 {

// Byte i (0..11) of the scale bytes held in three words, without leaving registers (a byte pointer into a register would put it in scratch).
__device__ __forceinline__ unsigned sbyte(unsigned w0, unsigned w1, unsigned w2, unsigned i) {
    const unsigned w = i < 4 ? w0 : i < 8 ? w1 : w2;
    return (w >> (8 * (i & 3))) & 0xffu;
}
// get_scale_min_k4 of sub-block j on the scale words.
__device__ __forceinline__ void scale_min(unsigned j, unsigned w0, unsigned w1, unsigned w2, int& d, int& m) {
    if (j < 4) {
        d = (int)(sbyte(w0, w1, w2, j) & 63u);
        m = (int)(sbyte(w0, w1, w2, j + 4) & 63u);
    } else {
        d = (int)((sbyte(w0, w1, w2, j + 4) & 0xfu) | ((sbyte(w0, w1, w2, j - 4) >> 6) << 4));
        m = (int)((sbyte(w0, w1, w2, j + 4) >> 4) | ((sbyte(w0, w1, w2, j) >> 6) << 4));
    }
}

// TL lanes a row (16, 32 or 64): lane p loads chunks p, p + TL, ...
template <bool Q5, unsigned TL = 16>
struct Layout {
    static constexpr unsigned A = Q5 ? 3 : 1, S = A + 8, SB = 8, NC = SB * S, NI = (NC + TL - 1) / TL, BYTES = NC * 16,
                              AUX = SB * (4 + (Q5 ? 2 : 0));   // int4 slots a team (row_dot)
};

// Issue the row's chunk loads (lane p of a team): v[i] = chunk p + 16 i, clamped to the row.
template <bool Q5, unsigned TL = 16>
__device__ __forceinline__ void load_row(const int4* src, unsigned p, int4 (&v)[Layout<Q5, TL>::NI]) {
    using Lo = Layout<Q5, TL>;
#pragma unroll
    for (unsigned i = 0; i < Lo::NI; ++i) {
        const unsigned c = p + TL * i;
        v[i] = src[c < Lo::NC ? c : Lo::NC - 1];
    }
}

// The row's sum on every lane of the team. aux is the team's shared slots (Layout::AUX int4 a team): for each superblock its 8
// sub-blocks' (d sc, dmin m) as floats, made once by the lane holding the header (so a nibble lane reads its four scales with one
// 16-byte load), then Q5_K's two high-bit chunks. xq / xd / x16 are the twin's codes, scales and 16-code sums in shared memory.
template <bool Q5, unsigned TL = 16>
__device__ __forceinline__ float row_dot(const int4 (&v)[Layout<Q5, TL>::NI], unsigned p, const signed char* xq, const float* xd, const int* x16, int4* aux) {
    using Lo = Layout<Q5, TL>;
    constexpr unsigned A = Lo::A, S = Lo::S, NC = Lo::NC, NI = Lo::NI, PER = 4 + (Q5 ? 2 : 0);   // int4 slots a superblock
#pragma unroll
    for (unsigned i = 0; i < NI; ++i) {
        const unsigned c = p + TL * i;
        if (c >= NC) continue;
        const unsigned sb = c / S, k = c % S;
        if (k == 0) {
            const int4 hd = v[i];
            const float d = __half2float(__ushort_as_half((unsigned short)((unsigned)hd.x & 0xffffu)));
            const float dmin = __half2float(__ushort_as_half((unsigned short)((unsigned)hd.x >> 16)));
#pragma unroll
            for (unsigned g = 0; g < 4; ++g) {
                int s0, m0, s1, m1;
                scale_min(2 * g, (unsigned)hd.y, (unsigned)hd.z, (unsigned)hd.w, s0, m0);
                scale_min(2 * g + 1, (unsigned)hd.y, (unsigned)hd.z, (unsigned)hd.w, s1, m1);
                float4 f;
                f.x = d * (float)s0, f.y = dmin * (float)m0, f.z = d * (float)s1, f.w = dmin * (float)m1;
                ((float4*)aux)[sb * PER + g] = f;
            }
        } else if (Q5 && k < A) {
            aux[sb * PER + 4 + (k - 1)] = v[i];
        }
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
    float acc = 0.0f;
#pragma unroll
    for (unsigned i = 0; i < NI; ++i) {
        const unsigned c = p + TL * i;
        if (c >= NC || c % S < A) continue;
        const unsigned sb = c / S, m = c % S - A, g = m / 2, h = m % 2, j0 = sb * 8 + 2 * g, j1 = j0 + 1;
        const float4 f = ((const float4*)aux)[sb * PER + g];
        const unsigned q[4] = {(unsigned)v[i].x, (unsigned)v[i].y, (unsigned)v[i].z, (unsigned)v[i].w};
        unsigned lo[4], hi[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) lo[k] = q[k] & 0x0F0F0F0Fu, hi[k] = (q[k] >> 4) & 0x0F0F0F0Fu;
        if constexpr (Q5) {
            const int4 qh4 = aux[sb * PER + 4 + h];
            const unsigned qh[4] = {(unsigned)qh4.x, (unsigned)qh4.y, (unsigned)qh4.z, (unsigned)qh4.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                lo[k] |= ((qh[k] >> (2 * g)) & 0x01010101u) << 4;
                hi[k] |= ((qh[k] >> (2 * g + 1)) & 0x01010101u) << 4;
            }
        }
        const int4 xa = *(const int4*)(xq + j0 * 32 + 16 * h), xb = *(const int4*)(xq + j1 * 32 + 16 * h);
        int d0 = 0, d1 = 0;
        d0 = dot4_i8((int)lo[0], xa.x, d0), d0 = dot4_i8((int)lo[1], xa.y, d0), d0 = dot4_i8((int)lo[2], xa.z, d0), d0 = dot4_i8((int)lo[3], xa.w, d0);
        d1 = dot4_i8((int)hi[0], xb.x, d1), d1 = dot4_i8((int)hi[1], xb.y, d1), d1 = dot4_i8((int)hi[2], xb.z, d1), d1 = dot4_i8((int)hi[3], xb.w, d1);
        const float t0 = fmaf(f.x, (float)d0, -f.y * (float)x16[j0 * 2 + h]);
        const float t1 = fmaf(f.z, (float)d1, -f.w * (float)x16[j1 * 2 + h]);
        acc = fmaf(xd[j0], t0, acc);
        acc = fmaf(xd[j1], t1, acc);
    }
#pragma unroll
    for (int o = TL / 2; o > 0; o >>= 1) acc += __shfl_xor(acc, o, 64);
    return acc;
}

// The same row sum in two steps, so a wave can stage several rows' auxiliary chunks behind one barrier: stage_raw puts the row's
// raw header (and Q5_K's high-bit chunks) in aux (Layout::SB * A int4), then dot_raw has each nibble lane decode its own two
// sub-blocks' scales, so no lane carries a superblock's eight (the lanes holding headers would otherwise lead every row).
template <bool Q5, unsigned TL>
__device__ __forceinline__ void stage_raw(const int4 (&v)[Layout<Q5, TL>::NI], unsigned p, int4* aux) {
    using Lo = Layout<Q5, TL>;
#pragma unroll
    for (unsigned i = 0; i < Lo::NI; ++i) {
        const unsigned c = p + TL * i;
        if (c < Lo::NC && c % Lo::S < Lo::A) aux[(c / Lo::S) * Lo::A + c % Lo::S] = v[i];
    }
}
template <bool Q5, unsigned TL>
__device__ __forceinline__ float dot_raw(const int4 (&v)[Layout<Q5, TL>::NI], unsigned p, const signed char* xq, const float* xd, const int* x16, const int4* aux) {
    using Lo = Layout<Q5, TL>;
    constexpr unsigned A = Lo::A, S = Lo::S, NC = Lo::NC, NI = Lo::NI;
    float acc = 0.0f;
#pragma unroll
    for (unsigned i = 0; i < NI; ++i) {
        const unsigned c = p + TL * i;
        if (c >= NC || c % S < A) continue;
        const unsigned sb = c / S, m = c % S - A, g = m / 2, h = m % 2, j0 = sb * 8 + 2 * g, j1 = j0 + 1;
        const int4 hd = aux[sb * A];
        const float d = __half2float(__ushort_as_half((unsigned short)((unsigned)hd.x & 0xffffu)));
        const float dmin = __half2float(__ushort_as_half((unsigned short)((unsigned)hd.x >> 16)));
        int s0, m0, s1, m1;
        scale_min(2 * g, (unsigned)hd.y, (unsigned)hd.z, (unsigned)hd.w, s0, m0);
        scale_min(2 * g + 1, (unsigned)hd.y, (unsigned)hd.z, (unsigned)hd.w, s1, m1);
        const unsigned q[4] = {(unsigned)v[i].x, (unsigned)v[i].y, (unsigned)v[i].z, (unsigned)v[i].w};
        unsigned lo[4], hi[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) lo[k] = q[k] & 0x0F0F0F0Fu, hi[k] = (q[k] >> 4) & 0x0F0F0F0Fu;
        if constexpr (Q5) {
            const int4 qh4 = aux[sb * A + 1 + h];
            const unsigned qh[4] = {(unsigned)qh4.x, (unsigned)qh4.y, (unsigned)qh4.z, (unsigned)qh4.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                lo[k] |= ((qh[k] >> (2 * g)) & 0x01010101u) << 4;
                hi[k] |= ((qh[k] >> (2 * g + 1)) & 0x01010101u) << 4;
            }
        }
        const int4 xa = *(const int4*)(xq + j0 * 32 + 16 * h), xb = *(const int4*)(xq + j1 * 32 + 16 * h);
        int d0 = 0, d1 = 0;
        d0 = dot4_i8((int)lo[0], xa.x, d0), d0 = dot4_i8((int)lo[1], xa.y, d0), d0 = dot4_i8((int)lo[2], xa.z, d0), d0 = dot4_i8((int)lo[3], xa.w, d0);
        d1 = dot4_i8((int)hi[0], xb.x, d1), d1 = dot4_i8((int)hi[1], xb.y, d1), d1 = dot4_i8((int)hi[2], xb.z, d1), d1 = dot4_i8((int)hi[3], xb.w, d1);
        const float t0 = fmaf(d * (float)s0, (float)d0, -(dmin * (float)m0) * (float)x16[j0 * 2 + h]);
        const float t1 = fmaf(d * (float)s1, (float)d1, -(dmin * (float)m1) * (float)x16[j1 * 2 + h]);
        acc = fmaf(xd[j0], t0, acc);
        acc = fmaf(xd[j1], t1, acc);
    }
#pragma unroll
    for (int o = TL / 2; o > 0; o >>= 1) acc += __shfl_xor(acc, o, 64);
    return acc;
}

// The group form: 32 lanes a row, lane l the 32-byte nibble group l % 4 of superblock l / 4 (sub-blocks 2 g and 2 g + 1, 64
// values), with its own copy of the superblock's header (the 4 lanes of a superblock read one line) and Q5_K's high bits.
// Every chunk comes straight to the lane, so no shared-memory staging or barrier; each lane decodes its two scales once.
template <bool Q5>
struct Group {
    static constexpr unsigned SBB = Q5 ? 176 : 144, QS = Q5 ? 48 : 16, ROW = 8 * SBB, NV = Q5 ? 5 : 3;   // int4 loads a lane
};
template <bool Q5>
__device__ __forceinline__ void load_group(const unsigned char* row, unsigned l, int4 (&v)[Group<Q5>::NV]) {
    using G = Group<Q5>;
    const unsigned char* sb = row + (l / 4) * G::SBB;
    const unsigned g = l % 4;
    v[0] = *(const int4*)sb;                                   // d, dmin, scales
    v[1] = *(const int4*)(sb + G::QS + 32 * g);                // nibbles 0..15 of the group
    v[2] = *(const int4*)(sb + G::QS + 32 * g + 16);           // nibbles 16..31
    if constexpr (Q5) {
        v[3] = *(const int4*)(sb + 16);                        // high bits of values 0..15
        v[4] = *(const int4*)(sb + 32);                        // values 16..31
    }
}
// The lane's two sub-blocks against the twin (xq codes, xd scales, x32 the sums of each 32 codes); the row's sum by the 32-lane tree.
template <bool Q5>
__device__ __forceinline__ float dot_group(const int4 (&v)[Group<Q5>::NV], unsigned l, const signed char* xq, const float* xd, const int* x32) {
    const unsigned g = l % 4, j0 = (l / 4) * 8 + 2 * g, j1 = j0 + 1;
    const int4 hd = v[0];
    const float d = __half2float(__ushort_as_half((unsigned short)((unsigned)hd.x & 0xffffu)));
    const float dmin = __half2float(__ushort_as_half((unsigned short)((unsigned)hd.x >> 16)));
    int s0, m0, s1, m1;
    scale_min(2 * g, (unsigned)hd.y, (unsigned)hd.z, (unsigned)hd.w, s0, m0);
    scale_min(2 * g + 1, (unsigned)hd.y, (unsigned)hd.z, (unsigned)hd.w, s1, m1);
    const unsigned q[8] = {(unsigned)v[1].x, (unsigned)v[1].y, (unsigned)v[1].z, (unsigned)v[1].w,
                           (unsigned)v[2].x, (unsigned)v[2].y, (unsigned)v[2].z, (unsigned)v[2].w};
    const int4* xa = (const int4*)(xq + j0 * 32);
    const int4* xb = (const int4*)(xq + j1 * 32);
    const int4 a0 = xa[0], a1 = xa[1], b0 = xb[0], b1 = xb[1];
    const int xav[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    const int xbv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
    unsigned qh[8];
    if constexpr (Q5) {
        const unsigned hh[8] = {(unsigned)v[3].x, (unsigned)v[3].y, (unsigned)v[3].z, (unsigned)v[3].w,
                                (unsigned)v[4].x, (unsigned)v[4].y, (unsigned)v[4].z, (unsigned)v[4].w};
#pragma unroll
        for (int k = 0; k < 8; ++k) qh[k] = hh[k];
    }
    int d0 = 0, d1 = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        unsigned lo = q[k] & 0x0F0F0F0Fu, hi = (q[k] >> 4) & 0x0F0F0F0Fu;
        if constexpr (Q5) {
            lo |= ((qh[k] >> (2 * g)) & 0x01010101u) << 4;
            hi |= ((qh[k] >> (2 * g + 1)) & 0x01010101u) << 4;
        }
        d0 = dot4_i8((int)lo, xav[k], d0);
        d1 = dot4_i8((int)hi, xbv[k], d1);
    }
    const float t0 = fmaf(d * (float)s0, (float)d0, -(dmin * (float)m0) * (float)x32[j0]);
    const float t1 = fmaf(d * (float)s1, (float)d1, -(dmin * (float)m1) * (float)x32[j1]);
    float acc = xd[j0] * t0;
    acc = fmaf(xd[j1], t1, acc);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o, 64);
    return acc;
}

} // namespace mi50_k45
