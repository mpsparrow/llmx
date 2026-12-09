// mi50-qwen4: the decode MoE step's gate/up and down after Ruby's k_q4_gu / k_q4_down (github.com/G0ldd1/ruby-gfx906,
// src/models/qwen4-35b-a3b/qwen4_dec.inc), on the file's own block layout and llmx's int8 twins: a lane takes one output row
// and a wave one 256-value superblock of it, every load of a lane's block issued at once, the waves' sums added in wave
// order, so a row's bits do not depend on the rows of the call (drafting identity). Included by int16.gpu.
//
// llmx_rb_up_<gate type> (Q4_K or Q5_K experts, a Q8_0 shared expert, h 2048 wide, ff 512): grid (ff / 64, entries + rows),
// 512 threads. Block (g, z): z < entries the gate and up rows g 64 .. g 64 + 63 of entry z's expert, then act = silu(gate) up
// and its twin; else the shared expert's rows for row z - entries of h, act times the row gate's sigmoid, and its twin.
// llmx_rb_down_<down type> (Q5_K or Q6_K, 512 wide): grid (nin / 64, rows), 64 (k + 1) threads. Wave j < k the down rows of
// entry j, wave k the shared down (Q8_0); y = y0 + (w_0 d_0 + w_1 d_1 + ...) + shared, the combine's order (down()).
#pragma once

namespace mi50_rb {

typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
constexpr unsigned kIn = 2048, kFf = 512, kQ4 = 12, kQ5 = 13, kQ6 = 14;

struct Up {
    const unsigned char* wg;
    const unsigned char* wu;
    unsigned long long mat;    // an expert matrix's bytes (gate and up alike)
    const unsigned char* sg;   // the shared expert's gate and up, Q8_0 rows of kIn
    const unsigned char* su;
    const unsigned* ids;
    const signed char* hq;     // the twin of h, kIn codes a row and a scale a 32
    const float* hd;
    float* act;                // entries x kFf, and its twin
    signed char* aq;
    float* ad;
    float* sact;               // rows x kFf, and its twin
    signed char* sq;
    float* sd;
    const float* rg;           // the row gate's logit a row
    unsigned rows, k, n_expert, pad;
};
struct Down {
    const unsigned char* wd;
    unsigned long long mat;
    const unsigned char* sw;   // the shared down, Q8_0 rows of kFf
    const unsigned* ids;
    const float* weights;
    const signed char* aq;     // the routed act's twin
    const float* ad;
    const signed char* sq;     // the shared act's twin
    const float* sd;
    const float* y0;
    unsigned long long y0s;
    float* y;
    unsigned rows, k, n_expert, nin;
};

template <int W>
__device__ __forceinline__ unsigned rd32(const unsigned (&w)[W], int B) {
    return B % 4 == 0 ? w[B / 4] : __builtin_amdgcn_alignbyte(w[B / 4 + 1], w[B / 4], B % 4);
}
template <int W>
__device__ __forceinline__ unsigned rd8(const unsigned (&w)[W], int B) { return (w[B / 4] >> (8 * (B % 4))) & 0xFFu; }
template <int W>
__device__ __forceinline__ unsigned rd16(const unsigned (&w)[W], int B) {
    return B % 4 == 3 ? (rd8(w, B) | rd8(w, B + 1) << 8) : (w[B / 4] >> (8 * (B % 4))) & 0xFFFFu;
}
__device__ __forceinline__ float h2f(unsigned h) { return (float)__builtin_bit_cast(_Float16, (unsigned short)h); }

// W words from p (4-byte aligned), as 16-byte loads (X4: p 16-byte aligned) and the rest a word each; plain loads, so a lane's next
// load of the same line hits the cache (nontemporal ones read each 16 bytes of a lane's 144 from memory again: up 80 against 29 us)
template <int W, bool X4>
__device__ __forceinline__ void words(const unsigned char* p, unsigned (&w)[W]) {
    if constexpr (X4) {
#pragma unroll
        for (int q = 0; q < W / 4; ++q) {
            const u32x4 v = ((const GPU_GLOBAL_SPACE u32x4*)p)[q];
            w[4 * q] = v[0], w[4 * q + 1] = v[1], w[4 * q + 2] = v[2], w[4 * q + 3] = v[3];
        }
#pragma unroll
        for (int i = W / 4 * 4; i < W; ++i) w[i] = ((const GPU_GLOBAL_SPACE unsigned*)p)[i];
    } else {
#pragma unroll
        for (int i = 0; i < W; ++i) w[i] = ((const GPU_GLOBAL_SPACE unsigned*)p)[i];
    }
}

// Q4_K / Q5_K superblock at byte BO of w . 8 twin blocks (yq 8 words each, yd their scales, ys their code sums): d sum d8 sc dot - dmin sum d8 m ys
template <unsigned T, int W, int BO>
__device__ __forceinline__ float kblk(const unsigned (&w)[W], const int* yq, const float* yd, const int* ys) {
    constexpr bool q5 = T == kQ5;
    constexpr int QS = BO + (q5 ? 48 : 16), SC = BO + 4;
    const float d = h2f(rd16(w, BO)), dmin = h2f(rd16(w, BO + 2));
    float sd = 0.0f, sm = 0.0f;
#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const int j = ib / 2, sub = ib % 2;
        int sc, m;
        if (ib < 4) sc = rd8(w, SC + ib) & 63, m = rd8(w, SC + ib + 4) & 63;
        else sc = (rd8(w, SC + ib + 4) & 0xF) | ((rd8(w, SC + ib - 4) >> 6) << 4), m = (rd8(w, SC + ib + 4) >> 4) | ((rd8(w, SC + ib) >> 6) << 4);
        int dot = 0;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            unsigned v = (rd32(w, QS + 32 * j + 4 * q) >> (4 * sub)) & 0x0F0F0F0Fu;
            if constexpr (q5) v |= ((rd32(w, BO + 16 + 4 * q) >> ib) & 0x01010101u) << 4;
            dot = __builtin_amdgcn_sdot4((int)v, yq[ib * 8 + q], dot, false);
        }
        sd += yd[ib] * (float)(dot * sc);
        sm += yd[ib] * (float)(ys[ib] * m);
    }
    return d * sd - dmin * sm;
}
// Q6_K superblock at byte BO (ql @0, qh @128, int8 scales @192, d @208; d sc (q - 32)) . 8 twin blocks, y16 the code sums a 16
template <int W, int BO>
__device__ __forceinline__ float q6blk(const unsigned (&w)[W], const int* yq, const float* yd, const int* y16) {
    const float d = h2f(rd16(w, BO + 208));
    float sf = 0.0f;
#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const int n = ib / 4, g = ib % 4, QL = BO + 64 * n + (g & 1) * 32, QH = BO + 128 + 32 * n;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int dot = 0;
#pragma unroll
            for (int q = 4 * h; q < 4 * h + 4; ++q) {
                const unsigned v = ((rd32(w, QL + 4 * q) >> ((g >> 1) * 4)) & 0x0F0F0F0Fu) | (((rd32(w, QH + 4 * q) >> (2 * g)) & 0x03030303u) << 4);
                dot = __builtin_amdgcn_sdot4((int)v, yq[ib * 8 + q], dot, false);
            }
            const int sc = (int)(signed char)rd8(w, BO + 192 + 8 * n + 2 * g + h);
            sf += yd[ib] * (float)((dot - 32 * y16[2 * ib + h]) * sc);
        }
    }
    return d * sf;
}
// NB Q8_0 blocks (34 bytes) from byte 0 of w . NB twin blocks
template <int W, int NB>
__device__ __forceinline__ float q8blks(const unsigned (&w)[W], const int* yq, const float* yd) {
    float acc = 0.0f;
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        int dot = 0;
#pragma unroll
        for (int q = 0; q < 8; ++q) dot = __builtin_amdgcn_sdot4((int)rd32(w, 34 * b + 2 + 4 * q), yq[b * 8 + q], dot, false);
        acc += h2f(rd16(w, 34 * b)) * yd[b] * (float)dot;
    }
    return acc;
}

// A twin row of n codes into LDS (n / 4 words), its scales and its code sums a 32 (s32) and a 16 (s16, null: none)
__device__ __forceinline__ void stage(const signed char* q, const float* d, unsigned n, int* yq, float* yd, int* s32, int* s16) {
    const int* qi = (const int*)q;
    for (unsigned i = threadIdx.x; i < n / 4; i += blockDim.x) yq[i] = qi[i];
    for (unsigned i = threadIdx.x; i < n / 32; i += blockDim.x) yd[i] = d[i];
    __syncthreads();
    for (unsigned b = threadIdx.x; b < n / 16; b += blockDim.x) {
        int s = 0;
#pragma unroll
        for (int q = 0; q < 4; ++q) s = __builtin_amdgcn_sdot4(0x01010101, yq[b * 4 + q], s, false);
        if (s16) s16[b] = s;
        if (s32 && (b & 1) == 0) {
            int t = 0;
#pragma unroll
            for (int q = 4; q < 8; ++q) t = __builtin_amdgcn_sdot4(0x01010101, yq[b * 4 + q], t, false);
            s32[b / 2] = s + t;
        }
    }
    __syncthreads();
}

template <unsigned T>
__device__ inline void up(const Up& a) {
    __shared__ int yq[kIn / 4], ys[kIn / 32];
    __shared__ float yd[kIn / 32];
    __shared__ float rg[8][64], ru[8][64];
    const unsigned z = blockIdx.y, entries = a.rows * a.k, wave = threadIdx.x / 64, lane = threadIdx.x % 64, row = blockIdx.x * 64 + lane;
    const bool sh = z >= entries;
    const unsigned t = sh ? z - entries : z / a.k, id = sh ? 0u : a.ids[z];
    if (!sh && id >= a.n_expert) return;
    stage(a.hq + (unsigned long long)t * kIn, a.hd + (unsigned long long)t * (kIn / 32), kIn, yq, yd, ys, nullptr);
    float g, u;
    if (!sh) {
        constexpr int W = T == kQ5 ? 44 : 36, SB = 4 * W;
        const unsigned long long off = (unsigned long long)id * a.mat + (unsigned long long)row * (kIn / 256 * SB) + wave * SB;
        unsigned wg[W], wu[W];
        words<W, true>(a.wg + off, wg);
        words<W, true>(a.wu + off, wu);
        g = kblk<T, W, 0>(wg, yq + wave * 64, yd + wave * 8, ys + wave * 8);
        u = kblk<T, W, 0>(wu, yq + wave * 64, yd + wave * 8, ys + wave * 8);
    } else {
        // 8 Q8_0 blocks of the wave (272 bytes; rows of 2176, 16-byte aligned) as two runs of 4 (136 bytes, 34 words)
        constexpr int W = 34;
        const unsigned long long off = (unsigned long long)row * (kIn / 32 * 34) + wave * 272;
        g = 0.0f, u = 0.0f;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            unsigned wg[W], wu[W];
            words<W, false>(a.sg + off + 136 * h, wg);
            words<W, false>(a.su + off + 136 * h, wu);
            g += q8blks<W, 4>(wg, yq + wave * 64 + 32 * h, yd + wave * 8 + 4 * h);
            u += q8blks<W, 4>(wu, yq + wave * 64 + 32 * h, yd + wave * 8 + 4 * h);
        }
    }
    rg[wave][lane] = g, ru[wave][lane] = u;
    __syncthreads();
    if (wave == 0) {
        float gs = rg[0][lane], us = ru[0][lane];
#pragma unroll
        for (int w = 1; w < 8; ++w) gs += rg[w][lane], us += ru[w][lane];
        float o = gs / (1.0f + expf(-gs)) * us;
        unsigned long long i;
        if (sh) {
            o = o * (1.0f / (1.0f + expf(-a.rg[t])));
            i = (unsigned long long)t * kFf + row;
            a.sact[i] = o;
            (void)twin_value<signed char, 127>(o, twin_amax(o), a.sq + i, a.sd + i / 32, (int)(lane % 32));
        } else {
            i = (unsigned long long)z * kFf + row;
            a.act[i] = o;
            (void)twin_value<signed char, 127>(o, twin_amax(o), a.aq + i, a.ad + i / 32, (int)(lane % 32));
        }
    }
}

template <unsigned T>
__device__ inline void down(const Down& a) {
    constexpr unsigned KM = 8, NQ = kFf / 4, NB = kFf / 32;
    __shared__ int yq[(KM + 1) * NQ], y16[(KM + 1) * NB * 2], y32[(KM + 1) * NB];
    __shared__ float yd[(KM + 1) * NB];
    __shared__ float part[KM + 1][64];
    __shared__ unsigned sid[KM];
    __shared__ float swt[KM];
    const unsigned t = blockIdx.y, k = a.k, j = threadIdx.x / 64, lane = threadIdx.x % 64, o = blockIdx.x * 64 + lane;
    const unsigned long long first = (unsigned long long)t * k;
    if (threadIdx.x < k) sid[threadIdx.x] = a.ids[first + threadIdx.x], swt[threadIdx.x] = a.weights[first + threadIdx.x];
    {
        const int* aq = (const int*)(a.aq + first * kFf);
        const int* sq = (const int*)(a.sq + (unsigned long long)t * kFf);
        for (unsigned i = threadIdx.x; i < (k + 1) * NQ; i += blockDim.x) yq[i] = i < k * NQ ? aq[i] : sq[i - k * NQ];
        for (unsigned i = threadIdx.x; i < (k + 1) * NB; i += blockDim.x) yd[i] = i < k * NB ? a.ad[first * NB + i] : a.sd[(unsigned long long)t * NB + i - k * NB];
        __syncthreads();
        for (unsigned b = threadIdx.x; b < (k + 1) * NB * 2; b += blockDim.x) {
            int s = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) s = __builtin_amdgcn_sdot4(0x01010101, yq[b * 4 + q], s, false);
            y16[b] = s;
        }
        __syncthreads();
        for (unsigned b = threadIdx.x; b < (k + 1) * NB; b += blockDim.x) y32[b] = y16[2 * b] + y16[2 * b + 1];
        __syncthreads();
    }
    float s = 0.0f;
    const int* jq = yq + j * NQ;
    const float* jd = yd + j * NB;
    if (j < k) {
        const unsigned id = sid[j];
        if (id < a.n_expert) {
            if constexpr (T == kQ6) {
                // two superblocks, 420 bytes (4-byte aligned rows): words 0 .. 52, then 52 .. 104 (the second from byte 2)
                constexpr int W = 53;
                const unsigned char* r = a.wd + (unsigned long long)id * a.mat + (unsigned long long)o * 420;
                unsigned w0[W];
                words<W, false>(r, w0);
                s = q6blk<W, 0>(w0, jq, jd, y16 + j * NB * 2);
                unsigned w1[W];
                words<W, false>(r + 208, w1);
                s += q6blk<W, 2>(w1, jq + 64, jd + 8, y16 + j * NB * 2 + 16);
            } else {
                constexpr int W = 44;    // two Q5_K superblocks, 352 bytes (16-byte aligned rows)
                const unsigned char* r = a.wd + (unsigned long long)id * a.mat + (unsigned long long)o * 352;
                unsigned w0[W];
                words<W, true>(r, w0);
                s = kblk<kQ5, W, 0>(w0, jq, jd, y32 + j * NB);
                unsigned w1[W];
                words<W, true>(r + 176, w1);
                s += kblk<kQ5, W, 0>(w1, jq + 64, jd + 8, y32 + j * NB + 8);
            }
        }
    } else {
        // the shared down's row o: 16 Q8_0 blocks, 544 bytes, as four runs of 4 (136 bytes, 34 words)
        constexpr int W = 34;
        const unsigned char* r = a.sw + (unsigned long long)o * 544;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            unsigned w[W];
            words<W, false>(r + 136 * h, w);
            s += q8blks<W, 4>(w, jq + 32 * h, jd + 4 * h);
        }
    }
    part[j][lane] = s;
    __syncthreads();
    if (j == 0) {
        float c = 0.0f;
        for (unsigned e = 0; e < k; ++e)
            if (sid[e] != 0xffffffffu) {
                const float product = swt[e] * part[e][lane];
                c = e == 0 ? product : c + product;
            }
        const float v = a.y0[t * a.y0s + o] + c;
        a.y[(unsigned long long)t * a.nin + o] = v + part[k][lane];
    }
}

} // namespace mi50_rb

extern "C" __global__ void __launch_bounds__(512) llmx_rb_up_q4_k(mi50_rb::Up a) { mi50_rb::up<mi50_rb::kQ4>(a); }
extern "C" __global__ void __launch_bounds__(512) llmx_rb_up_q5_k(mi50_rb::Up a) { mi50_rb::up<mi50_rb::kQ5>(a); }
extern "C" __global__ void __launch_bounds__(576) llmx_rb_down_q5_k(mi50_rb::Down a) { mi50_rb::down<mi50_rb::kQ5>(a); }
extern "C" __global__ void __launch_bounds__(576) llmx_rb_down_q6_k(mi50_rb::Down a) { mi50_rb::down<mi50_rb::kQ6>(a); }

// ---- lv4: Ruby's v4 layout of a K-quant expert stack (repacked at load, backend_core.hpp pack_matrix; kernels below read it) ----
// A unit is a 256-value superblock of Q4_K (36 words) or Q5_K (44), or a 512-value pair of Q6_K superblocks (105 words, 420 bytes:
// the pair keeps words whole). Row group g (64 rows) and unit u hold W 64 words: for quad q < W / 4 the 64 lanes' 16 bytes in
// lane order (1 KB), then each tail word in lane order (256 bytes). Lane l of a wave reading unit u of row 64 g + l reads 16-byte
// words its neighbours' sit beside, so a wave's load is 1 KB of whole lines (tools/mi50/rubymoe.cpp: Q4_K gate/up 20.2 us at one
// row against 27.3 on the file's rows).
namespace mi50_rb {

template <int W>
__device__ __forceinline__ void v4_words(const unsigned char* unit, unsigned lane, unsigned (&w)[W]) {
    constexpr int Q = W / 4;
#pragma unroll
    for (int q = 0; q < Q; ++q) {
        const u32x4 v = ((const GPU_GLOBAL_SPACE u32x4*)(unit + q * 1024))[lane];
        w[4 * q] = v[0], w[4 * q + 1] = v[1], w[4 * q + 2] = v[2], w[4 * q + 3] = v[3];
    }
#pragma unroll
    for (int k = 4 * Q; k < W; ++k) w[k] = ((const GPU_GLOBAL_SPACE unsigned*)(unit + Q * 1024 + (k - 4 * Q) * 256))[lane];
}
template <unsigned T> struct Lv4 { static constexpr int W = T == kQ4 ? 36 : T == kQ5 ? 44 : 105, V = T == kQ6 ? 512 : 256; };
// unit u of row `row` of the stack at m (units a row U)
template <unsigned T>
__device__ __forceinline__ const unsigned char* lv4_unit(const unsigned char* m, unsigned long long row, unsigned u, unsigned U) {
    return m + ((row / 64) * U + u) * (unsigned long long)(Lv4<T>::W * 256);
}
// a unit's dot with twin blocks from yq (8 words a 32), yd, y32 (code sums a 32) and y16 (a 16)
template <unsigned T>
__device__ __forceinline__ float lv4_dot(const unsigned (&w)[Lv4<T>::W], const int* yq, const float* yd, const int* y32, const int* y16) {
    if constexpr (T == kQ6) return q6blk<105, 0>(w, yq, yd, y16) + q6blk<105, 210>(w, yq + 64, yd + 8, y16 + 16);
    else return kblk<T, Lv4<T>::W, 0>(w, yq, yd, y32);
}

// A Q8_0 row's 34-byte block b from its row at r (4-byte aligned): 9 words from the aligned word before it, the scale and the
// 8 code words (lanes of an even b read the block at byte 0 of their words, an odd b at byte 2)
__device__ __forceinline__ float q8_block_dot(const unsigned char* r, unsigned b, const int* yq, float yd) {
    const unsigned off = (b * 34) & 3u;
    const unsigned* p = (const unsigned*)(r + b * 34 - off);
    unsigned w[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) w[i] = ((const GPU_GLOBAL_SPACE unsigned*)p)[i];
    const float d = h2f(off ? w[0] >> 16 : w[0] & 0xFFFFu);
    int dot = 0;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const unsigned v = off ? w[q + 1] : __builtin_amdgcn_alignbyte(w[q + 1], w[q], 2);
        dot = __builtin_amdgcn_sdot4((int)v, yq[q], dot, false);
    }
    return d * yd * (float)dot;
}
__device__ __forceinline__ float wave_total(float v) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    return v;
}
__device__ __forceinline__ float team16_total(float v) {
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    return v;
}

// lv4 gate/up of the decode step: grid (kFf / 64, entries + rows), 512 threads. Routed blocks as up() on lv4 units; a shared
// block's wave w takes gate and up rows 8 w .. 8 w + 7 of its 64, a lane a Q8_0 block of 32 (h 2048 wide: 64 blocks a row).
template <unsigned T>
__device__ inline void upv(const Up& a) {
    __shared__ int yq[kIn / 4], ys[kIn / 32];
    __shared__ float yd[kIn / 32];
    __shared__ float rg[8][64], ru[8][64];
    const unsigned z = blockIdx.y, entries = a.rows * a.k, wave = threadIdx.x / 64, lane = threadIdx.x % 64, row = blockIdx.x * 64 + lane;
    const bool sh = z >= entries;
    const unsigned t = sh ? z - entries : z / a.k, id = sh ? 0u : a.ids[z];
    if (!sh && id >= a.n_expert) return;
    if (!sh) {
        constexpr int W = Lv4<T>::W;
        // the twin staged first: weights loaded before it stay live across its barriers and spill (24 VGPRs at 128)
        stage(a.hq + (unsigned long long)t * kIn, a.hd + (unsigned long long)t * (kIn / 32), kIn, yq, yd, ys, nullptr);
        unsigned wg[W], wu[W];
        v4_words<W>(lv4_unit<T>(a.wg + (unsigned long long)id * a.mat, row, wave, 8), lane, wg);
        v4_words<W>(lv4_unit<T>(a.wu + (unsigned long long)id * a.mat, row, wave, 8), lane, wu);
        rg[wave][lane] = kblk<T, W, 0>(wg, yq + wave * 64, yd + wave * 8, ys + wave * 8);
        ru[wave][lane] = kblk<T, W, 0>(wu, yq + wave * 64, yd + wave * 8, ys + wave * 8);
        __syncthreads();
    } else {
        stage(a.hq + (unsigned long long)t * kIn, a.hd + (unsigned long long)t * (kIn / 32), kIn, yq, yd, ys, nullptr);
        constexpr unsigned RB = kIn / 32 * 34;   // a shared row's bytes
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const unsigned r0 = blockIdx.x * 64 + wave * 8 + i;
            const float g0 = q8_block_dot(a.sg + (unsigned long long)r0 * RB, lane, yq + lane * 8, yd[lane]);
            const float g1 = q8_block_dot(a.sg + (unsigned long long)(r0 + 1) * RB, lane, yq + lane * 8, yd[lane]);
            const float u0 = q8_block_dot(a.su + (unsigned long long)r0 * RB, lane, yq + lane * 8, yd[lane]);
            const float u1 = q8_block_dot(a.su + (unsigned long long)(r0 + 1) * RB, lane, yq + lane * 8, yd[lane]);
            const float sg0 = wave_total(g0), sg1 = wave_total(g1), su0 = wave_total(u0), su1 = wave_total(u1);
            if (lane == 0) rg[0][wave * 8 + i] = sg0, rg[0][wave * 8 + i + 1] = sg1, ru[0][wave * 8 + i] = su0, ru[0][wave * 8 + i + 1] = su1;
        }
        __syncthreads();
    }
    if (wave == 0) {
        float gs = rg[0][lane], us = ru[0][lane];
        if (!sh) {
#pragma unroll
            for (int w = 1; w < 8; ++w) gs += rg[w][lane], us += ru[w][lane];
        }
        float o = gs / (1.0f + expf(-gs)) * us;
        unsigned long long i;
        if (sh) {
            o = o * (1.0f / (1.0f + expf(-a.rg[t])));
            i = (unsigned long long)t * kFf + row;
            a.sact[i] = o;
            (void)twin_value<signed char, 127>(o, twin_amax(o), a.sq + i, a.sd + i / 32, (int)(lane % 32));
        } else {
            i = (unsigned long long)z * kFf + row;
            a.act[i] = o;
            (void)twin_value<signed char, 127>(o, twin_amax(o), a.aq + i, a.ad + i / 32, (int)(lane % 32));
        }
    }
}

// lv4 down of the decode step: grid (nin / 64, rows), 320 threads: wave j < 4 entries j and j + 4 (k <= 8), wave 4 the shared
// down (Q8_0 rows of 512: 16 blocks, a team of 16 lanes a row, four rows a step); the combine is down()'s.
template <unsigned T>
__device__ inline void downv(const Down& a) {
    constexpr unsigned KM = 8, NQ = kFf / 4, NB = kFf / 32;
    __shared__ int yq[(KM + 1) * NQ], y16[(KM + 1) * NB * 2], y32[(KM + 1) * NB];
    __shared__ float yd[(KM + 1) * NB];
    __shared__ float part[KM + 1][64];
    __shared__ unsigned sid[KM];
    __shared__ float swt[KM];
    const unsigned t = blockIdx.y, k = a.k, wave = threadIdx.x / 64, lane = threadIdx.x % 64, o = blockIdx.x * 64 + lane;
    const unsigned long long first = (unsigned long long)t * k;
    if (threadIdx.x < k) sid[threadIdx.x] = a.ids[first + threadIdx.x], swt[threadIdx.x] = a.weights[first + threadIdx.x];
    {
        const int* aq = (const int*)(a.aq + first * kFf);
        const int* sq = (const int*)(a.sq + (unsigned long long)t * kFf);
        for (unsigned i = threadIdx.x; i < (k + 1) * NQ; i += blockDim.x) yq[i] = i < k * NQ ? aq[i] : sq[i - k * NQ];
        for (unsigned i = threadIdx.x; i < (k + 1) * NB; i += blockDim.x) yd[i] = i < k * NB ? a.ad[first * NB + i] : a.sd[(unsigned long long)t * NB + i - k * NB];
        __syncthreads();
        for (unsigned b = threadIdx.x; b < (k + 1) * NB * 2; b += blockDim.x) {
            int s = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) s = __builtin_amdgcn_sdot4(0x01010101, yq[b * 4 + q], s, false);
            y16[b] = s;
        }
        __syncthreads();
        for (unsigned b = threadIdx.x; b < (k + 1) * NB; b += blockDim.x) y32[b] = y16[2 * b] + y16[2 * b + 1];
        __syncthreads();
    }
    if (wave < 4) {
        constexpr int W = Lv4<T>::W;
        constexpr unsigned U = kFf / Lv4<T>::V;
#pragma unroll
        for (unsigned jj = 0; jj < 2; ++jj) {
            const unsigned j = wave + 4 * jj;
            if (j >= k) break;
            const unsigned id = sid[j];
            float s = 0.0f;
            if (id < a.n_expert) {
                const unsigned char* m = a.wd + (unsigned long long)id * a.mat;
#pragma unroll
                for (unsigned u = 0; u < U; ++u) {
                    unsigned w[W];
                    v4_words<W>(lv4_unit<T>(m, o, u, U), lane, w);
                    const unsigned v0 = u * Lv4<T>::V;
                    s += lv4_dot<T>(w, yq + j * NQ + v0 / 4, yd + j * NB + v0 / 32, y32 + j * NB + v0 / 32, y16 + j * NB * 2 + v0 / 16);
                }
            }
            part[j][lane] = s;
        }
    } else {
        // shared down: row o0 + 4 i + team, team = lane / 16, block b = lane % 16
        const unsigned team = lane / 16, b = lane % 16;
        const int* jq = yq + k * NQ;
        const float* jd = yd + k * NB;
#pragma unroll
        for (unsigned i = 0; i < 16; i += 2) {
            const unsigned r0 = blockIdx.x * 64 + 4 * i + team, r1 = r0 + 4;
            const float p0 = team16_total(q8_block_dot(a.sw + (unsigned long long)r0 * 544, b, jq + b * 8, jd[b]));
            const float p1 = team16_total(q8_block_dot(a.sw + (unsigned long long)r1 * 544, b, jq + b * 8, jd[b]));
            if (b == 0) part[k][4 * i + team] = p0, part[k][4 * i + 4 + team] = p1;
        }
    }
    __syncthreads();
    if (wave == 0) {
        float c = 0.0f;
        for (unsigned e = 0; e < k; ++e)
            if (sid[e] != 0xffffffffu) {
                const float product = swt[e] * part[e][lane];
                c = e == 0 ? product : c + product;
            }
        const float v = a.y0[t * a.y0s + o] + c;
        a.y[(unsigned long long)t * a.nin + o] = v + part[k][lane];
    }
}

// lv4 prompt products, an expert's entries grouped (llmx_moe_group's table): grid (output tiles of 64 rows over the projections,
// groups), U waves a block (the units of a row): wave u holds unit u of its lane's row once and takes the group's entries 8 at a
// time, their twins staged; the units' sums add in unit order, so an entry's output is the same in any group.
struct Group {
    const unsigned char* w[2];
    float* y[2];
    unsigned long long nout[2], stride[2];
    const unsigned* tab;
    unsigned long long order0, per;
    const signed char* q;
    const float* d;
    unsigned start1, nproj, nin, pad;
};
template <unsigned T, unsigned U>
__device__ inline void groupv(const Group& a) {
    constexpr unsigned NIN = U * Lv4<T>::V, NQ = NIN / 4, NB = NIN / 32, E = 8;
    __shared__ int yq[E * NQ], y32[E * NB], y16[E * NB * 2];
    __shared__ float yd[E * NB];
    __shared__ float part[E][U][64];
    __shared__ unsigned cols[E], outs[E];
    const unsigned g = blockIdx.y, u = threadIdx.x / 64, lane = threadIdx.x % 64;
    const unsigned expert = a.tab[4 * g], at = a.tab[4 * g + 1], count = a.tab[4 * g + 2];
    if (!count) return;
    const unsigned p = a.nproj > 1 && blockIdx.x >= a.start1 ? 1 : 0, tile = blockIdx.x - (p ? a.start1 : 0);
    const unsigned long long row = (unsigned long long)tile * 64 + lane;
    constexpr int W = Lv4<T>::W;
    unsigned w[W];
    v4_words<W>(lv4_unit<T>(a.w[p] + expert * a.stride[p], row, u, U), lane, w);
    for (unsigned c0 = 0; c0 < count; c0 += E) {
        const unsigned n = count - c0 < E ? count - c0 : E;
        if (threadIdx.x < n) {
            const unsigned e = a.tab[a.order0 + at + c0 + threadIdx.x];
            outs[threadIdx.x] = e;
            cols[threadIdx.x] = (unsigned)(e / a.per);
        }
        __syncthreads();
        for (unsigned i = threadIdx.x; i < n * NQ; i += blockDim.x) yq[i] = ((const int*)(a.q + (unsigned long long)cols[i / NQ] * NIN))[i % NQ];
        for (unsigned i = threadIdx.x; i < n * NB; i += blockDim.x) yd[i] = a.d[(unsigned long long)cols[i / NB] * NB + i % NB];
        __syncthreads();
        for (unsigned b = threadIdx.x; b < n * NB * 2; b += blockDim.x) {
            int s = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) s = __builtin_amdgcn_sdot4(0x01010101, yq[b * 4 + q], s, false);
            y16[b] = s;
        }
        __syncthreads();
        for (unsigned b = threadIdx.x; b < n * NB; b += blockDim.x) y32[b] = y16[2 * b] + y16[2 * b + 1];
        __syncthreads();
        const unsigned v0 = u * Lv4<T>::V;
        for (unsigned e = 0; e < n; ++e)
            part[e][u][lane] = lv4_dot<T>(w, yq + e * NQ + v0 / 4, yd + e * NB + v0 / 32, y32 + e * NB + v0 / 32, y16 + e * NB * 2 + v0 / 16);
        __syncthreads();
        for (unsigned i = threadIdx.x; i < n * 64; i += blockDim.x) {
            const unsigned e = i / 64, l = i % 64;
            float s = part[e][0][l];
#pragma unroll
            for (unsigned v = 1; v < U; ++v) s += part[e][v][l];
            a.y[p][(unsigned long long)outs[e] * a.nout[p] + tile * 64 + l] = s;
        }
        __syncthreads();
    }
}

} // namespace mi50_rb

// The pack: thread (row, unit) moves its W words from the file's row into the unit's lane slots.
extern "C" __global__ void __launch_bounds__(256) llmx_pack_lv4(const unsigned* src, unsigned* dst, unsigned long long rows, unsigned units, unsigned W) {
    const unsigned long long i = (unsigned long long)blockIdx.x * 256 + threadIdx.x;
    if (i >= rows * units) return;
    const unsigned long long r = i / units, u = i % units;
    const unsigned l = (unsigned)(r % 64), Q = W / 4;
    const unsigned* s = src + (r * units + u) * W;
    unsigned* d = dst + ((r / 64) * units + u) * (unsigned long long)W * 64;
    for (unsigned k = 0; k < W; ++k) d[k < 4 * Q ? (k / 4) * 256 + l * 4 + k % 4 : Q * 256 + (k - 4 * Q) * 64 + l] = s[k];
}
extern "C" __global__ void __launch_bounds__(512) llmx_rbv_up_q4_k(mi50_rb::Up a) { mi50_rb::upv<mi50_rb::kQ4>(a); }
extern "C" __global__ void __launch_bounds__(512) llmx_rbv_up_q5_k(mi50_rb::Up a) { mi50_rb::upv<mi50_rb::kQ5>(a); }
extern "C" __global__ void __launch_bounds__(320) llmx_rbv_down_q5_k(mi50_rb::Down a) { mi50_rb::downv<mi50_rb::kQ5>(a); }
extern "C" __global__ void __launch_bounds__(320) llmx_rbv_down_q6_k(mi50_rb::Down a) { mi50_rb::downv<mi50_rb::kQ6>(a); }
extern "C" __global__ void __launch_bounds__(512) llmx_lv4g_q4_k(mi50_rb::Group a) { mi50_rb::groupv<mi50_rb::kQ4, 8>(a); }
extern "C" __global__ void __launch_bounds__(512) llmx_lv4g_q5_k(mi50_rb::Group a) { mi50_rb::groupv<mi50_rb::kQ5, 8>(a); }
extern "C" __global__ void __launch_bounds__(128) llmx_lv4g_q5_k_512(mi50_rb::Group a) { mi50_rb::groupv<mi50_rb::kQ5, 2>(a); }
extern "C" __global__ void __launch_bounds__(64) llmx_lv4g_q6_k_512(mi50_rb::Group a) { mi50_rb::groupv<mi50_rb::kQ6, 1>(a); }
