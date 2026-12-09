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
