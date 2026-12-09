// rubymoe: Ruby-style MoE gate/up (a lane a row, a wave a 256-value superblock, 8 waves a block over K = 2048) for Q4_K experts,
// reading the weights in GGUF's own layout (raw: lane l reads row l's 144-byte block, rows 1152 bytes apart) against Ruby's v4
// layout (lanes' 16-byte words adjacent), back-to-back launches over random experts so nothing stays in L2.
// hipcc -O3 --offload-arch=gfx906 rubymoe.cpp -o rubymoe && ./rubymoe [rows=1]
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <random>

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("%s: %s\n", #x, hipGetErrorString(e)); exit(1); } } while (0)

constexpr int E = 2048, F = 512, NE = 256, K = 8, W = 36, SB = 144, NSB = E / 256;
constexpr size_t ROW = (size_t) NSB * SB, MAT = ROW * F;   // a row's bytes, an expert matrix's bytes

typedef uint32_t u4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint32_t rd32(const uint32_t (&w)[W], int B) {
    return B % 4 == 0 ? w[B / 4] : __builtin_amdgcn_alignbyte(w[B / 4 + 1], w[B / 4], B % 4);
}
__device__ __forceinline__ uint32_t rd8(const uint32_t (&w)[W], int B) { return (w[B / 4] >> (8 * (B % 4))) & 0xFFu; }
__device__ __forceinline__ float h2f(uint32_t h) { return (float) __builtin_bit_cast(_Float16, (uint16_t) h); }

// y: 8 q8_1 blocks of 9 ints (ds, 8 words) for this superblock, ysum their sums
__device__ __forceinline__ float q4k(const uint32_t (&w)[W], const int* yb, const int* ysum) {
    const float d = h2f(w[0] & 0xFFFF), dmin = h2f(w[0] >> 16);
    float sd = 0.f, sm = 0.f;
#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const int j = ib / 2, sub = ib % 2;
        int sc, m;
        if (ib < 4) { sc = rd8(w, 4 + ib) & 63; m = rd8(w, 8 + ib) & 63; }
        else { sc = (rd8(w, 8 + ib) & 0xF) | ((rd8(w, ib) >> 6) << 4); m = (rd8(w, 8 + ib) >> 4) | ((rd8(w, 4 + ib) >> 6) << 4); }
        int dot = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) dot = __builtin_amdgcn_sdot4((int) ((w[4 + 8 * j + k] >> (4 * sub)) & 0x0F0F0F0Fu), yb[ib * 9 + 1 + k], dot, false);
        const float d8 = h2f((uint32_t) yb[ib * 9] & 0xFFFF);
        sd += d8 * (float) (dot * sc);
        sm += d8 * (float) (ysum[ib] * m);
    }
    return d * sd - dmin * sm;
}

template <bool V4, bool NT>
__device__ __forceinline__ void load(const uint8_t* mat, int rg, int sb, int lane, uint32_t (&w)[W]) {
    if (V4) {   // v4: row group rg, superblock sb: 9 quads of 64 lanes x 16 bytes
        const uint8_t* p = mat + ((size_t) rg * NSB + sb) * W * 256;
#pragma unroll
        for (int q = 0; q < W / 4; ++q) {
            const u4 v = __builtin_nontemporal_load((const u4*) (p + q * 1024) + lane);
            w[4 * q] = v.x; w[4 * q + 1] = v.y; w[4 * q + 2] = v.z; w[4 * q + 3] = v.w;
        }
    } else {    // raw: row rg 64 + lane, its superblock sb
        const u4* p = (const u4*) (mat + (size_t) (rg * 64 + lane) * ROW + (size_t) sb * SB);
#pragma unroll
        for (int q = 0; q < W / 4; ++q) {
            const u4 v = NT ? __builtin_nontemporal_load(p + q) : p[q];
            w[4 * q] = v.x; w[4 * q + 1] = v.y; w[4 * q + 2] = v.z; w[4 * q + 3] = v.w;
        }
    }
}

// grid (F / 64, rows K), block 512: block (rg, z) gate and up rows rg 64 .. + 63 of expert ids[z] for token z / K
template <bool V4, bool NT>
__global__ void __launch_bounds__(512) gu(const uint8_t* Wg, const uint8_t* Wu, const int* ids, const int* y, float* out) {
    __shared__ int yi[E / 32 * 9], ysum[E / 32];
    __shared__ float rg_[8][64], ru[8][64];
    const int z = blockIdx.y, t = z / K, tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
    for (int i = tid; i < E / 32 * 9; i += 512) yi[i] = y[t * (E / 32 * 9) + i];
    __syncthreads();
    for (int b = tid; b < E / 32; b += 512) {
        int s = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) s = __builtin_amdgcn_sdot4(0x01010101, yi[b * 9 + 1 + k], s, false);
        ysum[b] = s;
    }
    __syncthreads();
    const size_t off = (size_t) ids[z] * MAT;
    uint32_t wg[W], wu[W];
    load<V4, NT>(Wg + off, blockIdx.x, wave, lane, wg);
    load<V4, NT>(Wu + off, blockIdx.x, wave, lane, wu);
    const float ag = q4k(wg, yi + wave * 8 * 9, ysum + wave * 8), au = q4k(wu, yi + wave * 8 * 9, ysum + wave * 8);
    rg_[wave][lane] = ag; ru[wave][lane] = au;
    __syncthreads();
    if (wave == 0) {
        float g = 0.f, u = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) { g += rg_[k][lane]; u += ru[k][lane]; }
        out[(size_t) z * F + blockIdx.x * 64 + lane] = g / (1.f + expf(-g)) * u;
    }
}

int main(int argc, char** argv) {
    const int rows = argc > 1 ? atoi(argv[1]) : 1, iters = 400;
    std::mt19937 rng(1);
    std::vector<uint8_t> h(MAT * NE);
    for (size_t i = 0; i < h.size(); i += 4) { uint32_t v = rng(); std::memcpy(&h[i], &v, 4); }
    for (size_t r = 0; r < (size_t) NE * F * NSB; ++r) { h[r * SB] = 0; h[r * SB + 1] = 0x20; h[r * SB + 2] = 0; h[r * SB + 3] = 0x20; }   // d, dmin = 2^-7
    uint8_t *Wg, *Wu; int *ids, *y; float* out;
    CK(hipMalloc(&Wg, h.size())); CK(hipMalloc(&Wu, h.size()));
    CK(hipMemcpy(Wg, h.data(), h.size(), hipMemcpyHostToDevice)); CK(hipMemcpy(Wu, h.data(), h.size(), hipMemcpyHostToDevice));
    std::vector<int> hid((size_t) iters * rows * K);
    for (auto& v : hid) v = rng() % NE;
    CK(hipMalloc(&ids, hid.size() * 4)); CK(hipMemcpy(ids, hid.data(), hid.size() * 4, hipMemcpyHostToDevice));
    std::vector<int> hy((size_t) rows * E / 32 * 9);
    for (size_t i = 0; i < hy.size(); ++i) hy[i] = i % 9 == 0 ? 0x2000 : (int) rng();
    CK(hipMalloc(&y, hy.size() * 4)); CK(hipMemcpy(y, hy.data(), hy.size() * 4, hipMemcpyHostToDevice));
    CK(hipMalloc(&out, (size_t) rows * K * F * 4));
    hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    for (int pass = 0; pass < 3; ++pass)
        for (int v4 = 0; v4 < 3; ++v4) {
            auto kern = v4 == 0 ? gu<false, true> : v4 == 1 ? gu<false, false> : gu<true, true>;
            for (int i = 0; i < 50; ++i) kern<<<dim3(F / 64, rows * K), 512>>>(Wg, Wu, ids + (size_t) (i % iters) * rows * K, y, out);
            CK(hipEventRecord(a));
            for (int i = 0; i < iters; ++i) kern<<<dim3(F / 64, rows * K), 512>>>(Wg, Wu, ids + (size_t) i * rows * K, y, out);
            CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
            float ms; CK(hipEventElapsedTime(&ms, a, b));
            const double us = ms * 1e3 / iters, bytes = 2.0 * rows * K * MAT;
            printf("rows %d %s: %.2f us a launch, %.0f GB/s\n", rows, v4 == 0 ? "raw nontemporal" : v4 == 1 ? "raw plain      " : "v4 nontemporal ", us, bytes / us / 1e3);
        }
    return 0;
}
