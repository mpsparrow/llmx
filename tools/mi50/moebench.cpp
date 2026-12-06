// moebench: an MoE step's routed gate/up rows (8 experts x 1024 rows x 2048, Q4_K or Q5_K) on one GPU outside the engine,
// checked against a CPU dequantization and timed with the weights rotated over 4 sets (no cache reuse).
//   moebench <module> <kernel> <q4|q5> [iters]
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); std::exit(1); } } while (0)

constexpr unsigned NE = 8, FF = 512, K = 2048, SETS = 4, NALL = 256;
static bool g_spread = false;   // MOE_SPREAD: 8 random experts of 256 a call
static float h2f(uint16_t h) { _Float16 x; std::memcpy(&x, &h, 2); return (float)x; }
static uint16_t f2h(float f) { _Float16 x = (_Float16)f; uint16_t u; std::memcpy(&u, &x, 2); return u; }
static void scale_min(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
// One superblock's 256 values (ggml dequantize_row_q4_K / q5_K).
static void deq(bool q5, const uint8_t* b, float* out) {
    const float d = h2f(b[0] | b[1] << 8), dmin = h2f(b[2] | b[3] << 8);
    const uint8_t* sc = b + 4;
    const uint8_t* qh = b + 16;
    const uint8_t* qs = b + (q5 ? 48 : 16);
    for (int g = 0; g < 4; ++g)
        for (int hi = 0; hi < 2; ++hi) {
            int s, m;
            scale_min(2 * g + hi, sc, s, m);
            for (int l = 0; l < 32; ++l) {
                int q = hi ? qs[32 * g + l] >> 4 : qs[32 * g + l] & 0xF;
                if (q5) q += ((qh[l] >> (2 * g + hi)) & 1) << 4;
                out[64 * g + 32 * hi + l] = d * s * q - dmin * m;
            }
        }
}

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const bool q5 = std::string(argv[3]) == "q5";
    g_spread = std::getenv("MOE_SPREAD") != nullptr;
    const int iters = argc > 4 ? std::atoi(argv[4]) : 500;
    const size_t SBB = q5 ? 176 : 144, RB = SBB * 8, MAT = size_t(g_spread ? NALL : NE) * FF * RB;   // a row, one tensor
    const unsigned sets = g_spread ? 1 : SETS;
    std::mt19937 g(5);
    std::uniform_int_distribution<int> byte(0, 255);
    std::normal_distribution<float> n(0.0f, 1.0f);
    std::vector<uint8_t> w(2 * MAT * sets);
    for (size_t sb = 0; sb < w.size() / SBB; ++sb) {
        uint8_t* b = &w[sb * SBB];
        for (size_t i = 0; i < SBB; ++i) b[i] = (uint8_t)byte(g);
        const uint16_t d = f2h(0.001f + 0.002f * std::fabs(n(g))), dm = f2h(0.001f * std::fabs(n(g)));
        std::memcpy(b, &d, 2);
        std::memcpy(b + 2, &dm, 2);
    }
    // the activation and its block-int8 twin
    std::vector<float> x(K), xd(K / 32);
    std::vector<int8_t> xq(K);
    for (auto& v : x) v = n(g);
    for (unsigned b = 0; b < K / 32; ++b) {
        float am = 0;
        for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(x[b * 32 + i]));
        xd[b] = am / 127.0f;
        for (int i = 0; i < 32; ++i) xq[b * 32 + i] = (int8_t)std::lround(x[b * 32 + i] / xd[b]);
    }
    uint8_t* dw; int8_t* dxq; float *dxd, *dy;
    CK(hipMalloc(&dw, w.size()));
    CK(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
    CK(hipMalloc(&dxq, K)); CK(hipMemcpy(dxq, xq.data(), K, hipMemcpyHostToDevice));
    CK(hipMalloc(&dxd, K / 32 * 4)); CK(hipMemcpy(dxd, xd.data(), K / 32 * 4, hipMemcpyHostToDevice));
    CK(hipMalloc(&dy, NE * 2 * FF * 4));
    hipModule_t mod; hipFunction_t f;
    CK(hipModuleLoad(&mod, argv[1]));
    CK(hipModuleGetFunction(&f, mod, argv[2]));
    // design B kernels (names with _b_) take the act outputs and slice counters too, on a grid of 2 ff / 16 blocks an entry
    const bool isb = std::string(argv[2]).find("_b_") != std::string::npos;
    float* dact; int8_t* daq; float* dad; unsigned* dcnt;
    CK(hipMalloc(&dact, NE * FF * 4)); CK(hipMalloc(&daq, NE * FF)); CK(hipMalloc(&dad, NE * FF / 32 * 4));
    CK(hipMalloc(&dcnt, 4096)); CK(hipMemset(dcnt, 0, 4096));
    // spread: 1024 calls' worth of 8 distinct random experts of 256; call i reads list i % 1024 (list 0 for the check)
    std::vector<unsigned> idl(1024 * NE);
    for (unsigned c = 0; c < 1024; ++c) {
        std::vector<unsigned> perm(NALL);
        for (unsigned i = 0; i < NALL; ++i) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), g);
        for (unsigned e = 0; e < NE; ++e) idl[c * NE + e] = c == 0 ? e : perm[e];
    }
    unsigned* dids;
    CK(hipMalloc(&dids, idl.size() * 4));
    CK(hipMemcpy(dids, idl.data(), idl.size() * 4, hipMemcpyHostToDevice));
    unsigned callno = 0;
    const auto launch = [&](unsigned set) {
        const unsigned* ids = g_spread ? dids + (callno++ % 1024) * NE : nullptr;
        if (g_spread) set = 0;
        struct { const uint8_t* g; const uint8_t* u; const int8_t* xq; const float* xd; float* y; unsigned ff; float* act; int8_t* aq; float* ad; unsigned* cnt; const unsigned* ids; }
            a{dw + set * 2 * MAT, dw + set * 2 * MAT + MAT, dxq, dxd, dy, FF, dact, daq, dad, dcnt, ids};
        size_t sz = isb ? sizeof(a) : 48;
        void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &a, HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz, HIP_LAUNCH_PARAM_END};
        const unsigned rb = std::string(argv[2]).find("_k4_") != std::string::npos ? 32 : 16;   // rows a block of the B/C designs
        CK(hipModuleLaunchKernel(f, NE, isb ? 2 * FF / rb : FF / 32, 1, 256, 1, 1, 0, nullptr, nullptr, cfg));
    };
    // check set 0 against the CPU
    launch(0);
    CK(hipDeviceSynchronize());
    std::vector<float> y(NE * 2 * FF);
    CK(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost));
    double maxrel = 0, maxa = 0;
    std::vector<float> row(K);
    for (unsigned e = 0; e < NE; ++e)
        for (unsigned r = 0; r < 2 * FF; ++r) {
            const uint8_t* rp = &w[(r < FF ? 0 : MAT) + (size_t(e) * FF + r % FF) * RB];
            for (int sb = 0; sb < 8; ++sb) deq(q5, rp + sb * SBB, &row[sb * 256]);
            double ref = 0, mag = 0;
            for (unsigned k = 0; k < K; ++k) ref += (double)row[k] * xq[k] * xd[k / 32], mag += std::fabs((double)row[k] * xq[k] * xd[k / 32]);
            const double got = y[e * 2 * FF + r];
            maxrel = std::max(maxrel, std::fabs(got - ref) / (mag + 1e-9));
            maxa = std::max(maxa, std::fabs(ref));
        }
    std::printf("%s: max |ref| %.4g, max error / sum|terms| %.3g %s\n", argv[2], maxa, maxrel, maxrel < 1e-5 ? "OK" : "WRONG");
    for (int i = 0; i < 20; ++i) launch(i % SETS);
    hipEvent_t a, b;
    CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    CK(hipEventRecord(a));
    for (int i = 0; i < iters; ++i) launch(i % SETS);
    CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
    float ms; CK(hipEventElapsedTime(&ms, a, b));
    const double us = 1e3 * ms / iters;
    std::printf("%s: %.2f us a call, %.0f GB/s of %.1f MB\n", argv[2], us, 2 * MAT / us / 1e3, 2 * MAT / 1e6);
    return 0;
}
