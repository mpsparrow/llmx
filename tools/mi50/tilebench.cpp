// tilebench: a Q8_0 prompt tile (TileCall, int8 twin, row after row) outside the engine, against a CPU check and optionally
// a second kernel bit for bit. Weights cycle over sets larger than L2 so each launch reads them from DRAM.
//   tilebench <rows> <nout> <nin> <module> <kernel> <outs a block> [<module B> <kernel B> <outs a block B> [rows a block B]]
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); std::exit(1); } } while (0)

constexpr unsigned kTileProj = 6;
struct TileCall {
    const unsigned char* w[kTileProj];
    float* y[kTileProj];
    unsigned long long nout[kTileProj];
    unsigned start[kTileProj];
    unsigned nproj;
    unsigned long long nin, nrows;
    int add;
    unsigned kper, parts;
    float* partials;
    unsigned xrow, xblock;
    const void* xs;
    const float* f[kTileProj];
};
struct Args { TileCall c; const signed char* q; const float* dx; };
constexpr int SETS = 3;

static hipFunction_t load(const char* mod, const char* name) {
    hipModule_t m; CK(hipModuleLoad(&m, mod));
    hipFunction_t f; CK(hipModuleGetFunction(&f, m, name));
    return f;
}
static float h2f(unsigned short h) {
    const unsigned s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v = e == 0 ? std::ldexp((float)m, -24) : std::ldexp((float)(m | 1024), (int)e - 25);
    return s ? -v : v;
}
int main(int argc, char** argv) {
    if (argc < 7) { std::fprintf(stderr, "tilebench <rows> <nout> <nin> <module> <kernel> <outs a block> [<module B> <kernel B> <outs B> [rows B]]\n"); return 2; }
    const unsigned long long rows = std::strtoull(argv[1], nullptr, 10), nout = std::strtoull(argv[2], nullptr, 10), nin = std::strtoull(argv[3], nullptr, 10);
    const unsigned long long nb = nin / 32, rb = nb * 34;
    std::mt19937 g(7);
    std::vector<unsigned char> w(nout * rb * SETS + 64);
    for (unsigned long long b = 0; b < nout * nb * SETS; ++b) {
        unsigned char* p = &w[b * 34];
        const unsigned short d = (unsigned short)(0x1c00 + g() % 0x400);
        std::memcpy(p, &d, 2);
        for (int i = 0; i < 32; ++i) p[2 + i] = (unsigned char)(signed char)((int)(g() % 255) - 127);
    }
    std::vector<signed char> xq(rows * nin);
    std::vector<float> xd(rows * nb);
    for (auto& v : xq) v = (signed char)((int)(g() % 255) - 127);
    for (auto& v : xd) v = 0.01f + (float)(g() % 1000) * 1e-5f;
    unsigned char* dw; signed char* dq; float *ddx, *dy;
    CK(hipMalloc(&dw, w.size())); CK(hipMalloc(&dq, xq.size())); CK(hipMalloc(&ddx, xd.size() * 4)); CK(hipMalloc(&dy, rows * nout * 4 * 2));
    CK(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
    CK(hipMemcpy(dq, xq.data(), xq.size(), hipMemcpyHostToDevice));
    CK(hipMemcpy(ddx, xd.data(), xd.size() * 4, hipMemcpyHostToDevice));
    const auto args = [&](int set, float* y) {
        Args a{};
        a.c.w[0] = dw + (size_t)set * nout * rb; a.c.y[0] = y; a.c.nout[0] = nout; a.c.start[0] = 0; a.c.nproj = 1;
        a.c.nin = nin; a.c.nrows = rows; a.c.add = 0; a.c.kper = (unsigned)nb; a.c.parts = 1; a.c.xrow = (unsigned)nb; a.c.xblock = 1;
        a.q = dq; a.dx = ddx;
        return a;
    };
    const auto launch = [&](hipFunction_t f, unsigned per, unsigned trows, Args a) {
        size_t sz = sizeof(a);
        void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &a, HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz, HIP_LAUNCH_PARAM_END};
        CK(hipModuleLaunchKernel(f, (unsigned)((nout + per - 1) / per), (unsigned)((rows + trows - 1) / trows), 1, 256, 1, 1, 0, nullptr, nullptr, cfg));
    };
    const auto run = [&](hipFunction_t f, unsigned per, unsigned trows, float* y) {
        CK(hipMemset(y, 0, rows * nout * 4));
        launch(f, per, trows, args(0, y)); CK(hipDeviceSynchronize());
        std::vector<float> out(rows * nout);
        CK(hipMemcpy(out.data(), y, out.size() * 4, hipMemcpyDeviceToHost));
        return out;
    };
    const auto time = [&](hipFunction_t f, unsigned per, unsigned trows) {
        for (int i = 0; i < 5; ++i) launch(f, per, trows, args(i % SETS, dy));
        hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
        const int it = 30;
        CK(hipEventRecord(e0));
        for (int i = 0; i < it; ++i) launch(f, per, trows, args(i % SETS, dy));
        CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
        float ms; CK(hipEventElapsedTime(&ms, e0, e1));
        return 1e3 * ms / it;
    };
    hipFunction_t fa = load(argv[4], argv[5]);
    const unsigned pa = (unsigned)std::atoi(argv[6]);
    const std::vector<float> A = run(fa, pa, 64, dy);
    double worst = 0;
    for (unsigned long long r = 0; r < rows; r += rows / 7 + 1)
        for (unsigned long long o = 0; o < nout; o += nout / 97 + 1) {
            double s = 0, mag = 0;
            for (unsigned long long b = 0; b < nb; ++b) {
                const unsigned char* p = &w[(o * nb + b) * 34];
                const double d = h2f((unsigned short)(p[0] | (p[1] << 8)));
                long long is = 0;
                for (int i = 0; i < 32; ++i) is += (long long)(signed char)p[2 + i] * xq[r * nin + b * 32 + i];
                s += d * xd[r * nb + b] * (double)is, mag += std::fabs(d * xd[r * nb + b] * (double)is);
            }
            worst = std::max(worst, std::fabs(A[r * nout + o] - s) / (mag + 1e-30));
        }
    const double us = time(fa, pa, 64), ops = 2.0 * rows * nout * nin;
    std::printf("%-28s %7.1f us  %5.1f TOPS  worst error / magnitude %.2g\n", argv[5], us, ops / us / 1e6, worst);
    if (argc >= 10) {
        hipFunction_t fb = load(argv[7], argv[8]);
        const unsigned pb = (unsigned)std::atoi(argv[9]), rbk = argc >= 11 ? (unsigned)std::atoi(argv[10]) : 64;
        const std::vector<float> B = run(fb, pb, rbk, dy + rows * nout);
        size_t diff = 0;
        double wb = 0;
        for (size_t i = 0; i < A.size(); ++i) {
            diff += std::memcmp(&A[i], &B[i], 4) != 0;
            wb = std::max(wb, (double)std::fabs(A[i] - B[i]) / (std::fabs(A[i]) + 1e-3));
        }
        const double ub = time(fb, pb, rbk);
        std::printf("%-28s %7.1f us  %5.1f TOPS  %zu of %zu differ in bits (largest relative %.2g)\n", argv[8], ub, ops / ub / 1e6, diff, A.size(), wb);
    }
    return 0;
}
