// q8bench: Q8_0 rows against an int8 twin (one column), outside the engine: llmx's compiled row kernels taken straight from a
// built module (build/generated/rocm/int16dot.hipfb) against our own, with a CPU check and a bit-for-bit comparison.
//   q8bench <rows> <nin> <module A> <kernel A> <grid A> [<module B> <kernel B> <grid B>]
// Kernels take the row-call signature (RowCall, q, dx, nin, ncols, add) and 256-thread blocks; QB_READ=1 also times a plain
// coalesced read of the matrix (q8k.gpu, q8_read) for the ceiling.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); std::exit(1); } } while (0)

struct RowCall {
    const unsigned char* w[3]; float* y[3]; unsigned long long nout[3], start[2], total; unsigned nproj, cluster; const float* f[3];
};
static_assert(sizeof(RowCall) == 128, "RowCall");
struct Args { RowCall c; const signed char* q; const float* dx; unsigned long long nin; int ncols, add; };
static_assert(sizeof(Args) == 160, "Args");
constexpr int SETS = 6;   // weight sets cycled so each launch reads from DRAM (6 x 8.9 MB > the 4 MB L2)

static hipFunction_t load(const char* mod, const char* name) {
    hipModule_t m; CK(hipModuleLoad(&m, mod));
    hipFunction_t f; CK(hipModuleGetFunction(&f, m, name));
    return f;
}
static void launch(hipFunction_t f, unsigned grid, Args a) {
    size_t sz = sizeof(a);
    void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &a, HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz, HIP_LAUNCH_PARAM_END};
    CK(hipModuleLaunchKernel(f, grid, 1, 1, 256, 1, 1, 0, nullptr, nullptr, cfg));
}
static float h2f(unsigned short h) {
    const unsigned s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v = e == 0 ? std::ldexp((float)m, -24) : std::ldexp((float)(m | 1024), (int)e - 25);
    return s ? -v : v;
}
int main(int argc, char** argv) {
    if (argc < 6) { std::fprintf(stderr, "q8bench <rows> <nin> <module> <kernel> <grid> [<module B> <kernel B> <grid B>]\n"); return 2; }
    const unsigned long long rows = std::strtoull(argv[1], nullptr, 10), nin = std::strtoull(argv[2], nullptr, 10), nb = nin / 32, rb = nb * 34;
    std::mt19937 g(11);
    std::vector<unsigned char> w(rows * rb * SETS);
    for (unsigned long long b = 0; b < rows * nb * SETS; ++b) {
        unsigned char* p = &w[b * 34];
        const unsigned short d = (unsigned short)(0x1c00 + g() % 0x400);
        std::memcpy(p, &d, 2);
        for (int i = 0; i < 32; ++i) p[2 + i] = (unsigned char)(signed char)((int)(g() % 255) - 127);
    }
    std::vector<signed char> xq(nin);
    std::vector<float> xd(nb);
    for (auto& v : xq) v = (signed char)((int)(g() % 255) - 127);
    for (auto& v : xd) v = 0.01f + (float)(g() % 1000) * 1e-5f;
    unsigned char* dw; signed char* dq; float *ddx, *dy;
    CK(hipMalloc(&dw, w.size())); CK(hipMalloc(&dq, nin)); CK(hipMalloc(&ddx, nb * 4)); CK(hipMalloc(&dy, rows * 4 * 2));
    CK(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
    CK(hipMemcpy(dq, xq.data(), nin, hipMemcpyHostToDevice));
    CK(hipMemcpy(ddx, xd.data(), nb * 4, hipMemcpyHostToDevice));
    const auto args = [&](int set, float* y) {
        Args a{};
        a.c.w[0] = dw + (size_t)set * rows * rb; a.c.y[0] = y; a.c.nout[0] = rows; a.c.total = rows; a.c.nproj = 1; a.c.cluster = 64;
        a.q = dq; a.dx = ddx; a.nin = nin; a.ncols = 1; a.add = 0;
        return a;
    };
    const auto run = [&](hipFunction_t f, unsigned grid, float* y) {
        launch(f, grid, args(0, y)); CK(hipDeviceSynchronize());
        std::vector<float> out(rows);
        CK(hipMemcpy(out.data(), y, rows * 4, hipMemcpyDeviceToHost));
        return out;
    };
    const auto time = [&](hipFunction_t f, unsigned grid) {
        for (int i = 0; i < 20; ++i) launch(f, grid, args(i % SETS, dy));
        hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
        const int it = 600;
        CK(hipEventRecord(e0));
        for (int i = 0; i < it; ++i) launch(f, grid, args(i % SETS, dy));
        CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
        float ms; CK(hipEventElapsedTime(&ms, e0, e1));
        return 1e3 * ms / it;
    };
    hipFunction_t fa = load(argv[3], argv[4]);
    const unsigned ga = (unsigned)std::atoi(argv[5]);
    const std::vector<float> A = run(fa, ga, dy);
    double worst = 0;
    for (unsigned long long r = 0; r < rows; r += rows / 211 + 1) {
        double s = 0, mag = 0;
        for (unsigned long long b = 0; b < nb; ++b) {
            const unsigned char* p = &w[(r * nb + b) * 34];
            const double d = h2f((unsigned short)(p[0] | (p[1] << 8)));
            for (int i = 0; i < 32; ++i) {
                const double t = d * (signed char)p[2 + i] * xq[b * 32 + i] * xd[b];
                s += t, mag += std::fabs(t);
            }
        }
        worst = std::max(worst, std::fabs(A[r] - s) / (mag + 1e-30));
    }
    const double us = time(fa, ga);
    std::printf("%-26s grid %5u: %7.2f us, %4.0f GB/s, worst error / magnitude %.2g\n", argv[4], ga, us, rows * rb / us / 1e3, worst);
    if (argc >= 9) {
        hipFunction_t fb = load(argv[6], argv[7]);
        const unsigned gb = (unsigned)std::atoi(argv[8]);
        const std::vector<float> B = run(fb, gb, dy + rows);
        size_t diff = 0;
        for (unsigned long long r = 0; r < rows; ++r) diff += std::memcmp(&A[r], &B[r], 4) != 0;
        const double ub = time(fb, gb);
        std::printf("%-26s grid %5u: %7.2f us, %4.0f GB/s, %zu of %llu rows differ from %s in bits\n", argv[7], gb, ub, rows * rb / ub / 1e3, diff, rows, argv[4]);
    }
    return 0;
}
