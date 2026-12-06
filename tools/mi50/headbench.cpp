// headbench: Q6_K rows at a 2048-value width against an int8 twin (the LM head's shape), outside the engine.
//   headbench <module> <kernel> <cols> [rows] [grid]   times the kernel, checks it against a CPU sum, and
//   HB_BITS=<kernel at 1 column>: checks every column of the run has the 1-column kernel's bits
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
constexpr unsigned K = 2048, KB = K / 256, XB = K / 32, BB = 210;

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
    if (argc < 4) { std::fprintf(stderr, "headbench <module> <kernel> <cols> [rows] [grid]\n"); return 2; }
    const int cols = std::atoi(argv[3]);
    const unsigned long long rows = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 248320ull;
    const unsigned grid = argc > 5 ? (unsigned)std::atoi(argv[5]) : 480;
    std::mt19937 g(7);
    std::vector<unsigned char> w(rows * KB * BB);
    for (unsigned long long r = 0; r < rows * KB; ++r) {
        unsigned char* b = &w[r * BB];
        for (int i = 0; i < 192; ++i) b[i] = (unsigned char)g();
        for (int i = 0; i < 16; ++i) b[192 + i] = (unsigned char)(signed char)((int)(g() % 128) - 64);
        const unsigned short d = (unsigned short)(0x1800 + g() % 0x400);   // ~1e-4..2e-4
        std::memcpy(b + 208, &d, 2);
    }
    std::vector<signed char> xq((size_t)cols * K);
    std::vector<float> xd((size_t)cols * XB);
    for (auto& v : xq) v = (signed char)((int)(g() % 255) - 127);
    for (auto& v : xd) v = 0.01f + (float)(g() % 1000) * 1e-5f;
    unsigned char* dw; signed char* dq; float *ddx, *dy;
    CK(hipMalloc(&dw, w.size())); CK(hipMalloc(&dq, xq.size())); CK(hipMalloc(&ddx, xd.size() * 4)); CK(hipMalloc(&dy, rows * cols * 4));
    CK(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
    CK(hipMemcpy(dq, xq.data(), xq.size(), hipMemcpyHostToDevice));
    CK(hipMemcpy(ddx, xd.data(), xd.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemset(dy, 0, rows * cols * 4));
    Args a{};
    a.c.w[0] = dw; a.c.y[0] = dy; a.c.nout[0] = rows; a.c.total = rows; a.c.nproj = 1; a.c.cluster = 64;
    a.q = dq; a.dx = ddx; a.nin = K; a.ncols = cols; a.add = 0;
    hipFunction_t f = load(argv[1], argv[2]);
    launch(f, grid, a); CK(hipDeviceSynchronize());
    std::vector<float> y(rows * cols);
    CK(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost));
    // CPU check on a sample of rows
    double worst = 0;
    for (unsigned long long r = 0; r < rows; r += rows / 997 + 1)
        for (int c = 0; c < cols; ++c) {
            double s = 0, mag = 0;
            for (unsigned kb = 0; kb < KB; ++kb) {
                const unsigned char* b = &w[(r * KB + kb) * BB];
                const double d = h2f((unsigned short)(b[208] | (b[209] << 8)));
                for (int nn = 0; nn < 2; ++nn)
                    for (int l = 0; l < 32; ++l)
                        for (int qq = 0; qq < 4; ++qq) {
                            const unsigned char lq = b[64 * nn + l + 32 * (qq & 1)];
                            const int lo = (qq >> 1) ? lq >> 4 : lq & 15, hi = (b[128 + 32 * nn + l] >> (2 * qq)) & 3;
                            const int v = (lo | (hi << 4)) - 32;
                            const int sc = (signed char)b[192 + 8 * nn + l / 16 + 2 * qq];
                            const unsigned idx = kb * 256 + 128 * nn + 32 * qq + l;
                            const double t = d * sc * v * xq[c * K + idx] * xd[c * XB + idx / 32];
                            s += t, mag += std::fabs(t);
                        }
            }
            const double e = std::fabs(y[c * rows + r] - s) / (mag + 1e-30);
            if (e > worst) worst = e;
        }
    std::printf("%s cols %d: worst error / magnitude %.3g\n", argv[2], cols, worst);
    if (const char* b = std::getenv("HB_BITS")) {
        hipFunction_t f1 = load(argv[1], b);
        float* dy1; CK(hipMalloc(&dy1, rows * 4));
        size_t diff = 0;
        for (int c = 0; c < cols; ++c) {
            Args a1 = a; a1.c.y[0] = dy1; a1.q = dq + (size_t)c * K; a1.dx = ddx + (size_t)c * XB; a1.ncols = 1;
            launch(f1, grid, a1); CK(hipDeviceSynchronize());
            std::vector<float> y1(rows);
            CK(hipMemcpy(y1.data(), dy1, rows * 4, hipMemcpyDeviceToHost));
            diff += rows - (size_t)std::count_if(y1.begin(), y1.end(), [&, i = (size_t)0](float v) mutable { return std::memcmp(&v, &y[c * rows + i++], 4) == 0; });
        }
        std::printf("bits against %s: %zu of %llu values differ\n", b, diff, rows * cols);
    }
    for (int i = 0; i < 5; ++i) launch(f, grid, a);
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    const int it = 50;
    CK(hipEventRecord(e0));
    for (int i = 0; i < it; ++i) launch(f, grid, a);
    CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
    float ms; CK(hipEventElapsedTime(&ms, e0, e1));
    const double us = 1e3 * ms / it;
    std::printf("%s cols %d grid %u: %.1f us, %.0f GB/s\n", argv[2], cols, grid, us, w.size() / us / 1e3);
    return 0;
}
