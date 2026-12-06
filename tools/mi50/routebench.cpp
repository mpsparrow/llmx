// routebench: the fused MoE step's route launch (llmx_moe_step_route's argument, kernels/f32.gpu MfRoute) at Qwen4-35B-A3B's
// shape (256 experts x 2048 F32 router, an F32 row gate, top-8 softmax renormalized, the twin of h), outside the engine.
//   routebench <module> <kernel> <grid> [<module B> <kernel B> <grid B>]   times A (and B), and compares B's picks with A's
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); std::exit(1); } } while (0)

struct MfRoute {
    const unsigned char* w; const float* x; float* scores; unsigned long long nin, nout;
    const unsigned char* gw; float* rg; signed char* hq; float* hd; unsigned long long hblocks;
    unsigned* ids; float* weights; unsigned n_expert, k; int normalize; unsigned* counter; unsigned rows;
};
static_assert(sizeof(MfRoute) == 128, "MfRoute");
constexpr unsigned NE = 256, K = 2048, SETS = 64;
static unsigned g_rows = 1;   // RT_ROWS: rows of h

struct Bufs { float *w, *x, *gw, *scores, *rg, *hd, *wt; signed char* hq; unsigned *ids, *cnt; };
static MfRoute args(const Bufs& b, unsigned set) {
    return MfRoute{(const unsigned char*)(b.w + (size_t)set * NE * K), b.x + (size_t)set * K, b.scores, K, NE, (const unsigned char*)(b.gw + (size_t)set * K), b.rg, b.hq, b.hd, g_rows * K / 32,
                   b.ids, b.wt, NE, 8, 1, b.cnt, g_rows};
}
static void launch(hipFunction_t f, unsigned grid, MfRoute a) {
    size_t sz = sizeof(a);
    void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &a, HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz, HIP_LAUNCH_PARAM_END};
    CK(hipModuleLaunchKernel(f, grid, 1, 1, 256, 1, 1, 0, nullptr, nullptr, cfg));
}
static hipFunction_t load(const char* mod, const char* name) {
    hipModule_t m; CK(hipModuleLoad(&m, mod));
    hipFunction_t f; CK(hipModuleGetFunction(&f, m, name));
    return f;
}
static double time_us(hipFunction_t f, unsigned grid, const Bufs& b) {
    for (int i = 0; i < 50; ++i) launch(f, grid, args(b, i % SETS));
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    const int it = 2000;
    CK(hipEventRecord(e0));
    for (int i = 0; i < it; ++i) launch(f, grid, args(b, i % SETS));
    CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
    float ms; CK(hipEventElapsedTime(&ms, e0, e1));
    return 1e3 * ms / it;
}
struct Pick { std::vector<unsigned> ids; std::vector<float> wt, sc; float rg; };
static Pick run(hipFunction_t f, unsigned grid, const Bufs& b, unsigned set) {
    launch(f, grid, args(b, set)); CK(hipDeviceSynchronize());
    Pick p; p.ids.resize(8 * g_rows); p.wt.resize(8 * g_rows); p.sc.resize(NE * g_rows);
    CK(hipMemcpy(p.ids.data(), b.ids, 32 * g_rows, hipMemcpyDeviceToHost));
    CK(hipMemcpy(p.wt.data(), b.wt, 32 * g_rows, hipMemcpyDeviceToHost));
    CK(hipMemcpy(p.sc.data(), b.scores, NE * 4 * g_rows, hipMemcpyDeviceToHost));
    CK(hipMemcpy(&p.rg, b.rg, 4, hipMemcpyDeviceToHost));
    return p;
}
int main(int argc, char** argv) {
    if (argc < 4) return 2;
    std::mt19937 g(3); std::normal_distribution<float> n(0.0f, 1.0f);
    if (const char* e = std::getenv("RT_ROWS")) g_rows = (unsigned)std::atoi(e);
    std::vector<float> w((size_t)NE * K * SETS), x((size_t)K * (SETS + 8)), gw((size_t)K * SETS);
    for (auto& v : w) v = 0.02f * n(g);
    for (auto& v : x) v = n(g);
    for (auto& v : gw) v = 0.02f * n(g);
    Bufs b{};
    CK(hipMalloc(&b.w, w.size() * 4)); CK(hipMemcpy(b.w, w.data(), w.size() * 4, hipMemcpyHostToDevice));
    CK(hipMalloc(&b.x, x.size() * 4)); CK(hipMemcpy(b.x, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    CK(hipMalloc(&b.gw, gw.size() * 4)); CK(hipMemcpy(b.gw, gw.data(), gw.size() * 4, hipMemcpyHostToDevice));
    CK(hipMalloc(&b.scores, NE * 4 * 8)); CK(hipMalloc(&b.rg, 64)); CK(hipMalloc(&b.hd, K / 32 * 4 * 8)); CK(hipMalloc(&b.hq, K * 8));
    CK(hipMalloc(&b.wt, 256)); CK(hipMalloc(&b.ids, 256)); CK(hipMalloc(&b.cnt, 4096)); CK(hipMemset(b.cnt, 0, 4096));
    hipFunction_t fa = load(argv[1], argv[2]);
    const unsigned ga = (unsigned)std::atoi(argv[3]);
    std::printf("%s grid %u: %.2f us a call\n", argv[2], ga, time_us(fa, ga, b));
    if (argc >= 7) {
        hipFunction_t fb = load(argv[4], argv[5]);
        const unsigned gb = (unsigned)std::atoi(argv[6]);
        std::printf("%s grid %u: %.2f us a call\n", argv[5], gb, time_us(fb, gb, b));
        int same = 0; double dw = 0, ds = 0, dg = 0;
        for (unsigned s = 0; s < SETS; ++s) {
            Pick A = run(fa, ga, b, s), B = run(fb, gb, b, s);
            same += A.ids == B.ids;
            for (size_t i = 0; i < A.wt.size(); ++i) dw = std::max(dw, (double)std::fabs(A.wt[i] - B.wt[i]));
            for (size_t e = 0; e < A.sc.size(); ++e) ds = std::max(ds, (double)std::fabs(A.sc[e] - B.sc[e]));
            dg = std::max(dg, (double)std::fabs(A.rg - B.rg));
        }
        std::printf("picks equal on %d of %u inputs; max weight diff %.3g, max score diff %.3g, row gate diff %.3g\n", same, SETS, dw, ds, dg);
    }
    return 0;
}
