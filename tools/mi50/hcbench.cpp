// hcbench: time and cross-check hyper-connection entry kernels (llmx_hc_entry's argument) at Qwen4-35B-A3B's decode shape
// (4 streams x 2048, low rank 256) on one GPU, outside the engine.
//   hcbench time  <module> <kernel> <grid> [iters]            device us a call, weights rotated over 16 sets (no cache reuse)
//   hcbench check <moduleA> <kernelA> <gridA> <moduleB> <kernelB> <gridB>   same inputs, outputs compared
// A module is a code object bundle as llmx builds them (clang++ -x hip --cuda-device-only ... -o X.hipfb).
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s: %s (%s:%d)\n", #x, hipGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

struct HcEntry {
    float* x;
    const float* blk;
    const float* gin;
    const float* nw;
    const uint8_t* down;
    const uint8_t* up;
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

constexpr unsigned H = 4, E = 2048, L = 256, R = H * E, SETS = 16, MAXC = 8;
static unsigned g_cols = 1;      // HC_COLS: rows a launch
static bool g_noblk = false;     // HC_NOBLK: no pending block (the inject already applied)
constexpr size_t DOWN = size_t(L) * (R / 32) * 34, UP = size_t(R) * (L / 32) * 34;

static uint16_t f2h(float f) {
    _Float16 h = (_Float16)f;
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}
static void q8(std::vector<uint8_t>& dst, size_t rows, size_t cols, std::mt19937& g, float scale) {
    std::normal_distribution<float> n(0.0f, scale);
    std::uniform_int_distribution<int> q(-127, 127);
    dst.resize(rows * (cols / 32) * 34);
    for (size_t b = 0; b < rows * (cols / 32); ++b) {
        uint16_t d = f2h(std::fabs(n(g)) / 127.0f + 1e-6f);
        std::memcpy(&dst[b * 34], &d, 2);
        for (int i = 0; i < 32; ++i) dst[b * 34 + 2 + i] = (uint8_t)(int8_t)q(g);
    }
}

struct State {
    float *x, *blk, *gin, *nw, *inj, *part, *low, *injg, *out, *od;
    signed char* oq;
    unsigned* bar;
    uint8_t *down, *up;   // SETS copies each
    std::vector<float> x0;
};

static State make() {
    State s{};
    std::mt19937 g(7);
    std::normal_distribution<float> n(0.0f, 1.0f);
    std::vector<float> v(R);
    auto up = [&](float*& d, size_t cnt, float sc, float base) {
        std::vector<float> h(cnt);
        for (auto& e : h) e = base + sc * n(g);
        CK(hipMalloc(&d, cnt * sizeof(float)));
        CK(hipMemcpy(d, h.data(), cnt * sizeof(float), hipMemcpyHostToDevice));
        return h;
    };
    s.x0 = up(s.x, size_t(R) * MAXC, 1.0f, 0.0f);
    up(s.blk, E, 0.5f, 0.0f);
    up(s.gin, H, 1.0f, 0.0f);
    up(s.nw, R, 0.2f, 1.0f);
    up(s.inj, size_t(H) * R, 0.01f, 0.0f);
    CK(hipMalloc(&s.part, 4 << 20));
    CK(hipMemset(s.part, 0, 4 << 20));
    CK(hipMalloc(&s.low, L * 8 * sizeof(float)));
    CK(hipMalloc(&s.injg, 64 * sizeof(float)));
    CK(hipMalloc(&s.out, E * 8 * sizeof(float)));
    CK(hipMalloc(&s.od, E * MAXC * sizeof(float)));
    CK(hipMalloc(&s.oq, E * MAXC));
    CK(hipMalloc(&s.bar, 256));
    CK(hipMemset(s.bar, 0, 256));
    std::vector<uint8_t> w;
    CK(hipMalloc(&s.down, DOWN * SETS));
    CK(hipMalloc(&s.up, UP * SETS));
    for (unsigned k = 0; k < SETS; ++k) {
        q8(w, L, R, g, 0.02f);
        CK(hipMemcpy(s.down + k * DOWN, w.data(), DOWN, hipMemcpyHostToDevice));
        q8(w, R, L, g, 0.05f);
        CK(hipMemcpy(s.up + k * UP, w.data(), UP, hipMemcpyHostToDevice));
    }
    return s;
}

static HcEntry args(const State& s, unsigned set) {
    HcEntry a{};
    a.x = s.x; a.blk = g_noblk ? nullptr : s.blk; a.gin = s.gin; a.nw = s.nw; a.down = s.down + set * DOWN; a.up = s.up + set * UP; a.inj = s.inj;
    a.part = s.part; a.low = s.low; a.injg = s.injg; a.out = s.out; a.oq = s.oq; a.od = s.od; a.bar = s.bar;
    a.streams = H; a.dim = E; a.lowr = L; a.members = 1; a.rank = 0; a.cols = g_cols; a.eps = 1e-6f; a.scale = 1.0f / H;
    return a;
}

static std::vector<std::pair<hipFunction_t, bool>> g_own;   // kernels that keep their own scratch layout (llmx_hcx_*)
static hipFunction_t load(const char* mod, const char* name) {
    hipModule_t m;
    CK(hipModuleLoad(&m, mod));
    hipFunction_t f;
    CK(hipModuleGetFunction(&f, m, name));
    g_own.push_back({f, std::strncmp(name, "llmx_hcx", 8) == 0});
    return f;
}

static void launch(hipFunction_t f, unsigned grid, HcEntry a) {
    // the hcx kernels keep counters in their scratch between launches: a region of their own, past the old kernels'
    for (auto& k : g_own)
        if (k.first == f && k.second) a.part += (2 << 20) / sizeof(float);
    size_t sz = sizeof(a);
    void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &a, HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz, HIP_LAUNCH_PARAM_END};
    static const unsigned threads = std::getenv("HC_THREADS") ? (unsigned)std::atoi(std::getenv("HC_THREADS")) : 256u;   // HC_THREADS: calibration blocks
    CK(hipModuleLaunchKernel(f, grid, 1, 1, threads, 1, 1, 0, nullptr, nullptr, cfg));
}

struct Out {
    std::vector<float> x, low, injg, out, od;
    std::vector<signed char> oq;
};
static Out run_once(State& s, hipFunction_t f, unsigned grid) {
    CK(hipMemcpy(s.x, s.x0.data(), size_t(R) * MAXC * sizeof(float), hipMemcpyHostToDevice));
    CK(hipMemset(s.out, 0, E * MAXC * sizeof(float)));
    CK(hipMemset(s.low, 0, L * MAXC * sizeof(float)));
    launch(f, grid, args(s, 3));
    CK(hipDeviceSynchronize());
    Out o;
    const size_t n = g_cols;
    o.x.resize(R * n); o.low.resize(L * n); o.injg.resize(H * n); o.out.resize(E * n); o.od.resize(E / 32 * n); o.oq.resize(E * n);
    CK(hipMemcpy(o.x.data(), s.x, R * n * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(o.low.data(), s.low, L * n * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(o.injg.data(), s.injg, H * n * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(o.out.data(), s.out, E * n * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(o.od.data(), s.od, E / 32 * n * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(o.oq.data(), s.oq, E * n, hipMemcpyDeviceToHost));
    return o;
}
static void cmp(const char* what, const std::vector<float>& a, const std::vector<float>& b) {
    double md = 0, mr = 0, ma = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs((double)a[i] - b[i]);
        md = std::max(md, d);
        ma = std::max(ma, (double)std::fabs(a[i]));
        mr = std::max(mr, d / (std::fabs((double)a[i]) + 1e-3));
    }
    std::printf("%-5s max|a| %.4g  max diff %.3g  max rel %.3g\n", what, ma, md, mr);
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: see the file's head\n");
        return 2;
    }
    if (const char* e = std::getenv("HC_COLS")) g_cols = (unsigned)std::atoi(e);
    g_noblk = std::getenv("HC_NOBLK") != nullptr;
    State s = make();
    const std::string mode = argv[1];
    if (mode == "time") {
        hipFunction_t f = load(argv[2], argv[3]);
        const unsigned grid = (unsigned)std::atoi(argv[4]);
        const int iters = argc > 5 ? std::atoi(argv[5]) : 2000;
        for (int i = 0; i < 50; ++i) launch(f, grid, args(s, i % SETS));
        hipEvent_t a, b;
        CK(hipEventCreate(&a));
        CK(hipEventCreate(&b));
        CK(hipEventRecord(a));
        for (int i = 0; i < iters; ++i) launch(f, grid, args(s, i % SETS));
        CK(hipEventRecord(b));
        CK(hipEventSynchronize(b));
        float ms;
        CK(hipEventElapsedTime(&ms, a, b));
        const double us = 1e3 * ms / iters;
        std::printf("%s grid %u: %.2f us a call back to back, %.0f GB/s of weights\n", argv[3], grid, us, (DOWN + UP) / us / 1e3);
        return 0;
    }
    if (mode == "check" && argc >= 8) {
        hipFunction_t fa = load(argv[2], argv[3]), fb = load(argv[5], argv[6]);
        Out A = run_once(s, fa, (unsigned)std::atoi(argv[4])), B = run_once(s, fb, (unsigned)std::atoi(argv[7]));
        cmp("x", A.x, B.x);
        cmp("low", A.low, B.low);
        cmp("injg", A.injg, B.injg);
        cmp("out", A.out, B.out);
        cmp("od", A.od, B.od);
        size_t qd = 0;
        for (size_t i = 0; i < A.oq.size(); ++i) qd += A.oq[i] != B.oq[i];
        std::printf("oq    %zu of %zu twin bytes differ\n", qd, A.oq.size());
        return 0;
    }
    if (mode == "rowwise" && argc >= 8) {
        // kernel A over all g_cols rows at once against kernel B run once a row (cols 1 on that row's slices): every bit must match
        hipFunction_t fa = load(argv[2], argv[3]), fb = load(argv[5], argv[6]);
        Out A = run_once(s, fa, (unsigned)std::atoi(argv[4]));
        const unsigned n = g_cols;
        CK(hipMemcpy(s.x, s.x0.data(), size_t(R) * MAXC * sizeof(float), hipMemcpyHostToDevice));
        for (unsigned c = 0; c < n; ++c) {
            HcEntry a = args(s, 3);
            a.cols = 1; a.x += size_t(c) * R; a.low += c * L; a.injg += c * H; a.out += size_t(c) * E; a.oq += size_t(c) * E; a.od += c * (E / 32);
            launch(fb, (unsigned)std::atoi(argv[7]), a);
        }
        CK(hipDeviceSynchronize());
        g_cols = n;
        Out B;
        B.x.resize(R * n); B.low.resize(L * n); B.injg.resize(H * n); B.out.resize(E * n); B.oq.resize(E * n);
        CK(hipMemcpy(B.x.data(), s.x, R * n * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(B.low.data(), s.low, L * n * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(B.injg.data(), s.injg, H * n * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(B.out.data(), s.out, E * n * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(B.oq.data(), s.oq, E * n, hipMemcpyDeviceToHost));
        size_t bad = 0;
        for (unsigned c = 0; c < n; ++c) {
            size_t bo = 0, bl = 0, bq = 0;
            for (size_t i = c * E; i < (c + 1) * E; ++i) bo += std::memcmp(&A.out[i], &B.out[i], 4) != 0, bq += A.oq[i] != B.oq[i];
            for (size_t i = c * L; i < (c + 1) * L; ++i) bl += std::memcmp(&A.low[i], &B.low[i], 4) != 0;
            std::printf("row %u: out %zu, low %zu, twin %zu differ\n", c, bo, bl, bq);
            int shown = 0;
            for (size_t i = c * E; i < (c + 1) * E && shown < 6; ++i)
                if (std::memcmp(&A.out[i], &B.out[i], 4)) { std::printf("   d %zu (chunk %zu): A %.6g B %.6g\n", i - c * E, (i - c * E) / 32, A.out[i], B.out[i]); ++shown; }
            std::vector<int> chunks(E / 32, 0);
            for (size_t i = c * E; i < (c + 1) * E; ++i) if (std::memcmp(&A.out[i], &B.out[i], 4)) chunks[(i - c * E) / 32]++;
            std::printf("   chunks:");
            for (unsigned k = 0; k < E / 32; ++k) if (chunks[k]) std::printf(" %u(%d)", k, chunks[k]);
            std::printf("\n");
        }
        for (size_t i = 0; i < A.out.size(); ++i) bad += std::memcmp(&A.out[i], &B.out[i], 4) != 0;
        for (size_t i = 0; i < A.low.size(); ++i) bad += std::memcmp(&A.low[i], &B.low[i], 4) != 0;
        for (size_t i = 0; i < A.oq.size(); ++i) bad += A.oq[i] != B.oq[i];
        std::printf("rowwise: %zu of %zu out/low/twin values differ in bits over %u rows\n", bad, A.out.size() + A.low.size() + A.oq.size(), n);
        return 0;
    }
    if (mode == "stamps" && argc >= 5) {
        // a module built with -DHCX_STAMPS: one launch after warm-up, then each phase end's spread (s_memrealtime at the device's wall clock rate) over the blocks, in us from the
        // first block's start (0 start, 1 y twin, 2 down dots, 3 grid barrier, 4 low, 5 up and mix)
        hipFunction_t f = load(argv[2], argv[3]);
        const unsigned grid = (unsigned)std::atoi(argv[4]);
        HcEntry a = args(s, (200 + SETS / 2) % SETS);
        for (int i = 0; i < 200; ++i) launch(f, grid, args(s, i % SETS));
        CK(hipDeviceSynchronize());
        launch(f, grid, a);
        if (std::getenv("HC_WARM")) {   // the same weights again, right behind: the down rows are in L2 (2.2 MB of its 4 MB)
            CK(hipDeviceSynchronize());
            launch(f, grid, a);
        }
        CK(hipDeviceSynchronize());
        std::vector<unsigned long long> st(grid * 8);
        CK(hipMemcpy(st.data(), (const char*)s.part + (2 << 20) + (1 << 20), st.size() * 8, hipMemcpyDeviceToHost));
        int khz = 0;
        CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0));
        const double tick_us = 1e3 / khz;
        std::printf("  wall clock %d kHz\n", khz);
        unsigned long long t0 = ~0ull;
        for (unsigned b = 0; b < grid; ++b) t0 = std::min(t0, st[b * 8]);
        const char* names[7] = {"start", "y twin", "down dots", "grid barrier", "low", "up + mix", "(y math, wave 0)"};
        for (int i = 0; i < 7; ++i) {
            std::vector<double> v;
            for (unsigned b = 0; b < grid; ++b) v.push_back((st[b * 8 + i] - t0) * tick_us);
            std::sort(v.begin(), v.end());
            std::printf("  %-13s min %6.2f  median %6.2f  max %6.2f us\n", names[i], v[0], v[v.size() / 2], v.back());
        }
        return 0;
    }
    std::fprintf(stderr, "bad mode\n");
    return 2;
}
