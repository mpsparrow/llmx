// mi50-qwen4 (kept for the fused MoE step, tools/mi50/OVERNIGHT.md): a 512-wide Q6_K row (two blocks, an expert's down row at
// ff 512) on a 16-lane team, lane p laid out as q6k_head's lane p (kernels/mi50_q6head.h: Q6Run, q6_run, load8), against one
// int8 twin column in shared memory (xq its 512 codes, xd its 16 block scales): the team's sum, in every lane of it. Tested on
// 2026-12-07 inside int16.gpu's down(): every row matched lane_row's to the last digit or one ulp; decode ppl 5.628 (routing
// noise of the new order), drafting identity held. Include after mi50_q6head.h.
#pragma once
__device__ __forceinline__ float q6_team_dot(const Q6Run& w, unsigned p, const signed char* xq, const float* xd) {
    const unsigned k = p >> 3, n = (p >> 2) & 1u, m = p & 3u, sel = 8 * (m >> 1);
    const unsigned s0 = w.sc.x >> sel, s1 = w.sc.y >> sel;
    const float sc[4] = {(float)(signed char)(s0 & 0xffu), (float)(signed char)((s0 >> 16) & 0xffu), (float)(signed char)(s1 & 0xffu), (float)(signed char)((s1 >> 16) & 0xffu)};
    float a = 0.0f;
#pragma unroll
    for (int qq = 0; qq < 4; ++qq) {
        const uint2 l = (qq & 1) ? w.hi : w.lo;
        const unsigned ls = 4 * (qq >> 1), hs = 2 * qq, xb = 8 * k + 4 * n + qq;
        const int v0 = (int)(((l.x >> ls) & 0x0F0F0F0Fu) | (((w.h.x >> hs) & 0x03030303u) << 4));
        const int v1 = (int)(((l.y >> ls) & 0x0F0F0F0Fu) | (((w.h.y >> hs) & 0x03030303u) << 4));
        const int2 x = *(const int2*)(xq + xb * 32 + 8 * m);
        const int is = dot4_i8(v0, x.x, dot4_i8(v1, x.y, 0)) - 32 * dot4_i8(0x01010101, x.x, dot4_i8(0x01010101, x.y, 0));
        a = fmaf(xd[xb], (float)is * sc[qq], a);
    }
    return wave_sum(a * __half2float(__ushort_as_half(w.d)), 8);
}
// The down's use (down(), int16.gpu): a team's tasks (task = cl + 16 i: j = task / 8 the entry, k the shared rows, rr = task % 8
// the output row) loaded first with q6_run<0>(row + 210 * (p >> 3), (p >> 2) & 1, p & 3), then q6_team_dot against
// lq + j * nin / 16 and ld + j * nin / 32; p == 0 stores part[rr * KM + j] or shv[rr].
