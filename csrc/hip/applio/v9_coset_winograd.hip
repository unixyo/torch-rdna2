// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// v9: coset-decomposed F(4,3) for same-padded dilated Conv1d.
// K=7/11 are sums of K3 pieces; the piece index joins the GEMM reduction axis.
// Include after compute_fast_div/fast_div_u32/grid_ok. No nonlinear operations.
#pragma once

namespace v9_coset {

// Exact rational Cook-Toom factorization at 0, +1, -1, +2, -2, infinity.
// A^T diag(G w) B^T x equals four valid K3 cross-correlations.
// Multiplication counts per 4 outputs: K3=6; K7=18; K11=24.
__device__ __forceinline__ void input_transform(const float (&d)[6], float (&v)[6]) {
    v[0] = fmaf(4.0f, d[0], fmaf(-5.0f, d[2], d[4]));
    v[1] = fmaf(-4.0f, d[1] + d[2], d[3] + d[4]);
    v[2] = fmaf(4.0f, d[1] - d[2], d[4] - d[3]);
    v[3] = fmaf(-2.0f, d[1], fmaf(-1.0f, d[2], fmaf(2.0f, d[3], d[4])));
    v[4] = fmaf(2.0f, d[1], fmaf(-1.0f, d[2], fmaf(-2.0f, d[3], d[4])));
    v[5] = fmaf(4.0f, d[1], fmaf(-5.0f, d[3], d[5]));
}
__device__ __forceinline__ void weight_transform(const float (&d)[3], float (&u)[6]) {
    u[0] = 0.25f * d[0];
    u[1] = (-1.0f / 6.0f) * (d[0] + d[1] + d[2]);
    u[2] = (-1.0f / 6.0f) * (d[0] - d[1] + d[2]);
    u[3] = fmaf(1.0f / 24.0f, d[0], fmaf(1.0f / 12.0f, d[1], (1.0f / 6.0f) * d[2]));
    u[4] = fmaf(1.0f / 24.0f, d[0], fmaf(-1.0f / 12.0f, d[1], (1.0f / 6.0f) * d[2]));
    u[5] = d[2];
}
__device__ __forceinline__ void output_transform(const float (&d)[6], float (&y)[4]) {
    const float s12 = d[1] + d[2], d12 = d[1] - d[2];
    const float s34 = d[3] + d[4], d34 = d[3] - d[4];
    y[0] = d[0] + s12 + s34;
    y[1] = fmaf(2.0f, d34, d12);
    y[2] = fmaf(4.0f, s34, s12);
    y[3] = fmaf(8.0f, d34, d12) + d[5];
}

struct Geometry {
    int tiles, td, nt;
    uint32_t td_mul, d_mul;
    int td_shift, d_shift;
};
static inline bool geometry(int B, int T, int D, Geometry& s) {
    if (B <= 0 || T <= 0 || D <= 0 ||
        static_cast<int64_t>(T) + 32LL * D > 0x7fffffffLL) return false;
    const int64_t coset_length = (static_cast<int64_t>(T) + D - 1) / D;
    const int64_t tiles = (coset_length + 3) / 4;
    const int64_t td = tiles * D, nt = td * B;
    if (td <= 0 || nt > 0x7fffffffLL) return false;
    s.tiles = static_cast<int>(tiles);
    s.td = static_cast<int>(td);
    s.nt = static_cast<int>(nt);
    compute_fast_div(s.td, s.td_mul, s.td_shift);
    compute_fast_div(D, s.d_mul, s.d_shift);
    return true;
}
__device__ __forceinline__ void coordinates(
    int n, int td, int D, uint32_t tm, int ts, uint32_t dm, int ds,
    int& b, int& tile, int& residue) {
    b = fast_div_u32(n, td, tm, ts);
    const int rem = n - b * td;
    tile = fast_div_u32(rem, D, dm, ds);
    residue = rem - tile * D;
}

template<int K>
__launch_bounds__(256)
__global__ void input_kernel(
    const __half* __restrict__ x, __half* __restrict__ V,
    int C, int T, int D, int td, int nt,
    uint32_t tm, int ts, uint32_t dm, int ds, uint32_t cm, int cs) {
    constexpr int NG = (K + 2) / 3;
    const int n = blockIdx.x * 256 + threadIdx.x;
    const int gc = blockIdx.y;
    if (n >= nt) return;
    const int group = fast_div_u32(gc, C, cm, cs);
    const int c = gc - group * C;
    int b, tile, residue;
    coordinates(n, td, D, tm, ts, dm, ds, b, tile, residue);
    const int t0 = (4 * tile + 3 * group - (K - 1) / 2) * D + residue;
    const size_t base = (static_cast<size_t>(b) * C + c) * T;
    float d[6], v[6];
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        const int t = t0 + j * D;
        d[j] = (t >= 0 && t < T) ? __half2float(x[base + t]) : 0.0f;
    }
    input_transform(d, v);
    #pragma unroll
    for (int a = 0; a < 6; ++a)
        V[(static_cast<size_t>(a) * (NG * C) + gc) * nt + n] = __float2half_rn(v[a]);
}

template<int K, bool DX>
__launch_bounds__(256)
__global__ void weight_kernel(
    const __half* __restrict__ w, __half* __restrict__ U,
    int CI, int CO, int pairs, int all_pairs,
    uint32_t pm, int ps, uint32_t cm, int cs) {
    constexpr int NG = (K + 2) / 3;
    const int p = blockIdx.x * 256 + threadIdx.x;
    if (p >= all_pairs) return;
    const int group = fast_div_u32(p, pairs, pm, ps);
    const int pair = p - group * pairs;
    const int co = fast_div_u32(pair, CI, cm, cs);
    const int ci = pair - co * CI;
    const size_t src = static_cast<size_t>(pair) * K;
    float d[3], u[6];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int k = DX ? K - 1 - (3 * group + j) : 3 * group + j;
        d[j] = (k >= 0 && k < K) ? __half2float(w[src + k]) : 0.0f;
    }
    weight_transform(d, u);
    // dX stores [a, group*CO+co, ci], then GEMM consumes a channel transpose.
    const size_t out_pair = DX ? static_cast<size_t>(p)
                              : (static_cast<size_t>(co) * NG + group) * CI + ci;
    #pragma unroll
    for (int a = 0; a < 6; ++a)
        U[static_cast<size_t>(a) * all_pairs + out_pair] = __float2half_rn(u[a]);
}

template<bool BIAS>
__launch_bounds__(256)
__global__ void output_kernel(
    const __half* __restrict__ M, const __half* __restrict__ bias,
    __half* __restrict__ y, int C, int T, int D, int td, int nt,
    uint32_t tm, int ts, uint32_t dm, int ds) {
    const int n = blockIdx.x * 256 + threadIdx.x, c = blockIdx.y;
    if (n >= nt) return;
    int b, tile, residue;
    coordinates(n, td, D, tm, ts, dm, ds, b, tile, residue);
    float m[6], out[4];
    #pragma unroll
    for (int a = 0; a < 6; ++a)
        m[a] = __half2float(M[(static_cast<size_t>(a) * C + c) * nt + n]);
    output_transform(m, out);
    const size_t base = (static_cast<size_t>(b) * C + c) * T;
    const float bv = BIAS ? __half2float(bias[c]) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int t = (4 * tile + j) * D + residue;
        if (t < T) {
            if constexpr (BIAS) {
                // Preserve existing Half Conv output -> Half bias-add contract.
                float rounded = __half2float(__float2half_rn(out[j]));
                #if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(rounded));
                #endif
                y[base + t] = __float2half_rn(rounded + bv);
            } else {
                y[base + t] = __float2half_rn(out[j]);
            }
        }
    }
}
} // namespace v9_coset

extern "C" int v9_coset_input_launch(
    const __half* x, __half* V, int B, int C, int T, int D, int K, hipStream_t stream) {
    v9_coset::Geometry s;
    if (!x || !V || C <= 0 || (K != 3 && K != 7 && K != 11) ||
        !v9_coset::geometry(B, T, D, s)) return -1;
    const int64_t gc = static_cast<int64_t>((K + 2) / 3) * C;
    if (gc > 0x7fffffffLL) return -1;
    const dim3 grid((static_cast<uint32_t>(s.nt) + 255u) / 256u, static_cast<uint32_t>(gc));
    if (!grid_ok(grid)) return -3;
    uint32_t cm; int cs;
    compute_fast_div(C, cm, cs);
    #define V9_INPUT(KVAL) hipLaunchKernelGGL((v9_coset::input_kernel<KVAL>), grid, dim3(256), 0, stream, \
        x, V, C, T, D, s.td, s.nt, s.td_mul, s.td_shift, s.d_mul, s.d_shift, cm, cs)
    if (K == 3) { V9_INPUT(3); }
    else if (K == 7) { V9_INPUT(7); }
    else { V9_INPUT(11); }
    #undef V9_INPUT
    return static_cast<int>(hipGetLastError());
}

extern "C" int v9_coset_weight_launch(
    const __half* w, __half* U, int CI, int CO, int K, int dx, hipStream_t stream) {
    if (!w || !U || CI <= 0 || CO <= 0 || (K != 3 && K != 7 && K != 11) ||
        (dx != 0 && dx != 1)) return -1;
    const int64_t np = static_cast<int64_t>(CI) * CO, total = np * ((K + 2) / 3);
    if (total > 0x7fffffffLL) return -1;
    const int pairs = static_cast<int>(np), all_pairs = static_cast<int>(total);
    const dim3 grid((static_cast<uint32_t>(all_pairs) + 255u) / 256u);
    if (!grid_ok(grid)) return -3;
    uint32_t pm, cm; int ps, cs;
    compute_fast_div(pairs, pm, ps);
    compute_fast_div(CI, cm, cs);
    #define V9_WEIGHT(KVAL, DXVAL) hipLaunchKernelGGL((v9_coset::weight_kernel<KVAL, DXVAL>), \
        grid, dim3(256), 0, stream, w, U, CI, CO, pairs, all_pairs, pm, ps, cm, cs)
    if (K == 3 && !dx) { V9_WEIGHT(3, false); }
    else if (K == 3) { V9_WEIGHT(3, true); }
    else if (K == 7 && !dx) { V9_WEIGHT(7, false); }
    else if (K == 7) { V9_WEIGHT(7, true); }
    else if (!dx) { V9_WEIGHT(11, false); }
    else { V9_WEIGHT(11, true); }
    #undef V9_WEIGHT
    return static_cast<int>(hipGetLastError());
}

extern "C" int v9_coset_output_launch(
    const __half* M, const __half* bias, __half* y,
    int B, int C, int T, int D, hipStream_t stream) {
    v9_coset::Geometry s;
    if (!M || !y || C <= 0 || !v9_coset::geometry(B, T, D, s)) return -1;
    const dim3 grid((static_cast<uint32_t>(s.nt) + 255u) / 256u, C);
    if (!grid_ok(grid)) return -3;
    if (bias)
        hipLaunchKernelGGL((v9_coset::output_kernel<true>), grid, dim3(256), 0, stream,
            M, bias, y, C, T, D, s.td, s.nt, s.td_mul, s.td_shift, s.d_mul, s.d_shift);
    else
        hipLaunchKernelGGL((v9_coset::output_kernel<false>), grid, dim3(256), 0, stream,
            M, nullptr, y, C, T, D, s.td, s.nt, s.td_mul, s.td_shift, s.d_mul, s.d_shift);
    return static_cast<int>(hipGetLastError());
}
