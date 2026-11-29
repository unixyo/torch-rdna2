// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// ============================================================================
// Opt-In Stride-3 K=5 MPD Polyphase F(4,2) + Direct Tap Kernels (v8)
// Included by rdna2_applio_full.hip after v7_winograd.hip.
//
// Strictly gated behind APPLIO_HIP_WINOGRAD_S3=1 (default OFF).
// Implements the 40-identity rational F(4,2) + direct W2 decomposition from
// results/v7_stride3_feasibility.md:
//   Points: (-1, 1, -1/2, 1/2, infinity)
//   A (4x5), G (5x2), B (5x5)
//   Forward: U[5, CO, 2*CI] * V[5, 2*CI, Nt] + W2[CO, CI] * Xp0[CI, Nfull]
//   dX     : U_dx[5, 2*CI, CO] * V_dy[5, CO, Nt] + W2^T * dY_CN -> residue classes
//   dW     : Z[5, CO, Nt] * V^T[5, Nt, 2*CI] -> taps {0,3},{1,4}; dY_CN * Xp0^T -> tap 2
// ============================================================================
#pragma once

namespace v8_poly_s3 {

struct Geometry {
    int HO, tiles, tq, nt, hoq, nfull;
    uint32_t tq_mult, hoq_mult, q_mult;
    int tq_sh, hoq_sh, q_sh;
};

static inline bool geometry(int B, int H, int Q, Geometry& g) {
    if (B <= 0 || H <= 0 || Q <= 0 || H > 0x7fffffff - 16) return false;
    const int HO = (H + 4 - 5) / 3 + 1; // (H + 2*2 - 5)/3 + 1 = (H - 1)/3 + 1
    if (HO <= 0) return false;
    const int64_t tiles = (HO + 3) / 4;
    const int64_t tq = tiles * Q;
    const int64_t hoq = static_cast<int64_t>(HO) * Q;
    if (tq * B > 0x7fffffffLL || hoq * B > 0x7fffffffLL || static_cast<int64_t>(H) * Q > 0x7fffffffLL)
        return false;
    g.HO = HO;
    g.tiles = static_cast<int>(tiles);
    g.tq = static_cast<int>(tq);
    g.nt = static_cast<int>(tq * B);
    g.hoq = static_cast<int>(hoq);
    g.nfull = static_cast<int>(hoq * B);
    compute_fast_div(g.tq, g.tq_mult, g.tq_sh);
    compute_fast_div(g.hoq, g.hoq_mult, g.hoq_sh);
    compute_fast_div(Q, g.q_mult, g.q_sh);
    return true;
}

__device__ __forceinline__ void f42_input(const float (&d)[5], float (&v)[5]) {
    // B = [[-1/6,  1/6,  2/3, -2/3, 0],
    //      [-1/6, -1/6,  2/3,  2/3, 0],
    //      [ 2/3, -4/3, -2/3,  4/3, 0],
    //      [ 2/3,  4/3, -2/3, -4/3, 0],
    //      [ 1/4,    0, -5/4,    0, 1]]
    constexpr float c16 = 0.166666672f;
    constexpr float c23 = 0.666666687f;
    constexpr float c43 = 1.33333337f;
    const float e0 = c23 * d[2] - c16 * d[0];
    const float o0 = c16 * d[1] - c23 * d[3];
    v[0] = e0 + o0;
    v[1] = e0 - o0;
    const float e1 = c23 * (d[0] - d[2]);
    const float o1 = c43 * (d[3] - d[1]);
    v[2] = e1 + o1;
    v[3] = e1 - o1;
    v[4] = fmaf(0.25f, d[0], fmaf(-1.25f, d[2], d[4]));
}

__device__ __forceinline__ void f42_weight(float g0, float g1, float (&u)[5]) {
    // G = [[1, -1], [1, 1], [1, -0.5], [1, 0.5], [0, 1]]
    u[0] = g0 - g1;
    u[1] = g0 + g1;
    u[2] = fmaf(-0.5f, g1, g0);
    u[3] = fmaf( 0.5f, g1, g0);
    u[4] = g1;
}

__device__ __forceinline__ void f42_output(const float (&m)[5], float (&y)[4]) {
    // A = [[ 1, 1,  1,    1,   0],
    //      [-1, 1, -0.5,  0.5, 0],
    //      [ 1, 1,  0.25, 0.25,0],
    //      [-1, 1, -0.125,0.125,1]]
    const float s01 = m[0] + m[1];
    const float d10 = m[1] - m[0];
    const float s23 = m[2] + m[3];
    const float d32 = m[3] - m[2];
    y[0] = s01 + s23;
    y[1] = fmaf(0.5f, d32, d10);
    y[2] = fmaf(0.25f, s23, s01);
    y[3] = fmaf(0.125f, d32, d10 + m[4]);
}

__device__ __forceinline__ void f42_dy(const float (&d)[4], float (&z)[5]) {
    // A^T (5x4)
    const float ev = d[0] + d[2];
    const float od = d[1] + d[3];
    z[0] = ev - od;
    z[1] = ev + od;
    const float ev2 = fmaf(0.25f, d[2], d[0]);
    const float od2 = fmaf(0.125f, d[3], 0.5f * d[1]);
    z[2] = ev2 - od2;
    z[3] = ev2 + od2;
    z[4] = d[3];
}

__device__ __forceinline__ void f42_dw(const float (&du)[5], float& g0, float& g1) {
    // G^T (2x5)
    g0 = (du[0] + du[1]) + (du[2] + du[3]);
    g1 = (du[1] - du[0]) + fmaf(0.5f, du[3] - du[2], du[4]);
}

// 1. Forward Weight Transform: w[CO, CI, 5, 1] -> U[5, CO, 2*CI] + W2[CO, CI]
__launch_bounds__(256)
__global__ void poly_s3_weight_fwd_kernel(
    const __half* __restrict__ w,
    __half* __restrict__ U,   // [5, CO, 2*CI]
    __half* __restrict__ W2,  // [CO, CI]
    int CI, int CO
) {
    const int pairs = CI * CO;
    const int p = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (p >= pairs) return;
    const int co = p / CI;
    const int ci = p - co * CI;
    const __half* wp = w + static_cast<size_t>(p) * 5;

    float u0[5], u1[5];
    f42_weight(__half2float(wp[0]), __half2float(wp[3]), u0);
    f42_weight(__half2float(wp[1]), __half2float(wp[4]), u1);
    W2[p] = wp[2];

    const size_t row_stride = static_cast<size_t>(2) * CI;
    const size_t plane = static_cast<size_t>(CO) * row_stride;
    const size_t base0 = static_cast<size_t>(co) * row_stride + ci;
    const size_t base1 = base0 + CI;
    #pragma unroll
    for (int a = 0; a < 5; ++a) {
        U[a * plane + base0] = __float2half_rn(u0[a]);
        U[a * plane + base1] = __float2half_rn(u1[a]);
    }
}

// 2. dX Weight Transform: w[CO, CI, 5, 1] -> U_dx[5, 2*CI, CO] + W2[CO, CI]
//    Residue 1 uses (W3^T, W0^T); Residue 2 uses (W4^T, W1^T).
//    Stored coalesced over CO when p = ci * CO + co!
__launch_bounds__(256)
__global__ void poly_s3_weight_dx_kernel(
    const __half* __restrict__ w,
    __half* __restrict__ U_dx, // [5, 2*CI, CO]
    __half* __restrict__ W2,   // [CO, CI]
    int CI, int CO, uint32_t co_mult, int co_sh
) {
    const int pairs = CI * CO;
    const int p = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (p >= pairs) return;
    // p addresses [CI, CO] for coalesced U_dx writes
    const int ci = fast_div_u32(p, CO, co_mult, co_sh);
    const int co = p - ci * CO;
    const size_t src = static_cast<size_t>(co) * CI + ci;
    const __half* wp = w + src * 5;

    float u0[5], u1[5];
    f42_weight(__half2float(wp[3]), __half2float(wp[0]), u0); // dx[3i+1] = W3^T dy[i] + W0^T dy[i+1]
    f42_weight(__half2float(wp[4]), __half2float(wp[1]), u1); // dx[3i+2] = W4^T dy[i] + W1^T dy[i+1]
    if (W2 != nullptr) W2[src] = wp[2];

    const size_t plane = static_cast<size_t>(2) * pairs;
    const size_t dst0 = static_cast<size_t>(p);
    const size_t dst1 = dst0 + pairs;
    #pragma unroll
    for (int a = 0; a < 5; ++a) {
        U_dx[a * plane + dst0] = __float2half_rn(u0[a]);
        U_dx[a * plane + dst1] = __float2half_rn(u1[a]);
    }
}

// 3. Forward / dW Input Pack & Transform:
//    Produces V[5, 2*CI, Nt] (branch 0: z0[t]=x[3t-2], branch 1: z1[t]=x[3t-1])
//    and Xp0[CI, Nfull] (direct phase: z2[t]=x[3t], n_full = (b*HO + oh)*Q + q).
__launch_bounds__(256)
__global__ void poly_s3_input_v_kernel(
    const __half* __restrict__ x,
    __half* __restrict__ V, // [5, 2*CI, Nt]
    int CI, int H, int Q, int tq, int nt,
    uint32_t tq_mult, int tq_sh, uint32_t q_mult, int q_sh
) {
    const int n = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int ci = static_cast<int>(blockIdx.y);
    if (n >= nt) return;

    const int b = fast_div_u32(n, tq, tq_mult, tq_sh);
    const int rem = n - b * tq;
    const int tile = fast_div_u32(rem, Q, q_mult, q_sh);
    const int q = rem - tile * Q;

    const size_t x_base = (static_cast<size_t>(b) * CI + ci) * H * Q + q;
    const int t0 = 4 * tile;
    float d0[5], d1[5], v0[5], v1[5];
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        const int h0 = 3 * (t0 + i) - 2;
        const int h1 = h0 + 1;
        d0[i] = (h0 >= 0 && h0 < H) ? __half2float(x[x_base + static_cast<size_t>(h0) * Q]) : 0.0f;
        d1[i] = (h1 >= 0 && h1 < H) ? __half2float(x[x_base + static_cast<size_t>(h1) * Q]) : 0.0f;
    }
    f42_input(d0, v0);
    f42_input(d1, v1);

    const size_t plane = static_cast<size_t>(2) * CI * nt;
    const size_t dst0 = static_cast<size_t>(ci) * nt + n;
    const size_t dst1 = static_cast<size_t>(CI + ci) * nt + n;
    #pragma unroll
    for (int a = 0; a < 5; ++a) {
        V[a * plane + dst0] = __float2half_rn(v0[a]);
        V[a * plane + dst1] = __float2half_rn(v1[a]);
    }
}

__launch_bounds__(256)
__global__ void poly_s3_pack_xp0_kernel(
    const __half* __restrict__ x,
    __half* __restrict__ Xp0, // [CI, Nfull]
    int CI, int H, int Q, int hoq, int nfull,
    uint32_t hoq_mult, int hoq_sh, uint32_t q_mult, int q_sh
) {
    const int nf = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int ci = static_cast<int>(blockIdx.y);
    if (nf >= nfull) return;

    const int b = fast_div_u32(nf, hoq, hoq_mult, hoq_sh);
    const int rem = nf - b * hoq;
    const int oh = fast_div_u32(rem, Q, q_mult, q_sh);
    const int q = rem - oh * Q;
    const int h = 3 * oh;

    Xp0[static_cast<size_t>(ci) * nfull + nf] =
        (h < H) ? x[((static_cast<size_t>(b) * CI + ci) * H + h) * Q + q] : __float2half(0.0f);
}

// 4. Forward Output Transform: M[5, CO, Nt] + D2[CO, Nfull] + bias -> Y[B, CO, HO, Q]
template <bool HAS_BIAS>
__launch_bounds__(256)
__global__ void poly_s3_output_fwd_kernel(
    const __half* __restrict__ M,    // [5, CO, Nt]
    const __half* __restrict__ D2,   // [CO, Nfull]
    const __half* __restrict__ bias, // [CO]
    __half* __restrict__ Y,          // [B, CO, HO, Q]
    int CO, int HO, int Q, int tq, int nt, int nfull,
    uint32_t tq_mult, int tq_sh, uint32_t q_mult, int q_sh
) {
    const int n = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int co = static_cast<int>(blockIdx.y);
    if (n >= nt) return;

    const int b = fast_div_u32(n, tq, tq_mult, tq_sh);
    const int rem = n - b * tq;
    const int tile = fast_div_u32(rem, Q, q_mult, q_sh);
    const int q = rem - tile * Q;

    float m[5], y4[4];
    #pragma unroll
    for (int a = 0; a < 5; ++a) {
        m[a] = __half2float(M[(static_cast<size_t>(a) * CO + co) * nt + n]);
    }
    f42_output(m, y4);

    const int oh0 = 4 * tile;
    const size_t y_base = (static_cast<size_t>(b) * CO + co) * HO * Q + q;
    const size_t d2_base = static_cast<size_t>(co) * nfull + (static_cast<size_t>(b) * HO * Q + q);
    const float bv = HAS_BIAS ? __half2float(bias[co]) : 0.0f;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int oh = oh0 + j;
        if (oh < HO) {
            const float sum = y4[j] + __half2float(D2[d2_base + static_cast<size_t>(oh) * Q]);
            if constexpr (HAS_BIAS) {
                float rounded = __half2float(__float2half_rn(sum));
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(rounded));
#endif
                Y[y_base + static_cast<size_t>(oh) * Q] = __float2half_rn(rounded + bv);
            } else {
                Y[y_base + static_cast<size_t>(oh) * Q] = __float2half_rn(sum);
            }
        }
    }
}

// 5. dX Input Transform on dY: dY[B, CO, HO, Q] -> V_dy[5, CO, Nt]
//    Note: residue 1 & 2 need dy[i] and dy[i+1] for i = 4*tile .. 4*tile+3,
//    so tile loads dy[4*tile + 0 .. 4*tile + 4] (5 elements, 0 beyond HO)!
__launch_bounds__(256)
__global__ void poly_s3_dy_input_dx_kernel(
    const __half* __restrict__ dy,
    __half* __restrict__ V_dy, // [5, CO, Nt]
    int CO, int HO, int Q, int tq, int nt,
    uint32_t tq_mult, int tq_sh, uint32_t q_mult, int q_sh
) {
    const int n = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int co = static_cast<int>(blockIdx.y);
    if (n >= nt) return;

    const int b = fast_div_u32(n, tq, tq_mult, tq_sh);
    const int rem = n - b * tq;
    const int tile = fast_div_u32(rem, Q, q_mult, q_sh);
    const int q = rem - tile * Q;

    const size_t base = (static_cast<size_t>(b) * CO + co) * HO * Q + q;
    const int oh0 = 4 * tile;
    float d[5], v[5];
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        const int oh = oh0 + i;
        d[i] = (oh < HO) ? __half2float(dy[base + static_cast<size_t>(oh) * Q]) : 0.0f;
    }
    f42_input(d, v);
    #pragma unroll
    for (int a = 0; a < 5; ++a) {
        V_dy[(static_cast<size_t>(a) * CO + co) * nt + n] = __float2half_rn(v[a]);
    }
}

// 6. dX Inverse Output Scatter (Atomic-Free Disjoint Residue Classes):
//    M_dx[5, 2*CI, Nt] -> dx[3*i+1] (branch 0) & dx[3*i+2] (branch 1)
//    D2_dx[CI, Nfull]  -> dx[3*i]
__launch_bounds__(256)
__global__ void poly_s3_output_dx_kernel(
    const __half* __restrict__ M_dx,  // [5, 2*CI, Nt]
    const __half* __restrict__ D2_dx, // [CI, Nfull]
    __half* __restrict__ dx,          // [B, CI, H, Q]
    int CI, int H, int HO, int Q, int tq, int nt, int nfull,
    uint32_t tq_mult, int tq_sh, uint32_t q_mult, int q_sh
) {
    const int n = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int ci = static_cast<int>(blockIdx.y);
    if (n >= nt) return;

    const int b = fast_div_u32(n, tq, tq_mult, tq_sh);
    const int rem = n - b * tq;
    const int tile = fast_div_u32(rem, Q, q_mult, q_sh);
    const int q = rem - tile * Q;

    const size_t plane = static_cast<size_t>(2) * CI * nt;
    const size_t src0 = static_cast<size_t>(ci) * nt + n;
    const size_t src1 = static_cast<size_t>(CI + ci) * nt + n;
    float m0[5], m1[5], r1[4], r2[4];
    #pragma unroll
    for (int a = 0; a < 5; ++a) {
        m0[a] = __half2float(M_dx[a * plane + src0]);
        m1[a] = __half2float(M_dx[a * plane + src1]);
    }
    f42_output(m0, r1);
    f42_output(m1, r2);

    const int oh0 = 4 * tile;
    const size_t dx_base = (static_cast<size_t>(b) * CI + ci) * H * Q + q;
    const size_t d2_base = static_cast<size_t>(ci) * nfull + (static_cast<size_t>(b) * HO * Q + q);

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = oh0 + j;
        const int h0 = 3 * i;
        if (i < HO && h0 < H) {
            dx[dx_base + static_cast<size_t>(h0) * Q] = D2_dx[d2_base + static_cast<size_t>(i) * Q];
        }
        if (h0 + 1 < H) {
            dx[dx_base + static_cast<size_t>(h0 + 1) * Q] = __float2half_rn(r1[j]);
        }
        if (h0 + 2 < H) {
            dx[dx_base + static_cast<size_t>(h0 + 2) * Q] = __float2half_rn(r2[j]);
        }
    }
}

// 7. dW dY Transform (Z = A^T dY): dY[B, CO, HO, Q] -> Z[5, CO, Nt]
__launch_bounds__(256)
__global__ void poly_s3_dy_dw_kernel(
    const __half* __restrict__ dy,
    __half* __restrict__ Z, // [5, CO, Nt]
    int CO, int HO, int Q, int tq, int nt,
    uint32_t tq_mult, int tq_sh, uint32_t q_mult, int q_sh
) {
    const int n = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int co = static_cast<int>(blockIdx.y);
    if (n >= nt) return;

    const int b = fast_div_u32(n, tq, tq_mult, tq_sh);
    const int rem = n - b * tq;
    const int tile = fast_div_u32(rem, Q, q_mult, q_sh);
    const int q = rem - tile * Q;

    const size_t base = (static_cast<size_t>(b) * CO + co) * HO * Q + q;
    const int oh0 = 4 * tile;
    float d[4], z[5];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int oh = oh0 + j;
        d[j] = (oh < HO) ? __half2float(dy[base + static_cast<size_t>(oh) * Q]) : 0.0f;
    }
    f42_dy(d, z);
    #pragma unroll
    for (int a = 0; a < 5; ++a) {
        Z[(static_cast<size_t>(a) * CO + co) * nt + n] = __float2half_rn(z[a]);
    }
}

// 8. dW Inverse Transform: dU[5, CO, 2*CI] + dW2[CO, CI] -> dW[CO, CI, 5, 1]
__launch_bounds__(256)
__global__ void poly_s3_dw_out_kernel(
    const __half* __restrict__ dU,  // [5, CO, 2*CI]
    const __half* __restrict__ dW2, // [CO, CI]
    __half* __restrict__ dw,        // [CO, CI, 5, 1]
    int CI, int CO
) {
    const int pairs = CI * CO;
    const int p = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (p >= pairs) return;

    const int co = p / CI;
    const int ci = p - co * CI;
    const size_t row_stride = static_cast<size_t>(2) * CI;
    const size_t plane = static_cast<size_t>(CO) * row_stride;
    const size_t src0 = static_cast<size_t>(co) * row_stride + ci;
    const size_t src1 = src0 + CI;

    float du0[5], du1[5];
    #pragma unroll
    for (int a = 0; a < 5; ++a) {
        du0[a] = __half2float(dU[a * plane + src0]);
        du1[a] = __half2float(dU[a * plane + src1]);
    }
    float w0, w3, w1, w4;
    f42_dw(du0, w0, w3);
    f42_dw(du1, w1, w4);

    __half* dst = dw + static_cast<size_t>(p) * 5;
    dst[0] = __float2half_rn(w0);
    dst[1] = __float2half_rn(w1);
    dst[2] = dW2[p];
    dst[3] = __float2half_rn(w3);
    dst[4] = __float2half_rn(w4);
}

} // namespace v8_poly_s3

extern "C" {

int v8_poly_s3_weight_fwd_launch(
    const __half* w, __half* U, __half* W2, int CI, int CO, hipStream_t stream
) {
    if (!w || !U || !W2 || CI <= 0 || CO <= 0 || static_cast<int64_t>(CI) * CO > 0x3fffffffLL) return -1;
    const int pairs = CI * CO;
    const dim3 grid((static_cast<uint32_t>(pairs) + 255u) / 256u);
    if (!grid_ok(grid)) return -3;
    hipLaunchKernelGGL(v8_poly_s3::poly_s3_weight_fwd_kernel, grid, dim3(256), 0, stream, w, U, W2, CI, CO);
    return static_cast<int>(hipGetLastError());
}

int v8_poly_s3_weight_dx_launch(
    const __half* w, __half* U_dx, __half* W2, int CI, int CO, hipStream_t stream
) {
    if (!w || !U_dx || CI <= 0 || CO <= 0 || static_cast<int64_t>(CI) * CO > 0x3fffffffLL) return -1;
    const int pairs = CI * CO;
    const dim3 grid((static_cast<uint32_t>(pairs) + 255u) / 256u);
    if (!grid_ok(grid)) return -3;
    uint32_t co_mult;
    int co_sh;
    compute_fast_div(CO, co_mult, co_sh);
    hipLaunchKernelGGL(v8_poly_s3::poly_s3_weight_dx_kernel, grid, dim3(256), 0, stream,
        w, U_dx, W2, CI, CO, co_mult, co_sh);
    return static_cast<int>(hipGetLastError());
}

int v8_poly_s3_input_pack_launch(
    const __half* x, __half* V, __half* Xp0, int B, int CI, int H, int Q, hipStream_t stream
) {
    v8_poly_s3::Geometry g;
    if (!x || !V || !Xp0 || CI <= 0 || !v8_poly_s3::geometry(B, H, Q, g)) return -1;
    const dim3 grid_v((static_cast<uint32_t>(g.nt) + 255u) / 256u, CI);
    const dim3 grid_p((static_cast<uint32_t>(g.nfull) + 255u) / 256u, CI);
    if (!grid_ok(grid_v) || !grid_ok(grid_p)) return -3;
    hipLaunchKernelGGL(v8_poly_s3::poly_s3_input_v_kernel, grid_v, dim3(256), 0, stream,
        x, V, CI, H, Q, g.tq, g.nt, g.tq_mult, g.tq_sh, g.q_mult, g.q_sh);
    hipLaunchKernelGGL(v8_poly_s3::poly_s3_pack_xp0_kernel, grid_p, dim3(256), 0, stream,
        x, Xp0, CI, H, Q, g.hoq, g.nfull, g.hoq_mult, g.hoq_sh, g.q_mult, g.q_sh);
    return static_cast<int>(hipGetLastError());
}

int v8_poly_s3_output_fwd_launch(
    const __half* M, const __half* D2, const __half* bias, __half* Y,
    int B, int CO, int H, int Q, hipStream_t stream
) {
    v8_poly_s3::Geometry g;
    if (!M || !D2 || !Y || CO <= 0 || !v8_poly_s3::geometry(B, H, Q, g)) return -1;
    const dim3 grid((static_cast<uint32_t>(g.nt) + 255u) / 256u, CO);
    if (!grid_ok(grid)) return -3;
    if (bias) {
        hipLaunchKernelGGL((v8_poly_s3::poly_s3_output_fwd_kernel<true>), grid, dim3(256), 0, stream,
            M, D2, bias, Y, CO, g.HO, Q, g.tq, g.nt, g.nfull, g.tq_mult, g.tq_sh, g.q_mult, g.q_sh);
    } else {
        hipLaunchKernelGGL((v8_poly_s3::poly_s3_output_fwd_kernel<false>), grid, dim3(256), 0, stream,
            M, D2, nullptr, Y, CO, g.HO, Q, g.tq, g.nt, g.nfull, g.tq_mult, g.tq_sh, g.q_mult, g.q_sh);
    }
    return static_cast<int>(hipGetLastError());
}

int v8_poly_s3_dy_dx_launch(
    const __half* dy, __half* V_dy, int B, int CO, int H, int Q, hipStream_t stream
) {
    v8_poly_s3::Geometry g;
    if (!dy || !V_dy || CO <= 0 || !v8_poly_s3::geometry(B, H, Q, g)) return -1;
    const dim3 grid((static_cast<uint32_t>(g.nt) + 255u) / 256u, CO);
    if (!grid_ok(grid)) return -3;
    hipLaunchKernelGGL(v8_poly_s3::poly_s3_dy_input_dx_kernel, grid, dim3(256), 0, stream,
        dy, V_dy, CO, g.HO, Q, g.tq, g.nt, g.tq_mult, g.tq_sh, g.q_mult, g.q_sh);
    return static_cast<int>(hipGetLastError());
}

int v8_poly_s3_output_dx_launch(
    const __half* M_dx, const __half* D2_dx, __half* dx,
    int B, int CI, int H, int Q, hipStream_t stream
) {
    v8_poly_s3::Geometry g;
    if (!M_dx || !D2_dx || !dx || CI <= 0 || !v8_poly_s3::geometry(B, H, Q, g)) return -1;
    const dim3 grid((static_cast<uint32_t>(g.nt) + 255u) / 256u, CI);
    if (!grid_ok(grid)) return -3;
    hipLaunchKernelGGL(v8_poly_s3::poly_s3_output_dx_kernel, grid, dim3(256), 0, stream,
        M_dx, D2_dx, dx, CI, H, g.HO, Q, g.tq, g.nt, g.nfull, g.tq_mult, g.tq_sh, g.q_mult, g.q_sh);
    return static_cast<int>(hipGetLastError());
}

int v8_poly_s3_dy_dw_launch(
    const __half* dy, __half* Z, int B, int CO, int H, int Q, hipStream_t stream
) {
    v8_poly_s3::Geometry g;
    if (!dy || !Z || CO <= 0 || !v8_poly_s3::geometry(B, H, Q, g)) return -1;
    const dim3 grid((static_cast<uint32_t>(g.nt) + 255u) / 256u, CO);
    if (!grid_ok(grid)) return -3;
    hipLaunchKernelGGL(v8_poly_s3::poly_s3_dy_dw_kernel, grid, dim3(256), 0, stream,
        dy, Z, CO, g.HO, Q, g.tq, g.nt, g.tq_mult, g.tq_sh, g.q_mult, g.q_sh);
    return static_cast<int>(hipGetLastError());
}

int v8_poly_s3_dw_out_launch(
    const __half* dU, const __half* dW2, __half* dw, int CI, int CO, hipStream_t stream
) {
    if (!dU || !dW2 || !dw || CI <= 0 || CO <= 0 || static_cast<int64_t>(CI) * CO > 0x3fffffffLL) return -1;
    const int pairs = CI * CO;
    const dim3 grid((static_cast<uint32_t>(pairs) + 255u) / 256u);
    if (!grid_ok(grid)) return -3;
    hipLaunchKernelGGL(v8_poly_s3::poly_s3_dw_out_kernel, grid, dim3(256), 0, stream, dU, dW2, dw, CI, CO);
    return static_cast<int>(hipGetLastError());
}

} // extern "C"
