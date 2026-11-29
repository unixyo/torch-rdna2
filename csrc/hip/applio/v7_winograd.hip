// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// F(m,5) transforms for the MPD height axis, m=2 or m=4, stride 1, pad 2.
// Include after compute_fast_div/fast_div_u32/grid_ok in rdna2_applio_full.hip.
// m=2: balanced points {0,+/-1/sqrt(2),+/-sqrt(2),infinity}.
// m=4: points {0,+/-0.5,+/-1,+/-2,infinity}.
// Coefficients match coefficients("balanced"/"tile4") in
// bench/verify_v7_winograd_screen.py, rounded once to FP32.
// Tensor layouts:
//   V[a,C,Nt], U[a,CO,CI], M[a,CO,Nt], Z[a,CO,Nt], dU[a,CO,CI],
//   Nt=B*ceil(H/m)*Q, n=((b*ceil(H/m)+tile)*Q+q).
// Every transform is FP32 -> Half. No vector-alignment requirements or atomics.
#pragma once

namespace v7_wino_detail {

template<int M> struct Transform;

template<> struct Transform<2> {
    static constexpr int alpha = 6;
    __device__ __forceinline__ static void input(const float (&d)[6], float (&v)[6]) {
        v[0] = fmaf(1.00000000f, d[4], fmaf(-2.50000000f, d[2], fmaf(1.00000000f, d[0], 0.0f)));
        v[1] = fmaf(1.00000000f, d[4], fmaf(0.707106769f, d[3], fmaf(-2.00000000f, d[2], fmaf(-1.41421354f, d[1], 0.0f))));
        v[2] = fmaf(1.00000000f, d[4], fmaf(-0.707106769f, d[3], fmaf(-2.00000000f, d[2], fmaf(1.41421354f, d[1], 0.0f))));
        v[3] = fmaf(1.00000000f, d[4], fmaf(1.41421354f, d[3], fmaf(-0.500000000f, d[2], fmaf(-0.707106769f, d[1], 0.0f))));
        v[4] = fmaf(1.00000000f, d[4], fmaf(-1.41421354f, d[3], fmaf(-0.500000000f, d[2], fmaf(0.707106769f, d[1], 0.0f))));
        v[5] = fmaf(1.00000000f, d[5], fmaf(-2.50000000f, d[3], fmaf(1.00000000f, d[1], 0.0f)));
    }
    __device__ __forceinline__ static void weight(const float (&d)[5], float (&v)[6]) {
        v[0] = fmaf(1.00000000f, d[0], 0.0f);
        v[1] = fmaf(-0.166666672f, d[4], fmaf(-0.235702261f, d[3], fmaf(-0.333333343f, d[2], fmaf(-0.471404523f, d[1], fmaf(-0.666666687f, d[0], 0.0f)))));
        v[2] = fmaf(-0.166666672f, d[4], fmaf(0.235702261f, d[3], fmaf(-0.333333343f, d[2], fmaf(0.471404523f, d[1], fmaf(-0.666666687f, d[0], 0.0f)))));
        v[3] = fmaf(0.666666687f, d[4], fmaf(0.471404523f, d[3], fmaf(0.333333343f, d[2], fmaf(0.235702261f, d[1], fmaf(0.166666672f, d[0], 0.0f)))));
        v[4] = fmaf(0.666666687f, d[4], fmaf(-0.471404523f, d[3], fmaf(0.333333343f, d[2], fmaf(-0.235702261f, d[1], fmaf(0.166666672f, d[0], 0.0f)))));
        v[5] = fmaf(1.00000000f, d[4], 0.0f);
    }
    __device__ __forceinline__ static void output(const float (&d)[6], float (&v)[2]) {
        v[0] = fmaf(1.00000000f, d[4], fmaf(1.00000000f, d[3], fmaf(1.00000000f, d[2], fmaf(1.00000000f, d[1], fmaf(1.00000000f, d[0], 0.0f)))));
        v[1] = fmaf(1.00000000f, d[5], fmaf(-1.41421354f, d[4], fmaf(1.41421354f, d[3], fmaf(-0.707106769f, d[2], fmaf(0.707106769f, d[1], 0.0f)))));
    }
    __device__ __forceinline__ static void dy(const float (&d)[2], float (&v)[6]) {
        v[0] = fmaf(1.00000000f, d[0], 0.0f);
        v[1] = fmaf(0.707106769f, d[1], fmaf(1.00000000f, d[0], 0.0f));
        v[2] = fmaf(-0.707106769f, d[1], fmaf(1.00000000f, d[0], 0.0f));
        v[3] = fmaf(1.41421354f, d[1], fmaf(1.00000000f, d[0], 0.0f));
        v[4] = fmaf(-1.41421354f, d[1], fmaf(1.00000000f, d[0], 0.0f));
        v[5] = fmaf(1.00000000f, d[1], 0.0f);
    }
    __device__ __forceinline__ static void dw(const float (&d)[6], float (&v)[5]) {
        v[0] = fmaf(0.166666672f, d[4], fmaf(0.166666672f, d[3], fmaf(-0.666666687f, d[2], fmaf(-0.666666687f, d[1], fmaf(1.00000000f, d[0], 0.0f)))));
        v[1] = fmaf(-0.235702261f, d[4], fmaf(0.235702261f, d[3], fmaf(0.471404523f, d[2], fmaf(-0.471404523f, d[1], 0.0f))));
        v[2] = fmaf(0.333333343f, d[4], fmaf(0.333333343f, d[3], fmaf(-0.333333343f, d[2], fmaf(-0.333333343f, d[1], 0.0f))));
        v[3] = fmaf(-0.471404523f, d[4], fmaf(0.471404523f, d[3], fmaf(0.235702261f, d[2], fmaf(-0.235702261f, d[1], 0.0f))));
        v[4] = fmaf(1.00000000f, d[5], fmaf(0.666666687f, d[4], fmaf(0.666666687f, d[3], fmaf(-0.166666672f, d[2], fmaf(-0.166666672f, d[1], 0.0f)))));
    }
};

template<> struct Transform<4> {
    static constexpr int alpha = 8;
    __device__ __forceinline__ static void input(const float (&d)[8], float (&v)[8]) {
        v[0] = fmaf(1.00000000f, d[6], fmaf(-5.25000000f, d[4], fmaf(5.25000000f, d[2], fmaf(-1.00000000f, d[0], 0.0f))));
        v[1] = fmaf(1.00000000f, d[6], fmaf(0.500000000f, d[5], fmaf(-5.00000000f, d[4], fmaf(-2.50000000f, d[3], fmaf(4.00000000f, d[2], fmaf(2.00000000f, d[1], 0.0f))))));
        v[2] = fmaf(1.00000000f, d[6], fmaf(-0.500000000f, d[5], fmaf(-5.00000000f, d[4], fmaf(2.50000000f, d[3], fmaf(4.00000000f, d[2], fmaf(-2.00000000f, d[1], 0.0f))))));
        v[3] = fmaf(1.00000000f, d[6], fmaf(1.00000000f, d[5], fmaf(-4.25000000f, d[4], fmaf(-4.25000000f, d[3], fmaf(1.00000000f, d[2], fmaf(1.00000000f, d[1], 0.0f))))));
        v[4] = fmaf(1.00000000f, d[6], fmaf(-1.00000000f, d[5], fmaf(-4.25000000f, d[4], fmaf(4.25000000f, d[3], fmaf(1.00000000f, d[2], fmaf(-1.00000000f, d[1], 0.0f))))));
        v[5] = fmaf(1.00000000f, d[6], fmaf(2.00000000f, d[5], fmaf(-1.25000000f, d[4], fmaf(-2.50000000f, d[3], fmaf(0.250000000f, d[2], fmaf(0.500000000f, d[1], 0.0f))))));
        v[6] = fmaf(1.00000000f, d[6], fmaf(-2.00000000f, d[5], fmaf(-1.25000000f, d[4], fmaf(2.50000000f, d[3], fmaf(0.250000000f, d[2], fmaf(-0.500000000f, d[1], 0.0f))))));
        v[7] = fmaf(1.00000000f, d[7], fmaf(-5.25000000f, d[5], fmaf(5.25000000f, d[3], fmaf(-1.00000000f, d[1], 0.0f))));
    }
    __device__ __forceinline__ static void weight(const float (&d)[5], float (&v)[8]) {
        v[0] = fmaf(-1.00000000f, d[0], 0.0f);
        v[1] = fmaf(0.0444444455f, d[4], fmaf(0.0888888910f, d[3], fmaf(0.177777782f, d[2], fmaf(0.355555564f, d[1], fmaf(0.711111128f, d[0], 0.0f)))));
        v[2] = fmaf(0.0444444455f, d[4], fmaf(-0.0888888910f, d[3], fmaf(0.177777782f, d[2], fmaf(-0.355555564f, d[1], fmaf(0.711111128f, d[0], 0.0f)))));
        v[3] = fmaf(-0.222222224f, d[4], fmaf(-0.222222224f, d[3], fmaf(-0.222222224f, d[2], fmaf(-0.222222224f, d[1], fmaf(-0.222222224f, d[0], 0.0f)))));
        v[4] = fmaf(-0.222222224f, d[4], fmaf(0.222222224f, d[3], fmaf(-0.222222224f, d[2], fmaf(0.222222224f, d[1], fmaf(-0.222222224f, d[0], 0.0f)))));
        v[5] = fmaf(0.177777782f, d[4], fmaf(0.0888888910f, d[3], fmaf(0.0444444455f, d[2], fmaf(0.0222222228f, d[1], fmaf(0.0111111114f, d[0], 0.0f)))));
        v[6] = fmaf(0.177777782f, d[4], fmaf(-0.0888888910f, d[3], fmaf(0.0444444455f, d[2], fmaf(-0.0222222228f, d[1], fmaf(0.0111111114f, d[0], 0.0f)))));
        v[7] = fmaf(1.00000000f, d[4], 0.0f);
    }
    __device__ __forceinline__ static void output(const float (&d)[8], float (&v)[4]) {
        v[0] = fmaf(1.00000000f, d[6], fmaf(1.00000000f, d[5], fmaf(1.00000000f, d[4], fmaf(1.00000000f, d[3], fmaf(1.00000000f, d[2], fmaf(1.00000000f, d[1], fmaf(1.00000000f, d[0], 0.0f)))))));
        v[1] = fmaf(-2.00000000f, d[6], fmaf(2.00000000f, d[5], fmaf(-1.00000000f, d[4], fmaf(1.00000000f, d[3], fmaf(-0.500000000f, d[2], fmaf(0.500000000f, d[1], 0.0f))))));
        v[2] = fmaf(4.00000000f, d[6], fmaf(4.00000000f, d[5], fmaf(1.00000000f, d[4], fmaf(1.00000000f, d[3], fmaf(0.250000000f, d[2], fmaf(0.250000000f, d[1], 0.0f))))));
        v[3] = fmaf(1.00000000f, d[7], fmaf(-8.00000000f, d[6], fmaf(8.00000000f, d[5], fmaf(-1.00000000f, d[4], fmaf(1.00000000f, d[3], fmaf(-0.125000000f, d[2], fmaf(0.125000000f, d[1], 0.0f)))))));
    }
    __device__ __forceinline__ static void dy(const float (&d)[4], float (&v)[8]) {
        v[0] = fmaf(1.00000000f, d[0], 0.0f);
        v[1] = fmaf(0.125000000f, d[3], fmaf(0.250000000f, d[2], fmaf(0.500000000f, d[1], fmaf(1.00000000f, d[0], 0.0f))));
        v[2] = fmaf(-0.125000000f, d[3], fmaf(0.250000000f, d[2], fmaf(-0.500000000f, d[1], fmaf(1.00000000f, d[0], 0.0f))));
        v[3] = fmaf(1.00000000f, d[3], fmaf(1.00000000f, d[2], fmaf(1.00000000f, d[1], fmaf(1.00000000f, d[0], 0.0f))));
        v[4] = fmaf(-1.00000000f, d[3], fmaf(1.00000000f, d[2], fmaf(-1.00000000f, d[1], fmaf(1.00000000f, d[0], 0.0f))));
        v[5] = fmaf(8.00000000f, d[3], fmaf(4.00000000f, d[2], fmaf(2.00000000f, d[1], fmaf(1.00000000f, d[0], 0.0f))));
        v[6] = fmaf(-8.00000000f, d[3], fmaf(4.00000000f, d[2], fmaf(-2.00000000f, d[1], fmaf(1.00000000f, d[0], 0.0f))));
        v[7] = fmaf(1.00000000f, d[3], 0.0f);
    }
    __device__ __forceinline__ static void dw(const float (&d)[8], float (&v)[5]) {
        v[0] = fmaf(0.0111111114f, d[6], fmaf(0.0111111114f, d[5], fmaf(-0.222222224f, d[4], fmaf(-0.222222224f, d[3], fmaf(0.711111128f, d[2], fmaf(0.711111128f, d[1], fmaf(-1.00000000f, d[0], 0.0f)))))));
        v[1] = fmaf(-0.0222222228f, d[6], fmaf(0.0222222228f, d[5], fmaf(0.222222224f, d[4], fmaf(-0.222222224f, d[3], fmaf(-0.355555564f, d[2], fmaf(0.355555564f, d[1], 0.0f))))));
        v[2] = fmaf(0.0444444455f, d[6], fmaf(0.0444444455f, d[5], fmaf(-0.222222224f, d[4], fmaf(-0.222222224f, d[3], fmaf(0.177777782f, d[2], fmaf(0.177777782f, d[1], 0.0f))))));
        v[3] = fmaf(-0.0888888910f, d[6], fmaf(0.0888888910f, d[5], fmaf(0.222222224f, d[4], fmaf(-0.222222224f, d[3], fmaf(-0.0888888910f, d[2], fmaf(0.0888888910f, d[1], 0.0f))))));
        v[4] = fmaf(1.00000000f, d[7], fmaf(0.177777782f, d[6], fmaf(0.177777782f, d[5], fmaf(-0.222222224f, d[4], fmaf(-0.222222224f, d[3], fmaf(0.0444444455f, d[2], fmaf(0.0444444455f, d[1], 0.0f)))))));
    }
};


struct Geometry {
    int tiles, tq, nt;
    uint32_t tq_mult, q_mult;
    int tq_shift, q_shift;
};

static inline bool geometry(int B, int C, int H, int Q, int m, Geometry& g) {
    if (B <= 0 || C <= 0 || H <= 0 || Q <= 0 || (m != 2 && m != 4)) return false;
    // Keep local int coordinate arithmetic (including the padded tile tail)
    // in range; global tensor offsets below are size_t.
    if (H > 0x7fffffff - 8) return false;
    const int64_t tiles = (static_cast<int64_t>(H) + m - 1) / m;
    const int64_t tq = tiles * Q;
    const int64_t hq = static_cast<int64_t>(H) * Q;
    if (tq > 0x7fffffffLL || hq > 0x7fffffffLL || tq * B > 0x7fffffffLL) return false;
    g.tiles = static_cast<int>(tiles);
    g.tq = static_cast<int>(tq);
    g.nt = static_cast<int>(tq * B);
    compute_fast_div(g.tq, g.tq_mult, g.tq_shift);
    compute_fast_div(Q, g.q_mult, g.q_shift);
    return true;
}

__device__ __forceinline__ void coordinates(
    int n, int tq, int Q, uint32_t tm, int ts, uint32_t qm, int qs,
    int& b, int& tile, int& q
) {
    b = fast_div_u32(n, tq, tm, ts);
    const int rem = n - b * tq;
    tile = fast_div_u32(rem, Q, qm, qs);
    q = rem - tile * Q;
}

template<int M>
__launch_bounds__(256)
__global__ void input_kernel(
    const __half* __restrict__ x, __half* __restrict__ V,
    int C, int H, int Q, int tq, int nt,
    uint32_t tm, int ts, uint32_t qm, int qs
) {
    constexpr int A = M + 4;
    const int n = blockIdx.x * 256 + threadIdx.x;
    const int c = blockIdx.y;
    if (n >= nt) return;
    int b, tile, q;
    coordinates(n, tq, Q, tm, ts, qm, qs, b, tile, q);
    const size_t base = (static_cast<size_t>(b) * C + c) * H * Q + q;
    const int h0 = M * tile - 2;
    float d[A], v[A];
    #pragma unroll
    for (int j = 0; j < A; ++j) {
        const int h = h0 + j;
        d[j] = (h >= 0 && h < H)
            ? __half2float(x[base + static_cast<size_t>(h) * Q]) : 0.0f;
    }
    Transform<M>::input(d, v);
    #pragma unroll
    for (int a = 0; a < A; ++a)
        V[(static_cast<size_t>(a) * C + c) * nt + n] = __float2half_rn(v[a]);
}

template<int M, bool DX, bool TRANSPOSE = true>
__launch_bounds__(256)
__global__ void weight_kernel(
    const __half* __restrict__ w, __half* __restrict__ U,
    int CI, int CO, int pairs, uint32_t km, int ks
) {
    constexpr int A = M + 4;
    const int p = blockIdx.x * 256 + threadIdx.x;
    if (p >= pairs) return;
    size_t source_pair = static_cast<size_t>(p);
    if constexpr (DX && TRANSPOSE) {
        // p addresses U[a, original_CI, original_CO].
        const int output_ci = fast_div_u32(p, CO, km, ks);
        const int reduction_co = p - output_ci * CO;
        source_pair = static_cast<size_t>(reduction_co) * CI + output_ci;
    }
    float d[5], u[A];
    #pragma unroll
    for (int r = 0; r < 5; ++r)
        d[r] = __half2float(w[source_pair * 5 + (DX ? 4 - r : r)]);
    Transform<M>::weight(d, u);
    #pragma unroll
    for (int a = 0; a < A; ++a)
        U[static_cast<size_t>(a) * pairs + p] = __float2half_rn(u[a]);
}

// Rejected LDS-transpose experiment: slower than scalar on gfx1030, with
// compiler-dependent last-bit differences. Kept for the research record only;
// it is never instantiated or launched. Production mode 2 uses a GEMM view.
template<int M>
__launch_bounds__(256)
__global__ void weight_dx_tiled_kernel(
    const __half* __restrict__ w, __half* __restrict__ U, int CI, int CO
) {
    constexpr int A = M + 4;
    const int tx = threadIdx.x & 15;
    const int ty = threadIdx.x >> 4;
    const int ci0 = blockIdx.x * 16;
    const int co0 = blockIdx.y * 16;
    const int ci = ci0 + tx;
    const int co = co0 + ty;
    // FP32 avoids packed-Half LDS read/modify/write concerns. The 17-column
    // pitch breaks the transpose stride; m=4 uses 8,704 bytes.
    __shared__ float tile[A][16][17];
    float d[5], u[A];
    const bool valid = ci < CI && co < CO;
    const size_t source_pair = static_cast<size_t>(co) * CI + ci;
    #pragma unroll
    for (int r = 0; r < 5; ++r)
        d[r] = valid ? __half2float(w[source_pair * 5 + 4 - r]) : 0.0f;
    Transform<M>::weight(d, u);
    #pragma unroll
    for (int a = 0; a < A; ++a)
        tile[a][ty][tx] = u[a];
    __syncthreads();

    const int out_ci = ci0 + ty;
    const int out_co = co0 + tx;
    if (out_ci < CI && out_co < CO) {
        const size_t pairs = static_cast<size_t>(CI) * CO;
        const size_t p = static_cast<size_t>(out_ci) * CO + out_co;
        #pragma unroll
        for (int a = 0; a < A; ++a)
            U[static_cast<size_t>(a) * pairs + p] = __float2half_rn(tile[a][tx][ty]);
    }
}

template<int M, bool BIAS>
__launch_bounds__(256)
__global__ void output_kernel(
    const __half* __restrict__ product, const __half* __restrict__ bias,
    __half* __restrict__ y, int CO, int H, int Q, int tq, int nt,
    uint32_t tm, int ts, uint32_t qm, int qs
) {
    constexpr int A = M + 4;
    const int n = blockIdx.x * 256 + threadIdx.x;
    const int co = blockIdx.y;
    if (n >= nt) return;
    int b, tile, q;
    coordinates(n, tq, Q, tm, ts, qm, qs, b, tile, q);
    float d[A], v[M];
    #pragma unroll
    for (int a = 0; a < A; ++a)
        d[a] = __half2float(product[(static_cast<size_t>(a) * CO + co) * nt + n]);
    Transform<M>::output(d, v);
    const size_t base = (static_cast<size_t>(b) * CO + co) * H * Q + q;
    const int h0 = M * tile;
    const float bv = BIAS ? __half2float(bias[co]) : 0.0f;
    #pragma unroll
    for (int j = 0; j < M; ++j) {
        const int h = h0 + j;
        if (h < H) {
            if constexpr (BIAS) {
                // Existing contract: Conv -> Half, then a separate Half bias
                // add. Force the intervening round even under fast math.
                float rounded = __half2float(__float2half_rn(v[j]));
                #if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(rounded));
                #endif
                y[base + static_cast<size_t>(h) * Q] = __float2half_rn(rounded + bv);
            } else {
                y[base + static_cast<size_t>(h) * Q] = __float2half_rn(v[j]);
            }
        }
    }
}

template<int M>
__launch_bounds__(256)
__global__ void dy_kernel(
    const __half* __restrict__ dy, __half* __restrict__ Z,
    int CO, int H, int Q, int tq, int nt,
    uint32_t tm, int ts, uint32_t qm, int qs
) {
    constexpr int A = M + 4;
    const int n = blockIdx.x * 256 + threadIdx.x;
    const int co = blockIdx.y;
    if (n >= nt) return;
    int b, tile, q;
    coordinates(n, tq, Q, tm, ts, qm, qs, b, tile, q);
    const size_t base = (static_cast<size_t>(b) * CO + co) * H * Q + q;
    const int h0 = M * tile;
    float d[M], z[A];
    #pragma unroll
    for (int j = 0; j < M; ++j) {
        const int h = h0 + j;
        d[j] = (h < H) ? __half2float(dy[base + static_cast<size_t>(h) * Q]) : 0.0f;
    }
    Transform<M>::dy(d, z);
    #pragma unroll
    for (int a = 0; a < A; ++a)
        Z[(static_cast<size_t>(a) * CO + co) * nt + n] = __float2half_rn(z[a]);
}

template<int M>
__launch_bounds__(256)
__global__ void dw_kernel(
    const __half* __restrict__ dU, __half* __restrict__ dw, int pairs
) {
    constexpr int A = M + 4;
    const int p = blockIdx.x * 256 + threadIdx.x;
    if (p >= pairs) return;
    float d[A], v[5];
    #pragma unroll
    for (int a = 0; a < A; ++a)
        d[a] = __half2float(dU[static_cast<size_t>(a) * pairs + p]);
    Transform<M>::dw(d, v);
    #pragma unroll
    for (int r = 0; r < 5; ++r)
        dw[static_cast<size_t>(p) * 5 + r] = __float2half_rn(v[r]);
}

}  // namespace v7_wino_detail

extern "C" int v7_wino_input_launch(
    const __half* x, __half* V, int B, int C, int H, int Q, int m, hipStream_t stream
) {
    v7_wino_detail::Geometry g;
    if (!x || !V || !v7_wino_detail::geometry(B, C, H, Q, m, g)) return -1;
    const dim3 grid((static_cast<uint32_t>(g.nt) + 255u) / 256u, C);
    if (!grid_ok(grid)) return -3;
    if (m == 2)
        hipLaunchKernelGGL((v7_wino_detail::input_kernel<2>), grid, dim3(256), 0, stream,
            x, V, C, H, Q, g.tq, g.nt, g.tq_mult, g.tq_shift, g.q_mult, g.q_shift);
    else
        hipLaunchKernelGGL((v7_wino_detail::input_kernel<4>), grid, dim3(256), 0, stream,
            x, V, C, H, Q, g.tq, g.nt, g.tq_mult, g.tq_shift, g.q_mult, g.q_shift);
    return static_cast<int>(hipGetLastError());
}

// Stable reference launcher for a bitwise old/new transform check.
extern "C" int v7_wino_weight_scalar_launch(
    const __half* w, __half* U, int CI, int CO, int m, int dx, hipStream_t stream
) {
    if (!w || !U || CI <= 0 || CO <= 0 || (m != 2 && m != 4)
        || (dx != 0 && dx != 1) || static_cast<int64_t>(CI) * CO > 0x7fffffffLL) return -1;
    const int pairs = CI * CO;
    const dim3 grid((static_cast<uint32_t>(pairs) + 255u) / 256u);
    if (!grid_ok(grid)) return -3;
    uint32_t km; int ks;
    compute_fast_div(CO, km, ks);
    if (m == 2 && dx == 0)
        hipLaunchKernelGGL((v7_wino_detail::weight_kernel<2, false>), grid, dim3(256), 0, stream,
            w, U, CI, CO, pairs, km, ks);
    else if (m == 2)
        hipLaunchKernelGGL((v7_wino_detail::weight_kernel<2, true>), grid, dim3(256), 0, stream,
            w, U, CI, CO, pairs, km, ks);
    else if (dx == 0)
        hipLaunchKernelGGL((v7_wino_detail::weight_kernel<4, false>), grid, dim3(256), 0, stream,
            w, U, CI, CO, pairs, km, ks);
    else
        hipLaunchKernelGGL((v7_wino_detail::weight_kernel<4, true>), grid, dim3(256), 0, stream,
            w, U, CI, CO, pairs, km, ks);
    return static_cast<int>(hipGetLastError());
}

// dx=0: original forward U[a,CO,CI].
// dx=1: original scalar transpose+reverse U[a,CI,CO] (reference/legacy).
// dx=2: reverse taps only, coalesced U[a,CO,CI]; dX uses U.transpose(1,2).
// The experimental LDS transpose above remains deliberately unrouted.
extern "C" int v7_wino_weight_launch(
    const __half* w, __half* U, int CI, int CO, int m, int dx, hipStream_t stream
) {
    if (!w || !U || CI <= 0 || CO <= 0 || (m != 2 && m != 4)
        || dx < 0 || dx > 2 || static_cast<int64_t>(CI) * CO > 0x7fffffffLL) return -1;
    if (dx != 2)
        return v7_wino_weight_scalar_launch(w, U, CI, CO, m, dx, stream);
    const int pairs = CI * CO;
    const dim3 grid((static_cast<uint32_t>(pairs) + 255u) / 256u);
    if (!grid_ok(grid)) return -3;
    if (m == 2)
        hipLaunchKernelGGL((v7_wino_detail::weight_kernel<2, true, false>), grid, dim3(256), 0, stream,
            w, U, CI, CO, pairs, 0u, 0);
    else
        hipLaunchKernelGGL((v7_wino_detail::weight_kernel<4, true, false>), grid, dim3(256), 0, stream,
            w, U, CI, CO, pairs, 0u, 0);
    return static_cast<int>(hipGetLastError());
}

extern "C" int v7_wino_output_launch(
    const __half* product, const __half* bias, __half* y,
    int B, int CO, int H, int Q, int m, hipStream_t stream
) {
    v7_wino_detail::Geometry g;
    if (!product || !y || !v7_wino_detail::geometry(B, CO, H, Q, m, g)) return -1;
    const dim3 grid((static_cast<uint32_t>(g.nt) + 255u) / 256u, CO);
    if (!grid_ok(grid)) return -3;
    if (m == 2 && bias)
        hipLaunchKernelGGL((v7_wino_detail::output_kernel<2, true>), grid, dim3(256), 0, stream,
            product, bias, y, CO, H, Q, g.tq, g.nt, g.tq_mult, g.tq_shift, g.q_mult, g.q_shift);
    else if (m == 2)
        hipLaunchKernelGGL((v7_wino_detail::output_kernel<2, false>), grid, dim3(256), 0, stream,
            product, bias, y, CO, H, Q, g.tq, g.nt, g.tq_mult, g.tq_shift, g.q_mult, g.q_shift);
    else if (bias)
        hipLaunchKernelGGL((v7_wino_detail::output_kernel<4, true>), grid, dim3(256), 0, stream,
            product, bias, y, CO, H, Q, g.tq, g.nt, g.tq_mult, g.tq_shift, g.q_mult, g.q_shift);
    else
        hipLaunchKernelGGL((v7_wino_detail::output_kernel<4, false>), grid, dim3(256), 0, stream,
            product, bias, y, CO, H, Q, g.tq, g.nt, g.tq_mult, g.tq_shift, g.q_mult, g.q_shift);
    return static_cast<int>(hipGetLastError());
}

extern "C" int v7_wino_dy_launch(
    const __half* dy, __half* Z, int B, int CO, int H, int Q, int m, hipStream_t stream
) {
    v7_wino_detail::Geometry g;
    if (!dy || !Z || !v7_wino_detail::geometry(B, CO, H, Q, m, g)) return -1;
    const dim3 grid((static_cast<uint32_t>(g.nt) + 255u) / 256u, CO);
    if (!grid_ok(grid)) return -3;
    if (m == 2)
        hipLaunchKernelGGL((v7_wino_detail::dy_kernel<2>), grid, dim3(256), 0, stream,
            dy, Z, CO, H, Q, g.tq, g.nt, g.tq_mult, g.tq_shift, g.q_mult, g.q_shift);
    else
        hipLaunchKernelGGL((v7_wino_detail::dy_kernel<4>), grid, dim3(256), 0, stream,
            dy, Z, CO, H, Q, g.tq, g.nt, g.tq_mult, g.tq_shift, g.q_mult, g.q_shift);
    return static_cast<int>(hipGetLastError());
}

extern "C" int v7_wino_dw_launch(
    const __half* dU, __half* dw, int CI, int CO, int m, hipStream_t stream
) {
    if (!dU || !dw || CI <= 0 || CO <= 0 || (m != 2 && m != 4)
        || static_cast<int64_t>(CI) * CO > 0x7fffffffLL) return -1;
    const int pairs = CI * CO;
    const dim3 grid((static_cast<uint32_t>(pairs) + 255u) / 256u);
    if (!grid_ok(grid)) return -3;
    if (m == 2)
        hipLaunchKernelGGL((v7_wino_detail::dw_kernel<2>), grid, dim3(256), 0, stream,
            dU, dw, pairs);
    else
        hipLaunchKernelGGL((v7_wino_detail::dw_kernel<4>), grid, dim3(256), 0, stream,
            dU, dw, pairs);
    return static_cast<int>(hipGetLastError());
}
