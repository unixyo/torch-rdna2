// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// Alternative GEMM result layout helpers. Included by rdna2_applio_full.hip.
// GEMM still writes FP16 before bias/col2im, preserving the original boundaries.

template<bool HAS_BIAS>
__launch_bounds__(256)
__global__ void v7_nc_to_bcn_kernel(
    const __half* __restrict__ src, const __half* __restrict__ bias,
    __half* __restrict__ dst, int B, int C, int L,
    uint32_t l_mult, int l_shift
) {
    __shared__ uint32_t tile[32][33];
    const int tx = threadIdx.x & 31, ty = threadIdx.x >> 5;
    const int c = blockIdx.x * 32 + tx;
    const int n0 = blockIdx.y * 32 + ty;
    const int N = B * L;
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        const int n = n0 + j;
        tile[ty + j][tx] = (n < N && c < C)
            ? __half_as_ushort(src[static_cast<size_t>(n) * C + c]) : 0;
    }
    __syncthreads();
    const int n = blockIdx.y * 32 + tx;
    if (n < N) {
        const int b = fast_div_u32(n, L, l_mult, l_shift);
        const int l = n - b * L;
        #pragma unroll
        for (int j = 0; j < 32; j += 8) {
            const int oc = blockIdx.x * 32 + ty + j;
            if (oc < C) {
                __half value = __ushort_as_half(static_cast<uint16_t>(tile[tx][ty + j]));
                if constexpr (HAS_BIAS)
                    value = __float2half(__half2float(value) + __half2float(bias[oc]));
                dst[(static_cast<size_t>(b) * C + oc) * L + l] = value;
            }
        }
    }
}

__launch_bounds__(256)
__global__ void v7_col2im_nc_kernel(
    const __half* __restrict__ col, __half* __restrict__ dx,
    int B, int CI, int H, int Q, int R, int S, int D, int P, int HO,
    uint32_t hq_mult, int hq_shift, uint32_t q_mult, int q_shift,
    uint32_t s_mult, int s_shift
) {
    __shared__ uint32_t tile[32][33];
    const int tx = threadIdx.x & 31, ty = threadIdx.x >> 5;
    const int ic = blockIdx.x * 32 + tx;
    const int m0 = blockIdx.y * 32 + ty;
    const int HQ = H * Q, M = B * HQ, Kt = CI * R;
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        const int m = m0 + j;
        float acc = 0.0f;
        if (m < M && ic < CI) {
            const int b = fast_div_u32(m, HQ, hq_mult, hq_shift);
            const int rem = m - b * HQ;
            const int ih = fast_div_u32(rem, Q, q_mult, q_shift);
            const int q = rem - ih * Q;
            // Same ascending-tap FP32 sum as original col2im.
            for (int rr = 0; rr < R; ++rr) {
                const int num = ih + P - rr * D;
                if (num >= 0) {
                    const int oh = fast_div_u32(num, S, s_mult, s_shift);
                    if (oh * S == num && oh < HO) {
                        const size_t n = (static_cast<size_t>(b) * HO + oh) * Q + q;
                        acc += __half2float(col[n * Kt + ic * R + rr]);
                    }
                }
            }
        }
        tile[ty + j][tx] = __half_as_ushort(__float2half(acc));
    }
    __syncthreads();
    const int m = blockIdx.y * 32 + tx;
    if (m < M) {
        const int b = fast_div_u32(m, HQ, hq_mult, hq_shift);
        const int rem = m - b * HQ;
        #pragma unroll
        for (int j = 0; j < 32; j += 8) {
            const int oc = blockIdx.x * 32 + ty + j;
            if (oc < CI)
                dx[(static_cast<size_t>(b) * CI + oc) * HQ + rem] =
                    __ushort_as_half(static_cast<uint16_t>(tile[tx][ty + j]));
        }
    }
}

extern "C" int v7_nc_to_bcn_launch(
    const __half* src, const __half* bias, __half* dst,
    int B, int C, int L, int has_bias, hipStream_t stream
) {
    if (!src || !dst || B <= 0 || C <= 0 || C >= 2147483616LL || L <= 0 ||
        static_cast<int64_t>(B) * L >= 2147483616LL || (has_bias && !bias)) return -1;
    dim3 grid((C + 31) / 32, (B * L + 31) / 32);
    if (!grid_ok(grid)) return -3;
    uint32_t lm; int ls;
    compute_fast_div(L, lm, ls);
    if (has_bias)
        hipLaunchKernelGGL((v7_nc_to_bcn_kernel<true>), grid, dim3(256), 0, stream,
                          src, bias, dst, B, C, L, lm, ls);
    else
        hipLaunchKernelGGL((v7_nc_to_bcn_kernel<false>), grid, dim3(256), 0, stream,
                          src, bias, dst, B, C, L, lm, ls);
    return static_cast<int>(hipGetLastError());
}

extern "C" int v7_col2im_nc_launch(
    const __half* col, __half* dx, int B, int CI, int H, int Q,
    int R, int S, int D, int P, int HO, hipStream_t stream
) {
    if (!col || !dx || B <= 0 || CI <= 0 || H <= 0 || Q <= 0 ||
        R <= 0 || S <= 0 || D <= 0 || P < 0 || HO <= 0 ||
        static_cast<int64_t>(B) * H * Q >= 2147483616LL ||
        static_cast<int64_t>(CI) * R >= 2147483616LL) return -1;
    dim3 grid((CI + 31) / 32, (B * H * Q + 31) / 32);
    if (!grid_ok(grid)) return -3;
    uint32_t hm, qm, sm; int hs, qs, ss;
    compute_fast_div(H * Q, hm, hs);
    compute_fast_div(Q, qm, qs);
    compute_fast_div(S, sm, ss);
    hipLaunchKernelGGL(v7_col2im_nc_kernel, grid, dim3(256), 0, stream,
                      col, dx, B, CI, H, Q, R, S, D, P, HO,
                      hm, hs, qm, qs, sm, ss);
    return static_cast<int>(hipGetLastError());
}
