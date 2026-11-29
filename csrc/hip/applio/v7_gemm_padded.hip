// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// Padded row-pitch transforms for the existing [CO,K] @ [K,N] GEMM.
// Include in rdna2_applio_full.hip after compute_fast_div/fast_div_u32/grid_ok.
// Only the final N extent is padded; original batch/channel/time order is kept.
#pragma once

__launch_bounds__(256)
__global__ void v7_im2col_padded_kernel(
    const __half* __restrict__ X, __half* __restrict__ COL,
    int B, int CI, int H, int Q, int R, int S, int D, int P, int HO, int NP,
    uint32_t hoq_mult, int hoq_sh, uint32_t q_mult, int q_sh
) {
    const int n = blockIdx.x * 256 + threadIdx.x;
    const int ic = blockIdx.y;
    if (n >= NP || ic >= CI) return;
    const int HOQ = HO * Q;
    const int NT = B * HOQ;
    __half* dst = COL + static_cast<size_t>(ic) * R * NP + n;
    if (n >= NT) {
        for (int rr = 0; rr < R; ++rr) dst[static_cast<size_t>(rr) * NP] = __float2half(0.0f);
        return;
    }
    const int b = fast_div_u32(n, HOQ, hoq_mult, hoq_sh);
    const int rem = n - b * HOQ;
    const int oh = fast_div_u32(rem, Q, q_mult, q_sh);
    const int q = rem - oh * Q;
    const __half* src = X + (static_cast<size_t>(b) * CI + ic) * H * Q + q;
    const int ih0 = oh * S - P;
    if (R == 5 && D == 1) {
        if (ih0 >= 0 && ih0 + 4 < H) {
            const __half* xp = src + static_cast<size_t>(ih0) * Q;
            dst[0 * static_cast<size_t>(NP)] = xp[0 * Q];
            dst[1 * static_cast<size_t>(NP)] = xp[1 * Q];
            dst[2 * static_cast<size_t>(NP)] = xp[2 * Q];
            dst[3 * static_cast<size_t>(NP)] = xp[3 * Q];
            dst[4 * static_cast<size_t>(NP)] = xp[4 * Q];
        } else {
            #pragma unroll
            for (int rr = 0; rr < 5; ++rr) {
                const int ih = ih0 + rr;
                dst[static_cast<size_t>(rr) * NP] = (ih >= 0 && ih < H)
                    ? src[static_cast<size_t>(ih) * Q] : __float2half(0.0f);
            }
        }
    } else {
        for (int rr = 0; rr < R; ++rr) {
            const int ih = ih0 + rr * D;
            dst[static_cast<size_t>(rr) * NP] = (ih >= 0 && ih < H)
                ? src[static_cast<size_t>(ih) * Q] : __float2half(0.0f);
        }
    }
}

__launch_bounds__(256)
__global__ void v7_col2im_padded_kernel(
    const __half* __restrict__ COL, __half* __restrict__ DX,
    int B, int CI, int H, int Q, int R, int S, int D, int P, int HO, int NP,
    uint32_t hq_mult, int hq_sh, uint32_t q_mult, int q_sh
) {
    const int m = blockIdx.x * 256 + threadIdx.x;
    const int ic = blockIdx.y;
    const int HQ = H * Q;
    if (m >= B * HQ || ic >= CI) return;
    const int b = fast_div_u32(m, HQ, hq_mult, hq_sh);
    const int rem = m - b * HQ;
    const int ih = fast_div_u32(rem, Q, q_mult, q_sh);
    const int q = rem - ih * Q;
    const __half* src = COL + static_cast<size_t>(ic) * R * NP
        + static_cast<size_t>(b) * HO * Q + q;
    float acc = 0.0f;
    // Preserve the original increasing-r FP32 summation order.
    if (S == 3 && D == 1) {
        const int num0 = ih + P;
        const int q3 = static_cast<int>(__umulhi(static_cast<uint32_t>(num0), 0xAAAAAAABu) >> 1);
        const int r0 = num0 - q3 * 3;
        int oh = q3;
        for (int rr = r0; rr < R; rr += 3, --oh) {
            if (oh >= 0 && oh < HO)
                acc += __half2float(src[static_cast<size_t>(rr) * NP + static_cast<size_t>(oh) * Q]);
        }
    } else if (S == 1) {
        for (int rr = 0; rr < R; ++rr) {
            const int oh = ih + P - rr * D;
            if (oh >= 0 && oh < HO)
                acc += __half2float(src[static_cast<size_t>(rr) * NP + static_cast<size_t>(oh) * Q]);
        }
    } else {
        for (int rr = 0; rr < R; ++rr) {
            const int num = ih + P - rr * D;
            if (num >= 0) {
                const int oh = num / S;
                if (oh * S == num && oh < HO)
                    acc += __half2float(src[static_cast<size_t>(rr) * NP + static_cast<size_t>(oh) * Q]);
            }
        }
    }
    DX[(static_cast<size_t>(b) * CI + ic) * HQ + rem] = __float2half(acc);
}

template <bool HAS_BIAS, bool VEC8>
__launch_bounds__(256)
__global__ void v7_cbn_padded_to_bcn_kernel(
    const __half* __restrict__ SRC, const __half* __restrict__ BIAS,
    __half* __restrict__ DST, int B, int C, int L, int NP,
    uint32_t l_mult, int l_sh
) {
    const int c = blockIdx.y;
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const float bias = HAS_BIAS ? __half2float(BIAS[c]) : 0.0f;
    if constexpr (VEC8) {
        const int L8 = L >> 3;
        if (idx >= B * L8) return;
        const int b = fast_div_u32(idx, L8, l_mult, l_sh);
        const int l8 = idx - b * L8;
        int4 value = *reinterpret_cast<const int4*>(SRC + static_cast<size_t>(c) * NP
            + static_cast<size_t>(b) * L + l8 * 8);
        if constexpr (HAS_BIAS) {
            __half* hp = reinterpret_cast<__half*>(&value);
            #pragma unroll
            for (int k = 0; k < 8; ++k) hp[k] = __float2half(__half2float(hp[k]) + bias);
        }
        *reinterpret_cast<int4*>(DST + (static_cast<size_t>(b) * C + c) * L + l8 * 8) = value;
    } else {
        if (idx >= B * L) return;
        const int b = fast_div_u32(idx, L, l_mult, l_sh);
        const int l = idx - b * L;
        __half value = SRC[static_cast<size_t>(c) * NP + idx];
        // GEMM's FP16 output is rounded before the FP32 bias addition.
        if constexpr (HAS_BIAS) value = __float2half(__half2float(value) + bias);
        DST[(static_cast<size_t>(b) * C + c) * L + l] = value;
    }
}

template <bool VEC8>
__launch_bounds__(256)
__global__ void v7_bcn_to_cbn_padded_kernel(
    const __half* __restrict__ SRC, __half* __restrict__ DST,
    int B, int C, int L, int NP, uint32_t l_mult, int l_sh
) {
    const int c = blockIdx.y;
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if constexpr (VEC8) {
        if (idx >= (NP >> 3)) return;
        int4 value = {0, 0, 0, 0};
        if (idx < B * (L >> 3)) {
            const int b = fast_div_u32(idx, L >> 3, l_mult, l_sh);
            const int l8 = idx - b * (L >> 3);
            value = *reinterpret_cast<const int4*>(SRC + (static_cast<size_t>(b) * C + c) * L + l8 * 8);
        }
        *reinterpret_cast<int4*>(DST + static_cast<size_t>(c) * NP + idx * 8) = value;
    } else {
        if (idx >= NP) return;
        __half value = __float2half(0.0f);
        if (idx < B * L) {
            const int b = fast_div_u32(idx, L, l_mult, l_sh);
            const int l = idx - b * L;
            value = SRC[(static_cast<size_t>(b) * C + c) * L + l];
        }
        DST[static_cast<size_t>(c) * NP + idx] = value;
    }
}

__launch_bounds__(256)
__global__ void v7_bias_grad_cn_padded_kernel(
    const __half* __restrict__ SRC, __half* __restrict__ DB, int N, int NP
) {
    const int c = blockIdx.x, tid = threadIdx.x;
    const __half* row = SRC + static_cast<size_t>(c) * NP;
    float sum = 0.0f;
    // Reproduce the old logical-row vectorization, excluding all padding.
    const bool aligned = ((reinterpret_cast<uintptr_t>(row) & 15) == 0)
        && (((static_cast<size_t>(c) * N) & 7) == 0);
    const int n_vec = aligned ? (N & ~7) : 0;
    for (int i = tid * 8; i < n_vec; i += 256 * 8) {
        int4 value = *reinterpret_cast<const int4*>(row + i);
        const __half* hp = reinterpret_cast<const __half*>(&value);
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum += __half2float(hp[k]);
    }
    for (int i = n_vec + tid; i < N; i += 256) sum += __half2float(row[i]);
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) sum += __shfl_xor(sum, sh, 32);
    __shared__ float ws[8];
    if ((tid & 31) == 0) ws[tid >> 5] = sum;
    __syncthreads();
    if (tid < 8) {
        float total = ws[tid];
        #pragma unroll
        for (int sh = 4; sh > 0; sh >>= 1) total += __shfl_xor(total, sh, 32);
        if (tid == 0) DB[c] = __float2half(total);
    }
}

static inline bool v7_padded_geometry_ok(
    int B, int CI, int H, int Q, int R, int S, int D, int P, int HO, int NP
) {
    return B > 0 && CI > 0 && H > 0 && Q > 0 && R > 0 && S > 0 && D > 0
        && P >= 0 && HO > 0 && NP > 0
        && static_cast<int64_t>(B) * HO * Q <= NP
        && static_cast<int64_t>(B) * H * Q < 2147483000LL;
}

extern "C" int v7_im2col_padded_launch(
    const void* x, void* col, int B, int CI, int H, int Q, int R,
    int S, int D, int P, int HO, int NP, hipStream_t stream
) {
    if (!x || !col || !v7_padded_geometry_ok(B, CI, H, Q, R, S, D, P, HO, NP)) return -1;
    uint32_t hm, qm; int hs, qs;
    compute_fast_div(HO * Q, hm, hs);
    compute_fast_div(Q, qm, qs);
    dim3 grid((static_cast<uint32_t>(NP) + 255u) / 256u, CI);
    if (!grid_ok(grid)) return -3;
    hipLaunchKernelGGL(v7_im2col_padded_kernel, grid, dim3(256), 0, stream,
        static_cast<const __half*>(x), static_cast<__half*>(col),
        B, CI, H, Q, R, S, D, P, HO, NP, hm, hs, qm, qs);
    return static_cast<int>(hipGetLastError());
}

extern "C" int v7_col2im_padded_launch(
    const void* col, void* dx, int B, int CI, int H, int Q, int R,
    int S, int D, int P, int HO, int NP, hipStream_t stream
) {
    if (!col || !dx || !v7_padded_geometry_ok(B, CI, H, Q, R, S, D, P, HO, NP)) return -1;
    uint32_t hm, qm; int hs, qs;
    compute_fast_div(H * Q, hm, hs);
    compute_fast_div(Q, qm, qs);
    dim3 grid((static_cast<uint32_t>(B * H * Q) + 255u) / 256u, CI);
    if (!grid_ok(grid)) return -3;
    hipLaunchKernelGGL(v7_col2im_padded_kernel, grid, dim3(256), 0, stream,
        static_cast<const __half*>(col), static_cast<__half*>(dx),
        B, CI, H, Q, R, S, D, P, HO, NP, hm, hs, qm, qs);
    return static_cast<int>(hipGetLastError());
}

extern "C" int v7_cbn_padded_to_bcn_launch(
    const void* src, const void* bias, void* dst, int B, int C, int L,
    int NP, int has_bias, hipStream_t stream
) {
    if (!src || !dst || B <= 0 || C <= 0 || L <= 0
        || static_cast<int64_t>(B) * L > NP || (has_bias && !bias)) return -1;
    const bool vec8 = ((L & 7) == 0) && ((NP & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(src) & 15) == 0)
        && ((reinterpret_cast<uintptr_t>(dst) & 15) == 0);
    const int leff = vec8 ? (L >> 3) : L;
    uint32_t lm; int ls;
    compute_fast_div(leff, lm, ls);
    dim3 grid((static_cast<uint32_t>(B * leff) + 255u) / 256u, C);
    if (!grid_ok(grid)) return -3;
    const __half* x = static_cast<const __half*>(src);
    const __half* b = static_cast<const __half*>(bias);
    __half* y = static_cast<__half*>(dst);
    if (vec8 && has_bias)
        hipLaunchKernelGGL((v7_cbn_padded_to_bcn_kernel<true, true>), grid, dim3(256), 0, stream, x, b, y, B, C, L, NP, lm, ls);
    else if (vec8)
        hipLaunchKernelGGL((v7_cbn_padded_to_bcn_kernel<false, true>), grid, dim3(256), 0, stream, x, b, y, B, C, L, NP, lm, ls);
    else if (has_bias)
        hipLaunchKernelGGL((v7_cbn_padded_to_bcn_kernel<true, false>), grid, dim3(256), 0, stream, x, b, y, B, C, L, NP, lm, ls);
    else
        hipLaunchKernelGGL((v7_cbn_padded_to_bcn_kernel<false, false>), grid, dim3(256), 0, stream, x, b, y, B, C, L, NP, lm, ls);
    return static_cast<int>(hipGetLastError());
}

extern "C" int v7_bcn_to_cbn_padded_launch(
    const void* src, void* dst, int B, int C, int L, int NP, hipStream_t stream
) {
    if (!src || !dst || B <= 0 || C <= 0 || L <= 0 || static_cast<int64_t>(B) * L > NP) return -1;
    const bool vec8 = ((L & 7) == 0) && ((NP & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(src) & 15) == 0)
        && ((reinterpret_cast<uintptr_t>(dst) & 15) == 0);
    const int leff = vec8 ? (L >> 3) : L;
    const int neff = vec8 ? (NP >> 3) : NP;
    uint32_t lm; int ls;
    compute_fast_div(leff, lm, ls);
    dim3 grid((static_cast<uint32_t>(neff) + 255u) / 256u, C);
    if (!grid_ok(grid)) return -3;
    if (vec8)
        hipLaunchKernelGGL((v7_bcn_to_cbn_padded_kernel<true>), grid, dim3(256), 0, stream,
            static_cast<const __half*>(src), static_cast<__half*>(dst), B, C, L, NP, lm, ls);
    else
        hipLaunchKernelGGL((v7_bcn_to_cbn_padded_kernel<false>), grid, dim3(256), 0, stream,
            static_cast<const __half*>(src), static_cast<__half*>(dst), B, C, L, NP, lm, ls);
    return static_cast<int>(hipGetLastError());
}

extern "C" int v7_bias_grad_cn_padded_launch(
    const void* src, void* db, int C, int N, int NP, hipStream_t stream
) {
    if (!src || !db || C <= 0 || N <= 0 || NP < N) return -1;
    hipLaunchKernelGGL(v7_bias_grad_cn_padded_kernel, dim3(C), dim3(256), 0, stream,
        static_cast<const __half*>(src), static_cast<__half*>(db), N, NP);
    return static_cast<int>(hipGetLastError());
}
