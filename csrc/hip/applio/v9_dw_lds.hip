// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// v9 opt-in exact dW layout experiment. Include after rdna2_dw_reduce_fp16.
// The accumulation, global loads, split order and FP16 conversion are copied
// verbatim from v8. Only LDS pitch/address permutation changes.
// 64 tile: 34,816 -> 32,768 B, xor swizzle removes 4-way LDS store conflicts.
// 128 tile: 33,792 -> 32,768 B, already conflict-free channel-major stores.
// The 32 KiB footprint permits four blocks per 128 KiB WGP in principle;
// measured compiler resources and timing, not this estimate, decide dispatch.
#pragma once

__attribute__((amdgpu_waves_per_eu(6, 8)))
__launch_bounds__(256)
__global__ void rdna2_v9_conv1d_dw_64x64x64_lds32(
    const __half* __restrict__ X,
    const __half* __restrict__ dY,
    float* __restrict__ PART,
    int B, int CI, int CO, int T, int R, int D, int P, int split_t
) {
    constexpr int BM = 64, BN = 64, BK = 64, BK2 = 32;
    const int n_oc = (CO + BM - 1) / BM;
    const int pid = blockIdx.x;
    const int oc0 = (pid % n_oc) * BM;
    const int ic0 = (pid / n_oc) * BN;
    const int rr = blockIdx.y;
    const int bs = blockIdx.z;
    const int b  = bs / split_t;
    const int st = bs % split_t;

    const int chunks_total = (T + BK - 1) / BK;
    const int chunks_per = (chunks_total + split_t - 1) / split_t;
    const int c_start = st * chunks_per;
    const int c_end = min(c_start + chunks_per, chunks_total);

    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;

    alignas(16) __shared__ half2_t As[2][BK2][BM];
    alignas(16) __shared__ half2_t Bs[2][BK2][BN];

    float acc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};

    if (c_start < c_end) {
        const int ch_loc = tid >> 2;
        const int t_seg  = (tid & 3) * 16;
        const int t_seg2 = t_seg >> 1;
        const int g_oc = oc0 + ch_loc;
        const int g_ic = ic0 + ch_loc;
        const int x_shift = rr * D - P;

        const __half* dy_row = (g_oc < CO) ? (dY + (static_cast<size_t>(b) * CO + g_oc) * T) : nullptr;
        const __half* x_row  = (g_ic < CI) ? (X  + (static_cast<size_t>(b) * CI + g_ic) * T) : nullptr;

        half2_t pa[8], pb[8];

        auto load_gmem = [&](int c_idx) {
            int t0 = c_idx * BK + t_seg;
            if (dy_row != nullptr && t0 + 15 < T && ((reinterpret_cast<uintptr_t>(dy_row + t0) & 15) == 0)) {
                int4 v0 = *reinterpret_cast<const int4*>(dy_row + t0);
                int4 v1 = *reinterpret_cast<const int4*>(dy_row + t0 + 8);
                const half2_t* h0 = reinterpret_cast<const half2_t*>(&v0);
                const half2_t* h1 = reinterpret_cast<const half2_t*>(&v1);
                pa[0]=h0[0]; pa[1]=h0[1]; pa[2]=h0[2]; pa[3]=h0[3];
                pa[4]=h1[0]; pa[5]=h1[1]; pa[6]=h1[2]; pa[7]=h1[3];
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    int tt = t0 + u * 2;
                    __half h0 = (dy_row != nullptr && tt < T) ? dy_row[tt] : __float2half(0.0f);
                    __half h1 = (dy_row != nullptr && tt+1 < T) ? dy_row[tt+1] : __float2half(0.0f);
                    pa[u] = make_h2(h0, h1);
                }
            }

            int xt0 = t0 + x_shift;
            if (x_row != nullptr && xt0 >= 0 && xt0 + 15 < T) {
                int aln = xt0 & ~7;
                if (aln + 23 < T && ((reinterpret_cast<uintptr_t>(x_row) & 15) == 0)) {
                    int off = xt0 & 7;
                    int4 w0 = *reinterpret_cast<const int4*>(x_row + aln);
                    int4 w1 = *reinterpret_cast<const int4*>(x_row + aln + 8);
                    int4 w2 = *reinterpret_cast<const int4*>(x_row + aln + 16);
                    const uint64_t* qa = reinterpret_cast<const uint64_t*>(&w0);
                    const uint64_t* qb = reinterpret_cast<const uint64_t*>(&w1);
                    const uint64_t* qc = reinterpret_cast<const uint64_t*>(&w2);
                    bool ge4 = (off >= 4);
                    uint64_t s0 = ge4 ? qa[1] : qa[0];
                    uint64_t s1 = ge4 ? qb[0] : qa[1];
                    uint64_t s2 = ge4 ? qb[1] : qb[0];
                    uint64_t s3 = ge4 ? qc[0] : qb[1];
                    uint64_t s4 = ge4 ? qc[1] : qc[0];
                    int sh = (off & 3) * 16;
                    uint64_t r0 = sh ? ((s0 >> sh) | (s1 << (64 - sh))) : s0;
                    uint64_t r1 = sh ? ((s1 >> sh) | (s2 << (64 - sh))) : s1;
                    uint64_t r2 = sh ? ((s2 >> sh) | (s3 << (64 - sh))) : s2;
                    uint64_t r3 = sh ? ((s3 >> sh) | (s4 << (64 - sh))) : s3;
                    *reinterpret_cast<uint64_t*>(&pb[0]) = r0;
                    *reinterpret_cast<uint64_t*>(&pb[2]) = r1;
                    *reinterpret_cast<uint64_t*>(&pb[4]) = r2;
                    *reinterpret_cast<uint64_t*>(&pb[6]) = r3;
                } else {
                    const __half* xp = x_row + xt0;
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) pb[u] = make_h2(xp[u*2], xp[u*2+1]);
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    int xt = xt0 + u * 2;
                    __half h0 = (x_row != nullptr && xt >= 0 && xt < T) ? x_row[xt] : __float2half(0.0f);
                    __half h1 = (x_row != nullptr && xt+1 >= 0 && xt+1 < T) ? x_row[xt+1] : __float2half(0.0f);
                    pb[u] = make_h2(h0, h1);
                }
            }
        };

        auto store_lds = [&](int buf) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int physical_ch = ch_loc ^ (8 * ((t_seg2 + u) >> 3));
                As[buf][t_seg2 + u][physical_ch] = pa[u];
                Bs[buf][t_seg2 + u][physical_ch] = pb[u];
            }
        };

        load_gmem(c_start);
        store_lds(0);
        __syncthreads();

        const int a_off = ty * 4, b_off = tx * 4;
        int buf = 0;
        for (int ci = c_start; ci < c_end; ++ci) {
            int nbuf = buf ^ 1;
            if (ci + 1 < c_end) load_gmem(ci + 1);
            __builtin_amdgcn_sched_barrier(0);
            #pragma nounroll
            for (int kk = 0; kk < BK2; ++kk) {
                const int swizzle = 8 * (kk >> 3);
                int4 av = *reinterpret_cast<const int4*>(&As[buf][kk][a_off ^ swizzle]);
                int4 bv = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off ^ swizzle]);
                const half2_t* a = reinterpret_cast<const half2_t*>(&av);
                const half2_t* b = reinterpret_cast<const half2_t*>(&bv);
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[i][0]=fdot2_f16(a[i],b[0],acc[i][0]); acc[i][1]=fdot2_f16(a[i],b[1],acc[i][1]);
                    acc[i][2]=fdot2_f16(a[i],b[2],acc[i][2]); acc[i][3]=fdot2_f16(a[i],b[3],acc[i][3]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            if (ci + 1 < c_end) {
                store_lds(nbuf);
                __syncthreads();
                buf = nbuf;
            }
        }
    }

    const size_t w_stride = static_cast<size_t>(CO) * CI * R;
    float* dst_bs = PART + static_cast<size_t>(bs) * w_stride;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int oc = oc0 + ty * 4 + i;
        if (oc >= CO) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int ic = ic0 + tx * 4 + j;
            if (ic >= CI) continue;
            dst_bs[(static_cast<size_t>(oc) * CI + ic) * R + rr] = acc[i][j];
        }
    }
}

template <bool DIRECT_FP16>
__attribute__((amdgpu_waves_per_eu(4, 8)))
__launch_bounds__(256)
__global__ void rdna2_v9_conv1d_dw_128x128x32_lds32(
    const __half* __restrict__ X,
    const __half* __restrict__ dY,
    float* __restrict__ PART,
    __half* __restrict__ DW,
    int B, int CI, int CO, int T, int R, int D, int P, int split_t
) {
    constexpr int BM = 128, BN = 128, BK = 32, BK2 = 16;
    const int n_oc = (CO + BM - 1) / BM;
    const int pid = blockIdx.x;
    const int oc0 = (pid % n_oc) * BM;
    const int ic0 = (pid / n_oc) * BN;
    const int rr = blockIdx.y;
    const int bs = blockIdx.z;
    const int b  = bs / split_t;
    const int st = bs % split_t;

    const int chunks_total = (T + BK - 1) / BK;
    const int chunks_per = (chunks_total + split_t - 1) / split_t;
    const int c_start = st * chunks_per;
    const int c_end = min(c_start + chunks_per, chunks_total);

    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;

    alignas(16) __shared__ half2_t As[2][BK2][BM];
    alignas(16) __shared__ half2_t Bs[2][BK2][BN];

    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    if (c_start < c_end) {
        // 32 consecutive channels per warp -> 0 LDS store bank conflicts!
        const int ch_loc = tid & 127;
        const int t_seg  = (tid >> 7) * 16;
        const int t_seg2 = t_seg >> 1;
        const int g_oc = oc0 + ch_loc;
        const int g_ic = ic0 + ch_loc;
        const int x_shift = rr * D - P;

        const __half* dy_row = (g_oc < CO) ? (dY + (static_cast<size_t>(b) * CO + g_oc) * T) : nullptr;
        const __half* x_row  = (g_ic < CI) ? (X  + (static_cast<size_t>(b) * CI + g_ic) * T) : nullptr;

        half2_t pa[8], pb[8];

        auto load_gmem = [&](int c_idx) {
            int t0 = c_idx * BK + t_seg;
            if (dy_row != nullptr && t0 + 15 < T && ((reinterpret_cast<uintptr_t>(dy_row + t0) & 15) == 0)) {
                int4 v0 = *reinterpret_cast<const int4*>(dy_row + t0);
                int4 v1 = *reinterpret_cast<const int4*>(dy_row + t0 + 8);
                const half2_t* h0 = reinterpret_cast<const half2_t*>(&v0);
                const half2_t* h1 = reinterpret_cast<const half2_t*>(&v1);
                pa[0]=h0[0]; pa[1]=h0[1]; pa[2]=h0[2]; pa[3]=h0[3];
                pa[4]=h1[0]; pa[5]=h1[1]; pa[6]=h1[2]; pa[7]=h1[3];
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    int tt = t0 + u * 2;
                    __half h0 = (dy_row != nullptr && tt < T) ? dy_row[tt] : __float2half(0.0f);
                    __half h1 = (dy_row != nullptr && tt + 1 < T) ? dy_row[tt + 1] : __float2half(0.0f);
                    pa[u] = make_h2(h0, h1);
                }
            }

            int xt0 = t0 + x_shift;
            if (x_row != nullptr && xt0 >= 0 && xt0 + 15 < T) {
                int aln = xt0 & ~7;
                if (aln + 23 < T && ((reinterpret_cast<uintptr_t>(x_row) & 15) == 0)) {
                    int off = xt0 & 7;
                    int4 w0 = *reinterpret_cast<const int4*>(x_row + aln);
                    int4 w1 = *reinterpret_cast<const int4*>(x_row + aln + 8);
                    int4 w2 = *reinterpret_cast<const int4*>(x_row + aln + 16);
                    const uint64_t* qa = reinterpret_cast<const uint64_t*>(&w0);
                    const uint64_t* qb = reinterpret_cast<const uint64_t*>(&w1);
                    const uint64_t* qc = reinterpret_cast<const uint64_t*>(&w2);
                    bool ge4 = (off >= 4);
                    uint64_t s0 = ge4 ? qa[1] : qa[0];
                    uint64_t s1 = ge4 ? qb[0] : qa[1];
                    uint64_t s2 = ge4 ? qb[1] : qb[0];
                    uint64_t s3 = ge4 ? qc[0] : qb[1];
                    uint64_t s4 = ge4 ? qc[1] : qc[0];
                    int sh = (off & 3) * 16;
                    uint64_t r0 = sh ? ((s0 >> sh) | (s1 << (64 - sh))) : s0;
                    uint64_t r1 = sh ? ((s1 >> sh) | (s2 << (64 - sh))) : s1;
                    uint64_t r2 = sh ? ((s2 >> sh) | (s3 << (64 - sh))) : s2;
                    uint64_t r3 = sh ? ((s3 >> sh) | (s4 << (64 - sh))) : s3;
                    *reinterpret_cast<uint64_t*>(&pb[0]) = r0;
                    *reinterpret_cast<uint64_t*>(&pb[2]) = r1;
                    *reinterpret_cast<uint64_t*>(&pb[4]) = r2;
                    *reinterpret_cast<uint64_t*>(&pb[6]) = r3;
                } else {
                    const __half* xp = x_row + xt0;
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) pb[u] = make_h2(xp[u * 2], xp[u * 2 + 1]);
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    int xt = xt0 + u * 2;
                    __half h0 = (x_row != nullptr && xt >= 0 && xt < T) ? x_row[xt] : __float2half(0.0f);
                    __half h1 = (x_row != nullptr && xt + 1 >= 0 && xt + 1 < T) ? x_row[xt + 1] : __float2half(0.0f);
                    pb[u] = make_h2(h0, h1);
                }
            }
        };

        auto store_lds = [&](int buf) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                As[buf][t_seg2 + u][ch_loc] = pa[u];
                Bs[buf][t_seg2 + u][ch_loc] = pb[u];
            }
        };

        load_gmem(c_start);
        store_lds(0);
        __syncthreads();

        const int a_off = ty * 4;
        const int b_off = tx * 4;
        int buf = 0;
        for (int ci = c_start; ci < c_end; ++ci) {
            int nbuf = buf ^ 1;
            if (ci + 1 < c_end) load_gmem(ci + 1);
            __builtin_amdgcn_sched_barrier(0);
            #pragma nounroll
            for (int kk = 0; kk < BK2; ++kk) {
                int4 bv0 = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off]);
                int4 bv1 = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off + 64]);
                int4 av0 = *reinterpret_cast<const int4*>(&As[buf][kk][a_off]);
                const half2_t* b0 = reinterpret_cast<const half2_t*>(&bv0);
                const half2_t* b1 = reinterpret_cast<const half2_t*>(&bv1);
                const half2_t* a0 = reinterpret_cast<const half2_t*>(&av0);
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[i][0]=fdot2_f16(a0[i],b0[0],acc[i][0]); acc[i][1]=fdot2_f16(a0[i],b0[1],acc[i][1]);
                    acc[i][2]=fdot2_f16(a0[i],b0[2],acc[i][2]); acc[i][3]=fdot2_f16(a0[i],b0[3],acc[i][3]);
                    acc[i][4]=fdot2_f16(a0[i],b1[0],acc[i][4]); acc[i][5]=fdot2_f16(a0[i],b1[1],acc[i][5]);
                    acc[i][6]=fdot2_f16(a0[i],b1[2],acc[i][6]); acc[i][7]=fdot2_f16(a0[i],b1[3],acc[i][7]);
                }
                int4 av1 = *reinterpret_cast<const int4*>(&As[buf][kk][a_off + 64]);
                const half2_t* a1 = reinterpret_cast<const half2_t*>(&av1);
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[i+4][0]=fdot2_f16(a1[i],b0[0],acc[i+4][0]); acc[i+4][1]=fdot2_f16(a1[i],b0[1],acc[i+4][1]);
                    acc[i+4][2]=fdot2_f16(a1[i],b0[2],acc[i+4][2]); acc[i+4][3]=fdot2_f16(a1[i],b0[3],acc[i+4][3]);
                    acc[i+4][4]=fdot2_f16(a1[i],b1[0],acc[i+4][4]); acc[i+4][5]=fdot2_f16(a1[i],b1[1],acc[i+4][5]);
                    acc[i+4][6]=fdot2_f16(a1[i],b1[2],acc[i+4][6]); acc[i+4][7]=fdot2_f16(a1[i],b1[3],acc[i+4][7]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            if (ci + 1 < c_end) {
                store_lds(nbuf);
                __syncthreads();
                buf = nbuf;
            }
        }
    }

    if constexpr (DIRECT_FP16) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int oc = oc0 + (i >= 4 ? 64 : 0) + ty * 4 + (i & 3);
            if (oc >= CO) continue;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int ic = ic0 + (j >= 4 ? 64 : 0) + tx * 4 + (j & 3);
                if (ic >= CI) continue;
                DW[(static_cast<size_t>(oc) * CI + ic) * R + rr] = __float2half(acc[i][j]);
            }
        }
    } else {
        const size_t w_stride = static_cast<size_t>(CO) * CI * R;
        float* dst_bs = PART + static_cast<size_t>(bs) * w_stride;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int oc = oc0 + (i >= 4 ? 64 : 0) + ty * 4 + (i & 3);
            if (oc >= CO) continue;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int ic = ic0 + (j >= 4 ? 64 : 0) + tx * 4 + (j & 3);
                if (ic >= CI) continue;
                dst_bs[(static_cast<size_t>(oc) * CI + ic) * R + rr] = acc[i][j];
            }
        }
    }
}


extern "C" int rdna2_v9_conv1d_dw_lds_launch(
    const __half* X, const __half* dY, float* PART, __half* DW,
    int B, int CI, int CO, int TI, int TO, int R, int S, int D, int P,
    int G, int split_t, hipStream_t stream) {
    if (!X || !dY || !DW || B <= 0 || TI <= 0 || TO <= 0 || S <= 0 ||
        D <= 0 || P < 0 || split_t <= 0) return -1;
    if (G != 1 || S != 1 || TI != TO || CI != CO ||
        (CI != 64 && CI != 128 && CI != 256) ||
        (R != 3 && R != 7 && R != 11) ||
        2LL * P != static_cast<int64_t>(D) * (R - 1)) return -2;
    const int64_t ns = static_cast<int64_t>(B) * split_t;
    const int64_t nw = static_cast<int64_t>(CO) * CI * R;
    if (ns > 0x7fffffffLL || nw > 0x7fffffffLL) return -1;
    const int total_splits = static_cast<int>(ns), total_w = static_cast<int>(nw);
    if (CI >= 128) {
        const int gx = ((CO + 127) / 128) * ((CI + 127) / 128);
        if (B == 1 && split_t == 1) {
            const dim3 grid(gx, R, 1);
            if (!grid_ok(grid)) return -3;
            hipLaunchKernelGGL((rdna2_v9_conv1d_dw_128x128x32_lds32<true>),
                grid, dim3(256), 0, stream, X, dY, nullptr, DW,
                B, CI, CO, TI, R, D, P, 1);
            return static_cast<int>(hipGetLastError());
        }
        if (!PART) return -1;
        const dim3 grid(gx, R, total_splits);
        if (!grid_ok(grid)) return -3;
        hipLaunchKernelGGL((rdna2_v9_conv1d_dw_128x128x32_lds32<false>),
            grid, dim3(256), 0, stream, X, dY, PART, DW,
            B, CI, CO, TI, R, D, P, split_t);
    } else {
        if (!PART) return -1;
        const dim3 grid(1, R, total_splits);
        if (!grid_ok(grid)) return -3;
        hipLaunchKernelGGL(rdna2_v9_conv1d_dw_64x64x64_lds32,
            grid, dim3(256), 0, stream, X, dY, PART,
            B, CI, CO, TI, R, D, P, split_t);
    }
    int rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;
    hipLaunchKernelGGL(rdna2_dw_reduce_fp16,
        dim3((static_cast<uint32_t>(total_w) + 255u) / 256u), dim3(256), 0, stream,
        PART, DW, total_w, total_splits);
    return static_cast<int>(hipGetLastError());
}
