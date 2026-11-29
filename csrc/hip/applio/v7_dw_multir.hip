// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// V7 experimental multi-tap Conv1d dW. Include after rdna2_dw_reduce_fp16
// and before the main extern "C" launcher block in rdna2_applio_full.hip.
//
// Each tile shares one dY temporal block and one X block with a halo over NR
// neighboring filter taps. FP16 products accumulate in FP32. PART retains the
// v6.2 [B*split_t, CO, CI, R] contract; no atomics or FP16 partial reductions.
// This is opt-in until shape-specific measurements justify dispatch.
#pragma once

template<int BC, int NR>
__attribute__((amdgpu_waves_per_eu(4, 8)))
__launch_bounds__((BC == 32 ? 64 : 256))
__global__ void rdna2_v7_dw_multir_partial(
    const __half* __restrict__ X,
    const __half* __restrict__ dY,
    float* __restrict__ PART,
    int B, int CI, int CO, int T, int R, int D, int P, int split_t)
{
    constexpr int WG = BC == 32 ? 64 : 256;
    constexpr int BK = 32, BK2 = BK / 2, LDS_C = BC + 4;
    constexpr int LOAD_STRIDE = WG / BC;
    constexpr int A_SEGS = BK / 8;
    // x_shift is rounded down to an eight-half boundary. The halo includes
    // its maximum seven-half displacement and the remaining NR-1 taps, D<=5.
    constexpr int X_SEGS = (BK + 7 + (NR - 1) * 5 + 7) / 8;
    constexpr int X_K2 = X_SEGS * 4;
    constexpr int A_LOADS = (A_SEGS + LOAD_STRIDE - 1) / LOAD_STRIDE;
    constexpr int X_LOADS = (X_SEGS + LOAD_STRIDE - 1) / LOAD_STRIDE;

    const int num_oc = (CO + BC - 1) / BC;
    const int oc0 = (blockIdx.x % num_oc) * BC;
    const int ic0 = (blockIdx.x / num_oc) * BC;
    const int r0 = blockIdx.y * NR;
    const int bs = blockIdx.z;
    const int batch = bs / split_t, split = bs % split_t;
    const int chunks = (T + BK - 1) / BK;
    const int chunks_per = (chunks + split_t - 1) / split_t;
    const int c_start = split * chunks_per;
    const int c_end = min(c_start + chunks_per, chunks);

    const int tid = threadIdx.x;
    const int tx = BC == 32 ? (tid & 7) : (tid & 15);
    const int ty = BC == 32 ? (tid >> 3) : (tid >> 4);
    const int load_ch = tid % BC;
    const int load_seg = tid / BC;
    const int g_oc = oc0 + load_ch, g_ic = ic0 + load_ch;
    const int x_shift = r0 * D - P;
    const int x_offset = x_shift & 7;
    const int x_aligned_shift = x_shift - x_offset;

    alignas(16) __shared__ half2_t As[2][BK2][LDS_C];
    alignas(16) __shared__ half2_t Xs[2][X_K2][LDS_C];

    float acc[NR][4][4];
    #pragma unroll
    for (int r = 0; r < NR; ++r)
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[r][i][j] = 0.0f;

    if (c_start < c_end) {
        const __half* arow = g_oc < CO ?
            dY + (static_cast<size_t>(batch) * CO + g_oc) * T : nullptr;
        const __half* xrow = g_ic < CI ?
            X + (static_cast<size_t>(batch) * CI + g_ic) * T : nullptr;
        int4 pa[A_LOADS], px[X_LOADS];

        // Full interior segments use vector loads. The tail and padding path
        // assembles exact half bits without reading outside an input row.
        auto load_segment = [&](const __half* row, int t) {
            int4 value = make_int4(0, 0, 0, 0);
            if (row != nullptr && t >= 0 && t + 7 < T &&
                ((reinterpret_cast<uintptr_t>(row + t) & 15) == 0)) {
                value = *reinterpret_cast<const int4*>(row + t);
            } else {
                half2_t* dst = reinterpret_cast<half2_t*>(&value);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int q = t + 2 * u;
                    const __half lo = row != nullptr && q >= 0 && q < T ?
                        row[q] : __float2half(0.0f);
                    const __half hi = row != nullptr && q + 1 >= 0 && q + 1 < T ?
                        row[q + 1] : __float2half(0.0f);
                    dst[u] = make_h2(lo, hi);
                }
            }
            return value;
        };

        auto load_gmem = [&](int chunk) {
            const int t = chunk * BK;
            #pragma unroll
            for (int l = 0; l < A_LOADS; ++l) {
                const int seg = load_seg + l * LOAD_STRIDE;
                if (seg < A_SEGS) pa[l] = load_segment(arow, t + seg * 8);
            }
            #pragma unroll
            for (int l = 0; l < X_LOADS; ++l) {
                const int seg = load_seg + l * LOAD_STRIDE;
                if (seg < X_SEGS)
                    px[l] = load_segment(xrow, t + x_aligned_shift + seg * 8);
            }
        };

        auto store_lds = [&](int buf) {
            #pragma unroll
            for (int l = 0; l < A_LOADS; ++l) {
                const int seg = load_seg + l * LOAD_STRIDE;
                if (seg < A_SEGS) {
                    const half2_t* v = reinterpret_cast<const half2_t*>(&pa[l]);
                    #pragma unroll
                    for (int u = 0; u < 4; ++u)
                        As[buf][seg * 4 + u][load_ch] = v[u];
                }
            }
            #pragma unroll
            for (int l = 0; l < X_LOADS; ++l) {
                const int seg = load_seg + l * LOAD_STRIDE;
                if (seg < X_SEGS) {
                    const half2_t* v = reinterpret_cast<const half2_t*>(&px[l]);
                    #pragma unroll
                    for (int u = 0; u < 4; ++u)
                        Xs[buf][seg * 4 + u][load_ch] = v[u];
                }
            }
        };

        load_gmem(c_start);
        store_lds(0);
        __syncthreads();
        int buf = 0;
        const int a_off = ty * 4, b_off = tx * 4;
        for (int chunk = c_start; chunk < c_end; ++chunk) {
            const int nbuf = buf ^ 1;
            if (chunk + 1 < c_end) load_gmem(chunk + 1);
            __builtin_amdgcn_sched_barrier(0);
            #pragma nounroll
            for (int kk = 0; kk < BK2; ++kk) {
                const int4 av = *reinterpret_cast<const int4*>(&As[buf][kk][a_off]);
                const half2_t* a = reinterpret_cast<const half2_t*>(&av);
                #pragma unroll
                for (int r = 0; r < NR; ++r) {
                    const int shift = x_offset + r * D;
                    const int xk = kk + (shift >> 1);
                    int4 bv = *reinterpret_cast<const int4*>(&Xs[buf][xk][b_off]);
                    if (shift & 1) {
                        const int4 next = *reinterpret_cast<const int4*>(&Xs[buf][xk + 1][b_off]);
                        // Exact concatenation of the high half of this packed
                        // pair and the low half of the following packed pair.
                        bv.x = (static_cast<uint32_t>(bv.x) >> 16) |
                               (static_cast<uint32_t>(next.x) << 16);
                        bv.y = (static_cast<uint32_t>(bv.y) >> 16) |
                               (static_cast<uint32_t>(next.y) << 16);
                        bv.z = (static_cast<uint32_t>(bv.z) >> 16) |
                               (static_cast<uint32_t>(next.z) << 16);
                        bv.w = (static_cast<uint32_t>(bv.w) >> 16) |
                               (static_cast<uint32_t>(next.w) << 16);
                    }
                    const half2_t* x = reinterpret_cast<const half2_t*>(&bv);
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        acc[r][i][0] = fdot2_f16(a[i], x[0], acc[r][i][0]);
                        acc[r][i][1] = fdot2_f16(a[i], x[1], acc[r][i][1]);
                        acc[r][i][2] = fdot2_f16(a[i], x[2], acc[r][i][2]);
                        acc[r][i][3] = fdot2_f16(a[i], x[3], acc[r][i][3]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            if (chunk + 1 < c_end) {
                store_lds(nbuf);
                __syncthreads();
                buf = nbuf;
            }
        }
    }

    const size_t weight_stride = static_cast<size_t>(CO) * CI * R;
    float* out = PART + static_cast<size_t>(bs) * weight_stride;
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        if (r0 + r >= R) continue;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int oc = oc0 + ty * 4 + i;
            if (oc >= CO) continue;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ic = ic0 + tx * 4 + j;
                if (ic < CI)
                    out[(static_cast<size_t>(oc) * CI + ic) * R + r0 + r] = acc[r][i][j];
            }
        }
    }
}

template<int BC, int NR>
static inline int rdna2_v7_dw_multir_dispatch(
    const __half* X, const __half* dY, float* PART,
    int B, int CI, int CO, int T, int R, int D, int P, int split_t,
    hipStream_t stream)
{
    const dim3 grid(((CO + BC - 1) / BC) * ((CI + BC - 1) / BC),
                    (R + NR - 1) / NR, B * split_t);
    if (!grid_ok(grid)) return -3;
    hipLaunchKernelGGL((rdna2_v7_dw_multir_partial<BC, NR>), grid,
                      dim3(BC == 32 ? 64 : 256), 0, stream,
                      X, dY, PART, B, CI, CO, T, R, D, P, split_t);
    return static_cast<int>(hipGetLastError());
}


// C32 alternative: reuse dY while packing each tap into LDS once. This trades
// more LDS storage for removing odd-half reconstruction from every dot2 step.
__device__ __forceinline__ void v7_dw_load16(
    const __half* row, int t, int T, half2_t out[8])
{
    const int aligned = t & ~7;
    if (t >= 0 && aligned + 23 < T &&
        ((reinterpret_cast<uintptr_t>(row) & 15) == 0)) {
        const int off = t & 7;
        const int4 w0 = *reinterpret_cast<const int4*>(row + aligned);
        const int4 w1 = *reinterpret_cast<const int4*>(row + aligned + 8);
        const int4 w2 = *reinterpret_cast<const int4*>(row + aligned + 16);
        const uint64_t* a = reinterpret_cast<const uint64_t*>(&w0);
        const uint64_t* b = reinterpret_cast<const uint64_t*>(&w1);
        const uint64_t* c = reinterpret_cast<const uint64_t*>(&w2);
        const bool high = off >= 4;
        const uint64_t s0=high?a[1]:a[0], s1=high?b[0]:a[1];
        const uint64_t s2=high?b[1]:b[0], s3=high?c[0]:b[1];
        const uint64_t s4=high?c[1]:c[0];
        const int shift=(off&3)*16;
        const uint64_t r0=shift?((s0>>shift)|(s1<<(64-shift))):s0;
        const uint64_t r1=shift?((s1>>shift)|(s2<<(64-shift))):s1;
        const uint64_t r2=shift?((s2>>shift)|(s3<<(64-shift))):s2;
        const uint64_t r3=shift?((s3>>shift)|(s4<<(64-shift))):s3;
        *reinterpret_cast<uint64_t*>(out+0)=r0;
        *reinterpret_cast<uint64_t*>(out+2)=r1;
        *reinterpret_cast<uint64_t*>(out+4)=r2;
        *reinterpret_cast<uint64_t*>(out+6)=r3;
    } else {
        #pragma unroll
        for(int u=0;u<8;++u) {
            const int q=t+2*u;
            out[u]=make_h2(q>=0&&q<T?row[q]:__float2half(0),
                          q+1>=0&&q+1<T?row[q+1]:__float2half(0));
        }
    }
}

template<int NR>
__attribute__((amdgpu_waves_per_eu(NR == 4 ? 3 : 4, 8)))
__launch_bounds__(64)
__global__ void rdna2_v7_dw_c32_prepacked(
    const __half* __restrict__ X, const __half* __restrict__ dY,
    float* __restrict__ PART, int T,int R,int D,int P,int split_t)
{
    const int tid=threadIdx.x, ch=tid&31, tseg=(tid>>5)*16;
    const int tx=tid&7,ty=tid>>3,bs=blockIdx.z;
    const int batch=bs/split_t,split=bs%split_t,r0=blockIdx.y*NR;
    const int chunks=(T+31)/32, per=(chunks+split_t-1)/split_t;
    const int begin=split*per,end=min(begin+per,chunks);
    alignas(16) __shared__ half2_t As[2][16][36];
    alignas(16) __shared__ half2_t Bs[2][NR][16][36];
    float acc[NR][4][4];
    #pragma unroll
    for(int r=0;r<NR;++r)
        #pragma unroll
        for(int i=0;i<4;++i)
            #pragma unroll
            for(int j=0;j<4;++j) acc[r][i][j]=0;
    if(begin<end) {
        const __half* ar=dY+(static_cast<size_t>(batch)*32+ch)*T;
        const __half* xr=X+(static_cast<size_t>(batch)*32+ch)*T;
        half2_t pa[8],pb[NR][8];
        auto load=[&](int chunk) {
            const int t=chunk*32+tseg;
            v7_dw_load16(ar,t,T,pa);
            #pragma unroll
            for(int r=0;r<NR;++r)
                v7_dw_load16(xr,t+(r0+r)*D-P,T,pb[r]);
        };
        auto put=[&](int buf) {
            #pragma unroll
            for(int u=0;u<8;++u) {
                As[buf][tseg/2+u][ch]=pa[u];
                #pragma unroll
                for(int r=0;r<NR;++r) Bs[buf][r][tseg/2+u][ch]=pb[r][u];
            }
        };
        load(begin);put(0);__syncthreads();
        int buf=0;
        for(int chunk=begin;chunk<end;++chunk) {
            if(chunk+1<end) load(chunk+1);
            __builtin_amdgcn_sched_barrier(0);
            #pragma nounroll
            for(int kk=0;kk<16;++kk) {
                const int4 av=*reinterpret_cast<const int4*>(&As[buf][kk][ty*4]);
                const half2_t* a=reinterpret_cast<const half2_t*>(&av);
                #pragma unroll
                for(int r=0;r<NR;++r) {
                    const int4 bv=*reinterpret_cast<const int4*>(&Bs[buf][r][kk][tx*4]);
                    const half2_t* b=reinterpret_cast<const half2_t*>(&bv);
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for(int i=0;i<4;++i) {
                        acc[r][i][0]=fdot2_f16(a[i],b[0],acc[r][i][0]);
                        acc[r][i][1]=fdot2_f16(a[i],b[1],acc[r][i][1]);
                        acc[r][i][2]=fdot2_f16(a[i],b[2],acc[r][i][2]);
                        acc[r][i][3]=fdot2_f16(a[i],b[3],acc[r][i][3]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            if(chunk+1<end) {put(buf^1);__syncthreads();buf^=1;}
        }
    }
    float* out=PART+static_cast<size_t>(bs)*32*32*R;
    #pragma unroll
    for(int r=0;r<NR;++r) if(r0+r<R)
        #pragma unroll
        for(int i=0;i<4;++i)
            #pragma unroll
            for(int j=0;j<4;++j)
                out[((ty*4+i)*32+tx*4+j)*R+r0+r]=acc[r][i][j];
}

template<int NR>
static inline int rdna2_v7_dw_c32_prepacked_dispatch(
    const __half* X,const __half* dY,float* PART,
    int B,int T,int R,int D,int P,int split_t,hipStream_t stream)
{
    const dim3 grid(1,(R+NR-1)/NR,B*split_t);
    if(!grid_ok(grid)) return -3;
    hipLaunchKernelGGL((rdna2_v7_dw_c32_prepacked<NR>),grid,dim3(64),0,stream,
                      X,dY,PART,T,R,D,P,split_t);
    return static_cast<int>(hipGetLastError());
}

// Same base signature as v6.2, plus "taps" immediately before stream.
// taps=0 selects 3 for K=3 and 4 otherwise; 2/3/4 permit controlled tuning.
// C32-only taps=12/13/14 use tap-specific prepacked LDS (NR=taps-10).
extern "C" int rdna2_conv1d_dw_multir_launch(
    const __half* X, const __half* dY, float* PART, __half* DW,
    int B, int CI, int CO, int TI, int TO, int R, int S, int D, int P,
    int G, int split_t, int taps, hipStream_t stream)
{
    if (B <= 0 || CI <= 0 || CO <= 0 || TI <= 0 || split_t <= 0 ||
        X == nullptr || dY == nullptr || PART == nullptr || DW == nullptr) return -1;
    if (S != 1 || G != 1 || TO != TI || D < 1 || D > 5 || P < 0 ||
        TO != TI + 2 * P - D * (R - 1) ||
        (R != 3 && R != 7 && R != 11) ||
        CI != CO || (CI != 32 && CI != 64 && CI != 128)) return -2;
    if (taps == 0) taps = R == 3 ? 3 : 4;
    int rc = -2;
    if (CI == 32) {
        if (taps == 12) rc = rdna2_v7_dw_c32_prepacked_dispatch<2>(X,dY,PART,B,TI,R,D,P,split_t,stream);
        if (taps == 13) rc = rdna2_v7_dw_c32_prepacked_dispatch<3>(X,dY,PART,B,TI,R,D,P,split_t,stream);
        if (taps == 14) rc = rdna2_v7_dw_c32_prepacked_dispatch<4>(X,dY,PART,B,TI,R,D,P,split_t,stream);
        if (taps == 2) rc = rdna2_v7_dw_multir_dispatch<32, 2>(X,dY,PART,B,CI,CO,TI,R,D,P,split_t,stream);
        if (taps == 3) rc = rdna2_v7_dw_multir_dispatch<32, 3>(X,dY,PART,B,CI,CO,TI,R,D,P,split_t,stream);
        if (taps == 4) rc = rdna2_v7_dw_multir_dispatch<32, 4>(X,dY,PART,B,CI,CO,TI,R,D,P,split_t,stream);
    } else {
        if (taps == 2) rc = rdna2_v7_dw_multir_dispatch<64, 2>(X,dY,PART,B,CI,CO,TI,R,D,P,split_t,stream);
        if (taps == 3) rc = rdna2_v7_dw_multir_dispatch<64, 3>(X,dY,PART,B,CI,CO,TI,R,D,P,split_t,stream);
        if (taps == 4) rc = rdna2_v7_dw_multir_dispatch<64, 4>(X,dY,PART,B,CI,CO,TI,R,D,P,split_t,stream);
    }
    if (rc != 0) return rc;
    const int total_w = CO * CI * R;
    hipLaunchKernelGGL(rdna2_dw_reduce_fp16, dim3((total_w + 255) / 256), dim3(256),
                      0, stream, PART, DW, total_w, B * split_t);
    return static_cast<int>(hipGetLastError());
}
