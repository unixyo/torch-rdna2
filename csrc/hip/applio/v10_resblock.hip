// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// v10 nonlinear ResBlock: phi gather before convolution and residual epilogue.
// Included after v8 and v9 kernels; all legacy instantiations remain unchanged.
#pragma once
namespace v10_resblock {
__device__ __forceinline__ __half leaky(__half x) {
    const float z=__half2float(x);
    return __float2half_rn(z > 0.0f ? z : 0.1f*z);
}
template<int K>
__launch_bounds__(256)
__global__ void input_fused_kernel(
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
    v9_coset::coordinates(n, td, D, tm, ts, dm, ds, b, tile, residue);
    const int t0 = (4 * tile + 3 * group - (K - 1) / 2) * D + residue;
    const size_t base = (static_cast<size_t>(b) * C + c) * T;
    float d[6], v[6];
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        const int t = t0 + j * D;
        d[j] = (t >= 0 && t < T) ? __half2float(leaky(x[base + t])) : 0.0f;
    }
    v9_coset::input_transform(d, v);
    #pragma unroll
    for (int a = 0; a < 6; ++a)
        V[(static_cast<size_t>(a) * (NG * C) + gc) * nt + n] = __float2half_rn(v[a]);
}


// Reuse the overlap between the 3-tap groups of one F(4,3) output tile.
// K7: 18 loads -> 12 unique; K11: 24 -> 15. The Half phi boundary and
// arithmetic of each individual transform are unchanged.
template<int K>
__launch_bounds__(256)
__global__ void input_shared_kernel(
    const __half* __restrict__ x, __half* __restrict__ V,
    int C, int T, int D, int td, int nt,
    uint32_t tm, int ts, uint32_t dm, int ds) {
    constexpr int NG=(K+2)/3;
    constexpr int NU=3*NG+3;
    const int n=blockIdx.x*256+threadIdx.x,c=blockIdx.y;
    if(n>=nt)return;
    int b,tile,residue;
    v9_coset::coordinates(n,td,D,tm,ts,dm,ds,b,tile,residue);
    const int t0=(4*tile-(K-1)/2)*D+residue;
    const size_t base=(static_cast<size_t>(b)*C+c)*T;
    float values[NU];
    #pragma unroll
    for(int j=0;j<NU;++j) {
        const int t=t0+j*D;
        values[j]=(t>=0&&t<T)?__half2float(leaky(x[base+t])):0.0f;
    }
    #pragma unroll
    for(int group=0;group<NG;++group) {
        float d[6],v[6];
        #pragma unroll
        for(int j=0;j<6;++j)d[j]=values[3*group+j];
        v9_coset::input_transform(d,v);
        const int gc=group*C+c;
        #pragma unroll
        for(int a=0;a<6;++a)
            V[(static_cast<size_t>(a)*(NG*C)+gc)*nt+n]=__float2half_rn(v[a]);
    }
}

template<typename MType, bool BIAS, bool RESIDUAL>
__launch_bounds__(256)
__global__ void output_fused_kernel(
    const MType* __restrict__ M, const __half* __restrict__ bias,
    const __half* __restrict__ residual,
    __half* __restrict__ y, int C, int T, int D, int td, int nt,
    uint32_t tm, int ts, uint32_t dm, int ds) {
    const int n = blockIdx.x * 256 + threadIdx.x, c = blockIdx.y;
    if (n >= nt) return;
    int b, tile, residue;
    v9_coset::coordinates(n, td, D, tm, ts, dm, ds, b, tile, residue);
    float m[6], out[4];
    #pragma unroll
    for (int a = 0; a < 6; ++a)
        m[a] = static_cast<float>(M[(static_cast<size_t>(a) * C + c) * nt + n]);
    v9_coset::output_transform(m, out);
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
                const __half z = __float2half_rn(rounded + bv);
                y[base+t] = RESIDUAL ? __float2half_rn(__half2float(z) + __half2float(residual[base+t])) : z;
            } else {
                const __half z = __float2half_rn(out[j]);
                y[base+t] = RESIDUAL ? __float2half_rn(__half2float(z) + __half2float(residual[base+t])) : z;
            }
        }
    }
}

template <bool HAS_BIAS, bool RESIDUAL>

__attribute__((amdgpu_waves_per_eu(6, 8)))
__launch_bounds__(128)
__global__ void c32_fused_implicit(
    const __half* __restrict__ x,
    const half2_t* __restrict__ w_packed, // [R, 16, 32]
    const __half* __restrict__ bias,
    __half* __restrict__ y,
    int T, int R, int D, int P, const __half* __restrict__ residual
) {
    constexpr int BM = 32, BN = 128, BK2 = 16;
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int ty  = tid >> 4;                      // 0..7 -> 4 M rows
    const int tx  = tid & 15;                      // 0..15 -> 8 T cols
    const int bt  = static_cast<int>(blockIdx.y) * BN;
    const int batch = static_cast<int>(blockIdx.z);

    alignas(16) __shared__ half2_t a[2][BK2][BM + 4];
    alignas(16) __shared__ half2_t b[2][BK2][BN + 4];

    half2_t pa[4];
    half2_t pb[16];
    float acc[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    const __half* xb = x + static_cast<size_t>(batch) * 32 * T;
    const bool t_aln = ((T & 7) == 0) && ((reinterpret_cast<uintptr_t>(xb) & 15u) == 0u);

    auto load = [&](int rr) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int q = tid + u * 128; // 0..511 = 16 * 32
            pa[u] = w_packed[rr * 512 + q];
        }
        const int shift = rr * D - P;
        const int t0 = bt + (tid & 15) * 8 + shift;
        #pragma unroll
        for (int chunk = 0; chunk < 2; ++chunk) {
            const int kk = 2 * ((tid >> 4) + chunk * 8); // 0, 2, ..., 30
            __half h0[8], h1[8];
            if (t0 >= 0 && t0 + 7 < T && t_aln && ((t0 & ~7) + 15 < T)) {
                load_8half_aligned_pair(xb + static_cast<size_t>(kk) * T, t0, h0);
                load_8half_aligned_pair(xb + static_cast<size_t>(kk + 1) * T, t0, h1);
                #pragma unroll
                for (int j = 0; j < 8; ++j) pb[chunk * 8 + j] = make_h2(leaky(h0[j]), leaky(h1[j]));
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int t = t0 + j;
                    const __half v0 = (t >= 0 && t < T) ? xb[static_cast<size_t>(kk) * T + t] : __float2half(0.0f);
                    const __half v1 = (t >= 0 && t < T) ? xb[static_cast<size_t>(kk + 1) * T + t] : __float2half(0.0f);
                    pb[chunk * 8 + j] = make_h2(leaky(v0), leaky(v1));
                }
            }
        }
    };

    auto put = [&](int buf) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int q = tid + u * 128;
            a[buf][q >> 5][q & 31] = pa[u];
        }
        #pragma unroll
        for (int chunk = 0; chunk < 2; ++chunk) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                b[buf][(tid >> 4) + chunk * 8][(tid & 15) * 8 + j] = pb[chunk * 8 + j];
            }
        }
    };

    load(0);
    put(0);
    __syncthreads();
    int buf = 0;
    for (int rr = 0; rr < R; ++rr) {
        if (rr + 1 < R) load(rr + 1);
        __builtin_amdgcn_sched_barrier(0);
        #pragma nounroll
        for (int kk = 0; kk < BK2; ++kk) {
            const int4 av  = *reinterpret_cast<const int4*>(&a[buf][kk][ty * 4]);
            const int4 bv0 = *reinterpret_cast<const int4*>(&b[buf][kk][tx * 4]);
            const int4 bv1 = *reinterpret_cast<const int4*>(&b[buf][kk][64 + tx * 4]);
            const half2_t* aa  = reinterpret_cast<const half2_t*>(&av);
            const half2_t* bb0 = reinterpret_cast<const half2_t*>(&bv0);
            const half2_t* bb1 = reinterpret_cast<const half2_t*>(&bv1);
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j]     = fdot2_f16(aa[i], bb0[j], acc[i][j]);
                    acc[i][j + 4] = fdot2_f16(aa[i], bb1[j], acc[i][j + 4]);
                }
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        if (rr + 1 < R) {
            put(buf ^ 1);
            __syncthreads();
            buf ^= 1;
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = ty * 4 + i;
        const float bv = HAS_BIAS ? __half2float(bias[m]) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int t = bt + tx * 4 + (j & 3) + (j >> 2) * 64;
            if (t < T) {
                const size_t q=(static_cast<size_t>(batch)*32+m)*T+t;
                const __half z=HAS_BIAS ? v8_exact::add_bias_two_round(acc[i][j], bv) : __float2half_rn(acc[i][j]);
                y[q]=RESIDUAL ? __float2half_rn(__half2float(z)+__half2float(residual[q])) : z;
            }
        }
    }
}


template<bool BIAS, bool RESIDUAL>
__launch_bounds__(256)
__global__ void c64_fused_implicit(
    const __half* __restrict__ x, const half2_t* __restrict__ w,
    const __half* __restrict__ bias, __half* __restrict__ y,
    int B, int M, int K, int T, int R, int D, int P, const __half* __restrict__ residual
) {
    constexpr int BM=64, BK=32; constexpr bool DX=false, COALESCED=false, FLAT_N=false;
    constexpr int BN=128, K2=BK/2, AM=BM/16;
    constexpr int AP=K2*BM/256, BP=K2*BN/256;
    const int tid=threadIdx.x, ty=tid/16, tx=tid%16;
    const int bm=blockIdx.x*BM, bt=blockIdx.y*BN, batch=blockIdx.z;
    alignas(16) __shared__ half2_t a[2][K2][BM+4];
    alignas(16) __shared__ half2_t b[2][K2][BN+4];
    half2_t pa[AP], pb[BP];
    float acc[AM][8];
    #pragma unroll
    for(int i=0;i<AM;++i)
        #pragma unroll
        for(int j=0;j<8;++j) acc[i][j]=0;
    const __half* xb=x+static_cast<size_t>(batch)*K*T;
    const int nblocks=K/BK;
    const int nsteps=R*nblocks;
    int tap=0,kblock=0;
    auto load = [&](int rr,int kb) {
        #pragma unroll
        for(int u=0;u<AP;++u) {
            int q=tid+u*256, lm=q%BM, kk=q/BM;
            pa[u]=(bm+lm<M)?w[(static_cast<size_t>(rr)*(K/2)+kb*K2+kk)*M+bm+lm]:zero_h2();
        }
        if constexpr (COALESCED) {
            // One wave loads adjacent temporal elements. The same lane's
            // later iterations visit other channel pairs; every LDS store is
            // consecutive across lanes, avoiding the strided-store conflicts.
            const int gn=bt+(tid%BN);
            const int load_batch=FLAT_N?(gn/T):batch;
            const int local_t=FLAT_N?(gn%T):gn;
            const int shift=DX?(P-rr*D):(rr*D-P);
            const int input_t=local_t+shift;
            const bool valid=(FLAT_N?gn<B*T:gn<T) && input_t>=0 && input_t<T;
            #pragma unroll
            for(int u=0;u<BP;++u) {
                const int pair=(tid/BN)+u*(256/BN);
                const int channel=kb*BK+2*pair;
                const size_t index=(static_cast<size_t>(load_batch)*K+channel)*T;
                const __half h0=valid?x[index+input_t]:__float2half(0);
                const __half h1=valid?x[index+T+input_t]:__float2half(0);
                pb[u]=make_h2(leaky(h0),leaky(h1));
            }
        } else {
        // Each group of 16 lanes reads 128 adjacent timesteps from two channels.
        #pragma unroll
        for(int chunk=0;chunk<BP/8;++chunk) {
            const int kk=kb*BK+2*((tid/16)+chunk*16);
            const int shift=DX?(P-rr*D):(rr*D-P);
            const int t0=bt+(tid%16)*8+shift;
            __half h0[8],h1[8];
            if(t0>=0 && t0+7<T && ((T&7)==0) && ((t0&~7)+15<T)
                    && ((reinterpret_cast<uintptr_t>(xb)&15)==0)) {
                load_8half_aligned_pair(xb+static_cast<size_t>(kk)*T,t0,h0);
                load_8half_aligned_pair(xb+static_cast<size_t>(kk+1)*T,t0,h1);
                #pragma unroll
                for(int j=0;j<8;++j) pb[chunk*8+j]=make_h2(leaky(h0[j]),leaky(h1[j]));
            } else {
                #pragma unroll
                for(int j=0;j<8;++j) {
                    const int t=t0+j;
                    h0[j]=(t>=0 && t<T)?xb[static_cast<size_t>(kk)*T+t]:__float2half(0);
                    h1[j]=(t>=0 && t<T)?xb[static_cast<size_t>(kk+1)*T+t]:__float2half(0);
                    pb[chunk*8+j]=make_h2(leaky(h0[j]),leaky(h1[j]));
                }
            }
        }
        if constexpr (BK==16) {
            // Eight K pairs, 32 lanes per pair; each lane owns four T values.
            const int kk=kb*BK+2*(tid/32);
            const int shift=DX?(P-rr*D):(rr*D-P);
            const int t0=bt+(tid%32)*4+shift;
            #pragma unroll
            for(int j=0;j<4;++j) {
                int t=t0+j;
                __half h0=(t>=0 && t<T)?xb[static_cast<size_t>(kk)*T+t]:__float2half(0);
                __half h1=(t>=0 && t<T)?xb[static_cast<size_t>(kk+1)*T+t]:__float2half(0);
                pb[j]=make_h2(leaky(h0),leaky(h1));
            }
        }
        }
    };
    auto put = [&](int buf) {
        #pragma unroll
        for(int u=0;u<AP;++u) {
            int q=tid+u*256;
            a[buf][q/BM][q%BM]=pa[u];
        }
        if constexpr(COALESCED) {
            #pragma unroll
            for(int u=0;u<BP;++u) {
                const int q=tid+u*256;
                b[buf][q/BN][q%BN]=pb[u];
            }
        } else if constexpr(BK==16) {
            #pragma unroll
            for(int j=0;j<4;++j) b[buf][tid/32][(tid%32)*4+j]=pb[j];
        } else {
            #pragma unroll
            for(int chunk=0;chunk<BP/8;++chunk)
                #pragma unroll
                for(int j=0;j<8;++j)
                    b[buf][(tid/16)+chunk*16][(tid%16)*8+j]=pb[chunk*8+j];
        }
    };
    load(0,0);put(0);__syncthreads();
    int buf=0;
    for(int s=0;s<nsteps;++s) {
        if(++kblock==nblocks) {kblock=0;++tap;}
        if(s+1<nsteps) load(tap,kblock);
        __builtin_amdgcn_sched_barrier(0);
        #pragma nounroll
        for(int kk=0;kk<K2;++kk) {
            int4 av0=*reinterpret_cast<const int4*>(&a[buf][kk][ty*4]);
            int4 bv0=*reinterpret_cast<const int4*>(&b[buf][kk][tx*4]);
            int4 bv1=*reinterpret_cast<const int4*>(&b[buf][kk][64+tx*4]);
            const half2_t* aa0=reinterpret_cast<const half2_t*>(&av0);
            const half2_t* bb0=reinterpret_cast<const half2_t*>(&bv0);
            const half2_t* bb1=reinterpret_cast<const half2_t*>(&bv1);
            half2_t aa[AM];
            #pragma unroll
            for(int i=0;i<4;++i) aa[i]=aa0[i];
            if constexpr(BM==128) {
                int4 av1=*reinterpret_cast<const int4*>(&a[buf][kk][64+ty*4]);
                const half2_t* aa1=reinterpret_cast<const half2_t*>(&av1);
                #pragma unroll
                for(int i=0;i<4;++i) aa[4+i]=aa1[i];
            }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for(int i=0;i<AM;++i) {
                #pragma unroll
                for(int j=0;j<4;++j) {
                    acc[i][j]=fdot2_f16(aa[i],bb0[j],acc[i][j]);
                    acc[i][j+4]=fdot2_f16(aa[i],bb1[j],acc[i][j+4]);
                }
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        if(s+1<nsteps) {put(buf^1);__syncthreads();buf^=1;}
    }
    #pragma unroll
    for(int i=0;i<AM;++i) {
        const int m=bm+ty*4+(i%4)+(i/4)*64;
        if(m>=M) continue;
        const float bv=BIAS?__half2float(bias[m]):0.0f;
        #pragma unroll
        for(int j=0;j<8;++j) {
            const int t=bt+tx*4+(j%4)+(j/4)*64;
            if constexpr(FLAT_N) {
                if(t<B*T) {
                    const int out_batch=t/T, out_t=t%T;
                    y[(static_cast<size_t>(out_batch)*M+m)*T+out_t]=__float2half(acc[i][j]+bv);
                }
            } else {
                if(t<T) {
                    const size_t q=(static_cast<size_t>(batch)*M+m)*T+t;
                    const __half z=__float2half_rn(acc[i][j]+bv); // same C64 bias boundary as v7 implicit
                    y[q]=RESIDUAL ? __float2half_rn(__half2float(z)+__half2float(residual[q])) : z;
                }
            }
        }
    }
}


template<bool ADD>
__launch_bounds__(256)
__global__ void leaky_grad_kernel(const __half* grad,const __half* source,const __half* skip,
                                  __half* out,size_t n) {
    const size_t i=static_cast<size_t>(blockIdx.x)*256+threadIdx.x;
    if(i<n) {
        float z=__half2float(grad[i]) * (__half2float(source[i])>0.0f ? 1.0f : 0.1f);
        // Preserve rounded Half activation-gradient before residual accumulation.
        const __half h=__float2half_rn(z);
        out[i]=ADD ? __float2half_rn(__half2float(h)+__half2float(skip[i])) : h;
    }
}
__launch_bounds__(256)
__global__ void leaky_pair_kernel(const __half* x,const __half* h,__half* ax,__half* ah,size_t n) {
    const size_t i=static_cast<size_t>(blockIdx.x)*256+threadIdx.x;
    if(i<n) {ax[i]=leaky(x[i]);ah[i]=leaky(h[i]);}
}
} // namespace v10_resblock
extern "C" int v10_coset_input_launch(const __half* x,__half* V,int B,int C,int T,int D,int K,int reuse,hipStream_t stream) {
    v9_coset::Geometry s;
    if(!x||!V||C<=0||(K!=3&&K!=7&&K!=11)||!v9_coset::geometry(B,T,D,s)) return -1;
    if(reuse && K!=3) {
        const dim3 shared_grid((uint32_t(s.nt)+255u)/256u,C);
        if(!grid_ok(shared_grid))return -3;
        #define V10_SHARED(KVAL) hipLaunchKernelGGL((v10_resblock::input_shared_kernel<KVAL>),shared_grid,dim3(256),0,stream,x,V,C,T,D,s.td,s.nt,s.td_mul,s.td_shift,s.d_mul,s.d_shift)
        if(K==7){V10_SHARED(7);}else{V10_SHARED(11);}
        #undef V10_SHARED
        return int(hipGetLastError());
    }
    const dim3 grid((uint32_t(s.nt)+255u)/256u,((K+2)/3)*C);
    if(!grid_ok(grid)) return -3;
    uint32_t cm;int cs;compute_fast_div(C,cm,cs);
    #define V10_INPUT(KVAL) hipLaunchKernelGGL((v10_resblock::input_fused_kernel<KVAL>),grid,dim3(256),0,stream,x,V,C,T,D,s.td,s.nt,s.td_mul,s.td_shift,s.d_mul,s.d_shift,cm,cs)
    if(K==3){V10_INPUT(3);}else if(K==7){V10_INPUT(7);}else{V10_INPUT(11);}
    #undef V10_INPUT
    return int(hipGetLastError());
}
// Inference may retain FP32 GEMM output until the inverse transform. The
// output, bias and residual rounding boundaries are identical in both modes.
extern "C" int v10_coset_output_launch(const void* M,const __half* bias,const __half* residual,
    __half* y,int B,int C,int T,int D,int fp32_m,hipStream_t stream) {
    v9_coset::Geometry s;
    if(!M||!y||C<=0||!v9_coset::geometry(B,T,D,s))return -1;
    const dim3 grid((uint32_t(s.nt)+255u)/256u,C);
    if(!grid_ok(grid))return -3;
    #define V10_OUT(MT,BB,RR) hipLaunchKernelGGL((v10_resblock::output_fused_kernel<MT,BB,RR>),grid,dim3(256),0,stream,static_cast<const MT*>(M),bias,residual,y,C,T,D,s.td,s.nt,s.td_mul,s.td_shift,s.d_mul,s.d_shift)
    #define V10_OUT_KIND(MT) if(bias&&residual){V10_OUT(MT,true,true);}else if(bias){V10_OUT(MT,true,false);}else if(residual){V10_OUT(MT,false,true);}else{V10_OUT(MT,false,false);}
    if(fp32_m){V10_OUT_KIND(float);}else{V10_OUT_KIND(__half);}
    #undef V10_OUT_KIND
    #undef V10_OUT
    return int(hipGetLastError());
}
extern "C" int v10_implicit_launch(const __half* x,const __half* w,const __half* bias,
    const __half* residual,__half* y,void* packed,int B,int C,int T,int R,int D,hipStream_t stream) {
    if(!x||!w||!y||!packed||B<=0||T<=0||(C!=32&&C!=64)||R<=0||D<=0)return -1;
    const int P=D*(R-1)/2;
    auto wp=reinterpret_cast<half2_t*>(packed);
    const dim3 grid(1,(uint32_t(T)+127u)/128u,B);
    if(!grid_ok(grid))return -3;
    hipLaunchKernelGGL((v7_pack_conv_weights<false>),dim3((R*(C/2)*C+255)/256),dim3(256),0,stream,w,wp,C,C,R);
    #define V10_SMALL(BB,RR) hipLaunchKernelGGL((v10_resblock::c32_fused_implicit<BB,RR>),grid,dim3(128),0,stream,x,wp,bias,y,T,R,D,P,residual)
    #define V10_BIG(BB,RR) hipLaunchKernelGGL((v10_resblock::c64_fused_implicit<BB,RR>),grid,dim3(256),0,stream,x,wp,bias,y,B,C,C,T,R,D,P,residual)
    if(C==32) {
        if(bias&&residual){V10_SMALL(true,true);}else if(bias){V10_SMALL(true,false);}else if(residual){V10_SMALL(false,true);}else{V10_SMALL(false,false);}
    }else{
        if(bias&&residual){V10_BIG(true,true);}else if(bias){V10_BIG(true,false);}else if(residual){V10_BIG(false,true);}else{V10_BIG(false,false);}
    }
    #undef V10_SMALL
    #undef V10_BIG
    return int(hipGetLastError());
}
extern "C" int v10_leaky_pair_launch(const __half* x,const __half* h,__half* ax,__half* ah,size_t n,hipStream_t stream) {
    hipLaunchKernelGGL(v10_resblock::leaky_pair_kernel,dim3((n+255)/256),dim3(256),0,stream,x,h,ax,ah,n);
    return int(hipGetLastError());
}
extern "C" int v10_leaky_grad_launch(const __half* grad,const __half* source,const __half* skip,__half* out,size_t n,hipStream_t stream) {
    if(skip)hipLaunchKernelGGL((v10_resblock::leaky_grad_kernel<true>),dim3((n+255)/256),dim3(256),0,stream,grad,source,skip,out,n);
    else hipLaunchKernelGGL((v10_resblock::leaky_grad_kernel<false>),dim3((n+255)/256),dim3(256),0,stream,grad,source,nullptr,out,n);
    return int(hipGetLastError());
}
