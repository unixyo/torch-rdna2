// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// Variants 0..3: original vector temporal loads. 4/5: coalesced scalar loads
// (BM128/BM64, BK32). 6/7 add B*T column flattening with per-batch bounds.
// Packed implicit Conv1d. Packing weights costs O(CI*CO*R), rather than
// materializing O(B*T*CI*R) activation columns. The K contraction is over
// adjacent channels, with tap-major weights and coalesced temporal X loads.
// All reductions accumulate FP32; no atomics or global activation col buffer.
template<bool DX>
__global__ void v7_pack_conv_weights(const __half* __restrict__ w,
                                    half2_t* __restrict__ packed,
                                    int CI, int CO, int R) {
    const int M = DX ? CI : CO, K = DX ? CO : CI;
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= R * (K / 2) * M) return;
    const int m = q % M, k2 = (q / M) % (K / 2), r = q / (M * (K / 2));
    if constexpr (DX) {
        packed[q] = make_h2(w[(static_cast<size_t>(2*k2)*CI+m)*R+r],
                             w[(static_cast<size_t>(2*k2+1)*CI+m)*R+r]);
    } else {
        packed[q] = make_h2(w[(static_cast<size_t>(m)*CI+2*k2)*R+r],
                             w[(static_cast<size_t>(m)*CI+2*k2+1)*R+r]);
    }
}

template<int BM, int BK, bool DX, bool BIAS, bool COALESCED=false, bool FLAT_N=false>
__launch_bounds__(256)
__global__ void v7_c1d_packed_implicit(
    const __half* __restrict__ x, const half2_t* __restrict__ w,
    const __half* __restrict__ bias, __half* __restrict__ y,
    int B, int M, int K, int T, int R, int D, int P
) {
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
                pb[u]=make_h2(h0,h1);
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
                for(int j=0;j<8;++j) pb[chunk*8+j]=make_h2(h0[j],h1[j]);
            } else {
                #pragma unroll
                for(int j=0;j<8;++j) {
                    const int t=t0+j;
                    h0[j]=(t>=0 && t<T)?xb[static_cast<size_t>(kk)*T+t]:__float2half(0);
                    h1[j]=(t>=0 && t<T)?xb[static_cast<size_t>(kk+1)*T+t]:__float2half(0);
                    pb[chunk*8+j]=make_h2(h0[j],h1[j]);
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
                pb[j]=make_h2(h0,h1);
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
                if(t<T) y[(static_cast<size_t>(batch)*M+m)*T+t]=__float2half(acc[i][j]+bv);
            }
        }
    }
}

extern "C" int v7_c1d_implicit_launch(
    const __half* x,const __half* w,const __half* bias,__half* y,void* packed,
    int B,int CI,int CO,int T,int R,int D,int P,int dx,int variant,hipStream_t stream
) {
    if(B<=0||CI<=0||CO<=0||T<=0||R<=0||D<=0||P<0||2*P!=D*(R-1)) return -1;
    if(CI%32||CO%32||packed==nullptr||variant<0||variant>7) return -2;
    const int M=dx?CI:CO,K=dx?CO:CI;
    const int BM=variant<4?((variant<2)?128:64):((variant&1)?64:128);
    const int BK=variant<4?((variant%2==0)?16:32):32;
    const bool flat_n=variant>=6;
    if(K%BK) return -2;
    auto wp=reinterpret_cast<half2_t*>(packed);
    if(dx) hipLaunchKernelGGL((v7_pack_conv_weights<true>),dim3((R*(K/2)*M+255)/256),dim3(256),0,stream,w,wp,CI,CO,R);
    else hipLaunchKernelGGL((v7_pack_conv_weights<false>),dim3((R*(K/2)*M+255)/256),dim3(256),0,stream,w,wp,CI,CO,R);
    dim3 grid((M+BM-1)/BM,((flat_n?B*T:T)+127)/128,flat_n?1:B);
    if(!grid_ok(grid)) return -3;
    #define V7_LAUNCH(MM,KK,XX,BB,CC,FF) hipLaunchKernelGGL((v7_c1d_packed_implicit<MM,KK,XX,BB,CC,FF>),grid,dim3(256),0,stream,x,wp,bias,y,B,M,K,T,R,D,P)
    #define V7_CHOOSE(MM,KK,CC,FF) do { if(dx) {V7_LAUNCH(MM,KK,true,false,CC,FF);} else if(bias) {V7_LAUNCH(MM,KK,false,true,CC,FF);} else {V7_LAUNCH(MM,KK,false,false,CC,FF);} } while(0)
    if(variant==0) V7_CHOOSE(128,16,false,false);
    else if(variant==1) V7_CHOOSE(128,32,false,false);
    else if(variant==2) V7_CHOOSE(64,16,false,false);
    else if(variant==3) V7_CHOOSE(64,32,false,false);
    else if(variant==4) V7_CHOOSE(128,32,true,false);
    else if(variant==5) V7_CHOOSE(64,32,true,false);
    else if(variant==6) V7_CHOOSE(128,32,true,true);
    else V7_CHOOSE(64,32,true,true);
    #undef V7_CHOOSE
    #undef V7_LAUNCH
    return static_cast<int>(hipGetLastError());
}
