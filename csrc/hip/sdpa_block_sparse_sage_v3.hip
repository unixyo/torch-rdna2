// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// Tier-2 video-only D128 block-sparse Sage, derived solely from this repository's
// MIT Sage v3 arithmetic. BM128/BN64, INT8 QK and FP16 PV, deterministic FP32
// online softmax; no atomics. The LUT replaces only the dense KV-tile traversal.
// Public Python guards control opt-in, video length, dense warmup, anchors,
// 3D locality/union, and measured quality. No second PV-pruning approximation.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

namespace {
typedef __fp16 h2bs3 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float dot2bs3(h2bs3 a, h2bs3 b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_fdot2(a, b, c, false);
#else
    return c;
#endif
}
__device__ __forceinline__ int32_t dot4bs3(int32_t a, int32_t b, int32_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    return c;
#endif
}
__device__ __forceinline__ uint32_t ph2bs3(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return __builtin_bit_cast(uint32_t, h);
}
__device__ __forceinline__ h2bs3 uh2bs3(uint32_t p) {
    return __builtin_bit_cast(h2bs3, p);
}
__device__ __forceinline__ uint32_t ld2bs3(const __half* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}
// Four independent sums hide load latency. Eight waves cooperate on 32
// channels; blocks over channels provide enough parallelism even for BH=16.
template<int D>
__launch_bounds__(256)
__global__ void rdna2_bs_kmean(
    const __half* __restrict__ K, float* __restrict__ mean, int NK) {
    const int c = blockIdx.x * 32 + (threadIdx.x & 31);
    const int w = threadIdx.x >> 5;
    const int bh = blockIdx.y;
    const size_t base = static_cast<size_t>(bh) * NK * D + c;
    float a = 0.0f, b = 0.0f, cc = 0.0f, d = 0.0f;
    for (int r = w; r < NK; r += 32) {
        a += __half2float(K[base + static_cast<size_t>(r) * D]);
        if (r + 8 < NK) b += __half2float(K[base + static_cast<size_t>(r+8) * D]);
        if (r + 16 < NK) cc += __half2float(K[base + static_cast<size_t>(r+16) * D]);
        if (r + 24 < NK) d += __half2float(K[base + static_cast<size_t>(r+24) * D]);
    }
    __shared__ float sums[8][32];
    sums[w][threadIdx.x & 31] = (a+b) + (cc+d);
    __syncthreads();
    if (w == 0) {
        float s = 0.0f;
        #pragma unroll
        for (int j=0; j<8; ++j) s += sums[j][threadIdx.x & 31];
        // A nonfinite future key must not poison otherwise valid causal rows.
        // Disabling centering for this channel preserves every finite key.
        mean[static_cast<size_t>(bh)*D+c] = isfinite(s) ? s / static_cast<float>(NK) : 0.0f;
    }
}

// Per-64-token absmax/RNE quantization. K centering occurs in FP32 without
// materializing a centered FP16 tensor. Invalid Q blocks use a negative scale
// as a rare-path flag for Q and K. The attention rare path marks only
// original nonfinite rows, allowing causal masking to remove future bad keys.
template<int D, bool CENTER_K>
__launch_bounds__(256)
__global__ void rdna2_bs_quant(
    const __half* __restrict__ X, const float* __restrict__ mean,
    int8_t* __restrict__ Xq, float* __restrict__ Xs,
    int N, int nb, float prescale) {
    constexpr int NC = D/4;
    const int tid = threadIdx.x, bh = blockIdx.y, blk = blockIdx.x;
    const int row = blk*64 + (tid>>2), col = (tid&3)*NC;
    const size_t base = (static_cast<size_t>(bh)*N + row)*D+col;
    float vals[NC];
    float mx = 0.0f;
    int invalid = 0;
    #pragma unroll
    for (int i=0; i<NC; ++i) {
        float v = row<N ? __half2float(X[base+i]) : 0.0f;
        if constexpr (CENTER_K)
            if (row<N) v -= mean[static_cast<size_t>(bh)*D+col+i];
        v *= prescale;
        invalid |= !isfinite(v);
        vals[i] = isfinite(v) ? v : 0.0f;
        mx = fmaxf(mx, fabsf(vals[i]));
    }
    #pragma unroll
    for (int off=16; off; off>>=1) {
        mx = fmaxf(mx, __shfl_xor(mx, off, 32));
        invalid |= __shfl_xor(invalid, off, 32);
    }
    __shared__ float maxima[8];
    __shared__ int invalids[8];
    if ((tid&31)==0) { maxima[tid>>5]=mx; invalids[tid>>5]=invalid; }
    __syncthreads();
    if (tid<32) {
        float m = tid<8 ? maxima[tid] : 0.0f;
        int bad = tid<8 ? invalids[tid] : 0;
        #pragma unroll
        for (int off=4; off; off>>=1) {
            m=fmaxf(m,__shfl_xor(m,off,32));
            bad|=__shfl_xor(bad,off,32);
        }
        if (tid==0) {
            float scale=fmaxf(m/127.0f,1e-7f);
            maxima[0]=scale;
            Xs[static_cast<size_t>(bh)*nb+blk] =
                bad ? -scale : scale;
        }
    }
    __syncthreads();
    if (row<N) {
        float inv=1.0f/maxima[0];
        int32_t* dst=reinterpret_cast<int32_t*>(Xq+base);
        #pragma unroll
        for (int i=0; i<NC/4; ++i) {
            uint32_t packed=0;
            #pragma unroll
            for (int j=0;j<4;++j) {
                float r=nearbyintf(vals[4*i+j]*inv);
                int v=static_cast<int>(fminf(127.0f,fmaxf(-127.0f,r)));
                packed|=static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v)))<<(8*j);
            }
            dst[i]=static_cast<int32_t>(packed);
        }
    }
}
// Q/K storage transposes packed features and XORs the token axis. The XOR
// distributes the four feature segments of each global load across LDS banks
// without padding. D128 BM128 Sage stays at the 32-KiB LDS boundary.
template<int PACKED_D, int TOKENS=64>
__device__ __forceinline__ int qkoffbs3(int feat, int token) {
    constexpr int PER=PACKED_D/4;
    return feat*TOKENS + (token ^ ((feat/PER)*8));
}

template<int D, bool SAGE, bool CAUSAL, int BM>
__attribute__((amdgpu_waves_per_eu(4,8)))
__launch_bounds__(256)
__global__ void rdna2_block_sparse_sage_v3_kernel(
    const __half* __restrict__ Q, const __half* __restrict__ K,
    const __half* __restrict__ V, const int8_t* __restrict__ Qq,
    const int8_t* __restrict__ Kq, const float* __restrict__ Qs,
    const float* __restrict__ Ks, __half* __restrict__ O,
    float* __restrict__ LSE, int NQ, int NK, float scale_log2e,
    const int32_t* __restrict__ lut, const int32_t* __restrict__ valid_block_num,
    int lut_capacity, int lut_per_head) {
    constexpr int F=D/(SAGE?4:2), DC=D/16, R=BM/16;
    const int tid=threadIdx.x, ty=tid>>4, tx=tid&15;
    const int bh=blockIdx.y, qstart=blockIdx.x*BM;
    const int qo=ty*R, ko=tx*4;
    const size_t qb=static_cast<size_t>(bh)*NQ*D;
    const size_t kb0=static_cast<size_t>(bh)*NK*D;
    __shared__ uint32_t qlds[F*BM];
    __shared__ uint32_t kvlds[D*32];
    {
        const int f0=(tid&3)*(F/4);
        #pragma unroll
        for(int pass=0;pass<BM/64;++pass) {
            const int row=pass*64+(tid>>2);
            #pragma unroll
            for(int j=0;j<F/4;++j) {
                uint32_t u=0;
                if(qstart+row<NQ) {
                    if constexpr(SAGE)
                        u=*reinterpret_cast<const uint32_t*>(Qq+qb+static_cast<size_t>(qstart+row)*D+(f0+j)*4);
                    else u=ld2bs3(Q+qb+static_cast<size_t>(qstart+row)*D+(f0+j)*2);
                }
                qlds[qkoffbs3<F,BM>(f0+j,row)]=u;
            }
        }
    }
    float qscale=1.0f;
    bool badq[R]={};
    if constexpr(SAGE) {
        qscale=Qs[static_cast<size_t>(bh)*((NQ+63)/64)+min((qstart+qo)/64,(NQ+63)/64-1)];
        if(qscale<0.0f) {
            qscale=-qscale;
            #pragma unroll
            for(int i=0;i<R;++i) {
                if(qstart+qo+i<NQ)
                    for(int d=0;d<D;++d)
                        badq[i]|=!isfinite(__half2float(Q[qb+static_cast<size_t>(qstart+qo+i)*D+d]));
            }
        }
    }
    float m[R],l[R];
    #pragma unroll
    for(int i=0;i<R;++i) { m[i]=-INFINITY; l[i]=0.0f; }
    float acc[R][DC];
    #pragma unroll
    for(int i=0;i<R;++i)
        #pragma unroll
        for(int j=0;j<DC;++j) acc[i][j]=0.0f;
    __syncthreads();
    // All workgroup lanes traverse the same validated LUT row. readfirstlane
    // explicitly keeps loop bounds and block IDs uniform in SGPRs.
    const int lut_row = (lut_per_head ? bh*((NQ+BM-1)/BM) : 0) + blockIdx.x;
    const int nktiles = (NK+63)/64;
    const int ntiles = min(lut_capacity, max(0, __builtin_amdgcn_readfirstlane(valid_block_num[lut_row])));
    for(int entry=0;entry<ntiles;++entry) {
        const int tile=__builtin_amdgcn_readfirstlane(lut[static_cast<size_t>(lut_row)*lut_capacity+entry]);
        if(static_cast<unsigned>(tile)>=static_cast<unsigned>(nktiles)) continue;
        const int ks0=tile*64;
        {
            const int row=tid>>2, f0=(tid&3)*(F/4);
            #pragma unroll
            for(int j=0;j<F/4;++j) {
                uint32_t u=0;
                if(ks0+row<NK) {
                    if constexpr(SAGE)
                        u=*reinterpret_cast<const uint32_t*>(Kq+kb0+static_cast<size_t>(ks0+row)*D+(f0+j)*4);
                    else u=ld2bs3(K+kb0+static_cast<size_t>(ks0+row)*D+(f0+j)*2);
                }
                kvlds[qkoffbs3<F>(f0+j,row)]=u;
            }
        }
        __syncthreads();
        float sf[R][4];
        if constexpr(SAGE) {
            int32_t si[R][4]={};
            #pragma nounroll
            for(int d=0;d<F;++d) {
                int32_t a[R],b[4];
                #pragma unroll
                for(int i=0;i<R;++i) a[i]=static_cast<int32_t>(qlds[qkoffbs3<F,BM>(d,qo+i)]);
                #pragma unroll
                for(int j=0;j<4;++j) b[j]=static_cast<int32_t>(kvlds[qkoffbs3<F>(d,ko+j)]);
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int i=0;i<R;++i)
                    #pragma unroll
                    for(int j=0;j<4;++j) si[i][j]=dot4bs3(a[i],b[j],si[i][j]);
                __builtin_amdgcn_sched_barrier(0);
            }
            float kscale=Ks[static_cast<size_t>(bh)*((NK+63)/64)+tile];
            bool badk[4]={};
            if(kscale<0.0f) {
                kscale=-kscale;
                #pragma unroll
                for(int j=0;j<4;++j)
                    if(ks0+ko+j<NK)
                        for(int d=0;d<D;++d)
                            badk[j]|=!isfinite(__half2float(K[kb0+static_cast<size_t>(ks0+ko+j)*D+d]));
            }
            const float sc=qscale*kscale;
            #pragma unroll
            for(int i=0;i<R;++i)
                #pragma unroll
                for(int j=0;j<4;++j) sf[i][j]=(badq[i]||badk[j])?NAN:static_cast<float>(si[i][j])*sc;
        } else {
            #pragma unroll
            for(int i=0;i<R;++i)
                #pragma unroll
                for(int j=0;j<4;++j) sf[i][j]=0.0f;
            #pragma nounroll
            for(int d=0;d<F;++d) {
                h2bs3 a[R],b[4];
                #pragma unroll
                for(int i=0;i<R;++i) a[i]=uh2bs3(qlds[qkoffbs3<F,BM>(d,qo+i)]);
                #pragma unroll
                for(int j=0;j<4;++j) b[j]=uh2bs3(kvlds[qkoffbs3<F>(d,ko+j)]);
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int i=0;i<R;++i)
                    #pragma unroll
                    for(int j=0;j<4;++j) sf[i][j]=dot2bs3(a[i],b[j],sf[i][j]);
                __builtin_amdgcn_sched_barrier(0);
            }
            #pragma unroll
            for(int i=0;i<R;++i)
                #pragma unroll
                for(int j=0;j<4;++j) sf[i][j]*=scale_log2e;
        }
        uint32_t pp0[R],pp1[R];
        #pragma unroll
        for(int i=0;i<R;++i) {
            float p[4];
            #pragma unroll
            for(int j=0;j<4;++j) {
                const int kc=ks0+ko+j;
                bool ok=kc<NK;
                if constexpr(CAUSAL) ok=ok && kc<=qstart+qo+i;
                p[j]=ok?sf[i][j]:-INFINITY;
            }
            float rm=fmaxf(fmaxf(p[0],p[1]),fmaxf(p[2],p[3]));
            #pragma unroll
            for(int off=8;off;off>>=1) rm=fmaxf(rm,__shfl_xor(rm,off,16));
            const float mn=fmaxf(m[i],rm);
            const float al=(m[i]==-INFINITY && mn==-INFINITY)?1.0f:exp2f(m[i]-mn);
            #pragma unroll
            for(int j=0;j<4;++j) p[j]=p[j]==-INFINITY?0.0f:exp2f(p[j]-mn);
            float sum=(p[0]+p[1])+(p[2]+p[3]);
            #pragma unroll
            for(int off=8;off;off>>=1) sum+=__shfl_xor(sum,off,16);
            l[i]=l[i]*al+sum; m[i]=mn;
            #pragma unroll
            for(int j=0;j<DC;++j) acc[i][j]*=al;
            pp0[i]=ph2bs3(p[0],p[1]); pp1[i]=ph2bs3(p[2],p[3]);
        }

        // K is dead now. Alias the same LDS bytes as packed token-pairs of V.
        __syncthreads();
        constexpr int VCOLS=D/8, PAIRS_PER_PASS=256/VCOLS;
        const int vc=(tid%VCOLS)*8;
        #pragma unroll
        for(int pass=0;pass<32/PAIRS_PER_PASS;++pass) {
            const int rp=pass*PAIRS_PER_PASS+tid/VCOLS;
            const int r0=ks0+rp*2,r1=r0+1;
            int4 v0=r0<NK?*reinterpret_cast<const int4*>(V+kb0+static_cast<size_t>(r0)*D+vc):make_int4(0,0,0,0);
            int4 v1=r1<NK?*reinterpret_cast<const int4*>(V+kb0+static_cast<size_t>(r1)*D+vc):make_int4(0,0,0,0);
            const __half* h0=reinterpret_cast<const __half*>(&v0);
            const __half* h1=reinterpret_cast<const __half*>(&v1);
            #pragma unroll
            for(int j=0;j<8;++j) {
                __half2 hv=__halves2half2(h0[j],h1[j]);
                kvlds[rp*D+vc+j]=__builtin_bit_cast(uint32_t,hv);
            }
        }
        __syncthreads();
        #pragma nounroll
        for(int pair=0;pair<16;++pair) {
            #pragma unroll
            for(int half=0;half<2;++half) {
                h2bs3 p[R],vv[DC];
                #pragma unroll
                for(int i=0;i<R;++i) p[i]=uh2bs3(__shfl(half?pp1[i]:pp0[i],pair,16));
                #pragma unroll
                for(int j=0;j<DC;++j) vv[j]=uh2bs3(kvlds[(pair*2+half)*D+(j/4)*64+tx*4+(j%4)]);
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int i=0;i<R;++i)
                    #pragma unroll
                    for(int j=0;j<DC;++j) acc[i][j]=dot2bs3(p[i],vv[j],acc[i][j]);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<R;++i) {
        const int row=qstart+qo+i;
        if(row<NQ) {
            // Equality to zero deliberately preserves NaN denominators.
            const float inv=l[i]==0.0f?0.0f:1.0f/l[i];
            __half* out=O+qb+static_cast<size_t>(row)*D;
            #pragma unroll
            for(int j=0;j<DC;j+=2)
                *reinterpret_cast<__half2*>(out+(j/4)*64+tx*4+(j%4))=__floats2half2_rn(acc[i][j]*inv,acc[i][j+1]*inv);
            if(LSE && tx==0) LSE[static_cast<size_t>(bh)*NQ+row]=m[i]+log2f(l[i]);
        }
    }
}
} // namespace

extern "C" int rdna2_block_sparse_sage_v3_launch(
    const __half* Q, const __half* K, const __half* V,
    const int32_t* lut, const int32_t* valid_block_num,
    int8_t* Qq, int8_t* Kq, float* Qs, float* Ks, float* Kmean,
    __half* O, int BH, int NQ, int NK, int lut_capacity, int lut_per_head,
    float pvthreshd, float sm_scale, hipStream_t stream) {
    if(!Q || !K || !V || !lut || !valid_block_num || !Qq || !Kq ||
       !Qs || !Ks || !Kmean || !O || BH<=0 || BH>65535 ||
       NQ<=0 || NK<=0 || NQ>16777215 || NK>16777215 ||
       lut_capacity<=0 || lut_capacity>(NK+63)/64 ||
       (lut_per_head!=0 && lut_per_head!=1) || pvthreshd!=0.0f ||
       !isfinite(sm_scale) || fabsf(sm_scale)>1.0e25f) return -1;
    if(((reinterpret_cast<uintptr_t>(Q)|reinterpret_cast<uintptr_t>(K)|
         reinterpret_cast<uintptr_t>(V)|reinterpret_cast<uintptr_t>(Qq)|
         reinterpret_cast<uintptr_t>(Kq)|reinterpret_cast<uintptr_t>(O)|
         reinterpret_cast<uintptr_t>(Qs)|reinterpret_cast<uintptr_t>(Ks)|
         reinterpret_cast<uintptr_t>(Kmean))&15)!=0) return -1;
    if(((reinterpret_cast<uintptr_t>(lut)|reinterpret_cast<uintptr_t>(valid_block_num))&3)!=0) return -1;
    const int nq=(NQ+63)/64,nk=(NK+63)/64;
    hipLaunchKernelGGL((rdna2_bs_kmean<128>),dim3(4,BH),dim3(256),0,stream,K,Kmean,NK);
    hipError_t e=hipGetLastError(); if(e!=hipSuccess) return static_cast<int>(e);
    hipLaunchKernelGGL((rdna2_bs_quant<128,false>),dim3(nq,BH),dim3(256),0,stream,
                      Q,nullptr,Qq,Qs,NQ,nq,sm_scale*1.4426950408889634f);
    e=hipGetLastError(); if(e!=hipSuccess) return static_cast<int>(e);
    hipLaunchKernelGGL((rdna2_bs_quant<128,true>),dim3(nk,BH),dim3(256),0,stream,
                      K,Kmean,Kq,Ks,NK,nk,1.0f);
    e=hipGetLastError(); if(e!=hipSuccess) return static_cast<int>(e);
    hipLaunchKernelGGL((rdna2_block_sparse_sage_v3_kernel<128,true,false,128>),
                      dim3((NQ+127)/128,BH),dim3(256),0,stream,
                      Q,K,V,Qq,Kq,Qs,Ks,O,nullptr,NQ,NK,sm_scale*1.4426950408889634f,
                      lut,valid_block_num,lut_capacity,lut_per_head);
    return static_cast<int>(hipGetLastError());
}
