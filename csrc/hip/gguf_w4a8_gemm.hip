// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// Native GGUF bytes -> cooperative LDS unpack -> exact int32 block dots.
// No full weight expansion, weight requantization, or floating point atomics.
#include "rdna2_isa.cuh"
#include <cmath>
using namespace rdna2_isa;
namespace {
template<int DT> __device__ __forceinline__ float get_x(const void* p, size_t i) {
    if constexpr(DT==0) return static_cast<const float*>(p)[i];
    if constexpr(DT==1) return __half2float(static_cast<const __half*>(p)[i]);
    return bf16_to_f32(static_cast<const uint16_t*>(p)[i]);
}
template<int DT> __device__ __forceinline__ void put_y(void* p,size_t i,float x) {
    if constexpr(DT==0) __builtin_nontemporal_store(x,static_cast<float*>(p)+i);
    else if constexpr(DT==1) {
        union { __half h; uint16_t u; } bits;
        bits.h=__float2half(x);
        __builtin_nontemporal_store(bits.u,static_cast<uint16_t*>(p)+i);
    }
    else __builtin_nontemporal_store(f32_to_bf16_rne(x),static_cast<uint16_t*>(p)+i);
}
template<int DT> __global__ __launch_bounds__(256)
void quant32(const void* x,int8_t* q,float2* ds,size_t blocks) {
    const size_t b=static_cast<size_t>(blockIdx.x)*8+(threadIdx.x>>5);
    const int lane=threadIdx.x&31;
    if(b>=blocks) return;
    const float v=get_x<DT>(x,b*32+lane);
    float a=fabsf(v);
    #pragma unroll
    for(int d=16;d;d>>=1) a=fmaxf(a,__shfl_xor(a,d));
    const float scale=a/127.0f;
    // Match the oracle's RNE and zero-block convention; scales remain FP32.
    const float inv=a>0.0f ? (1.0f/a)*127.0f : 0.0f;
    const int iv=static_cast<int>(nearbyintf(fminf(127.0f,fmaxf(-127.0f,v*inv))));
    q[b*32+lane]=static_cast<int8_t>(iv);
    int s=iv;
    #pragma unroll
    for(int d=16;d;d>>=1) s+=__shfl_xor(s,d);
    if(lane==0) ds[b]=make_float2(scale,scale*static_cast<float>(s));
}
__device__ __forceinline__ uint32_t u32(const uint8_t* p) {
    return uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);
}
__device__ __forceinline__ float f16(const uint8_t* p) {
    union {uint16_t u;__half h;} v;
    v.u=uint16_t(p[0])|(uint16_t(p[1])<<8);
    return __half2float(v.h);
}
template<int QT> __device__ __forceinline__ void unpack32(
    const uint8_t* raw,int n,int sb,int nsub,int32_t* dest,int stride,float2& dm) {
    if constexpr(QT==2 || QT==8) {
        constexpr int bytes=QT==2?18:34;
        const uint8_t* p=raw+(static_cast<size_t>(n)*nsub+sb)*bytes;
        dm=make_float2(f16(p),0.0f);
        #pragma unroll
        for(int j=0;j<8;++j) {
            uint32_t v;
            if constexpr(QT==2) {
                v=(u32(p+2+(j&3)*4)>>((j>>2)*4))&0x0f0f0f0fu;
                v=(v+0x78787878u)^0x80808080u;
            } else v=u32(p+2+j*4);
            dest[j*stride]=static_cast<int32_t>(v);
        }
    } else {
        constexpr int bytes=QT==12?144:176;
        const uint8_t* p=raw+(static_cast<size_t>(n)*(nsub/8)+sb/8)*bytes;
        const int t=sb&7;
        const uint8_t* sc=p+4;
        const int s=t<4 ? sc[t]&63 : (sc[t+4]&15)|((sc[t-4]>>6)<<4);
        const int mn=t<4 ? sc[t+4]&63 : (sc[t+4]>>4)|((sc[t]>>6)<<4);
        dm=make_float2(f16(p)*s,f16(p+2)*mn);
        const uint8_t* qs=p+(QT==12?16:48)+(t>>1)*32;
        #pragma unroll
        for(int j=0;j<8;++j) {
            uint32_t v=(u32(qs+4*j)>>((t&1)*4))&0x0f0f0f0fu;
            if constexpr(QT==13) v|=((u32(p+16+4*j)>>t)&0x01010101u)<<4;
            dest[j*stride]=static_cast<int32_t>(v);
        }
    }
}
template<int QT,int OD>
__attribute__((amdgpu_waves_per_eu(4,4)))
__global__ __launch_bounds__(256)
void gemm(const int8_t* __restrict__ A,const float2* __restrict__ AD,
          const uint8_t* __restrict__ W,void* __restrict__ C,const float* bias,
          int M,int N,int K,int nbegin,int ntiles) {
    constexpr int BM=128,BN=128,SP=132;
    const int nm=(M+127)/128;
    // N slabs are separate launches. Inside each slab, eight M tiles share A
    // while neighbouring CTAs reuse compressed B through the cache hierarchy.
    constexpr int GM=8;
    const int group=blockIdx.x/(GM*ntiles);
    const int mfirst=group*GM;
    const int gm=min(GM,nm-mfirst);
    const int in=blockIdx.x-group*GM*ntiles;
    const int bm=(mfirst+in%gm)*BM;
    const int bn=nbegin+(in/gm)*BN;
    const int tid=threadIdx.x,ty=tid>>4,tx=tid&15;
    const int row=tid&127,sub=tid>>7,nsub=K/32;
    __shared__ __align__(16) int32_t as[16][SP],bs[16][SP];
    __shared__ float2 ads[2][128],bds[2][128];
    float acc[8][8]={};
    int32_t pa[8],pb[8];
    float2 pad,pbd;
    auto prefetch=[&](int kb) {
        const int si=kb+sub;
        if(bm+row<M && si<nsub) {
            typedef int ivec4 __attribute__((ext_vector_type(4)));
            const ivec4* ap=reinterpret_cast<const ivec4*>(A+(static_cast<size_t>(bm+row)*nsub+si)*32);
            const ivec4 a0=__builtin_nontemporal_load(ap),a1=__builtin_nontemporal_load(ap+1);
            #pragma unroll
            for(int j=0;j<4;++j) {pa[j]=a0[j];pa[j+4]=a1[j];}
            pad=AD[static_cast<size_t>(bm+row)*nsub+si];
        } else {
            #pragma unroll
            for(int j=0;j<8;++j) pa[j]=0;
            pad=make_float2(0,0);
        }
        pbd=make_float2(0,0);
        if(bn+row<N && si<nsub) unpack32<QT>(W,bn+row,si,nsub,pb,1,pbd);
        else {
            #pragma unroll
            for(int j=0;j<8;++j) pb[j]=0;
        }
    };
    auto stage=[&]() {
        #pragma unroll
        for(int j=0;j<8;++j) {as[sub*8+j][row]=pa[j];bs[sub*8+j][row]=pb[j];}
        ads[sub][row]=pad;bds[sub][row]=pbd;
    };
    prefetch(0);stage();__syncthreads();
    for(int kb=0;kb<nsub;kb+=2) {
        if(kb+2<nsub) prefetch(kb+2);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll 1
        for(int sb=0;sb<2;++sb) {
            int32_t dot[8][8]={};
            #pragma unroll 1
            for(int kk=0;kk<8;++kk) {
                const int4 a0=*reinterpret_cast<const int4*>(&as[sb*8+kk][ty*4]);
                const int4 a1=*reinterpret_cast<const int4*>(&as[sb*8+kk][ty*4+64]);
                const int4 b0=*reinterpret_cast<const int4*>(&bs[sb*8+kk][tx*4]);
                const int4 b1=*reinterpret_cast<const int4*>(&bs[sb*8+kk][tx*4+64]);
                const int aa[8]={a0.x,a0.y,a0.z,a0.w,a1.x,a1.y,a1.z,a1.w};
                const int bb[8]={b0.x,b0.y,b0.z,b0.w,b1.x,b1.y,b1.z,b1.w};
                #pragma unroll
                for(int i=0;i<8;++i)
                    #pragma unroll
                    for(int j=0;j<8;++j) dot[i][j]=sdot4_i8(aa[i],bb[j],dot[i][j]);
            }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for(int i=0;i<8;++i) {
                const float2 a=ads[sb][ty*4+(i/4)*64+i%4];
                #pragma unroll
                for(int j=0;j<8;++j) {
                    const float2 b=bds[sb][tx*4+(j/4)*64+j%4];
                    acc[i][j]=fmaf(static_cast<float>(dot[i][j]),a.x*b.x,acc[i][j]);
                    if constexpr(QT==12 || QT==13)
                        acc[i][j]=fmaf(-a.y,b.y,acc[i][j]);
                }
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        if(kb+2<nsub) {
            __syncthreads();stage();__syncthreads();
        }
    }
    // Keep epilogue addresses out of the long-lived accumulator live range.
    int out_m=bm,out_n=bn;
    asm volatile("" : "+v"(out_m), "+v"(out_n));
    #pragma unroll
    for(int i=0;i<8;++i) {
        const int r=out_m+ty*4+(i/4)*64+i%4;
        #pragma unroll
        for(int j=0;j<8;++j) {
            const int c=out_n+tx*4+(j/4)*64+j%4;
            if(r<M && c<N) put_y<OD>(C,static_cast<size_t>(r)*N+c,acc[i][j]+(bias?bias[c]:0.0f));
        }
    }
}
template<int QT,int OD> int launch_gemm(const int8_t* a,const float2* ds,const uint8_t* w,
    void* c,const float* bias,int m,int n,int k,hipStream_t stream) {
    constexpr int qb=QT==2?18:QT==8?34:QT==12?144:176;
    constexpr int qe=(QT==2 || QT==8)?32:256;
    const size_t rowbytes=static_cast<size_t>(k/qe)*qb;
    // Keep the weight working set below 64 MiB; no strict MALL pin is assumed.
    const int slab=max(128,static_cast<int>((64ull<<20)/rowbytes/128)*128);
    for(int n0=0;n0<n;n0+=slab) {
        const int nt=(min(slab,n-n0)+127)/128;
        hipLaunchKernelGGL((gemm<QT,OD>),dim3(((m+127)/128)*nt),dim3(256),0,stream,a,ds,w,c,bias,m,n,k,n0,nt);
        const auto e=hipGetLastError(); if(e!=hipSuccess) return static_cast<int>(e);
    }
    return 0;
}
template<int QT> int launch_out(const int8_t* a,const float2* ds,const uint8_t* w,void* c,
    const float* bias,int m,int n,int k,int od,hipStream_t stream) {
    if(od==0)return launch_gemm<QT,0>(a,ds,w,c,bias,m,n,k,stream);
    if(od==1)return launch_gemm<QT,1>(a,ds,w,c,bias,m,n,k,stream);
    return launch_gemm<QT,2>(a,ds,w,c,bias,m,n,k,stream);
}
}
extern "C" int rdna2_q8_1_quant_v03(const void* x,int8_t* q,void* ds,int m,int k,int dt,void* stream) {
    if(!x||!q||!ds||m<=0||k<=0||k%32||dt<0||dt>2)return -1;
    const size_t blocks=static_cast<size_t>(m)*(k/32);
    const dim3 grid((blocks+7)/8);
    auto st=static_cast<hipStream_t>(stream);
    if(dt==0)hipLaunchKernelGGL((quant32<0>),grid,dim3(256),0,st,x,q,static_cast<float2*>(ds),blocks);
    else if(dt==1)hipLaunchKernelGGL((quant32<1>),grid,dim3(256),0,st,x,q,static_cast<float2*>(ds),blocks);
    else hipLaunchKernelGGL((quant32<2>),grid,dim3(256),0,st,x,q,static_cast<float2*>(ds),blocks);
    return static_cast<int>(hipGetLastError());
}
extern "C" int rdna2_gguf_gemm_v03(const int8_t* a,const void* ds,const uint8_t* w,void* c,
    const float* bias,int m,int n,int k,int qt,int od,void* stream) {
    if(!a||!ds||!w||!c||m<=0||n<=0||k<=0||k%32||od<0||od>2)return -1;
    if((qt==12||qt==13)&&k%256)return -2;
    auto st=static_cast<hipStream_t>(stream);
    auto d=static_cast<const float2*>(ds);
    switch(qt) {
        case 2:return launch_out<2>(a,d,w,c,bias,m,n,k,od,st);
        case 8:return launch_out<8>(a,d,w,c,bias,m,n,k,od,st);
        case 12:return launch_out<12>(a,d,w,c,bias,m,n,k,od,st);
        case 13:return launch_out<13>(a,d,w,c,bias,m,n,k,od,st);
        default:return -3;
    }
}
