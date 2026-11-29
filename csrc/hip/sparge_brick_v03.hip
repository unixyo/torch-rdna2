// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// Clean-room 4x4x4 video brick Sage, D128 BM64/BN64, Wave32.
// Gather, per-brick quantization and FP32 pooling share one input read.
// V is gathered directly from its original layout; O scatters directly back.
// Invalid padded keys are masked before softmax, never treated as zero keys.
// No atomics, score matrix, full FP16 Q/K/V permutation, or CPU synchronization.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

namespace {
typedef __fp16 h2brick __attribute__((ext_vector_type(2)));
__device__ __forceinline__ int32_t dot4brick(int32_t a,int32_t b,int32_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sdot4(a,b,c,false);
#else
    (void)a;(void)b;return c;
#endif
}
__device__ __forceinline__ float dot2brick(uint32_t a,uint32_t b,float c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(h2brick,a),__builtin_bit_cast(h2brick,b),c,false);
#else
    (void)a;(void)b;return c;
#endif
}
__device__ __forceinline__ uint32_t packbrick(float a,float b) {
    return __builtin_bit_cast(uint32_t,__floats2half2_rn(a,b));
}
__device__ __forceinline__ float bfbrick(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b)<<16);
}
__device__ __forceinline__ uint16_t bfrnebrick(float x) {
    const uint32_t u=__float_as_uint(x);
    if((u&0x7fffffffu)>0x7f800000u)return static_cast<uint16_t>((u>>16)|0x40u);
    return static_cast<uint16_t>((u+0x7fffu+((u>>16)&1u))>>16);
}
template<int DT>
__device__ __forceinline__ float readbrick(const void* x,size_t off) {
    if constexpr(DT==1)return __half2float(static_cast<const __half*>(x)[off]);
    else if constexpr(DT==0)return __half2float(__float2half_rn(static_cast<const float*>(x)[off]));
    else return __half2float(__float2half_rn(bfbrick(static_cast<const uint16_t*>(x)[off])));
}
template<int DT>
__device__ __forceinline__ uint4 read8brick(const void* x,size_t off) {
    if constexpr(DT==1)return *reinterpret_cast<const uint4*>(static_cast<const __half*>(x)+off);
    else if constexpr(DT==0) {
        const float4 a=*reinterpret_cast<const float4*>(static_cast<const float*>(x)+off);
        const float4 b=*reinterpret_cast<const float4*>(static_cast<const float*>(x)+off+4);
        return make_uint4(packbrick(a.x,a.y),packbrick(a.z,a.w),packbrick(b.x,b.y),packbrick(b.z,b.w));
    } else {
        const uint4 u=*reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(x)+off);
        return make_uint4(packbrick(bfbrick(u.x&0xffffu),bfbrick(u.x>>16)),
                          packbrick(bfbrick(u.y&0xffffu),bfbrick(u.y>>16)),
                          packbrick(bfbrick(u.z&0xffffu),bfbrick(u.z>>16)),
                          packbrick(bfbrick(u.w&0xffffu),bfbrick(u.w>>16)));
    }
}
template<int DT>
__device__ __forceinline__ void store4brick(void* out,size_t off,float a,float b,float c,float d) {
    if constexpr(DT==0)*reinterpret_cast<float4*>(static_cast<float*>(out)+off)=make_float4(a,b,c,d);
    else if constexpr(DT==1)*reinterpret_cast<uint2*>(static_cast<__half*>(out)+off)=make_uint2(packbrick(a,b),packbrick(c,d));
    else {
        const uint32_t x=static_cast<uint32_t>(bfrnebrick(a))|(static_cast<uint32_t>(bfrnebrick(b))<<16);
        const uint32_t y=static_cast<uint32_t>(bfrnebrick(c))|(static_cast<uint32_t>(bfrnebrick(d))<<16);
        *reinterpret_cast<uint2*>(static_cast<uint16_t*>(out)+off)=make_uint2(x,y);
    }
}
template<int CTRL>
__device__ __forceinline__ uint32_t dppbrick(uint32_t x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_mov_dpp(x,CTRL,0xf,0xf,false);
#else
    return x;
#endif
}
__device__ __forceinline__ float expbrick(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    float y;asm("v_exp_f32 %0, %1":"=v"(y):"v"(x));return y;
#else
    return exp2f(x);
#endif
}
__device__ __forceinline__ float maxbrick(float x) {
    x=fmaxf(x,__uint_as_float(dppbrick<360>(__float_as_uint(x))));
    x=fmaxf(x,__uint_as_float(dppbrick<356>(__float_as_uint(x))));
    x=fmaxf(x,__uint_as_float(dppbrick<354>(__float_as_uint(x))));
    return fmaxf(x,__uint_as_float(dppbrick<353>(__float_as_uint(x))));
}
__device__ __forceinline__ float sumbrick(float x) {
    x+=__uint_as_float(dppbrick<360>(__float_as_uint(x)));
    x+=__uint_as_float(dppbrick<356>(__float_as_uint(x)));
    x+=__uint_as_float(dppbrick<354>(__float_as_uint(x)));
    return x+__uint_as_float(dppbrick<353>(__float_as_uint(x)));
}
__device__ __forceinline__ int qkbrick(int feat,int tok) {
    return feat*64+(tok^((feat/8)*8));
}
__device__ __forceinline__ int vbrick(int pair,int col) {
    return pair*128+(col^((pair&3)*8));
}

template<int DT>
__launch_bounds__(256)
__global__ void brick_kmean(
    const void* __restrict__ K,size_t sb,size_t sh,size_t ss,
    float* __restrict__ mean,int H,int N) {
    const int c=blockIdx.x*32+(threadIdx.x&31),wave=threadIdx.x>>5,bh=blockIdx.y;
    const size_t base=static_cast<size_t>(bh/H)*sb+static_cast<size_t>(bh%H)*sh+c;
    float a=0,b=0,cc=0,d=0;
    #pragma nounroll
    for(int r=wave;r<N;r+=32) {
        a+=readbrick<DT>(K,base+static_cast<size_t>(r)*ss);
        if(r+8<N)b+=readbrick<DT>(K,base+static_cast<size_t>(r+8)*ss);
        if(r+16<N)cc+=readbrick<DT>(K,base+static_cast<size_t>(r+16)*ss);
        if(r+24<N)d+=readbrick<DT>(K,base+static_cast<size_t>(r+24)*ss);
    }
    __shared__ float partial[8][32];
    partial[wave][threadIdx.x&31]=(a+b)+(cc+d);
    __syncthreads();
    if(wave==0) {
        float s=0;
        #pragma unroll
        for(int w=0;w<8;++w)s+=partial[w][threadIdx.x&31];
        mean[static_cast<size_t>(bh)*128+c]=isfinite(s)?s/static_cast<float>(N):0.0f;
    }
}

template<int DT,bool CENTER>
__launch_bounds__(256)
__global__ void brick_gather_quant_pool(
    const void* __restrict__ X,size_t sb,size_t sh,size_t ss,
    const int32_t* __restrict__ map,const int32_t* __restrict__ valid_counts,
    const float* __restrict__ mean,
    int8_t* __restrict__ Xq,float* __restrict__ Xs,float* __restrict__ pool,
    uint8_t* __restrict__ bad_rows,int H,int N,int NP,float prescale) {
    const int tid=threadIdx.x,bh=blockIdx.y,blk=blockIdx.x;
    const int slot=blk*64+(tid>>2),col=(tid&3)*32,wave=tid>>5,lane=tid&31;
    const int old=map[slot];
    const bool valid=old>=0&&old<N;
    const size_t src=static_cast<size_t>(bh/H)*sb+static_cast<size_t>(bh%H)*sh+
                     static_cast<size_t>(valid?old:0)*ss+col;
    const size_t dst=(static_cast<size_t>(bh)*NP+slot)*128+col;
    float vals[32],mx=0;
    int bad=0;
    #pragma unroll
    for(int i=0;i<32;++i) {
        float x=valid?readbrick<DT>(X,src+i):0.0f;
        if constexpr(CENTER) if(valid)x-=mean[static_cast<size_t>(bh)*128+col+i];
        bad|=!isfinite(x);
        vals[i]=isfinite(x)?x:0.0f;
        mx=fmaxf(mx,fabsf(vals[i]*prescale));
    }
    int row_bad=bad;
    row_bad|=__shfl_xor(row_bad,1,4);
    row_bad|=__shfl_xor(row_bad,2,4);
    if((tid&3)==0)bad_rows[static_cast<size_t>(bh)*NP+slot]=static_cast<uint8_t>(row_bad!=0);
    #pragma unroll
    for(int off=16;off;off>>=1)mx=fmaxf(mx,__shfl_xor(mx,off,32));
    __shared__ float maxima[8];
    __shared__ float partial[8][128];
    if(lane==0)maxima[wave]=mx;
    __syncthreads();
    if(tid<32) {
        float x=tid<8?maxima[tid]:0.0f;
        #pragma unroll
        for(int off=4;off;off>>=1)x=fmaxf(x,__shfl_xor(x,off,32));
        if(tid==0) {
            maxima[0]=fmaxf(x/127.0f,1.0e-7f);
            Xs[static_cast<size_t>(bh)*(NP/64)+blk]=maxima[0];
        }
    }
    __syncthreads();
    const float inv=1.0f/maxima[0];
    #pragma unroll
    for(int g=0;g<8;++g) {
        uint32_t packed=0;
        #pragma unroll
        for(int j=0;j<4;++j) {
            const float v=nearbyintf((vals[g*4+j]*prescale)*inv);
            const int qi=static_cast<int>(fminf(127.0f,fmaxf(-127.0f,v)));
            packed|=static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)))<<(8*j);
        }
        reinterpret_cast<uint32_t*>(Xq+dst)[g]=packed;
    }
    // Eight same-feature rows per wave, then eight wave partial sums.
    #pragma unroll
    for(int i=0;i<32;++i) {
        float s=vals[i];
        s+=__shfl_xor(s,4,32);s+=__shfl_xor(s,8,32);s+=__shfl_xor(s,16,32);
        if(lane<4)partial[wave][col+i]=s;
    }
    __syncthreads();
    if(tid<128) {
        float s=0;
        #pragma unroll
        for(int w=0;w<8;++w)s+=partial[w][tid];
        const int count=max(1,min(64,valid_counts[blk]));
        pool[(static_cast<size_t>(bh)*(NP/64)+blk)*128+tid]=s/static_cast<float>(count);
    }
}

template<int SHARE>
__device__ __forceinline__ void brick_pv(
    const uint32_t* kv,const uint32_t (&pp)[2][4],float (&acc)[4][8],int tx) {
    #pragma unroll
    for(int h=0;h<2;++h) {
        uint32_t p[4];
        #pragma unroll
        for(int i=0;i<4;++i)p[i]=dppbrick<336+SHARE>(pp[h][i]);
        const int pair=SHARE*2+h;
        const uint4 v0=*reinterpret_cast<const uint4*>(kv+vbrick(pair,tx*4));
        const uint4 v1=*reinterpret_cast<const uint4*>(kv+vbrick(pair,64+tx*4));
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for(int i=0;i<4;++i) {
            acc[i][0]=dot2brick(p[i],v0.x,acc[i][0]);
            acc[i][1]=dot2brick(p[i],v0.y,acc[i][1]);
            acc[i][2]=dot2brick(p[i],v0.z,acc[i][2]);
            acc[i][3]=dot2brick(p[i],v0.w,acc[i][3]);
            acc[i][4]=dot2brick(p[i],v1.x,acc[i][4]);
            acc[i][5]=dot2brick(p[i],v1.y,acc[i][5]);
            acc[i][6]=dot2brick(p[i],v1.z,acc[i][6]);
            acc[i][7]=dot2brick(p[i],v1.w,acc[i][7]);
        }
        __builtin_amdgcn_sched_barrier(0);
    }
}

template<int DT>
__attribute__((amdgpu_waves_per_eu(4,8)))
__launch_bounds__(256)
__global__ void brick_sparse_attention(
    const void* __restrict__ V,size_t vsb,size_t vsh,size_t vss,
    const int32_t* __restrict__ map,const int32_t* __restrict__ lut,
    const int32_t* __restrict__ counts,
    const int8_t* __restrict__ Qq,const int8_t* __restrict__ Kq,
    const float* __restrict__ Qs,const float* __restrict__ Ks,
    const uint8_t* __restrict__ Qbad,const uint8_t* __restrict__ Kbad,
    void* __restrict__ O,int H,int N,int NP,int capacity) {
    __shared__ uint32_t qlds[32*64];
    __shared__ uint32_t kvlds[32*128];
    const int tid=threadIdx.x,tx=tid&15,ty=tid>>4,qo=ty*4,ko=tx*4;
    const int qb=blockIdx.x,bh=blockIdx.y,qstart=qb*64,nb=NP/64;
    const size_t base=static_cast<size_t>(bh)*NP*128;
    const size_t vbase=static_cast<size_t>(bh/H)*vsb+static_cast<size_t>(bh%H)*vsh;
    const int row=tid>>2,f0=(tid&3)*8;
    #pragma unroll
    for(int j=0;j<8;j+=4) {
        const uint4 u=*reinterpret_cast<const uint4*>(Qq+base+static_cast<size_t>(qstart+row)*128+(f0+j)*4);
        qlds[qkbrick(f0+j+0,row)]=u.x;qlds[qkbrick(f0+j+1,row)]=u.y;
        qlds[qkbrick(f0+j+2,row)]=u.z;qlds[qkbrick(f0+j+3,row)]=u.w;
    }
    const float qs=Qs[static_cast<size_t>(bh)*nb+qb];
    unsigned badq=0;
    #pragma unroll
    for(int i=0;i<4;++i)if(Qbad[static_cast<size_t>(bh)*NP+qstart+qo+i])badq|=1u<<i;
    float m[4],den[4],acc[4][8];
    #pragma unroll
    for(int i=0;i<4;++i) {
        m[i]=-INFINITY;den[i]=0;
        #pragma unroll
        for(int j=0;j<8;++j)acc[i][j]=0;
    }
    const int lutrow=bh*nb+qb;
    const int entries=min(capacity,max(0,__builtin_amdgcn_readfirstlane(counts[lutrow])));
    __syncthreads();
    #pragma nounroll
    for(int e=0;e<entries;++e) {
        const int kb=__builtin_amdgcn_readfirstlane(lut[static_cast<size_t>(lutrow)*capacity+e]);
        if(static_cast<unsigned>(kb)>=static_cast<unsigned>(nb))continue;
        const int kstart=kb*64;
        #pragma unroll
        for(int j=0;j<8;j+=4) {
            const uint4 u=*reinterpret_cast<const uint4*>(Kq+base+static_cast<size_t>(kstart+row)*128+(f0+j)*4);
            kvlds[qkbrick(f0+j+0,row)]=u.x;kvlds[qkbrick(f0+j+1,row)]=u.y;
            kvlds[qkbrick(f0+j+2,row)]=u.z;kvlds[qkbrick(f0+j+3,row)]=u.w;
        }
        __syncthreads();
        int32_t score[4][4]={};
        #pragma nounroll
        for(int d=0;d<32;++d) {
            const uint4 a=*reinterpret_cast<const uint4*>(qlds+qkbrick(d,qo));
            const uint4 b=*reinterpret_cast<const uint4*>(kvlds+qkbrick(d,ko));
            const int32_t av[4]={static_cast<int32_t>(a.x),static_cast<int32_t>(a.y),static_cast<int32_t>(a.z),static_cast<int32_t>(a.w)};
            const int32_t bv[4]={static_cast<int32_t>(b.x),static_cast<int32_t>(b.y),static_cast<int32_t>(b.z),static_cast<int32_t>(b.w)};
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for(int i=0;i<4;++i)
                #pragma unroll
                for(int j=0;j<4;++j)score[i][j]=dot4brick(av[i],bv[j],score[i][j]);
            __builtin_amdgcn_sched_barrier(0);
        }
        const float qks=qs*Ks[static_cast<size_t>(bh)*nb+kb];
        unsigned validk=0,badk=0;
        #pragma unroll
        for(int j=0;j<4;++j) {
            const int slot=kstart+ko+j,old=map[slot];
            if(old>=0&&old<N)validk|=1u<<j;
            if(Kbad[static_cast<size_t>(bh)*NP+slot])badk|=1u<<j;
        }
        uint32_t pp[2][4];
        #pragma unroll
        for(int i=0;i<4;++i) {
            float p[4];
            #pragma unroll
            for(int j=0;j<4;++j)
                p[j]=((validk>>j)&1u)?((((badq>>i)|(badk>>j))&1u)?NAN:static_cast<float>(score[i][j])*qks):-INFINITY;
            const float mx=maxbrick(fmaxf(fmaxf(p[0],p[1]),fmaxf(p[2],p[3])));
            const float mn=fmaxf(m[i],mx);
            const float alpha=(m[i]==-INFINITY&&mn==-INFINITY)?1.0f:expbrick(m[i]-mn);
            #pragma unroll
            for(int j=0;j<4;++j)p[j]=p[j]==-INFINITY?0.0f:expbrick(p[j]-mn);
            den[i]=den[i]*alpha+sumbrick((p[0]+p[1])+(p[2]+p[3]));
            m[i]=mn;
            #pragma unroll
            for(int j=0;j<8;++j)acc[i][j]*=alpha;
            pp[0][i]=packbrick(p[0],p[1]);pp[1][i]=packbrick(p[2],p[3]);
        }
        __syncthreads();
        const int vc=(tid&15)*8,rp0=tid>>4;
        #pragma unroll
        for(int pass=0;pass<2;++pass) {
            const int rp=pass*16+rp0,old0=map[kstart+rp*2],old1=map[kstart+rp*2+1];
            const uint4 a=(old0>=0&&old0<N)?read8brick<DT>(V,vbase+static_cast<size_t>(old0)*vss+vc):make_uint4(0,0,0,0);
            const uint4 b=(old1>=0&&old1<N)?read8brick<DT>(V,vbase+static_cast<size_t>(old1)*vss+vc):make_uint4(0,0,0,0);
            uint4 lo,hi;
            lo.x=(a.x&0xffffu)|((b.x&0xffffu)<<16);lo.y=(a.x>>16)|(b.x&0xffff0000u);
            lo.z=(a.y&0xffffu)|((b.y&0xffffu)<<16);lo.w=(a.y>>16)|(b.y&0xffff0000u);
            hi.x=(a.z&0xffffu)|((b.z&0xffffu)<<16);hi.y=(a.z>>16)|(b.z&0xffff0000u);
            hi.z=(a.w&0xffffu)|((b.w&0xffffu)<<16);hi.w=(a.w>>16)|(b.w&0xffff0000u);
            *reinterpret_cast<uint4*>(kvlds+vbrick(rp,vc))=lo;
            *reinterpret_cast<uint4*>(kvlds+vbrick(rp,vc+4))=hi;
        }
        __syncthreads();
        brick_pv<0>(kvlds,pp,acc,tx);
        brick_pv<1>(kvlds,pp,acc,tx);
        brick_pv<2>(kvlds,pp,acc,tx);
        brick_pv<3>(kvlds,pp,acc,tx);
        brick_pv<4>(kvlds,pp,acc,tx);
        brick_pv<5>(kvlds,pp,acc,tx);
        brick_pv<6>(kvlds,pp,acc,tx);
        brick_pv<7>(kvlds,pp,acc,tx);
        brick_pv<8>(kvlds,pp,acc,tx);
        brick_pv<9>(kvlds,pp,acc,tx);
        brick_pv<10>(kvlds,pp,acc,tx);
        brick_pv<11>(kvlds,pp,acc,tx);
        brick_pv<12>(kvlds,pp,acc,tx);
        brick_pv<13>(kvlds,pp,acc,tx);
        brick_pv<14>(kvlds,pp,acc,tx);
        brick_pv<15>(kvlds,pp,acc,tx);

        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<4;++i) {
        const int old=map[qstart+qo+i];
        if(old>=0&&old<N) {
            const float inv=den[i]==0?0:1.0f/den[i];
            const size_t dst=(static_cast<size_t>(bh)*N+old)*128;
            #pragma unroll
            for(int g=0;g<2;++g)
                store4brick<DT>(O,dst+g*64+tx*4,acc[i][g*4]*inv,acc[i][g*4+1]*inv,acc[i][g*4+2]*inv,acc[i][g*4+3]*inv);
        }
    }
}
template<int DT>
static int preparebrick(
    const void* Q,size_t qsb,size_t qsh,size_t qss,
    const void* K,size_t ksb,size_t ksh,size_t kss,
    const int32_t* map,const int32_t* counts,
    int8_t* Qq,int8_t* Kq,float* Qs,float* Ks,float* mean,float* Qpool,float* Kpool,
    uint8_t* Qbad,uint8_t* Kbad,int B,int H,int N,int NP,float scale,hipStream_t stream) {
    const int bh=B*H,nb=NP/64;
    hipLaunchKernelGGL((brick_kmean<DT>),dim3(4,bh),dim3(256),0,stream,K,ksb,ksh,kss,mean,H,N);
    hipError_t e=hipGetLastError();if(e!=hipSuccess)return static_cast<int>(e);
    hipLaunchKernelGGL((brick_gather_quant_pool<DT,false>),dim3(nb,bh),dim3(256),0,stream,
        Q,qsb,qsh,qss,map,counts,nullptr,Qq,Qs,Qpool,Qbad,H,N,NP,scale*1.4426950408889634f);
    e=hipGetLastError();if(e!=hipSuccess)return static_cast<int>(e);
    hipLaunchKernelGGL((brick_gather_quant_pool<DT,true>),dim3(nb,bh),dim3(256),0,stream,
        K,ksb,ksh,kss,map,counts,mean,Kq,Ks,Kpool,Kbad,H,N,NP,1.0f);
    return static_cast<int>(hipGetLastError());
}
static bool brickdims(int B,int H,int N,int NP,int DT) {
    return B>0&&H>0&&B<=65535/H&&N>0&&N<=16777215&&NP>=N&&NP<=16777215&&
        NP%64==0&&DT>=0&&DT<=2;
}
static bool brickstride(int DT,size_t sb,size_t sh,size_t ss) {
    const size_t mult=DT==0?4u:8u;
    return sb%mult==0&&sh%mult==0&&ss%mult==0;
}
} // namespace

extern "C" int rdna2_brick_prepare_v03(
    const void* Q,size_t qsb,size_t qsh,size_t qss,
    const void* K,size_t ksb,size_t ksh,size_t kss,
    const int32_t* map,const int32_t* counts,
    int8_t* Qq,int8_t* Kq,float* Qs,float* Ks,float* mean,float* Qpool,float* Kpool,
    uint8_t* Qbad,uint8_t* Kbad,int B,int H,int N,int NP,int DT,float scale,hipStream_t stream) {
    if(!brickdims(B,H,N,NP,DT)||!isfinite(scale)||fabsf(scale)>1.0e25f||
       !brickstride(DT,qsb,qsh,qss)||!brickstride(DT,ksb,ksh,kss))return -1;
    if(!Q||!K||!map||!counts||!Qq||!Kq||!Qs||!Ks||!mean||!Qpool||!Kpool||!Qbad||!Kbad)return -1;
    const uintptr_t a=reinterpret_cast<uintptr_t>(Q)|reinterpret_cast<uintptr_t>(K)|
        reinterpret_cast<uintptr_t>(Qq)|reinterpret_cast<uintptr_t>(Kq);
    const uintptr_t b=reinterpret_cast<uintptr_t>(map)|reinterpret_cast<uintptr_t>(counts)|
        reinterpret_cast<uintptr_t>(Qs)|reinterpret_cast<uintptr_t>(Ks)|reinterpret_cast<uintptr_t>(mean)|
        reinterpret_cast<uintptr_t>(Qpool)|reinterpret_cast<uintptr_t>(Kpool);
    if((a&15)||(b&3))return -1;
    #define PREPBRICK(DTT) preparebrick<DTT>(Q,qsb,qsh,qss,K,ksb,ksh,kss,map,counts,Qq,Kq,Qs,Ks,mean,Qpool,Kpool,Qbad,Kbad,B,H,N,NP,scale,stream)
    if(DT==0)return PREPBRICK(0);
    if(DT==1)return PREPBRICK(1);
    return PREPBRICK(2);
    #undef PREPBRICK
}

extern "C" int rdna2_brick_attention_v03(
    const void* V,size_t vsb,size_t vsh,size_t vss,const int32_t* map,
    const int32_t* lut,const int32_t* counts,const int8_t* Qq,const int8_t* Kq,
    const float* Qs,const float* Ks,const uint8_t* Qbad,const uint8_t* Kbad,
    void* O,int B,int H,int N,int NP,int capacity,int DT,hipStream_t stream) {
    if(!brickdims(B,H,N,NP,DT)||!brickstride(DT,vsb,vsh,vss)||capacity<=0||capacity>NP/64)return -1;
    if(!V||!map||!lut||!counts||!Qq||!Kq||!Qs||!Ks||!Qbad||!Kbad||!O)return -1;
    const uintptr_t a=reinterpret_cast<uintptr_t>(V)|reinterpret_cast<uintptr_t>(Qq)|
        reinterpret_cast<uintptr_t>(Kq)|reinterpret_cast<uintptr_t>(O);
    const uintptr_t b=reinterpret_cast<uintptr_t>(map)|reinterpret_cast<uintptr_t>(lut)|
        reinterpret_cast<uintptr_t>(counts)|reinterpret_cast<uintptr_t>(Qs)|reinterpret_cast<uintptr_t>(Ks);
    if((a&15)||(b&3))return -1;
    #define ATTBRICK(DTT) hipLaunchKernelGGL((brick_sparse_attention<DTT>),dim3(NP/64,B*H),dim3(256),0,stream,V,vsb,vsh,vss,map,lut,counts,Qq,Kq,Qs,Ks,Qbad,Kbad,O,H,N,NP,capacity)
    if(DT==0){ATTBRICK(0);}
    else if(DT==1){ATTBRICK(1);}
    else {ATTBRICK(2);}
    #undef ATTBRICK
    return static_cast<int>(hipGetLastError());
}
