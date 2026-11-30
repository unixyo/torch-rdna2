// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// Exact FP16 inputs, FP32 dot2 accumulation, NDHWC outputs. No allocations,
// atomics, transformed arithmetic, MIOpen, or global im2col workspace.
#include "causal_conv3d_v04.h"
#include "rdna2_isa.cuh"
#include <algorithm>
#include <limits>
#include <cstdlib>
#include <cstring>

namespace {
using P = rdna2_conv3d_v04_params;
using rdna2_isa::fp16x2_t;

__device__ __forceinline__ float dot2(unsigned a, unsigned b, float c) {
    union { unsigned u; fp16x2_t h; } av{a}, bv{b};
    return __builtin_amdgcn_fdot2(av.h, bv.h, c, false);
}

__device__ __forceinline__ int4 load8(const __half* p, int c, int channels) {
    if (c + 7 < channels && (reinterpret_cast<uintptr_t>(p + c) & 15u) == 0)
        return *reinterpret_cast<const int4*>(p + c);
    union { int4 v; uint16_t h[8]; } a;
    a.v = make_int4(0, 0, 0, 0);
    #pragma unroll
    for (int j=0; j<8; ++j)
        if (c+j < channels) a.h[j] = reinterpret_cast<const uint16_t*>(p)[c+j];
    return a.v;
}

// Packed filters require CI%8==0, so an input vector is either complete
// or entirely beyond the channel tail. Keep scalar loads for unaligned views.
__device__ __forceinline__ int4 load8_complete(const __half* p,int c,int channels) {
    if(c>=channels) return make_int4(0,0,0,0);
    if((reinterpret_cast<uintptr_t>(p+c)&15u)==0)
        return *reinterpret_cast<const int4*>(p+c);
    union {int4 v;uint16_t h[8];} a;
    #pragma unroll
    for(int j=0;j<8;++j) a.h[j]=reinterpret_cast<const uint16_t*>(p)[c+j];
    return a.v;
}

__device__ __forceinline__ void lds_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
}

template<bool UPSAMPLE=false>
__device__ __forceinline__ const __half* pixel(
    const __half* x, const __half* cache, P p,
    int batch, int t, int h, int w) {
    constexpr int scale=UPSAMPLE?2:1;
    if (h < 0 || h >= p.ih*scale || w < 0 || w >= p.iw*scale || t < p.pad_zero_t)
        return nullptr;
    if constexpr(UPSAMPLE) {h/=2;w/=2;}
    t -= p.pad_zero_t;
    if (t < p.cache_t)
        return cache + batch*p.cs_n + t*p.cs_t + h*p.cs_h + w*p.cs_w;
    t -= p.cache_t;
    if (t >= p.id) return nullptr;
    return x + batch*p.xs_n + t*p.xs_t + h*p.xs_h + w*p.xs_w;
}

// Private residual modes retain the original graph's FP16 conv rounding
// before its FP16 add. Mode zero keeps the public single-rounding contract.
__device__ __forceinline__ __half finish(
    float value,const __half* bias,const __half* residual,P p,int row,int channel) {
    if(bias) value+=__half2float(bias[channel]);
    if(residual) {
        if(p.residual_mode) value=__half2float(__float2half_rn(value));
        int64_t ri=static_cast<int64_t>(row)*p.co+channel;
        if(p.residual_mode>=2) {
            const int q=row/p.ow, ow=row%p.ow;
            const int oh=q%p.oh, batch=q/p.oh;
            const int source_ci=p.residual_mode==2?p.co:2*p.co;
            const int source_c=p.residual_mode==2?channel:
                2*channel+(p.residual_mode==3?1:(oh&1));
            ri=((static_cast<int64_t>(batch)*(p.oh/2)+oh/2)*(p.ow/2)+ow/2)*
                source_ci+source_c;
        }
        value+=__half2float(residual[ri]);
    }
    return __float2half_rn(value);
}

// Contiguous eight-half loads are transposed into padded pair-major LDS.
// Auto uses 4x12 register microtiles for BN96 and 8x8 for BN128/144;
// BM/BN/BK select the corresponding register and double-buffered LDS sizes.
template<int BN, int K_UNROLL=1, int BM=64, int BK=32, bool PACKED=false, bool XOR_LDS=false, bool PIPE=false, bool UPSAMPLE=false, bool FULL_A8=false, bool N9=false>
__device__ __forceinline__ void conv3d_tiled_body(
    const __half* __restrict__ x, const __half* __restrict__ w,
    const __half* __restrict__ bias, const __half* __restrict__ residual,
    const __half* __restrict__ cache, __half* __restrict__ y,
    P p, int m_start, int m_count) {
    constexpr int TN=(BN==144 && !N9)?288:256, K2=BK/2, KC=BK/8, LOAD_ROWS=TN/KC;
    constexpr int AP=(BM+LOAD_ROWS-1)/LOAD_ROWS, BP=(BN+LOAD_ROWS-1)/LOAD_ROWS;
    constexpr int TXN=(BN==96)?8:((BN==144 && !N9)?18:16), RM=BM/(TN/TXN), RN=(BN==96)?12:(N9?9:8);
    constexpr int COL_GROUP=TXN*4;
    static_assert(!XOR_LDS || (BM==128 && BN==128 && BK==32 && PACKED),
                  "XOR tile requires the packed 128x128x32 specialization");
    static_assert(!FULL_A8 || (XOR_LDS && !PIPE),
                  "Full A8 consumer requires the packed XOR specialization");
    static_assert(!N9 || (BN==144 && BM==128 && BK==16 && K_UNROLL==1 &&
                          PACKED && !XOR_LDS && !PIPE && !FULL_A8),
                  "Ninth-column tile requires packed 128x144x16 with 256 threads");
    static_assert(!PIPE || (BM==128 && BN==128 && BK==16 && K_UNROLL==2 && PACKED && !XOR_LDS),
                  "Pipelined LDS requires the packed 128x128x16 unroll-two specialization");
    static_assert(BM<192 || ((BM==192 || BM==256) && BN==128 && BK==16 && PACKED && !PIPE && !XOR_LDS),
                  "Large M tile requires a packed Mx128x16 specialization");
    constexpr int AS=XOR_LDS?BM:BM+4, BS=XOR_LDS?BN:BN+4;
    alignas(16) __shared__ unsigned a[2][K2][AS];
    alignas(16) __shared__ unsigned b[2][K2][BS];
    const int nm=(m_count+BM-1)/BM, nn=(p.co+BN-1)/BN;
    const int group=blockIdx.x/(8*nn), first=group*8;
    const int gm=min(8,nm-first), inner=blockIdx.x-group*(8*nn);
    const int mb=m_start+(first+inner%gm)*BM;
    const int nb=(inner/gm)*BN;
    const int tid=threadIdx.x, ty=tid/TXN, tx=tid%TXN;
    const int lr=tid/KC, lc=(tid%KC)*8;
    const int am=mb+lr, total_m=m_start+m_count;
    int it0[AP],ih0[AP],iw0[AP],batch[AP];
    #pragma unroll
    for(int l=0;l<AP;++l) {
        const int m=am+l*LOAD_ROWS;
        int q=m/p.ow, ow=m%p.ow;
        int oh=q%p.oh; q/=p.oh;
        int ot=q%p.od;
        batch[l]=q/p.od;
        it0[l]=ot*p.sd-p.pd;ih0[l]=oh*p.sh-p.ph;iw0[l]=ow*p.sw-p.pw;
    }
    int4 pa[AP],pb[BP];
    float acc[RM][RN];
    #pragma unroll
    for(int i=0;i<RM;++i) {
        #pragma unroll
        for(int j=0;j<RN;++j) acc[i][j]=0.0f;
    }
    const int blocks=(p.ci+BK-1)/BK;
    const int steps=p.kt*p.kh*p.kw*blocks;
    auto fetch=[&](int tt,int hh,int ww,int kk) {
        int c=kk*BK+lc;
        #pragma unroll
        for(int l=0;l<AP;++l) {
            const __half* xp=(lr+l*LOAD_ROWS<BM && am+l*LOAD_ROWS<total_m)?pixel<UPSAMPLE>(x,cache,p,batch[l],it0[l]+tt,ih0[l]+hh,iw0[l]+ww):nullptr;
            if constexpr(PACKED) pa[l]=xp?load8_complete(xp,c,p.ci):make_int4(0,0,0,0);
            else pa[l]=xp?load8(xp,c,p.ci):make_int4(0,0,0,0);
        }
        if constexpr(PACKED) {
            // Neighboring output-channel vectors occupy adjacent 16-byte
            // segments, filling cache lines even when BK is only sixteen.
            const int64_t group=((static_cast<int64_t>(tt)*p.kh+hh)*p.kw+ww)*
                (p.ci/8)+c/8;
            #pragma unroll
            for(int l=0;l<BP;++l) {
                const int oc=nb+lr+l*LOAD_ROWS;
                pb[l]=(lr+l*LOAD_ROWS<BN && oc<p.co && c<p.ci)?
                    *reinterpret_cast<const int4*>(w+(group*p.co+oc)*8):
                    make_int4(0,0,0,0);
            }
        } else {
            const int64_t off=tt*p.ws_t+hh*p.ws_h+ww*p.ws_w;
            #pragma unroll
            for(int l=0;l<BP;++l) {
                const int oc=nb+lr+l*LOAD_ROWS;
                pb[l]=(lr+l*LOAD_ROWS<BN && oc<p.co)?
                    load8(w+oc*p.ws_o+off,c,p.ci):make_int4(0,0,0,0);
            }
        }
    };
    auto put=[&](int buf) {
        const int k=(tid%KC)*4;
        const int swizzle=XOR_LDS?(tid%KC)*(32/KC):0;
        #pragma unroll
        for(int l=0;l<AP;++l) {
            const int r=lr+l*LOAD_ROWS;
            if(r<BM) {
                a[buf][k+0][r^swizzle]=pa[l].x; a[buf][k+1][r^swizzle]=pa[l].y;
                a[buf][k+2][r^swizzle]=pa[l].z; a[buf][k+3][r^swizzle]=pa[l].w;
            }
        }
        #pragma unroll
        for(int l=0;l<BP;++l) {
            const int r=lr+l*LOAD_ROWS;
            if(r<BN) {
                b[buf][k+0][r^swizzle]=pb[l].x; b[buf][k+1][r^swizzle]=pb[l].y;
                b[buf][k+2][r^swizzle]=pb[l].z; b[buf][k+3][r^swizzle]=pb[l].w;
            }
        }
    };
    int kt=0,kh=0,kw=0,kb=0,buf=0;
    fetch(0,0,0,0); put(0); lds_barrier();
    for(int step=0;step<steps;++step) {
        if(++kb==blocks) {
            kb=0;
            if(++kw==p.kw) {kw=0; if(++kh==p.kh) {kh=0;++kt;}}
        }
        if(step+1<steps) fetch(kt,kh,kw,kb);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll K_UNROLL
        for(int kk=0;kk<K2;++kk) {
            if constexpr((XOR_LDS && !FULL_A8) || BM>=192) {
                unsigned bb[RN];
                const int swizzle=XOR_LDS?(kk>>2)*(32/KC):0;
                #pragma unroll
                for(int g=0;g<RN/4;++g) {
                    const uint4 bv=*reinterpret_cast<const uint4*>(&b[buf][kk][(tx*4+g*COL_GROUP)^swizzle]);
                    bb[g*4+0]=bv.x;bb[g*4+1]=bv.y;bb[g*4+2]=bv.z;bb[g*4+3]=bv.w;
                }
                if constexpr(N9) bb[8]=b[buf][kk][128+tx];
                __builtin_amdgcn_sched_barrier(0);
                // Consume four A operands before loading the next four
                // to shorten their live range in the larger register tiles.
                #pragma unroll
                for(int g=0;g<RM/4;++g) {
                    const uint4 av=*reinterpret_cast<const uint4*>(&a[buf][kk][(ty*RM+g*4)^swizzle]);
                    const unsigned aa[4]={av.x,av.y,av.z,av.w};
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for(int i=0;i<4;++i) {
                        #pragma unroll
                        for(int j=0;j<RN;++j) acc[g*4+i][j]=dot2(aa[i],bb[j],acc[g*4+i][j]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            } else {
                unsigned aa[RM],bb[RN];
                const int swizzle=XOR_LDS?(kk>>2)*(32/KC):0;
                if constexpr(RM>=4) {
                    #pragma unroll
                    for(int g=0;g<RM/4;++g) {
                        const uint4 av=*reinterpret_cast<const uint4*>(&a[buf][kk][(ty*RM+g*4)^swizzle]);
                        aa[g*4+0]=av.x;aa[g*4+1]=av.y;aa[g*4+2]=av.z;aa[g*4+3]=av.w;
                    }
                } else {
                    const uint2 av=*reinterpret_cast<const uint2*>(&a[buf][kk][(ty*RM)^swizzle]);
                    aa[0]=av.x;aa[1]=av.y;
                }
                #pragma unroll
                for(int g=0;g<RN/4;++g) {
                    const uint4 bv=*reinterpret_cast<const uint4*>(&b[buf][kk][(tx*4+g*COL_GROUP)^swizzle]);
                    bb[g*4+0]=bv.x;bb[g*4+1]=bv.y;bb[g*4+2]=bv.z;bb[g*4+3]=bv.w;
                }
                if constexpr(N9) bb[8]=b[buf][kk][128+tx];
                if constexpr(!PIPE) __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int i=0;i<RM;++i) {
                    #pragma unroll
                    for(int j=0;j<RN;++j) acc[i][j]=dot2(aa[i],bb[j],acc[i][j]);
                }
                if constexpr(!PIPE) __builtin_amdgcn_sched_barrier(0);
            }
        }
        if constexpr(PIPE) __builtin_amdgcn_sched_barrier(0);
        if(step+1<steps) {put(buf^1);lds_barrier();buf^=1;}
    }
    #pragma unroll
    for(int i=0;i<RM;++i) {
        const int row=mb+ty*RM+i;
        if(row>=total_m) continue;
        #pragma unroll
        for(int j=0;j<RN;++j) {
            int c=nb+((N9 && j==8)?128+tx:tx*4+(j%4)+(j/4)*COL_GROUP);
            if(c<p.co) {
                const int64_t oi=static_cast<int64_t>(row)*p.co+c;
                y[oi]=finish(acc[i][j],bias,residual,p,row,c);
            }
        }
    }
}

// Entry-local codegen mode: both surfaces share the identical arithmetic body.
#if defined(__HIP_DEVICE_COMPILE__)
#define CONV04_CU __attribute__((target("cumode")))
#define CONV04_WGP __attribute__((target("no-cumode")))
#else
#define CONV04_CU
#define CONV04_WGP
#endif
template<int BN, int K_UNROLL=1, int BM=64, int BK=32, bool PACKED=false, bool XOR_LDS=false, bool PIPE=false, bool UPSAMPLE=false, bool FULL_A8=false, bool N9=false>
CONV04_WGP __launch_bounds__((BN==144 && !N9)?288:256)
__global__ void conv3d_tiled(
    const __half* __restrict__ x, const __half* __restrict__ w,
    const __half* __restrict__ bias, const __half* __restrict__ residual,
    const __half* __restrict__ cache, __half* __restrict__ y,
    P p,int m_start,int m_count) {
    conv3d_tiled_body<BN,K_UNROLL,BM,BK,PACKED,XOR_LDS,PIPE,UPSAMPLE,FULL_A8,N9>(x,w,bias,residual,cache,y,p,m_start,m_count);
}
template<int BN, int K_UNROLL=1, int BM=64, int BK=32, bool PACKED=false, bool XOR_LDS=false, bool PIPE=false, bool UPSAMPLE=false, bool FULL_A8=false, bool N9=false>
CONV04_CU __launch_bounds__((BN==144 && !N9)?288:256)
__global__ void conv3d_tiled_cu(
    const __half* __restrict__ x, const __half* __restrict__ w,
    const __half* __restrict__ bias, const __half* __restrict__ residual,
    const __half* __restrict__ cache, __half* __restrict__ y,
    P p,int m_start,int m_count) {
    conv3d_tiled_body<BN,K_UNROLL,BM,BK,PACKED,XOR_LDS,PIPE,UPSAMPLE,FULL_A8,N9>(x,w,bias,residual,cache,y,p,m_start,m_count);
}
#undef CONV04_CU
#undef CONV04_WGP

// Narrow RGB/patchified heads use eight-lane channel reductions and avoid
// computing 128 output columns when only three or twelve are requested.
template<int NC, bool PACKED=false, bool UPSAMPLE=false>
__launch_bounds__(256)
__global__ void conv3d_narrow(
    const __half* __restrict__ x, const __half* __restrict__ w,
    const __half* __restrict__ bias, const __half* __restrict__ residual,
    const __half* __restrict__ cache, __half* __restrict__ y,
    P p,int m_start,int m_count) {
    const int lane=threadIdx.x&7;
    const int out_base=blockIdx.y*NC;
    const int row=m_start+blockIdx.x*32+threadIdx.x/8;
    if(row>=m_start+m_count) return;
    int q=row/p.ow, ow=row%p.ow;
    int oh=q%p.oh; q/=p.oh;
    int ot=q%p.od, batch=q/p.od;
    float acc[NC];
    #pragma unroll
    for(int o=0;o<NC;++o) acc[o]=0;
    for(int kt=0;kt<p.kt;++kt)
    for(int kh=0;kh<p.kh;++kh)
    for(int kw=0;kw<p.kw;++kw) {
        const __half* xp=pixel<UPSAMPLE>(x,cache,p,batch,ot*p.sd-p.pd+kt,
                               oh*p.sh-p.ph+kh,ow*p.sw-p.pw+kw);
        if(!xp) continue;
        const int64_t wo=PACKED?
            ((static_cast<int64_t>(kt)*p.kh+kh)*p.kw+kw)*(p.ci/8):
            kt*p.ws_t+kh*p.ws_h+kw*p.ws_w;
        for(int c=lane*2;c<p.ci;c+=16) {
            union { unsigned u; uint16_t h[2]; } a;
            a.h[0]=reinterpret_cast<const uint16_t*>(xp)[c];
            a.h[1]=(c+1<p.ci)?reinterpret_cast<const uint16_t*>(xp)[c+1]:0;
            #pragma unroll
            for(int o=0;o<NC;++o) {
                const int oc=out_base+o;
                if(oc>=p.co) continue;
                union { unsigned u; uint16_t h[2]; } b;
                if constexpr(PACKED) {
                    const __half* wp=w+((wo+c/8)*p.co+oc)*8+c%8;
                    b.u=*reinterpret_cast<const unsigned*>(wp);
                } else {
                    const uint16_t* wp=reinterpret_cast<const uint16_t*>(w+oc*p.ws_o+wo);
                    b.h[0]=wp[c]; b.h[1]=(c+1<p.ci)?wp[c+1]:0;
                }
                acc[o]=dot2(a.u,b.u,acc[o]);
            }
        }
    }
    #pragma unroll
    for(int o=0;o<NC;++o) {
        float v=acc[o];
        v+=__shfl_down(v,4,8);v+=__shfl_down(v,2,8);v+=__shfl_down(v,1,8);
        const int oc=out_base+o;
        if(lane==0 && oc<p.co) {
            const int64_t oi=static_cast<int64_t>(row)*p.co+oc;
            y[oi]=finish(v,bias,residual,p,row,oc);
        }
    }
}
} // namespace

extern "C" int rdna2_fp16_conv3d_v04(
    const void* x,const void* weight,const void* bias,const void* residual,
    const void* cache,void* y,const rdna2_conv3d_v04_params* params,void* stream) {
    if(!x||!weight||!y||!params) return -1;
    const P p=*params;
    if(p.n<=0||p.ci<=0||p.co<=0||p.id<=0||p.ih<=0||p.iw<=0||
       p.kt<=0||p.kh<=0||p.kw<=0||p.od<=0||p.oh<=0||p.ow<=0||
       p.sd<=0||p.sh<=0||p.sw<=0||p.cache_t<0||p.pad_zero_t<0||
       p.pd<0||p.ph<0||p.pw<0||(p.cache_t&&!cache)||
       p.packed_weight<0||p.packed_weight>1||p.upsample2x<0||p.upsample2x>1||
       p.residual_mode<0||p.residual_mode>4||(p.residual_mode&&!residual)) return -1;
    if(p.residual_mode>=2 && (p.od!=1||(p.oh&1)||(p.ow&1)||p.cache_t||
       p.co>std::numeric_limits<int>::max()/2)) return -1;
    if(p.upsample2x && (p.id!=1||p.kt!=1||p.cache_t||p.pad_zero_t||p.pd||p.sd!=1||
       p.ih>std::numeric_limits<int>::max()/2||p.iw>std::numeric_limits<int>::max()/2)) return -1;
    if(p.packed_weight && (p.ci%8 || (reinterpret_cast<uintptr_t>(weight)&15u))) return -1;
    const int64_t m64=static_cast<int64_t>(p.n)*p.od*p.oh*p.ow;
    if(m64>std::numeric_limits<int>::max()) return -2;
    const int total=static_cast<int>(m64);
    const char* variant=std::getenv("TORCH_RDNA2_VAE_CONV_VARIANT");
    if(!variant) variant="auto_combo";
    const bool auto_bk32=variant && std::strcmp(variant,"auto_bk32")==0;
    const bool auto_bk32a8=variant && std::strcmp(variant,"auto_bk32a8")==0;
    const bool auto_144t256=variant && std::strcmp(variant,"auto_144t256")==0;
    const bool auto_combo=variant && std::strcmp(variant,"auto_combo")==0;
    const bool auto_combo128=variant && std::strcmp(variant,"auto_combo128")==0;
    const bool auto_pipe2=variant && std::strcmp(variant,"auto_pipe2")==0;
    const bool auto_bm256=variant && std::strcmp(variant,"auto_bm256")==0;
    const bool auto_bm192=variant && std::strcmp(variant,"auto_bm192")==0;
    const bool auto_variant=auto_bk32 || auto_bk32a8 || auto_144t256 || auto_combo ||
        auto_combo128 || auto_pipe2 || auto_bm256 || auto_bm192 ||
        (variant && std::strcmp(variant,"auto")==0);
    const bool use_bk32=auto_bk32 && p.packed_weight && p.ci%32==0 && p.co>=384;
    const bool use_bk32a8=auto_bk32a8 && p.packed_weight && p.ci%32==0 && p.co>=384;
    const bool use_n9=(auto_144t256||auto_combo||auto_combo128) && p.packed_weight &&
        (p.co==144||p.co==288||(auto_combo && p.co==576));
    const bool use_pipe2=(auto_pipe2||auto_combo||auto_combo128) && p.packed_weight &&
        p.co>=384 && !use_n9;
    const bool use_bm256=auto_bm256 && p.packed_weight && p.co>=384;
    const bool use_bm192=auto_bm192 && p.packed_weight && p.co>=384;
    const bool use96=(auto_variant || (variant && std::strncmp(variant,"bn96",4)==0)) && (p.co==96||p.co==192);
    const bool use144=use_n9 || (auto_variant?(p.co==144||p.co==288):
        (variant && std::strncmp(variant,"bn144",5)==0 && p.co%144==0));
    const bool m128=auto_variant || (variant && (std::strcmp(variant,"m128_bk16")==0 ||
                               (use96 && std::strcmp(variant,"bn96_m128")==0) ||
                               (use144 && std::strcmp(variant,"bn144_m128")==0)));
    const char* cu_mode=std::getenv("TORCH_RDNA2_VAE_CU_MODE");
    const bool use_cu=cu_mode && std::strcmp(cu_mode,"1")==0;
    const int unroll=variant && (std::strcmp(variant,"unroll4")==0||std::strcmp(variant,"bn96_u4")==0)?4:
                     variant && (std::strcmp(variant,"unroll2")==0||std::strcmp(variant,"bn96_u2")==0)?2:1;
    // Reject an oversized filter before multiplying dimensions. This also
    // keeps all subsequent arithmetic-cost products within int64_t.
    constexpr int64_t footprint_limit=112LL*1024*1024;
    int64_t filter_elements=p.ci;
    const int filter_dims[]={p.kt,p.kh,p.kw,p.co};
    for(const int dim:filter_dims) {
        if(filter_elements>footprint_limit/2/dim) return -3;
        filter_elements*=dim;
    }
    const int64_t filter_bytes=2*filter_elements;
    const int64_t reduction=filter_elements/p.co;
    const int64_t taps=reduction/p.ci;
    const bool packed_weight=p.packed_weight || (p.ws_w==p.ci &&
        p.ws_h==static_cast<int64_t>(p.kw)*p.ci &&
        p.ws_t==static_cast<int64_t>(p.kh)*p.kw*p.ci &&
        p.ws_o==reduction);
    const bool packed_spatial=p.xs_w==p.ci &&
        p.xs_h==static_cast<int64_t>(p.iw)*p.ci &&
        (!p.cache_t || (p.cs_w==p.ci &&
            p.cs_h==static_cast<int64_t>(p.iw)*p.ci));
    const char* geometric_mode=std::getenv("TORCH_RDNA2_VAE_GEOMETRIC_SLAB");
    const bool geometric=(!geometric_mode || std::strcmp(geometric_mode,"1")==0) &&
        packed_spatial && packed_weight;
    // A half-aligned interval of L bytes touches at most this many bytes
    // of 128-byte cache lines. Use wide arithmetic for candidate bounds.
    using Wide=__int128;
    const auto line=[](Wide bytes)->Wide { return ((bytes+253)/128)*128; };
    const Wide filter_lines=packed_weight?line(filter_bytes):
        static_cast<Wide>(p.co)*taps*line(2LL*p.ci);
    const Wide fixed_lines=filter_lines+(bias?line(2LL*p.co):0);
    if(fixed_lines>=footprint_limit) return -3;
    const auto fits=[&](int64_t first,int64_t count)->bool {
        Wide input=static_cast<Wide>(count)*taps*line(2LL*p.ci);
        if(geometric) {
            // R counts output rows and P counts output spatial planes.
            // S bounds their distinct input rows; W bounds row coverage.
            // The temporal tap multiplier remains conservative for rings,
            // repeated frames, padding and batches. For virtual nearest 2x,
            // index/2 cannot enlarge these tap/row sets; physical IH/IW still
            // bound the underlying storage, so this bound remains conservative.
            const int64_t rows=1+(first%p.ow+count-1)/p.ow;
            const int64_t planes=1+((first/p.ow)%p.oh+rows-1)/p.oh;
            const Wide row_taps=static_cast<Wide>(rows)*p.kh;
            const Wide row_span=static_cast<Wide>(rows-planes)*p.sh+
                static_cast<Wide>(planes)*p.kh;
            const Wide full_rows=static_cast<Wide>(planes)*p.ih;
            const Wide covered_rows=std::min(row_taps,std::min(row_span,full_rows));
            const int64_t covered_width=std::min<int64_t>(
                p.iw,(static_cast<int64_t>(p.ow)-1)*p.sw+p.kw);
            const Wide union_lines=static_cast<Wide>(p.kt)*covered_rows*
                line(static_cast<Wide>(2)*p.ci*covered_width);
            input=std::min(input,union_lines);
        }
        const Wide output=line(static_cast<Wide>(2)*count*p.co);
        Wide residual_lines=residual?output:0;
        if(residual && p.residual_mode>=2) {
            const int64_t source_ci=p.residual_mode==2?p.co:2LL*p.co;
            const int64_t last=first+count-1;
            const int64_t pairs=last/2-first/2+1;
            const Wide by_pairs=static_cast<Wide>(pairs)*line(2LL*source_ci);
            // OH/OW are even and OD is one, so adjacent physical source
            // rows remain contiguous across batch boundaries. Bound either
            // every horizontal pair separately or all complete source rows
            // touched; their minimum covers odd starts and sub-tile slabs.
            const int64_t source_rows=(last/p.ow)/2-(first/p.ow)/2+1;
            const Wide by_rows=line(static_cast<Wide>(source_rows)*(p.ow/2)*
                2*source_ci);
            residual_lines=std::min(by_pairs,by_rows);
        }
        return fixed_lines+input+output+residual_lines<=footprint_limit;
    };
    // Count issued arithmetic, including padded channel and output tiles.
    // The configured cap cannot exceed 200 GFLOP; the independent cache-footprint
    // bound remains active. No slab buffer is ever allocated.
    int64_t gflops=200;
    if(const char* cap=std::getenv("TORCH_RDNA2_VAE_SLAB_GFLOPS")) {
        char* end=nullptr;
        const long parsed=std::strtol(cap,&end,10);
        if(end!=cap && *end==0 && parsed>=1 && parsed<=200) gflops=parsed;
    }
    const int issued_bm=p.co<=16?32:(use_bm192?192:(use_bm256?256:(m128?128:64)));
    const int issued_bn=p.co<=16?4:(use144?144:(use96?96:128));
    const int issued_bk=p.co<=16?16:((use_bk32||use_bk32a8)?32:((m128&&!use96)?16:32));
    const int64_t issued_ci=((static_cast<int64_t>(p.ci)+issued_bk-1)/issued_bk)*issued_bk;
    const int64_t issued_co=((static_cast<int64_t>(p.co)+issued_bn-1)/issued_bn)*issued_bn;
    const int64_t issued_per_pixel=2*issued_ci*taps*issued_co;
    const int64_t arithmetic_rows=(gflops*1000000000LL/issued_per_pixel/issued_bm)*issued_bm;
    if(arithmetic_rows==0) return -3;
    const __half* xp=static_cast<const __half*>(x);
    const __half* wp=static_cast<const __half*>(weight);
    const __half* bp=static_cast<const __half*>(bias);
    const __half* rp=static_cast<const __half*>(residual);
    const __half* cp=static_cast<const __half*>(cache);
    __half* yp=static_cast<__half*>(y);
    hipStream_t hs=static_cast<hipStream_t>(stream);
    for(int64_t first=0;first<total;) {
        int64_t lo=0,hi=std::min<int64_t>(arithmetic_rows,total-first);
        while(lo<hi) {
            const int64_t mid=lo+(hi-lo+1)/2;
            if(fits(first,mid)) lo=mid;
            else hi=mid-1;
        }
        if(lo==0) return -3;
        // Keep large slabs tile-aligned, but never force a minimum that
        // exceeds the footprint budget. Short tails use masked outputs.
        if(lo>=issued_bm) lo=(lo/issued_bm)*issued_bm;
        const int count=static_cast<int>(lo);
        if(p.co<=16) {
            const dim3 grid((count+31)/32,(p.co+3)/4);
            #define CONV04_NARROW(PACK) do { \
                if(p.upsample2x) {hipLaunchKernelGGL((conv3d_narrow<4,PACK,true>),grid,dim3(256),0,hs,xp,wp,bp,rp,cp,yp,p,static_cast<int>(first),count);} \
                else {hipLaunchKernelGGL((conv3d_narrow<4,PACK,false>),grid,dim3(256),0,hs,xp,wp,bp,rp,cp,yp,p,static_cast<int>(first),count);} \
            } while(0)
            if(p.packed_weight) {CONV04_NARROW(true);}
            else {CONV04_NARROW(false);}
            #undef CONV04_NARROW
        } else {
            #define CONV04_TYPED_LAUNCH(FN,BN,UU,BM,BK,PACK,XR,PP,BLK) do { \
                if(p.upsample2x) {hipLaunchKernelGGL((FN<BN,UU,BM,BK,PACK,XR,PP,true>),grid,BLK,0,hs,xp,wp,bp,rp,cp,yp,p,static_cast<int>(first),count);} \
                else {hipLaunchKernelGGL((FN<BN,UU,BM,BK,PACK,XR,PP,false>),grid,BLK,0,hs,xp,wp,bp,rp,cp,yp,p,static_cast<int>(first),count);} \
            } while(0)
            #define CONV04_DISPATCH(BN,UU,BM,BK) do { \
                const dim3 grid(((count+BM-1)/BM)*((p.co+BN-1)/BN)); \
                const dim3 block((BN==144)?288:256); \
                if(p.packed_weight) { \
                    if(use_cu) {CONV04_TYPED_LAUNCH(conv3d_tiled_cu,BN,UU,BM,BK,true,false,false,block);} \
                    else {CONV04_TYPED_LAUNCH(conv3d_tiled,BN,UU,BM,BK,true,false,false,block);} \
                } else { \
                    if(use_cu) {CONV04_TYPED_LAUNCH(conv3d_tiled_cu,BN,UU,BM,BK,false,false,false,block);} \
                    else {CONV04_TYPED_LAUNCH(conv3d_tiled,BN,UU,BM,BK,false,false,false,block);} \
                } \
            } while(0)
            #define CONV04_LAUNCH(BN,UU) CONV04_DISPATCH(BN,UU,64,32)
            #define CONV04_LAUNCH_WIDE(BN,BK) CONV04_DISPATCH(BN,1,128,BK)
            if(use_bm192) {
                const dim3 grid(((count+191)/192)*((p.co+127)/128));
                if(use_cu)
                    CONV04_TYPED_LAUNCH(conv3d_tiled_cu,128,1,192,16,true,false,false,dim3(256));
                else
                    CONV04_TYPED_LAUNCH(conv3d_tiled,128,1,192,16,true,false,false,dim3(256));
            } else if(use_bm256) {
                const dim3 grid(((count+255)/256)*((p.co+127)/128));
                if(use_cu)
                    CONV04_TYPED_LAUNCH(conv3d_tiled_cu,128,1,256,16,true,false,false,dim3(256));
                else
                    CONV04_TYPED_LAUNCH(conv3d_tiled,128,1,256,16,true,false,false,dim3(256));
            } else if(use_bk32a8) {
                const dim3 grid(((count+127)/128)*((p.co+127)/128));
                #define CONV04_A8_LAUNCH(FN) do { \
                    if(p.upsample2x) {hipLaunchKernelGGL((FN<128,1,128,32,true,true,false,true,true>),grid,dim3(256),0,hs,xp,wp,bp,rp,cp,yp,p,static_cast<int>(first),count);} \
                    else {hipLaunchKernelGGL((FN<128,1,128,32,true,true,false,false,true>),grid,dim3(256),0,hs,xp,wp,bp,rp,cp,yp,p,static_cast<int>(first),count);} \
                } while(0)
                if(use_cu) {CONV04_A8_LAUNCH(conv3d_tiled_cu);}
                else {CONV04_A8_LAUNCH(conv3d_tiled);}
                #undef CONV04_A8_LAUNCH
            } else if(use_bk32) {
                const dim3 grid(((count+127)/128)*((p.co+127)/128));
                if(use_cu)
                    CONV04_TYPED_LAUNCH(conv3d_tiled_cu,128,1,128,32,true,true,false,dim3(256));
                else
                    CONV04_TYPED_LAUNCH(conv3d_tiled,128,1,128,32,true,true,false,dim3(256));
            } else if(use_pipe2) {
                const dim3 grid(((count+127)/128)*((p.co+127)/128));
                if(use_cu)
                    CONV04_TYPED_LAUNCH(conv3d_tiled_cu,128,2,128,16,true,false,true,dim3(256));
                else
                    CONV04_TYPED_LAUNCH(conv3d_tiled,128,2,128,16,true,false,true,dim3(256));
            } else if(use_n9) {
                const dim3 grid(((count+127)/128)*((p.co+143)/144));
                #define CONV04_N9_LAUNCH(FN) do { \
                    if(p.upsample2x) {hipLaunchKernelGGL((FN<144,1,128,16,true,false,false,true,false,true>),grid,dim3(256),0,hs,xp,wp,bp,rp,cp,yp,p,static_cast<int>(first),count);} \
                    else {hipLaunchKernelGGL((FN<144,1,128,16,true,false,false,false,false,true>),grid,dim3(256),0,hs,xp,wp,bp,rp,cp,yp,p,static_cast<int>(first),count);} \
                } while(0)
                if(use_cu) {CONV04_N9_LAUNCH(conv3d_tiled_cu);}
                else {CONV04_N9_LAUNCH(conv3d_tiled);}
                #undef CONV04_N9_LAUNCH
            } else if(use144) {
                if(m128) {CONV04_LAUNCH_WIDE(144,16);}
                else {CONV04_LAUNCH(144,1);}
            } else if(use96) {
                if(m128) {CONV04_LAUNCH_WIDE(96,32);}
                else if(unroll==4) {CONV04_LAUNCH(96,4);}
                else if(unroll==2) {CONV04_LAUNCH(96,2);}
                else {CONV04_LAUNCH(96,1);}
            } else {
                if(m128) {CONV04_LAUNCH_WIDE(128,16);}
                else if(unroll==4) {CONV04_LAUNCH(128,4);}
                else if(unroll==2) {CONV04_LAUNCH(128,2);}
                else {CONV04_LAUNCH(128,1);}
            }
            #undef CONV04_LAUNCH
            #undef CONV04_LAUNCH_WIDE
            #undef CONV04_DISPATCH
            #undef CONV04_TYPED_LAUNCH
        }
        const auto error=hipGetLastError();
        if(error!=hipSuccess) return static_cast<int>(error);
        first+=count;
    }
    return 0;
}
