// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// One Wave32 per head: headwise RMS, per-feature gamma, then split-half RoPE.
// Q/K may be noncontiguous views into one disjoint QKV allocation. No FP16
// downcast is used for FP32 normalization. ND geometry is supplied by the
// caller's frequency matrix; storage offsets are independent of ND positions.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

namespace {
template<int DT>
__device__ __forceinline__ float nr_load(const void* p, size_t i) {
    if constexpr (DT == 0) return static_cast<const float*>(p)[i];
    else if constexpr (DT == 1) return __half2float(static_cast<const __half*>(p)[i]);
    else return __uint_as_float(static_cast<uint32_t>(static_cast<const uint16_t*>(p)[i]) << 16);
}
template<int DT>
__device__ __forceinline__ void nr_store(void* p, size_t i, float x) {
    if constexpr (DT == 0) static_cast<float*>(p)[i] = x;
    else if constexpr (DT == 1) static_cast<__half*>(p)[i] = __float2half_rn(x);
    else {
        uint32_t u = __float_as_uint(x);
        uint16_t b = ((u & 0x7fffffffu) > 0x7f800000u)
            ? static_cast<uint16_t>((u >> 16) | 0x40u)
            : static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        static_cast<uint16_t*>(p)[i] = b;
    }
}
struct NRStride { size_t b, s, h; };

// Gamma loads are compile-time typed. Keeping a runtime three-way load inside
// the predicated pair loop produced a missing address-register definition in
// one compiled BF16 path; each Q/K row now has one static gamma type.
template<int D, int IO, int GD>
__device__ __forceinline__ void nr_row(
    void* X, const void* G, const float* F, NRStride st, NRStride fs,
    size_t gh, size_t fp, int b, int s, int h, int lane,
    int rot_dim, float eps) {
    const size_t xb = static_cast<size_t>(b)*st.b + static_cast<size_t>(s)*st.s
                    + static_cast<size_t>(h)*st.h;
    const size_t gb = static_cast<size_t>(h)*gh;
    const size_t fb = static_cast<size_t>(b)*fs.b + static_cast<size_t>(s)*fs.s
                    + static_cast<size_t>(h)*fs.h;
    const int half = rot_dim / 2;
    constexpr int P = D / 64;
    constexpr int T = D / 32;
    float a[P], c[P], tail[T];
    float sum = 0.0f;
    #pragma unroll
    for (int j=0;j<P;++j) {
        const int p = lane + 32*j;
        a[j] = p < half ? nr_load<IO>(X,xb+p) : 0.0f;
        c[j] = p < half ? nr_load<IO>(X,xb+p+half) : 0.0f;
        sum += a[j]*a[j] + c[j]*c[j];
    }
    #pragma unroll
    for (int j=0;j<T;++j) {
        const int t = rot_dim + lane + 32*j;
        tail[j] = t < D ? nr_load<IO>(X,xb+t) : 0.0f;
        sum += tail[j]*tail[j];
    }
    #pragma unroll
    for(int sh=16;sh>0;sh>>=1) sum += __shfl_xor(sum,sh,32);
    const float inv = rsqrtf(sum/static_cast<float>(D) + eps);
    // Every source element of this head is already in registers. Rotation
    // writes can safely alias Q/K, including a fused QKV allocation.
    #pragma unroll
    for (int j=0;j<P;++j) {
        const int p=lane+32*j;
        if(p<half) {
            const float x=(a[j]*inv)*nr_load<GD>(G,gb+p);
            const float y=(c[j]*inv)*nr_load<GD>(G,gb+p+half);
            const float* f=F+fb+static_cast<size_t>(p)*fp;
            // Explicit 2x2 matrices also cover supplied ND frequency layouts.
            nr_store<IO>(X,xb+p,x*f[0]+y*f[1]);
            nr_store<IO>(X,xb+p+half,x*f[2]+y*f[3]);
        }
    }
    #pragma unroll
    for (int j=0;j<T;++j) {
        const int t=rot_dim+lane+32*j;
        if(t<D) nr_store<IO>(X,xb+t,(tail[j]*inv)*nr_load<GD>(G,gb+t));
    }
}
template<int D, int IO, int QGD, int KGD>
__launch_bounds__(256)
__global__ void head_rmsnorm_rope_v03(
    void* Q, void* K, const void* QG, const void* KG, const float* F,
    NRStride qs, NRStride ks, NRStride fs,
    size_t qgh, size_t kgh, size_t fp,
    int B, int S, int Hq, int Hk, int rot_dim, float eps) {
    const bool is_k = blockIdx.z != 0;
    const int H = is_k ? Hk : Hq;
    const size_t row = static_cast<size_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= static_cast<size_t>(B) * S * H) return;
    const int h = static_cast<int>(row % H);
    const size_t token = row / H;
    const int s = static_cast<int>(token % S);
    const int b = static_cast<int>(token / S);
    if (is_k)
        nr_row<D,IO,KGD>(K,KG,F,ks,fs,kgh,fp,b,s,h,lane,rot_dim,eps);
    else
        nr_row<D,IO,QGD>(Q,QG,F,qs,fs,qgh,fp,b,s,h,lane,rot_dim,eps);
}

template<int D,int IO,int QGD,int KGD>
int nr_launch(void* Q,void* K,const void* QG,const void* KG,const float* F,
    NRStride qs,NRStride ks,NRStride fs,size_t qgh,size_t kgh,size_t fp,
    int B,int S,int Hq,int Hk,int rot,float eps,hipStream_t stream) {
    const size_t rows=static_cast<size_t>(B)*S*(Hq > Hk ? Hq : Hk);
    hipLaunchKernelGGL((head_rmsnorm_rope_v03<D,IO,QGD,KGD>),
        dim3((rows+7)/8,1,2),dim3(256),0,stream,
        Q,K,QG,KG,F,qs,ks,fs,qgh,kgh,fp,B,S,Hq,Hk,rot,eps);
    return static_cast<int>(hipGetLastError());
}

template<int D,int IO>
int nr_dispatch(void* Q,void* K,const void* QG,const void* KG,const float* F,
    NRStride qs,NRStride ks,NRStride fs,size_t qgh,size_t kgh,size_t fp,
    int B,int S,int Hq,int Hk,int qgd,int kgd,int rot,float eps,hipStream_t stream) {
    #define NR_GAMMA(QT,KT) nr_launch<D,IO,QT,KT>(Q,K,QG,KG,F,qs,ks,fs,qgh,kgh,fp,B,S,Hq,Hk,rot,eps,stream)
    #define NR_K(QT) do {if(kgd==0)return NR_GAMMA(QT,0);if(kgd==1)return NR_GAMMA(QT,1);return NR_GAMMA(QT,2);} while(0)
    if(qgd==0) NR_K(0);
    if(qgd==1) NR_K(1);
    NR_K(2);
    #undef NR_K
    #undef NR_GAMMA
}
} // namespace

// strides: Q(b,s,h), K(b,s,h), F(b,s,h,pair), q_gamma_head, k_gamma_head.
// The matrix's final two axes must be contiguous [2,2], gamma feature stride 1.
// Host binding verifies disjoint Q/K views and broadcasts before this C ABI.
extern "C" int rdna2_head_rmsnorm_rope_launch(
    void* Q,void* K,const void* QG,const void* KG,const float* F,
    const int64_t* strides,int B,int S,int Hq,int Hk,int D,int io,
    int qgd,int kgd,int rot,float eps,void* stream) {
    if(!Q||!K||!QG||!KG||(!F&&rot>0)||!strides) return -1;
    if(B<=0||S<=0||Hq<=0||Hk<=0||(D!=64&&D!=128&&D!=256)) return -2;
    if(io<0||io>2||qgd<0||qgd>2||kgd<0||kgd>2) return -3;
    if(rot<0||rot>D||(rot&1)||!isfinite(eps)||eps<=0.0f) return -4;
    for(int i=0;i<12;++i) if(strides[i]<0) return -5;
    const size_t rows=static_cast<size_t>(B)*S*(Hq > Hk ? Hq : Hk);
    if((rows+7)/8>2147483647u) return -6;
    NRStride qs={static_cast<size_t>(strides[0]),static_cast<size_t>(strides[1]),static_cast<size_t>(strides[2])};
    NRStride ks={static_cast<size_t>(strides[3]),static_cast<size_t>(strides[4]),static_cast<size_t>(strides[5])};
    NRStride fs={static_cast<size_t>(strides[6]),static_cast<size_t>(strides[7]),static_cast<size_t>(strides[8])};
    const size_t fp=strides[9],qgh=strides[10],kgh=strides[11];
    hipStream_t st=static_cast<hipStream_t>(stream);
    #define NR_CALL(DIM,IO) nr_dispatch<DIM,IO>(Q,K,QG,KG,F,qs,ks,fs,qgh,kgh,fp,B,S,Hq,Hk,qgd,kgd,rot,eps,st)
    if(D==64) {if(io==0)return NR_CALL(64,0);if(io==1)return NR_CALL(64,1);return NR_CALL(64,2);}
    if(D==128){if(io==0)return NR_CALL(128,0);if(io==1)return NR_CALL(128,1);return NR_CALL(128,2);}
    if(io==0)return NR_CALL(256,0);if(io==1)return NR_CALL(256,1);return NR_CALL(256,2);
    #undef NR_CALL
}
