// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <limits.h>
#include <math.h>
#include <type_traits>

// gfx1030 opt-in Sage2 v4: INT8 QK and UINT8-by-INT8 PV with FP32 online state.
// BM=D128:128/D64:64, BN=64. Probabilities are quantized to UINT8 at each
// local row/tile maximum, shifted to signed bytes, and consumed by sdot4.
// The exact +128*sum(Vq) correction restores the unsigned dot product.
// INT32 PV tile accumulators feed an independently rescaled FP32 output.
// V is smoothed by its global channel mean and quantized per tile/channel.
// Q LDS plus aliased K/V LDS: D128 24 KiB; D64 8 KiB.
// No atomics, score matrix, or inter-workgroup reduction of outputs.

typedef __fp16 h2v4 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float dot2v4(h2v4 a, h2v4 b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_fdot2(a, b, c, false);
#else
    return c;
#endif
}
__device__ __forceinline__ int32_t dot4v4(int32_t a, int32_t b, int32_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    return c;
#endif
}
__device__ __forceinline__ uint32_t ph2v4(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return __builtin_bit_cast(uint32_t, h);
}
__device__ __forceinline__ h2v4 uh2v4(uint32_t p) {
    return __builtin_bit_cast(h2v4, p);
}
__device__ __forceinline__ uint32_t ld2v4(const __half* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ float bf16_bits_to_f32_v4(uint16_t b) {
    if ((b & 0x7fffu) > 0x7f80u) return __uint_as_float(0x7fc00000u);
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}
__device__ __forceinline__ uint16_t f32_to_bf16_rne_v4(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>(0x7fc0u);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16);
}

// DTYPE codes: 0 = float32, 1 = float16, 2 = bfloat16.
// Exact RNE conversion matching PyTorch .to(torch.float16) / .to(out_dtype) bit-for-bit (0 ULP).
template<int DTYPE>
__device__ __forceinline__ uint32_t ld2_as_h2_v4(const void* base, size_t elem_offset) {
    if constexpr (DTYPE == 0) {
        float2 f = *reinterpret_cast<const float2*>(static_cast<const float*>(base) + elem_offset);
        return ph2v4(f.x, f.y);
    } else if constexpr (DTYPE == 1) {
        return *reinterpret_cast<const uint32_t*>(static_cast<const __half*>(base) + elem_offset);
    } else {
        uint32_t raw = *reinterpret_cast<const uint32_t*>(static_cast<const uint16_t*>(base) + elem_offset);
        float f0 = bf16_bits_to_f32_v4(static_cast<uint16_t>(raw & 0xffffu));
        float f1 = bf16_bits_to_f32_v4(static_cast<uint16_t>(raw >> 16));
        return ph2v4(f0, f1);
    }
}

template<int DTYPE>
__device__ __forceinline__ uint2 ld4_as_h4_v4(const void* base, size_t elem_offset) {
    if constexpr (DTYPE == 0) {
        float4 f = *reinterpret_cast<const float4*>(static_cast<const float*>(base) + elem_offset);
        return make_uint2(ph2v4(f.x, f.y), ph2v4(f.z, f.w));
    } else if constexpr (DTYPE == 1) {
        return *reinterpret_cast<const uint2*>(static_cast<const __half*>(base) + elem_offset);
    } else {
        uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(base) + elem_offset);
        float f0 = bf16_bits_to_f32_v4(static_cast<uint16_t>(raw.x & 0xffffu));
        float f1 = bf16_bits_to_f32_v4(static_cast<uint16_t>(raw.x >> 16));
        float f2 = bf16_bits_to_f32_v4(static_cast<uint16_t>(raw.y & 0xffffu));
        float f3 = bf16_bits_to_f32_v4(static_cast<uint16_t>(raw.y >> 16));
        return make_uint2(ph2v4(f0, f1), ph2v4(f2, f3));
    }
}

template<int DTYPE>
__device__ __forceinline__ float ld1_via_f16_v4(const void* base, size_t elem_offset) {
    if constexpr (DTYPE == 0) {
        float f = *(static_cast<const float*>(base) + elem_offset);
        return __half2float(__float2half_rn(f));
    } else if constexpr (DTYPE == 1) {
        return __half2float(*(static_cast<const __half*>(base) + elem_offset));
    } else {
        uint16_t raw = *(static_cast<const uint16_t*>(base) + elem_offset);
        return __half2float(__float2half_rn(bf16_bits_to_f32_v4(raw)));
    }
}

template<int OUT_DTYPE>
__device__ __forceinline__ void st4_from_h2_pair_v4(void* base, size_t elem_offset, __half2 h01, __half2 h23) {
    if constexpr (OUT_DTYPE == 0) {
        float2 f01 = __half22float2(h01);
        float2 f23 = __half22float2(h23);
        *reinterpret_cast<float4*>(static_cast<float*>(base) + elem_offset) =
            make_float4(f01.x, f01.y, f23.x, f23.y);
    } else if constexpr (OUT_DTYPE == 1) {
        uint32_t u01 = __builtin_bit_cast(uint32_t, h01);
        uint32_t u23 = __builtin_bit_cast(uint32_t, h23);
        *reinterpret_cast<uint2*>(static_cast<__half*>(base) + elem_offset) = make_uint2(u01, u23);
    } else {
        float2 f01 = __half22float2(h01);
        float2 f23 = __half22float2(h23);
        uint32_t b01 = static_cast<uint32_t>(f32_to_bf16_rne_v4(f01.x)) |
                       (static_cast<uint32_t>(f32_to_bf16_rne_v4(f01.y)) << 16);
        uint32_t b23 = static_cast<uint32_t>(f32_to_bf16_rne_v4(f23.x)) |
                       (static_cast<uint32_t>(f32_to_bf16_rne_v4(f23.y)) << 16);
        *reinterpret_cast<uint2*>(static_cast<uint16_t*>(base) + elem_offset) = make_uint2(b01, b23);
    }
}

// Per-64-token absmax/RNE quantization. K centering occurs in FP32 without
// materializing a centered FP16 tensor. Invalid Q blocks use a negative scale
// as a rare-path flag for Q and K. The attention rare path marks only
// original nonfinite rows, allowing causal masking to remove future bad keys.
template<int D, bool CENTER_K>
__launch_bounds__(256)
__global__ void rdna2_quant_v4(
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

// Direct strided Q quantization (eliminates q16 global allocation/copy/transpose).
// Preserves exact intermediate FP16 RNE rounding so Qq & Qs are 0-ULP identical to v4.
template<int D, int Q_DTYPE>
__launch_bounds__(256)
__global__ void rdna2_quant_q_strided_v4(
    const void* __restrict__ Q, size_t q_sb, size_t q_sh, size_t q_ss, int H,
    int8_t* __restrict__ Qq, float* __restrict__ Qs,
    int N, int nb, float prescale) {
    constexpr int NC = D/4;
    const int tid = threadIdx.x, bh = blockIdx.y, blk = blockIdx.x;
    const int b = bh / H, h = bh % H;
    const int row = blk*64 + (tid>>2), col = (tid&3)*NC;
    const size_t src_row_off = static_cast<size_t>(b)*q_sb + static_cast<size_t>(h)*q_sh +
                               static_cast<size_t>(row)*q_ss + col;
    const size_t dst_base = (static_cast<size_t>(bh)*N + row)*D + col;
    float vals[NC];
    float mx = 0.0f;
    int invalid = 0;
    if (row < N) {
        #pragma unroll
        for (int g = 0; g < NC / 4; ++g) {
            uint2 h4 = ld4_as_h4_v4<Q_DTYPE>(Q, src_row_off + g * 4);
            float2 f01 = __half22float2(__builtin_bit_cast(__half2, h4.x));
            float2 f23 = __half22float2(__builtin_bit_cast(__half2, h4.y));
            float raw[4] = {f01.x * prescale, f01.y * prescale, f23.x * prescale, f23.y * prescale};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                invalid |= !isfinite(raw[j]);
                vals[g * 4 + j] = isfinite(raw[j]) ? raw[j] : 0.0f;
                mx = fmaxf(mx, fabsf(vals[g * 4 + j]));
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < NC; ++i) vals[i] = 0.0f;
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
            Qs[static_cast<size_t>(bh)*nb+blk] = bad ? -scale : scale;
        }
    }
    __syncthreads();
    if (row<N) {
        float inv=1.0f/maxima[0];
        int32_t* dst=reinterpret_cast<int32_t*>(Qq+dst_base);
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
// without padding. Q/K storage needs no padded bank-skew columns.
template<int PACKED_D, int TOKENS=64>
__device__ __forceinline__ int qkoffv4(int feat, int token) {
    constexpr int PER=PACKED_D/4;
    return feat*TOKENS + (token ^ ((feat/PER)*8));
}


// K and V channel means share one launch. K smoothing is disabled for Idol so
// its pre-existing uncentered QK quantizer convention remains unchanged.
template<int D>
__launch_bounds__(256)
__global__ void rdna2_kvmean_v4(
    const __half* __restrict__ K, const __half* __restrict__ V,
    float* __restrict__ Kmean, float* __restrict__ Vmean, int NK, int center_k) {
    const int c = blockIdx.x * 32 + (threadIdx.x & 31);
    const int w = threadIdx.x >> 5, bh = blockIdx.y;
    const size_t base = static_cast<size_t>(bh) * NK * D + c;
    float ka=0, kb=0, kc=0, kd=0, va=0, vb=0, vc=0, vd=0;
    for (int r=w; r<NK; r+=32) {
        const size_t p=base+static_cast<size_t>(r)*D;
        if (center_k) ka+=__half2float(K[p]);
        va+=__half2float(V[p]);
        if(r+8<NK) {if(center_k) kb+=__half2float(K[p+8*D]); vb+=__half2float(V[p+8*D]);}
        if(r+16<NK) {if(center_k) kc+=__half2float(K[p+16*D]); vc+=__half2float(V[p+16*D]);}
        if(r+24<NK) {if(center_k) kd+=__half2float(K[p+24*D]); vd+=__half2float(V[p+24*D]);}
    }
    __shared__ float ks[8][32], vs[8][32];
    ks[w][threadIdx.x&31]=(ka+kb)+(kc+kd);
    vs[w][threadIdx.x&31]=(va+vb)+(vc+vd);
    __syncthreads();
    if(w==0) {
        float a=0,b=0;
        #pragma unroll
        for(int j=0;j<8;++j) {a+=ks[j][threadIdx.x&31];b+=vs[j][threadIdx.x&31];}
        const size_t dst=static_cast<size_t>(bh)*D+c;
        Kmean[dst]=isfinite(a)?a/static_cast<float>(NK):0.0f;
        // Nonfinite V must be flagged per tile, not propagated into all future
        // or past causal tiles by the mean reduction.
        Vmean[dst]=isfinite(b)?b/static_cast<float>(NK):0.0f;
    }
}

// One workgroup handles 64 tokens x 32 channels. Input loads and output stores
// are channel-coalesced. Each thread keeps eight residuals in registers.
// Vpack: [BH, ceil(NK/64), 16 token-quads, D] int32.
// Vscale and Vsum: [BH, ceil(NK/64), D], FP32 and INT32 respectively.
template<int D>
__launch_bounds__(256)
__global__ void rdna2_quant_v_channel_v4(
    const __half* __restrict__ V, const float* __restrict__ Vmean,
    int32_t* __restrict__ Vpack, float* __restrict__ Vscale,
    int32_t* __restrict__ Vsum, int NK, int nb) {
    const int tile=blockIdx.x/(D/32), cg=blockIdx.x%(D/32);
    const int bh=blockIdx.y, lane=threadIdx.x&31, wave=threadIdx.x>>5;
    const int c=cg*32+lane, r0=tile*64+wave*8;
    const float mean=Vmean[static_cast<size_t>(bh)*D+c];
    float values[8], mx=0.0f;
    int bad=0;
    #pragma unroll
    for(int j=0;j<8;++j) {
        float x=0.0f;
        if(r0+j<NK) x=__half2float(V[(static_cast<size_t>(bh)*NK+r0+j)*D+c])-mean;
        bad|=!isfinite(x);
        values[j]=isfinite(x)?x:0.0f;
        mx=fmaxf(mx,fabsf(values[j]));
    }
    __shared__ float maxima[8][32];
    __shared__ int sums[8][32];
    maxima[wave][lane]=mx; sums[wave][lane]=bad;
    __syncthreads();
    if(wave==0) {
        float m=0.0f; int b=0;
        #pragma unroll
        for(int w=0;w<8;++w) {m=fmaxf(m,maxima[w][lane]);b|=sums[w][lane];}
        float sc=fmaxf(m/127.0f,1e-12f);
        maxima[0][lane]=sc;
        Vscale[(static_cast<size_t>(bh)*nb+tile)*D+c]=b?NAN:sc;
    }
    __syncthreads();
    const float inv=1.0f/maxima[0][lane];
    int sum=0;
    #pragma unroll
    for(int q=0;q<2;++q) {
        uint32_t packed=0;
        #pragma unroll
        for(int j=0;j<4;++j) {
            const int qi=static_cast<int>(fminf(127.0f,fmaxf(-127.0f,nearbyintf(values[q*4+j]*inv))));
            sum+=qi;
            packed|=static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)))<<(8*j);
        }
        Vpack[((static_cast<size_t>(bh)*nb+tile)*16+wave*2+q)*D+c]=static_cast<int32_t>(packed);
    }
    sums[wave][lane]=sum;
    __syncthreads();
    if(wave==0) {
        int s=0;
        #pragma unroll
        for(int w=0;w<8;++w) s+=sums[w][lane];
        Vsum[(static_cast<size_t>(bh)*nb+tile)*D+c]=s;
    }
}

__device__ __forceinline__ uint32_t prob4_u8shift_v4(float a,float b,float c,float d) {
    float p[4]={a,b,c,d};
    uint32_t u=0;
    #pragma unroll
    for(int j=0;j<4;++j) {
        // NaN remains in the FP32 denominator. Never cast NaN to integer.
        const int q=isfinite(p[j])?static_cast<int>(fminf(255.0f,fmaxf(0.0f,nearbyintf(p[j]*255.0f)))):0;
        u|=static_cast<uint32_t>(q)<<(8*j);
    }
    return u^0x80808080u;
}

template<int D, bool CAUSAL, int BM, int DT>
__attribute__((amdgpu_waves_per_eu(4,8)))
__launch_bounds__(256)
__global__ void rdna2_sage2_v4_fwd(
    const void* __restrict__ Q, size_t q_sb,size_t q_sh,size_t q_ss,
    const __half* __restrict__ K,
    const int8_t* __restrict__ Qq,const int8_t* __restrict__ Kq,
    const float* __restrict__ Qs,const float* __restrict__ Ks,
    const int32_t* __restrict__ Vpack,const float* __restrict__ Vscale,
    const int32_t* __restrict__ Vsum,const float* __restrict__ Vmean,
    void* __restrict__ O,size_t o_sb,size_t o_sh,size_t o_ss,
    int H,int NQ,int NK) {
    constexpr int F=D/4,DC=D/16,R=BM/16;
    const int tid=threadIdx.x,ty=tid>>4,tx=tid&15;
    const int bh=blockIdx.y,qstart=blockIdx.x*BM,qo=ty*R,ko=tx*4;
    const int nk=(NK+63)/64,nq=(NQ+63)/64;
    const size_t qb=static_cast<size_t>(bh)*NQ*D,kb=static_cast<size_t>(bh)*NK*D;
    __shared__ uint32_t qlds[F*BM];
    // Both K (64 x D INT8) and V (16 x D INT32) occupy D*16 words.
    __shared__ uint32_t kvlds[D*16];
    {
        const int f0=(tid&3)*(F/4);
        #pragma unroll
        for(int pass=0;pass<BM/64;++pass) {
            const int row=pass*64+(tid>>2);
            #pragma unroll
            for(int j=0;j<F/4;++j) {
                uint32_t u=0;
                if(qstart+row<NQ)
                    u=*reinterpret_cast<const uint32_t*>(Qq+qb+static_cast<size_t>(qstart+row)*D+(f0+j)*4);
                qlds[qkoffv4<F,BM>(f0+j,row)]=u;
            }
        }
    }
    float qs=Qs[static_cast<size_t>(bh)*nq+min((qstart+qo)/64,nq-1)];
    bool badq[R]={};
    if(qs<0.0f) {
        qs=-qs;
        const int b=bh/H,h=bh%H;
        const size_t qbh=static_cast<size_t>(b)*q_sb+static_cast<size_t>(h)*q_sh;
        #pragma unroll
        for(int i=0;i<R;++i)
            if(qstart+qo+i<NQ)
                for(int d=0;d<D;++d)
                    badq[i]|=!isfinite(ld1_via_f16_v4<DT>(Q,qbh+static_cast<size_t>(qstart+qo+i)*q_ss+d));
    }
    float m[R],l[R],acc[R][DC];
    #pragma unroll
    for(int i=0;i<R;++i) {
        m[i]=-INFINITY;l[i]=0;
        #pragma unroll
        for(int j=0;j<DC;++j) acc[i][j]=0;
    }
    __syncthreads();
    int ntiles=nk;
    if constexpr(CAUSAL) ntiles=(min(NK,qstart+BM)+63)/64;
    for(int tile=0;tile<ntiles;++tile) {
        const int ks0=tile*64;
        {
            const int row=tid>>2,f0=(tid&3)*(F/4);
            #pragma unroll
            for(int j=0;j<F/4;++j) {
                uint32_t u=0;
                if(ks0+row<NK)
                    u=*reinterpret_cast<const uint32_t*>(Kq+kb+static_cast<size_t>(ks0+row)*D+(f0+j)*4);
                kvlds[qkoffv4<F>(f0+j,row)]=u;
            }
        }
        __syncthreads();
        int32_t scores[R][4]={};
        #pragma unroll 2
        for(int d=0;d<F;++d) {
            int32_t a[R],b[4];
            #pragma unroll
            for(int i=0;i<R;++i)a[i]=static_cast<int32_t>(qlds[qkoffv4<F,BM>(d,qo+i)]);
            #pragma unroll
            for(int j=0;j<4;++j)b[j]=static_cast<int32_t>(kvlds[qkoffv4<F>(d,ko+j)]);
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for(int i=0;i<R;++i)
                #pragma unroll
                for(int j=0;j<4;++j)scores[i][j]=dot4v4(a[i],b[j],scores[i][j]);
            __builtin_amdgcn_sched_barrier(0);
        }
        float ks=Ks[static_cast<size_t>(bh)*nk+tile];
        bool badk[4]={};
        if(ks<0.0f) {
            ks=-ks;
            #pragma unroll
            for(int j=0;j<4;++j)
                if(ks0+ko+j<NK)
                    for(int d=0;d<D;++d)
                        badk[j]|=!isfinite(__half2float(K[kb+static_cast<size_t>(ks0+ko+j)*D+d]));
        }
        const float qks=qs*ks;
        uint32_t pp[R];
        float beta[R];
        #pragma unroll
        for(int i=0;i<R;++i) {
            float p[4];
            #pragma unroll
            for(int j=0;j<4;++j) {
                const int key=ks0+ko+j;
                bool valid=key<NK;
                if constexpr(CAUSAL) valid=valid&&key<=qstart+qo+i;
                p[j]=valid?((badq[i]||badk[j])?NAN:static_cast<float>(scores[i][j])*qks):-INFINITY;
            }
            float r=fmaxf(fmaxf(p[0],p[1]),fmaxf(p[2],p[3]));
            #pragma unroll
            for(int off=8;off;off>>=1) r=fmaxf(r,__shfl_xor(r,off,16));
            const float mn=fmaxf(m[i],r);
            const float alpha=(m[i]==-INFINITY&&mn==-INFINITY)?1.0f:exp2f(m[i]-mn);
            const float b=r==-INFINITY?0.0f:exp2f(r-mn);
            #pragma unroll
            for(int j=0;j<4;++j) p[j]=p[j]==-INFINITY?0.0f:exp2f(p[j]-r);
            float s=(p[0]+p[1])+(p[2]+p[3]);
            #pragma unroll
            for(int off=8;off;off>>=1)s+=__shfl_xor(s,off,16);
            l[i]=l[i]*alpha+b*s;m[i]=mn;
            #pragma unroll
            for(int j=0;j<DC;++j)acc[i][j]*=alpha;
            pp[i]=prob4_u8shift_v4(p[0],p[1],p[2],p[3]);
            beta[i]=b*(1.0f/255.0f);
        }
        __syncthreads();
        const size_t vp=(static_cast<size_t>(bh)*nk+tile)*16*D;
        #pragma unroll
        for(int j=tid;j<16*D;j+=256)kvlds[j]=static_cast<uint32_t>(Vpack[vp+j]);
        __syncthreads();

        int32_t pv[R][DC];
        float vs[DC];
        #pragma unroll
        for(int j=0;j<DC;++j) {
            const int c=(j/4)*64+tx*4+(j%4);
            const size_t sc=(static_cast<size_t>(bh)*nk+tile)*D+c;
            const int corr=128*Vsum[sc];
            vs[j]=Vscale[sc];
            #pragma unroll
            for(int i=0;i<R;++i)pv[i][j]=corr;
        }
        #pragma unroll 2
        for(int group=0;group<16;++group) {
            int32_t a[R],b[DC];
            #pragma unroll
            for(int i=0;i<R;++i)a[i]=static_cast<int32_t>(__shfl(pp[i],group,16));
            #pragma unroll
            for(int j=0;j<DC;++j)b[j]=static_cast<int32_t>(kvlds[group*D+(j/4)*64+tx*4+(j%4)]);
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for(int i=0;i<R;++i)
                #pragma unroll
                for(int j=0;j<DC;++j)pv[i][j]=dot4v4(a[i],b[j],pv[i][j]);
            __builtin_amdgcn_sched_barrier(0);
        }
        #pragma unroll
        for(int i=0;i<R;++i)
            #pragma unroll
            for(int j=0;j<DC;++j)acc[i][j]=fmaf(static_cast<float>(pv[i][j])*vs[j],beta[i],acc[i][j]);
        __syncthreads();
    }
    const int b=bh/H,h=bh%H;
    const size_t obh=static_cast<size_t>(b)*o_sb+static_cast<size_t>(h)*o_sh;
    float vm[DC];
    #pragma unroll
    for(int j=0;j<DC;++j)vm[j]=Vmean[static_cast<size_t>(bh)*D+(j/4)*64+tx*4+(j%4)];
    #pragma unroll
    for(int i=0;i<R;++i) {
        const int row=qstart+qo+i;
        if(row<NQ) {
            const float inv=l[i]==0.0f?0.0f:1.0f/l[i];
            #pragma unroll
            for(int j=0;j<DC;j+=4) {
                __half2 h01=__floats2half2_rn(acc[i][j]*inv+vm[j],acc[i][j+1]*inv+vm[j+1]);
                __half2 h23=__floats2half2_rn(acc[i][j+2]*inv+vm[j+2],acc[i][j+3]*inv+vm[j+3]);
                st4_from_h2_pair_v4<DT>(O,obh+static_cast<size_t>(row)*o_ss+(j/4)*64+tx*4,h01,h23);
            }
        }
    }
}

static bool stride_aligned_v4(int dtype,size_t sb,size_t sh,size_t ss) {
    const size_t multiple=dtype==0?4u:8u;
    return sb%multiple==0&&sh%multiple==0&&ss%multiple==0;
}

template<int D,int DT>
static int launch_sage2_v4_typed(
    const void* Q,size_t q_sb,size_t q_sh,size_t q_ss,
    const __half* K,const __half* V,int8_t* Qq,int8_t* Kq,
    float* Qs,float* Ks,float* Kmean,
    int32_t* Vpack,float* Vscale,int32_t* Vsum,float* Vmean,
    void* O,size_t o_sb,size_t o_sh,size_t o_ss,
    int BH,int H,int NQ,int NK,int causal,int center_k,float scale,hipStream_t stream) {
    const int nq=(NQ+63)/64,nk=(NK+63)/64;
    hipLaunchKernelGGL((rdna2_kvmean_v4<D>),dim3(D/32,BH),dim3(256),0,stream,K,V,Kmean,Vmean,NK,center_k);
    hipError_t e=hipGetLastError();if(e!=hipSuccess)return static_cast<int>(e);
    hipLaunchKernelGGL((rdna2_quant_q_strided_v4<D,DT>),dim3(nq,BH),dim3(256),0,stream,Q,q_sb,q_sh,q_ss,H,Qq,Qs,NQ,nq,scale*1.4426950408889634f);
    e=hipGetLastError();if(e!=hipSuccess)return static_cast<int>(e);
    if(center_k)
        hipLaunchKernelGGL((rdna2_quant_v4<D,true>),dim3(nk,BH),dim3(256),0,stream,K,Kmean,Kq,Ks,NK,nk,1.0f);
    else
        hipLaunchKernelGGL((rdna2_quant_v4<D,false>),dim3(nk,BH),dim3(256),0,stream,K,nullptr,Kq,Ks,NK,nk,1.0f);
    e=hipGetLastError();if(e!=hipSuccess)return static_cast<int>(e);
    hipLaunchKernelGGL((rdna2_quant_v_channel_v4<D>),dim3(nk*(D/32),BH),dim3(256),0,stream,V,Vmean,Vpack,Vscale,Vsum,NK,nk);
    e=hipGetLastError();if(e!=hipSuccess)return static_cast<int>(e);
    // D64 uses four rows/lane to reduce simultaneous QK/PV/output live state.
    // D128 retains the BM128 mapping measured to win on Qwen and MOSS.
    constexpr int BM=D==64?64:128;
    const dim3 grid((NQ+BM-1)/BM,BH);
    if(causal)
        hipLaunchKernelGGL((rdna2_sage2_v4_fwd<D,true,BM,DT>),grid,dim3(256),0,stream,Q,q_sb,q_sh,q_ss,K,Qq,Kq,Qs,Ks,Vpack,Vscale,Vsum,Vmean,O,o_sb,o_sh,o_ss,H,NQ,NK);
    else
        hipLaunchKernelGGL((rdna2_sage2_v4_fwd<D,false,BM,DT>),grid,dim3(256),0,stream,Q,q_sb,q_sh,q_ss,K,Qq,Kq,Qs,Ks,Vpack,Vscale,Vsum,Vmean,O,o_sb,o_sh,o_ss,H,NQ,NK);
    return static_cast<int>(hipGetLastError());
}

// Scratch belongs to the caller and current stream; this library stores no
// process-global pointers, allocates no device memory, and never synchronizes.
extern "C" int rdna2_sage2_v4_strided_launch(
    const void* Q,size_t q_sb,size_t q_sh,size_t q_ss,
    const __half* K_hnd,const __half* V_hnd,
    int8_t* Qq,int8_t* Kq,float* Qs,float* Ks,float* Kmean,
    int32_t* Vpack,float* Vscale,int32_t* Vsum,float* Vmean,
    void* O,size_t o_sb,size_t o_sh,size_t o_ss,
    int B,int H,int NQ,int NK,int D,int io_dtype,int causal,int center_k,float sm_scale,
    hipStream_t stream) {
    if(B<=0||H<=0||B>65535/H||NQ<=0||NK<=0||NQ>16777215||NK>16777215||
       (D!=64&&D!=128)||io_dtype<0||io_dtype>2||(causal!=0&&causal!=1)||
       (center_k!=0&&center_k!=1)||!isfinite(sm_scale)||fabsf(sm_scale)>0x1p+85f) return -1;
    if(!Q||!K_hnd||!V_hnd||!Qq||!Kq||!Qs||!Ks||!Kmean||!Vpack||!Vscale||!Vsum||!Vmean||!O)return -1;
    const uintptr_t alignment=reinterpret_cast<uintptr_t>(Q)|reinterpret_cast<uintptr_t>(K_hnd)|
        reinterpret_cast<uintptr_t>(V_hnd)|reinterpret_cast<uintptr_t>(Qq)|reinterpret_cast<uintptr_t>(Kq)|
        reinterpret_cast<uintptr_t>(Qs)|reinterpret_cast<uintptr_t>(Ks)|reinterpret_cast<uintptr_t>(Kmean)|
        reinterpret_cast<uintptr_t>(Vpack)|reinterpret_cast<uintptr_t>(Vscale)|reinterpret_cast<uintptr_t>(Vsum)|
        reinterpret_cast<uintptr_t>(Vmean)|reinterpret_cast<uintptr_t>(O);
    if((alignment&15)!=0||!stride_aligned_v4(io_dtype,q_sb,q_sh,q_ss)||
       !stride_aligned_v4(io_dtype,o_sb,o_sh,o_ss))return -1;
    const int BH=B*H;
    #define LAUNCH_V4(DD,DT) launch_sage2_v4_typed<DD,DT>(Q,q_sb,q_sh,q_ss,K_hnd,V_hnd,Qq,Kq,Qs,Ks,Kmean,Vpack,Vscale,Vsum,Vmean,O,o_sb,o_sh,o_ss,BH,H,NQ,NK,causal,center_k,sm_scale,stream)
    if(D==128) {
        if(io_dtype==0)return LAUNCH_V4(128,0);
        if(io_dtype==1)return LAUNCH_V4(128,1);
        return LAUNCH_V4(128,2);
    }
    if(io_dtype==0)return LAUNCH_V4(64,0);
    if(io_dtype==1)return LAUNCH_V4(64,1);
    return LAUNCH_V4(64,2);
    #undef LAUNCH_V4
}
