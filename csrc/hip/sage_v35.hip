// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// Sage v3.5: D128 BM128/BN128, INT8 QK and FP16 PV, Wave32.
// Derived exclusively from this repository's MIT v3 quantization and v02
// Flash arithmetic. Per-64-token quantizer semantics remain unchanged.
// Persistent Q occupies 16 KiB; lifetime-aliased K/V occupies 32 KiB.
// All 16-lane PV broadcasts are compile-time DPP row_share controls.
// Draft candidate: resource and accuracy gates must run before dispatch adoption.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

namespace {
typedef __fp16 h2v35 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float dot2v35(h2v35 a, h2v35 b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_fdot2(a, b, c, false);
#else
    return c;
#endif
}
__device__ __forceinline__ int32_t dot4v35(int32_t a, int32_t b, int32_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    return c;
#endif
}
__device__ __forceinline__ uint32_t ph2v35(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return __builtin_bit_cast(uint32_t, h);
}
__device__ __forceinline__ h2v35 uh2v35(uint32_t p) {
    return __builtin_bit_cast(h2v35, p);
}
__device__ __forceinline__ uint32_t ld2v35(const __half* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ float bf16_bits_to_f32_v35(uint16_t b) {
    if ((b & 0x7fffu) > 0x7f80u) return __uint_as_float(0x7fc00000u);
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}
__device__ __forceinline__ uint16_t f32_to_bf16_rne_v35(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16);
}

// DTYPE codes: 0 = float32, 1 = float16, 2 = bfloat16.
// Exact RNE conversion matching PyTorch .to(torch.float16) / .to(out_dtype) bit-for-bit (0 ULP).
template<int DTYPE>
__device__ __forceinline__ uint32_t ld2_as_h2_v35(const void* base, size_t elem_offset) {
    if constexpr (DTYPE == 0) {
        float2 f = *reinterpret_cast<const float2*>(static_cast<const float*>(base) + elem_offset);
        return ph2v35(f.x, f.y);
    } else if constexpr (DTYPE == 1) {
        return *reinterpret_cast<const uint32_t*>(static_cast<const __half*>(base) + elem_offset);
    } else {
        uint32_t raw = *reinterpret_cast<const uint32_t*>(static_cast<const uint16_t*>(base) + elem_offset);
        float f0 = bf16_bits_to_f32_v35(static_cast<uint16_t>(raw & 0xffffu));
        float f1 = bf16_bits_to_f32_v35(static_cast<uint16_t>(raw >> 16));
        return ph2v35(f0, f1);
    }
}

template<int DTYPE>
__device__ __forceinline__ uint2 ld4_as_h4_v35(const void* base, size_t elem_offset) {
    if constexpr (DTYPE == 0) {
        float4 f = *reinterpret_cast<const float4*>(static_cast<const float*>(base) + elem_offset);
        return make_uint2(ph2v35(f.x, f.y), ph2v35(f.z, f.w));
    } else if constexpr (DTYPE == 1) {
        return *reinterpret_cast<const uint2*>(static_cast<const __half*>(base) + elem_offset);
    } else {
        uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(base) + elem_offset);
        float f0 = bf16_bits_to_f32_v35(static_cast<uint16_t>(raw.x & 0xffffu));
        float f1 = bf16_bits_to_f32_v35(static_cast<uint16_t>(raw.x >> 16));
        float f2 = bf16_bits_to_f32_v35(static_cast<uint16_t>(raw.y & 0xffffu));
        float f3 = bf16_bits_to_f32_v35(static_cast<uint16_t>(raw.y >> 16));
        return make_uint2(ph2v35(f0, f1), ph2v35(f2, f3));
    }
}

template<int DTYPE>
__device__ __forceinline__ float ld1_via_f16_v35(const void* base, size_t elem_offset) {
    if constexpr (DTYPE == 0) {
        float f = *(static_cast<const float*>(base) + elem_offset);
        return __half2float(__float2half_rn(f));
    } else if constexpr (DTYPE == 1) {
        return __half2float(*(static_cast<const __half*>(base) + elem_offset));
    } else {
        uint16_t raw = *(static_cast<const uint16_t*>(base) + elem_offset);
        return __half2float(__float2half_rn(bf16_bits_to_f32_v35(raw)));
    }
}

template<int OUT_DTYPE>
__device__ __forceinline__ void st4_from_h2_pair_v35(void* base, size_t elem_offset, __half2 h01, __half2 h23) {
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
        uint32_t b01 = static_cast<uint32_t>(f32_to_bf16_rne_v35(f01.x)) |
                       (static_cast<uint32_t>(f32_to_bf16_rne_v35(f01.y)) << 16);
        uint32_t b23 = static_cast<uint32_t>(f32_to_bf16_rne_v35(f23.x)) |
                       (static_cast<uint32_t>(f32_to_bf16_rne_v35(f23.y)) << 16);
        *reinterpret_cast<uint2*>(static_cast<uint16_t*>(base) + elem_offset) = make_uint2(b01, b23);
    }
}

// Four independent sums hide load latency. Eight waves cooperate on 32
// channels; blocks over channels provide enough parallelism even for BH=16.
template<int D>
__launch_bounds__(256)
__global__ void rdna2_kmean_v35(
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
__global__ void rdna2_quant_v35(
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
// Preserves exact intermediate FP16 RNE rounding so Qq & Qs are 0-ULP identical to v35.
template<int D, int Q_DTYPE>
__launch_bounds__(256)
__global__ void rdna2_quant_q_strided_v35(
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
            uint2 h4 = ld4_as_h4_v35<Q_DTYPE>(Q, src_row_off + g * 4);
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


template<int CTRL>
__device__ __forceinline__ uint32_t dpp35(uint32_t x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_mov_dpp(x, CTRL, 0xf, 0xf, false);
#else
    return x;
#endif
}
__device__ __forceinline__ float exp35(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    float y;
    asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
    return y;
#else
    return exp2f(x);
#endif
}
__device__ __forceinline__ int qk35(int feat, int tok) {
    return feat * 128 + (tok ^ ((feat / 8) * 8));
}
__device__ __forceinline__ int v35off(int pair, int col) {
    return pair * 128 + (col ^ ((pair & 3) * 8));
}
__device__ __forceinline__ float max16_35(float x) {
    x = fmaxf(x, __uint_as_float(dpp35<360>(__float_as_uint(x))));
    x = fmaxf(x, __uint_as_float(dpp35<356>(__float_as_uint(x))));
    x = fmaxf(x, __uint_as_float(dpp35<354>(__float_as_uint(x))));
    x = fmaxf(x, __uint_as_float(dpp35<353>(__float_as_uint(x))));
    return x;
}
__device__ __forceinline__ float sum16_35(float x) {
    x += __uint_as_float(dpp35<360>(__float_as_uint(x)));
    x += __uint_as_float(dpp35<356>(__float_as_uint(x)));
    x += __uint_as_float(dpp35<354>(__float_as_uint(x)));
    x += __uint_as_float(dpp35<353>(__float_as_uint(x)));
    return x;
}
template<int SHARE>
__device__ __forceinline__ void pv35(
    const uint32_t* kv, const uint32_t (&pp)[4][8], float (&acc)[8][8], int tx) {
    // One DPP move is reused by eight plain 4-byte dot2 instructions.
    // Do not replace this with 64 separately fused 8-byte DPP-dot instructions.
    #pragma unroll
    for(int h=0; h<4; ++h) {
        uint32_t p[8];
        #pragma unroll
        for(int i=0; i<8; ++i) p[i]=dpp35<336+SHARE>(pp[h][i]);
        const int pair=SHARE*4+h;
        const uint4 v0=*reinterpret_cast<const uint4*>(kv+v35off(pair,tx*4));
        const uint4 v1=*reinterpret_cast<const uint4*>(kv+v35off(pair,64+tx*4));
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for(int i=0; i<8; ++i) {
            const h2v35 pr=uh2v35(p[i]);
            acc[i][0]=dot2v35(pr,uh2v35(v0.x),acc[i][0]);
            acc[i][1]=dot2v35(pr,uh2v35(v0.y),acc[i][1]);
            acc[i][2]=dot2v35(pr,uh2v35(v0.z),acc[i][2]);
            acc[i][3]=dot2v35(pr,uh2v35(v0.w),acc[i][3]);
            acc[i][4]=dot2v35(pr,uh2v35(v1.x),acc[i][4]);
            acc[i][5]=dot2v35(pr,uh2v35(v1.y),acc[i][5]);
            acc[i][6]=dot2v35(pr,uh2v35(v1.z),acc[i][6]);
            acc[i][7]=dot2v35(pr,uh2v35(v1.w),acc[i][7]);
        }
        __builtin_amdgcn_sched_barrier(0);
    }
}

template<int DT, bool CAUSAL>
__attribute__((amdgpu_waves_per_eu(4,4)))
__launch_bounds__(256)
__global__ void sage35_kernel(
    const void* __restrict__ Q, size_t qsb, size_t qsh, size_t qss,
    const __half* __restrict__ K, const __half* __restrict__ V,
    const int8_t* __restrict__ Qq, const int8_t* __restrict__ Kq,
    const float* __restrict__ Qs, const float* __restrict__ Ks,
    void* __restrict__ O, size_t osb, size_t osh, size_t oss,
    int H, int NQ, int NK) {
    __shared__ uint32_t qlds[32*128];
    __shared__ uint32_t kvlds[64*128];
    const int bh=CAUSAL?blockIdx.x:blockIdx.y;
    const int qtile=CAUSAL?(static_cast<int>(gridDim.y)-1-static_cast<int>(blockIdx.y)):blockIdx.x;
    const int qstart=qtile*128;
    const int tid=threadIdx.x, tx=tid&15, ty=tid>>4, qo=ty*8, ko=tx*8;
    const int b=bh/H, head=bh%H;
    const size_t qbase=static_cast<size_t>(bh)*NQ*128;
    const size_t kbase=static_cast<size_t>(bh)*NK*128;
    const size_t qorig=static_cast<size_t>(b)*qsb+static_cast<size_t>(head)*qsh;
    const size_t obase=static_cast<size_t>(b)*osb+static_cast<size_t>(head)*osh;
    const int nqs=(NQ+63)/64, nks=(NK+63)/64;
    {
        const int f0=(tid&3)*8;
        #pragma unroll
        for(int pass=0;pass<2;++pass) {
            const int r=pass*64+(tid>>2);
            #pragma unroll
            for(int j=0;j<8;j+=4) {
                const uint4 x=qstart+r<NQ?
                    *reinterpret_cast<const uint4*>(Qq+qbase+static_cast<size_t>(qstart+r)*128+(f0+j)*4):
                    make_uint4(0,0,0,0);
                qlds[qk35(f0+j+0,r)]=x.x;
                qlds[qk35(f0+j+1,r)]=x.y;
                qlds[qk35(f0+j+2,r)]=x.z;
                qlds[qk35(f0+j+3,r)]=x.w;
            }
        }
    }
    float qs=Qs[static_cast<size_t>(bh)*nqs+min((qstart+qo)/64,nqs-1)];
    unsigned badq=0;
    if(qs<0) {
        qs=-qs;
        #pragma unroll
        for(int i=0;i<8;++i) if(qstart+qo+i<NQ) {
            bool bad=false;
            #pragma nounroll
            for(int d=0;d<128;++d)
                bad|=!isfinite(ld1_via_f16_v35<DT>(Q,qorig+static_cast<size_t>(qstart+qo+i)*qss+d));
            if(bad) badq|=1u<<i;
        }
    }
    float m[8],den[8],acc[8][8];
    #pragma unroll
    for(int i=0;i<8;++i) {
        m[i]=-INFINITY; den[i]=0;
        #pragma unroll
        for(int j=0;j<8;++j) acc[i][j]=0;
    }
    __syncthreads();
    const int nt=CAUSAL?(min(NK,qstart+128)+127)/128:(NK+127)/128;
    #pragma nounroll
    for(int tile=0;tile<nt;++tile) {
        const int ks0=tile*128;
        {
            const int f0=(tid&3)*8;
            #pragma unroll
            for(int pass=0;pass<2;++pass) {
                const int r=pass*64+(tid>>2);
                #pragma unroll
                for(int j=0;j<8;j+=4) {
                    const uint4 x=ks0+r<NK?
                        *reinterpret_cast<const uint4*>(Kq+kbase+static_cast<size_t>(ks0+r)*128+(f0+j)*4):
                        make_uint4(0,0,0,0);
                    kvlds[qk35(f0+j+0,r)]=x.x;
                    kvlds[qk35(f0+j+1,r)]=x.y;
                    kvlds[qk35(f0+j+2,r)]=x.z;
                    kvlds[qk35(f0+j+3,r)]=x.w;
                }
            }
        }
        __syncthreads();
        // Each lane owns eight adjacent keys entirely inside one quant block.
        float ks=Ks[static_cast<size_t>(bh)*nks+min((ks0+ko)/64,nks-1)];
        unsigned badk=0;
        if(ks<0) {
            ks=-ks;
            #pragma unroll
            for(int j=0;j<8;++j) if(ks0+ko+j<NK) {
                bool bad=false;
                #pragma nounroll
                for(int d=0;d<128;++d)
                    bad|=!isfinite(__half2float(K[kbase+static_cast<size_t>(ks0+ko+j)*128+d]));
                if(bad) badk|=1u<<j;
            }
        }
        int32_t scores[8][8]={};
        #pragma nounroll
        for(int d=0;d<32;++d) {
            const uint4 a0=*reinterpret_cast<const uint4*>(qlds+qk35(d,qo));
            const uint4 a1=*reinterpret_cast<const uint4*>(qlds+qk35(d,qo+4));
            const uint4 b0=*reinterpret_cast<const uint4*>(kvlds+qk35(d,ko));
            const uint4 b1=*reinterpret_cast<const uint4*>(kvlds+qk35(d,ko+4));
            const int32_t av[8]={static_cast<int32_t>(a0.x),static_cast<int32_t>(a0.y),
                static_cast<int32_t>(a0.z),static_cast<int32_t>(a0.w),
                static_cast<int32_t>(a1.x),static_cast<int32_t>(a1.y),
                static_cast<int32_t>(a1.z),static_cast<int32_t>(a1.w)};
            const int32_t bv[8]={static_cast<int32_t>(b0.x),static_cast<int32_t>(b0.y),
                static_cast<int32_t>(b0.z),static_cast<int32_t>(b0.w),
                static_cast<int32_t>(b1.x),static_cast<int32_t>(b1.y),
                static_cast<int32_t>(b1.z),static_cast<int32_t>(b1.w)};
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for(int i=0;i<8;++i)
                #pragma unroll
                for(int j=0;j<8;++j) scores[i][j]=dot4v35(av[i],bv[j],scores[i][j]);
            __builtin_amdgcn_sched_barrier(0);
        }
        uint32_t pp[4][8];
        const float qks=qs*ks;
        #pragma unroll
        for(int i=0;i<8;++i) {
            float p[8];
            #pragma unroll
            for(int j=0;j<8;++j) {
                const int key=ks0+ko+j, row=qstart+qo+i;
                const bool valid=key<NK && (!CAUSAL||key<=row);
                const bool bad=((badq>>i)&1u)||((badk>>j)&1u);
                p[j]=valid?(bad?NAN:static_cast<float>(scores[i][j])*qks):-INFINITY;
            }
            const float local=fmaxf(fmaxf(fmaxf(p[0],p[1]),fmaxf(p[2],p[3])),
                                   fmaxf(fmaxf(p[4],p[5]),fmaxf(p[6],p[7])));
            const float mn=fmaxf(m[i],max16_35(local));
            const float alpha=(m[i]==-INFINITY&&mn==-INFINITY)?1.0f:exp35(m[i]-mn);
            #pragma unroll
            for(int j=0;j<8;++j) p[j]=p[j]==-INFINITY?0.0f:exp35(p[j]-mn);
            const float total=sum16_35(((p[0]+p[1])+(p[2]+p[3]))+((p[4]+p[5])+(p[6]+p[7])));
            den[i]=den[i]*alpha+total; m[i]=mn;
            #pragma unroll
            for(int j=0;j<8;++j) acc[i][j]*=alpha;
            #pragma unroll
            for(int h=0;h<4;++h) pp[h][i]=ph2v35(p[h*2],p[h*2+1]);
        }
        __syncthreads();
        {
            const int vc=(tid&15)*8, rp0=tid>>4;
            #pragma unroll
            for(int pass=0;pass<4;++pass) {
                const int rp=pass*16+rp0,r0=ks0+rp*2,r1=r0+1;
                const uint4 va=r0<NK?*reinterpret_cast<const uint4*>(V+kbase+static_cast<size_t>(r0)*128+vc):make_uint4(0,0,0,0);
                const uint4 vb=r1<NK?*reinterpret_cast<const uint4*>(V+kbase+static_cast<size_t>(r1)*128+vc):make_uint4(0,0,0,0);
                uint4 lo,hi;
                lo.x=(va.x&0xffffu)|((vb.x&0xffffu)<<16);
                lo.y=(va.x>>16)|(vb.x&0xffff0000u);
                lo.z=(va.y&0xffffu)|((vb.y&0xffffu)<<16);
                lo.w=(va.y>>16)|(vb.y&0xffff0000u);
                hi.x=(va.z&0xffffu)|((vb.z&0xffffu)<<16);
                hi.y=(va.z>>16)|(vb.z&0xffff0000u);
                hi.z=(va.w&0xffffu)|((vb.w&0xffffu)<<16);
                hi.w=(va.w>>16)|(vb.w&0xffff0000u);
                *reinterpret_cast<uint4*>(kvlds+v35off(rp,vc))=lo;
                *reinterpret_cast<uint4*>(kvlds+v35off(rp,vc+4))=hi;
            }
        }
        __syncthreads();
        pv35<0>(kvlds,pp,acc,tx);
        pv35<1>(kvlds,pp,acc,tx);
        pv35<2>(kvlds,pp,acc,tx);
        pv35<3>(kvlds,pp,acc,tx);
        pv35<4>(kvlds,pp,acc,tx);
        pv35<5>(kvlds,pp,acc,tx);
        pv35<6>(kvlds,pp,acc,tx);
        pv35<7>(kvlds,pp,acc,tx);
        pv35<8>(kvlds,pp,acc,tx);
        pv35<9>(kvlds,pp,acc,tx);
        pv35<10>(kvlds,pp,acc,tx);
        pv35<11>(kvlds,pp,acc,tx);
        pv35<12>(kvlds,pp,acc,tx);
        pv35<13>(kvlds,pp,acc,tx);
        pv35<14>(kvlds,pp,acc,tx);
        pv35<15>(kvlds,pp,acc,tx);

        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<8;++i) {
        const int row=qstart+qo+i;
        if(row<NQ) {
            const float inv=den[i]==0?0:1.0f/den[i];
            #pragma unroll
            for(int g=0;g<2;++g) {
                const int j=g*4;
                const __half2 a=__floats2half2_rn(acc[i][j]*inv,acc[i][j+1]*inv);
                const __half2 b2=__floats2half2_rn(acc[i][j+2]*inv,acc[i][j+3]*inv);
                st4_from_h2_pair_v35<DT>(O,obase+static_cast<size_t>(row)*oss+g*64+tx*4,a,b2);
            }
        }
    }
}
template<int DT>
static int launch35(
    const void* Q,size_t qsb,size_t qsh,size_t qss,const __half* K,const __half* V,
    int8_t* Qq,int8_t* Kq,float* Qs,float* Ks,float* Kmean,
    void* O,size_t osb,size_t osh,size_t oss,
    int B,int H,int NQ,int NK,int causal,float scale,hipStream_t stream) {
    const int BH=B*H,nq=(NQ+63)/64,nk=(NK+63)/64;
    hipLaunchKernelGGL((rdna2_kmean_v35<128>),dim3(4,BH),dim3(256),0,stream,K,Kmean,NK);
    hipError_t e=hipGetLastError();if(e!=hipSuccess)return static_cast<int>(e);
    hipLaunchKernelGGL((rdna2_quant_q_strided_v35<128,DT>),dim3(nq,BH),dim3(256),0,stream,
        Q,qsb,qsh,qss,H,Qq,Qs,NQ,nq,scale*1.4426950408889634f);
    e=hipGetLastError();if(e!=hipSuccess)return static_cast<int>(e);
    hipLaunchKernelGGL((rdna2_quant_v35<128,true>),dim3(nk,BH),dim3(256),0,stream,
        K,Kmean,Kq,Ks,NK,nk,1.0f);
    e=hipGetLastError();if(e!=hipSuccess)return static_cast<int>(e);
    if(causal) {
        hipLaunchKernelGGL((sage35_kernel<DT,true>),dim3(BH,(NQ+127)/128),dim3(256),0,stream,
            Q,qsb,qsh,qss,K,V,Qq,Kq,Qs,Ks,O,osb,osh,oss,H,NQ,NK);
    } else {
        hipLaunchKernelGGL((sage35_kernel<DT,false>),dim3((NQ+127)/128,BH),dim3(256),0,stream,
            Q,qsb,qsh,qss,K,V,Qq,Kq,Qs,Ks,O,osb,osh,oss,H,NQ,NK);
    }
    return static_cast<int>(hipGetLastError());
}
} // namespace

// Same scratch contract as Sage v3. D128 only; callers retain D64 legacy dispatch.
extern "C" int rdna2_sage_v35_strided_launch(
    const void* Q,size_t qsb,size_t qsh,size_t qss,const __half* K,const __half* V,
    int8_t* Qq,int8_t* Kq,float* Qs,float* Ks,float* Kmean,
    void* O,size_t osb,size_t osh,size_t oss,
    int B,int H,int NQ,int NK,int D,int io_dtype,int causal,float scale,hipStream_t stream) {
    if(B<=0||H<=0||B>65535/H||NQ<=0||NK<=0||NQ>16777215||NK>16777215||
       D!=128||io_dtype<0||io_dtype>2||(causal!=0&&causal!=1)||!isfinite(scale)||fabsf(scale)>1.0e25f)
        return -1;
    if(!Q||!K||!V||!Qq||!Kq||!Qs||!Ks||!Kmean||!O)return -1;
    const uintptr_t align=reinterpret_cast<uintptr_t>(Q)|reinterpret_cast<uintptr_t>(K)|
        reinterpret_cast<uintptr_t>(V)|reinterpret_cast<uintptr_t>(Qq)|reinterpret_cast<uintptr_t>(Kq)|
        reinterpret_cast<uintptr_t>(Qs)|reinterpret_cast<uintptr_t>(Ks)|reinterpret_cast<uintptr_t>(Kmean)|
        reinterpret_cast<uintptr_t>(O);
    const size_t mult=io_dtype==0?4u:8u;
    if((align&15)!=0||qsb%mult||qsh%mult||qss%mult||osb%mult||osh%mult||oss%mult)return -1;
    #define GO35(DT) launch35<DT>(Q,qsb,qsh,qss,K,V,Qq,Kq,Qs,Ks,Kmean,O,osb,osh,oss,B,H,NQ,NK,causal,scale,stream)
    if(io_dtype==0)return GO35(0);
    if(io_dtype==1)return GO35(1);
    return GO35(2);
    #undef GO35
}
