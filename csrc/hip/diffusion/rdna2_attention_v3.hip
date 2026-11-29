// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <limits.h>
#include <math.h>
#include <type_traits>

// gfx1030 Wave32 attention v3, contiguous [B,H,S,D] + zero-copy strided BSHD/BHSD, D=64/128.
// BM=128 for D64/D128; BN=64. Probabilities stay in registers
// and use half-wave shuffles, eliminating P LDS and dimension-split PV passes.
// D128 Flash: persistent Q 32 KiB + aliased K/V 16 KiB = 48 KiB.
// D128 Sage:  persistent Q 16 KiB + aliased K/V 16 KiB = 32 KiB.
// D64 Flash/Sage with BM128 use 24/16 KiB, preserving v2 K/V reuse.
// Accumulators and online-softmax state are FP32; PV operands are FP16.
// No atomics, no score matrix, no inter-workgroup reduction of outputs.

typedef __fp16 h2v3 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float dot2v3(h2v3 a, h2v3 b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_fdot2(a, b, c, false);
#else
    return c;
#endif
}
__device__ __forceinline__ int32_t dot4v3(int32_t a, int32_t b, int32_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    return c;
#endif
}
__device__ __forceinline__ uint32_t ph2v3(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return __builtin_bit_cast(uint32_t, h);
}
__device__ __forceinline__ h2v3 uh2v3(uint32_t p) {
    return __builtin_bit_cast(h2v3, p);
}
__device__ __forceinline__ uint32_t ld2v3(const __half* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ float bf16_bits_to_f32_v3(uint16_t b) {
    if ((b & 0x7fffu) > 0x7f80u) return __uint_as_float(0x7fc00000u);
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}
__device__ __forceinline__ uint16_t f32_to_bf16_rne_v3(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16);
}

// DTYPE codes: 0 = float32, 1 = float16, 2 = bfloat16.
// Exact RNE conversion matching PyTorch .to(torch.float16) / .to(out_dtype) bit-for-bit (0 ULP).
template<int DTYPE>
__device__ __forceinline__ uint32_t ld2_as_h2_v3(const void* base, size_t elem_offset) {
    if constexpr (DTYPE == 0) {
        float2 f = *reinterpret_cast<const float2*>(static_cast<const float*>(base) + elem_offset);
        return ph2v3(f.x, f.y);
    } else if constexpr (DTYPE == 1) {
        return *reinterpret_cast<const uint32_t*>(static_cast<const __half*>(base) + elem_offset);
    } else {
        uint32_t raw = *reinterpret_cast<const uint32_t*>(static_cast<const uint16_t*>(base) + elem_offset);
        float f0 = bf16_bits_to_f32_v3(static_cast<uint16_t>(raw & 0xffffu));
        float f1 = bf16_bits_to_f32_v3(static_cast<uint16_t>(raw >> 16));
        return ph2v3(f0, f1);
    }
}

template<int DTYPE>
__device__ __forceinline__ uint2 ld4_as_h4_v3(const void* base, size_t elem_offset) {
    if constexpr (DTYPE == 0) {
        float4 f = *reinterpret_cast<const float4*>(static_cast<const float*>(base) + elem_offset);
        return make_uint2(ph2v3(f.x, f.y), ph2v3(f.z, f.w));
    } else if constexpr (DTYPE == 1) {
        return *reinterpret_cast<const uint2*>(static_cast<const __half*>(base) + elem_offset);
    } else {
        uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(base) + elem_offset);
        float f0 = bf16_bits_to_f32_v3(static_cast<uint16_t>(raw.x & 0xffffu));
        float f1 = bf16_bits_to_f32_v3(static_cast<uint16_t>(raw.x >> 16));
        float f2 = bf16_bits_to_f32_v3(static_cast<uint16_t>(raw.y & 0xffffu));
        float f3 = bf16_bits_to_f32_v3(static_cast<uint16_t>(raw.y >> 16));
        return make_uint2(ph2v3(f0, f1), ph2v3(f2, f3));
    }
}

template<int DTYPE>
__device__ __forceinline__ float ld1_via_f16_v3(const void* base, size_t elem_offset) {
    if constexpr (DTYPE == 0) {
        float f = *(static_cast<const float*>(base) + elem_offset);
        return __half2float(__float2half_rn(f));
    } else if constexpr (DTYPE == 1) {
        return __half2float(*(static_cast<const __half*>(base) + elem_offset));
    } else {
        uint16_t raw = *(static_cast<const uint16_t*>(base) + elem_offset);
        return __half2float(__float2half_rn(bf16_bits_to_f32_v3(raw)));
    }
}

template<int OUT_DTYPE>
__device__ __forceinline__ void st4_from_h2_pair_v3(void* base, size_t elem_offset, __half2 h01, __half2 h23) {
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
        uint32_t b01 = static_cast<uint32_t>(f32_to_bf16_rne_v3(f01.x)) |
                       (static_cast<uint32_t>(f32_to_bf16_rne_v3(f01.y)) << 16);
        uint32_t b23 = static_cast<uint32_t>(f32_to_bf16_rne_v3(f23.x)) |
                       (static_cast<uint32_t>(f32_to_bf16_rne_v3(f23.y)) << 16);
        *reinterpret_cast<uint2*>(static_cast<uint16_t*>(base) + elem_offset) = make_uint2(b01, b23);
    }
}

// Coalesced single-launch K+V pack from strided BSHD/BHSD (+ optional prefix_k/prefix_v)
// into contiguous [B*H, N_pref + N_cur, D] FP16 scratch.
// D=128: 32 lanes per head-row (512B FP32 read -> 256B FP16 write), 8 adjacent heads per WG (4 KiB BSHD tile).
// D=64:  16 lanes per head-row (256B FP32 read -> 128B FP16 write), 16 adjacent heads per WG (4 KiB BSHD tile).
template<int D, int PREF_DTYPE, int CUR_DTYPE>
__launch_bounds__(256)
__global__ void rdna2_pack_kv_strided_f16_v3(
    const void* __restrict__ pref_k, const void* __restrict__ pref_v,
    size_t pk_sb, size_t pk_sh, size_t pk_ss,
    size_t pv_sb, size_t pv_sh, size_t pv_ss,
    const void* __restrict__ cur_k, const void* __restrict__ cur_v,
    size_t ck_sb, size_t ck_sh, size_t ck_ss,
    size_t cv_sb, size_t cv_sh, size_t cv_ss,
    __half* __restrict__ dst_k, __half* __restrict__ dst_v,
    int H, int N_pref, int NK
) {
    constexpr int LANES_PER_ROW = D / 4;          // 32 for D=128, 16 for D=64
    constexpr int HEADS_PER_WG  = 256 / LANES_PER_ROW; // 8 for D=128, 16 for D=64
    const int s = blockIdx.x;
    if (s >= NK) return;
    const int tid = threadIdx.x;
    const int h = blockIdx.y * HEADS_PER_WG + (tid / LANES_PER_ROW);
    if (h >= H) return;
    const int col = (tid % LANES_PER_ROW) * 4;
    const int b = blockIdx.z >> 1;
    const bool is_v = (blockIdx.z & 1) != 0;

    uint2 packed;
    if (s < N_pref) {
        const void* src = is_v ? pref_v : pref_k;
        const size_t sb = is_v ? pv_sb : pk_sb;
        const size_t sh = is_v ? pv_sh : pk_sh;
        const size_t ss = is_v ? pv_ss : pk_ss;
        const size_t off = static_cast<size_t>(b) * sb + static_cast<size_t>(h) * sh +
                           static_cast<size_t>(s) * ss + col;
        packed = ld4_as_h4_v3<PREF_DTYPE>(src, off);
    } else {
        const int sc = s - N_pref;
        const void* src = is_v ? cur_v : cur_k;
        const size_t sb = is_v ? cv_sb : ck_sb;
        const size_t sh = is_v ? cv_sh : ck_sh;
        const size_t ss = is_v ? cv_ss : ck_ss;
        const size_t off = static_cast<size_t>(b) * sb + static_cast<size_t>(h) * sh +
                           static_cast<size_t>(sc) * ss + col;
        packed = ld4_as_h4_v3<CUR_DTYPE>(src, off);
    }

    __half* dst = is_v ? dst_v : dst_k;
    const size_t bh = static_cast<size_t>(b) * H + h;
    const size_t dst_off = (bh * NK + s) * D + col;
    *reinterpret_cast<uint2*>(dst + dst_off) = packed;
}

// Four independent sums hide load latency. Eight waves cooperate on 32
// channels; blocks over channels provide enough parallelism even for BH=16.
template<int D>
__launch_bounds__(256)
__global__ void rdna2_kmean_v3(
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
__global__ void rdna2_quant_v3(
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
// Preserves exact intermediate FP16 RNE rounding so Qq & Qs are 0-ULP identical to v3.
template<int D, int Q_DTYPE>
__launch_bounds__(256)
__global__ void rdna2_quant_q_strided_v3(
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
            uint2 h4 = ld4_as_h4_v3<Q_DTYPE>(Q, src_row_off + g * 4);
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
// without padding. D128 BM128 Sage stays at the 32-KiB LDS boundary.
template<int PACKED_D, int TOKENS=64>
__device__ __forceinline__ int qkoffv3(int feat, int token) {
    constexpr int PER=PACKED_D/4;
    return feat*TOKENS + (token ^ ((feat/PER)*8));
}

template<int D, bool SAGE, bool CAUSAL, int BM>
__attribute__((amdgpu_waves_per_eu(4,8)))
__launch_bounds__(256)
__global__ void rdna2_attention_v3(
    const __half* __restrict__ Q, const __half* __restrict__ K,
    const __half* __restrict__ V, const int8_t* __restrict__ Qq,
    const int8_t* __restrict__ Kq, const float* __restrict__ Qs,
    const float* __restrict__ Ks, __half* __restrict__ O,
    float* __restrict__ LSE, int NQ, int NK, float scale_log2e) {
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
                    else u=ld2v3(Q+qb+static_cast<size_t>(qstart+row)*D+(f0+j)*2);
                }
                qlds[qkoffv3<F,BM>(f0+j,row)]=u;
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
    int ntiles=(NK+63)/64;
    if constexpr(CAUSAL) ntiles=(min(NK,qstart+BM)+63)/64;
    for(int tile=0;tile<ntiles;++tile) {
        const int ks0=tile*64;
        {
            const int row=tid>>2, f0=(tid&3)*(F/4);
            #pragma unroll
            for(int j=0;j<F/4;++j) {
                uint32_t u=0;
                if(ks0+row<NK) {
                    if constexpr(SAGE)
                        u=*reinterpret_cast<const uint32_t*>(Kq+kb0+static_cast<size_t>(ks0+row)*D+(f0+j)*4);
                    else u=ld2v3(K+kb0+static_cast<size_t>(ks0+row)*D+(f0+j)*2);
                }
                kvlds[qkoffv3<F>(f0+j,row)]=u;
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
                for(int i=0;i<R;++i) a[i]=static_cast<int32_t>(qlds[qkoffv3<F,BM>(d,qo+i)]);
                #pragma unroll
                for(int j=0;j<4;++j) b[j]=static_cast<int32_t>(kvlds[qkoffv3<F>(d,ko+j)]);
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int i=0;i<R;++i)
                    #pragma unroll
                    for(int j=0;j<4;++j) si[i][j]=dot4v3(a[i],b[j],si[i][j]);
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
                h2v3 a[R],b[4];
                #pragma unroll
                for(int i=0;i<R;++i) a[i]=uh2v3(qlds[qkoffv3<F,BM>(d,qo+i)]);
                #pragma unroll
                for(int j=0;j<4;++j) b[j]=uh2v3(kvlds[qkoffv3<F>(d,ko+j)]);
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int i=0;i<R;++i)
                    #pragma unroll
                    for(int j=0;j<4;++j) sf[i][j]=dot2v3(a[i],b[j],sf[i][j]);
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
            pp0[i]=ph2v3(p[0],p[1]); pp1[i]=ph2v3(p[2],p[3]);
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
                h2v3 p[R],vv[DC];
                #pragma unroll
                for(int i=0;i<R;++i) p[i]=uh2v3(__shfl(half?pp1[i]:pp0[i],pair,16));
                #pragma unroll
                for(int j=0;j<DC;++j) vv[j]=uh2v3(kvlds[(pair*2+half)*D+(j/4)*64+tx*4+(j%4)]);
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int i=0;i<R;++i)
                    #pragma unroll
                    for(int j=0;j<DC;++j) acc[i][j]=dot2v3(p[i],vv[j],acc[i][j]);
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

// Zero-copy Q read + direct strided BSHD/BHSD O write (FP32/FP16/BF16).
// Inner tile loop and LDS footprint are identical to rdna2_attention_v3 (0 ULP bitwise parity).
template<int D, bool SAGE, bool CAUSAL, int BM, int Q_DTYPE, int OUT_DTYPE>
__attribute__((amdgpu_waves_per_eu(4,8)))
__launch_bounds__(256)
__global__ void rdna2_attention_v3_strided(
    const void* __restrict__ Q, size_t q_sb, size_t q_sh, size_t q_ss,
    const __half* __restrict__ K, const __half* __restrict__ V,
    const int8_t* __restrict__ Qq, const int8_t* __restrict__ Kq,
    const float* __restrict__ Qs, const float* __restrict__ Ks,
    void* __restrict__ O, size_t o_sb, size_t o_sh, size_t o_ss,
    int H, int NQ, int NK, float scale_log2e) {
    constexpr int F=D/(SAGE?4:2), DC=D/16, R=BM/16;
    const int tid=threadIdx.x, ty=tid>>4, tx=tid&15;
    const int bh=blockIdx.y, qstart=blockIdx.x*BM;
    const int qo=ty*R, ko=tx*4;
    const size_t qb_i8=static_cast<size_t>(bh)*NQ*D;
    const size_t kb0=static_cast<size_t>(bh)*NK*D;
    __shared__ uint32_t qlds[F*BM];
    __shared__ uint32_t kvlds[D*32];
    {
        const int b = bh / H, h = bh % H;
        const size_t q_bh_base = static_cast<size_t>(b)*q_sb + static_cast<size_t>(h)*q_sh;
        const int f0=(tid&3)*(F/4);
        #pragma unroll
        for(int pass=0;pass<BM/64;++pass) {
            const int row=pass*64+(tid>>2);
            if constexpr(SAGE) {
                #pragma unroll
                for(int j=0;j<F/4;++j) {
                    uint32_t u=0;
                    if(qstart+row<NQ)
                        u=*reinterpret_cast<const uint32_t*>(Qq+qb_i8+static_cast<size_t>(qstart+row)*D+(f0+j)*4);
                    qlds[qkoffv3<F,BM>(f0+j,row)]=u;
                }
            } else {
                #pragma unroll
                for(int j=0;j<F/4;j+=2) {
                    uint2 u2 = make_uint2(0, 0);
                    if(qstart+row<NQ)
                        u2 = ld4_as_h4_v3<Q_DTYPE>(Q, q_bh_base + static_cast<size_t>(qstart+row)*q_ss + (f0+j)*2);
                    qlds[qkoffv3<F,BM>(f0+j,row)]   = u2.x;
                    qlds[qkoffv3<F,BM>(f0+j+1,row)] = u2.y;
                }
            }
        }
    }
    float qscale=1.0f;
    bool badq[R]={};
    if constexpr(SAGE) {
        qscale=Qs[static_cast<size_t>(bh)*((NQ+63)/64)+min((qstart+qo)/64,(NQ+63)/64-1)];
        if(qscale<0.0f) {
            qscale=-qscale;
            const int b = bh / H, h = bh % H;
            const size_t q_bh_base = static_cast<size_t>(b)*q_sb + static_cast<size_t>(h)*q_sh;
            #pragma unroll
            for(int i=0;i<R;++i) {
                if(qstart+qo+i<NQ)
                    for(int d=0;d<D;++d)
                        badq[i]|=!isfinite(ld1_via_f16_v3<Q_DTYPE>(Q, q_bh_base + static_cast<size_t>(qstart+qo+i)*q_ss + d));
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
    int ntiles=(NK+63)/64;
    if constexpr(CAUSAL) ntiles=(min(NK,qstart+BM)+63)/64;
    for(int tile=0;tile<ntiles;++tile) {
        const int ks0=tile*64;
        {
            const int row=tid>>2, f0=(tid&3)*(F/4);
            #pragma unroll
            for(int j=0;j<F/4;++j) {
                uint32_t u=0;
                if(ks0+row<NK) {
                    if constexpr(SAGE)
                        u=*reinterpret_cast<const uint32_t*>(Kq+kb0+static_cast<size_t>(ks0+row)*D+(f0+j)*4);
                    else u=ld2v3(K+kb0+static_cast<size_t>(ks0+row)*D+(f0+j)*2);
                }
                kvlds[qkoffv3<F>(f0+j,row)]=u;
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
                for(int i=0;i<R;++i) a[i]=static_cast<int32_t>(qlds[qkoffv3<F,BM>(d,qo+i)]);
                #pragma unroll
                for(int j=0;j<4;++j) b[j]=static_cast<int32_t>(kvlds[qkoffv3<F>(d,ko+j)]);
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int i=0;i<R;++i)
                    #pragma unroll
                    for(int j=0;j<4;++j) si[i][j]=dot4v3(a[i],b[j],si[i][j]);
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
                h2v3 a[R],b[4];
                #pragma unroll
                for(int i=0;i<R;++i) a[i]=uh2v3(qlds[qkoffv3<F,BM>(d,qo+i)]);
                #pragma unroll
                for(int j=0;j<4;++j) b[j]=uh2v3(kvlds[qkoffv3<F>(d,ko+j)]);
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int i=0;i<R;++i)
                    #pragma unroll
                    for(int j=0;j<4;++j) sf[i][j]=dot2v3(a[i],b[j],sf[i][j]);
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
            pp0[i]=ph2v3(p[0],p[1]); pp1[i]=ph2v3(p[2],p[3]);
        }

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
                h2v3 p[R],vv[DC];
                #pragma unroll
                for(int i=0;i<R;++i) p[i]=uh2v3(__shfl(half?pp1[i]:pp0[i],pair,16));
                #pragma unroll
                for(int j=0;j<DC;++j) vv[j]=uh2v3(kvlds[(pair*2+half)*D+(j/4)*64+tx*4+(j%4)]);
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int i=0;i<R;++i)
                    #pragma unroll
                    for(int j=0;j<DC;++j) acc[i][j]=dot2v3(p[i],vv[j],acc[i][j]);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        __syncthreads();
    }
    const int b = bh / H, h = bh % H;
    const size_t o_bh_base = static_cast<size_t>(b)*o_sb + static_cast<size_t>(h)*o_sh;
    #pragma unroll
    for(int i=0;i<R;++i) {
        const int row=qstart+qo+i;
        if(row<NQ) {
            const float inv=l[i]==0.0f?0.0f:1.0f/l[i];
            const size_t row_off = o_bh_base + static_cast<size_t>(row)*o_ss;
            #pragma unroll
            for(int j=0;j<DC;j+=4) {
                __half2 h01 = __floats2half2_rn(acc[i][j+0]*inv, acc[i][j+1]*inv);
                __half2 h23 = __floats2half2_rn(acc[i][j+2]*inv, acc[i][j+3]*inv);
                st4_from_h2_pair_v3<OUT_DTYPE>(O, row_off + (j/4)*64 + tx*4, h01, h23);
            }
        }
    }
}

// Bounded scale: 2^85 <= FLT_MAX/(8*128*65536^2*log2(e)).
// Grid bounds: BH <= 65535 (HIP grid.y limit), NQ/NK <= 16777215 (HSA uint32_t grid_size_x with 256 threads).
static bool v3_valid(const void* Q,const void* K,const void* V,const void* O,
    int BH,int NQ,int NK,int D,int causal,float scale) {
    return Q && K && V && O && ((reinterpret_cast<uintptr_t>(Q)|
        reinterpret_cast<uintptr_t>(K)|reinterpret_cast<uintptr_t>(V)|
        reinterpret_cast<uintptr_t>(O))&15)==0 && BH>0 && BH<=65535 && NQ>0 && NK>0 &&
        NQ<=16777215 && NK<=16777215 && (D==64 || D==128) &&
        (causal==0 || causal==1) && isfinite(scale) && fabsf(scale)<=0x1p+85f;
}

template<int D, bool SAGE>
static int launch_attention_v3(const __half* Q,const __half* K,const __half* V,
    const int8_t* Qq,const int8_t* Kq,const float* Qs,const float* Ks,
    __half* O,float* LSE,int BH,int NQ,int NK,int causal,float scale,hipStream_t stream) {
    constexpr int BM=128;
    const dim3 grid((NQ+BM-1)/BM,BH);
    const float logscale=scale*1.4426950408889634f;
    if(causal)
        hipLaunchKernelGGL((rdna2_attention_v3<D,SAGE,true,BM>),grid,dim3(256),0,stream,Q,K,V,Qq,Kq,Qs,Ks,O,LSE,NQ,NK,logscale);
    else
        hipLaunchKernelGGL((rdna2_attention_v3<D,SAGE,false,BM>),grid,dim3(256),0,stream,Q,K,V,Qq,Kq,Qs,Ks,O,LSE,NQ,NK,logscale);
    return static_cast<int>(hipGetLastError());
}

extern "C" int rdna2_flash_v3_launch(
    const __half* Q,const __half* K,const __half* V,__half* O,float* LSE,
    int BH,int NQ,int NK,int D,int causal,float sm_scale,hipStream_t stream) {
    if(!v3_valid(Q,K,V,O,BH,NQ,NK,D,causal,sm_scale)) return -1;
    if(LSE && (reinterpret_cast<uintptr_t>(LSE)&3)) return -1;
    if(D==128) return launch_attention_v3<128,false>(Q,K,V,nullptr,nullptr,nullptr,nullptr,O,LSE,BH,NQ,NK,causal,sm_scale,stream);
    return launch_attention_v3<64,false>(Q,K,V,nullptr,nullptr,nullptr,nullptr,O,LSE,BH,NQ,NK,causal,sm_scale,stream);
}

template<int D>
static int launch_sage_v3(const __half* Q,const __half* K,const __half* V,
    int8_t* Qq,int8_t* Kq,float* Qs,float* Ks,float* Kmean,__half* O,
    int BH,int NQ,int NK,int causal,float sm_scale,hipStream_t stream) {
    const int nq=(NQ+63)/64,nk=(NK+63)/64;
    hipLaunchKernelGGL((rdna2_kmean_v3<D>),dim3(D/32,BH),dim3(256),0,stream,K,Kmean,NK);
    hipError_t e=hipGetLastError(); if(e!=hipSuccess) return static_cast<int>(e);
    hipLaunchKernelGGL((rdna2_quant_v3<D,false>),dim3(nq,BH),dim3(256),0,stream,Q,nullptr,Qq,Qs,NQ,nq,sm_scale*1.4426950408889634f);
    e=hipGetLastError(); if(e!=hipSuccess) return static_cast<int>(e);
    hipLaunchKernelGGL((rdna2_quant_v3<D,true>),dim3(nk,BH),dim3(256),0,stream,K,Kmean,Kq,Ks,NK,nk,1.0f);
    e=hipGetLastError(); if(e!=hipSuccess) return static_cast<int>(e);
    return launch_attention_v3<D,true>(Q,K,V,Qq,Kq,Qs,Ks,O,nullptr,BH,NQ,NK,causal,sm_scale,stream);
}

extern "C" int rdna2_sage_v3_launch(
    const __half* Q,const __half* K,const __half* V,int8_t* Qq,int8_t* Kq,
    float* Qs,float* Ks,float* Kmean,__half* O,
    int BH,int NQ,int NK,int D,int causal,float sm_scale,hipStream_t stream) {
    if(!v3_valid(Q,K,V,O,BH,NQ,NK,D,causal,sm_scale) || !Qq || !Kq || !Qs || !Ks || !Kmean) return -1;
    if(((reinterpret_cast<uintptr_t>(Qq)|reinterpret_cast<uintptr_t>(Kq)|
         reinterpret_cast<uintptr_t>(Qs)|reinterpret_cast<uintptr_t>(Ks)|
         reinterpret_cast<uintptr_t>(Kmean))&15)!=0) return -1;
    if(D==128) return launch_sage_v3<128>(Q,K,V,Qq,Kq,Qs,Ks,Kmean,O,BH,NQ,NK,causal,sm_scale,stream);
    return launch_sage_v3<64>(Q,K,V,Qq,Kq,Qs,Ks,Kmean,O,BH,NQ,NK,causal,sm_scale,stream);
}

static bool stride_aligned_v3(int dtype, size_t sb, size_t sh, size_t ss) {
    const size_t mult = (dtype == 0) ? 4u : 8u;
    return (sb % mult == 0) && (sh % mult == 0) && (ss % mult == 0);
}

template<int D, int PREF_DT, int CUR_DT>
static int launch_pack_kv_impl(
    const void* pk, const void* pv, size_t pk_sb, size_t pk_sh, size_t pk_ss, size_t pv_sb, size_t pv_sh, size_t pv_ss,
    const void* ck, const void* cv, size_t ck_sb, size_t ck_sh, size_t ck_ss, size_t cv_sb, size_t cv_sh, size_t cv_ss,
    __half* dst_k, __half* dst_v, int B, int H, int N_pref, int NK, hipStream_t stream) {
    constexpr int HEADS_PER_WG = (D == 128) ? 8 : 16;
    const dim3 grid(NK, (H + HEADS_PER_WG - 1) / HEADS_PER_WG, B * 2);
    hipLaunchKernelGGL((rdna2_pack_kv_strided_f16_v3<D, PREF_DT, CUR_DT>),
        grid, dim3(256), 0, stream,
        pk, pv, pk_sb, pk_sh, pk_ss, pv_sb, pv_sh, pv_ss,
        ck, cv, ck_sb, ck_sh, ck_ss, cv_sb, cv_sh, cv_ss,
        dst_k, dst_v, H, N_pref, NK);
    return static_cast<int>(hipGetLastError());
}

extern "C" int rdna2_pack_kv_strided_f16_launch(
    const void* pref_k, const void* pref_v,
    size_t pk_sb, size_t pk_sh, size_t pk_ss,
    size_t pv_sb, size_t pv_sh, size_t pv_ss,
    const void* cur_k, const void* cur_v,
    size_t ck_sb, size_t ck_sh, size_t ck_ss,
    size_t cv_sb, size_t cv_sh, size_t cv_ss,
    __half* dst_k, __half* dst_v,
    int B, int H, int N_pref, int N_cur, int D, int pref_dtype, int cur_dtype,
    hipStream_t stream) {
    if (!cur_k || !cur_v || !dst_k || !dst_v || B <= 0 || B > 32767 || H <= 0 || B > 65535 / H ||
        N_pref < 0 || N_cur <= 0 || N_pref > 16777215 - N_cur || (D != 64 && D != 128) ||
        cur_dtype < 0 || cur_dtype > 2) return -1;
    const int NK = N_pref + N_cur;
    if (NK > 16777215) return -1;
    if (((reinterpret_cast<uintptr_t>(cur_k) | reinterpret_cast<uintptr_t>(cur_v) |
          reinterpret_cast<uintptr_t>(dst_k) | reinterpret_cast<uintptr_t>(dst_v)) & 15) != 0) return -1;
    if (!stride_aligned_v3(cur_dtype, ck_sb, ck_sh, ck_ss) ||
        !stride_aligned_v3(cur_dtype, cv_sb, cv_sh, cv_ss)) return -1;
    int eff_pref_dt = cur_dtype;
    if (N_pref > 0) {
        if (!pref_k || !pref_v || pref_dtype < 0 || pref_dtype > 2) return -1;
        if (((reinterpret_cast<uintptr_t>(pref_k) | reinterpret_cast<uintptr_t>(pref_v)) & 15) != 0) return -1;
        if (!stride_aligned_v3(pref_dtype, pk_sb, pk_sh, pk_ss) ||
            !stride_aligned_v3(pref_dtype, pv_sb, pv_sh, pv_ss)) return -1;
        eff_pref_dt = pref_dtype;
    }
    auto by_dt = [&](auto d_tag) -> int {
        constexpr int DD = decltype(d_tag)::value;
        if (eff_pref_dt == cur_dtype) {
            if (cur_dtype == 0) return launch_pack_kv_impl<DD,0,0>(pref_k,pref_v,pk_sb,pk_sh,pk_ss,pv_sb,pv_sh,pv_ss,cur_k,cur_v,ck_sb,ck_sh,ck_ss,cv_sb,cv_sh,cv_ss,dst_k,dst_v,B,H,N_pref,NK,stream);
            if (cur_dtype == 1) return launch_pack_kv_impl<DD,1,1>(pref_k,pref_v,pk_sb,pk_sh,pk_ss,pv_sb,pv_sh,pv_ss,cur_k,cur_v,ck_sb,ck_sh,ck_ss,cv_sb,cv_sh,cv_ss,dst_k,dst_v,B,H,N_pref,NK,stream);
            return launch_pack_kv_impl<DD,2,2>(pref_k,pref_v,pk_sb,pk_sh,pk_ss,pv_sb,pv_sh,pv_ss,cur_k,cur_v,ck_sb,ck_sh,ck_ss,cv_sb,cv_sh,cv_ss,dst_k,dst_v,B,H,N_pref,NK,stream);
        }
        if (eff_pref_dt == 1 && cur_dtype == 0)
            return launch_pack_kv_impl<DD,1,0>(pref_k,pref_v,pk_sb,pk_sh,pk_ss,pv_sb,pv_sh,pv_ss,cur_k,cur_v,ck_sb,ck_sh,ck_ss,cv_sb,cv_sh,cv_ss,dst_k,dst_v,B,H,N_pref,NK,stream);
        if (eff_pref_dt == 1 && cur_dtype == 2)
            return launch_pack_kv_impl<DD,1,2>(pref_k,pref_v,pk_sb,pk_sh,pk_ss,pv_sb,pv_sh,pv_ss,cur_k,cur_v,ck_sb,ck_sh,ck_ss,cv_sb,cv_sh,cv_ss,dst_k,dst_v,B,H,N_pref,NK,stream);
        return -2;
    };
    return (D == 128) ? by_dt(std::integral_constant<int, 128>{}) : by_dt(std::integral_constant<int, 64>{});
}

template<int D, bool SAGE, int DT>
static int launch_attn_strided_typed(
    const void* Q, size_t q_sb, size_t q_sh, size_t q_ss,
    const __half* K, const __half* V,
    const int8_t* Qq, const int8_t* Kq, const float* Qs, const float* Ks,
    void* O, size_t o_sb, size_t o_sh, size_t o_ss,
    int BH, int H, int NQ, int NK, int causal, float scale, hipStream_t stream) {
    constexpr int BM = 128;
    const dim3 grid((NQ + BM - 1) / BM, BH);
    const float logscale = scale * 1.4426950408889634f;
    if (causal)
        hipLaunchKernelGGL((rdna2_attention_v3_strided<D, SAGE, true, BM, DT, DT>),
            grid, dim3(256), 0, stream, Q, q_sb, q_sh, q_ss, K, V, Qq, Kq, Qs, Ks, O, o_sb, o_sh, o_ss, H, NQ, NK, logscale);
    else
        hipLaunchKernelGGL((rdna2_attention_v3_strided<D, SAGE, false, BM, DT, DT>),
            grid, dim3(256), 0, stream, Q, q_sb, q_sh, q_ss, K, V, Qq, Kq, Qs, Ks, O, o_sb, o_sh, o_ss, H, NQ, NK, logscale);
    return static_cast<int>(hipGetLastError());
}

extern "C" int rdna2_flash_v3_strided_launch(
    const void* Q, size_t q_sb, size_t q_sh, size_t q_ss,
    const __half* K_hnd, const __half* V_hnd,
    void* O, size_t o_sb, size_t o_sh, size_t o_ss,
    int B, int H, int NQ, int NK, int D, int io_dtype, int causal, float sm_scale,
    hipStream_t stream) {
    if (B <= 0 || H <= 0 || B > 65535 / H || io_dtype < 0 || io_dtype > 2) return -1;
    const int BH = B * H;
    if (!v3_valid(Q, K_hnd, V_hnd, O, BH, NQ, NK, D, causal, sm_scale)) return -1;
    if (!stride_aligned_v3(io_dtype, q_sb, q_sh, q_ss) ||
        !stride_aligned_v3(io_dtype, o_sb, o_sh, o_ss)) return -1;
    if (D == 128) {
        if (io_dtype == 0) return launch_attn_strided_typed<128, false, 0>(Q, q_sb, q_sh, q_ss, K_hnd, V_hnd, nullptr, nullptr, nullptr, nullptr, O, o_sb, o_sh, o_ss, BH, H, NQ, NK, causal, sm_scale, stream);
        if (io_dtype == 1) return launch_attn_strided_typed<128, false, 1>(Q, q_sb, q_sh, q_ss, K_hnd, V_hnd, nullptr, nullptr, nullptr, nullptr, O, o_sb, o_sh, o_ss, BH, H, NQ, NK, causal, sm_scale, stream);
        return launch_attn_strided_typed<128, false, 2>(Q, q_sb, q_sh, q_ss, K_hnd, V_hnd, nullptr, nullptr, nullptr, nullptr, O, o_sb, o_sh, o_ss, BH, H, NQ, NK, causal, sm_scale, stream);
    }
    if (io_dtype == 0) return launch_attn_strided_typed<64, false, 0>(Q, q_sb, q_sh, q_ss, K_hnd, V_hnd, nullptr, nullptr, nullptr, nullptr, O, o_sb, o_sh, o_ss, BH, H, NQ, NK, causal, sm_scale, stream);
    if (io_dtype == 1) return launch_attn_strided_typed<64, false, 1>(Q, q_sb, q_sh, q_ss, K_hnd, V_hnd, nullptr, nullptr, nullptr, nullptr, O, o_sb, o_sh, o_ss, BH, H, NQ, NK, causal, sm_scale, stream);
    return launch_attn_strided_typed<64, false, 2>(Q, q_sb, q_sh, q_ss, K_hnd, V_hnd, nullptr, nullptr, nullptr, nullptr, O, o_sb, o_sh, o_ss, BH, H, NQ, NK, causal, sm_scale, stream);
}

template<int D, int DT>
static int launch_sage_strided_typed(
    const void* Q, size_t q_sb, size_t q_sh, size_t q_ss,
    const __half* K_hnd, const __half* V_hnd,
    int8_t* Qq, int8_t* Kq, float* Qs, float* Ks, float* Kmean,
    void* O, size_t o_sb, size_t o_sh, size_t o_ss,
    int BH, int H, int NQ, int NK, int causal, float sm_scale, hipStream_t stream) {
    const int nq = (NQ + 63) / 64, nk = (NK + 63) / 64;
    hipLaunchKernelGGL((rdna2_kmean_v3<D>), dim3(D / 32, BH), dim3(256), 0, stream, K_hnd, Kmean, NK);
    hipError_t e = hipGetLastError(); if (e != hipSuccess) return static_cast<int>(e);
    hipLaunchKernelGGL((rdna2_quant_q_strided_v3<D, DT>), dim3(nq, BH), dim3(256), 0, stream,
        Q, q_sb, q_sh, q_ss, H, Qq, Qs, NQ, nq, sm_scale * 1.4426950408889634f);
    e = hipGetLastError(); if (e != hipSuccess) return static_cast<int>(e);
    hipLaunchKernelGGL((rdna2_quant_v3<D, true>), dim3(nk, BH), dim3(256), 0, stream, K_hnd, Kmean, Kq, Ks, NK, nk, 1.0f);
    e = hipGetLastError(); if (e != hipSuccess) return static_cast<int>(e);
    return launch_attn_strided_typed<D, true, DT>(Q, q_sb, q_sh, q_ss, K_hnd, V_hnd, Qq, Kq, Qs, Ks, O, o_sb, o_sh, o_ss, BH, H, NQ, NK, causal, sm_scale, stream);
}

extern "C" int rdna2_sage_v3_strided_launch(
    const void* Q, size_t q_sb, size_t q_sh, size_t q_ss,
    const __half* K_hnd, const __half* V_hnd,
    int8_t* Qq, int8_t* Kq, float* Qs, float* Ks, float* Kmean,
    void* O, size_t o_sb, size_t o_sh, size_t o_ss,
    int B, int H, int NQ, int NK, int D, int io_dtype, int causal, float sm_scale,
    hipStream_t stream) {
    if (B <= 0 || H <= 0 || B > 65535 / H || io_dtype < 0 || io_dtype > 2) return -1;
    const int BH = B * H;
    if (!v3_valid(Q, K_hnd, V_hnd, O, BH, NQ, NK, D, causal, sm_scale) ||
        !Qq || !Kq || !Qs || !Ks || !Kmean) return -1;
    if (((reinterpret_cast<uintptr_t>(Qq) | reinterpret_cast<uintptr_t>(Kq) |
          reinterpret_cast<uintptr_t>(Qs) | reinterpret_cast<uintptr_t>(Ks) |
          reinterpret_cast<uintptr_t>(Kmean)) & 15) != 0) return -1;
    if (!stride_aligned_v3(io_dtype, q_sb, q_sh, q_ss) ||
        !stride_aligned_v3(io_dtype, o_sb, o_sh, o_ss)) return -1;
    if (D == 128) {
        if (io_dtype == 0) return launch_sage_strided_typed<128, 0>(Q, q_sb, q_sh, q_ss, K_hnd, V_hnd, Qq, Kq, Qs, Ks, Kmean, O, o_sb, o_sh, o_ss, BH, H, NQ, NK, causal, sm_scale, stream);
        if (io_dtype == 1) return launch_sage_strided_typed<128, 1>(Q, q_sb, q_sh, q_ss, K_hnd, V_hnd, Qq, Kq, Qs, Ks, Kmean, O, o_sb, o_sh, o_ss, BH, H, NQ, NK, causal, sm_scale, stream);
        return launch_sage_strided_typed<128, 2>(Q, q_sb, q_sh, q_ss, K_hnd, V_hnd, Qq, Kq, Qs, Ks, Kmean, O, o_sb, o_sh, o_ss, BH, H, NQ, NK, causal, sm_scale, stream);
    }
    if (io_dtype == 0) return launch_sage_strided_typed<64, 0>(Q, q_sb, q_sh, q_ss, K_hnd, V_hnd, Qq, Kq, Qs, Ks, Kmean, O, o_sb, o_sh, o_ss, BH, H, NQ, NK, causal, sm_scale, stream);
    if (io_dtype == 1) return launch_sage_strided_typed<64, 1>(Q, q_sb, q_sh, q_ss, K_hnd, V_hnd, Qq, Kq, Qs, Ks, Kmean, O, o_sb, o_sh, o_ss, BH, H, NQ, NK, causal, sm_scale, stream);
    return launch_sage_strided_typed<64, 2>(Q, q_sb, q_sh, q_ss, K_hnd, V_hnd, Qq, Kq, Qs, Ks, Kmean, O, o_sb, o_sh, o_ss, BH, H, NQ, NK, causal, sm_scale, stream);
}
