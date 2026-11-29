// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
#include "sdpa_sequence_v03.h"
// Native strided/GQA backward. Default D128: 128 threads, 64x64 score tile.
// 2*32*68*4 + 64*34*4 = 26112 LDS bytes; two workgroups fit in 64 KiB.
// An 8x4 score microtile amortizes LDS reads; dQ prefetch overlaps the next D64 stage.
// dK/dV owns one KV-head tile and accumulates all grouped query heads in FP32.
// This eliminates repeated K/V inputs, per-query-head output buffers and atomics.
__device__ __forceinline__ float bwd_fast_exp2(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    float y;
    asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
    return y;
#else
    return exp2f(x);
#endif
}

struct Bwd3Stride {
    size_t b, h, s;
};
__host__ __device__ __forceinline__ Bwd3Stride bwd3_stride(const int64_t* p) {
    return {static_cast<size_t>(p[0]), static_cast<size_t>(p[1]), static_cast<size_t>(p[2])};
}

template<int ROWS, int THREADS>
__device__ __forceinline__ void bwd3_load_transposed(
    half2_t (&dst)[32][68], const __half* __restrict__ base,
    int start, int n, size_t rs, int dh, int tid) {
    #pragma unroll
    for (int t = tid; t < ROWS * 4; t += THREADS) {
        const int r = t >> 2, c = (t & 3) * 8, gr = start + r;
        if (gr < n) {
            const int4* p = reinterpret_cast<const int4*>(base + static_cast<size_t>(gr) * rs + dh + 2*c);
            int4 x0 = p[0];
            const half2_t* h0 = reinterpret_cast<const half2_t*>(&x0);
            #pragma unroll
            for(int j=0;j<4;++j) dst[c+j][r]=h0[j];
            __builtin_amdgcn_sched_barrier(0);
            int4 x1 = p[1];
            const half2_t* h1 = reinterpret_cast<const half2_t*>(&x1);
            #pragma unroll
            for(int j=0;j<4;++j) dst[c+4+j][r]=h1[j];
        } else {
            #pragma unroll
            for(int j=0;j<8;++j) dst[c+j][r]=zero_h2();
        }
    }
}
template<int THREADS>
__device__ __forceinline__ void bwd3_load_rowpaired(
    half2_t (&dst)[32][68], const __half* __restrict__ base,
    int start, int n, size_t rs, int dh, int tid) {
    #pragma unroll
    for(int t=tid;t<256;t+=THREADS) {
        const int rp=t>>3, c=(t&7)*8, r0=start+2*rp, r1=r0+1;
        int4 x0=r0<n?*reinterpret_cast<const int4*>(base+static_cast<size_t>(r0)*rs+dh+c):make_int4(0,0,0,0);
        int4 x1=r1<n?*reinterpret_cast<const int4*>(base+static_cast<size_t>(r1)*rs+dh+c):make_int4(0,0,0,0);
        const __half* h0=reinterpret_cast<const __half*>(&x0);
        const __half* h1=reinterpret_cast<const __half*>(&x1);
        #pragma unroll
        for(int j=0;j<8;++j) {
            __half2 p=__halves2half2(h0[j],h1[j]);
            dst[rp][c+j]=*reinterpret_cast<const half2_t*>(&p);
        }
    }
}

template<int D,bool PACKED=false>
__launch_bounds__(256)
__global__ void fa2_bwd_preprocess_v3(
    const __half* __restrict__ O, const __half* __restrict__ dO,
    float* __restrict__ Delta, int Hq, int NQ, Bwd3Stride os, Bwd3Stride dos,
    Rdna2SequenceV03 seq) {
    if constexpr(PACKED) if(*seq.status!=0)return;
    const int row=blockIdx.x*8+(threadIdx.x>>5), lane=threadIdx.x&31;
    const int bh=blockIdx.y, b=bh/Hq, h=bh%Hq;
    if(row>=NQ) return;
    const __half2* op=reinterpret_cast<const __half2*>(O+b*os.b+h*os.h+row*os.s);
    const __half2* dop=reinterpret_cast<const __half2*>(dO+b*dos.b+h*dos.h+row*dos.s);
    float acc=0;
    #pragma unroll
    for(int j=lane;j<D/2;j+=32) {
        float2 a=__half22float2(op[j]), g=__half22float2(dop[j]);
        acc+=a.x*g.x+a.y*g.y;
    }
    #pragma unroll
    for(int sh=16;sh>0;sh>>=1) acc+=__shfl_xor(acc,sh,32);
    if(lane==0) Delta[static_cast<size_t>(bh)*NQ+row]=acc;
}

template <int D, bool CAUSAL, bool SPLIT_ST_DPT, int THREADS, int BN, bool PACKED=false, bool WINDOW=false>
__launch_bounds__(THREADS)
__global__ void fa2_bwd_dkdv_v3(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    const __half* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ Delta,
    __half* __restrict__ dK,
    __half* __restrict__ dV,
    int NQ, int NK, float sm_scale, int Hq, int Hk,
    Bwd3Stride qs, Bwd3Stride ks, Bwd3Stride vs, Bwd3Stride dos,
    Bwd3Stride dks, Bwd3Stride dvs, Rdna2SequenceV03 seq
) {
    constexpr int BM = 64;
    constexpr int PS = BN == 32 ? 33 : 34;
    constexpr int R = BN / (THREADS / 16);
    constexpr int DC = D / 16;
    const float sm_scale_log2e = sm_scale * 1.4426950408889634f;

    const int kblk = CAUSAL ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x);
    const int bkh  = CAUSAL ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.y);
    const int b = bkh / Hk, kh = bkh % Hk;
    int q0=0,k0=0;
    if constexpr(PACKED) {
        if(*seq.status!=0)return;
        q0=seq.cu_q[b];k0=seq.cu_k[b];
        NQ=seq.cu_q[b+1]-q0;NK=seq.cu_k[b+1]-k0;
        if(kblk*BN>=NK)return;
    }
    const int G = Hq / Hk;
    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;

    const int k_start = kblk * BN;
    const size_t k_base = (PACKED ? static_cast<size_t>(k0)*ks.s : b*ks.b) + kh*ks.h;
    const size_t v_base = (PACKED ? static_cast<size_t>(k0)*vs.s : b*vs.b) + kh*vs.h;
    const size_t dk_base = (PACKED ? static_cast<size_t>(k0)*dks.s : b*dks.b) + kh*dks.h;
    const size_t dv_base = (PACKED ? static_cast<size_t>(k0)*dvs.s : b*dvs.b) + kh*dvs.h;

    // Default D128/BN64: 26112 B; reference BN32: 21632 B.
    __shared__ half2_t A_s[32][68];
    __shared__ union {
        half2_t B_s[32][68];
        half2_t DST_s[BN][PS];
    } bu;
    __shared__ half2_t PT_s[BN][PS];

    float dk_acc[R][DC], dv_acc[R][DC];
    #pragma unroll
    for (int i = 0; i < R; ++i)
        #pragma unroll
        for (int j = 0; j < DC; ++j) {
            dk_acc[i][j] = 0.0f;
            dv_acc[i][j] = 0.0f;
        }

    const int k_off = ty * R;
    const int q_off = tx * 4;

    int qblk_start = 0;
    if constexpr (CAUSAL) {
        qblk_start = k_start / BM;
    }
    int n_qblk = (NQ + BM - 1) / BM;
    if constexpr(WINDOW) {
        if(seq.right>=0)qblk_start=max(qblk_start,max(0,k_start-seq.right)/BM);
        if(seq.left>=0)n_qblk=min(n_qblk,(min(NQ,k_start+BN+seq.left)+BM-1)/BM);
    }

    for (int g = 0; g < G; ++g) {
        const int hq = kh * G + g;
        const int bh = b * Hq + hq;
        const size_t q_base = (PACKED ? static_cast<size_t>(q0)*qs.s : b*qs.b) + hq*qs.h;
        const size_t do_base = (PACKED ? static_cast<size_t>(q0)*dos.s : b*dos.b) + hq*dos.h;
        const size_t stat_base = PACKED ? static_cast<size_t>(hq)*seq.total_q+q0 : static_cast<size_t>(bh)*NQ;
    for (int qb = qblk_start; qb < n_qblk; ++qb) {
        const int q_start = qb * BM;


        if constexpr (SPLIT_ST_DPT) {
            // Pass 1A: Compute S^T = K @ Q^T, materialize P^T -> PT_s (frees st[4][4] before dpt[4][4]!)
            float st[R][4] = {};
            #pragma unroll
            for (int dh = 0; dh < D / 64; ++dh) {
                bwd3_load_transposed<BN, THREADS>(A_s, K + k_base, k_start, NK, ks.s, dh * 64, tid);
                bwd3_load_transposed<64, THREADS>(bu.B_s, Q + q_base, q_start, NQ, qs.s, dh * 64, tid);
                __syncthreads();
                #pragma nounroll
                for (int kk = 0; kk < 32; ++kk) {
                    half2_t b0=bu.B_s[kk][q_off+0], b1=bu.B_s[kk][q_off+1], b2=bu.B_s[kk][q_off+2], b3=bu.B_s[kk][q_off+3];
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for (int i=0;i<R;++i) {
                        half2_t ai=A_s[kk][k_off+i];
                        st[i][0]=fdot2_f16(ai,b0,st[i][0]); st[i][1]=fdot2_f16(ai,b1,st[i][1]); st[i][2]=fdot2_f16(ai,b2,st[i][2]); st[i][3]=fdot2_f16(ai,b3,st[i][3]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
                __syncthreads();
            }
            float lse0=((q_start+q_off+0<NQ)?LSE[stat_base+q_start+q_off+0]:1e30f), lse1=((q_start+q_off+1<NQ)?LSE[stat_base+q_start+q_off+1]:1e30f), lse2=((q_start+q_off+2<NQ)?LSE[stat_base+q_start+q_off+2]:1e30f), lse3=((q_start+q_off+3<NQ)?LSE[stat_base+q_start+q_off+3]:1e30f);
            #pragma unroll
            for (int i = 0; i < R; ++i) {
                int kc = k_start + k_off + i;
                auto ok = [&](int qr) -> bool {
                    if (kc >= NK || qr >= NQ) return false;
                    if constexpr (CAUSAL) if(kc>qr)return false;
                    if constexpr(WINDOW) return rdna2_window_ok_v03(qr,kc,seq);
                    return true;
                };
                float p0 = ok(q_start+q_off+0) ? bwd_fast_exp2(st[i][0] * sm_scale_log2e - lse0) : 0.0f;
                float p1 = ok(q_start+q_off+1) ? bwd_fast_exp2(st[i][1] * sm_scale_log2e - lse1) : 0.0f;
                float p2 = ok(q_start+q_off+2) ? bwd_fast_exp2(st[i][2] * sm_scale_log2e - lse2) : 0.0f;
                float p3 = ok(q_start+q_off+3) ? bwd_fast_exp2(st[i][3] * sm_scale_log2e - lse3) : 0.0f;
                PT_s[k_off + i][tx * 2 + 0] = pack_h2(p0, p1);
                PT_s[k_off + i][tx * 2 + 1] = pack_h2(p2, p3);
            }

            // Pass 1B: Compute dP^T = V @ dO^T (reuses same 16 VGPRs!)
            float dpt[R][4] = {};
            #pragma unroll
            for (int dh = 0; dh < D / 64; ++dh) {
                bwd3_load_transposed<BN, THREADS>(A_s, V + v_base, k_start, NK, vs.s, dh * 64, tid);
                bwd3_load_transposed<64, THREADS>(bu.B_s, dO + do_base, q_start, NQ, dos.s, dh * 64, tid);
                __syncthreads();
                #pragma nounroll
                for (int kk = 0; kk < 32; ++kk) {
                    half2_t b0=bu.B_s[kk][q_off+0], b1=bu.B_s[kk][q_off+1], b2=bu.B_s[kk][q_off+2], b3=bu.B_s[kk][q_off+3];
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for (int i=0;i<R;++i) {
                        half2_t ai=A_s[kk][k_off+i];
                        dpt[i][0]=fdot2_f16(ai,b0,dpt[i][0]); dpt[i][1]=fdot2_f16(ai,b1,dpt[i][1]); dpt[i][2]=fdot2_f16(ai,b2,dpt[i][2]); dpt[i][3]=fdot2_f16(ai,b3,dpt[i][3]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
                __syncthreads();
            }

            // Write unscaled dS^T = P^T * (dP^T - Delta) directly into aliased bu.DST_s!
            float del0=((q_start+q_off+0<NQ)?Delta[stat_base+q_start+q_off+0]:0.0f), del1=((q_start+q_off+1<NQ)?Delta[stat_base+q_start+q_off+1]:0.0f), del2=((q_start+q_off+2<NQ)?Delta[stat_base+q_start+q_off+2]:0.0f), del3=((q_start+q_off+3<NQ)?Delta[stat_base+q_start+q_off+3]:0.0f);
            #pragma unroll
            for (int i = 0; i < R; ++i) {
                half2_t ph01 = PT_s[k_off + i][tx * 2 + 0];
                half2_t ph23 = PT_s[k_off + i][tx * 2 + 1];
                float2 p01 = __half22float2(*reinterpret_cast<const __half2*>(&ph01));
                float2 p23 = __half22float2(*reinterpret_cast<const __half2*>(&ph23));
                bu.DST_s[k_off + i][tx * 2 + 0] = pack_h2(p01.x * (dpt[i][0] - del0), p01.y * (dpt[i][1] - del1));
                bu.DST_s[k_off + i][tx * 2 + 1] = pack_h2(p23.x * (dpt[i][2] - del2), p23.y * (dpt[i][3] - del3));
            }
            __syncthreads();
        } else {
            // Joint S^T & dP^T (keeps full FP32 P before forming unscaled dS^T -> bu.DST_s!)
            float st[R][4] = {};
            float dpt[R][4] = {};

            #pragma unroll
            for (int dh = 0; dh < D / 64; ++dh) {
                bwd3_load_transposed<BN, THREADS>(A_s, K + k_base, k_start, NK, ks.s, dh * 64, tid);
                bwd3_load_transposed<64, THREADS>(bu.B_s, Q + q_base, q_start, NQ, qs.s, dh * 64, tid);
                __syncthreads();
                #pragma nounroll
                for (int kk = 0; kk < 32; ++kk) {
                    half2_t b0=bu.B_s[kk][q_off+0], b1=bu.B_s[kk][q_off+1], b2=bu.B_s[kk][q_off+2], b3=bu.B_s[kk][q_off+3];
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for (int i=0;i<R;++i) {
                        half2_t ai=A_s[kk][k_off+i];
                        st[i][0]=fdot2_f16(ai,b0,st[i][0]); st[i][1]=fdot2_f16(ai,b1,st[i][1]); st[i][2]=fdot2_f16(ai,b2,st[i][2]); st[i][3]=fdot2_f16(ai,b3,st[i][3]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
                __syncthreads();

                bwd3_load_transposed<BN, THREADS>(A_s, V + v_base, k_start, NK, vs.s, dh * 64, tid);
                bwd3_load_transposed<64, THREADS>(bu.B_s, dO + do_base, q_start, NQ, dos.s, dh * 64, tid);
                __syncthreads();
                #pragma nounroll
                for (int kk = 0; kk < 32; ++kk) {
                    half2_t b0=bu.B_s[kk][q_off+0], b1=bu.B_s[kk][q_off+1], b2=bu.B_s[kk][q_off+2], b3=bu.B_s[kk][q_off+3];
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for (int i=0;i<R;++i) {
                        half2_t ai=A_s[kk][k_off+i];
                        dpt[i][0]=fdot2_f16(ai,b0,dpt[i][0]); dpt[i][1]=fdot2_f16(ai,b1,dpt[i][1]); dpt[i][2]=fdot2_f16(ai,b2,dpt[i][2]); dpt[i][3]=fdot2_f16(ai,b3,dpt[i][3]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
                __syncthreads();
            }

            float lse0=((q_start+q_off+0<NQ)?LSE[stat_base+q_start+q_off+0]:1e30f), lse1=((q_start+q_off+1<NQ)?LSE[stat_base+q_start+q_off+1]:1e30f), lse2=((q_start+q_off+2<NQ)?LSE[stat_base+q_start+q_off+2]:1e30f), lse3=((q_start+q_off+3<NQ)?LSE[stat_base+q_start+q_off+3]:1e30f);
            float del0=((q_start+q_off+0<NQ)?Delta[stat_base+q_start+q_off+0]:0.0f), del1=((q_start+q_off+1<NQ)?Delta[stat_base+q_start+q_off+1]:0.0f), del2=((q_start+q_off+2<NQ)?Delta[stat_base+q_start+q_off+2]:0.0f), del3=((q_start+q_off+3<NQ)?Delta[stat_base+q_start+q_off+3]:0.0f);
            #pragma unroll
            for (int i = 0; i < R; ++i) {
                int kc = k_start + k_off + i;
                auto ok = [&](int qr) -> bool {
                    if (kc >= NK || qr >= NQ) return false;
                    if constexpr (CAUSAL) if(kc>qr)return false;
                    if constexpr(WINDOW) return rdna2_window_ok_v03(qr,kc,seq);
                    return true;
                };
                float p0 = ok(q_start+q_off+0) ? bwd_fast_exp2(st[i][0] * sm_scale_log2e - lse0) : 0.0f;
                float p1 = ok(q_start+q_off+1) ? bwd_fast_exp2(st[i][1] * sm_scale_log2e - lse1) : 0.0f;
                float p2 = ok(q_start+q_off+2) ? bwd_fast_exp2(st[i][2] * sm_scale_log2e - lse2) : 0.0f;
                float p3 = ok(q_start+q_off+3) ? bwd_fast_exp2(st[i][3] * sm_scale_log2e - lse3) : 0.0f;
                PT_s[k_off + i][tx * 2 + 0] = pack_h2(p0, p1);
                PT_s[k_off + i][tx * 2 + 1] = pack_h2(p2, p3);
                // Store unscaled dS^T directly into aliased bu.DST_s (ZERO dst[4][4] VGPRs!)
                bu.DST_s[k_off + i][tx * 2 + 0] = pack_h2(p0 * (dpt[i][0] - del0), p1 * (dpt[i][1] - del1));
                bu.DST_s[k_off + i][tx * 2 + 1] = pack_h2(p2 * (dpt[i][2] - del2), p3 * (dpt[i][3] - del3));
            }
            __syncthreads();
        }

        // 3. dV += P^T @ dO (reads PT_s + A_s; bu.DST_s stays untouched!)
        #pragma unroll
        for (int dh = 0; dh < D / 64; ++dh) {
            bwd3_load_rowpaired<THREADS>(A_s, dO + do_base, q_start, NQ, dos.s, dh * 64, tid);
            __syncthreads();

            const int ao = dh * 4;
            #pragma nounroll
            for (int k2 = 0; k2 < 32; ++k2) {
                half2_t w0=A_s[k2][q_off+0], w1=A_s[k2][q_off+1], w2=A_s[k2][q_off+2], w3=A_s[k2][q_off+3];
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i=0;i<R;++i) {
                    half2_t pi=PT_s[k_off+i][k2];
                    dv_acc[i][ao+0]=fdot2_f16(pi,w0,dv_acc[i][ao+0]); dv_acc[i][ao+1]=fdot2_f16(pi,w1,dv_acc[i][ao+1]); dv_acc[i][ao+2]=fdot2_f16(pi,w2,dv_acc[i][ao+2]); dv_acc[i][ao+3]=fdot2_f16(pi,w3,dv_acc[i][ao+3]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            __syncthreads();
        }

        // 4. dK += dS_unscaled^T @ Q (reads bu.DST_s directly, saves 1 __syncthreads() + 16 VGPRs!)
        #pragma unroll
        for (int dh = 0; dh < D / 64; ++dh) {
            bwd3_load_rowpaired<THREADS>(A_s, Q + q_base, q_start, NQ, qs.s, dh * 64, tid);
            __syncthreads();

            const int ao = dh * 4;
            #pragma nounroll
            for (int k2 = 0; k2 < 32; ++k2) {
                half2_t w0=A_s[k2][q_off+0], w1=A_s[k2][q_off+1], w2=A_s[k2][q_off+2], w3=A_s[k2][q_off+3];
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i=0;i<R;++i) {
                    half2_t pi=bu.DST_s[k_off+i][k2];
                    dk_acc[i][ao+0]=fdot2_f16(pi,w0,dk_acc[i][ao+0]); dk_acc[i][ao+1]=fdot2_f16(pi,w1,dk_acc[i][ao+1]); dk_acc[i][ao+2]=fdot2_f16(pi,w2,dk_acc[i][ao+2]); dk_acc[i][ao+3]=fdot2_f16(pi,w3,dk_acc[i][ao+3]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            __syncthreads();
        }
    }

    }
    // Epilogue: multiply deferred sm_scale onto dk_acc in FP32 before FP16 store!
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        int gk = k_start + k_off + i;
        if (gk >= NK) continue;
        __half* dk_row = dK + dk_base + static_cast<size_t>(gk) * dks.s;
        __half* dv_row = dV + dv_base + static_cast<size_t>(gk) * dvs.s;
        #pragma unroll
        for (int dh = 0; dh < D / 64; ++dh) {
            int ao = dh * 4;
            int col = dh * 64 + q_off;
            *reinterpret_cast<__half2*>(dk_row + col + 0) = __floats2half2_rn(dk_acc[i][ao+0] * sm_scale, dk_acc[i][ao+1] * sm_scale);
            *reinterpret_cast<__half2*>(dk_row + col + 2) = __floats2half2_rn(dk_acc[i][ao+2] * sm_scale, dk_acc[i][ao+3] * sm_scale);
            *reinterpret_cast<__half2*>(dv_row + col + 0) = __floats2half2_rn(dv_acc[i][ao+0], dv_acc[i][ao+1]);
            *reinterpret_cast<__half2*>(dv_row + col + 2) = __floats2half2_rn(dv_acc[i][ao+2], dv_acc[i][ao+3]);
        }
    }
}


struct Bwd3Prefetch { int4 v[4]; };
__device__ __forceinline__ Bwd3Prefetch bwd3_prefetch_next64(
    const __half* base,int start,int rows,size_t stride,int tid) {
    Bwd3Prefetch p;
    const int r=tid>>2,c=(tid&3)*16;
    #pragma unroll
    for(int rr=0;rr<2;++rr) {
        int gr=start+r+rr*32;
        const int4* src=reinterpret_cast<const int4*>(base+static_cast<size_t>(gr)*stride+64+c);
        p.v[rr*2+0]=gr<rows?src[0]:make_int4(0,0,0,0);
        p.v[rr*2+1]=gr<rows?src[1]:make_int4(0,0,0,0);
    }
    return p;
}
__device__ __forceinline__ void bwd3_store_next64(half2_t(&dst)[32][68],Bwd3Prefetch p,int tid) {
    const int r=tid>>2,c=(tid&3)*8;
    #pragma unroll
    for(int rr=0;rr<2;++rr)
        #pragma unroll
        for(int vv=0;vv<2;++vv) {
            const half2_t* h=reinterpret_cast<const half2_t*>(&p.v[rr*2+vv]);
            #pragma unroll
            for(int j=0;j<4;++j)dst[c+vv*4+j][r+rr*32]=h[j];
        }
}
template<int R>
__device__ __forceinline__ void bwd3_pipelined_score(
    half2_t(&A)[32][68],half2_t(&B)[32][68],
    const __half* ap,const __half* bp,int astart,int bstart,int na,int nb,
    size_t as,size_t bs,int tid,int ro,int co,float(&acc)[R][4]) {
    bwd3_load_transposed<64,128>(A,ap,astart,na,as,0,tid);
    bwd3_load_transposed<64,128>(B,bp,bstart,nb,bs,0,tid);
    __syncthreads();
    const Bwd3Prefetch a1=bwd3_prefetch_next64(ap,astart,na,as,tid);
    const Bwd3Prefetch b1=bwd3_prefetch_next64(bp,bstart,nb,bs,tid);
    __builtin_amdgcn_sched_barrier(0);
    #pragma nounroll
    for(int kk=0;kk<32;++kk) {
        half2_t b0=B[kk][co],b2=B[kk][co+2],b1v=B[kk][co+1],b3=B[kk][co+3];
        #pragma unroll
        for(int i=0;i<R;++i) {
            half2_t a=A[kk][ro+i];
            acc[i][0]=fdot2_f16(a,b0,acc[i][0]);acc[i][1]=fdot2_f16(a,b1v,acc[i][1]);
            acc[i][2]=fdot2_f16(a,b2,acc[i][2]);acc[i][3]=fdot2_f16(a,b3,acc[i][3]);
        }
        __builtin_amdgcn_sched_barrier(0);
    }
    __syncthreads();
    bwd3_store_next64(A,a1,tid);bwd3_store_next64(B,b1,tid);
    __syncthreads();
    #pragma nounroll
    for(int kk=0;kk<32;++kk) {
        half2_t b0=B[kk][co],b2=B[kk][co+2],b1v=B[kk][co+1],b3=B[kk][co+3];
        #pragma unroll
        for(int i=0;i<R;++i) {
            half2_t a=A[kk][ro+i];
            acc[i][0]=fdot2_f16(a,b0,acc[i][0]);acc[i][1]=fdot2_f16(a,b1v,acc[i][1]);
            acc[i][2]=fdot2_f16(a,b2,acc[i][2]);acc[i][3]=fdot2_f16(a,b3,acc[i][3]);
        }
        __builtin_amdgcn_sched_barrier(0);
    }
    __syncthreads();
}
template <int D, bool CAUSAL, int THREADS, int U, bool PIPE=false, bool PACKED=false, bool WINDOW=false>
__launch_bounds__(THREADS)
__global__ void fa2_bwd_dq_v3(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    const __half* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ Delta,
    __half* __restrict__ dQ,
    int NQ, int NK, float sm_scale, int Hq, int Hk,
    Bwd3Stride qs, Bwd3Stride ks, Bwd3Stride vs, Bwd3Stride dos, Bwd3Stride dqs, Rdna2SequenceV03 seq
) {
    constexpr int BM = 64, BN = 64;
    constexpr int R = BM / (THREADS / 16);
    constexpr int DC = D / 16;
    const float sm_scale_log2e = sm_scale * 1.4426950408889634f;

    const int qblk = CAUSAL ? static_cast<int>((gridDim.y - 1u) - blockIdx.y) : static_cast<int>(blockIdx.x);
    const int bh   = CAUSAL ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.y);
    const int b = bh / Hq, hq = bh % Hq, kh = hq / (Hq/Hk);
    int q0=0,k0=0;
    if constexpr(PACKED) {
        if(*seq.status!=0)return;
        q0=seq.cu_q[b];k0=seq.cu_k[b];
        NQ=seq.cu_q[b+1]-q0;NK=seq.cu_k[b+1]-k0;
        if(qblk*BM>=NQ)return;
    }
    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;

    const int q_start = qblk * BM;
    const size_t q_base = (PACKED ? static_cast<size_t>(q0)*qs.s : b*qs.b) + hq*qs.h;
    const size_t k_base = (PACKED ? static_cast<size_t>(k0)*ks.s : b*ks.b) + kh*ks.h;
    const size_t v_base = (PACKED ? static_cast<size_t>(k0)*vs.s : b*vs.b) + kh*vs.h;
    const size_t do_base = (PACKED ? static_cast<size_t>(q0)*dos.s : b*dos.b) + hq*dos.h;
    const size_t dq_base = (PACKED ? static_cast<size_t>(q0)*dqs.s : b*dqs.b) + hq*dqs.h;

    // Total LDS = 26,112 B (<= 32 KiB -> 2 WGs/CU!)
    __shared__ half2_t A_s[32][68];
    __shared__ half2_t B_s[32][68];
    __shared__ half2_t DS_s[64][34];

    const int q_off = ty * R;
    const int k_off = tx * 4;

    const size_t stat_base = PACKED ? static_cast<size_t>(hq)*seq.total_q+q0 : static_cast<size_t>(bh)*NQ;
    float lse_r[R], del_r[R];
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        int gr = q_start + q_off + i;
        lse_r[i] = (gr < NQ) ? LSE[stat_base + gr] : 1e30f;
        del_r[i] = (gr < NQ) ? Delta[stat_base + gr] : 0.0f;
    }

    float dq_acc[R][DC];
    #pragma unroll
    for (int i = 0; i < R; ++i)
        #pragma unroll
        for (int j = 0; j < DC; ++j) dq_acc[i][j] = 0.0f;

    int n_kblk = (NK + BN - 1) / BN;
    if constexpr (CAUSAL) {
        int max_k = min(NK, q_start + BM);
        n_kblk = (max_k + BN - 1) / BN;
    }

    int first_kblk=0;
    if constexpr(WINDOW) {
        if(seq.left>=0)first_kblk=max(0,q_start-seq.left)/BN;
        if(seq.right>=0)n_kblk=min(n_kblk,(min(NK,q_start+BM+seq.right)+BN-1)/BN);
    }
    for (int kb = first_kblk; kb < n_kblk; ++kb) {
        const int k_start = kb * BN;
        float s[R][4] = {};
        float dp[R][4] = {};

        if constexpr(PIPE) {
            bwd3_pipelined_score<R>(A_s,B_s,Q+q_base,K+k_base,q_start,k_start,NQ,NK,qs.s,ks.s,tid,q_off,k_off,s);
            bwd3_pipelined_score<R>(A_s,B_s,dO+do_base,V+v_base,q_start,k_start,NQ,NK,dos.s,vs.s,tid,q_off,k_off,dp);
        } else {
        #pragma unroll
        for (int dh = 0; dh < D / 64; ++dh) {
            bwd3_load_transposed<64, THREADS>(A_s, Q + q_base, q_start, NQ, qs.s, dh * 64, tid);
            bwd3_load_transposed<64, THREADS>(B_s, K + k_base, k_start, NK, ks.s, dh * 64, tid);
            __syncthreads();
            #pragma unroll U
            for (int kk = 0; kk < 32; ++kk) {
                half2_t b0=B_s[kk][k_off+0], b1=B_s[kk][k_off+1], b2=B_s[kk][k_off+2], b3=B_s[kk][k_off+3];
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int i=0;i<R;++i) {
                    half2_t ai=A_s[kk][q_off+i];
                    s[i][0]=fdot2_f16(ai,b0,s[i][0]); s[i][1]=fdot2_f16(ai,b1,s[i][1]); s[i][2]=fdot2_f16(ai,b2,s[i][2]); s[i][3]=fdot2_f16(ai,b3,s[i][3]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            __syncthreads();

            bwd3_load_transposed<64, THREADS>(A_s, dO + do_base, q_start, NQ, dos.s, dh * 64, tid);
            bwd3_load_transposed<64, THREADS>(B_s, V + v_base, k_start, NK, vs.s, dh * 64, tid);
            __syncthreads();
            #pragma unroll U
            for (int kk = 0; kk < 32; ++kk) {
                half2_t b0=B_s[kk][k_off+0], b1=B_s[kk][k_off+1], b2=B_s[kk][k_off+2], b3=B_s[kk][k_off+3];
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int i=0;i<R;++i) {
                    half2_t ai=A_s[kk][q_off+i];
                    dp[i][0]=fdot2_f16(ai,b0,dp[i][0]); dp[i][1]=fdot2_f16(ai,b1,dp[i][1]); dp[i][2]=fdot2_f16(ai,b2,dp[i][2]); dp[i][3]=fdot2_f16(ai,b3,dp[i][3]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            __syncthreads();
        }


        }
        // Compute unscaled dS = P * (dP - Delta) -> DS_s
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            int qr = q_start + q_off + i;
            auto ok = [&](int kc) -> bool {
                if (qr >= NQ || kc >= NK) return false;
                if constexpr (CAUSAL) if(kc>qr)return false;
                    if constexpr(WINDOW) return rdna2_window_ok_v03(qr,kc,seq);
                return true;
            };
            float p0 = ok(k_start+k_off+0) ? bwd_fast_exp2(s[i][0] * sm_scale_log2e - lse_r[i]) : 0.0f;
            float p1 = ok(k_start+k_off+1) ? bwd_fast_exp2(s[i][1] * sm_scale_log2e - lse_r[i]) : 0.0f;
            float p2 = ok(k_start+k_off+2) ? bwd_fast_exp2(s[i][2] * sm_scale_log2e - lse_r[i]) : 0.0f;
            float p3 = ok(k_start+k_off+3) ? bwd_fast_exp2(s[i][3] * sm_scale_log2e - lse_r[i]) : 0.0f;
            DS_s[q_off + i][tx * 2 + 0] = pack_h2(p0 * (dp[i][0] - del_r[i]), p1 * (dp[i][1] - del_r[i]));
            DS_s[q_off + i][tx * 2 + 1] = pack_h2(p2 * (dp[i][2] - del_r[i]), p3 * (dp[i][3] - del_r[i]));
        }
        __syncthreads();

        // dQ += dS_unscaled @ K
        #pragma unroll
        for (int dh = 0; dh < D / 64; ++dh) {
            bwd3_load_rowpaired<THREADS>(A_s, K + k_base, k_start, NK, ks.s, dh * 64, tid);
            __syncthreads();

            const int ao = dh * 4;
            #pragma unroll U
            for (int k2 = 0; k2 < 32; ++k2) {
                half2_t w0=A_s[k2][k_off+0], w1=A_s[k2][k_off+1], w2=A_s[k2][k_off+2], w3=A_s[k2][k_off+3];
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int i=0;i<R;++i) {
                    half2_t pi=DS_s[q_off+i][k2];
                    dq_acc[i][ao+0]=fdot2_f16(pi,w0,dq_acc[i][ao+0]); dq_acc[i][ao+1]=fdot2_f16(pi,w1,dq_acc[i][ao+1]); dq_acc[i][ao+2]=fdot2_f16(pi,w2,dq_acc[i][ao+2]); dq_acc[i][ao+3]=fdot2_f16(pi,w3,dq_acc[i][ao+3]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            __syncthreads();
        }
    }

    // Epilogue: deferred sm_scale multiplication in FP32
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        int gr = q_start + q_off + i;
        if (gr >= NQ) continue;
        __half* dq_row = dQ + dq_base + static_cast<size_t>(gr) * dqs.s;
        #pragma unroll
        for (int dh = 0; dh < D / 64; ++dh) {
            int ao = dh * 4;
            int col = dh * 64 + k_off;
            *reinterpret_cast<__half2*>(dq_row + col + 0) = __floats2half2_rn(dq_acc[i][ao+0] * sm_scale, dq_acc[i][ao+1] * sm_scale);
            *reinterpret_cast<__half2*>(dq_row + col + 2) = __floats2half2_rn(dq_acc[i][ao+2] * sm_scale, dq_acc[i][ao+3] * sm_scale);
        }
    }
}



// Variant 0 retains the smaller BN32 reference tile; variant 1 is the tuned default.
template<int D, bool CAUSAL, bool PACKED=false, bool WINDOW=false>
static int bwd3_launch(
    const __half* Q, const __half* K, const __half* V, const __half* O, const __half* dO,
    const float* LSE, float* Delta, __half* dQ, __half* dK, __half* dV,
    const int64_t* strides, int B, int Hq, int Hk, int NQ, int NK, int variant,
    float sm_scale, hipStream_t stream, Rdna2SequenceV03 seq={}) {
    Bwd3Stride qs=bwd3_stride(strides), ks=bwd3_stride(strides+3), vs=bwd3_stride(strides+6);
    Bwd3Stride os=bwd3_stride(strides+9), dos=bwd3_stride(strides+12), dqs=bwd3_stride(strides+15);
    Bwd3Stride dks=bwd3_stride(strides+18), dvs=bwd3_stride(strides+21);
    if((PACKED?seq.total_q:NQ)>0)hipLaunchKernelGGL((fa2_bwd_preprocess_v3<D,PACKED>),dim3(((PACKED?seq.total_q:NQ)+7)/8,PACKED?Hq:B*Hq),dim3(256),0,stream,O,dO,Delta,Hq,PACKED?seq.total_q:NQ,os,dos,seq);
    const dim3 dkdv32_grid = CAUSAL ? dim3(B*Hk, (NK+31)/32) : dim3((NK+31)/32, B*Hk);
    const dim3 dkdv64_grid = CAUSAL ? dim3(B*Hk, (NK+63)/64) : dim3((NK+63)/64, B*Hk);
    const dim3 dq64_grid   = CAUSAL ? dim3(B*Hq, (NQ+63)/64) : dim3((NQ+63)/64, B*Hq);
    if constexpr(D==128) {
        if(variant==0) {
            if(NK>0)hipLaunchKernelGGL((fa2_bwd_dkdv_v3<D,CAUSAL,false,128,32,PACKED,WINDOW>),dkdv32_grid,dim3(128),0,stream,Q,K,V,dO,LSE,Delta,dK,dV,NQ,NK,sm_scale,Hq,Hk,qs,ks,vs,dos,dks,dvs,seq);
        } else {
            if(NK>0)hipLaunchKernelGGL((fa2_bwd_dkdv_v3<D,CAUSAL,true,128,64,PACKED,WINDOW>),dkdv64_grid,dim3(128),0,stream,Q,K,V,dO,LSE,Delta,dK,dV,NQ,NK,sm_scale,Hq,Hk,qs,ks,vs,dos,dks,dvs,seq);
        }
        if(NQ>0)hipLaunchKernelGGL((fa2_bwd_dq_v3<D,CAUSAL,128,1,true,PACKED,WINDOW>),dq64_grid,dim3(128),0,stream,Q,K,V,dO,LSE,Delta,dQ,NQ,NK,sm_scale,Hq,Hk,qs,ks,vs,dos,dqs,seq);
    } else {
        if(NK>0)hipLaunchKernelGGL((fa2_bwd_dkdv_v3<D,CAUSAL,false,256,64,PACKED,WINDOW>),dkdv64_grid,dim3(256),0,stream,Q,K,V,dO,LSE,Delta,dK,dV,NQ,NK,sm_scale,Hq,Hk,qs,ks,vs,dos,dks,dvs,seq);
        if(NQ>0)hipLaunchKernelGGL((fa2_bwd_dq_v3<D,CAUSAL,256,1,false,PACKED,WINDOW>),dq64_grid,dim3(256),0,stream,Q,K,V,dO,LSE,Delta,dQ,NQ,NK,sm_scale,Hq,Hk,qs,ks,vs,dos,dqs,seq);
    }
    return static_cast<int>(hipGetLastError());
}

// Host strides array has 24 entries: q,k,v,o,do,dq,dk,dv, each (batch,head,sequence).
// Feature stride is 1, all outer strides are in elements and 16-byte aligned.
extern "C" int fa2_v3_bwd(
    const void* Q, const void* K, const void* V, const void* O, const void* dO,
    const float* LSE, float* Delta, void* dQ, void* dK, void* dV,
    const int64_t* strides, int B, int Hq, int Hk, int NQ, int NK, int D,
    int causal, int variant, float sm_scale, void* stream) {
    if(!Q||!K||!V||!O||!dO||!LSE||!Delta||!dQ||!dK||!dV||!strides) return -1;
    if(B<=0||Hq<=0||Hk<=0||Hq%Hk||NQ<=0||NK<=0||(D!=64&&D!=128)) return -2;
    if(causal && (((NQ+63)/64)>65535 || ((NK+31)/32)>65535)) return -2;
    if(variant<0||variant>1) return -3;
    for(int j=0;j<24;++j) if(strides[j]<0||(strides[j]&7)) return -4;
    const void* ptrs[]={Q,K,V,O,dO,dQ,dK,dV};
    for(const void* p:ptrs) if(reinterpret_cast<uintptr_t>(p)&15) return -5;
    hipStream_t st=static_cast<hipStream_t>(stream);
    #define BWD3_CALL(DIM,C) bwd3_launch<DIM,C>(static_cast<const __half*>(Q),static_cast<const __half*>(K),static_cast<const __half*>(V),static_cast<const __half*>(O),static_cast<const __half*>(dO),LSE,Delta,static_cast<__half*>(dQ),static_cast<__half*>(dK),static_cast<__half*>(dV),strides,B,Hq,Hk,NQ,NK,variant,sm_scale,st)
    if(D==64) return causal?BWD3_CALL(64,true):BWD3_CALL(64,false);
    return causal?BWD3_CALL(128,true):BWD3_CALL(128,false);
    #undef BWD3_CALL
}

extern "C" int fa2_v03_bwd(
    const void* Q,const void* K,const void* V,const void* O,const void* dO,
    const float* LSE,float* Delta,void* dQ,void* dK,void* dV,
    const int64_t* strides,int B,int Hq,int Hk,int NQ,int NK,int D,
    int causal,int variant,float sm_scale,void* stream,
    const int32_t* cu_q,const int32_t* cu_k,int32_t* status,
    int total_q,int total_k,int window_left,int window_right) {
    const bool packed=cu_q!=nullptr||cu_k!=nullptr;
    if(!strides)return -1;
    if(B<=0||Hq<=0||Hk<=0||Hq%Hk||static_cast<int64_t>(B)*Hq>65535||
       static_cast<int64_t>(B)*Hk>65535||(D!=64&&D!=128))return -2;
    if(NQ<0||NK<0||NQ>16777215||NK>16777215||variant<0||variant>1)return -3;
    if(window_left< -1||window_right< -1||window_left>16777215||window_right>16777215||
       !isfinite(sm_scale)||fabsf(sm_scale)>1.0e25f)return -4;
    if(causal&&(((NQ+63)/64)>65535||((NK+31)/32)>65535))return -5;
    for(int j=0;j<24;++j)if(strides[j]<0||(strides[j]&7))return -6;
    const void* ptrs[]={Q,K,V,O,dO,dQ,dK,dV};
    for(const void* p:ptrs)if(reinterpret_cast<uintptr_t>(p)&15)return -6;
    if(!packed) {
        if(NQ<=0||NK<=0||!Q||!K||!V||!O||!dO||!LSE||!Delta||!dQ||!dK||!dV)return -7;
    } else {
        if(!cu_q||!cu_k||!status||total_q<0||total_k<0||total_q>16777215||total_k>16777215)return -8;
        if(total_q>0&&(!Q||!O||!dO||!LSE||!Delta||!dQ))return -8;
        if(total_k>0&&(!K||!V||!dK||!dV))return -8;
        for(int t=0;t<8;++t) {
            const bool kv=t==1||t==2||t==6||t==7;
            if(strides[3*t+1]!=D||strides[3*t+2]!=static_cast<int64_t>(kv?Hk:Hq)*D)return -9;
        }
        const size_t nq=static_cast<size_t>(total_q)*Hq*D*2;
        const size_t nk=static_cast<size_t>(total_k)*Hk*D*2;
        const int rc=rdna2_validate_varlen_launch(cu_q,cu_k,B,total_q,total_k,NQ,NK,status,
            dQ,nq,dK,nk,dV,nk,nullptr,0,stream);
        if(rc)return rc;
    }
    Rdna2SequenceV03 seq{cu_q,cu_k,status,total_q,total_k,window_left,window_right};
    const bool window=window_left>=0||window_right>=0;
    hipStream_t st=static_cast<hipStream_t>(stream);
    #define R3_BWD(DIM,C,P,W) bwd3_launch<DIM,C,P,W>(static_cast<const __half*>(Q),static_cast<const __half*>(K),static_cast<const __half*>(V),static_cast<const __half*>(O),static_cast<const __half*>(dO),LSE,Delta,static_cast<__half*>(dQ),static_cast<__half*>(dK),static_cast<__half*>(dV),strides,B,Hq,Hk,NQ,NK,variant,sm_scale,st,seq)
    #define R3_BWD_TYPE(P,W) do{if(D==64)return causal?R3_BWD(64,true,P,W):R3_BWD(64,false,P,W);return causal?R3_BWD(128,true,P,W):R3_BWD(128,false,P,W);}while(0)
    if(packed){if(window){R3_BWD_TYPE(true,true);}R3_BWD_TYPE(true,false);}
    if(window){R3_BWD_TYPE(false,true);}R3_BWD_TYPE(false,false);
    #undef R3_BWD_TYPE
    #undef R3_BWD
}
