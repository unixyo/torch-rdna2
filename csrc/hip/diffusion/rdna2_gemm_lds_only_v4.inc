// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// Explicit opt-in ID10: exact P2 body with LDS-only workgroup synchronization.
// P2 and IDs0..9 are unchanged. Global operands are read-only during this kernel;
// output stores follow the final tile computation and are never read in-kernel.
// See experiments/v4_gemm/README.md for the address-space and compiler proof.
__device__ __forceinline__ void rdna2_lds_only_barrier_v4() {
    // Complete this wave's LDS stores/loads before all waves rendezvous.
    // The memory clobbers prohibit compiler motion across the rendezvous.
    // The builtin preserves convergence semantics known to LLVM.
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
}

template <bool SCALAR_B, bool HAS_BIAS, bool HAS_RESIDUAL, bool SEPARATE_FMA,
          int BK, int OUT_DTYPE, int KK_UNROLL = 1, bool LDS_SWIZZLE = false>
__attribute__((amdgpu_waves_per_eu(6, 8)))
__launch_bounds__(256)
__global__ void rdna2_sdot4_128x128_lds_only_v4(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    void* __restrict__ C_void,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    const float* __restrict__ bias,
    const float* __restrict__ residual,
    const float* __restrict__ residual_scale,
    int M, int N, int K
) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK4 = BK / 4;
    constexpr int K_CHUNKS = BK / 16;
    constexpr int STRIDE_A = BM + (LDS_SWIZZLE ? 0 : LDS_PAD);
    constexpr int STRIDE_B = BN + (LDS_SWIZZLE ? 0 : LDS_PAD);
    // XOR only permutes each LDS K row; the original row/value pairing and
    // increasing-K int32 accumulation order remain unchanged.
    auto lds_column = [](int row, int kk) {
        if constexpr (LDS_SWIZZLE) return row ^ ((kk >> 2) * (32 / K_CHUNKS));
        return row;
    };
    constexpr int GROUP_M = 8;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int pid = blockIdx.x;
    const int num_in_group = GROUP_M * num_n;
    const int group_id = pid / num_in_group;
    const int first_m = group_id * GROUP_M;
    const int group_size_m = min(num_m - first_m, GROUP_M);
    const int in_group = pid % num_in_group;
    const int bm = first_m + (in_group % group_size_m);
    const int bn = in_group / group_size_m;

    const int block_m = bm * BM;
    const int block_n = bn * BN;

    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;

    const int K16 = K >> 4;
    const int4* A4 = reinterpret_cast<const int4*>(A);
    const int4* B4 = reinterpret_cast<const int4*>(B);

    __shared__ int32_t As[2][BK4][STRIDE_A];
    __shared__ int32_t Bs[2][BK4][STRIDE_B];

    int32_t acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j] = 0;

    constexpr int LOADS_PER_THR = (BM * K_CHUNKS) / 256;
    const int load_row_base = tid / K_CHUNKS;
    const int load_kc = tid % K_CHUNKS;
    const int load_k4 = load_kc * 4;
    constexpr int ROW_STRIDE_LOAD = 256 / K_CHUNKS;

    int4 pa[LOADS_PER_THR], pb[LOADS_PER_THR];

    auto load_gmem = [&](int ks) {
        int k16 = ks * K_CHUNKS + load_kc;
        #pragma unroll
        for (int l = 0; l < LOADS_PER_THR; ++l) {
            int r = load_row_base + l * ROW_STRIDE_LOAD;
            int ga = block_m + r;
            int gb = block_n + r;
            pa[l] = (ga < M && k16 < K16) ? A4[static_cast<size_t>(ga) * K16 + k16] : make_int4(0,0,0,0);
            pb[l] = (gb < N && k16 < K16) ? B4[static_cast<size_t>(gb) * K16 + k16] : make_int4(0,0,0,0);
        }
    };

    auto store_lds = [&](int buf) {
        #pragma unroll
        for (int l = 0; l < LOADS_PER_THR; ++l) {
            int r = load_row_base + l * ROW_STRIDE_LOAD;
            As[buf][load_k4 + 0][lds_column(r, load_k4 + 0)] = pa[l].x;
            As[buf][load_k4 + 1][lds_column(r, load_k4 + 1)] = pa[l].y;
            As[buf][load_k4 + 2][lds_column(r, load_k4 + 2)] = pa[l].z;
            As[buf][load_k4 + 3][lds_column(r, load_k4 + 3)] = pa[l].w;
            Bs[buf][load_k4 + 0][lds_column(r, load_k4 + 0)] = pb[l].x;
            Bs[buf][load_k4 + 1][lds_column(r, load_k4 + 1)] = pb[l].y;
            Bs[buf][load_k4 + 2][lds_column(r, load_k4 + 2)] = pb[l].z;
            Bs[buf][load_k4 + 3][lds_column(r, load_k4 + 3)] = pb[l].w;
        }
    };

    const int num_k = K / BK;
    if (num_k == 0) return;

    load_gmem(0);
    store_lds(0);
    rdna2_lds_only_barrier_v4();

    const int a_off0 = ty * 4, a_off1 = ty * 4 + 64;
    const int b_off0 = tx * 4, b_off1 = tx * 4 + 64;

    int buf = 0;
    for (int ks = 0; ks < num_k; ++ks) {
        int next_buf = buf ^ 1;
        if (ks + 1 < num_k) load_gmem(ks + 1);
        __builtin_amdgcn_sched_barrier(0);

        // KK_UNROLL=1 retains the baseline disabled-unroll schedule; KK_UNROLL=4 folds (kk>>2) per group.
        #pragma unroll KK_UNROLL
        for (int kk = 0; kk < BK4; ++kk) {
            int4 av0 = *reinterpret_cast<const int4*>(&As[buf][kk][lds_column(a_off0, kk)]);
            int4 av1 = *reinterpret_cast<const int4*>(&As[buf][kk][lds_column(a_off1, kk)]);
            int4 bv0 = *reinterpret_cast<const int4*>(&Bs[buf][kk][lds_column(b_off0, kk)]);
            int4 bv1 = *reinterpret_cast<const int4*>(&Bs[buf][kk][lds_column(b_off1, kk)]);
            int32_t a[8] = {av0.x, av0.y, av0.z, av0.w, av1.x, av1.y, av1.z, av1.w};
            int32_t b[8] = {bv0.x, bv0.y, bv0.z, bv0.w, bv1.x, bv1.y, bv1.z, bv1.w};
            __builtin_amdgcn_sched_barrier(0);
            mma_8x8_sdot4(acc, a, b);
            __builtin_amdgcn_sched_barrier(0);
        }

        if (ks + 1 < num_k) {
            store_lds(next_buf);
            rdna2_lds_only_barrier_v4();
            buf = next_buf;
        }
    }

    float sa[8], sb[8], bv[8], rs[8];
    const int rows[8] = {
        block_m+a_off0+0, block_m+a_off0+1, block_m+a_off0+2, block_m+a_off0+3,
        block_m+a_off1+0, block_m+a_off1+1, block_m+a_off1+2, block_m+a_off1+3
    };
    const int cols[8] = {
        block_n+b_off0+0, block_n+b_off0+1, block_n+b_off0+2, block_n+b_off0+3,
        block_n+b_off1+0, block_n+b_off1+1, block_n+b_off1+2, block_n+b_off1+3
    };
    #pragma unroll
    for (int i = 0; i < 8; ++i) sa[i] = (rows[i] < M) ? scale_a[rows[i]] : 0.0f;
    float sb_s = SCALAR_B ? scale_b[0] : 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sb[j] = SCALAR_B ? sb_s : ((cols[j] < N) ? scale_b[cols[j]] : 0.0f);
        bv[j] = (HAS_BIAS && cols[j] < N) ? bias[cols[j]] : 0.0f;
        rs[j] = (HAS_RESIDUAL && cols[j] < N) ? residual_scale[cols[j]] : 0.0f;
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r = rows[i];
        if (r >= M) continue;
        const float* res_row = HAS_RESIDUAL ? (residual + static_cast<size_t>(r) * N) : nullptr;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            int c0 = cols[g * 4];
            if constexpr (OUT_DTYPE == 0) {
                float* c_row = static_cast<float*>(C_void) + static_cast<size_t>(r) * N;
                if ((c0 + 3 < N) && ((reinterpret_cast<uintptr_t>(c_row + c0) & 15) == 0)) {
                    float4 o4;
                    o4.x = apply_epi<SCALAR_B, HAS_BIAS, HAS_RESIDUAL, SEPARATE_FMA>(acc[i][g*4+0], sa[i], sb[g*4+0], bv[g*4+0], HAS_RESIDUAL?res_row[c0+0]:0.0f, rs[g*4+0]);
                    o4.y = apply_epi<SCALAR_B, HAS_BIAS, HAS_RESIDUAL, SEPARATE_FMA>(acc[i][g*4+1], sa[i], sb[g*4+1], bv[g*4+1], HAS_RESIDUAL?res_row[c0+1]:0.0f, rs[g*4+1]);
                    o4.z = apply_epi<SCALAR_B, HAS_BIAS, HAS_RESIDUAL, SEPARATE_FMA>(acc[i][g*4+2], sa[i], sb[g*4+2], bv[g*4+2], HAS_RESIDUAL?res_row[c0+2]:0.0f, rs[g*4+2]);
                    o4.w = apply_epi<SCALAR_B, HAS_BIAS, HAS_RESIDUAL, SEPARATE_FMA>(acc[i][g*4+3], sa[i], sb[g*4+3], bv[g*4+3], HAS_RESIDUAL?res_row[c0+3]:0.0f, rs[g*4+3]);
                    *reinterpret_cast<float4*>(c_row + c0) = o4;
                } else {
                    for (int jj = 0; jj < 4; ++jj) {
                        int c = c0 + jj;
                        if (c < N) c_row[c] = apply_epi<SCALAR_B, HAS_BIAS, HAS_RESIDUAL, SEPARATE_FMA>(acc[i][g*4+jj], sa[i], sb[g*4+jj], bv[g*4+jj], HAS_RESIDUAL?res_row[c]:0.0f, rs[g*4+jj]);
                    }
                }
            } else if constexpr (OUT_DTYPE == 1) {
                __half* c_row = static_cast<__half*>(C_void) + static_cast<size_t>(r) * N;
                for (int jj = 0; jj < 4; ++jj) {
                    int c = c0 + jj;
                    if (c < N) c_row[c] = __float2half(apply_epi<SCALAR_B, HAS_BIAS, HAS_RESIDUAL, SEPARATE_FMA>(acc[i][g*4+jj], sa[i], sb[g*4+jj], bv[g*4+jj], HAS_RESIDUAL?res_row[c]:0.0f, rs[g*4+jj]));
                }
            } else {
                uint16_t* c_row = static_cast<uint16_t*>(C_void) + static_cast<size_t>(r) * N;
                for (int jj = 0; jj < 4; ++jj) {
                    int c = c0 + jj;
                    if (c < N) c_row[c] = f32_to_bf16_rne(apply_epi<SCALAR_B, HAS_BIAS, HAS_RESIDUAL, SEPARATE_FMA>(acc[i][g*4+jj], sa[i], sb[g*4+jj], bv[g*4+jj], HAS_RESIDUAL?res_row[c]:0.0f, rs[g*4+jj]));
                }
            }
        }
    }
}

template <bool SB, bool HB, bool SF>
static inline void rdna2_dispatch_lds_only_v4(
    const int8_t* A, const int8_t* B, void* C,
    const float* sa, const float* sb, const float* bias,
    int M, int N, int K, hipStream_t stream
) {
    const int grid = static_cast<int>(((static_cast<int64_t>(M)+127)/128) *
                                     ((static_cast<int64_t>(N)+127)/128));
    // Exactly the P2 auto-dispatch whitelist, with the same 128x128 geometry.
    const bool use_swizzle4 =
        (M == 4964 && N == 24576 && K == 4096) ||
        (M == 4964 && N == 4096 && K == 12288) ||
        (M == 2400 && N == 4096 && K == 12288) ||
        (M == 1061 && N == 16384 && K == 3072) ||
        (M == 1061 && N == 9216 && K == 3072) ||
        (M == 1061 && N == 3072 && K == 3072) ||
        (M == 3493 && N == 16384 && K == 3072) ||
        (M == 3493 && N == 9216 && K == 3072) ||
        (M == 3493 && N == 3072 && K == 3072) ||
        (M == 3493 && N == 3072 && K == 8192);
    const bool use_pad_u2 =
        (M == 2400 && N == 24576 && K == 4096) ||
        (M == 2400 && N == 4096 && K == 4096) ||
        (M == 4964 && N == 4096 && K == 4096);
    if (use_swizzle4)
        hipLaunchKernelGGL((rdna2_sdot4_128x128_lds_only_v4<SB,HB,false,SF,64,0,4,true>),
            dim3(grid),dim3(256),0,stream,A,B,C,sa,sb,bias,nullptr,nullptr,M,N,K);
    else if (use_pad_u2)
        hipLaunchKernelGGL((rdna2_sdot4_128x128_lds_only_v4<SB,HB,false,SF,64,0,2,false>),
            dim3(grid),dim3(256),0,stream,A,B,C,sa,sb,bias,nullptr,nullptr,M,N,K);
    else
        hipLaunchKernelGGL((rdna2_sdot4_128x128_lds_only_v4<SB,HB,false,SF,64,0,1,false>),
            dim3(grid),dim3(256),0,stream,A,B,C,sa,sb,bias,nullptr,nullptr,M,N,K);
}
