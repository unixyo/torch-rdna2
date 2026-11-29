// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// v4 opt-in exact INT8 GEMM candidates. Included after the P2 implementation.
// No P2 body, arithmetic helper, dispatch rule, or default entry point changes.
template<int RI, int CI>
__device__ __forceinline__ void rdna2_mma4_v4(
    int32_t acc[8][8], const int4& av, const int4& bv
) {
    const int32_t a[4] = {av.x, av.y, av.z, av.w};
    const int32_t b[4] = {bv.x, bv.y, bv.z, bv.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[RI+i][CI+j] = sdot4_i8(a[i], b[j], acc[RI+i][CI+j]);
    }
}

template <bool SCALAR_B, bool HAS_BIAS, bool HAS_RESIDUAL, bool SEPARATE_FMA,
          int PIPELINE, bool LDS_SWIZZLE>
__attribute__((amdgpu_waves_per_eu(4, 8)))
__launch_bounds__(256)
__global__ void rdna2_sdot4_128x128_prefetch_v4(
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
    constexpr int BK = 64;
    constexpr int OUT_DTYPE = 0;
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
    __syncthreads();

    const int a_off0 = ty * 4, a_off1 = ty * 4 + 64;
    const int b_off0 = tx * 4, b_off1 = tx * 4 + 64;

    int buf = 0;
    for (int ks = 0; ks < num_k; ++ks) {
        int next_buf = buf ^ 1;
        if (ks + 1 < num_k) load_gmem(ks + 1);
        __builtin_amdgcn_sched_barrier(0);

        // The FP32 epilogue and per-accumulator K ordering are unchanged.
        // Moving the next LDS read before independent dot work creates latency
        // overlap; the rolling variant reuses dead operand slots instead of
        // keeping two complete 16-register fragments live.
        auto load_a0 = [&](int kk) { return *reinterpret_cast<const int4*>(&As[buf][kk][lds_column(a_off0, kk)]); };
        auto load_a1 = [&](int kk) { return *reinterpret_cast<const int4*>(&As[buf][kk][lds_column(a_off1, kk)]); };
        auto load_b0 = [&](int kk) { return *reinterpret_cast<const int4*>(&Bs[buf][kk][lds_column(b_off0, kk)]); };
        auto load_b1 = [&](int kk) { return *reinterpret_cast<const int4*>(&Bs[buf][kk][lds_column(b_off1, kk)]); };
        int4 av0 = load_a0(0), av1 = load_a1(0);
        int4 bv0 = load_b0(0), bv1 = load_b1(0);
        #pragma unroll 1
        for (int kk = 1; kk < BK4; ++kk) {
            if constexpr (PIPELINE == 0) {
                const int4 na0 = load_a0(kk), na1 = load_a1(kk);
                const int4 nb0 = load_b0(kk), nb1 = load_b1(kk);
                __builtin_amdgcn_sched_barrier(0);
                rdna2_mma4_v4<0,0>(acc, av0, bv0);
                rdna2_mma4_v4<0,4>(acc, av0, bv1);
                rdna2_mma4_v4<4,0>(acc, av1, bv0);
                rdna2_mma4_v4<4,4>(acc, av1, bv1);
                __builtin_amdgcn_sched_barrier(0);
                av0 = na0; av1 = na1; bv0 = nb0; bv1 = nb1;
            } else {
                rdna2_mma4_v4<0,0>(acc, av0, bv0);
                rdna2_mma4_v4<0,4>(acc, av0, bv1);
                __builtin_amdgcn_sched_barrier(0);
                av0 = load_a0(kk);
                __builtin_amdgcn_sched_barrier(0);
                rdna2_mma4_v4<4,0>(acc, av1, bv0);
                __builtin_amdgcn_sched_barrier(0);
                bv0 = load_b0(kk);
                __builtin_amdgcn_sched_barrier(0);
                rdna2_mma4_v4<4,4>(acc, av1, bv1);
                __builtin_amdgcn_sched_barrier(0);
                av1 = load_a1(kk); bv1 = load_b1(kk);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        rdna2_mma4_v4<0,0>(acc, av0, bv0);
        rdna2_mma4_v4<0,4>(acc, av0, bv1);
        rdna2_mma4_v4<4,0>(acc, av1, bv0);
        rdna2_mma4_v4<4,4>(acc, av1, bv1);
        __builtin_amdgcn_sched_barrier(0);

        if (ks + 1 < num_k) {
            store_lds(next_buf);
            __syncthreads();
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


#include "rdna2_gemm_wide_v4.inc"
#include "rdna2_gemm_lds_only_v4.inc"

extern "C" int rdna2_int8_gemm_v4_tuned_launch(
    const int8_t* A, const int8_t* B, void* C,
    const float* sa, const float* sb,
    const float* bias, const float* residual, const float* residual_scale,
    int32_t* splitk_ws,
    int M, int N, int K,
    int scalar_b, int has_bias, int has_residual, int separate_fma,
    int out_dtype, int split_k,
    int candidate_id, // 0=P2, 1..4=prefetch; 5/6=M256xN128, 7/8=M128xN256, 9=M256xN256, 10=P2 LDS-only barrier
    hipStream_t stream
) {
    if (candidate_id < 0 || candidate_id > 10) return -2;
    if (!A || !B || !C || !sa || !sb || M <= 0 || N <= 0 || M > 2147483392 || N > 2147483392 || K <= 0 || K > 131071 || K % 32 != 0) return -1;
    if ((reinterpret_cast<uintptr_t>(A) & 15) || (reinterpret_cast<uintptr_t>(B) & 15)) return -4;
    if (has_bias && !bias) return -1;
    if (has_residual && (!residual || !residual_scale)) return -1;
    const int64_t grid64 = ((static_cast<int64_t>(M) + 127) / 128) * ((static_cast<int64_t>(N) + 127) / 128);
    if (grid64 <= 0 || grid64 > 16777215) return -1;
    // Inactive/unmeasured families keep the complete P2 route.
    if (candidate_id == 0 || K % 64 != 0 || out_dtype != 0 || has_residual || split_k > 1)
        return rdna2_int8_gemm_launch(A, B, C, sa, sb, bias, residual, residual_scale, splitk_ws,
            M, N, K, scalar_b, has_bias, has_residual, separate_fma, out_dtype, split_k, stream);
    // Wide tiles round M/N independently and launch more threads per workgroup.
    // P2's 256-thread grid bound alone does not cover those rounded tail groups.
    // Earlier M/N <= INT_MAX-255 also keeps every kernel's tile+tail int safe.
    if (candidate_id >= 5 && candidate_id <= 9) {
        const int tile_m = (candidate_id <= 6 || candidate_id == 9) ? 256 : 128;
        const int tile_n = candidate_id >= 7 ? 256 : 128;
        const int threads = tile_m * tile_n / 64;
        const int64_t wide_grid64 =
            ((static_cast<int64_t>(M) + tile_m - 1) / tile_m) *
            ((static_cast<int64_t>(N) + tile_n - 1) / tile_n);
        if (wide_grid64 <= 0 || wide_grid64 > static_cast<int64_t>(UINT32_MAX) / threads)
            return -1;
    }
    const int grid = static_cast<int>(grid64);
    auto launch = [&](auto sb_c, auto hb_c, auto sf_c) {
        constexpr bool SB = decltype(sb_c)::value;
        constexpr bool HB = decltype(hb_c)::value;
        constexpr bool SF = decltype(sf_c)::value;
        if (candidate_id == 10) {
            rdna2_dispatch_lds_only_v4<SB,HB,SF>(A,B,C,sa,sb,bias,M,N,K,stream);
            return;
        }
        if (candidate_id >= 5) {
            rdna2_dispatch_wide_v4<SB,HB,SF>(A,B,C,sa,sb,bias,M,N,K,candidate_id,stream);
            return;
        }
        if (candidate_id == 1)
            hipLaunchKernelGGL((rdna2_sdot4_128x128_prefetch_v4<SB,HB,false,SF,0,true>),
                dim3(grid), dim3(256), 0, stream, A,B,C,sa,sb,bias,residual,residual_scale,M,N,K);
        else if (candidate_id == 2)
            hipLaunchKernelGGL((rdna2_sdot4_128x128_prefetch_v4<SB,HB,false,SF,1,true>),
                dim3(grid), dim3(256), 0, stream, A,B,C,sa,sb,bias,residual,residual_scale,M,N,K);
        else if (candidate_id == 3)
            hipLaunchKernelGGL((rdna2_sdot4_128x128_prefetch_v4<SB,HB,false,SF,0,false>),
                dim3(grid), dim3(256), 0, stream, A,B,C,sa,sb,bias,residual,residual_scale,M,N,K);
        else
            hipLaunchKernelGGL((rdna2_sdot4_128x128_prefetch_v4<SB,HB,false,SF,1,false>),
                dim3(grid), dim3(256), 0, stream, A,B,C,sa,sb,bias,residual,residual_scale,M,N,K);
    };
    if (!scalar_b && !has_bias && !separate_fma) launch(std::false_type{},std::false_type{},std::false_type{});
    else if (!scalar_b && !has_bias && separate_fma) launch(std::false_type{},std::false_type{},std::true_type{});
    else if (!scalar_b && has_bias && !separate_fma) launch(std::false_type{},std::true_type{},std::false_type{});
    else if (!scalar_b && has_bias && separate_fma) launch(std::false_type{},std::true_type{},std::true_type{});
    else if (scalar_b && !has_bias && !separate_fma) launch(std::true_type{},std::false_type{},std::false_type{});
    else if (scalar_b && !has_bias && separate_fma) launch(std::true_type{},std::false_type{},std::true_type{});
    else if (scalar_b && has_bias && !separate_fma) launch(std::true_type{},std::true_type{},std::false_type{});
    else launch(std::true_type{},std::true_type{},std::true_type{});
    return static_cast<int>(hipGetLastError());
}
