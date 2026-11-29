// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
//
// Pure C-ABI declarations for librdna2_kernels.so.
// Intentionally free of HIP/ROCm/PyTorch headers so host g++ bindings compile
// cleanly without rocthrust-dev or hipcc.
#pragma once

#include <stddef.h>
#include <stdint.h>
#include "rdna2_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// 1. SDPA v2 (Clean-Room MIT D=64/128 Flash Fwd: zero-copy BSHD/BHSD, GQA, causal, optional LSE)
// ---------------------------------------------------------------------------
int rdna2_sdpa_v2_fwd_launch(
    const void* Q, size_t q_sb, size_t q_sh, size_t q_ss,
    const void* K, size_t k_sb, size_t k_sh, size_t k_ss,
    const void* V, size_t v_sb, size_t v_sh, size_t v_ss,
    void* O,       size_t o_sb, size_t o_sh, size_t o_ss,
    float* LSE,
    int B, int Hq, int Hk, int NQ, int NK, int D,
    int io_dtype, int causal, float sm_scale, void* stream
);

// ---------------------------------------------------------------------------

int rdna2_sdpa_v2_masked_fwd_launch(
    const void* Q, size_t q_sb, size_t q_sh, size_t q_ss,
    const void* K, size_t k_sb, size_t k_sh, size_t k_ss,
    const void* V, size_t v_sb, size_t v_sh, size_t v_ss,
    void* O, size_t o_sb, size_t o_sh, size_t o_ss, float* LSE,
    int B, int Hq, int Hk, int NQ, int NK, int D,
    int io_dtype, int causal, float sm_scale, void* stream,
    const void* mask, int mask_dtype, size_t m_sb, size_t m_sh, size_t m_sq, size_t m_sk
);

int fa2_v3_bwd(
    const void* Q, const void* K, const void* V, const void* O, const void* dO,
    const float* LSE, float* Delta, void* dQ, void* dK, void* dV,
    const int64_t* strides, int B, int Hq, int Hk, int NQ, int NK, int D,
    int causal, int variant, float sm_scale, void* stream
);

int rdna2_block_sparse_sage_v3_launch(
    const void* q, const void* k, const void* v,
    const int32_t* lut, const int32_t* valid_block_num,
    int8_t* qq, int8_t* kq, float* qs, float* ks, float* kmean, void* out,
    int BH, int NQ, int NK, int lut_capacity, int lut_per_head,
    float pvthreshd, float scale, void* stream
);

// 2. Universal 0-Spill FlashAttention-2 Backward (and contiguous Fwd reference)
// ---------------------------------------------------------------------------
int fa2_v2_fwd(
    const void* Q, const void* K, const void* V,
    void* O, float* LSE,
    int BH, int NQ, int NK, int D, int causal, float sm_scale, void* stream
);

int fa2_v2_bwd(
    const void* Q, const void* K, const void* V,
    const void* O, const void* dO, const float* LSE, float* Delta,
    void* dQ, void* dK, void* dV,
    int BH, int NQ, int NK, int D, int causal, int split_st_dpt, float sm_scale, void* stream
);

// ---------------------------------------------------------------------------
// 3. Long D=64 #1 (Idol Flash & Sage) + Audio Single-Tile / Asymmetric PoPE (128/64)
// ---------------------------------------------------------------------------
int rdna2_idol_flash_d64_v3_strided_launch(
    const void* Q, size_t q_sb, size_t q_sh, size_t q_ss,
    const void* K, size_t k_sb, size_t k_sh, size_t k_ss,
    const void* V, size_t v_sb, size_t v_sh, size_t v_ss, int kv_already_hnd_f16,
    void* K_scratch, void* V_scratch,
    void* O, size_t o_sb, size_t o_sh, size_t o_ss,
    int B, int H, int NQ, int NK, int io_dtype, float sm_scale, void* stream
);

int rdna2_idol_sage_d64_v3_strided_launch(
    const void* Q, size_t q_sb, size_t q_sh, size_t q_ss,
    const void* K, size_t k_sb, size_t k_sh, size_t k_ss,
    const void* V, size_t v_sb, size_t v_sh, size_t v_ss, int v_already_hnd_f16,
    int8_t* Qq, int8_t* Kq, float* Qs, float* Ks, void* V_scratch,
    void* O, size_t o_sb, size_t o_sh, size_t o_ss,
    int B, int H, int NQ, int NK, int io_dtype, float sm_scale, void* stream
);

int seplab_flash_d64_fwd(
    const void* Q, const void* K, const void* V, void* O,
    int BH, int NQ, int NK, float sm_scale, int mode, void* stream
);

int seplab_flash_pope_d128qk_d64v_fwd(
    const void* Q_pope, const void* K_pope, const void* V, void* O,
    int BH, int NQ, int NK, float sm_scale, void* stream
);

// ---------------------------------------------------------------------------
// 4. Opt-In Approximate Sage v3 (INT8-QK, smooth_k=True) & Sage2 v4 (INT8-PV)
// ---------------------------------------------------------------------------
int rdna2_pack_kv_strided_f16_launch(
    const void* pref_k, const void* pref_v,
    size_t pk_sb, size_t pk_sh, size_t pk_ss,
    size_t pv_sb, size_t pv_sh, size_t pv_ss,
    const void* cur_k, const void* cur_v,
    size_t ck_sb, size_t ck_sh, size_t ck_ss,
    size_t cv_sb, size_t cv_sh, size_t cv_ss,
    void* dst_k, void* dst_v,
    int B, int H, int N_pref, int NK, int D, int pref_dtype, int cur_dtype, void* stream
);

int rdna2_sage_v3_strided_launch(
    const void* Q, size_t q_sb, size_t q_sh, size_t q_ss,
    const void* K_hnd, const void* V_hnd,
    int8_t* Qq, int8_t* Kq, float* Qs, float* Ks, float* Kmean,
    void* O, size_t o_sb, size_t o_sh, size_t o_ss,
    int B, int H, int NQ, int NK, int D, int io_dtype, int causal, float sm_scale, void* stream
);

int rdna2_sage2_v4_strided_launch(
    const void* Q, size_t q_sb, size_t q_sh, size_t q_ss,
    const void* K_hnd, const void* V_hnd,
    int8_t* Qq, int8_t* Kq, float* Qs, float* Ks, float* Kmean,
    int32_t* Vpack, float* Vscale, int32_t* Vsum, float* Vmean,
    void* O, size_t o_sb, size_t o_sh, size_t o_ss,
    int B, int H, int NQ, int NK, int D, int io_dtype, int causal, int center_k, float sm_scale, void* stream
);

// ---------------------------------------------------------------------------
// 5. Exact 0-ULP INT8 v_dot4 GEMM & Unlimited-K Native FP32/FP16/BF16 ConvRot256
// ---------------------------------------------------------------------------
int rdna2_int8_gemm_v4_tuned_launch(
    const int8_t* A, const int8_t* B, void* C,
    const float* sa, const float* sb,
    const float* bias, const float* residual, const float* residual_scale,
    int32_t* splitk_ws,
    int M, int N, int K,
    int scalar_b, int has_bias, int has_residual, int separate_fma,
    int out_dtype, int split_k, int candidate_id, void* stream
);

int rdna2_convrot256_quant_v2_launch(
    const void* X, int8_t* Y, float* S,
    int M, int K, int in_dtype, int act_mode, int do_convrot, void* stream
);

// ---------------------------------------------------------------------------
// 6. Norm, Activation, Audio Conv1d & Zero-Sync Exact FP64 AdamW
// ---------------------------------------------------------------------------
int rdna2_rmsnorm_fwd_launch(
    const void* X, const void* W, void* Y, float* RSTD,
    int M, int D, float eps, void* stream
);

int rdna2_rmsnorm_bwd_launch(
    const void* X, const void* W, const void* dY, const float* RSTD,
    void* dX, void* dW, float* dW_partial,
    int M, int D, int n_groups, void* stream
);

int rdna2_swiglu_fwd_launch(const void* X, void* Y, int M, int K, void* stream);
int rdna2_swiglu_bwd_launch(const void* X, const void* dY, void* dX, int M, int K, void* stream);

int seplab_l2norm_scale_fp16(
    const void* X, const float* gamma_f32_scaled, void* Y, int M, int D, void* stream
);

int rdna2_conv1d_fwd_launch(
    const void* X, const void* W, const void* BIAS, void* Y,
    int B, int CI, int CO, int TI, int TO, int R, int S, int D, int P, int G,
    int has_bias, void* stream
);

int rdna2_conv1d_dx_launch(
    const void* dY, const void* W, void* dX,
    int B, int CI, int CO, int TI, int TO, int R, int S, int D, int P, int G, void* stream
);

int rdna2_conv1d_dw_launch(
    const void* X, const void* dY, float* PART, void* DW,
    int B, int CI, int CO, int TI, int TO, int R, int S, int D, int P, int G, int split_t, void* stream
);

int rdna2_exact_adamw_launch(
    float** params, const float* const* grads, float** exp_avgs, float** exp_avg_sqs,
    const int64_t* sizes, const int64_t* offsets, const float* found_inf,
    int n_tensors, int64_t total_elems,
    double lr, double beta1, double beta2, double eps, double wd, int step, void* stream
);

#ifdef __cplusplus
} // extern "C"
#endif
