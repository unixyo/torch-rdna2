// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
#pragma once
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
int rdna2_sdpa_v03_fwd_launch(
    const void* Q,size_t q_sb,size_t q_sh,size_t q_ss,
    const void* K,size_t k_sb,size_t k_sh,size_t k_ss,
    const void* V,size_t v_sb,size_t v_sh,size_t v_ss,
    void* O,size_t o_sb,size_t o_sh,size_t o_ss,float* LSE,
    int B,int Hq,int Hk,int NQ,int NK,int D,int io_dtype,int causal,float sm_scale,void* stream,
    const int32_t* cu_q,const int32_t* cu_k,int32_t* status,
    int total_q,int total_k,int window_left,int window_right);
int fa2_v03_bwd(
    const void* Q,const void* K,const void* V,const void* O,const void* dO,
    const float* LSE,float* Delta,void* dQ,void* dK,void* dV,
    const int64_t* strides,int B,int Hq,int Hk,int NQ,int NK,int D,
    int causal,int variant,float sm_scale,void* stream,
    const int32_t* cu_q,const int32_t* cu_k,int32_t* status,
    int total_q,int total_k,int window_left,int window_right);
int rdna2_head_rmsnorm_rope_launch(
    void* Q,void* K,const void* QG,const void* KG,const float* F,
    const int64_t* strides,int B,int S,int Hq,int Hk,int D,int io,
    int qgd,int kgd,int rot,float eps,void* stream);
#ifdef __cplusplus
}
#endif
