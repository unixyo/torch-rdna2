// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
#pragma once
#include <stdint.h>

// All strides are in half elements; channel stride must be one. Logical inputs
// are [N,C,D,H,W], stored NDHWC. The optional cache precedes x after pad_zero_t
// virtual zero frames. Padding pd/ph/pw is symmetric around this logical input.
struct rdna2_conv3d_v04_params {
    int n, ci, co, id, ih, iw, cache_t;
    int kt, kh, kw, od, oh, ow;
    int sd, sh, sw, pd, ph, pw, pad_zero_t;
    int64_t xs_n, xs_t, xs_h, xs_w;
    int64_t cs_n, cs_t, cs_h, cs_w;
    int64_t ws_o, ws_t, ws_h, ws_w;
    // 0: weight strides above; 1: packed [KT,KH,KW,CI/8,CO,8].
    int packed_weight;
    // 1: read a virtual nearest-neighbor 2x spatial image without materializing it.
    int upsample2x;
    // 0: fused FP32 residual; 1: half-rounded conv + plain residual.
    // 2/3/4: half-rounded conv + nearest2x residual (same/odd/row channel).
    int residual_mode;
};

#ifdef __cplusplus
extern "C" {
#endif
int rdna2_fp16_conv3d_v04(
    const void* x, const void* weight, const void* bias,
    const void* residual, const void* cache, void* y,
    const struct rdna2_conv3d_v04_params* params, void* stream);
#ifdef __cplusplus
}
#endif
