// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Contiguous NDHWC/NHWC rows. FP16 input/gamma/bias/output; scale is FP32.
// All FP16 rounding boundaries of Wan RMS_norm are retained. No workspace.
int rdna2_causal_vae_norm_v04(
    const void* x, const void* gamma, const void* bias, void* y,
    int64_t rows, int channels, float scale, int do_silu, void* stream);
#ifdef __cplusplus
}
#endif
