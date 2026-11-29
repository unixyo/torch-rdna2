// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
//
// Common RDNA2 (gfx1030;gfx1031;gfx1032) Wave32 device intrinsics and helpers.
// Rules empirically verified on RX 6900 XT (Ubuntu ROCm 10 / Clang 22.1.8):
//   - Prefer v_dot2c_f32_f16 (FP16->FP32) and v_dot4c_i32_i8 (INT8->INT32).
//   - NEVER use unguarded global_load_lds on Clang 22 (dual-offset folding bug).
//   - raw_ptr_buffer_load_lds requires GFX10 flags=0x31014000 (NOT CDNA 0x00020000)
//     and 4-byte aligned M0; size must be 1, 2, or 4 bytes.
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

namespace rdna2_isa {

typedef float f32x2_t __attribute__((ext_vector_type(2)));
typedef __fp16 fp16x2_t __attribute__((ext_vector_type(2)));
typedef int32_t i32x4_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float fdot2_f16(__half2 a, __half2 b, float c) {
    union { __half2 h; fp16x2_t v; } ua{a}, ub{b};
    return __builtin_amdgcn_fdot2(ua.v, ub.v, c, false);
}

__device__ __forceinline__ int32_t sdot4_i8(int32_t a, int32_t b, int32_t c) {
    return __builtin_amdgcn_sdot4(a, b, c, false);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

// Wave32 DPP row_shl / quad_perm reductions for 16-lane sub-groups (zero LDS!)
__device__ __forceinline__ float dpp_max16(float v) {
    // 16-lane butterfly inside each half-wave (lanes 0..15 and 16..31)
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    return v;
}

__device__ __forceinline__ float dpp_sum16(float v) {
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 8, 32);
    return v;
}

// GFX10 raw buffer resource descriptor (flags=0x31014000, OOB_SELECT=3).
// Legacy CDNA flags=0x00020000 silently write zeros on GFX10!
__device__ __forceinline__ i32x4_t make_gfx10_buffer_rsrc(const void* ptr, uint32_t num_bytes) {
    uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    i32x4_t rsrc;
    rsrc[0] = static_cast<int32_t>(addr & 0xffffffffull);
    rsrc[1] = static_cast<int32_t>((addr >> 32) & 0xffffull);
    rsrc[2] = static_cast<int32_t>(num_bytes);
    rsrc[3] = static_cast<int32_t>(0x31014000u);
    return rsrc;
}

} // namespace rdna2_isa
