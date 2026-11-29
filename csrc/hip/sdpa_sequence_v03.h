// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
#pragma once
#include <stdint.h>
#include <stddef.h>

// Internal kernel metadata. Public exports retain plain C pointer/int arguments.
struct Rdna2SequenceV03 {
    const int32_t* cu_q = nullptr;
    const int32_t* cu_k = nullptr;
    const int32_t* status = nullptr;
    int total_q = 0;
    int total_k = 0;
    int left = -1;
    int right = -1;
};

__device__ __forceinline__ bool rdna2_window_ok_v03(int q,int k,Rdna2SequenceV03 s) {
    return (s.left < 0 || k >= q-s.left) && (s.right < 0 || k <= q+s.right);
}

extern "C" int rdna2_validate_varlen_launch(
    const int32_t* cu_q,const int32_t* cu_k,int B,int total_q,int total_k,
    int max_q,int max_k,int32_t* status,
    void* zero0,size_t bytes0,void* zero1,size_t bytes1,void* zero2,size_t bytes2,
    float* lse,size_t lse_count,void* stream);
