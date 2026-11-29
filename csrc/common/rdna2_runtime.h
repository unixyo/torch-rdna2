// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
//
// Host-side 2-Tier RDNA2 (Universal gfx103x vs Flagship 80-CU gfx1030) detector.
// Uses lazy dlopen("libhsa-runtime64.so.1", RTLD_LAZY | RTLD_NOLOAD) so that
// librdna2_kernels.so has ZERO hard ELF DT_NEEDED dependency on libhsa-runtime64.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct rdna2_device_profile_t {
    int device_index;
    char arch[32];
    int reported_multiprocessors;
    int physical_compute_units;
    int cooperative_compute_units;
    int cu_per_multiprocessor;
    int cu_count_verified;
    int is_rdna2;
    int is_flagship_80cu;
    uint64_t shared_mem_per_block;
    uint64_t shared_mem_per_multiprocessor;
    uint64_t total_global_bytes;
    int hip_runtime_version;
} rdna2_device_profile_t;

int rdna2_runtime_get_profile(int device_index, rdna2_device_profile_t* out);

#ifdef __cplusplus
} // extern "C"
#endif
