// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// v9 stride-3 polyphase input gather + direct-phase pack in one launch.
// Included after v8_polyphase_s3.hip. Purely linear; reuses its F(4,2) algebra.
#pragma once

namespace v9_poly_s3 {

__launch_bounds__(256)
__global__ void input_pack_fused(
    const __half* __restrict__ x, __half* __restrict__ V,
    __half* __restrict__ Xp0,
    int CI, int H, int HO, int Q, int tq, int nt, int nfull,
    uint32_t tq_mult, int tq_sh, uint32_t q_mult, int q_sh
) {
    const int n = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int ci = static_cast<int>(blockIdx.y);
    if (n >= nt) return;
    const int b = fast_div_u32(n, tq, tq_mult, tq_sh);
    const int rem = n - b * tq;
    const int tile = fast_div_u32(rem, Q, q_mult, q_sh);
    const int q = rem - tile * Q;
    const int t0 = 4 * tile;
    const size_t xb = (static_cast<size_t>(b) * CI + ci) * H * Q + q;

    float d0[5], d1[5], v0[5], v1[5];
    #pragma unroll
    for (int j = 0; j < 5; ++j) {
        const int h0 = 3 * (t0 + j) - 2;
        const int h1 = h0 + 1;
        d0[j] = (h0 >= 0 && h0 < H)
            ? __half2float(x[xb + static_cast<size_t>(h0) * Q]) : 0.0f;
        d1[j] = (h1 >= 0 && h1 < H)
            ? __half2float(x[xb + static_cast<size_t>(h1) * Q]) : 0.0f;
    }
    v8_poly_s3::f42_input(d0, v0);
    v8_poly_s3::f42_input(d1, v1);
    const size_t plane = static_cast<size_t>(2) * CI * nt;
    const size_t dst0 = static_cast<size_t>(ci) * nt + n;
    const size_t dst1 = dst0 + static_cast<size_t>(CI) * nt;
    #pragma unroll
    for (int a = 0; a < 5; ++a) {
        V[a * plane + dst0] = __float2half_rn(v0[a]);
        V[a * plane + dst1] = __float2half_rn(v1[a]);
    }

    // Tile-owned direct phase: exactly one writer per (ci,b,oh,q).
    // Nfull is not padded to 4*tiles, so the final tile cannot add products.
    const size_t direct_base = static_cast<size_t>(ci) * nfull
        + static_cast<size_t>(b) * HO * Q + q;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int oh = t0 + j;
        if (oh < HO) {
            const int h = 3 * oh;
            Xp0[direct_base + static_cast<size_t>(oh) * Q] = h < H
                ? x[xb + static_cast<size_t>(h) * Q] : __float2half(0.0f);
        }
    }
}

} // namespace v9_poly_s3

extern "C" int v9_poly_s3_input_pack_launch(
    const __half* x, __half* V, __half* Xp0,
    int B, int CI, int H, int Q, hipStream_t stream
) {
    v8_poly_s3::Geometry g;
    if (!x || !V || !Xp0 || CI <= 0 || !v8_poly_s3::geometry(B, H, Q, g)) return -1;
    const dim3 grid((static_cast<uint32_t>(g.nt) + 255u) / 256u, CI);
    if (!grid_ok(grid)) return -3;
    hipLaunchKernelGGL(v9_poly_s3::input_pack_fused, grid, dim3(256), 0, stream,
        x, V, Xp0, CI, H, g.HO, Q, g.tq, g.nt, g.nfull,
        g.tq_mult, g.tq_sh, g.q_mult, g.q_sh);
    return static_cast<int>(hipGetLastError());
}
