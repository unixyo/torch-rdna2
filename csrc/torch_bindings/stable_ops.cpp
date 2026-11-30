// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
//
// Host-only PyTorch Stable ABI (torch/csrc/stable) + CPython abi3 extension.
// MUST be compiled with host g++ (NEVER hipcc!) so <torch/csrc/stable/*>
// never pulls <thrust/complex.h> on ROCm 10.
// One compiled _C.abi3.so + librdna2_kernels.so runs unchanged on both
// PyTorch 2.11+rocm10.0 and PyTorch 2.12+rocm10.2.

#ifndef Py_LIMITED_API
#define Py_LIMITED_API 0x030a0000
#endif
#ifndef TORCH_TARGET_VERSION
#define TORCH_TARGET_VERSION 0x020a000000000000ULL
#endif

#include <Python.h>
#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>

#include <cstdint>
#include <optional>
#include <string>
#include <stdexcept>
#include "causal_conv3d_v04.h"
#include "causal_vae_aux_v04.h"
#include <cmath>

#include "rdna2_kernels.h"
#include "mission3_api.h"

namespace {

using StableTensor = torch::stable::Tensor;
using ScalarType = torch::headeronly::ScalarType;

inline void* current_hip_stream(const StableTensor& t) {
    int32_t dev = t.get_device_index();
    void* stream = nullptr;
    TORCH_ERROR_CODE_CHECK(aoti_torch_get_current_cuda_stream(dev, &stream));
    return stream;
}

inline int scalar_type_to_io_code(ScalarType st) {
    if (st == ScalarType::Float) return 0;
    if (st == ScalarType::Half) return 1;
    if (st == ScalarType::BFloat16) return 2;
    return -1;
}

inline ScalarType tensor_scalar_type(const StableTensor& t) {
    int32_t dt = 0;
    TORCH_ERROR_CODE_CHECK(aoti_torch_get_dtype(t.get(), &dt));
    return torch::stable::detail::to<ScalarType>(static_cast<StableIValue>(dt));
}

inline bool same_cuda_dev(const StableTensor& t, int32_t dev) {
    return t.is_cuda() && t.get_device_index() == dev;
}

inline bool valid_i32_pos(int64_t v, int64_t hi = 16777215) {
    return v > 0 && v <= hi;
}

inline bool strides_nonneg_4d(const StableTensor& t) {
    const auto st = t.strides();
    return st[0] >= 0 && st[1] >= 0 && st[2] >= 0 && st[3] == 1;
}

// ---------------------------------------------------------------------------
// 1. Clean-Room MIT SDPA v2 Forward (zero-copy BSHD/BHSD, GQA, causal, optional LSE)
// ---------------------------------------------------------------------------
int64_t op_sdpa_v2_fwd(
    const StableTensor& q,
    const StableTensor& k,
    const StableTensor& v,
    const StableTensor& out,
    const std::optional<StableTensor>& lse,
    bool causal,
    double scale
) {
    if (!q.is_cuda() || !k.is_cuda() || !v.is_cuda() || !out.is_cuda()) return -10;
    const int32_t dev = q.get_device_index();
    if (!same_cuda_dev(k, dev) || !same_cuda_dev(v, dev) || !same_cuda_dev(out, dev)) return -10;
    if (q.dim() != 4 || k.dim() != 4 || v.dim() != 4 || out.dim() != 4) return -11;
    if (!strides_nonneg_4d(q) || !strides_nonneg_4d(k) || !strides_nonneg_4d(v) || !strides_nonneg_4d(out)) return -12;
    const auto qs = q.sizes(), ks = k.sizes(), vs = v.sizes(), os = out.sizes();
    const auto qst = q.strides(), kst = k.strides(), vst = v.strides(), ost = out.strides();
    const int64_t B = qs[0], Hq = qs[1], NQ = qs[2], D = qs[3];
    const int64_t Hk = ks[1], NK = ks[2];
    if (!valid_i32_pos(B, 65535) || !valid_i32_pos(Hq, 65535) || !valid_i32_pos(Hk, 65535) ||
        !valid_i32_pos(NQ) || !valid_i32_pos(NK) || (D != 64 && D != 128 && D != 256) || (Hq % Hk) != 0) return -13;
    if (ks[0] != B || vs[0] != B || os[0] != B) return -13;
    if (vs[1] != Hk || vs[2] != NK || ks[3] != D || vs[3] != D) return -13;
    if (os[1] != Hq || os[2] != NQ || os[3] != D) return -13;
    if (out.data_ptr() == q.data_ptr() || out.data_ptr() == k.data_ptr() || out.data_ptr() == v.data_ptr()) return -13;
    const ScalarType st = tensor_scalar_type(q);
    if (tensor_scalar_type(k) != st || tensor_scalar_type(v) != st || tensor_scalar_type(out) != st) return -14;
    const int io_dtype = scalar_type_to_io_code(st);
    if (io_dtype < 0) return -15;

    float* lse_ptr = nullptr;
    if (lse.has_value()) {
        if (!lse->is_cuda() || lse->get_device_index()!=q.get_device_index() || !lse->is_contiguous() || tensor_scalar_type(*lse) != ScalarType::Float) return -16;
        if (lse->numel() < B * Hq * NQ) return -16;
        lse_ptr = static_cast<float*>(lse->data_ptr());
    }
    torch::stable::accelerator::DeviceGuard guard(q.get_device_index());
    void* stream = current_hip_stream(q);
    return static_cast<int64_t>(rdna2_sdpa_v2_fwd_launch(
        q.data_ptr(), static_cast<size_t>(qst[0]), static_cast<size_t>(qst[1]), static_cast<size_t>(qst[2]),
        k.data_ptr(), static_cast<size_t>(kst[0]), static_cast<size_t>(kst[1]), static_cast<size_t>(kst[2]),
        v.data_ptr(), static_cast<size_t>(vst[0]), static_cast<size_t>(vst[1]), static_cast<size_t>(vst[2]),
        out.data_ptr(), static_cast<size_t>(ost[0]), static_cast<size_t>(ost[1]), static_cast<size_t>(ost[2]),
        lse_ptr,
        static_cast<int>(B), static_cast<int>(Hq), static_cast<int>(Hk),
        static_cast<int>(NQ), static_cast<int>(NK), static_cast<int>(D),
        io_dtype, causal ? 1 : 0, static_cast<float>(scale), stream
    ));
}

// ---------------------------------------------------------------------------
// 2. Universal 0-Spill FlashAttention-2 Backward (FP16 contiguous BHSD)
// ---------------------------------------------------------------------------
int64_t op_fa2_bwd(
    const StableTensor& q,
    const StableTensor& k,
    const StableTensor& v,
    const StableTensor& out,
    const StableTensor& grad_out,
    const StableTensor& lse,
    const StableTensor& delta,
    const StableTensor& dq,
    const StableTensor& dk,
    const StableTensor& dv,
    bool causal,
    bool split_st_dpt,
    double scale
) {
    if (!q.is_cuda()) return -10;
    const int32_t dev = q.get_device_index();
    const StableTensor* halfs[8] = {&q, &k, &v, &out, &grad_out, &dq, &dk, &dv};
    for (int i = 0; i < 8; ++i) {
        if (!same_cuda_dev(*halfs[i], dev) || !halfs[i]->is_contiguous() ||
            halfs[i]->dim() != 4 || tensor_scalar_type(*halfs[i]) != ScalarType::Half) return -10;
    }
    if (!same_cuda_dev(lse, dev) || !lse.is_contiguous() || tensor_scalar_type(lse) != ScalarType::Float ||
        !same_cuda_dev(delta, dev) || !delta.is_contiguous() || tensor_scalar_type(delta) != ScalarType::Float) return -10;
    const auto qs = q.sizes(), ks = k.sizes(), vs = v.sizes(), os = out.sizes(), dos = grad_out.sizes();
    const auto dqs = dq.sizes(), dks = dk.sizes(), dvs = dv.sizes();
    const int64_t B = qs[0], H = qs[1], NQ = qs[2], D = qs[3], NK = ks[2];
    if (!valid_i32_pos(B, 65535) || !valid_i32_pos(H, 65535) || !valid_i32_pos(B * H, 65535) ||
        !valid_i32_pos(NQ) || !valid_i32_pos(NK) || (D != 64 && D != 128)) return -12;
    if (ks[0] != B || ks[1] != H || ks[3] != D || vs[0] != B || vs[1] != H || vs[2] != NK || vs[3] != D) return -12;
    if (os[0] != B || os[1] != H || os[2] != NQ || os[3] != D || dos[0] != B || dos[1] != H || dos[2] != NQ || dos[3] != D) return -12;
    if (dqs[0] != B || dqs[1] != H || dqs[2] != NQ || dqs[3] != D ||
        dks[0] != B || dks[1] != H || dks[2] != NK || dks[3] != D ||
        dvs[0] != B || dvs[1] != H || dvs[2] != NK || dvs[3] != D) return -12;
    if (lse.numel() != B * H * NQ || delta.numel() != B * H * NQ) return -14;
    torch::stable::accelerator::DeviceGuard guard(q.get_device_index());
    void* stream = current_hip_stream(q);
    return static_cast<int64_t>(fa2_v2_bwd(
        q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), grad_out.data_ptr(),
        static_cast<const float*>(lse.data_ptr()), static_cast<float*>(delta.data_ptr()),
        dq.data_ptr(), dk.data_ptr(), dv.data_ptr(),
        static_cast<int>(B * H), static_cast<int>(NQ), static_cast<int>(NK), static_cast<int>(D),
        causal ? 1 : 0, split_st_dpt ? 1 : 0, static_cast<float>(scale), stream
    ));
}

// ---------------------------------------------------------------------------
// 3. D=64 Long NC #1 (Idol Flash/Sage), Single-Tile (seplab), Asymmetric PoPE
// ---------------------------------------------------------------------------
int64_t op_sdpa_idol_flash_d64(
    const StableTensor& q, const StableTensor& k, const StableTensor& v,
    const StableTensor& k_scr, const StableTensor& v_scr, const StableTensor& out,
    bool kv_already_hnd_f16, double scale
) {
    if (!q.is_cuda() || q.dim() != 4) return -10;
    const int32_t dev = q.get_device_index();
    if (!same_cuda_dev(k, dev) || !same_cuda_dev(v, dev) || !same_cuda_dev(out, dev) ||
        !same_cuda_dev(k_scr, dev) || !same_cuda_dev(v_scr, dev)) return -10;
    if (k.dim() != 4 || v.dim() != 4 || out.dim() != 4 || !k_scr.is_contiguous() || !v_scr.is_contiguous()) return -11;
    if (!strides_nonneg_4d(q) || !strides_nonneg_4d(k) || !strides_nonneg_4d(v) || !strides_nonneg_4d(out)) return -12;
    const auto qs = q.sizes(), ks = k.sizes(), vs = v.sizes(), os = out.sizes();
    const int64_t B = qs[0], H = qs[1], NQ = qs[2], NK = ks[2];
    if (!valid_i32_pos(B, 65535) || !valid_i32_pos(H, 65535) || !valid_i32_pos(B * H, 65535) ||
        !valid_i32_pos(NQ) || !valid_i32_pos(NK) || qs[3] != 64 || ks[3] != 64 || vs[3] != 64 || os[3] != 64) return -12;
    if (ks[0] != B || ks[1] != H || vs[0] != B || vs[1] != H || vs[2] != NK || os[0] != B || os[1] != H || os[2] != NQ) return -13;
    const ScalarType st = tensor_scalar_type(q);
    if (tensor_scalar_type(k) != st || tensor_scalar_type(v) != st || tensor_scalar_type(out) != st) return -14;
    if (tensor_scalar_type(k_scr) != ScalarType::Half || tensor_scalar_type(v_scr) != ScalarType::Half) return -14;
    if (!kv_already_hnd_f16 && (k_scr.numel() < B * H * NK * 64 || v_scr.numel() < B * H * NK * 64)) return -15;
    if (kv_already_hnd_f16 && (st != ScalarType::Half || !k.is_contiguous() || !v.is_contiguous())) return -15;
    const auto qst = q.strides(), kst = k.strides(), vst = v.strides(), ost = out.strides();
    const int io_dtype = scalar_type_to_io_code(st);
    if (io_dtype < 0) return -15;
    torch::stable::accelerator::DeviceGuard guard(dev);
    void* stream = current_hip_stream(q);
    return static_cast<int64_t>(rdna2_idol_flash_d64_v3_strided_launch(
        q.data_ptr(), qst[0], qst[1], qst[2],
        k.data_ptr(), kst[0], kst[1], kst[2],
        v.data_ptr(), vst[0], vst[1], vst[2], kv_already_hnd_f16 ? 1 : 0,
        k_scr.data_ptr(), v_scr.data_ptr(),
        out.data_ptr(), ost[0], ost[1], ost[2],
        static_cast<int>(B), static_cast<int>(H), static_cast<int>(NQ), static_cast<int>(NK),
        io_dtype, static_cast<float>(scale), stream
    ));
}

int64_t op_sdpa_idol_sage_d64(
    const StableTensor& q, const StableTensor& k, const StableTensor& v,
    const StableTensor& qq, const StableTensor& kq, const StableTensor& qs_t, const StableTensor& ks_t,
    const StableTensor& v_scr, const StableTensor& out,
    bool v_already_hnd_f16, double scale
) {
    if (!q.is_cuda() || q.dim() != 4) return -10;
    const int32_t dev = q.get_device_index();
    const StableTensor* all[8] = {&k, &v, &qq, &kq, &qs_t, &ks_t, &v_scr, &out};
    for (int i = 0; i < 8; ++i) if (!same_cuda_dev(*all[i], dev)) return -10;
    if (k.dim() != 4 || v.dim() != 4 || out.dim() != 4 ||
        !qq.is_contiguous() || !kq.is_contiguous() || !qs_t.is_contiguous() || !ks_t.is_contiguous() || !v_scr.is_contiguous()) return -11;
    if (!strides_nonneg_4d(q) || !strides_nonneg_4d(k) || !strides_nonneg_4d(v) || !strides_nonneg_4d(out)) return -12;
    const auto qs = q.sizes(), ks = k.sizes(), vs = v.sizes(), os = out.sizes();
    const int64_t B = qs[0], H = qs[1], NQ = qs[2], NK = ks[2], BH = B * H;
    if (!valid_i32_pos(B, 65535) || !valid_i32_pos(H, 65535) || !valid_i32_pos(BH, 65535) ||
        !valid_i32_pos(NQ) || !valid_i32_pos(NK) || qs[3] != 64 || ks[3] != 64 || vs[3] != 64 || os[3] != 64) return -12;
    if (ks[0] != B || ks[1] != H || vs[0] != B || vs[1] != H || vs[2] != NK || os[0] != B || os[1] != H || os[2] != NQ) return -13;
    const ScalarType st = tensor_scalar_type(q);
    if (tensor_scalar_type(k) != st || tensor_scalar_type(v) != st || tensor_scalar_type(out) != st) return -14;
    if (tensor_scalar_type(qq) != ScalarType::Char || tensor_scalar_type(kq) != ScalarType::Char ||
        tensor_scalar_type(qs_t) != ScalarType::Float || tensor_scalar_type(ks_t) != ScalarType::Float ||
        tensor_scalar_type(v_scr) != ScalarType::Half) return -14;
    if (qq.numel() < BH * NQ * 64 || kq.numel() < BH * NK * 64 ||
        qs_t.numel() < BH * ((NQ + 63) / 64) || ks_t.numel() < BH * ((NK + 63) / 64)) return -15;
    if (!v_already_hnd_f16 && v_scr.numel() < BH * NK * 64) return -15;
    if (v_already_hnd_f16 && (st != ScalarType::Half || !v.is_contiguous())) return -15;
    const auto qst = q.strides(), kst = k.strides(), vst = v.strides(), ost = out.strides();
    const int io_dtype = scalar_type_to_io_code(st);
    if (io_dtype < 0) return -15;
    torch::stable::accelerator::DeviceGuard guard(dev);
    void* stream = current_hip_stream(q);
    return static_cast<int64_t>(rdna2_idol_sage_d64_v3_strided_launch(
        q.data_ptr(), qst[0], qst[1], qst[2],
        k.data_ptr(), kst[0], kst[1], kst[2],
        v.data_ptr(), vst[0], vst[1], vst[2], v_already_hnd_f16 ? 1 : 0,
        static_cast<int8_t*>(qq.data_ptr()), static_cast<int8_t*>(kq.data_ptr()),
        static_cast<float*>(qs_t.data_ptr()), static_cast<float*>(ks_t.data_ptr()),
        v_scr.data_ptr(),
        out.data_ptr(), ost[0], ost[1], ost[2],
        static_cast<int>(B), static_cast<int>(H), static_cast<int>(NQ), static_cast<int>(NK),
        io_dtype, static_cast<float>(scale), stream
    ));
}

int64_t op_sdpa_seplab_d64(
    const StableTensor& q, const StableTensor& k, const StableTensor& v,
    const StableTensor& out, double scale, int64_t mode
) {
    if (!q.is_cuda()) return -10;
    const int32_t dev = q.get_device_index();
    const StableTensor* ts[4] = {&q, &k, &v, &out};
    for (int i = 0; i < 4; ++i) {
        if (!same_cuda_dev(*ts[i], dev) || !ts[i]->is_contiguous() || ts[i]->dim() != 4 ||
            tensor_scalar_type(*ts[i]) != ScalarType::Half) return -10;
    }
    const auto qs = q.sizes(), ks = k.sizes(), vs = v.sizes(), os = out.sizes();
    const int64_t B = qs[0], H = qs[1], NQ = qs[2], NK = ks[2];
    if (!valid_i32_pos(B, 65535) || !valid_i32_pos(H, 65535) || !valid_i32_pos(B * H, 65535) ||
        !valid_i32_pos(NQ) || !valid_i32_pos(NK) || qs[3] != 64 || ks[3] != 64 || vs[3] != 64 || os[3] != 64) return -12;
    if (ks[0] != B || ks[1] != H || vs[0] != B || vs[1] != H || vs[2] != NK || os[0] != B || os[1] != H || os[2] != NQ) return -13;
    torch::stable::accelerator::DeviceGuard guard(dev);
    void* stream = current_hip_stream(q);
    return static_cast<int64_t>(seplab_flash_d64_fwd(
        q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(),
        static_cast<int>(B * H), static_cast<int>(NQ), static_cast<int>(NK),
        static_cast<float>(scale), static_cast<int>(mode), stream
    ));
}

int64_t op_sdpa_pope_fwd(
    const StableTensor& q, const StableTensor& k, const StableTensor& v,
    const StableTensor& out, double scale
) {
    if (!q.is_cuda()) return -10;
    const int32_t dev = q.get_device_index();
    const StableTensor* ts[4] = {&q, &k, &v, &out};
    for (int i = 0; i < 4; ++i) {
        if (!same_cuda_dev(*ts[i], dev) || !ts[i]->is_contiguous() || ts[i]->dim() != 4 ||
            tensor_scalar_type(*ts[i]) != ScalarType::Half) return -10;
    }
    const auto qs = q.sizes(), ks = k.sizes(), vs = v.sizes(), os = out.sizes();
    const int64_t B = qs[0], H = qs[1], NQ = qs[2], NK = ks[2];
    if (!valid_i32_pos(B, 65535) || !valid_i32_pos(H, 65535) || !valid_i32_pos(B * H, 65535) ||
        !valid_i32_pos(NQ) || !valid_i32_pos(NK) || qs[3] != 128 || ks[3] != 128 || vs[3] != 64 || os[3] != 64) return -12;
    if (ks[0] != B || ks[1] != H || vs[0] != B || vs[1] != H || vs[2] != NK || os[0] != B || os[1] != H || os[2] != NQ) return -13;
    torch::stable::accelerator::DeviceGuard guard(dev);
    void* stream = current_hip_stream(q);
    return static_cast<int64_t>(seplab_flash_pope_d128qk_d64v_fwd(
        q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(),
        static_cast<int>(B * H), static_cast<int>(NQ), static_cast<int>(NK),
        static_cast<float>(scale), stream
    ));
}

// ---------------------------------------------------------------------------
// 4. Opt-In Sage v3 & Sage2 v4
// ---------------------------------------------------------------------------
int64_t op_sdpa_sage_v3(
    const StableTensor& q, const StableTensor& k_hnd, const StableTensor& v_hnd,
    const StableTensor& qq, const StableTensor& kq, const StableTensor& qs_t, const StableTensor& ks_t,
    const StableTensor& kmean, const StableTensor& out,
    bool causal, double scale
) {
    if (!q.is_cuda() || q.dim() != 4) return -10;
    const int32_t dev = q.get_device_index();
    const StableTensor* all[8] = {&k_hnd, &v_hnd, &qq, &kq, &qs_t, &ks_t, &kmean, &out};
    for (int i = 0; i < 8; ++i) if (!same_cuda_dev(*all[i], dev)) return -10;
    if (k_hnd.dim() != 4 || v_hnd.dim() != 4 || out.dim() != 4 ||
        !k_hnd.is_contiguous() || !v_hnd.is_contiguous() ||
        !qq.is_contiguous() || !kq.is_contiguous() || !qs_t.is_contiguous() || !ks_t.is_contiguous() || !kmean.is_contiguous()) return -11;
    if (!strides_nonneg_4d(q) || !strides_nonneg_4d(out)) return -12;
    const auto qs = q.sizes(), ks = k_hnd.sizes(), vs = v_hnd.sizes(), os = out.sizes();
    const int64_t B = qs[0], H = qs[1], NQ = qs[2], NK = ks[2], D = qs[3], BH = B * H;
    if (!valid_i32_pos(B, 65535) || !valid_i32_pos(H, 65535) || !valid_i32_pos(BH, 65535) ||
        !valid_i32_pos(NQ) || !valid_i32_pos(NK) || (D != 64 && D != 128)) return -12;
    if (ks[0] != B || ks[1] != H || ks[3] != D || vs[0] != B || vs[1] != H || vs[2] != NK || vs[3] != D ||
        os[0] != B || os[1] != H || os[2] != NQ || os[3] != D) return -13;
    const ScalarType st = tensor_scalar_type(q);
    if (tensor_scalar_type(out) != st || tensor_scalar_type(k_hnd) != ScalarType::Half || tensor_scalar_type(v_hnd) != ScalarType::Half) return -14;
    if (tensor_scalar_type(qq) != ScalarType::Char || tensor_scalar_type(kq) != ScalarType::Char ||
        tensor_scalar_type(qs_t) != ScalarType::Float || tensor_scalar_type(ks_t) != ScalarType::Float ||
        tensor_scalar_type(kmean) != ScalarType::Float) return -14;
    if (qq.numel() < BH * NQ * D || kq.numel() < BH * NK * D ||
        qs_t.numel() < BH * ((NQ + 127) / 128) * 2 || ks_t.numel() < BH * ((NK + 63) / 64) || kmean.numel() < BH * D) return -15;
    const auto qst = q.strides(), ost = out.strides();
    const int io_dtype = scalar_type_to_io_code(st);
    if (io_dtype < 0) return -15;
    torch::stable::accelerator::DeviceGuard guard(dev);
    void* stream = current_hip_stream(q);
    return static_cast<int64_t>(rdna2_sage_v3_strided_launch(
        q.data_ptr(), qst[0], qst[1], qst[2],
        k_hnd.data_ptr(), v_hnd.data_ptr(),
        static_cast<int8_t*>(qq.data_ptr()), static_cast<int8_t*>(kq.data_ptr()),
        static_cast<float*>(qs_t.data_ptr()), static_cast<float*>(ks_t.data_ptr()),
        static_cast<float*>(kmean.data_ptr()),
        out.data_ptr(), ost[0], ost[1], ost[2],
        static_cast<int>(B), static_cast<int>(H), static_cast<int>(NQ),
        static_cast<int>(NK), static_cast<int>(D),
        io_dtype, causal ? 1 : 0, static_cast<float>(scale), stream
    ));
}

int64_t op_sdpa_sage2_v4(
    const StableTensor& q, const StableTensor& k_hnd, const StableTensor& v_hnd,
    const StableTensor& qq, const StableTensor& kq, const StableTensor& qs_t, const StableTensor& ks_t,
    const StableTensor& kmean, const StableTensor& vpack, const StableTensor& vscale,
    const StableTensor& vsum, const StableTensor& vmean, const StableTensor& out,
    bool causal, bool center_k, double scale
) {
    if (!q.is_cuda() || q.dim() != 4) return -10;
    const int32_t dev = q.get_device_index();
    const StableTensor* all[12] = {&k_hnd, &v_hnd, &qq, &kq, &qs_t, &ks_t, &kmean, &vpack, &vscale, &vsum, &vmean, &out};
    for (int i = 0; i < 12; ++i) if (!same_cuda_dev(*all[i], dev)) return -10;
    if (k_hnd.dim() != 4 || v_hnd.dim() != 4 || out.dim() != 4 ||
        !k_hnd.is_contiguous() || !v_hnd.is_contiguous() ||
        !qq.is_contiguous() || !kq.is_contiguous() || !qs_t.is_contiguous() || !ks_t.is_contiguous() ||
        !kmean.is_contiguous() || !vpack.is_contiguous() || !vscale.is_contiguous() ||
        !vsum.is_contiguous() || !vmean.is_contiguous()) return -11;
    if (!strides_nonneg_4d(q) || !strides_nonneg_4d(out)) return -12;
    const auto qs = q.sizes(), ks = k_hnd.sizes(), vs = v_hnd.sizes(), os = out.sizes();
    const int64_t B = qs[0], H = qs[1], NQ = qs[2], NK = ks[2], D = qs[3], BH = B * H;
    if (!valid_i32_pos(B, 65535) || !valid_i32_pos(H, 65535) || !valid_i32_pos(BH, 65535) ||
        !valid_i32_pos(NQ) || !valid_i32_pos(NK) || (D != 64 && D != 128)) return -12;
    if (ks[0] != B || ks[1] != H || ks[3] != D || vs[0] != B || vs[1] != H || vs[2] != NK || vs[3] != D ||
        os[0] != B || os[1] != H || os[2] != NQ || os[3] != D) return -13;
    const ScalarType st = tensor_scalar_type(q);
    if (tensor_scalar_type(out) != st || tensor_scalar_type(k_hnd) != ScalarType::Half || tensor_scalar_type(v_hnd) != ScalarType::Half) return -14;
    if (tensor_scalar_type(qq) != ScalarType::Char || tensor_scalar_type(kq) != ScalarType::Char ||
        tensor_scalar_type(qs_t) != ScalarType::Float || tensor_scalar_type(ks_t) != ScalarType::Float ||
        tensor_scalar_type(kmean) != ScalarType::Float || tensor_scalar_type(vpack) != ScalarType::Int ||
        tensor_scalar_type(vscale) != ScalarType::Float || tensor_scalar_type(vsum) != ScalarType::Int ||
        tensor_scalar_type(vmean) != ScalarType::Float) return -14;
    const int64_t n_kblk = (NK + 63) / 64;
    if (qq.numel() < BH * NQ * D || kq.numel() < BH * NK * D ||
        qs_t.numel() < BH * ((NQ + 127) / 128) * 2 || ks_t.numel() < BH * n_kblk || kmean.numel() < BH * D ||
        vpack.numel() < BH * n_kblk * 16 * D || vscale.numel() < BH * n_kblk * D ||
        vsum.numel() < BH * n_kblk * D || vmean.numel() < BH * D) return -15;
    const auto qst = q.strides(), ost = out.strides();
    const int io_dtype = scalar_type_to_io_code(st);
    if (io_dtype < 0) return -15;
    torch::stable::accelerator::DeviceGuard guard(dev);
    void* stream = current_hip_stream(q);
    return static_cast<int64_t>(rdna2_sage2_v4_strided_launch(
        q.data_ptr(), qst[0], qst[1], qst[2],
        k_hnd.data_ptr(), v_hnd.data_ptr(),
        static_cast<int8_t*>(qq.data_ptr()), static_cast<int8_t*>(kq.data_ptr()),
        static_cast<float*>(qs_t.data_ptr()), static_cast<float*>(ks_t.data_ptr()),
        static_cast<float*>(kmean.data_ptr()),
        static_cast<int32_t*>(vpack.data_ptr()), static_cast<float*>(vscale.data_ptr()),
        static_cast<int32_t*>(vsum.data_ptr()), static_cast<float*>(vmean.data_ptr()),
        out.data_ptr(), ost[0], ost[1], ost[2],
        static_cast<int>(B), static_cast<int>(H), static_cast<int>(NQ),
        static_cast<int>(NK), static_cast<int>(D),
        io_dtype, causal ? 1 : 0, center_k ? 1 : 0, static_cast<float>(scale), stream
    ));
}

// ---------------------------------------------------------------------------
// 5. Exact 0-ULP INT8 GEMM & Unlimited-K Native FP32/FP16/BF16 ConvRot256
// ---------------------------------------------------------------------------
int64_t op_int8_gemm(
    const StableTensor& a, const StableTensor& b, const StableTensor& c,
    const StableTensor& sa, const StableTensor& sb,
    const std::optional<StableTensor>& bias,
    const std::optional<StableTensor>& residual,
    const std::optional<StableTensor>& residual_scale,
    const std::optional<StableTensor>& splitk_ws,
    bool scalar_b, bool separate_fma, int64_t split_k, int64_t candidate_id
) {
    if (!a.is_cuda()) return -10;
    const int32_t dev = a.get_device_index();
    if (!same_cuda_dev(b, dev) || !same_cuda_dev(c, dev) || !same_cuda_dev(sa, dev) || !same_cuda_dev(sb, dev)) return -10;
    if (!a.is_contiguous() || !b.is_contiguous() || !c.is_contiguous() || !sa.is_contiguous() || !sb.is_contiguous()) return -10;
    if (a.dim() != 2 || b.dim() != 2 || c.dim() != 2) return -11;
    if (tensor_scalar_type(a) != ScalarType::Char || tensor_scalar_type(b) != ScalarType::Char ||
        tensor_scalar_type(sa) != ScalarType::Float || tensor_scalar_type(sb) != ScalarType::Float) return -14;
    const auto as = a.sizes(), bs = b.sizes(), cs = c.sizes();
    const int64_t M = as[0], K = as[1], N = bs[0];
    if (!valid_i32_pos(M) || !valid_i32_pos(N) || !valid_i32_pos(K)) return -12;
    if (bs[1] != K || cs[0] != M || cs[1] != N) return -12;
    if (sa.numel() < M || sb.numel() < (scalar_b ? 1 : N)) return -13;
    const int out_dtype = scalar_type_to_io_code(tensor_scalar_type(c));
    if (out_dtype < 0) return -15;
    if (bias.has_value() && (!same_cuda_dev(*bias, dev) || !bias->is_contiguous() || tensor_scalar_type(*bias) != ScalarType::Float || bias->numel() < N)) return -16;
    if (residual.has_value() && (!same_cuda_dev(*residual, dev) || !residual->is_contiguous() || tensor_scalar_type(*residual) != ScalarType::Float || residual->numel() < M * N)) return -16;
    if (residual_scale.has_value() && (!same_cuda_dev(*residual_scale, dev) || !residual_scale->is_contiguous() || tensor_scalar_type(*residual_scale) != ScalarType::Float || residual_scale->numel() < N)) return -16;
    if (splitk_ws.has_value() && (!same_cuda_dev(*splitk_ws, dev) || !splitk_ws->is_contiguous() || tensor_scalar_type(*splitk_ws) != ScalarType::Int || splitk_ws->numel() < M * N)) return -16;
    torch::stable::accelerator::DeviceGuard guard(dev);
    void* stream = current_hip_stream(a);
    return static_cast<int64_t>(rdna2_int8_gemm_v4_tuned_launch(
        static_cast<const int8_t*>(a.data_ptr()),
        static_cast<const int8_t*>(b.data_ptr()),
        c.data_ptr(),
        static_cast<const float*>(sa.data_ptr()),
        static_cast<const float*>(sb.data_ptr()),
        bias.has_value() ? static_cast<const float*>(bias->data_ptr()) : nullptr,
        residual.has_value() ? static_cast<const float*>(residual->data_ptr()) : nullptr,
        residual_scale.has_value() ? static_cast<const float*>(residual_scale->data_ptr()) : nullptr,
        splitk_ws.has_value() ? static_cast<int32_t*>(splitk_ws->data_ptr()) : nullptr,
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
        scalar_b ? 1 : 0, bias.has_value() ? 1 : 0, residual.has_value() ? 1 : 0,
        separate_fma ? 1 : 0, out_dtype, static_cast<int>(split_k), static_cast<int>(candidate_id),
        stream
    ));
}

int64_t op_convrot256_quant_v2(
    const StableTensor& x, const StableTensor& y, const StableTensor& s,
    int64_t act_mode, bool do_convrot
) {
    if (!x.is_cuda()) return -10;
    const int32_t dev = x.get_device_index();
    if (!same_cuda_dev(y, dev) || !same_cuda_dev(s, dev) || !x.is_contiguous() || !y.is_contiguous() || !s.is_contiguous()) return -10;
    if (x.dim() != 2 || y.dim() != 2 || s.dim() != 1) return -11;
    if (tensor_scalar_type(y) != ScalarType::Char || tensor_scalar_type(s) != ScalarType::Float) return -14;
    const auto xs = x.sizes(), ys = y.sizes();
    const int64_t M = ys[0], K = ys[1];
    if (!valid_i32_pos(M) || !valid_i32_pos(K)) return -12;
    const int64_t exp_x_cols = (act_mode == 1 || act_mode == 3) ? (2 * K) : K;
    if (xs[0] != M || xs[1] != exp_x_cols || s.size(0) != M) return -12;
    const int in_dtype = scalar_type_to_io_code(tensor_scalar_type(x));
    if (in_dtype < 0) return -15;
    torch::stable::accelerator::DeviceGuard guard(dev);
    void* stream = current_hip_stream(x);
    return static_cast<int64_t>(rdna2_convrot256_quant_v2_launch(
        x.data_ptr(), static_cast<int8_t*>(y.data_ptr()), static_cast<float*>(s.data_ptr()),
        static_cast<int>(M), static_cast<int>(K), in_dtype, static_cast<int>(act_mode),
        do_convrot ? 1 : 0, stream
    ));
}

// ---------------------------------------------------------------------------
// 6. Norm, SwiGLU, Audio Conv1d, Exact FP64 AdamW
// ---------------------------------------------------------------------------
int64_t op_rmsnorm_fwd(
    const StableTensor& x, const StableTensor& w, const StableTensor& y,
    const std::optional<StableTensor>& rstd, double eps
) {
    if (!x.is_cuda()) return -10;
    const int32_t dev = x.get_device_index();
    if (!same_cuda_dev(w, dev) || !same_cuda_dev(y, dev) || !x.is_contiguous() || !w.is_contiguous() || !y.is_contiguous()) return -10;
    if (x.dim() != 2 || y.dim() != 2 || w.dim() != 1) return -11;
    if (tensor_scalar_type(x) != ScalarType::Half || tensor_scalar_type(w) != ScalarType::Half || tensor_scalar_type(y) != ScalarType::Half) return -14;
    const auto xs = x.sizes(), ys = y.sizes();
    if (!valid_i32_pos(xs[0]) || !valid_i32_pos(xs[1]) || ys[0] != xs[0] || ys[1] != xs[1] || w.size(0) != xs[1]) return -12;
    if (rstd.has_value() && (!same_cuda_dev(*rstd, dev) || !rstd->is_contiguous() || tensor_scalar_type(*rstd) != ScalarType::Float || rstd->numel() < xs[0])) return -16;
    torch::stable::accelerator::DeviceGuard guard(dev);
    void* stream = current_hip_stream(x);
    return static_cast<int64_t>(rdna2_rmsnorm_fwd_launch(
        x.data_ptr(), w.data_ptr(), y.data_ptr(),
        rstd.has_value() ? static_cast<float*>(rstd->data_ptr()) : nullptr,
        static_cast<int>(xs[0]), static_cast<int>(xs[1]), static_cast<float>(eps), stream
    ));
}

int64_t op_rmsnorm_bwd(
    const StableTensor& x, const StableTensor& w, const StableTensor& dy,
    const StableTensor& rstd, const StableTensor& dx, const StableTensor& dw,
    const StableTensor& dw_partial
) {
    if (!x.is_cuda()) return -10;
    const int32_t dev = x.get_device_index();
    const StableTensor* all[6] = {&w, &dy, &rstd, &dx, &dw, &dw_partial};
    for (int i = 0; i < 6; ++i) if (!same_cuda_dev(*all[i], dev) || !all[i]->is_contiguous()) return -10;
    if (!x.is_contiguous() || x.dim() != 2 || dy.dim() != 2 || dx.dim() != 2 || w.dim() != 1 || dw.dim() != 1 || dw_partial.dim() != 2) return -11;
    if (tensor_scalar_type(x) != ScalarType::Half || tensor_scalar_type(w) != ScalarType::Half ||
        tensor_scalar_type(dy) != ScalarType::Half || tensor_scalar_type(dx) != ScalarType::Half ||
        tensor_scalar_type(dw) != ScalarType::Half || tensor_scalar_type(rstd) != ScalarType::Float ||
        tensor_scalar_type(dw_partial) != ScalarType::Float) return -14;
    const auto xs = x.sizes(), dys = dy.sizes(), dxs = dx.sizes(), dps = dw_partial.sizes();
    if (!valid_i32_pos(xs[0]) || !valid_i32_pos(xs[1]) || dys[0] != xs[0] || dys[1] != xs[1] ||
        dxs[0] != xs[0] || dxs[1] != xs[1] || w.size(0) != xs[1] || dw.size(0) != xs[1] ||
        rstd.numel() < xs[0] || !valid_i32_pos(dps[0]) || dps[1] != xs[1]) return -12;
    const int n_groups = static_cast<int>(dps[0]);
    torch::stable::accelerator::DeviceGuard guard(dev);
    void* stream = current_hip_stream(x);
    return static_cast<int64_t>(rdna2_rmsnorm_bwd_launch(
        x.data_ptr(), w.data_ptr(), dy.data_ptr(),
        static_cast<const float*>(rstd.data_ptr()),
        dx.data_ptr(), dw.data_ptr(), static_cast<float*>(dw_partial.data_ptr()),
        static_cast<int>(xs[0]), static_cast<int>(xs[1]), n_groups, stream
    ));
}

int64_t op_swiglu_fwd(const StableTensor& x, const StableTensor& y) {
    if (!x.is_cuda()) return -10;
    const int32_t dev = x.get_device_index();
    if (!same_cuda_dev(y, dev) || !x.is_contiguous() || !y.is_contiguous()) return -10;
    if (x.dim() != 2 || y.dim() != 2) return -11;
    if (tensor_scalar_type(x) != ScalarType::Half || tensor_scalar_type(y) != ScalarType::Half) return -14;
    const auto xs = x.sizes(), ys = y.sizes();
    if (!valid_i32_pos(ys[0]) || !valid_i32_pos(ys[1]) || xs[0] != ys[0] || xs[1] != 2 * ys[1]) return -12;
    torch::stable::accelerator::DeviceGuard guard(dev);
    void* stream = current_hip_stream(x);
    return static_cast<int64_t>(rdna2_swiglu_fwd_launch(
        x.data_ptr(), y.data_ptr(), static_cast<int>(ys[0]), static_cast<int>(ys[1]), stream
    ));
}

int64_t op_swiglu_bwd(const StableTensor& x, const StableTensor& dy, const StableTensor& dx) {
    if (!x.is_cuda()) return -10;
    const int32_t dev = x.get_device_index();
    if (!same_cuda_dev(dy, dev) || !same_cuda_dev(dx, dev) || !x.is_contiguous() || !dy.is_contiguous() || !dx.is_contiguous()) return -10;
    if (x.dim() != 2 || dy.dim() != 2 || dx.dim() != 2) return -11;
    if (tensor_scalar_type(x) != ScalarType::Half || tensor_scalar_type(dy) != ScalarType::Half || tensor_scalar_type(dx) != ScalarType::Half) return -14;
    const auto xs = x.sizes(), dys = dy.sizes(), dxs = dx.sizes();
    if (!valid_i32_pos(dys[0]) || !valid_i32_pos(dys[1]) || xs[0] != dys[0] || xs[1] != 2 * dys[1] || dxs[0] != xs[0] || dxs[1] != xs[1]) return -12;
    torch::stable::accelerator::DeviceGuard guard(dev);
    void* stream = current_hip_stream(x);
    return static_cast<int64_t>(rdna2_swiglu_bwd_launch(
        x.data_ptr(), dy.data_ptr(), dx.data_ptr(),
        static_cast<int>(dys[0]), static_cast<int>(dys[1]), stream
    ));
}

int64_t op_l2norm_scale(const StableTensor& x, const StableTensor& gamma, const StableTensor& y) {
    if (!x.is_cuda()) return -10;
    const int32_t dev = x.get_device_index();
    if (!same_cuda_dev(gamma, dev) || !same_cuda_dev(y, dev) || !x.is_contiguous() || !gamma.is_contiguous() || !y.is_contiguous()) return -10;
    if (x.dim() != 2 || y.dim() != 2 || gamma.dim() != 1) return -11;
    if (tensor_scalar_type(x) != ScalarType::Half || tensor_scalar_type(y) != ScalarType::Half || tensor_scalar_type(gamma) != ScalarType::Float) return -14;
    const auto xs = x.sizes(), ys = y.sizes();
    if (!valid_i32_pos(xs[0]) || !valid_i32_pos(xs[1]) || ys[0] != xs[0] || ys[1] != xs[1] || gamma.size(0) != xs[1]) return -12;
    torch::stable::accelerator::DeviceGuard guard(dev);
    void* stream = current_hip_stream(x);
    return static_cast<int64_t>(seplab_l2norm_scale_fp16(
        x.data_ptr(), static_cast<const float*>(gamma.data_ptr()), y.data_ptr(),
        static_cast<int>(xs[0]), static_cast<int>(xs[1]), stream
    ));
}

int64_t op_conv1d_fwd(
    const StableTensor& x, const StableTensor& w, const std::optional<StableTensor>& bias,
    const StableTensor& y, int64_t stride, int64_t dilation, int64_t padding, int64_t groups
) {
    if (!x.is_cuda()) return -10;
    const int32_t dev = x.get_device_index();
    if (!same_cuda_dev(w, dev) || !same_cuda_dev(y, dev) || !x.is_contiguous() || !w.is_contiguous() || !y.is_contiguous()) return -10;
    if (x.dim() != 3 || w.dim() != 3 || y.dim() != 3) return -11;
    if (tensor_scalar_type(x) != ScalarType::Half || tensor_scalar_type(w) != ScalarType::Half || tensor_scalar_type(y) != ScalarType::Half) return -14;
    const auto xs = x.sizes(), ws = w.sizes(), ys = y.sizes();
    if (!valid_i32_pos(xs[0]) || !valid_i32_pos(xs[1]) || !valid_i32_pos(ws[0]) || !valid_i32_pos(xs[2]) ||
        !valid_i32_pos(ys[2]) || !valid_i32_pos(ws[2]) || groups <= 0 || (xs[1] % groups) != 0 ||
        (ws[0] % groups) != 0 || ws[1] != (xs[1] / groups) || ys[0] != xs[0] || ys[1] != ws[0] ||
        stride <= 0 || dilation <= 0 || padding < 0) return -12;
    const int64_t exp_lout = (xs[2] + 2 * padding - dilation * (ws[2] - 1) - 1) / stride + 1;
    if (ys[2] != exp_lout) return -12;
    if (bias.has_value() && (!same_cuda_dev(*bias, dev) || !bias->is_contiguous() || tensor_scalar_type(*bias) != ScalarType::Half || bias->numel() < ws[0])) return -16;
    torch::stable::accelerator::DeviceGuard guard(dev);
    void* stream = current_hip_stream(x);
    return static_cast<int64_t>(rdna2_conv1d_fwd_launch(
        x.data_ptr(), w.data_ptr(),
        bias.has_value() ? bias->data_ptr() : nullptr,
        y.data_ptr(),
        static_cast<int>(xs[0]), static_cast<int>(xs[1]), static_cast<int>(ws[0]),
        static_cast<int>(xs[2]), static_cast<int>(ys[2]), static_cast<int>(ws[2]),
        static_cast<int>(stride), static_cast<int>(dilation), static_cast<int>(padding),
        static_cast<int>(groups), bias.has_value() ? 1 : 0, stream
    ));
}

int64_t op_exact_adamw_multi(
    const StableTensor& params_ptrs,
    const StableTensor& grads_ptrs,
    const StableTensor& exp_avgs_ptrs,
    const StableTensor& exp_avg_sqs_ptrs,
    const StableTensor& sizes_t,
    const StableTensor& offsets_t,
    const std::optional<StableTensor>& found_inf,
    int64_t total_elems,
    double lr, double beta1, double beta2, double eps, double wd, int64_t step
) {
    if (!params_ptrs.is_cuda()) return -10;
    const int32_t dev = params_ptrs.get_device_index();
    const StableTensor* ptrs[6] = {&params_ptrs, &grads_ptrs, &exp_avgs_ptrs, &exp_avg_sqs_ptrs, &sizes_t, &offsets_t};
    for (int i = 0; i < 6; ++i) {
        if (!same_cuda_dev(*ptrs[i], dev) || !ptrs[i]->is_contiguous() || ptrs[i]->dim() != 1 ||
            tensor_scalar_type(*ptrs[i]) != ScalarType::Long) return -10;
    }
    const int64_t n_tensors = params_ptrs.size(0);
    if (!valid_i32_pos(n_tensors) || total_elems <= 0 || step <= 0) return -12;
    for (int i = 1; i < 6; ++i) if (ptrs[i]->size(0) != n_tensors) return -12;
    if (found_inf.has_value() && (!same_cuda_dev(*found_inf, dev) || !found_inf->is_contiguous() || tensor_scalar_type(*found_inf) != ScalarType::Float || found_inf->numel() < 1)) return -16;
    torch::stable::accelerator::DeviceGuard guard(dev);
    void* stream = current_hip_stream(params_ptrs);
    return static_cast<int64_t>(rdna2_exact_adamw_launch(
        reinterpret_cast<float**>(params_ptrs.data_ptr()),
        reinterpret_cast<const float* const*>(grads_ptrs.data_ptr()),
        reinterpret_cast<float**>(exp_avgs_ptrs.data_ptr()),
        reinterpret_cast<float**>(exp_avg_sqs_ptrs.data_ptr()),
        static_cast<const int64_t*>(sizes_t.data_ptr()),
        static_cast<const int64_t*>(offsets_t.data_ptr()),
        found_inf.has_value() ? static_cast<const float*>(found_inf->data_ptr()) : nullptr,
        static_cast<int>(n_tensors), total_elems, lr, beta1, beta2, eps, wd, static_cast<int>(step), stream
    ));
}

int64_t op_sdpa_v2_masked_fwd(
    const StableTensor& q,
    const StableTensor& mask,
    const StableTensor& k,
    const StableTensor& v,
    const StableTensor& out,
    const std::optional<StableTensor>& lse,
    bool causal,
    double scale
) {
    if (!q.is_cuda() || !k.is_cuda() || !v.is_cuda() || !out.is_cuda()) return -10;
    const int32_t dev = q.get_device_index();
    if (!same_cuda_dev(k, dev) || !same_cuda_dev(v, dev) || !same_cuda_dev(out, dev)) return -10;
    if (q.dim() != 4 || k.dim() != 4 || v.dim() != 4 || out.dim() != 4) return -11;
    if (!strides_nonneg_4d(q) || !strides_nonneg_4d(k) || !strides_nonneg_4d(v) || !strides_nonneg_4d(out)) return -12;
    const auto qs = q.sizes(), ks = k.sizes(), vs = v.sizes(), os = out.sizes();
    const auto qst = q.strides(), kst = k.strides(), vst = v.strides(), ost = out.strides();
    const int64_t B = qs[0], Hq = qs[1], NQ = qs[2], D = qs[3];
    const int64_t Hk = ks[1], NK = ks[2];
    if (!valid_i32_pos(B, 65535) || !valid_i32_pos(Hq, 65535) || !valid_i32_pos(Hk, 65535) ||
        !valid_i32_pos(NQ) || !valid_i32_pos(NK) || (D != 64 && D != 128) || (Hq % Hk) != 0) return -13;
    if (ks[0] != B || vs[0] != B || os[0] != B) return -13;
    if (vs[1] != Hk || vs[2] != NK || ks[3] != D || vs[3] != D) return -13;
    if (os[1] != Hq || os[2] != NQ || os[3] != D) return -13;
    if (out.data_ptr() == q.data_ptr() || out.data_ptr() == k.data_ptr() || out.data_ptr() == v.data_ptr()) return -13;
    const ScalarType st = tensor_scalar_type(q);
    if (tensor_scalar_type(k) != st || tensor_scalar_type(v) != st || tensor_scalar_type(out) != st) return -14;
    const int io_dtype = scalar_type_to_io_code(st);
    if (io_dtype < 0) return -15;

    if (!mask.is_cuda() || mask.get_device_index() != q.get_device_index() || mask.dim() != 4) return -17;
    const auto ms = mask.sizes(), mst = mask.strides();
    const int64_t target[4] = {B,Hq,NQ,NK};
    for (int i=0;i<4;++i) if ((ms[i] != 1 && ms[i] != target[i]) || mst[i] < 0) return -17;
    const ScalarType mt = tensor_scalar_type(mask);
    const int md = mt == ScalarType::Bool ? 0 : mt == ScalarType::Float ? 1 :
                   mt == ScalarType::Half ? 2 : mt == ScalarType::BFloat16 ? 3 : -1;
    if (md < 0) return -17;
    // Masked forward does not support backward (LSE includes mask bias); reject LSE requests.
    if (lse.has_value()) return -16;
    float* lse_ptr = nullptr;
    torch::stable::accelerator::DeviceGuard guard(q.get_device_index());
    void* stream = current_hip_stream(q);
    return static_cast<int64_t>(rdna2_sdpa_v2_masked_fwd_launch(
        q.data_ptr(), static_cast<size_t>(qst[0]), static_cast<size_t>(qst[1]), static_cast<size_t>(qst[2]),
        k.data_ptr(), static_cast<size_t>(kst[0]), static_cast<size_t>(kst[1]), static_cast<size_t>(kst[2]),
        v.data_ptr(), static_cast<size_t>(vst[0]), static_cast<size_t>(vst[1]), static_cast<size_t>(vst[2]),
        out.data_ptr(), static_cast<size_t>(ost[0]), static_cast<size_t>(ost[1]), static_cast<size_t>(ost[2]),
        lse_ptr,
        static_cast<int>(B), static_cast<int>(Hq), static_cast<int>(Hk),
        static_cast<int>(NQ), static_cast<int>(NK), static_cast<int>(D),
        io_dtype, causal ? 1 : 0, static_cast<float>(scale), stream,
        mask.data_ptr(), md, ms[0]==1?0:mst[0], ms[1]==1?0:mst[1], ms[2]==1?0:mst[2], ms[3]==1?0:mst[3]
    ));
}


int64_t op_fa2_bwd_strided(
    const StableTensor& q, const StableTensor& k, const StableTensor& v,
    const StableTensor& out, const StableTensor& grad_out,
    const StableTensor& lse, const StableTensor& delta,
    const StableTensor& dq, const StableTensor& dk, const StableTensor& dv,
    bool causal, int64_t variant, double scale
) {
    const StableTensor* ts[8]={&q,&k,&v,&out,&grad_out,&dq,&dk,&dv};
    int64_t strides[24];
    if (q.dim()!=4 || k.dim()!=4 || v.dim()!=4) return -11;
    const auto qs=q.sizes(),ks=k.sizes();
    const int64_t B=qs[0],Hq=qs[1],Hk=ks[1],NQ=qs[2],NK=ks[2],D=qs[3];
    if (Hk<=0 || Hq%Hk || (D!=64 && D!=128) || B<=0 || NQ<=0 || NK<=0 || variant<0 || variant>1) return -12;
    for (int t=0;t<8;++t) {
        const auto& x=*ts[t];
        if (!x.is_cuda() || x.get_device_index()!=q.get_device_index() || x.dim()!=4 || tensor_scalar_type(x)!=ScalarType::Half) return -10;
        const bool kv=(t==1 || t==2 || t==6 || t==7);
        const auto shape=x.sizes(),st=x.strides();
        if (shape[0]!=B || shape[1]!=(kv?Hk:Hq) || shape[2]!=(kv?NK:NQ) || shape[3]!=D || st[3]!=1) return -12;
        if (reinterpret_cast<uintptr_t>(x.data_ptr())%16) return -13;
        for (int j=0;j<3;++j) {
            if (st[j]<0 || (st[j]*2)%16) return -13;
            strides[t*3+j]=st[j];
        }
    }
    for (const auto* x : {&lse,&delta}) {
        if (!x->is_cuda() || x->get_device_index()!=q.get_device_index() || !x->is_contiguous() ||
            tensor_scalar_type(*x)!=ScalarType::Float || x->numel()!=B*Hq*NQ) return -14;
    }
    torch::stable::accelerator::DeviceGuard guard(q.get_device_index());
    return fa2_v3_bwd(q.data_ptr(),k.data_ptr(),v.data_ptr(),out.data_ptr(),grad_out.data_ptr(),
        static_cast<const float*>(lse.data_ptr()),static_cast<float*>(delta.data_ptr()),
        dq.data_ptr(),dk.data_ptr(),dv.data_ptr(),strides,B,Hq,Hk,NQ,NK,D,
        causal?1:0,static_cast<int>(variant),static_cast<float>(scale),current_hip_stream(q));
}

int64_t op_sdpa_block_sparse_sage_v3(
    const StableTensor& q,const StableTensor& k,const StableTensor& v,
    const StableTensor& lut,const StableTensor& counts,
    const StableTensor& qq,const StableTensor& kq,const StableTensor& qs_t,
    const StableTensor& ks_t,const StableTensor& kmean,const StableTensor& out,
    bool per_head,double pvthreshd,double scale
) {
    if (q.dim()!=4 || k.dim()!=4 || v.dim()!=4 || out.dim()!=4) return -11;
    const auto qsz=q.sizes(),ksz=k.sizes();
    const int64_t B=qsz[0],H=qsz[1],NQ=qsz[2],NK=ksz[2],BH=B*H,QB=(NQ+127)/128;
    if (B<=0 || H<=0 || NQ<=0 || NK<=0 || qsz[3]!=128 || ksz[0]!=B || ksz[1]!=H || ksz[3]!=128) return -12;
    const StableTensor* data[4]={&q,&k,&v,&out};
    for (int i=0;i<4;++i) {
        const auto& x=*data[i];const auto sh=x.sizes();
        if (!x.is_cuda() || x.get_device_index()!=q.get_device_index() || !x.is_contiguous() || tensor_scalar_type(x)!=ScalarType::Half) return -10;
        if (sh[0]!=B || sh[1]!=H || sh[2]!=((i==1||i==2)?NK:NQ) || sh[3]!=128) return -12;
    }
    const int64_t rows=QB*(per_head?BH:1);
    if (lut.dim()!=2 || lut.size(0)!=rows || counts.numel()!=rows) return -13;
    const StableTensor* scratch[7]={&lut,&counts,&qq,&kq,&qs_t,&ks_t,&kmean};
    for(int i=0;i<7;++i) {
        const auto& x=*scratch[i];
        const auto expected=i<2?ScalarType::Int:i<4?ScalarType::Char:ScalarType::Float;
        if(!x.is_cuda() || x.get_device_index()!=q.get_device_index() || !x.is_contiguous() || tensor_scalar_type(x)!=expected) return -14;
    }
    if(qq.numel()!=q.numel() || kq.numel()!=k.numel() || qs_t.numel()<BH*((NQ+63)/64) ||
       ks_t.numel()<BH*((NK+63)/64) || kmean.numel()!=BH*128 || pvthreshd!=0.0) return -15;
    torch::stable::accelerator::DeviceGuard guard(q.get_device_index());
    return rdna2_block_sparse_sage_v3_launch(q.data_ptr(),k.data_ptr(),v.data_ptr(),
        static_cast<const int32_t*>(lut.data_ptr()),static_cast<const int32_t*>(counts.data_ptr()),
        static_cast<int8_t*>(qq.data_ptr()),static_cast<int8_t*>(kq.data_ptr()),
        static_cast<float*>(qs_t.data_ptr()),static_cast<float*>(ks_t.data_ptr()),static_cast<float*>(kmean.data_ptr()),
        out.data_ptr(),BH,NQ,NK,lut.size(1),per_head?1:0,static_cast<float>(pvthreshd),static_cast<float>(scale),current_hip_stream(q));
}

// Python C-API helper for hardware 2-Tier CU probe (zero PyTorch tensor overhead)
PyObject* py_device_profile(PyObject* /*self*/, PyObject* args) {
    int dev = 0;
    if (!PyArg_ParseTuple(args, "|i", &dev)) return nullptr;
    rdna2_device_profile_t prof{};
    int rc = rdna2_runtime_get_profile(dev, &prof);
    if (rc != 0) {
        PyErr_Format(PyExc_RuntimeError, "rdna2_runtime_get_profile(%d) failed with rc=%d", dev, rc);
        return nullptr;
    }
    PyObject* d = PyDict_New();
    if (!d) return nullptr;
    auto set_i = [&](const char* k, long long v) {
        PyObject* o = PyLong_FromLongLong(v);
        PyDict_SetItemString(d, k, o);
        Py_DECREF(o);
    };
    auto set_u = [&](const char* k, unsigned long long v) {
        PyObject* o = PyLong_FromUnsignedLongLong(v);
        PyDict_SetItemString(d, k, o);
        Py_DECREF(o);
    };
    auto set_s = [&](const char* k, const char* v) {
        PyObject* o = PyUnicode_FromString(v);
        PyDict_SetItemString(d, k, o);
        Py_DECREF(o);
    };
    set_i("device_index", prof.device_index);
    set_s("arch", prof.arch);
    set_i("reported_multiprocessors", prof.reported_multiprocessors);
    set_i("physical_compute_units", prof.physical_compute_units);
    set_i("cooperative_compute_units", prof.cooperative_compute_units);
    set_i("cu_per_multiprocessor", prof.cu_per_multiprocessor);
    set_i("cu_count_verified", prof.cu_count_verified);
    set_i("is_rdna2", prof.is_rdna2);
    set_i("is_flagship_80cu", prof.is_flagship_80cu);
    set_u("shared_mem_per_block", prof.shared_mem_per_block);
    set_u("shared_mem_per_multiprocessor", prof.shared_mem_per_multiprocessor);
    set_u("total_global_bytes", prof.total_global_bytes);
    set_i("hip_runtime_version", prof.hip_runtime_version);
    return d;
}

static PyMethodDef kMethods[] = {
    {"device_profile", py_device_profile, METH_VARARGS, "Query RDNA2 2-Tier CU profile via dlopen HSA."},
    {nullptr, nullptr, 0, nullptr},
};

static struct PyModuleDef kModuleDef = {
    PyModuleDef_HEAD_INIT,
    "_C",
    "torch-rdna2 PyTorch Stable ABI (abi3) host extension",
    -1,
    kMethods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

#include "mission3_ops.inc"
#include "gguf_ops_v03.inc"
#include "sage_ops_v03.inc"
#include "brick_ops_v03.inc"
#include "causal_conv_ops_v04.inc"

} // namespace

STABLE_TORCH_LIBRARY(torch_rdna2, m) {
    m.def("causal_vae_norm(Tensor x, Tensor gamma, Tensor? bias, float scale, bool silu) -> Tensor");
    m.def("fp16_conv3d(Tensor x, Tensor weight, Tensor? bias=None, Tensor? residual=None, Tensor? cache=None, int[] stride=[1,1,1], int[] padding=[0,0,0], int pad_zero_t=0, Tensor? packed_weight=None, bool upsample2x=False, int residual_mode=0) -> Tensor");
    m.def("sdpa_v03_fwd(Tensor q, Tensor k, Tensor v, Tensor(a!) out, Tensor(b!)? lse, Tensor? cu_q, Tensor? cu_k, Tensor(c!)? status, int max_q, int max_k, int window_left, int window_right, bool causal, float scale) -> int");
    m.def("fa2_v03_bwd(Tensor q, Tensor k, Tensor v, Tensor out, Tensor grad_out, Tensor lse, Tensor(a!) delta, Tensor(b!) dq, Tensor(c!) dk, Tensor(d!) dv, Tensor? cu_q, Tensor? cu_k, Tensor(e!)? status, int max_q, int max_k, int window_left, int window_right, bool causal, int variant, float scale) -> int");
    m.def("head_rmsnorm_rope_(Tensor(a!) q, Tensor(b!) k, Tensor frequencies, Tensor q_weight, Tensor k_weight, float eps, int rot_dim) -> int");
    BRICK_V03_SCHEMAS(m)
    m.def("sdpa_sage_v35(Tensor q, Tensor k_hnd, Tensor v_hnd, Tensor(a!) qq, Tensor(b!) kq, Tensor(c!) qs, Tensor(d!) ks, Tensor(e!) kmean, Tensor(f!) out, bool causal, float scale) -> int");
    m.def("q8_1_quant_v03(Tensor x, Tensor(a!) q, Tensor(b!) ds) -> int");
    m.def("gguf_gemm_v03(Tensor q, Tensor ds, Tensor w, Tensor(a!) c, Tensor? bias, int qt) -> int");
    m.def("sdpa_v2_masked_fwd(Tensor q, Tensor mask, Tensor k, Tensor v, Tensor(a!) out, Tensor(b!)? lse, bool causal, float scale) -> int");
    m.def("fa2_bwd_strided(Tensor q, Tensor k, Tensor v, Tensor out, Tensor grad_out, Tensor lse, Tensor(a!) delta, Tensor(b!) dq, Tensor(c!) dk, Tensor(d!) dv, bool causal, int variant, float scale) -> int");
    m.def("sdpa_block_sparse_sage_v3(Tensor q, Tensor k, Tensor v, Tensor lut, Tensor valid_block_num, Tensor(a!) qq, Tensor(b!) kq, Tensor(c!) qs, Tensor(d!) ks, Tensor(e!) kmean, Tensor(f!) out, bool lut_per_head, float pvthreshd, float scale) -> int");
    m.def("sdpa_v2_fwd(Tensor q, Tensor k, Tensor v, Tensor(a!) out, Tensor(b!)? lse, bool causal, float scale) -> int");
    m.def("fa2_bwd(Tensor q, Tensor k, Tensor v, Tensor out, Tensor grad_out, Tensor lse, Tensor(a!) delta, Tensor(b!) dq, Tensor(c!) dk, Tensor(d!) dv, bool causal, bool split_st_dpt, float scale) -> int");
    m.def("sdpa_idol_flash_d64(Tensor q, Tensor k, Tensor v, Tensor(a!) k_scr, Tensor(b!) v_scr, Tensor(c!) out, bool kv_already_hnd_f16, float scale) -> int");
    m.def("sdpa_idol_sage_d64(Tensor q, Tensor k, Tensor v, Tensor(a!) qq, Tensor(b!) kq, Tensor(c!) qs, Tensor(d!) ks, Tensor(e!) v_scr, Tensor(f!) out, bool v_already_hnd_f16, float scale) -> int");
    m.def("sdpa_seplab_d64(Tensor q, Tensor k, Tensor v, Tensor(a!) out, float scale, int mode) -> int");
    m.def("sdpa_pope_fwd(Tensor q, Tensor k, Tensor v, Tensor(a!) out, float scale) -> int");
    m.def("sdpa_sage_v3(Tensor q, Tensor k_hnd, Tensor v_hnd, Tensor(a!) qq, Tensor(b!) kq, Tensor(c!) qs, Tensor(d!) ks, Tensor(e!) kmean, Tensor(f!) out, bool causal, float scale) -> int");
    m.def("sdpa_sage2_v4(Tensor q, Tensor k_hnd, Tensor v_hnd, Tensor(a!) qq, Tensor(b!) kq, Tensor(c!) qs, Tensor(d!) ks, Tensor(e!) kmean, Tensor(f!) vpack, Tensor(g!) vscale, Tensor(h!) vsum, Tensor(i!) vmean, Tensor(j!) out, bool causal, bool center_k, float scale) -> int");
    m.def("int8_gemm(Tensor a, Tensor b, Tensor(a!) c, Tensor sa, Tensor sb, Tensor? bias, Tensor? residual, Tensor? residual_scale, Tensor(b!)? splitk_ws, bool scalar_b, bool separate_fma, int split_k, int candidate_id) -> int");
    m.def("convrot256_quant_v2(Tensor x, Tensor(a!) y, Tensor(b!) s, int act_mode, bool do_convrot) -> int");
    m.def("rmsnorm_fwd(Tensor x, Tensor w, Tensor(a!) y, Tensor(b!)? rstd, float eps) -> int");
    m.def("rmsnorm_bwd(Tensor x, Tensor w, Tensor dy, Tensor rstd, Tensor(a!) dx, Tensor(b!) dw, Tensor(c!) dw_partial) -> int");
    m.def("swiglu_fwd(Tensor x, Tensor(a!) y) -> int");
    m.def("swiglu_bwd(Tensor x, Tensor dy, Tensor(a!) dx) -> int");
    m.def("l2norm_scale(Tensor x, Tensor gamma, Tensor(a!) y) -> int");
    m.def("conv1d_fwd(Tensor x, Tensor w, Tensor? bias, Tensor(a!) y, int stride, int dilation, int padding, int groups) -> int");
    m.def("exact_adamw_multi(Tensor params_ptrs, Tensor grads_ptrs, Tensor exp_avgs_ptrs, Tensor exp_avg_sqs_ptrs, Tensor sizes_t, Tensor offsets_t, Tensor? found_inf, int total_elems, float lr, float beta1, float beta2, float eps, float wd, int step) -> int");
}

STABLE_TORCH_LIBRARY_IMPL(torch_rdna2, CUDA, m) {
    m.impl("causal_vae_norm", TORCH_BOX(&op_causal_vae_norm_v04));
    m.impl("fp16_conv3d", TORCH_BOX(&op_fp16_conv3d_v04));
    m.impl("sdpa_v03_fwd", TORCH_BOX(&op_sdpa_v03_fwd));
    m.impl("fa2_v03_bwd", TORCH_BOX(&op_fa2_v03_bwd));
    m.impl("head_rmsnorm_rope_", TORCH_BOX(&op_head_rmsnorm_rope));
    BRICK_V03_IMPLEMENTATIONS(m)
    m.impl("sdpa_sage_v35", TORCH_BOX(&op_sdpa_sage_v35));
    m.impl("q8_1_quant_v03", TORCH_BOX(&op_q8_1_quant_v03));
    m.impl("gguf_gemm_v03", TORCH_BOX(&op_gguf_gemm_v03));
    m.impl("sdpa_v2_masked_fwd", TORCH_BOX(&op_sdpa_v2_masked_fwd));
    m.impl("fa2_bwd_strided", TORCH_BOX(&op_fa2_bwd_strided));
    m.impl("sdpa_block_sparse_sage_v3", TORCH_BOX(&op_sdpa_block_sparse_sage_v3));
    m.impl("sdpa_v2_fwd", TORCH_BOX(&op_sdpa_v2_fwd));
    m.impl("fa2_bwd", TORCH_BOX(&op_fa2_bwd));
    m.impl("sdpa_idol_flash_d64", TORCH_BOX(&op_sdpa_idol_flash_d64));
    m.impl("sdpa_idol_sage_d64", TORCH_BOX(&op_sdpa_idol_sage_d64));
    m.impl("sdpa_seplab_d64", TORCH_BOX(&op_sdpa_seplab_d64));
    m.impl("sdpa_pope_fwd", TORCH_BOX(&op_sdpa_pope_fwd));
    m.impl("sdpa_sage_v3", TORCH_BOX(&op_sdpa_sage_v3));
    m.impl("sdpa_sage2_v4", TORCH_BOX(&op_sdpa_sage2_v4));
    m.impl("int8_gemm", TORCH_BOX(&op_int8_gemm));
    m.impl("convrot256_quant_v2", TORCH_BOX(&op_convrot256_quant_v2));
    m.impl("rmsnorm_fwd", TORCH_BOX(&op_rmsnorm_fwd));
    m.impl("rmsnorm_bwd", TORCH_BOX(&op_rmsnorm_bwd));
    m.impl("swiglu_fwd", TORCH_BOX(&op_swiglu_fwd));
    m.impl("swiglu_bwd", TORCH_BOX(&op_swiglu_bwd));
    m.impl("l2norm_scale", TORCH_BOX(&op_l2norm_scale));
    m.impl("conv1d_fwd", TORCH_BOX(&op_conv1d_fwd));
    m.impl("exact_adamw_multi", TORCH_BOX(&op_exact_adamw_multi));
}

PyMODINIT_FUNC PyInit__C(void) {
    return PyModule_Create(&kModuleDef);
}
