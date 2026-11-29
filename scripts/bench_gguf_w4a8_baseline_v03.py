#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Real MiniMax-H3 GGUF (Q4_0 & Q5_K) Linear baseline & W4A8 (Q8_1 FP32 d,sum) oracle harness.

Measures on RX 6900 XT (gfx1030):
  1. Baseline 1: Eager GGUF FP32 dequantize + FP32 rocBLAS F.linear (median ms, eff TF/s, temp VRAM MiB).
  2. Baseline 2: Eager GGUF FP16 dequantize + FP16 rocBLAS F.linear (median ms, eff TF/s, temp VRAM MiB).
  3. Exact W4A8 / W5A8 Oracle: Per-32-element Q8_1 activation quantization with FP32 (d, sum)
     against exact stored GGUF integer codes & scales (zero weight re-quantization), across:
       - realistic DiT activations (calibrated to captured H3 QKV statistics when provided),
       - pre-norm DiT channel outlier spikes (|x| ~ 50..200, contrasted vs per-row INT8),
       - extreme pre-norm spikes (|x| > 65504) proving FP32 (d, sum) survives where FP16 overflows.
  4. Tiny control/output gate bypass cases (N < 256: video_out N=96, audio_out N=32).

All output JSON fields are strictly sanitized (basename + SHA-256 only; zero local paths).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
import re
import statistics
import sys
import time
import warnings
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

import gguf
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
PRIVATE_PATH_RE = re.compile(r"/(?:home|mnt|Users)/[^\s\"']+|C:\\\\Users\\\\[^\s\"']+")


def _sha256_bytes(buf: memoryview | bytes) -> str:
    return hashlib.sha256(buf).hexdigest()


def _load_external_dequant_module(dequant_py: Path) -> Any:
    spec = importlib.util.spec_from_file_location("_ext_gguf_dequant", str(dequant_py))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load dequant module spec from {dequant_py.name}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _find_gguf_tensor(reader: gguf.GGUFReader, key: str) -> Any:
    hits = [t for t in reader.tensors if t.name == key]
    if len(hits) != 1:
        raise KeyError(f"Expected 1 tensor named {key!r}, found {len(hits)}")
    return hits[0]


def _logical_2d_shape(reader: gguf.GGUFReader, tensor: Any) -> tuple[int, int]:
    field = reader.get_field(f"comfy.gguf.orig_shape.{tensor.name}")
    if field is not None:
        dims = tuple(int(field.parts[idx][0]) for idx in field.data)
    else:
        dims = tuple(int(v) for v in reversed(tensor.shape))
    if len(dims) != 2:
        raise ValueError(f"Expected 2D weight for {tensor.name}, got {dims}")
    return int(dims[0]), int(dims[1])


def _get_q5k_scale_min(scales_u8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack 12-byte K-quant packed 6-bit (sc[8], m[8]) per 256-element super-block."""
    n_blocks = scales_u8.shape[0]
    s = scales_u8.view(torch.uint8).reshape(n_blocks, 3, 4)
    d, m, m_d = torch.split(s, 1, dim=-2)
    sc = torch.cat([d & 0x3F, (m_d & 0x0F) | ((d >> 2) & 0x30)], dim=-1)
    mn = torch.cat([m & 0x3F, (m_d >> 4) | ((m >> 2) & 0x30)], dim=-1)
    return sc.reshape(n_blocks, 8), mn.reshape(n_blocks, 8)


@torch.no_grad()
def _extract_exact_gguf_subblocks32(
    raw_u8: torch.Tensor,
    qtype: gguf.GGMLQuantizationType,
    shape_nk: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract exact per-32-element integer codes & FP32 affine parameters (zero re-quantization!).

    Returns:
      q_int8:  [N, K // 32, 32] int8 exact integer weight codes (in [-8..7] for Q4_0, [0..31] for Q5_K)
      eff_d:   [N, K // 32] float32 exact sub-block scale
      eff_min: [N, K // 32] float32 exact sub-block subtracted min (0 for symmetric Q4_0)
    such that exact weight w[n, b*32 + j] == eff_d[n, b] * q_int8[n, b, j] - eff_min[n, b].
    """
    N, K = shape_nk
    if K % 32 != 0:
        raise ValueError(f"K={K} must be divisible by 32")
    n_sub = K // 32
    total_elems = N * K

    if qtype == gguf.GGMLQuantizationType.Q4_0:
        n_blocks = total_elems // 32
        blocks = raw_u8.reshape(n_blocks, 18)
        d_f32 = blocks[:, :2].contiguous().view(torch.float16).squeeze(-1).to(torch.float32)
        qs = blocks[:, 2:].contiguous()  # [n_blocks, 16]
        lo = (qs & 0x0F).to(torch.int8) - 8
        hi = (qs >> 4).to(torch.int8) - 8
        q_i8 = torch.cat([lo, hi], dim=1)  # [n_blocks, 32] matching GGML Q4_0 layout
        eff_min = torch.zeros_like(d_f32)
        return q_i8.reshape(N, n_sub, 32), d_f32.reshape(N, n_sub), eff_min.reshape(N, n_sub)

    if qtype == gguf.GGMLQuantizationType.Q5_K:
        if K % 256 != 0:
            raise ValueError(f"Q5_K requires K={K} divisible by 256")
        n_super = total_elems // 256
        blocks = raw_u8.reshape(n_super, 176)
        d_f32 = blocks[:, 0:2].contiguous().view(torch.float16).to(torch.float32)      # [n_super, 1]
        dmin_f32 = blocks[:, 2:4].contiguous().view(torch.float16).to(torch.float32)   # [n_super, 1]
        scales = blocks[:, 4:16].contiguous()
        qh = blocks[:, 16:48].contiguous()
        qs = blocks[:, 48:176].contiguous()

        sc, mn = _get_q5k_scale_min(scales)  # [n_super, 8] uint8
        eff_d = (d_f32 * sc.to(torch.float32)).reshape(N, n_sub)
        eff_min = (dmin_f32 * mn.to(torch.float32)).reshape(N, n_sub)

        shifts2 = torch.tensor([0, 4], device=raw_u8.device, dtype=torch.uint8).reshape(1, 1, 2, 1)
        shifts8 = torch.arange(8, device=raw_u8.device, dtype=torch.uint8).reshape(1, 1, 8, 1)
        ql = ((qs.reshape(n_super, 4, 1, 32) >> shifts2) & 0x0F).reshape(n_super, 8, 32)
        qh_bits = ((qh.reshape(n_super, 1, 1, 32) >> shifts8) & 0x01).reshape(n_super, 8, 32)
        q_u5 = (ql | (qh_bits << 4)).to(torch.int8)  # [0..31] fits signed int8 exactly!
        return q_u5.reshape(N, n_sub, 32), eff_d, eff_min

    raise ValueError(f"Unsupported GGUF quantization type: {qtype}")


@torch.no_grad()
def _quantize_q8_1_blocks(x_f32: torch.Tensor, *, scale_dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [M, K] FP32 activations into Q8_1 32-element blocks.

    When `scale_dtype=torch.float32`, stores `(d, sum)` in FP32 so pre-norm spikes
    exceeding FP16 max (65504) never overflow. When `scale_dtype=torch.float16`,
    simulates standard FP16 `half2(d, s)` storage to test overflow behavior.
    """
    M, K = x_f32.shape
    xb = x_f32.reshape(M, K // 32, 32)
    amax = xb.abs().amax(dim=-1)  # [M, n_sub] fp32
    d = amax / 127.0
    inv_d = torch.where(amax > 0.0, 127.0 / amax, torch.zeros_like(amax))
    q_i8 = torch.round(xb * inv_d.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    q_sum = q_i8.to(torch.int32).sum(dim=-1).to(torch.float32)
    if scale_dtype == torch.float16:
        d_stored = d.to(torch.float16).to(torch.float32)
        s_stored = (d_stored * q_sum).to(torch.float16).to(torch.float32)
    else:
        d_stored = d
        s_stored = d * q_sum
    return q_i8, d_stored, s_stored


@torch.no_grad()
def _w4a8_q8_1_exact_gemm_oracle(
    x_f32: torch.Tensor,
    q_w_i8: torch.Tensor,
    eff_d_w: torch.Tensor,
    eff_min_w: torch.Tensor,
    *,
    scale_dtype: torch.dtype = torch.float32,
    n_chunk: int = 512,
) -> torch.Tensor:
    """Exact hardware-faithful W4A8/W5A8 v_dot4c_i32_i8 + per-32-block FP32 accumulation oracle.

    Each 32-element int8xint8 dot has max magnitude <= 32 * 127 * 31 = 125,984, which is
    100% exact in both INT32 and IEEE-754 FP32 (24-bit mantissa = 16,777,216) / FP64.
    Accumulating `(d_a * eff_d_w) * int32_dot - eff_min_w * s_a` across sub-blocks in FP32
    matches the exact register accumulation of the proposed gfx1030 kernel.
    """
    M, K = x_f32.shape
    N, n_sub, _ = q_w_i8.shape
    q_a_i8, d_a, s_a = _quantize_q8_1_blocks(x_f32, scale_dtype=scale_dtype)
    # Permute sub-block first so batched matmul computes exact per-sub-block 32-elem dots:
    # A_sub: [n_sub, M, 32], B_sub^T: [n_sub, 32, n_chunk] -> exact integer dot in float32!
    a_sub = q_a_i8.permute(1, 0, 2).contiguous().to(torch.float32)  # exact ints in [-127..127]
    d_a_t = d_a.transpose(0, 1).contiguous()  # [n_sub, M]
    s_a_t = s_a.transpose(0, 1).contiguous()  # [n_sub, M]

    out = torch.empty((M, N), device=x_f32.device, dtype=torch.float32)
    has_min = bool((eff_min_w != 0).any().item())

    for n0 in range(0, N, n_chunk):
        n1 = min(N, n0 + n_chunk)
        w_sub_t = q_w_i8[n0:n1].permute(1, 2, 0).contiguous().to(torch.float32)  # [n_sub, 32, Nc] exact ints
        dw_sub = eff_d_w[n0:n1].transpose(0, 1).contiguous()  # [n_sub, Nc]
        # Each bmm element is an exact integer in [-125984, +125984] (<< 2^24)!
        int_dots = torch.bmm(a_sub, w_sub_t)  # [n_sub, M, Nc]
        acc = (int_dots * d_a_t.unsqueeze(-1) * dw_sub.unsqueeze(1)).sum(dim=0)
        if has_min:
            mw_sub = eff_min_w[n0:n1].transpose(0, 1).contiguous()  # [n_sub, Nc]
            # sum_{b} s_a[b, m] * eff_min_w[b, n] = s_a @ eff_min_w^T
            acc = acc - torch.matmul(s_a, eff_min_w[n0:n1].transpose(0, 1))
        out[:, n0:n1] = acc
    return out


@torch.no_grad()
def _per_row_int8_gemm_oracle(x_f32: torch.Tensor, w_ref_f32: torch.Tensor) -> torch.Tensor:
    """Unrotated per-row INT8 activation + per-row INT8 weight oracle (for outlier comparison)."""
    amax_x = x_f32.abs().amax(dim=-1, keepdim=True)
    sx = torch.where(amax_x > 0, amax_x / 127.0, torch.ones_like(amax_x))
    qx = torch.round(x_f32 / sx).clamp(-127.0, 127.0).to(torch.float32)

    amax_w = w_ref_f32.abs().amax(dim=-1, keepdim=True)
    sw = torch.where(amax_w > 0, amax_w / 127.0, torch.ones_like(amax_w))
    qw = torch.round(w_ref_f32 / sw).clamp(-127.0, 127.0).to(torch.float32)
    return F.linear(qx, qw) * (sx * sw.squeeze(-1).unsqueeze(0))


def _error_metrics(cand: torch.Tensor, ref: torch.Tensor) -> dict[str, Any]:
    finite = bool(torch.isfinite(cand).all().item())
    if not finite:
        n_nonfinite = int((~torch.isfinite(cand)).sum().item())
        return {
            "finite": False,
            "nonfinite_elements": n_nonfinite,
            "nrmse": None,
            "snr_db": None,
            "cosine": None,
            "max_abs": None,
        }
    c64 = cand.to(torch.float64)
    r64 = ref.to(torch.float64)
    diff = c64 - r64
    ref_norm = float(torch.linalg.vector_norm(r64).item())
    diff_norm = float(torch.linalg.vector_norm(diff).item())
    nrmse = diff_norm / max(ref_norm, 1e-30)
    snr_db = -20.0 * math.log10(max(nrmse, 1e-30))
    cos = float(
        (torch.sum(c64 * r64) / (torch.linalg.vector_norm(c64) * max(ref_norm, 1e-30))).item()
    )
    max_abs = float(diff.abs().max().item())
    rmse = float(math.sqrt(float(torch.mean(diff * diff).item())))
    return {
        "finite": True,
        "nonfinite_elements": 0,
        "rmse": round(rmse, 8),
        "nrmse": round(nrmse, 8),
        "snr_db": round(snr_db, 4),
        "cosine": round(cos, 8),
        "max_abs": round(max_abs, 8),
    }


def _time_cuda_fn(fn, *, warmup: int = 2, iters: int = 5) -> dict[str, Any]:
    for _ in range(warmup):
        out = fn()
        del out
    torch.cuda.synchronize()
    samples_ms: list[float] = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        out = fn()
        ev1.record()
        torch.cuda.synchronize()
        samples_ms.append(float(ev0.elapsed_time(ev1)))
        del out
    return {
        "median_ms": round(float(statistics.median(samples_ms)), 4),
        "min_ms": round(float(min(samples_ms)), 4),
        "max_ms": round(float(max(samples_ms)), 4),
        "samples_ms": [round(v, 4) for v in samples_ms],
    }


def _measure_peak_vram_mib(fn) -> dict[str, float]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base_bytes = int(torch.cuda.memory_allocated())
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    peak_bytes = int(torch.cuda.max_memory_allocated())
    out_bytes = int(out.numel() * out.element_size())
    del out
    gc.collect()
    torch.cuda.empty_cache()
    total_delta_mib = (peak_bytes - base_bytes) / (1024.0 * 1024.0)
    temp_only_mib = max(0.0, (peak_bytes - base_bytes - out_bytes) / (1024.0 * 1024.0))
    return {
        "total_delta_peak_mib": round(total_delta_mib, 3),
        "output_tensor_mib": round(out_bytes / (1024.0 * 1024.0), 3),
        "temp_dequant_peak_mib": round(temp_only_mib, 3),
    }


def _inspect_captured_h3_qkv_stats(qkv_pt: Path | None) -> tuple[dict[str, Any] | None, torch.Tensor | None]:
    if qkv_pt is None or not qkv_pt.is_file():
        return None, None
    payload = torch.load(str(qkv_pt), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "q" not in payload:
        return None, None
    q = payload["q"].float()
    v = payload["v"].float()
    q_abs = q.abs()
    v_abs = v.abs()
    # Extract a 1024-row slice of real H3 [16200, 7168] V-activations (including prefix + video rows)
    v_2d = v.permute(0, 2, 1, 3).reshape(-1, v.shape[1] * v.shape[3])
    idx = torch.linspace(0, v_2d.shape[0] - 1, 1024).long()
    real_v_slice = v_2d[idx].contiguous().clone()
    stats = {
        "artifact_name": qkv_pt.name,
        "q_shape": list(q.shape),
        "q_std": round(float(q.std().item()), 6),
        "q_abs_max": round(float(q_abs.max().item()), 6),
        "v_std": round(float(v.std().item()), 6),
        "v_abs_max": round(float(v_abs.max().item()), 6),
    }
    del payload, q, v, q_abs, v_abs, v_2d
    gc.collect()
    return stats, real_v_slice


def _benchmark_gguf_checkpoint(
    gguf_path: Path,
    dequant_mod: Any,
    tensor_keys: list[str],
    m_sizes: list[int],
    act_std: float,
    real_k7168_slice: torch.Tensor | None = None,
    oracle_m: int = 1024,
) -> dict[str, Any]:
    reader = gguf.GGUFReader(str(gguf_path), mode="r")
    layers_out: list[dict[str, Any]] = []

    for key in tensor_keys:
        t_info = _find_gguf_tensor(reader, key)
        qtype = t_info.tensor_type
        shape_nk = _logical_2d_shape(reader, t_info)
        N, K = shape_nk

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
            raw_cpu = torch.from_numpy(np.array(t_info.data, copy=True))
        raw_sha256 = _sha256_bytes(memoryview(t_info.data).cast("B"))
        raw_gpu = raw_cpu.to(device="cuda", dtype=torch.uint8).contiguous()

        def _dequant_exact_fp32() -> torch.Tensor:
            return dequant_mod.dequantize(raw_gpu, qtype, shape_nk, dtype=torch.float32).to(torch.float32)

        def _dequant_comfy_default_fp32() -> torch.Tensor:
            # Matches GGMLLayer.get_weight default (dequant_dtype=None -> dtype=float32)
            return dequant_mod.dequantize(raw_gpu, qtype, shape_nk, dtype=None).to(torch.float32)

        def _dequant_fp16() -> torch.Tensor:
            return dequant_mod.dequantize(raw_gpu, qtype, shape_nk, dtype=torch.float16).to(torch.float16)

        # 1. Verify our exact GGUF subblock parser matches eager FP32 dequant to machine precision!
        w_ref_f32 = _dequant_exact_fp32()
        q_w_i8, eff_d_w, eff_min_w = _extract_exact_gguf_subblocks32(raw_gpu, qtype, shape_nk)
        w_recon = (eff_d_w.unsqueeze(-1) * q_w_i8.to(torch.float32) - eff_min_w.unsqueeze(-1)).reshape(N, K)
        parser_max_diff = float((w_recon - w_ref_f32).abs().max().item())
        if parser_max_diff > 1e-5:
            raise AssertionError(f"GGUF subblock parser mismatch on {key} ({qtype.name}): max_diff={parser_max_diff}")
        del w_recon

        # 2. Oracle precision suite on M = oracle_m across 3 activation regimes
        torch.manual_seed(20261129)
        x_norm = torch.randn((oracle_m, K), device="cuda", dtype=torch.float32) * act_std
        ref_norm = F.linear(x_norm, w_ref_f32)
        cand_norm = _w4a8_q8_1_exact_gemm_oracle(x_norm, q_w_i8, eff_d_w, eff_min_w, scale_dtype=torch.float32)
        fp16_base_norm = F.linear(x_norm.to(torch.float16), _dequant_fp16()).to(torch.float32)

        # Regime 2: Realistic pre-norm DiT outlier channels & token spikes (|x| ~ 50..200)
        x_spike = x_norm.clone()
        spike_cols = torch.arange(0, min(K, 512), 16, device="cuda")
        x_spike[:, spike_cols] *= 35.0
        x_spike[::32, :8] = torch.linspace(-185.0, 195.0, 8, device="cuda")
        ref_spike = F.linear(x_spike, w_ref_f32)
        cand_spike_q8_1 = _w4a8_q8_1_exact_gemm_oracle(x_spike, q_w_i8, eff_d_w, eff_min_w, scale_dtype=torch.float32)
        cand_spike_per_row = _per_row_int8_gemm_oracle(x_spike, w_ref_f32)

        # Regime 3: Extreme pre-norm spike (|x| = 80,000 > FP16 max 65,504)
        x_ext = x_norm[:128].clone()
        x_ext[0, :32] = 80000.0
        x_ext[1, 32:64] = -75000.0
        ref_ext = F.linear(x_ext, w_ref_f32)
        cand_ext_fp32_scale = _w4a8_q8_1_exact_gemm_oracle(x_ext, q_w_i8, eff_d_w, eff_min_w, scale_dtype=torch.float32)
        cand_ext_fp16_scale = _w4a8_q8_1_exact_gemm_oracle(x_ext, q_w_i8, eff_d_w, eff_min_w, scale_dtype=torch.float16)
        fp16_linear_ext = F.linear(x_ext.to(torch.float16), _dequant_fp16()).to(torch.float32)

        oracle_results = {
            "oracle_M": oracle_m,
            "gguf_subblock_parser_max_abs_vs_eager_fp32": round(parser_max_diff, 9),
            "normal_calibrated_activations": {
                "act_std": round(act_std, 6),
                "act_abs_max": round(float(x_norm.abs().max().item()), 4),
                "w4a8_q8_1_fp32_scale_vs_fp32_ref": _error_metrics(cand_norm, ref_norm),
                "fp16_dequant_rocblas_vs_fp32_ref": _error_metrics(fp16_base_norm, ref_norm),
            },
            "prenorm_outlier_spikes_50_to_200": {
                "act_abs_max": round(float(x_spike.abs().max().item()), 4),
                "w4a8_q8_1_fp32_scale_vs_fp32_ref": _error_metrics(cand_spike_q8_1, ref_spike),
                "per_row_int8_unrotated_vs_fp32_ref": _error_metrics(cand_spike_per_row, ref_spike),
            },
            "extreme_spike_gt_65504_fp16_overflow_check": {
                "act_abs_max": round(float(x_ext.abs().max().item()), 1),
                "w4a8_q8_1_fp32_d_sum_vs_fp32_ref": _error_metrics(cand_ext_fp32_scale, ref_ext),
                "w4a8_q8_1_fp16_d_sum_vs_fp32_ref": _error_metrics(cand_ext_fp16_scale, ref_ext),
                "fp16_dequant_rocblas_vs_fp32_ref": _error_metrics(fp16_linear_ext, ref_ext),
            },
        }

        if real_k7168_slice is not None and K == real_k7168_slice.shape[1]:
            x_real = real_k7168_slice.to(device="cuda", dtype=torch.float32)
            ref_real = F.linear(x_real, w_ref_f32)
            cand_real = _w4a8_q8_1_exact_gemm_oracle(x_real, q_w_i8, eff_d_w, eff_min_w, scale_dtype=torch.float32)
            oracle_results["real_captured_h3_v_activations"] = {
                "rows": int(x_real.shape[0]),
                "act_abs_max": round(float(x_real.abs().max().item()), 4),
                "w4a8_q8_1_fp32_scale_vs_fp32_ref": _error_metrics(cand_real, ref_real),
            }
            del x_real, ref_real, cand_real

        del w_ref_f32, q_w_i8, eff_d_w, eff_min_w
        del x_norm, ref_norm, cand_norm, fp16_base_norm
        del x_spike, ref_spike, cand_spike_q8_1, cand_spike_per_row
        del x_ext, ref_ext, cand_ext_fp32_scale, cand_ext_fp16_scale, fp16_linear_ext
        gc.collect()
        torch.cuda.empty_cache()

        # 3. Baseline 1 (ComfyUI-GGUF default eager FP32 dequant + FP32 F.linear) & Baseline 2 (FP16)
        m_benchmarks: dict[str, Any] = {}
        deq_fp32_timing = _time_cuda_fn(_dequant_comfy_default_fp32, warmup=2, iters=5)
        deq_fp16_timing = _time_cuda_fn(_dequant_fp16, warmup=2, iters=5)

        for M in m_sizes:
            flops = 2.0 * float(M) * float(N) * float(K)
            x32 = torch.randn((M, K), device="cuda", dtype=torch.float32) * act_std

            def _run_base1_fp32() -> torch.Tensor:
                w32 = _dequant_comfy_default_fp32()
                return F.linear(x32, w32)

            vram_b1 = _measure_peak_vram_mib(_run_base1_fp32)
            time_b1 = _time_cuda_fn(_run_base1_fp32, warmup=2, iters=5)
            tflops_b1 = (flops / (time_b1["median_ms"] * 1e-3)) / 1e12
            del x32
            gc.collect()
            torch.cuda.empty_cache()

            x16 = (torch.randn((M, K), device="cuda", dtype=torch.float32) * act_std).to(torch.float16)

            def _run_base2_fp16() -> torch.Tensor:
                w16 = _dequant_fp16()
                return F.linear(x16, w16)

            vram_b2 = _measure_peak_vram_mib(_run_base2_fp16)
            time_b2 = _time_cuda_fn(_run_base2_fp16, warmup=2, iters=5)
            tflops_b2 = (flops / (time_b2["median_ms"] * 1e-3)) / 1e12
            del x16
            gc.collect()
            torch.cuda.empty_cache()

            m_benchmarks[f"M_{M}"] = {
                "M": M,
                "N": N,
                "K": K,
                "gflops": round(flops / 1e9, 4),
                "baseline1_eager_fp32_dequant_plus_fp32_linear": {
                    **time_b1,
                    "dequant_only_median_ms": deq_fp32_timing["median_ms"],
                    "effective_tflops": round(tflops_b1, 4),
                    **vram_b1,
                },
                "baseline2_eager_fp16_dequant_plus_fp16_linear": {
                    **time_b2,
                    "dequant_only_median_ms": deq_fp16_timing["median_ms"],
                    "effective_tflops": round(tflops_b2, 4),
                    **vram_b2,
                },
            }

        del raw_gpu, raw_cpu
        gc.collect()
        torch.cuda.empty_cache()

        layers_out.append(
            {
                "tensor_key": key,
                "quant_type": qtype.name,
                "shape_NK": [N, K],
                "is_tiny_gate_bypass_candidate": bool(N < 256),
                "compressed_weight_mib": round(int(t_info.n_bytes) / (1024.0 * 1024.0), 3),
                "fp16_materialized_weight_mib": round((N * K * 2) / (1024.0 * 1024.0), 3),
                "fp32_materialized_weight_mib": round((N * K * 4) / (1024.0 * 1024.0), 3),
                "fits_128mib_infinity_cache_compressed": bool(int(t_info.n_bytes) <= 96 * 1024 * 1024),
                "source_tensor_sha256": raw_sha256,
                "baselines_by_M": m_benchmarks,
                "w4a8_q8_1_oracle": oracle_results,
            }
        )

    return {
        "checkpoint_name": gguf_path.name,
        "checkpoint_size_bytes": int(gguf_path.stat().st_size),
        "gguf_package_version": gguf.__version__ if hasattr(gguf, "__version__") else "installed",
        "layers": layers_out,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="H3 GGUF (Q4_0 & Q5_K) baseline & W4A8 Q8_1 oracle benchmark")
    ap.add_argument("--q4-gguf", required=True, type=Path, help="Path to H3 Q4_0 GGUF checkpoint")
    ap.add_argument("--q5-gguf", required=False, type=Path, default=None, help="Optional path to H3 Q5_K_M GGUF checkpoint")
    ap.add_argument("--dequant-py", required=True, type=Path, help="Path to ComfyUI-GGUF dequant.py (read-only)")
    ap.add_argument("--captured-qkv", required=False, type=Path, default=None, help="Optional captured h3_qkv.pt for scale stats")
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "v03_gguf_w4a8_oracle_baseline.json",
        help="Sanitized JSON output path",
    )
    args = ap.parse_args()

    t0 = time.perf_counter()
    qkv_stats, real_v_slice = _inspect_captured_h3_qkv_stats(args.captured_qkv)
    act_std = float(qkv_stats["v_std"]) if (qkv_stats and qkv_stats.get("v_std", 0.0) > 0.0) else 0.5

    dequant_mod = _load_external_dequant_module(args.dequant_py)

    main_keys = [
        "blocks.0.attn.qkv_proj.weight",
        "blocks.0.attn.out_proj.weight",
        "blocks.0.mlp.fc1.weight",
        "blocks.0.mlp.fc2.weight",
    ]
    q4_keys = main_keys + [
        "final_layer.video_out.weight",
        "final_layer.audio_out.weight",
    ]

    checkpoints: list[dict[str, Any]] = []
    checkpoints.append(
        _benchmark_gguf_checkpoint(
            args.q4_gguf,
            dequant_mod,
            tensor_keys=q4_keys,
            m_sizes=[4800, 16200],
            act_std=act_std,
            real_k7168_slice=real_v_slice,
            oracle_m=1024,
        )
    )
    if args.q5_gguf is not None and args.q5_gguf.is_file():
        checkpoints.append(
            _benchmark_gguf_checkpoint(
                args.q5_gguf,
                dequant_mod,
                tensor_keys=main_keys,
                m_sizes=[4800, 16200],
                act_std=act_std,
                real_k7168_slice=real_v_slice,
                oracle_m=1024,
            )
        )

    q4_main_4 = [ly for ly in checkpoints[0]["layers"] if not ly["is_tiny_gate_bypass_candidate"]]
    per_block_fp32_ms_16200 = sum(
        ly["baselines_by_M"]["M_16200"]["baseline1_eager_fp32_dequant_plus_fp32_linear"]["median_ms"]
        for ly in q4_main_4
    )
    per_block_fp16_ms_16200 = sum(
        ly["baselines_by_M"]["M_16200"]["baseline2_eager_fp16_dequant_plus_fp16_linear"]["median_ms"]
        for ly in q4_main_4
    )
    per_block_gflops_16200 = sum(ly["baselines_by_M"]["M_16200"]["gflops"] for ly in q4_main_4)

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    report = {
        "schema": "torch_rdna2.v03.gguf_w4a8_oracle_baseline.v1",
        "device": torch.cuda.get_device_name(0),
        "gcn_arch_name": getattr(torch.cuda.get_device_properties(0), "gcnArchName", "gfx1030"),
        "torch_version": torch.__version__,
        "hip_version": torch.version.hip,
        "timing_method": "cuda_event_synchronized_median_5iters_2warmup",
        "miopen_guards": {
            "MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1": os.environ.get("MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1"),
            "MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53": os.environ.get("MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53"),
        },
        "captured_h3_qkv_calibration": qkv_stats,
        "h3_124f_50block_4step_projection_q4_0": {
            "M": 16200,
            "blocks_per_step": 50,
            "steps": 4,
            "per_block_4linear_tflops": round(per_block_gflops_16200 / 1000.0, 4),
            "total_4step_200block_tflops": round(per_block_gflops_16200 * 200.0 / 1000.0, 2),
            "measured_per_block_fp32_baseline_ms": round(per_block_fp32_ms_16200, 3),
            "projected_200block_fp32_baseline_s": round(per_block_fp32_ms_16200 * 0.2, 2),
            "measured_per_block_fp16_baseline_ms": round(per_block_fp16_ms_16200, 3),
            "projected_200block_fp16_baseline_s": round(per_block_fp16_ms_16200 * 0.2, 2),
            "projected_200block_w4a8_at_48tops_s": round((per_block_gflops_16200 * 200.0 / 1000.0) / 48.0, 2),
        },
        "checkpoints": checkpoints,
        "elapsed_wall_s": round(time.perf_counter() - t0, 2),
    }

    text = json.dumps(report, indent=2) + "\n"
    leak = PRIVATE_PATH_RE.search(text)
    if leak:
        raise RuntimeError(f"Refusing to write unsanitized path token: {leak.group(0)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"Wrote sanitized baseline & oracle report to {args.out.name} ({len(text)} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
