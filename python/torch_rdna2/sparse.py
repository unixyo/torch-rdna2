# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Explicit, guarded Tier-2 block-sparse Sage for long video DiT self-attention.

This is an approximation built on the INT8-QK / FP16-PV `sdpa_block_sparse_sage_v3`
kernel. Two explicit opt-in entry points are provided:
- `block_sparse_sage_attention`: static 3D-local/union LUT with mandatory sampled
  dense-reference quality checks and exact dense fallback on every sparse call.
- `dynamic_block_sparse_sage_attention`: per-head content-adaptive `Q_pool @ K_pool^T`
  Top-K or CDF LUT with the same strict `SparseQualityPolicy` enabled by default;
  bypassing per-call dense verification requires passing BOTH `quality=None` and
  `allow_unchecked=True` explicitly.

A sampled check is evidence only about those rows, not proof of whole-video visual
quality. No global SDPA hook enables sparse attention implicitly.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Literal

import torch

from ._loader import load_extension
from .runtime import is_rdna2_device

_MIN_VIDEO_TOKENS = 12000
_BM, _BN = 128, 64


@dataclass(frozen=True)
class SparseSchedule:
    """Protect early denoising and first/last DiT blocks."""
    warmup_fraction: float = 0.25
    boundary_blocks: int = 2

    def __post_init__(self) -> None:
        if not 0.20 <= self.warmup_fraction <= 0.25:
            raise ValueError("dense warmup must cover 20–25% of denoising steps")
        if self.boundary_blocks not in (2, 3, 4):
            raise ValueError("first/last boundary protection must cover 2–4 blocks")

    def dense_reason(self, step_index: int, total_steps: int,
                     block_index: int, total_blocks: int) -> str | None:
        if total_steps <= 0 or total_blocks <= 0:
            raise ValueError("total_steps and total_blocks must be positive")
        if not 0 <= step_index < total_steps or not 0 <= block_index < total_blocks:
            raise ValueError("step/block indices are zero-based and must be in range")
        if step_index < math.ceil(total_steps * self.warmup_fraction):
            return "dense_warmup"
        if (block_index < self.boundary_blocks or
                block_index >= total_blocks - self.boundary_blocks):
            return "dense_boundary_block"
        return None


@dataclass(frozen=True)
class SparseQualityPolicy:
    """Measured per-call sampled quality gate; no passed=True bypass exists."""
    max_nrmse: float = 0.05
    min_cosine: float = 0.999
    sample_rows: int = 32

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_nrmse) or not 0 < self.max_nrmse <= 0.05:
            raise ValueError("max_nrmse must be finite and in (0, 0.05]")
        if not math.isfinite(self.min_cosine) or not 0.999 <= self.min_cosine <= 1:
            raise ValueError("min_cosine must be in [0.999, 1]")
        if not isinstance(self.sample_rows, int) or self.sample_rows < 16:
            raise ValueError("quality checks require at least 16 query rows")


@dataclass(frozen=True)
class VideoSparsePlan:
    """Validated shared-head LUT, constructed by make_video_sparse_plan()."""
    video_grid: tuple[int, int, int]
    prefix_tokens: int
    local_radius: tuple[int, int, int]
    anchor_blocks: tuple[int, ...]
    lut: torch.Tensor
    valid_block_num: torch.Tensor
    requested_sparsity: float
    actual_sparsity: float
    fingerprint: str
    _lut_version: int
    _count_version: int

    @property
    def sequence_length(self) -> int:
        return self.prefix_tokens + math.prod(self.video_grid)

    def to(self, device: torch.device | str) -> "VideoSparsePlan":
        if self.lut._version != self._lut_version or self.valid_block_num._version != self._count_version:
            raise ValueError("cannot move a sparse plan modified after validation")
        lut = self.lut.to(device=device)
        counts = self.valid_block_num.to(device=device)
        return VideoSparsePlan(
            self.video_grid, self.prefix_tokens, self.local_radius, self.anchor_blocks, lut, counts,
            self.requested_sparsity, self.actual_sparsity, self.fingerprint,
            lut._version, counts._version,
        )

    def validate_for(self, q: torch.Tensor) -> None:
        if self.prefix_tokens < 0 or 0 not in self.anchor_blocks:
            raise ValueError("invalid prefix/sink metadata")
        if q.shape[2] != self.sequence_length:
            raise ValueError("video grid/LUT sequence length does not match tensors")
        if self.lut.device != q.device or self.valid_block_num.device != q.device:
            raise ValueError("move the plan to the attention tensor device first")
        if (self.lut._version != self._lut_version or
                self.valid_block_num._version != self._count_version):
            raise ValueError("sparse LUT was modified after validation; rebuild the plan")
        qb = (self.sequence_length + _BM - 1) // _BM
        if (self.lut.ndim != 2 or self.lut.shape[0] != qb or
                self.valid_block_num.shape != (qb,) or
                self.lut.dtype != torch.int32 or
                self.valid_block_num.dtype != torch.int32 or
                not self.lut.is_contiguous() or
                not self.valid_block_num.is_contiguous()):
            raise ValueError("invalid sparse plan tensor metadata")


def _grid_tuple(grid: tuple[int, int, int]) -> tuple[int, int, int]:
    if len(grid) != 3 or any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in grid):
        raise ValueError("video_grid must contain three positive integer dimensions (time, height, width)")
    grid = tuple(grid)
    if grid[0] < 2 or math.prod(grid) < _MIN_VIDEO_TOKENS:
        raise ValueError("Tier-2 sparse attention is video-only with S >= 12000; Image DiT S <= 5000 is NO-GO")
    return grid


def _local_rows(grid: tuple[int, int, int],
                radius: tuple[int, int, int], prefix_tokens: int = 0) -> list[set[int]]:
    """Union all 3D neighbours of every token in each 128-query block."""
    nt, nh, nw = grid
    if len(radius) != 3 or any(not isinstance(v, int) or v < 0 for v in radius):
        raise ValueError("local_radius must contain three nonnegative integers")
    rt, rh, rw = radius
    n = prefix_tokens + nt * nh * nw
    rows: list[set[int]] = []
    for start in range(0, n, _BM):
        # Conditioning/text/audio prefix queries remain fully dense. A mixed
        # prefix/video query tile is also dense, avoiding per-token ambiguity.
        if start < prefix_tokens:
            rows.append(set(range((n + _BN - 1) // _BN)))
            continue
        kept: set[int] = set()
        for token in range(start, min(n, start + _BM)):
            t, rem = divmod(token - prefix_tokens, nh * nw)
            h, w = divmod(rem, nw)
            for tt in range(max(0, t - rt), min(nt, t + rt + 1)):
                for hh in range(max(0, h - rh), min(nh, h + rh + 1)):
                    lo = prefix_tokens + (tt * nh + hh) * nw + max(0, w - rw)
                    hi = prefix_tokens + (tt * nh + hh) * nw + min(nw - 1, w + rw)
                    kept.update(range(lo // _BN, hi // _BN + 1))
        rows.append(kept)
    return rows


def make_video_sparse_plan(
    video_grid: tuple[int, int, int], *, sparsity: float = 0.65,
    prefix_tokens: int = 0,
    local_radius: tuple[int, int, int] = (1, 1, 1),
    anchor_blocks: tuple[int, ...] = (0,),
    union_mask: torch.Tensor | None = None,
    device: torch.device | str = "cpu",
) -> VideoSparsePlan:
    """Build sorted SGPR LUTs from 3D-local UNION caller mask UNION anchors.

    The sink block 0 is unconditional even if anchor_blocks omits it. All
    conditioning-prefix key blocks are anchors, and prefix queries stay dense. Every
    local/union/anchor block is retained even when it exceeds the requested
    density. Remaining budget uses geometric proximity, not a claimed learned
    saliency predictor. LUT construction happens outside timed attention.
    """
    grid = _grid_tuple(video_grid)
    if not math.isfinite(sparsity) or not 0 <= sparsity <= 0.75:
        raise ValueError("sparsity must be finite and in [0, 0.75]")
    if not isinstance(prefix_tokens, int) or isinstance(prefix_tokens, bool) or prefix_tokens < 0:
        raise ValueError("prefix_tokens must be a nonnegative integer")
    n = prefix_tokens + math.prod(grid)
    qb, kb = (n + _BM - 1) // _BM, (n + _BN - 1) // _BN
    anchors = tuple(sorted(set((0, *anchor_blocks, *range((prefix_tokens + _BN - 1) // _BN)))))
    if any(not isinstance(a, int) or not 0 <= a < kb for a in anchors):
        raise ValueError("anchor block index is outside the key sequence")
    rows = _local_rows(grid, local_radius, prefix_tokens)
    union_rows = None
    if union_mask is not None:
        if union_mask.dtype != torch.bool or tuple(union_mask.shape) != (qb, kb):
            raise ValueError("union_mask must be bool [ceil(S/128), ceil(S/64)]")
        union_rows = union_mask.detach().cpu().tolist()
    target = max(1, math.ceil((1.0 - sparsity) * kb))

    def center(token: float) -> tuple[float, float, float]:
        token = min(math.prod(grid) - 1, max(0, token - prefix_tokens))
        t = int(token) // (grid[1] * grid[2])
        h = (int(token) // grid[2]) % grid[1]
        w = int(token) % grid[2]
        return float(t), float(h), float(w)

    kcenters = [center(j * _BN + (_BN - 1) / 2) for j in range(kb)]
    lists: list[list[int]] = []
    for i, kept in enumerate(rows):
        kept.update(anchors)
        if union_rows is not None:
            kept.update(j for j, flag in enumerate(union_rows[i]) if flag)
        qc = center(i * _BM + (_BM - 1) / 2)
        order = sorted(range(kb), key=lambda j: (
            sum((qc[d] - kcenters[j][d]) ** 2 for d in range(3)), j
        ))
        for j in order:
            if len(kept) >= target:
                break
            kept.add(j)
        lists.append(sorted(kept))
    cap = max(map(len, lists))
    lut = torch.full((qb, cap), -1, dtype=torch.int32)
    counts = torch.tensor([len(r) for r in lists], dtype=torch.int32)
    for i, row in enumerate(lists):
        lut[i, :len(row)] = torch.tensor(row, dtype=torch.int32)
    fingerprint = hashlib.sha256(json.dumps({
        "grid": grid, "prefix_tokens": prefix_tokens, "radius": local_radius, "anchors": anchors, "lut": lists,
    }, separators=(",", ":")).encode()).hexdigest()
    actual = 1.0 - sum(map(len, lists)) / (qb * kb)
    plan = VideoSparsePlan(grid, prefix_tokens, tuple(local_radius), anchors, lut, counts,
                           float(sparsity), actual, fingerprint, lut._version, counts._version)
    return plan.to(device)


def _raw_sparse_sage(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    lut: torch.Tensor, valid_block_num: torch.Tensor, *,
    scale: float, lut_per_head: bool = False, pvthreshd: float = 0.0,
) -> torch.Tensor:
    """Internal kernel test entry; public inference MUST use the guarded API."""
    load_extension()
    b, h, nq, d = q.shape
    nk = k.shape[2]
    if (d != 128 or q.dtype != torch.float16 or k.dtype != q.dtype or
            v.dtype != q.dtype or not all(t.is_contiguous() for t in (q, k, v))):
        raise ValueError("raw sparse kernel expects contiguous FP16 D128 tensors")
    qq = torch.empty_like(q, dtype=torch.int8)
    kq = torch.empty_like(k, dtype=torch.int8)
    qs = torch.empty((b * h, (nq + 63) // 64), device=q.device, dtype=torch.float32)
    ks = torch.empty((b * h, (nk + 63) // 64), device=q.device, dtype=torch.float32)
    km = torch.empty((b * h, 128), device=q.device, dtype=torch.float32)
    out = torch.empty_like(q)
    rc = int(torch.ops.torch_rdna2.sdpa_block_sparse_sage_v3(
        q, k, v, lut, valid_block_num, qq, kq, qs, ks, km, out,
        lut_per_head, float(pvthreshd), float(scale),
    ))
    if rc != 0:
        raise RuntimeError(f"sdpa_block_sparse_sage_v3 failed with rc={rc}")
    return out


def _sample_rows(n: int, count: int, step_index: int, device: torch.device) -> torch.Tensor:
    count = min(n, count)
    # Endpoints plus stratified rotating interiors; changes across denoising steps.
    if count == n:
        return torch.arange(n, device=device, dtype=torch.long)
    positions = {0, n - 1}
    for i in range(count - 2):
        lo = 1 + i * (n - 2) // (count - 2)
        hi = 1 + (i + 1) * (n - 2) // (count - 2)
        positions.add(lo + (step_index * 17) % max(1, hi - lo))
    return torch.tensor(sorted(positions), device=device, dtype=torch.long)


def _quality_metrics(candidate: torch.Tensor, reference: torch.Tensor) -> dict[str, float | bool]:
    a = candidate.float().reshape(-1, candidate.shape[-1])
    r = reference.float().reshape_as(a)
    aa, rr, ar = (a * a).sum(-1), (r * r).sum(-1), (a * r).sum(-1)
    diff = (a - r).square().sum(-1)
    row_nrmse = torch.sqrt(diff / rr.clamp_min(1e-24))
    row_cosine = ar / (aa * rr).sqrt().clamp_min(1e-24)
    row_cosine = torch.where((aa == 0) & (rr == 0), torch.ones_like(row_cosine), row_cosine)
    values = torch.stack((aa.sum(), rr.sum(), ar.sum(), diff.sum(),
                          row_nrmse.max(), row_cosine.min())).double().cpu().tolist()
    aa_f, rr_f, ar_f, diff_f, max_row_nrmse, min_row_cosine = values
    finite = all(math.isfinite(x) for x in values)
    nrmse = math.sqrt(max(0.0, diff_f) / max(rr_f, 1e-24)) if finite else math.inf
    cosine = ar_f / max(math.sqrt(max(0.0, aa_f * rr_f)), 1e-24) if finite else -1.0
    if finite and aa_f == 0 and rr_f == 0:
        cosine = 1.0
    return {"finite": finite, "nrmse": nrmse, "cosine": cosine,
            "max_row_nrmse": max_row_nrmse if finite else math.inf,
            "min_row_cosine": min_row_cosine if finite else -1.0}


def block_sparse_sage_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *,
    plan: VideoSparsePlan, enabled: bool = False,
    step_index: int, total_steps: int, block_index: int, total_blocks: int,
    schedule: SparseSchedule = SparseSchedule(),
    quality: SparseQualityPolicy = SparseQualityPolicy(),
    scale: float | None = None, pvthreshd: float = 0.0,
    return_info: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
    """Guarded Tier-2 video attention; first/last blocks and warmup stay dense.

    Five mandatory guards: explicit opt-in + no_grad + long video; dense
    schedule; unconditional anchors; validated 3D-local/union plan; measured
    sampled dense-reference quality with exact fallback. FP16 conversion,
    allocation, quality probes, and fallback are part of public-call cost.
    """
    if enabled is not True:
        raise ValueError("block_sparse_sage_attention requires explicit enabled=True")
    if torch.is_grad_enabled() or any(t.requires_grad for t in (q, k, v)):
        raise RuntimeError("Tier-2 sparse attention requires torch.no_grad() and no trainable inputs")
    if not isinstance(plan, VideoSparsePlan):
        raise TypeError("plan must come from make_video_sparse_plan()")
    _grid_tuple(plan.video_grid)
    if any(t.ndim != 4 for t in (q, k, v)) or not (q.shape == k.shape == v.shape):
        raise ValueError("video sparse attention requires equal [B,H,S,128] self-attention shapes")
    if q.shape[-1] != 128 or q.shape[2] < _MIN_VIDEO_TOKENS:
        raise ValueError("Tier-2 sparse attention requires D=128 and S >= 12000")
    if not all(t.is_cuda and t.device == q.device for t in (q, k, v)):
        raise ValueError("all inputs must share one RDNA2 CUDA/ROCm device")
    if not is_rdna2_device(q.device.index or 0):
        raise ValueError("Tier-2 sparse kernels require an RDNA2 device")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32) or not (q.dtype == k.dtype == v.dtype):
        raise ValueError("all inputs must share FP16, BF16, or FP32 dtype")
    if pvthreshd != 0.0:
        raise ValueError("v0.2 does not permit an additional uncalibrated PV-pruning threshold")
    if not isinstance(quality, SparseQualityPolicy) or not isinstance(schedule, SparseSchedule):
        raise TypeError("quality and schedule must use validated policies")
    plan.validate_for(q)
    from .sdpa import flash_attention, _check_scale
    sc = _check_scale(scale, 128)
    reason = schedule.dense_reason(step_index, total_steps, block_index, total_blocks)
    info: dict[str, Any] = {
        "path": reason or "sparse", "plan_fingerprint": plan.fingerprint,
        "requested_sparsity": plan.requested_sparsity, "actual_sparsity": plan.actual_sparsity,
        "prefix_tokens": plan.prefix_tokens,
        "quality_scope": "stratified rotating rows across all batch/head pairs",
    }
    if reason:
        out = flash_attention(q, k, v, scale=sc, prefer_v2=True)
        return (out, info) if return_info else out
    qc, kc, vc = (_ensure_aligned_fp16(t) for t in (q, k, v))
    candidate = _raw_sparse_sage(qc, kc, vc, plan.lut, plan.valid_block_num, scale=sc)
    idx = _sample_rows(q.shape[2], quality.sample_rows, step_index, q.device)
    reference = flash_attention(qc.index_select(2, idx), kc, vc, scale=sc, prefer_v2=True)
    metrics = _quality_metrics(candidate.index_select(2, idx), reference)
    passed = bool(metrics["finite"] and metrics["nrmse"] <= quality.max_nrmse
                  and metrics["cosine"] >= quality.min_cosine
                  and metrics["max_row_nrmse"] <= quality.max_nrmse
                  and metrics["min_row_cosine"] >= quality.min_cosine)
    info.update({"quality_passed": passed, "quality": metrics,
                 "quality_sample_rows": idx.numel()})
    if passed:
        out = candidate.to(q.dtype)
    else:
        info["path"] = "dense_quality_fallback"
        out = flash_attention(q, k, v, scale=sc, prefer_v2=True)
    return (out, info) if return_info else out


@dataclass(frozen=True)
class DynamicSparseConfig:
    """Configuration for content-adaptive per-head Dynamic SpargeAttn (D=128 video).

    Selects active KV blocks per (batch, head, query-tile) from mean-pooled
    Q_pool @ K_pool^T block scores while unconditionally preserving sink,
    conditioning prefix, and overlapping diagonal blocks.
    """
    mode: Literal["topk", "cdf"] = "topk"
    sparsity: float = 0.65
    cdf_threshold: float = 0.90
    prefix_tokens: int = 0
    sink_blocks: int = 1
    local_diagonal: bool = True
    schedule: SparseSchedule = SparseSchedule()
    min_sequence_length: int = _MIN_VIDEO_TOKENS

    def __post_init__(self) -> None:
        if self.mode not in ("topk", "cdf"):
            raise ValueError(f"mode must be 'topk' or 'cdf', got {self.mode!r}")
        if not math.isfinite(self.sparsity) or not 0.0 <= self.sparsity <= 0.75:
            raise ValueError("sparsity must be finite and in [0.0, 0.75]")
        if not math.isfinite(self.cdf_threshold) or not 0.50 <= self.cdf_threshold <= 0.999:
            raise ValueError("cdf_threshold must be finite and in [0.50, 0.999]")
        if not isinstance(self.prefix_tokens, int) or isinstance(self.prefix_tokens, bool) or self.prefix_tokens < 0:
            raise ValueError("prefix_tokens must be a nonnegative integer")
        if not isinstance(self.sink_blocks, int) or isinstance(self.sink_blocks, bool) or self.sink_blocks < 1:
            raise ValueError("sink_blocks must be an integer >= 1 (sink block 0 is mandatory)")
        if not isinstance(self.local_diagonal, bool):
            raise TypeError("local_diagonal must be a bool")
        if not isinstance(self.schedule, SparseSchedule):
            raise TypeError("schedule must be a validated SparseSchedule")
        if (not isinstance(self.min_sequence_length, int) or isinstance(self.min_sequence_length, bool)
                or self.min_sequence_length < _MIN_VIDEO_TOKENS):
            raise ValueError(f"min_sequence_length must be an integer >= {_MIN_VIDEO_TOKENS}")


def _mean_pool_blocks(x: torch.Tensor, block_size: int) -> torch.Tensor:
    """Tail-unbiased FP32 block mean-pool: [BH, S, D] -> [BH, ceil(S/B), D]."""
    bh, s, d = x.shape
    nb = (s + block_size - 1) // block_size
    rem = s % block_size
    if rem != 0:
        xp = torch.nn.functional.pad(x, (0, 0, 0, block_size - rem))
    else:
        xp = x
    sums = xp.view(bh, nb, block_size, d).sum(dim=2, dtype=torch.float32)
    if rem == 0:
        return sums * (1.0 / float(block_size))
    counts = torch.full((1, nb, 1), float(block_size), device=x.device, dtype=torch.float32)
    counts[0, -1, 0] = float(rem)
    return sums / counts


_MANDATORY_MASK_CACHE: dict[tuple[int, int, int, int, bool, str], tuple[torch.Tensor, int, int]] = {}
_MANDATORY_CACHE_LIMIT = 64


def _ensure_aligned_fp16(t: torch.Tensor) -> torch.Tensor:
    """Return a 16-byte-aligned contiguous FP16 tensor (handles offset views)."""
    c = t.to(torch.float16).contiguous()
    if (c.data_ptr() & 15) != 0:
        c = c.clone(memory_format=torch.contiguous_format)
    return c


def _mandatory_block_mask_gpu(
    n_qb: int, n_kb: int, *, prefix_tokens: int, sink_blocks: int, local_diagonal: bool,
    device: torch.device,
) -> tuple[torch.Tensor, int, int]:
    """Build and cache structural-anchor mask [n_qb, n_kb] directly on GPU (0 H2D copy)."""
    key = (n_qb, n_kb, prefix_tokens, sink_blocks, local_diagonal, str(device))
    cached = _MANDATORY_MASK_CACHE.get(key)
    if cached is not None:
        return cached

    prefix_qb = (prefix_tokens + _BM - 1) // _BM
    prefix_kb = (prefix_tokens + _BN - 1) // _BN
    anchor_kb = min(n_kb, max(sink_blocks, prefix_kb))

    if prefix_qb >= n_qb:
        max_v_m = n_kb
    elif not local_diagonal:
        max_v_m = anchor_kb
    else:
        max_v_m = anchor_kb
        for qb in range(prefix_qb, n_qb):
            extra = 0
            k0 = min(n_kb - 1, 2 * qb)
            k1 = min(n_kb - 1, 2 * qb + 1)
            if k0 >= anchor_kb:
                extra += 1
            if k1 != k0 and k1 >= anchor_kb:
                extra += 1
            if anchor_kb + extra > max_v_m:
                max_v_m = anchor_kb + extra

    with torch.inference_mode(False):
        mandatory = torch.zeros((n_qb, n_kb), device=device, dtype=torch.bool)
        mandatory[:, :anchor_kb] = True
        if prefix_qb > 0:
            mandatory[:min(n_qb, prefix_qb), :] = True
        if local_diagonal:
            q_idx = torch.arange(n_qb, device=device, dtype=torch.long)
            k0 = (2 * q_idx).clamp(max=n_kb - 1)
            k1 = (2 * q_idx + 1).clamp(max=n_kb - 1)
            mandatory[q_idx, k0] = True
            mandatory[q_idx, k1] = True

    if len(_MANDATORY_MASK_CACHE) >= _MANDATORY_CACHE_LIMIT:
        _MANDATORY_MASK_CACHE.clear()
    entry = (mandatory, prefix_qb, max_v_m)
    _MANDATORY_MASK_CACHE[key] = entry
    return entry


def _build_dynamic_sparse_lut_impl(
    q: torch.Tensor, k: torch.Tensor, *,
    config: DynamicSparseConfig, scale: float, compute_sparsity: bool,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError("build_dynamic_sparse_lut expects 4D [B, H, S, 128] tensors")
    b, h, nq, dq = q.shape
    bk, hk, nk, dk = k.shape
    if b != bk or h != hk or dq != 128 or dk != 128 or nq <= 0 or nk <= 0:
        raise ValueError("q and k must share [B, H, *, 128] with positive sequence lengths")
    if not (q.is_cuda and k.is_cuda and q.device == k.device):
        raise ValueError("q and k must reside on the same CUDA/ROCm device")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32) or k.dtype != q.dtype:
        raise ValueError("q and k must share FP16, BF16, or FP32 dtype")
    if config.prefix_tokens >= nq or config.prefix_tokens >= nk:
        raise ValueError("prefix_tokens must be strictly less than NQ and NK")

    bh = b * h
    n_qb = (nq + _BM - 1) // _BM
    n_kb = (nk + _BN - 1) // _BN
    qf = q.contiguous().reshape(bh, nq, 128)
    kf = k.contiguous().reshape(bh, nk, 128)
    q_pool = _mean_pool_blocks(qf, _BM)
    k_pool = _mean_pool_blocks(kf, _BN)
    scores = torch.bmm(q_pool, k_pool.transpose(1, 2)) * float(scale)
    scores = torch.nan_to_num(scores, nan=-1.0e30, posinf=1.0e30, neginf=-1.0e30)

    mandatory_dev, prefix_qb, max_v_m = _mandatory_block_mask_gpu(
        n_qb, n_kb,
        prefix_tokens=config.prefix_tokens,
        sink_blocks=config.sink_blocks,
        local_diagonal=config.local_diagonal,
        device=q.device,
    )

    if config.mode == "topk":
        target_k = max(1, math.ceil((1.0 - config.sparsity) * n_kb))
        if prefix_qb >= n_qb:
            full_row = torch.arange(n_kb, device=q.device, dtype=torch.int32)
            lut = full_row.unsqueeze(0).expand(bh * n_qb, n_kb).contiguous()
            counts = torch.full((bh * n_qb,), n_kb, device=q.device, dtype=torch.int32)
            return lut, counts, 0.0
        keep_v = min(n_kb, max(target_k, max_v_m))
        rank_scores = scores.masked_fill(mandatory_dev.unsqueeze(0), float("inf"))
        if prefix_qb == 0:
            idx = torch.topk(rank_scores, k=keep_v, dim=-1, largest=True, sorted=False).indices
            lut = torch.sort(idx, dim=-1).values.to(torch.int32).reshape(bh * n_qb, keep_v).contiguous()
            counts = torch.full((bh * n_qb,), keep_v, device=q.device, dtype=torch.int32)
            actual_sp = 1.0 - float(keep_v) / float(n_kb)
            return lut, counts, actual_sp
        idx_v = torch.topk(rank_scores[:, prefix_qb:, :], k=keep_v, dim=-1, largest=True, sorted=False).indices
        idx_v = torch.sort(idx_v, dim=-1).values.to(torch.int32)
        lut = torch.full((bh, n_qb, n_kb), -1, device=q.device, dtype=torch.int32)
        lut[:, :prefix_qb, :] = torch.arange(n_kb, device=q.device, dtype=torch.int32)
        lut[:, prefix_qb:, :keep_v] = idx_v
        lut = lut.reshape(bh * n_qb, n_kb).contiguous()
        counts = torch.empty((bh, n_qb), device=q.device, dtype=torch.int32)
        counts[:, :prefix_qb] = n_kb
        counts[:, prefix_qb:] = keep_v
        counts = counts.reshape(bh * n_qb).contiguous()
        actual_sp = 1.0 - float(prefix_qb * n_kb + (n_qb - prefix_qb) * keep_v) / float(n_qb * n_kb)
        return lut, counts, actual_sp

    # mode == "cdf": per-head adaptive probability mass over mean-pooled block scores + mandatory anchors
    probs = torch.softmax(scores, dim=-1)
    sorted_p, sorted_idx = torch.sort(probs, dim=-1, descending=True)
    cum_before = torch.cumsum(sorted_p, dim=-1) - sorted_p
    keep_sorted = cum_before < config.cdf_threshold
    keep_mask = torch.zeros_like(keep_sorted).scatter_(-1, sorted_idx, keep_sorted)
    keep_mask = keep_mask | mandatory_dev.unsqueeze(0)
    counts = keep_mask.sum(dim=-1, dtype=torch.int32).reshape(bh * n_qb).contiguous()
    block_ids = torch.arange(n_kb, device=q.device, dtype=torch.int32).view(1, 1, n_kb).expand(bh, n_qb, n_kb)
    sort_keys = torch.where(keep_mask, block_ids, n_kb + block_ids)
    lut_sorted = torch.sort(sort_keys, dim=-1).values
    lut = torch.where(lut_sorted < n_kb, lut_sorted, -1).to(torch.int32).reshape(bh * n_qb, n_kb).contiguous()
    actual_sp = (1.0 - float(counts.sum().item()) / float(bh * n_qb * n_kb)) if compute_sparsity else math.nan
    return lut, counts, actual_sp


def build_dynamic_sparse_lut(
    q: torch.Tensor, k: torch.Tensor, *,
    config: DynamicSparseConfig = DynamicSparseConfig(),
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Build per-head sorted SGPR LUTs from pooled Q_pool @ K_pool^T scores.

    Notes on selection semantics:
    - Sink block 0 and conditioning-prefix key blocks are always retained; prefix
      query tiles select all KV blocks (computed by Sage v3 when passed to the sparse
      kernel).
    - `local_diagonal=True` retains overlapping diagonal KV blocks `{2*qb, 2*qb+1}`
      clamped to `[0, n_kb - 1]` (intended for self-attention where NQ == NK).
    - In `mode="topk"`, `sparsity` sets the target non-prefix block drop budget.
    - In `mode="cdf"`, `cdf_threshold` thresholds the softmax mass of mean-pooled
      block scores (not exact token-level attention mass) and syncs once to report
      `actual_sparsity`.
    """
    if not isinstance(config, DynamicSparseConfig):
        raise TypeError("config must be a DynamicSparseConfig")
    from .sdpa import _check_scale
    sc = _check_scale(scale, 128)
    return _build_dynamic_sparse_lut_impl(q, k, config=config, scale=sc, compute_sparsity=True)


def dynamic_block_sparse_sage_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *,
    enabled: bool = False,
    step_index: int, total_steps: int, block_index: int, total_blocks: int,
    config: DynamicSparseConfig = DynamicSparseConfig(),
    quality: SparseQualityPolicy | None = SparseQualityPolicy(),
    allow_unchecked: bool = False,
    scale: float | None = None,
    return_info: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
    """Explicit opt-in content-adaptive Dynamic SpargeAttn for long video DiT (D=128).

    Enforces: explicit opt-in + no_grad + long video (S >= 12000), dense warmup
    and boundary blocks via ``config.schedule``, unconditional sink/prefix anchors
    (plus diagonal blocks when ``config.local_diagonal=True``), and per-head dynamic
    Top-K or CDF LUT construction.

    By default, ``quality=SparseQualityPolicy()`` runs the same rotating per-call
    sampled dense reference gate and exact fallback as ``block_sparse_sage_attention``.
    To bypass per-call sampled dense verification (e.g. for human-evaluated video
    workflows where per-layer NRMSE exceeds 0.05), callers must explicitly pass BOTH
    ``quality=None`` AND ``allow_unchecked=True``. All code paths return contiguous
    BHSD tensors in ``q.dtype`` so output layout stays consistent across steps/blocks.
    """
    if enabled is not True:
        raise ValueError("dynamic_block_sparse_sage_attention requires explicit enabled=True")
    if torch.is_grad_enabled() or any(t.requires_grad for t in (q, k, v)):
        raise RuntimeError("Tier-2 sparse attention requires torch.no_grad() and no trainable inputs")
    if not isinstance(config, DynamicSparseConfig):
        raise TypeError("config must be a validated DynamicSparseConfig")
    if quality is None:
        if allow_unchecked is not True:
            raise ValueError(
                "Disabling per-call quality verification requires BOTH quality=None and allow_unchecked=True"
            )
    elif not isinstance(quality, SparseQualityPolicy):
        raise TypeError("quality must be None or a validated SparseQualityPolicy")
    if any(t.ndim != 4 for t in (q, k, v)) or not (q.shape == k.shape == v.shape):
        raise ValueError("video sparse attention requires equal [B,H,S,128] self-attention shapes")
    if q.shape[-1] != 128 or q.shape[2] < config.min_sequence_length:
        raise ValueError(f"Tier-2 sparse attention requires D=128 and S >= {config.min_sequence_length}")
    if config.prefix_tokens >= q.shape[2]:
        raise ValueError("prefix_tokens must be strictly less than sequence length")
    if not all(t.is_cuda and t.device == q.device for t in (q, k, v)):
        raise ValueError("all inputs must share one RDNA2 CUDA/ROCm device")
    if not is_rdna2_device(q.device.index or 0):
        raise ValueError("Tier-2 sparse kernels require an RDNA2 device")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32) or not (q.dtype == k.dtype == v.dtype):
        raise ValueError("all inputs must share FP16, BF16, or FP32 dtype")

    from .sdpa import flash_attention, _check_scale
    sc = _check_scale(scale, 128)
    reason = config.schedule.dense_reason(step_index, total_steps, block_index, total_blocks)
    info: dict[str, Any] = {
        "path": reason or "dynamic_sparse",
        "mode": config.mode,
        "requested_sparsity": config.sparsity if config.mode == "topk" else None,
        "cdf_threshold": config.cdf_threshold if config.mode == "cdf" else None,
        "actual_sparsity": 0.0,
        "prefix_tokens": config.prefix_tokens,
        "quality_mode": "sampled_dense_gate" if quality is not None else "unchecked_opt_in",
    }
    if reason:
        out = flash_attention(q, k, v, scale=sc, prefer_v2=True).contiguous()
        return (out, info) if return_info else out

    qc, kc, vc = (_ensure_aligned_fp16(t) for t in (q, k, v))
    lut, counts, actual_sp = _build_dynamic_sparse_lut_impl(
        qc, kc, config=config, scale=sc, compute_sparsity=return_info,
    )
    info["actual_sparsity"] = actual_sp
    candidate = _raw_sparse_sage(qc, kc, vc, lut, counts, scale=sc, lut_per_head=True)

    if quality is not None:
        idx = _sample_rows(q.shape[2], quality.sample_rows, step_index, q.device)
        reference = flash_attention(qc.index_select(2, idx), kc, vc, scale=sc, prefer_v2=True)
        metrics = _quality_metrics(candidate.index_select(2, idx), reference)
        passed = bool(metrics["finite"] and metrics["nrmse"] <= quality.max_nrmse
                      and metrics["cosine"] >= quality.min_cosine
                      and metrics["max_row_nrmse"] <= quality.max_nrmse
                      and metrics["min_row_cosine"] >= quality.min_cosine)
        info.update({"quality_passed": passed, "quality": metrics, "quality_sample_rows": idx.numel()})
        if passed:
            out = candidate.to(q.dtype).contiguous()
        else:
            info["path"] = "dense_quality_fallback"
            out = flash_attention(q, k, v, scale=sc, prefer_v2=True).contiguous()
        return (out, info) if return_info else out

    out = candidate.to(q.dtype).contiguous()
    return (out, info) if return_info else out
