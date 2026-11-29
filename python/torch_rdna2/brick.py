# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Explicit 4x4x4 brick SpargeAttn for long video self-attention.

The GPU quantizer gathers Q/K directly from their original layout and emits
INT8 values, FP32 scales, and FP32 per-brick pools in one read. The attention
kernel gathers V directly and scatters output to the original token order.
Padding is represented by -1 indices and excluded before softmax.

Sampled quality checks are enabled by default. They are evidence for sampled
rows, not a claim about final video quality. Disabling them requires two
explicit options. This module never modifies the global SDPA dispatcher.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import json
import math
from typing import Literal

import torch

from ._loader import load_extension
from .runtime import is_rdna2_device
from .sparse import SparseQualityPolicy, SparseSchedule, _quality_metrics, _sample_rows

_BLOCK = 64
_MIN_VIDEO_TOKENS = 16000


@dataclass(frozen=True)
class BrickSparseConfig:
    mode: Literal["topk", "cdf"] = "topk"
    sparsity: float = 0.65
    cdf_threshold: float = 0.90
    schedule: SparseSchedule = SparseSchedule()

    def __post_init__(self) -> None:
        if self.mode not in ("topk", "cdf"):
            raise ValueError("mode must be topk or cdf")
        if not math.isfinite(self.sparsity) or not 0.0 <= self.sparsity <= 0.75:
            raise ValueError("sparsity must be finite and in [0, 0.75]")
        if not math.isfinite(self.cdf_threshold) or not 0.50 <= self.cdf_threshold <= 0.999:
            raise ValueError("cdf_threshold must be finite and in [0.50, 0.999]")
        if not isinstance(self.schedule, SparseSchedule):
            raise TypeError("schedule must be a SparseSchedule")


@dataclass(frozen=True, init=False)
class BrickSparsePlan:
    video_grid: tuple[int, int, int]
    prefix_tokens: int
    padded_prefix_tokens: int
    local_radius: tuple[int, int, int]
    index_map: torch.Tensor
    inverse_map: torch.Tensor
    valid_counts: torch.Tensor
    mandatory: torch.Tensor
    max_video_mandatory: int
    fingerprint: str
    _versions: tuple[int, int, int, int]

    def __init__(self, *args, **kwargs):
        raise TypeError("BrickSparsePlan must be created by make_brick_sparse_plan")

    @property
    def sequence_length(self) -> int:
        return self.prefix_tokens + math.prod(self.video_grid)

    @property
    def padded_length(self) -> int:
        return self.index_map.numel()

    @property
    def prefix_blocks(self) -> int:
        return self.padded_prefix_tokens // _BLOCK

    def _check_versions(self) -> None:
        tensors = (self.index_map, self.inverse_map, self.valid_counts, self.mandatory)
        if tuple(t._version for t in tensors) != self._versions:
            raise ValueError("brick plan was modified after validation; rebuild it")

    def to(self, device: torch.device | str) -> "BrickSparsePlan":
        self._check_versions()
        with torch.inference_mode(False):
            tensors = tuple(t.to(device=device) for t in
                            (self.index_map, self.inverse_map, self.valid_counts, self.mandatory))
        return _new_brick_plan(
            self.video_grid, self.prefix_tokens, self.padded_prefix_tokens, self.local_radius,
            *tensors, self.max_video_mandatory, self.fingerprint,
            tuple(t._version for t in tensors),
        )

    def validate_for(self, q: torch.Tensor) -> None:
        self._check_versions()
        nb = self.padded_length // _BLOCK
        if q.ndim != 4 or q.shape[2] != self.sequence_length or q.shape[3] != 128:
            raise ValueError("brick geometry does not match [B,H,S,128] input")
        if self.padded_length % _BLOCK or self.padded_length < self.sequence_length:
            raise ValueError("invalid brick padding")
        tensors = (self.index_map, self.inverse_map, self.valid_counts, self.mandatory)
        if any(t.device != q.device or not t.is_contiguous() for t in tensors):
            raise ValueError("move a contiguous brick plan to the input device first")
        if (self.index_map.shape != (self.padded_length,) or
                self.inverse_map.shape != (self.sequence_length,) or
                self.valid_counts.shape != (nb,) or self.mandatory.shape != (nb, nb)):
            raise ValueError("invalid brick plan shapes")
        if any(t.dtype != torch.int32 for t in tensors[:3]) or self.mandatory.dtype != torch.bool:
            raise ValueError("invalid brick plan dtypes")


def _new_brick_plan(*values) -> BrickSparsePlan:
    # Only the geometry factory and .to() may construct a plan. Public dataclass
    # construction / dataclasses.replace must not bypass map bijection checks.
    # As with PyTorch autograd, mutation through .data bypasses version tracking
    # and is outside this read-only metadata contract.
    names = fields(BrickSparsePlan)
    if len(values) != len(names):
        raise AssertionError("internal brick plan field mismatch")
    plan = object.__new__(BrickSparsePlan)
    for field, value in zip(names, values):
        object.__setattr__(plan, field.name, value)
    return plan


def make_brick_sparse_plan(
    video_grid: tuple[int, int, int], *, prefix_tokens: int = 0,
    local_radius: tuple[int, int, int] = (0, 0, 0),
    device: torch.device | str = "cpu",
) -> BrickSparsePlan:
    """Build reusable index metadata; never cache changing Q/K/V activations.

    Radius is measured in 4x4x4 bricks. Prefix queries remain fully dense;
    every query retains all prefix keys, sink block zero, and local bricks.
    Small geometries are supported for kernel tests. The public attention API
    additionally requires a video time axis and at least 16,000 original tokens.
    """
    if len(video_grid) != 3 or any(type(v) is not int or v <= 0 for v in video_grid):
        raise ValueError("video_grid must contain three positive integers")
    if type(prefix_tokens) is not int or prefix_tokens < 0:
        raise ValueError("prefix_tokens must be a nonnegative integer")
    if len(local_radius) != 3 or any(type(v) is not int or v < 0 for v in local_radius):
        raise ValueError("local_radius must contain three nonnegative integers")
    nt, ny, nx = video_grid
    pp = ((prefix_tokens + 127) // 128) * 128
    n = prefix_tokens + nt * ny * nx
    np = pp + math.prod((v + 3) // 4 for v in video_grid) * 64
    if n > 16777215 or np > 16777215:
        raise ValueError("brick sequence exceeds the kernel index range")
    index = list(range(prefix_tokens)) + [-1] * (pp - prefix_tokens)
    bricks: list[tuple[int, int, int] | None] = [None] * (pp // 64)
    for bt in range((nt + 3) // 4):
        for by in range((ny + 3) // 4):
            for bx in range((nx + 3) // 4):
                bricks.append((bt, by, bx))
                for dt in range(4):
                    for dy in range(4):
                        for dx in range(4):
                            t, y, x = bt * 4 + dt, by * 4 + dy, bx * 4 + dx
                            index.append(prefix_tokens + (t * ny + y) * nx + x
                                         if t < nt and y < ny and x < nx else -1)
    inverse = [-1] * n
    for new, old in enumerate(index):
        if old >= 0:
            if inverse[old] >= 0:
                raise AssertionError("duplicate token in brick map")
            inverse[old] = new
    if len(index) != np or any(i < 0 for i in inverse):
        raise AssertionError("incomplete brick permutation")
    valid_counts = [sum(i >= 0 for i in index[s:s+64]) for s in range(0, np, 64)]
    nb, prefix_blocks = len(bricks), pp // 64
    lookup = {b: i for i, b in enumerate(bricks) if b is not None}
    rows: list[tuple[int, ...]] = []
    for qb, center in enumerate(bricks):
        if qb < prefix_blocks:
            rows.append(tuple(range(nb)))
            continue
        keep = set(range(prefix_blocks))
        keep.update((0, qb))
        assert center is not None
        for dt in range(-local_radius[0], local_radius[0] + 1):
            for dy in range(-local_radius[1], local_radius[1] + 1):
                for dx in range(-local_radius[2], local_radius[2] + 1):
                    other = (center[0] + dt, center[1] + dy, center[2] + dx)
                    if other in lookup:
                        keep.add(lookup[other])
        rows.append(tuple(sorted(keep)))
    with torch.inference_mode(False):
        mandatory = torch.zeros((nb, nb), dtype=torch.bool)
        for qb, row in enumerate(rows):
            mandatory[qb, list(row)] = True
        tensors = (
            torch.tensor(index, dtype=torch.int32),
            torch.tensor(inverse, dtype=torch.int32),
            torch.tensor(valid_counts, dtype=torch.int32), mandatory,
        )
    fingerprint = hashlib.sha256(json.dumps({
        "schema": 1, "grid": video_grid, "prefix_tokens": prefix_tokens,
        "brick": [4, 4, 4], "prefix_alignment": 128, "radius": local_radius,
        "order": "brick_tyx_then_inner_tyx", "query_block": 64,
    }, sort_keys=True).encode()).hexdigest()
    plan = _new_brick_plan(
        tuple(video_grid), prefix_tokens, pp, tuple(local_radius), *tensors,
        max(len(row) for row in rows[prefix_blocks:]), fingerprint,
        tuple(t._version for t in tensors),
    )
    return plan.to(device)


@dataclass
class _BrickQuantized:
    qq: torch.Tensor
    kq: torch.Tensor
    qs: torch.Tensor
    ks: torch.Tensor
    qbad: torch.Tensor
    kbad: torch.Tensor


def _aligned_input(x: torch.Tensor) -> torch.Tensor:
    mult = 4 if x.dtype == torch.float32 else 8
    st = x.stride()
    if (len(st) == 4 and st[3] == 1 and all(s >= 0 and s % mult == 0 for s in st[:3])
            and x.data_ptr() % 16 == 0):
        return x
    out = x.contiguous()
    return out.clone(memory_format=torch.contiguous_format) if out.data_ptr() % 16 else out


def _prepare_brick(
    q: torch.Tensor, k: torch.Tensor, plan: BrickSparsePlan, scale: float,
) -> tuple[_BrickQuantized, torch.Tensor, torch.Tensor]:
    """Internal fused-quantizer entry for tests and the guarded public path."""
    load_extension()
    plan.validate_for(q)
    q, k = _aligned_input(q), _aligned_input(k)
    bh, np = q.shape[0] * q.shape[1], plan.padded_length
    nb = np // _BLOCK
    args = dict(device=q.device)
    qq = torch.empty((bh, np, 128), dtype=torch.int8, **args)
    kq = torch.empty_like(qq)
    qs = torch.empty((bh, nb), dtype=torch.float32, **args)
    ks = torch.empty_like(qs)
    km = torch.empty((bh, 128), dtype=torch.float32, **args)
    qp = torch.empty((bh, nb, 128), dtype=torch.float32, **args)
    kp = torch.empty_like(qp)
    qbad = torch.empty((bh, np), dtype=torch.uint8, **args)
    kbad = torch.empty_like(qbad)
    rc = int(torch.ops.torch_rdna2.brick_prepare_v03(
        q, k, plan.index_map, plan.valid_counts,
        qq, kq, qs, ks, km, qp, kp, qbad, kbad, float(scale),
    ))
    if rc != 0:
        raise RuntimeError(f"brick_prepare_v03 failed with rc={rc}")
    return _BrickQuantized(qq, kq, qs, ks, qbad, kbad), qp, kp


def _build_brick_lut(
    qpool: torch.Tensor, kpool: torch.Tensor, plan: BrickSparsePlan,
    config: BrickSparseConfig, scale: float, *, compute_sparsity: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Select on GPU with partial-brick token-mass correction and mandatory union."""
    bh, nb, _ = qpool.shape
    scores = torch.bmm(qpool, kpool.transpose(1, 2)) * float(scale)
    scores = torch.nan_to_num(scores, nan=-1e30, posinf=1e30, neginf=-1e30)
    # A partial 16-token brick represents one quarter of a full 64-token brick.
    # Approximate token mass, rather than giving every padded block equal weight.
    mass = plan.valid_counts.to(torch.float32)
    scores = scores + mass.clamp_min(1).log().view(1, 1, nb)
    scores.masked_fill_(mass.view(1, 1, nb) == 0, -float("inf"))
    prefix = plan.prefix_blocks
    if config.mode == "topk":
        target = max(1, math.ceil((1.0 - config.sparsity) * nb))
        keep = min(nb, max(target, plan.max_video_mandatory))
        rank = scores[:, prefix:, :].masked_fill(plan.mandatory[prefix:].unsqueeze(0), float("inf"))
        idx = torch.topk(rank, k=keep, dim=-1, largest=True, sorted=False).indices
        idx = idx.sort(dim=-1).values.to(torch.int32)
        capacity = nb if prefix else keep
        lut = torch.full((bh, nb, capacity), -1, device=qpool.device, dtype=torch.int32)
        if prefix:
            lut[:, :prefix, :] = torch.arange(nb, device=qpool.device, dtype=torch.int32)
        lut[:, prefix:, :keep] = idx
        counts = torch.full((bh, nb), keep, device=qpool.device, dtype=torch.int32)
        if prefix:
            counts[:, :prefix] = nb
        actual = 1.0 - (prefix * nb + (nb - prefix) * keep) / float(nb * nb)
        return lut.reshape(bh * nb, capacity), counts.reshape(bh * nb), actual
    probs = torch.softmax(scores, dim=-1)
    sorted_p, sorted_idx = probs.sort(dim=-1, descending=True)
    before = sorted_p.cumsum(dim=-1) - sorted_p
    selected = before < config.cdf_threshold
    keep_mask = torch.zeros_like(selected).scatter_(-1, sorted_idx, selected)
    keep_mask = keep_mask | plan.mandatory.unsqueeze(0)
    counts = keep_mask.sum(dim=-1, dtype=torch.int32).reshape(bh * nb)
    ids = torch.arange(nb, device=qpool.device, dtype=torch.int32).view(1, 1, nb)
    sort_keys = torch.where(keep_mask, ids, ids + nb)
    ordered = sort_keys.sort(dim=-1).values
    lut = torch.where(ordered < nb, ordered, -1).to(torch.int32).reshape(bh * nb, nb)
    actual = 1.0 - float(counts.sum().item()) / float(bh * nb * nb) if compute_sparsity else math.nan
    return lut, counts, actual


def _run_brick(
    v: torch.Tensor, plan: BrickSparsePlan, quant: _BrickQuantized,
    lut: torch.Tensor, counts: torch.Tensor,
) -> torch.Tensor:
    v = _aligned_input(v)
    out = torch.empty(v.shape, device=v.device, dtype=v.dtype)
    rc = int(torch.ops.torch_rdna2.brick_attention_v03(
        v, plan.index_map, lut, counts, quant.qq, quant.kq, quant.qs, quant.ks,
        quant.qbad, quant.kbad, out,
    ))
    if rc != 0:
        raise RuntimeError(f"brick_attention_v03 failed with rc={rc}")
    return out


def _raw_brick(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, plan: BrickSparsePlan,
    config: BrickSparseConfig, scale: float, *, compute_sparsity: bool = False,
) -> tuple[torch.Tensor, float]:
    quant, qp, kp = _prepare_brick(q, k, plan, scale)
    lut, counts, actual = _build_brick_lut(qp, kp, plan, config, scale, compute_sparsity=compute_sparsity)
    del qp, kp
    return _run_brick(v, plan, quant, lut, counts), actual


def brick_sparse_sage_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *,
    plan: BrickSparsePlan, enabled: bool = False,
    step_index: int, total_steps: int, block_index: int, total_blocks: int,
    config: BrickSparseConfig = BrickSparseConfig(),
    quality: SparseQualityPolicy | None = SparseQualityPolicy(),
    allow_unchecked: bool = False, scale: float | None = None,
    pvthreshd: float = 0.0, return_info: bool = False,
):
    """Guarded brick sparse attention; dense warmup and boundaries stay exact.

    FP16-compute Q/K/V range semantics match the existing Sage family. Pooling
    uses valid-token counts, includes no padding values, and applies global K
    centering. Direct inverse output writes preserve the original tensor dtype.
    """
    if enabled is not True:
        raise ValueError("brick_sparse_sage_attention requires explicit enabled=True")
    if torch.is_grad_enabled() or any(t.requires_grad for t in (q, k, v)):
        raise RuntimeError("brick sparse attention requires torch.no_grad() and no trainable inputs")
    if not isinstance(plan, BrickSparsePlan) or not isinstance(config, BrickSparseConfig):
        raise TypeError("plan/config must use the validated brick types")
    if quality is None:
        if allow_unchecked is not True:
            raise ValueError("quality=None requires explicit allow_unchecked=True")
    elif not isinstance(quality, SparseQualityPolicy):
        raise TypeError("quality must be a SparseQualityPolicy or explicit None")
    if pvthreshd != 0.0:
        raise ValueError("uncalibrated additional PV pruning is unsupported")
    if any(t.ndim != 4 for t in (q, k, v)) or not (q.shape == k.shape == v.shape):
        raise ValueError("brick sparse attention requires equal [B,H,S,128] self-attention tensors")
    if q.shape[-1] != 128 or q.shape[2] < _MIN_VIDEO_TOKENS or plan.video_grid[0] < 2:
        raise ValueError("brick sparse attention is video-only with D128 and S >= 16000")
    if not all(t.is_cuda and t.device == q.device for t in (q, k, v)):
        raise ValueError("all inputs must share one RDNA2 CUDA/ROCm device")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32) or not (q.dtype == k.dtype == v.dtype):
        raise ValueError("all inputs must share FP16, BF16, or FP32 dtype")
    if not is_rdna2_device(q.device.index or 0):
        raise ValueError("brick sparse attention requires RDNA2")
    plan.validate_for(q)
    from .sdpa import flash_attention, _check_scale
    sc = _check_scale(scale, 128)
    reason = config.schedule.dense_reason(step_index, total_steps, block_index, total_blocks)
    info = {
        "path": reason or "brick_sparse", "mode": config.mode,
        "brick": [4, 4, 4], "query_block": 64, "key_block": 64,
        "sequence_length": plan.sequence_length, "padded_length": plan.padded_length,
        "padding_tokens": plan.padded_length - plan.sequence_length,
        "requested_sparsity": config.sparsity if config.mode == "topk" else None,
        "cdf_threshold": config.cdf_threshold if config.mode == "cdf" else None,
        "actual_sparsity": 0.0, "plan_fingerprint": plan.fingerprint,
        "quality_mode": "sampled_dense_gate" if quality is not None else "unchecked_opt_in",
    }
    if reason:
        out = flash_attention(q, k, v, scale=sc, prefer_v2=True).contiguous()
        return (out, info) if return_info else out
    candidate, actual = _raw_brick(q, k, v, plan, config, sc, compute_sparsity=return_info)
    info["actual_sparsity"] = actual
    if quality is not None:
        idx = _sample_rows(q.shape[2], quality.sample_rows, step_index, q.device)
        reference = flash_attention(q.index_select(2, idx), k, v, scale=sc, prefer_v2=True)
        metrics = _quality_metrics(candidate.index_select(2, idx), reference)
        passed = bool(metrics["finite"] and metrics["nrmse"] <= quality.max_nrmse
                      and metrics["cosine"] >= quality.min_cosine
                      and metrics["max_row_nrmse"] <= quality.max_nrmse
                      and metrics["min_row_cosine"] >= quality.min_cosine)
        info.update(quality_passed=passed, quality=metrics, quality_sample_rows=idx.numel())
        if not passed:
            del candidate
            info["path"] = "dense_quality_fallback"
            candidate = flash_attention(q, k, v, scale=sc, prefer_v2=True).contiguous()
    return (candidate, info) if return_info else candidate


__all__ = ["BrickSparseConfig", "BrickSparsePlan", "make_brick_sparse_plan",
           "brick_sparse_sage_attention"]
