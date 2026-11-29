# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Headwise RMS normalization and split-half RoPE in one Wave32 launch.

Inputs use BSHD layout. Frequencies encode any desired number of positional
axes; they do not change tensor storage offsets or split-half pair semantics.
"""
from __future__ import annotations
import math
import torch
from ._loader import load_extension
from .runtime import is_rdna2_device

_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _nonoverlapping(x: torch.Tensor) -> bool:
    span = 1
    for stride, size in sorted((int(st), int(sz)) for st, sz in zip(x.stride(), x.shape) if sz > 1):
        if stride < span:
            return False
        span += (size - 1) * stride
    return True


def _same_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def _disjoint_qk(q: torch.Tensor, k: torch.Tensor) -> bool:
    if not _same_storage(q, k):
        return True
    def extent(x):
        start = x.storage_offset()
        end = start + 1 + sum((n - 1) * st for n, st in zip(x.shape, x.stride()))
        return start, end
    qa, qb = extent(q)
    ka, kb = extent(k)
    if qb <= ka or kb <= qa:
        return True
    # Proven fused QKV layout: each sequence row contains disjoint Q/K regions.
    if q.shape != k.shape or q.stride() != k.stride():
        return False
    B, S, H, D = q.shape
    sb, ss, sh, sd = q.stride()
    row_span = (H - 1) * sh + D
    delta = abs(ka - qa)
    return (sd == 1 and sh >= D and ss >= row_span and sb >= S * ss
            and row_span <= delta and delta + row_span <= ss)


def _check(q, k, frequencies, q_weight, k_weight, eps, rot_dim):
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError("Q/K must use [batch, sequence, head, feature] layout")
    if q.shape[:2] != k.shape[:2] or q.shape[-1] != k.shape[-1]:
        raise ValueError("Q/K batch, sequence and feature dimensions must match")
    if q.shape[-1] not in (64, 128, 256):
        raise ValueError("Head dimension must be 64, 128 or 256")
    if not q.is_cuda or not is_rdna2_device(q.device) or k.device != q.device:
        raise ValueError("Q/K require the same RDNA2 device")
    if q.dtype not in _DTYPES or k.dtype != q.dtype:
        raise ValueError("Q/K must share FP16, BF16 or FP32 dtype")
    if any(x.requires_grad for x in (q, k, frequencies, q_weight, k_weight)):
        raise RuntimeError("Fused head RMSNorm/RoPE is inference-only")
    if any(x.stride(-1) != 1 or not _nonoverlapping(x) for x in (q, k)):
        raise ValueError("Q/K feature stride must be one and rows must not overlap")
    if not _disjoint_qk(q, k):
        raise ValueError("Q and K writes must be disjoint")
    D = q.shape[-1]
    if isinstance(rot_dim, bool) or not isinstance(rot_dim, int) or not 0 <= rot_dim <= D or rot_dim % 2:
        raise ValueError("rot_dim must be an even prefix length within the head")
    if not math.isfinite(float(eps)) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    for w, h in ((q_weight, q.shape[-2]), (k_weight, k.shape[-2])):
        if w.device != q.device or w.dtype not in _DTYPES or w.shape not in ((D,), (h, D)):
            raise ValueError("Gamma must be shared [D] or per-head [H,D] on the same device")
        if w.stride(-1) != 1 or not _nonoverlapping(w):
            raise ValueError("Gamma must have unit feature stride and nonoverlapping rows")
        if _same_storage(w, q) or _same_storage(w, k):
            raise ValueError("Gamma cannot share writable Q/K storage")
    f = frequencies
    if f.device != q.device or f.dtype != torch.float32 or f.ndim != 6:
        raise ValueError("Frequencies must be FP32 [B,S,H,rot_dim/2,2,2]")
    if f.shape[-3:] != (rot_dim // 2, 2, 2) or f.stride(-1) != 1 or f.stride(-2) != 2:
        raise ValueError("Frequencies require contiguous final 2x2 matrix axes")
    for axis in (0, 1):
        if f.shape[axis] not in (1, q.shape[axis]):
            raise ValueError("Frequency batch and sequence axes must broadcast")
    if f.shape[2] != 1 and (q.shape[2] != k.shape[2] or f.shape[2] != q.shape[2]):
        raise ValueError("Frequency head axis must be shared or match both Q/K heads")
    if any(st < 0 for st in f.stride()) or _same_storage(f, q) or _same_storage(f, k):
        raise ValueError("Frequencies cannot alias Q/K or use negative strides")


def head_rmsnorm_rope_(q, k, frequencies, q_weight, k_weight, *, eps=1e-6, rot_dim=None):
    """Normalize/rotate disjoint BSHD Q/K views in place; return None.

    RMS covers the entire head. Only the first rot_dim channels rotate, pairing
    its first half with its second half. Remaining channels are normalized and
    scaled. H3's contract uses D=128, rot_dim=96, and a normalized-only tail32.
    """
    rot_dim = q.shape[-1] if rot_dim is None and q.ndim else rot_dim
    _check(q, k, frequencies, q_weight, k_weight, eps, rot_dim)
    if q.numel() == 0 or k.numel() == 0:
        return None
    load_extension()
    rc = int(torch.ops.torch_rdna2.head_rmsnorm_rope_(
        q, k, frequencies, q_weight, k_weight, float(eps), rot_dim))
    if rc:
        raise RuntimeError(f"Fused head RMSNorm/RoPE failed with rc={rc}")
    return None


def head_rmsnorm_rope(q, k, frequencies, q_weight, k_weight, *, eps=1e-6, rot_dim=None):
    """Return normalized/rotated copies of BSHD Q and K."""
    qo, ko = q.clone(), k.clone()
    head_rmsnorm_rope_(qo, ko, frequencies, q_weight, k_weight, eps=eps, rot_dim=rot_dim)
    return qo, ko


def nd_rope_frequencies(positions, inv_freq, axis_dims, *, offsets=None):
    """Build FP32 ND matrices once, independently of Q/K storage geometry.

    positions: [B,S,axes]. axis_dims gives each positional axis an even rotary
    width. inv_freq contains the concatenated width/2 frequencies for each
    axis. offsets are coordinate offsets, not tensor storage offsets. The
    resulting matrices use one global prefix split-half pairing.
    """
    dims = tuple(axis_dims)
    if not dims or any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 or d % 2 for d in dims):
        raise ValueError("axis_dims must contain positive even dimensions")
    if positions.ndim != 3 or positions.shape[-1] != len(dims):
        raise ValueError("positions must be [B,S,len(axis_dims)]")
    if inv_freq.ndim != 1 or inv_freq.numel() != sum(dims) // 2 or inv_freq.device != positions.device:
        raise ValueError("inv_freq must match the sum of axis half-widths")
    if positions.requires_grad or inv_freq.requires_grad:
        raise RuntimeError("ND frequency construction is inference-only")
    offsets = (0.0,) * len(dims) if offsets is None else tuple(offsets)
    if len(offsets) != len(dims) or any(not math.isfinite(float(x)) for x in offsets):
        raise ValueError("Each positional axis needs a finite coordinate offset")
    p, f = positions.float(), inv_freq.float()
    terms, start = [], 0
    for axis, width in enumerate(dims):
        stop = start + width // 2
        terms.append((p[..., axis:axis+1] + float(offsets[axis])) * f[start:stop])
        start = stop
    angles = torch.cat(terms, dim=-1)
    c, s = angles.cos(), angles.sin()
    return torch.stack((c, -s, s, c), dim=-1).reshape(*angles.shape, 2, 2).unsqueeze(2)
