# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Packed and native sliding-window attention without host sequence reads."""
from __future__ import annotations
import math
import torch
from ._loader import load_extension
from .runtime import is_rdna2_device


def _window(window_size):
    if len(window_size) != 2:
        raise ValueError("window_size must be (left, right)")
    left, right = window_size
    if any(isinstance(x, bool) or not isinstance(x, int) or x < -1 or x > 16777215 for x in (left, right)):
        raise ValueError("Window extents must be -1 (unlimited) or nonnegative integers")
    return left, right


def _scale(scale, d):
    s = 1.0 / math.sqrt(d) if scale is None else float(scale)
    if not math.isfinite(s) or abs(s) > 1e25:
        raise ValueError("Invalid attention scale")
    return s


def _aligned(x, *, packed):
    if packed:
        if x.numel() == 0:
            # Empty tensors are considered contiguous even with expanded zero
            # strides. Materialize canonical THD metadata and retain autograd.
            return torch.empty(x.shape, dtype=x.dtype, device=x.device).copy_(x)
        x = x.contiguous()
    elif x.stride(-1) != 1 or any((s*x.element_size()) % 16 for s in x.stride()[:-1]):
        x = x.contiguous()
    if x.data_ptr() & 15:
        x = x.clone(memory_format=torch.contiguous_format)
    return x


def _common(q, k, v, dims):
    if any(x.ndim != dims for x in (q, k, v)):
        raise ValueError("Unexpected attention tensor rank")
    if not q.is_cuda or not is_rdna2_device(q.device) or any(x.device != q.device for x in (k, v)):
        raise ValueError("Q/K/V require one RDNA2 device")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32) or any(x.dtype != q.dtype for x in (k, v)):
        raise ValueError("Q/K/V must share FP16, BF16 or FP32 dtype")
    if k.shape != v.shape or q.shape[-1] != k.shape[-1]:
        raise ValueError("K/V shapes and Q/K/V head dimensions must match")
    haxis = 1
    if q.shape[haxis] <= 0 or k.shape[haxis] <= 0 or q.shape[haxis] % k.shape[haxis]:
        raise ValueError("Query heads must be a positive multiple of KV heads")
    if dims == 4 and q.shape[0] != k.shape[0]:
        raise ValueError("Batch dimensions must match")


class _SequenceAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cq, ck, max_q, max_k, causal, scale, left, right):
        load_extension()
        packed = cq is not None
        out = torch.empty_like(q)
        need = any(x.requires_grad for x in (q, k, v))
        stats_count = q.shape[0] * q.shape[1] if packed else q.shape[0] * q.shape[1] * q.shape[2]
        lse = torch.empty((stats_count,), device=q.device, dtype=torch.float32) if need else None
        status = torch.empty((1 if packed else 0,), device=q.device, dtype=torch.int32)
        rc = int(torch.ops.torch_rdna2.sdpa_v03_fwd(
            q, k, v, out, lse, cq, ck, status if packed else None,
            max_q, max_k, left, right, causal, scale))
        if rc:
            raise RuntimeError(f"Sequence attention forward rejected inputs: rc={rc}")
        if need:
            ctx.save_for_backward(q, k, v, out, lse, cq, ck)
            ctx.meta = (max_q, max_k, causal, scale, left, right, packed)
        ctx.mark_non_differentiable(status)
        return out, status

    @staticmethod
    def backward(ctx, grad_out, _grad_status):
        q, k, v, out, lse, cq, ck = ctx.saved_tensors
        max_q, max_k, causal, scale, left, right, packed = ctx.meta
        dtype = q.dtype
        x = (q, k, v, out, grad_out)
        if dtype != torch.float16:
            x = tuple(t.to(torch.float16) for t in x)
        qc, kc, vc, oc, doc = (_aligned(t, packed=packed) for t in x)
        dq, dk, dv = torch.empty_like(qc), torch.empty_like(kc), torch.empty_like(vc)
        delta = torch.empty_like(lse)
        status = torch.empty((1,), device=q.device, dtype=torch.int32) if packed else None
        rc = int(torch.ops.torch_rdna2.fa2_v03_bwd(
            qc, kc, vc, oc, doc, lse, delta, dq, dk, dv, cq, ck, status,
            max_q, max_k, left, right, causal, 1, scale))
        if rc:
            raise RuntimeError(f"Sequence attention backward rejected inputs: rc={rc}")
        if dtype != torch.float16:
            dq, dk, dv = (t.to(dtype) for t in (dq, dk, dv))
        return dq, dk, dv, None, None, None, None, None, None, None, None


def flash_attention_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                           *, is_causal=False, scale=None, window_size=(-1, -1), return_status=False):
    """Packed THD forward/backward for D64/128; no .item(), .tolist() or CPU read.

    cu_seqlens tensors must be device int32 vectors of the same length B+1.
    max_seqlen bounds are supplied host integers. Empty sequences and empty KV
    sequences are allowed; queries with no keys return zeros. Causal and window
    indices use upper-left local sequence alignment, matching this package's
    dense SDPA semantics.

    Malformed device offsets fail closed: output and gradients become zero.
    With return_status=True, return (output, device_status), where status bits
    are 1=bad endpoint/range, 2=decreasing offsets, 4=max length exceeded.
    Checking status on the host is an explicit caller synchronization choice.
    Structural metadata errors are raised synchronously before launch.
    """
    _common(q, k, v, 3)
    if q.shape[-1] not in (64, 128):
        raise ValueError("Packed attention supports D64/128")
    cq, ck = cu_seqlens_q, cu_seqlens_k
    for cu in (cq, ck):
        if cu.device != q.device or cu.dtype != torch.int32 or cu.ndim != 1 or not cu.is_contiguous():
            raise ValueError("cu_seqlens must be contiguous int32 on the input device")
    if cq.numel() != ck.numel() or not 2 <= cq.numel() <= 65536:
        raise ValueError("cu_seqlens sizes must match and describe 1..65535 sequences")
    for n in (max_seqlen_q, max_seqlen_k):
        if isinstance(n, bool) or not isinstance(n, int) or not 0 <= n <= 16777215:
            raise ValueError("Maximum sequence lengths must be bounded nonnegative host integers")
    if max(q.shape[0], k.shape[0]) > 16777215:
        raise ValueError("Packed total tokens exceed the supported index bound")
    left, right = _window(window_size)
    sc = _scale(scale, q.shape[-1])
    q, k, v = (_aligned(x, packed=True) for x in (q, k, v))
    out, status = _SequenceAttention.apply(q, k, v, cq, ck, max_seqlen_q, max_seqlen_k,
                                          bool(is_causal), sc, left, right)
    return (out, status) if return_status else out


def sliding_window_attention(q, k, v, *, window_size, is_causal=False, scale=None):
    """Native K-tile-clamped attention over BHSD or transposed BSHD views.

    An extent of -1 is unlimited. For window_size=(L,R), key j is visible to
    query i exactly when i-L <= j <= i+R, additionally j <= i when causal.
    D64/128 support autograd. D256 is forward-only in v0.3.
    """
    _common(q, k, v, 4)
    if q.shape[-1] not in (64, 128, 256):
        raise ValueError("Window attention supports D64/128/256")
    if q.shape[-1] == 256 and any(x.requires_grad for x in (q, k, v)):
        raise RuntimeError("D256 window backward is not implemented")
    if q.shape[0] <= 0 or q.shape[2] <= 0 or k.shape[2] <= 0:
        raise ValueError("Dense window attention requires nonempty batch and sequences")
    left, right = _window(window_size)
    sc = _scale(scale, q.shape[-1])
    q, k, v = (_aligned(x, packed=False) for x in (q, k, v))
    return _SequenceAttention.apply(q, k, v, None, None, q.shape[2], k.shape[2],
                                    bool(is_causal), sc, left, right)[0]
