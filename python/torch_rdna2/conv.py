# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""RDNA2 Conv1d direct HIP wrapper and thread-safe unit-temporal Conv3d->Conv2d lowering."""
from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn.functional as F

from ._loader import load_extension
from .runtime import is_rdna2_device

_CONV3D_LOCK = threading.RLock()
_CONV3D_ORIG = None
_CONV3D_REFCOUNT = 0
_CONV3D_STATS = {"lowered": 0, "fallback": 0}


def _triple(value) -> tuple[int, int, int] | None:
    if isinstance(value, int):
        return (value, value, value)
    if isinstance(value, (tuple, list)) and len(value) == 3:
        return (int(value[0]), int(value[1]), int(value[2]))
    return None


def _lowered_conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    orig = _CONV3D_ORIG or F.conv3d
    s, p, d = _triple(stride), _triple(padding), _triple(dilation)
    if (
        input.ndim == 5
        and weight.ndim == 5
        and input.is_cuda
        and weight.device == input.device
        and input.shape[2] == 1
        and weight.shape[2] == 1
        and s is not None
        and p is not None
        and d is not None
        and s[0] == 1
        and p[0] == 0
        and d[0] == 1
        and input.dtype == weight.dtype
        and input.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        _CONV3D_STATS["lowered"] += 1
        return F.conv2d(
            input.squeeze(2),
            weight.squeeze(2),
            bias,
            s[1:],
            p[1:],
            d[1:],
            groups,
        ).unsqueeze(2)
    _CONV3D_STATS["fallback"] += 1
    return orig(input, weight, bias, stride, padding, dilation, groups)


def enable_unit_temporal_conv2d() -> None:
    """Install thread-safe reference-counted T=1 Conv3d -> Conv2d lowering."""
    global _CONV3D_ORIG, _CONV3D_REFCOUNT
    with _CONV3D_LOCK:
        if _CONV3D_REFCOUNT == 0:
            _CONV3D_ORIG = F.conv3d
            F.conv3d = _lowered_conv3d
        _CONV3D_REFCOUNT += 1


def disable_unit_temporal_conv2d() -> None:
    """Uninstall one reference of T=1 Conv3d -> Conv2d lowering."""
    global _CONV3D_ORIG, _CONV3D_REFCOUNT
    with _CONV3D_LOCK:
        if _CONV3D_REFCOUNT <= 0:
            return
        _CONV3D_REFCOUNT -= 1
        if _CONV3D_REFCOUNT == 0 and _CONV3D_ORIG is not None:
            F.conv3d = _CONV3D_ORIG
            _CONV3D_ORIG = None


@contextmanager
def unit_temporal_conv2d() -> Iterator[dict[str, int]]:
    """Scoped, thread-safe T=1 Conv3d -> Conv2d lowering for single-frame VAE decode."""
    enable_unit_temporal_conv2d()
    snap = dict(_CONV3D_STATS)
    delta = {"lowered": 0, "fallback": 0}
    try:
        yield delta
    finally:
        delta["lowered"] = _CONV3D_STATS["lowered"] - snap["lowered"]
        delta["fallback"] = _CONV3D_STATS["fallback"] - snap["fallback"]
        disable_unit_temporal_conv2d()


def conv1d_direct(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
    groups: int = 1,
) -> torch.Tensor:
    """Direct HIP FP16 Conv1d (stride=1, groups=1, same-length) with fail-closed fallback."""
    if (
        x.is_cuda
        and x.dtype == torch.float16
        and weight.dtype == torch.float16
        and (bias is None or bias.dtype == torch.float16)
        and stride == 1
        and groups == 1
        and x.ndim == 3
        and weight.ndim == 3
        and not x.requires_grad
        and not weight.requires_grad
        and is_rdna2_device(x.device)
    ):
        B, CI, TI = x.shape
        CO, CIw, R = weight.shape
        TO = TI + 2 * padding - dilation * (R - 1)
        if CIw == CI and TO == TI:
            load_extension()
            xc = x.contiguous()
            wc = weight.contiguous()
            bc = bias.contiguous() if bias is not None else None
            y = torch.empty((B, CO, TO), device=x.device, dtype=torch.float16)
            rc = int(torch.ops.torch_rdna2.conv1d_fwd(xc, wc, bc, y, stride, dilation, padding, groups))
            if rc == 0:
                return y
    return F.conv1d(x, weight, bias, stride=stride, padding=padding, dilation=dilation, groups=groups)
