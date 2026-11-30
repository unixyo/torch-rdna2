# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""RDNA2 Conv1d direct HIP wrapper and thread-safe unit-temporal Conv3d->Conv2d lowering."""
from __future__ import annotations

import functools
import threading
from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn.functional as F

from ._loader import load_extension
from .runtime import is_rdna2_device

_CONV3D_LOCK = threading.RLock()
_CONV3D_ORIG = None
_CONV3D_WRAPPER = None
_CONV3D_REFCOUNT = 0
_CONV3D_STATS = {"lowered": 0, "fallback": 0}


def _triple(value) -> tuple[int, int, int] | None:
    if isinstance(value, int):
        return (value, value, value)
    if isinstance(value, (tuple, list)) and len(value) == 3:
        return (int(value[0]), int(value[1]), int(value[2]))
    return None


def _make_lowered_conv3d(orig):
    state = {"active": True}

    @functools.wraps(orig)
    def _lowered_conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        if not state["active"]:
            return orig(input, weight, bias, stride, padding, dilation, groups)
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

    _lowered_conv3d._rdna2_state = state
    _lowered_conv3d._rdna2_orig = orig
    return _lowered_conv3d


def enable_unit_temporal_conv2d() -> None:
    """Install thread-safe reference-counted T=1 Conv3d -> Conv2d lowering."""
    global _CONV3D_ORIG, _CONV3D_WRAPPER, _CONV3D_REFCOUNT
    with _CONV3D_LOCK:
        if _CONV3D_REFCOUNT == 0:
            _CONV3D_ORIG = F.conv3d
            _CONV3D_WRAPPER = _make_lowered_conv3d(_CONV3D_ORIG)
            F.conv3d = _CONV3D_WRAPPER
        _CONV3D_REFCOUNT += 1


def disable_unit_temporal_conv2d() -> None:
    """Uninstall one reference of T=1 Conv3d -> Conv2d lowering."""
    global _CONV3D_ORIG, _CONV3D_WRAPPER, _CONV3D_REFCOUNT
    with _CONV3D_LOCK:
        if _CONV3D_REFCOUNT <= 0:
            return
        _CONV3D_REFCOUNT -= 1
        if _CONV3D_REFCOUNT == 0 and _CONV3D_WRAPPER is not None:
            _CONV3D_WRAPPER._rdna2_state["active"] = False
            if F.conv3d is _CONV3D_WRAPPER and _CONV3D_ORIG is not None:
                F.conv3d = _CONV3D_ORIG
            _CONV3D_WRAPPER = None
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


# v0.4 direct FP16 convolution. The native op has no im2col/solver workspace.
# Layout conversions below are explicit API-boundary conversions, not workspace.
def _conv_tuple(value, rank: int, name: str, *, positive: bool) -> tuple[int, ...]:
    if isinstance(value, int):
        values = (value,) * rank
    else:
        try:
            values = tuple(value)
        except TypeError as exc:
            raise ValueError(f"{name} must be an integer or {rank} integers") from exc
    if len(values) != rank or any(not isinstance(v, int) for v in values):
        raise ValueError(f"{name} must contain {rank} integers")
    if any(v < (1 if positive else 0) for v in values):
        raise ValueError(f"{name} has an invalid value")
    return values


def _conv_fp16_tensor(x, rank: int, name: str) -> None:
    if not isinstance(x, torch.Tensor) or x.ndim != rank:
        raise ValueError(f"{name} must be a rank-{rank} tensor")
    if x.dtype != torch.float16 or not x.is_cuda:
        raise ValueError(f"{name} must be an FP16 CUDA/HIP tensor")
    if any(d <= 0 for d in x.shape):
        raise ValueError(f"{name} must have positive dimensions")
    if torch.is_grad_enabled() and x.requires_grad:
        raise ValueError("direct FP16 convolution is inference-only; use torch.no_grad()")


def _conv_activation(x: torch.Tensor, rank: int) -> torch.Tensor:
    # Native full strides permit cache/time/height views without materialization.
    if not (x.stride(1) == 1 and all(s > 0 for s in x.stride())):
        if not (x.shape[1] == 1 and all(s > 0 for s in x.stride())):
            x = x.contiguous(memory_format=torch.channels_last_3d if rank == 5
                             else torch.channels_last)
        # A singleton channel can be both contiguous and channels-last while
        # still carrying an arbitrary channel stride. Changing that unused
        # stride is a storage-sharing view, including for weight and residual.
        if x.shape[1] == 1 and x.stride(1) != 1:
            strides = list(x.stride())
            strides[1] = 1
            x = x.as_strided(x.shape, strides)
    return x


def _direct_conv3d(
    x, weight, bias, residual, cache_x, stride, padding, pad_zero_t,
    *, packed_weight=None, upsample2x=False, residual_mode=0,
):
    _conv_fp16_tensor(x, 5, "x")
    _conv_fp16_tensor(weight, 5, "weight")
    if not isinstance(upsample2x, bool):
        raise ValueError("upsample2x must be a bool")
    if (not isinstance(residual_mode, int) or isinstance(residual_mode, bool)
            or residual_mode not in (0, 1, 2, 3, 4)):
        raise ValueError("residual_mode must be an integer from zero to four")
    if residual_mode and residual is None:
        raise ValueError("residual_mode requires a residual tensor")
    if weight.device != x.device or weight.shape[1] != x.shape[1]:
        raise ValueError("weight must match x's device and input channels")
    if cache_x is not None:
        _conv_fp16_tensor(cache_x, 5, "cache_x")
        if (cache_x.device != x.device or cache_x.shape[:2] != x.shape[:2]
                or cache_x.shape[3:] != x.shape[3:]):
            raise ValueError("cache_x must match x except in temporal length")
    if bias is not None:
        if not isinstance(bias, torch.Tensor) or bias.dtype != torch.float16:
            raise ValueError("bias must be an FP16 tensor")
        if bias.shape != (weight.shape[0],):
            raise ValueError("bias must have one element per output channel")
        if torch.is_grad_enabled() and bias.requires_grad:
            raise ValueError("direct FP16 convolution is inference-only")
        bias = bias.to(device=x.device).contiguous()
    if residual is not None:
        if (not isinstance(residual, torch.Tensor) or residual.ndim != 5
                or residual.dtype != torch.float16):
            raise ValueError("residual must be a rank-5 FP16 tensor")
        if torch.is_grad_enabled() and residual.requires_grad:
            raise ValueError("direct FP16 convolution is inference-only")
        residual = residual.to(device=x.device).contiguous(
            memory_format=torch.channels_last_3d)
    if not is_rdna2_device(x.device):
        raise ValueError("direct FP16 convolution requires gfx1030, gfx1031, or gfx1032")
    x = _conv_activation(x, 5)
    cache_x = None if cache_x is None else _conv_activation(cache_x, 5)
    if packed_weight is None:
        weight = _conv_activation(weight.contiguous(memory_format=torch.channels_last_3d), 5)
    else:
        # The five-dimensional filter is metadata only on this private path.
        # Packing directly from its original strides avoids a second CL copy.
        _conv_fp16_tensor(packed_weight, 6, "packed_weight")
        expected = (*weight.shape[2:], weight.shape[1] // 8, weight.shape[0], 8)
        if (weight.shape[1] % 8 or packed_weight.device != x.device
                or tuple(packed_weight.shape) != expected
                or not packed_weight.is_contiguous() or packed_weight.data_ptr() % 16):
            raise ValueError("packed_weight must be aligned contiguous FP16 [kT,kH,kW,CI/8,CO,8]")
    residual = None if residual is None else _conv_activation(residual, 5)
    load_extension()
    args = (x, weight, bias, residual, cache_x, list(stride), list(padding), pad_zero_t)
    if residual_mode:
        return torch.ops.torch_rdna2.fp16_conv3d(*args, packed_weight, upsample2x, residual_mode)
    if upsample2x:
        return torch.ops.torch_rdna2.fp16_conv3d(*args, packed_weight, True)
    if packed_weight is None:
        return torch.ops.torch_rdna2.fp16_conv3d(*args)
    return torch.ops.torch_rdna2.fp16_conv3d(*args, packed_weight)


def fp16_conv3d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    stride=(1, 1, 1),
    padding=(0, 0, 0),
) -> torch.Tensor:
    """Direct Wave32 FP16 Conv3d with FP32 accumulation and a fused epilogue.

    Inputs have PyTorch NCDHW/OIDHW logical dimensions. Channels are physically
    contiguous (NDHWC); other positive-stride channel-dense views are accepted
    without a copy. Other layouts are converted once at this API boundary.
    Output is channels_last_3d. There is no MIOpen fallback or conv workspace.

    Bias and residual are added in FP32 before the final FP16 rounding. This is
    the same fused epilogue contract as comfy-kitchen, rather than two separate
    FP16-rounded additions. Backward, dilation, and grouped conv are unsupported.
    """
    s = _conv_tuple(stride, 3, "stride", positive=True)
    p = _conv_tuple(padding, 3, "padding", positive=False)
    return _direct_conv3d(x, weight, bias, residual, None, s, p, 0)


def fp16_conv2d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    stride=(1, 1),
    padding=(0, 0),
) -> torch.Tensor:
    """NHWC direct Conv2d through the D=1 engine; unsqueeze/squeeze are views."""
    _conv_fp16_tensor(x, 4, "x")
    _conv_fp16_tensor(weight, 4, "weight")
    s = _conv_tuple(stride, 2, "stride", positive=True)
    p = _conv_tuple(padding, 2, "padding", positive=False)
    if residual is not None and (not isinstance(residual, torch.Tensor) or residual.ndim != 4):
        raise ValueError("residual must be a rank-4 FP16 tensor")
    return _direct_conv3d(
        x.unsqueeze(2), weight.unsqueeze(2), bias,
        None if residual is None else residual.unsqueeze(2), None,
        (1, *s), (0, *p), 0).squeeze(2)


def causal_conv3d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    cache_x: torch.Tensor | None = None,
    stride=(1, 1, 1),
    padding=(0, 0, 0),
    causal_padding: int | None = None,
) -> torch.Tensor:
    """Wan-style Conv3d with a zero/cached/current temporal pointer sequence.

    padding is symmetric spatial padding; its temporal component must be zero.
    causal_padding defaults to kT-1. No temporal cat, zero tensor, or pad tensor
    is created. Channel-dense cached views retain their data pointer. As in
    Wan's autopad='causal_zero', T=1 without cache uses the last filter slice.
    An empty cache is equivalent to no cache.
    """
    _conv_fp16_tensor(x, 5, "x")
    _conv_fp16_tensor(weight, 5, "weight")
    s = _conv_tuple(stride, 3, "stride", positive=True)
    p = _conv_tuple(padding, 3, "padding", positive=False)
    if p[0] != 0:
        raise ValueError("use causal_padding for temporal padding; padding[0] must be zero")
    causal_padding = weight.shape[2] - 1 if causal_padding is None else causal_padding
    if not isinstance(causal_padding, int) or causal_padding < 0:
        raise ValueError("causal_padding must be a nonnegative integer")
    if cache_x is not None:
        if not isinstance(cache_x, torch.Tensor) or cache_x.ndim != 5:
            raise ValueError("cache_x must be a rank-5 tensor")
        if cache_x.shape[2] == 0:
            cache_x = None
    # Upstream ignores cache when its CausalConv3d temporal padding is zero.
    if causal_padding == 0:
        cache_x = None
    if cache_x is None and x.shape[2] == 1:
        weight = weight[:, :, -1:, :, :]
        pad_zero_t = 0
    else:
        cache_t = 0 if cache_x is None else cache_x.shape[2]
        pad_zero_t = max(0, causal_padding - cache_t)
    return _direct_conv3d(
        x, weight, bias, residual, cache_x, s, p, pad_zero_t)


fp16_causal_conv3d = causal_conv3d

# Kept separate so the core operators do not import ComfyUI or patch anything.
from ._causal_vae import CausalVAEHandle, causal_vae_accelerated, patch_wan_vae
