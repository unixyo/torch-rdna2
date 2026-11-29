# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Direct GGUF block-scaled INT8 linear inference, without expanded weights."""
from __future__ import annotations
import torch
from ._loader import load_extension
from .runtime import is_rdna2_device

_TYPES = {"Q4_0": (2, 32, 18), "Q8_0": (8, 32, 34),
          "Q4_K": (12, 256, 144), "Q5_K": (13, 256, 176)}
_DTYPES = (torch.float32, torch.float16, torch.bfloat16)

def _type(quant_type):
    if isinstance(quant_type, str):
        key = quant_type.upper()
        if key not in _TYPES:
            raise ValueError(f"Unsupported GGUF type: {quant_type}")
        return _TYPES[key]
    for value in _TYPES.values():
        if quant_type == value[0]:
            return value
    raise ValueError(f"Unsupported GGUF type: {quant_type}")

def _input(x):
    if not isinstance(x, torch.Tensor) or x.ndim < 2:
        raise ValueError("Expected a tensor with shape [..., K]")
    if x.dtype not in _DTYPES:
        raise TypeError("GGUF activations require FP32, FP16 or BF16")
    if not x.is_cuda or not is_rdna2_device(x.device):
        raise RuntimeError("GGUF kernels require an RDNA2 ROCm device")
    if x.numel() == 0 or x.shape[-1] % 32:
        raise ValueError("K must be a positive multiple of 32 and input nonempty")
    if x.requires_grad:
        raise ValueError("GGUF W4A8 is an inference-only operator")
    return x.reshape(-1, x.shape[-1]).contiguous()

def quantize_q8_1(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return int8 [M,K] and FP32 [M,K/32,2] containing (d, d*sum(q)).

    The arithmetic uses round-to-nearest-even and per-32-element absmax.
    Finite FP32 spikes beyond FP16 range remain finite in the metadata.
    """
    xc = _input(x)
    m, k = xc.shape
    q = torch.empty((m, k), dtype=torch.int8, device=x.device)
    ds = torch.empty((m, k // 32, 2), dtype=torch.float32, device=x.device)
    load_extension()
    rc = int(torch.ops.torch_rdna2.q8_1_quant_v03(xc, q, ds))
    if rc:
        raise RuntimeError(f"q8_1_quant_v03 failed: {rc}")
    return q, ds

def gguf_linear(x: torch.Tensor, raw: torch.Tensor, quant_type,
                shape: tuple[int, int], bias: torch.Tensor | None = None,
                out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Compute x @ W.T directly from contiguous GGUF bytes.

    GGUF weights retain their original codes and scales. Only activations are
    quantized. Q4_K/Q5_K affine minima use FP32 Q8_1 sums. No expanded weight
    tensor is cached or allocated. Tiny gates may use the caller's eager path.
    """
    xc = _input(x)
    if len(shape) != 2 or any(not isinstance(v, int) or v <= 0 for v in shape):
        raise ValueError("shape must contain positive integers (N,K)")
    n, k = shape
    qt, block, size = _type(quant_type)
    if k != xc.shape[1] or k % block:
        raise ValueError("GGUF logical K or block alignment mismatch")
    if not isinstance(raw, torch.Tensor) or raw.dtype != torch.uint8:
        raise TypeError("raw must be an original uint8 GGUF tensor")
    if raw.device != x.device or not raw.is_contiguous():
        raise ValueError("GGUF bytes must be contiguous on the activation device")
    if raw.numel() != n * (k // block) * size:
        raise ValueError("GGUF byte count does not match type and logical shape")
    dtype = x.dtype if out_dtype is None else out_dtype
    if dtype not in _DTYPES:
        raise TypeError("Output requires FP32, FP16 or BF16")
    if bias is not None:
        if bias.shape != (n,) or bias.device != x.device or bias.dtype not in _DTYPES:
            raise ValueError("bias must be a floating point vector N on the same device")
        if bias.requires_grad:
            raise ValueError("GGUF W4A8 is inference-only")
        bias = bias.to(torch.float32).contiguous()
    q, ds = quantize_q8_1(xc)
    out = torch.empty((xc.shape[0], n), dtype=dtype, device=x.device)
    rc = int(torch.ops.torch_rdna2.gguf_gemm_v03(q, ds, raw, out, bias, qt))
    if rc:
        raise RuntimeError(f"gguf_gemm_v03 failed: {rc}")
    return out.reshape(*x.shape[:-1], n)
