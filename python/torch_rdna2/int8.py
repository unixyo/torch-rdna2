# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Exact 0-ULP INT8 v_dot4 GEMM and Unlimited-K Native FP32/FP16/BF16 ConvRot256."""
from __future__ import annotations

from typing import Literal

import torch

from ._loader import load_extension
from .runtime import is_rdna2_device

ActMode = Literal["none", "swiglu", "gelu_tanh", "situ"]
_ACT_MAP = {"none": 0, "swiglu": 1, "gelu_tanh": 2, "situ": 3}


def int8_gemm_dequant(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.float32,
    scalar_b: bool = False,
    separate_fma: bool = False,
    split_k: int = 1,
    candidate_id: int = 0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact 0-ULP RDNA2 v_dot4c INT8 GEMM: C = (A @ B^T) * sa * sb [+ bias] [+ residual].

    Fail-closed guards:
      - A [M, K] int8 contiguous, B [N, K] int8 contiguous, K % 32 == 0, K <= 131071
        (signed INT32 accumulator overflow proof).
      - sa [M] fp32, sb [N] or [1] fp32.
    """
    load_extension()
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"Expected 2D tensors A[M,K], B[N,K], got {a.shape}, {b.shape}")
    M, K = a.shape
    N, Kb = b.shape
    if Kb != K:
        raise ValueError(f"K mismatch: A={a.shape}, B={b.shape}")
    if K > 131071 or (K % 32) != 0:
        raise ValueError(f"Unsupported K={K}: requires K % 32 == 0 and K <= 131071")
    if a.dtype != torch.int8 or b.dtype != torch.int8:
        raise TypeError("A and B must be torch.int8")
    if not a.is_cuda or not is_rdna2_device(a.device):
        raise RuntimeError("int8_gemm_dequant requires an AMD RDNA2 ROCm device")
    if out_dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise TypeError(f"Unsupported out_dtype: {out_dtype}")

    a_c = a.contiguous()
    b_c = b.contiguous()
    sa_c = sa.contiguous().to(torch.float32)
    sb_c = sb.contiguous().to(torch.float32)
    bias_c = bias.contiguous().to(torch.float32) if bias is not None else None
    res_c = residual.contiguous().to(torch.float32) if residual is not None else None
    rscale_c = residual_scale.contiguous().to(torch.float32) if residual_scale is not None else None

    if out is None:
        c = torch.empty((M, N), device=a.device, dtype=out_dtype)
    else:
        c = out
    splitk_ws = None
    if split_k > 1 and out_dtype == torch.float32 and res_c is None and (K % 64 == 0):
        eff_sk = min(int(split_k), K // 64)
        if eff_sk > 1:
            splitk_ws = torch.empty((eff_sk, M, N), device=a.device, dtype=torch.int32)

    rc = int(torch.ops.torch_rdna2.int8_gemm(
        a_c, b_c, c, sa_c, sb_c, bias_c, res_c, rscale_c, splitk_ws,
        bool(scalar_b), bool(separate_fma), int(split_k), int(candidate_id),
    ))
    if rc != 0:
        raise RuntimeError(f"rdna2_int8_gemm_v4_tuned_launch failed with rc={rc}")
    return c


def convrot256_quant(
    x: torch.Tensor,
    *,
    act_mode: ActMode = "none",
    do_convrot: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Radix-4 Hadamard (H4^4) + optional activation + rowwise RNE INT8 quantization.

    Supports native FP32, FP16, and BF16 inputs and unlimited K (K <= 15360 1-pass;
    K > 15360 4 KiB LDS 2-pass), including MiniMax H3 DiT mlp.fc2 (K=14336) and K=16384+.
    """
    load_extension()
    if act_mode not in _ACT_MAP:
        raise ValueError(f"Unknown act_mode={act_mode!r}; expected one of {list(_ACT_MAP)}")
    if x.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got {x.shape}")
    if x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise TypeError(f"Unsupported input dtype {x.dtype}; expected fp32/fp16/bf16")
    if not x.is_cuda or not is_rdna2_device(x.device):
        raise RuntimeError("convrot256_quant requires an AMD RDNA2 ROCm device")

    act_code = _ACT_MAP[act_mode]
    M, cols = x.shape
    if act_code in (1, 3):
        if cols % 2 != 0:
            raise ValueError(f"Gated activation {act_mode} requires even columns, got {cols}")
        K = cols // 2
    else:
        K = cols

    if do_convrot and (K % 256 != 0):
        raise ValueError(f"ConvRot256 requires K % 256 == 0, got K={K}")
    if not do_convrot and (K % 4 != 0):
        raise ValueError(f"Rowwise quant requires K % 4 == 0, got K={K}")

    x_c = x.contiguous()
    y = torch.empty((M, K), device=x.device, dtype=torch.int8)
    s = torch.empty((M,), device=x.device, dtype=torch.float32)
    rc = int(torch.ops.torch_rdna2.convrot256_quant_v2(x_c, y, s, act_code, bool(do_convrot)))
    if rc != 0:
        raise RuntimeError(f"rdna2_convrot256_quant_v2_launch failed with rc={rc}")
    return y, s
