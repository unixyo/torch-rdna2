# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Wave32 RMSNorm (Fwd+Bwd), SwiGLU (Fwd+Bwd), L2NormScale, and Exact FP64-acc AdamW."""
from __future__ import annotations

import torch
from torch.optim.optimizer import Optimizer

from ._loader import load_extension
from .runtime import is_rdna2_device


class _RMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float):
        load_extension()
        orig_shape = x.shape
        D = orig_shape[-1]
        x2d = x.reshape(-1, D).contiguous()
        w = weight.contiguous()
        M = x2d.shape[0]
        y = torch.empty_like(x2d)
        rstd = torch.empty((M,), device=x.device, dtype=torch.float32)
        rc = int(torch.ops.torch_rdna2.rmsnorm_fwd(x2d, w, y, rstd, float(eps)))
        if rc != 0:
            raise RuntimeError(f"torch_rdna2.rmsnorm_fwd failed with rc={rc}")
        ctx.save_for_backward(x2d, w, rstd)
        ctx.orig_shape = orig_shape
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, w, rstd = ctx.saved_tensors
        M, D = x2d.shape
        dy2d = grad_out.reshape(M, D).contiguous()
        dx = torch.empty_like(x2d)
        dw = torch.empty_like(w)
        n_groups = max(1, min(64, M))
        dw_partial = torch.empty((n_groups, D), device=x2d.device, dtype=torch.float32)
        rc = int(torch.ops.torch_rdna2.rmsnorm_bwd(x2d, w, dy2d, rstd, dx, dw, dw_partial))
        if rc != 0:
            raise RuntimeError(f"torch_rdna2.rmsnorm_bwd failed with rc={rc}")
        return dx.view(ctx.orig_shape), dw, None


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Wave32 FP16 RMSNorm (Fwd + deterministic Bwd) with fail-closed fallback."""
    if (
        x.is_cuda
        and x.dtype == torch.float16
        and weight.dtype == torch.float16
        and (x.shape[-1] % 2 == 0)
        and x.shape[-1] <= 8192
        and is_rdna2_device(x.device)
    ):
        return _RMSNormFn.apply(x, weight, float(eps))
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd).to(x.dtype) * weight


class _SwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor):
        load_extension()
        orig_shape = x.shape
        K2 = orig_shape[-1]
        K = K2 // 2
        x2d = x.reshape(-1, K2).contiguous()
        y = torch.empty((x2d.shape[0], K), device=x.device, dtype=x.dtype)
        rc = int(torch.ops.torch_rdna2.swiglu_fwd(x2d, y))
        if rc != 0:
            raise RuntimeError(f"torch_rdna2.swiglu_fwd failed with rc={rc}")
        ctx.save_for_backward(x2d)
        ctx.orig_shape = orig_shape
        return y.view(*orig_shape[:-1], K)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x2d,) = ctx.saved_tensors
        K = x2d.shape[1] // 2
        dy2d = grad_out.reshape(x2d.shape[0], K).contiguous()
        dx = torch.empty_like(x2d)
        rc = int(torch.ops.torch_rdna2.swiglu_bwd(x2d, dy2d, dx))
        if rc != 0:
            raise RuntimeError(f"torch_rdna2.swiglu_bwd failed with rc={rc}")
        return dx.view(ctx.orig_shape)


def swiglu(x: torch.Tensor) -> torch.Tensor:
    """Fused FP16 SwiGLU (silu(g) * u) on [..., 2*K] -> [..., K] (Fwd + Bwd)."""
    if (
        x.is_cuda
        and x.dtype == torch.float16
        and (x.shape[-1] % 4 == 0)
        and is_rdna2_device(x.device)
    ):
        return _SwiGLUFn.apply(x)
    g, u = x.chunk(2, dim=-1)
    return torch.nn.functional.silu(g) * u


def l2norm_scale(x: torch.Tensor, gamma_scaled_f32: torch.Tensor) -> torch.Tensor:
    """Zero-LDS 16-waves/SIMD Wave32 L2NormScale (inference, FP16, D in {192,256,384,512})."""
    if (
        not x.requires_grad
        and x.is_cuda
        and x.dtype == torch.float16
        and x.shape[-1] in (192, 256, 384, 512)
        and is_rdna2_device(x.device)
    ):
        load_extension()
        orig_shape = x.shape
        D = orig_shape[-1]
        x2d = x.reshape(-1, D).contiguous()
        g = gamma_scaled_f32.contiguous().to(torch.float32)
        y = torch.empty_like(x2d)
        rc = int(torch.ops.torch_rdna2.l2norm_scale(x2d, g, y))
        if rc == 0:
            return y.view(orig_shape)
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).sum(dim=-1, keepdim=True) + 1e-12)
    return (xf * inv * gamma_scaled_f32.float()).to(x.dtype)


class ExactFP64AdamW(Optimizer):
    """Multi-tensor GPU AdamW with exact FP64 step accumulation & AMP found_inf skip."""

    _step_supports_amp_scaling = True

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None, *, grad_scaler=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        load_extension()

        found_inf_t = None
        if grad_scaler is not None:
            per_dev = getattr(grad_scaler, "_found_inf_per_device", None)
            if callable(per_dev):
                found_map = per_dev(self)
                if found_map:
                    found_inf_t = next(iter(found_map.values()))

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
            eps = float(group["eps"])
            wd = float(group["weight_decay"])

            p_ptrs, g_ptrs, m_ptrs, v_ptrs, sizes, offsets = [], [], [], [], [], []
            total = 0
            dev = None
            step_val = None

            for p in group["params"]:
                if p.grad is None:
                    continue
                if not p.is_cuda or p.dtype != torch.float32 or p.grad.dtype != torch.float32 or not p.is_contiguous():
                    raise RuntimeError("ExactFP64AdamW requires contiguous CUDA FP32 master parameters and gradients")
                if dev is None:
                    dev = p.device
                elif p.device != dev:
                    raise RuntimeError("ExactFP64AdamW requires all params in a group on the same device")
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] += 1
                if step_val is None:
                    step_val = int(state["step"])
                g_c = p.grad.contiguous()
                p_ptrs.append(p.data_ptr())
                g_ptrs.append(g_c.data_ptr())
                m_ptrs.append(state["exp_avg"].data_ptr())
                v_ptrs.append(state["exp_avg_sq"].data_ptr())
                n = p.numel()
                sizes.append(n)
                offsets.append(total)
                total += n

            if not p_ptrs or dev is None or step_val is None:
                continue

            pt = torch.tensor(p_ptrs, device=dev, dtype=torch.int64)
            gt = torch.tensor(g_ptrs, device=dev, dtype=torch.int64)
            mt = torch.tensor(m_ptrs, device=dev, dtype=torch.int64)
            vt = torch.tensor(v_ptrs, device=dev, dtype=torch.int64)
            st = torch.tensor(sizes, device=dev, dtype=torch.int64)
            ot = torch.tensor(offsets, device=dev, dtype=torch.int64)
            fi = found_inf_t.to(device=dev, dtype=torch.float32) if found_inf_t is not None else None

            rc = int(torch.ops.torch_rdna2.exact_adamw_multi(
                pt, gt, mt, vt, st, ot, fi, int(total), lr, beta1, beta2, eps, wd, step_val
            ))
            if rc != 0:
                raise RuntimeError(f"torch_rdna2.exact_adamw_multi failed with rc={rc}")
        return loss
