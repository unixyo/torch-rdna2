# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""RDNA2 Wave32 SDPA operations and official reversible SDPBackend.OVERRIDEABLE hook."""
from __future__ import annotations

import math
import threading
from typing import Any, Literal

import torch
from torch.nn.attention import SDPBackend

from ._loader import load_extension
from .runtime import is_rdna2_device

ApproxMode = Literal["none", "sage_v3", "sage_v3_legacy", "sage_v35", "sage2_v4"]
_SAGE_MODES = ("sage_v3", "sage_v3_legacy", "sage_v35", "sage2_v4")

_HOOK_LOCK = threading.RLock()
_ATEN_CUDA_LIB: Any = None
_ATEN_CIA_LIB: Any = None
_DISPATCH_STATS: dict[str, int] = {"fwd": 0, "bwd": 0, "fallback": 0}
_HOOK_CONFIG: dict[str, Any] = {
    "enabled": False,
    "approx": "none",
    "allow_bf16_fp32": False,
}


def _check_scale(scale: float | None, head_dim: int) -> float:
    sc = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)
    if not math.isfinite(sc) or abs(sc) > 1.0e25:
        raise ValueError(f"Invalid attention scale: {sc}")
    return sc


def _is_aligned_4d(t: torch.Tensor) -> bool:
    if t.ndim != 4 or t.stride(3) != 1:
        return False
    eb = t.element_size()
    if (t.data_ptr() & 15) != 0:
        return False
    return all(((t.stride(i) * eb) % 16) == 0 for i in range(3))


def _ensure_aligned_4d(t: torch.Tensor) -> torch.Tensor:
    """Return a 16-byte-aligned 4D tensor, cloning misaligned contiguous offset views."""
    if _is_aligned_4d(t):
        return t
    c = t.contiguous()
    if (c.data_ptr() & 15) != 0:
        c = c.clone(memory_format=torch.contiguous_format)
    return c


class _FlashAttentionAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool, scale: float):
        load_extension()
        B, Hq, NQ, D = q.shape
        Hk = k.shape[1]
        NK = k.shape[2]
        need_bwd = q.requires_grad or k.requires_grad or v.requires_grad
        out = torch.empty_like(q)
        lse = torch.empty((B, Hq, NQ), device=q.device, dtype=torch.float32) if need_bwd else None
        rc = int(torch.ops.torch_rdna2.sdpa_v2_fwd(q, k, v, out, lse, bool(is_causal), float(scale)))
        if rc != 0:
            raise RuntimeError(f"torch_rdna2.sdpa_v2_fwd failed with rc={rc}")
        if need_bwd:
            ctx.save_for_backward(q, k, v, out, lse)
            ctx.is_causal = bool(is_causal)
            ctx.scale = float(scale)
            ctx.hk = Hk
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k, v, out, lse = ctx.saved_tensors
        dq, dk, dv = _run_fa2_bwd(
            grad_out, q, k, v, out, lse,
            is_causal=ctx.is_causal,
            scale=ctx.scale,
        )
        return dq, dk, dv, None, None


def _run_fa2_bwd(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    *,
    is_causal: bool,
    scale: float,
    split_st_dpt: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    load_extension()
    B, Hq, NQ, D = q.shape
    Hk = k.shape[1]
    NK = k.shape[2]
    gqa = Hq // Hk

    # Preserve native BHSD/BSHD outer strides. GQA is reduced inside the
    # deterministic KV-owner kernel, without repeated K/V or group gradients.
    orig_dtype = q.dtype
    qc, kc, vc, oc, doc = q, k, v, out, grad_out
    if orig_dtype != torch.float16:
        qc, kc, vc, oc, doc = (x.to(torch.float16) for x in (q,k,v,out,grad_out))
    if not _is_aligned_4d(doc):
        doc = doc.contiguous()
    lsec = lse if lse.is_contiguous() else lse.contiguous()
    delta = torch.empty((B,Hq,NQ),device=q.device,dtype=torch.float32)
    dq, dk, dv = torch.empty_like(qc), torch.empty_like(kc), torch.empty_like(vc)
    use_split = (D == 128) if split_st_dpt is None else bool(split_st_dpt)
    # Paired ABBA selects v0.2's 128-thread register-tiled D128 path.
    # Keep the proven v0.1 contiguous D64 path; native strided/GQA uses v0.2.
    old_fast = D == 64 and gqa == 1 and all(x.is_contiguous() for x in (qc,kc,vc,oc,doc))
    if old_fast:
        rc = int(torch.ops.torch_rdna2.fa2_bwd(
            qc,kc,vc,oc,doc,lsec,delta,dq,dk,dv,
            bool(is_causal),bool(use_split),float(scale)))
    else:
        rc = int(torch.ops.torch_rdna2.fa2_bwd_strided(
            qc,kc,vc,oc,doc,lsec,delta,dq,dk,dv,
            bool(is_causal),int(use_split),float(scale)))
    if rc != 0:
        raise RuntimeError(f"torch_rdna2 backward failed with rc={rc}")
    if orig_dtype != torch.float16:
        dq,dk,dv = (x.to(orig_dtype) for x in (dq,dk,dv))
    return dq,dk,dv




def _prepare_attn_mask(mask: torch.Tensor, q: torch.Tensor, nk: int) -> torch.Tensor:
    if mask.device != q.device:
        raise ValueError("attn_mask must be on the same device as query")
    if mask.dtype not in (torch.bool,torch.float32,q.dtype):
        raise ValueError("attn_mask must be bool or floating point")
    if mask.ndim > 4:
        raise ValueError("attn_mask must broadcast to [B,H,NQ,NK]")
    shape=(1,)*(4-mask.ndim)+tuple(mask.shape)
    target=(*q.shape[:3],nk)
    if any(a!=1 and a!=b for a,b in zip(shape,target)):
        raise ValueError("attn_mask shape does not broadcast to attention scores")
    return mask.reshape(shape)

def _masked_forward(q,k,v,mask,is_causal,scale,lse=None):
    mask = _prepare_attn_mask(mask,q,k.shape[2])
    out = torch.empty_like(q)
    rc=int(torch.ops.torch_rdna2.sdpa_v2_masked_fwd(q,mask,k,v,out,lse,bool(is_causal),float(scale)))
    if rc:
        raise RuntimeError(f"torch_rdna2 masked forward failed with rc={rc}")
    return out

def flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_causal: bool = False,
    scale: float | None = None,
    prefer_v2: bool = False,
    attn_mask: torch.Tensor | None = None,
    window_size: tuple[int, int] | None = None,
) -> torch.Tensor:
    """RDNA2 Wave32 FlashAttention-2 (Fwd + deterministic 0-atomic Bwd).

    Input layout: [B, H, S, D] (contiguous BHSD or zero-copy strided BSHD views).
    Supports D64/128 forward/backward and D256 inference, GQA, causal and
    FP16/BF16/FP32 I/O. window_size=(left,right) uses local upper-left alignment;
    -1 is unlimited. Packed sequences use flash_attention_varlen.

    Precision contract:
    - FP16 inputs run on the Exact Track (FP16 `v_dot2c_f32_f16` with FP32 online
      softmax accumulation and FP16 output).
    - BF16/FP32 inputs use an FP16-compute mixed-precision fast path: Q/K/V are
      converted to FP16 on load for `v_dot2c_f32_f16` (dynamic range +/-65504,
      ~6e-8 subnormal floor) with FP32 softmax accumulation and native dtype output
      writeback (backward also converts inputs to FP16). Use PyTorch MATH if full
      FP32/BF16 exponent range or >11-bit mantissa precision is required.
    """
    load_extension()
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("flash_attention expects 4D [B, H, S, D] tensors")
    B, Hq, NQ, D = q.shape
    Hk, NK = k.shape[1], k.shape[2]
    sc = _check_scale(scale, D)
    if window_size is not None:
        if attn_mask is not None:
            raise ValueError("window_size and explicit attn_mask cannot be combined")
        from .varlen import sliding_window_attention
        return sliding_window_attention(q, k, v, window_size=window_size, is_causal=is_causal, scale=sc)
    if B == 0 or Hq == 0 or NQ == 0 or NK == 0:
        return torch.empty_like(q)
    need_grad = q.requires_grad or k.requires_grad or v.requires_grad
    if D == 256 and (need_grad or attn_mask is not None):
        from torch.nn.attention import sdpa_kernel
        with sdpa_kernel(SDPBackend.MATH):
            return torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=sc, enable_gqa=Hq != Hk)

    if attn_mask is not None:
        if is_causal:
            raise ValueError("Explicit attn_mask should not be set when is_causal=True")
        mask=_prepare_attn_mask(attn_mask,q,NK)
        if need_grad or mask.requires_grad:
            from torch.nn.attention import sdpa_kernel
            with sdpa_kernel(SDPBackend.MATH):
                return torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=is_causal,scale=sc,enable_gqa=Hq!=Hk)
        q, k, v = _ensure_aligned_4d(q), _ensure_aligned_4d(k), _ensure_aligned_4d(v)
        return _masked_forward(q,k,v,mask,is_causal,sc)

    if need_grad:
        q, k, v = _ensure_aligned_4d(q), _ensure_aligned_4d(k), _ensure_aligned_4d(v)
        return _FlashAttentionAutograd.apply(q, k, v, bool(is_causal), sc)

    # Inference fast-paths (FP16 exact; BF16/FP32 use FP16-compute mixed precision):
    # 1. Single-tile D=64 NK<=64 (e.g., Roformer freq 9208x1x62): seplab #1 overall (0.78ms)
    if (
        not prefer_v2
        and D == 64
        and not is_causal
        and Hq == Hk
        and NK <= 64
        and q.dtype == torch.float16
        and _is_aligned_4d(q)
        and _is_aligned_4d(k)
        and _is_aligned_4d(v)
        and q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
    ):
        out = torch.empty_like(q)
        rc = int(torch.ops.torch_rdna2.sdpa_seplab_d64(q, k, v, out, sc, 0))
        if rc == 0:
            return out

    # 2. Long D=64 non-causal Hq==Hk (e.g., Idol 12294 / Std 4096): Idol Flash #1 overall (21.7 TF/s)
    if (
        not prefer_v2
        and D == 64
        and not is_causal
        and Hq == Hk
        and NK >= 512
        and NQ >= 512
        and B * Hq <= 65535
        and _is_aligned_4d(q)
        and _is_aligned_4d(k)
        and _is_aligned_4d(v)
    ):
        kv_hnd_f16 = (q.dtype == torch.float16 and k.is_contiguous() and v.is_contiguous())
        out = torch.empty_like(q)
        if kv_hnd_f16:
            k_scr = torch.empty((1,), device=q.device, dtype=torch.float16)
            v_scr = k_scr
        else:
            k_scr = torch.empty((B * Hk, NK, 64), device=q.device, dtype=torch.float16)
            v_scr = torch.empty((B * Hk, NK, 64), device=q.device, dtype=torch.float16)
        rc = int(torch.ops.torch_rdna2.sdpa_idol_flash_d64(q, k, v, k_scr, v_scr, out, kv_hnd_f16, sc))
        if rc == 0:
            return out

    # 3. Universal Clean-Room MIT SDPA v2 (D=128 & D=64, zero-copy BSHD/BHSD, GQA, causal)
    q, k, v = _ensure_aligned_4d(q), _ensure_aligned_4d(k), _ensure_aligned_4d(v)
    out = torch.empty_like(q)
    rc = int(torch.ops.torch_rdna2.sdpa_v2_fwd(q, k, v, out, None, bool(is_causal), sc))
    if rc != 0:
        raise RuntimeError(f"torch_rdna2.sdpa_v2_fwd failed with rc={rc}")
    return out


def pope_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
) -> torch.Tensor:
    """Asymmetric PoPE attention (D_qk=128, D_v=64, FP16) with 4x lower VRAM than V-padding."""
    load_extension()
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("pope_attention expects 4D [B, H, S, D] tensors")
    if q.shape[3] != 128 or k.shape[3] != 128 or v.shape[3] != 64:
        raise ValueError(f"pope_attention requires D_qk=128, D_v=64; got {q.shape}, {k.shape}, {v.shape}")
    if q.requires_grad or k.requires_grad or v.requires_grad:
        raise RuntimeError("pope_attention is inference-only (requires_grad must be False)")
    sc = _check_scale(scale, 128)
    qc, kc, vc = q.contiguous().to(torch.float16), k.contiguous().to(torch.float16), v.contiguous().to(torch.float16)
    B, H, NQ, _ = qc.shape
    out = torch.empty((B, H, NQ, 64), device=q.device, dtype=torch.float16)
    rc = int(torch.ops.torch_rdna2.sdpa_pope_fwd(qc, kc, vc, out, sc))
    if rc != 0:
        raise RuntimeError(f"torch_rdna2.sdpa_pope_fwd failed with rc={rc}")
    return out.to(q.dtype)


def sage_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_causal: bool = False,
    scale: float | None = None,
    smooth_k: bool = True,
    mode: Literal["sage_v3", "sage_v3_legacy", "sage_v35", "sage2_v4"] = "sage_v3",
) -> torch.Tensor:
    """Explicit opt-in approximate INT8-QK SageAttention (inference-only).

    smooth_k=True is the mandatory safe default (prevents -6.23 dB SNR drop on DC-biased keys).
    """
    load_extension()
    if q.requires_grad or k.requires_grad or v.requires_grad:
        raise RuntimeError("sage_attention is strictly inference-only (wrap in torch.no_grad())")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("sage_attention expects 4D [B, H, S, D] tensors")
    if mode not in _SAGE_MODES:
        raise ValueError(f"Unsupported Sage mode: {mode!r}")
    B, H, NQ, D = q.shape
    if mode == "sage_v35" and D != 128:
        raise ValueError(f"{mode} requires head dimension 128")
    if k.shape[1] != H or v.shape[1] != H:
        raise ValueError("sage_attention currently requires Hq == Hk")
    NK = k.shape[2]
    sc = _check_scale(scale, D)
    BH = B * H

    # Long D=64 non-causal Idol Sage #1 overall (26.56 TF/s)
    if D == 64 and not is_causal and mode in ("sage_v3", "sage_v3_legacy") and NK >= 512 and NQ >= 512:
        n_qblk64 = (NQ + 63) // 64
        n_kblk64 = (NK + 63) // 64
        q_use = q if _is_aligned_4d(q) else q.contiguous()
        k_use = k if _is_aligned_4d(k) else k.contiguous()
        v_use = v if _is_aligned_4d(v) else v.contiguous()
        v_hnd_f16 = (v_use.dtype == torch.float16 and v_use.is_contiguous())
        qq = torch.empty((BH, NQ, 64), device=q.device, dtype=torch.int8)
        kq = torch.empty((BH, NK, 64), device=q.device, dtype=torch.int8)
        qs = torch.empty((BH, n_qblk64), device=q.device, dtype=torch.float32)
        ks = torch.empty((BH, n_kblk64), device=q.device, dtype=torch.float32)
        v_scr = torch.empty((1,), device=q.device, dtype=torch.float16) if v_hnd_f16 else torch.empty((BH, NK, 64), device=q.device, dtype=torch.float16)
        out = torch.empty_like(q_use)
        rc = int(torch.ops.torch_rdna2.sdpa_idol_sage_d64(
            q_use, k_use, v_use, qq, kq, qs, ks, v_scr, out, v_hnd_f16, sc
        ))
        if rc == 0:
            return out

    # D128 uses measured v3.5; explicit legacy mode retains BN64 arithmetic.
    q_use = _ensure_aligned_4d(q)
    # contiguous FP16 offset views may retain a misaligned data pointer.
    k_hnd = _ensure_aligned_4d(k.contiguous().to(torch.float16))
    v_hnd = _ensure_aligned_4d(v.contiguous().to(torch.float16))
    n_qblk = (NQ + 127) // 128
    n_kblk = (NK + 63) // 64
    qq = torch.empty((BH, NQ, D), device=q.device, dtype=torch.int8)
    kq = torch.empty((BH, NK, D), device=q.device, dtype=torch.int8)
    qs = torch.empty((BH, n_qblk * 2), device=q.device, dtype=torch.float32)
    ks = torch.empty((BH, n_kblk), device=q.device, dtype=torch.float32)
    kmean = torch.empty((BH, D), device=q.device, dtype=torch.float32)
    out = torch.empty_like(q_use)

    if mode == "sage2_v4":
        # Each 64-token quant block writes a complete 16-word pack even at NK tails.
        vpack = torch.empty((BH, n_kblk * 16, D), device=q.device, dtype=torch.int32)
        vscale = torch.empty((BH, n_kblk, D), device=q.device, dtype=torch.float32)
        vsum = torch.empty((BH, n_kblk, D), device=q.device, dtype=torch.int32)
        vmean = torch.empty((BH, D), device=q.device, dtype=torch.float32)
        op_name = "sdpa_sage2_v4"
        op = getattr(torch.ops.torch_rdna2, op_name)
        rc = int(op(
            q_use, k_hnd, v_hnd, qq, kq, qs, ks, kmean,
            vpack, vscale, vsum, vmean, out,
            bool(is_causal), bool(smooth_k), sc,
        ))
        if rc != 0:
            raise RuntimeError(f"torch_rdna2.{op_name} failed with rc={rc}")
        return out

    # Sage v3 always centers K internally (smooth_k=True)
    if not smooth_k:
        raise ValueError("sage_v3 enforces smooth_k=True by design to avoid DC-bias SNR collapse.")
    use_v35 = D == 128 and mode in ("sage_v3", "sage_v35")
    op_name = "sdpa_sage_v35" if use_v35 else "sdpa_sage_v3"
    op = getattr(torch.ops.torch_rdna2, op_name)
    rc = int(op(
        q_use, k_hnd, v_hnd, qq, kq, qs, ks, kmean, out, bool(is_causal), sc
    ))
    if rc != 0:
        raise RuntimeError(f"torch_rdna2.{op_name} failed with rc={rc}")
    return out


# =============================================================================
# Official Reversible PyTorch Dispatcher Hook (SDPBackend.OVERRIDEABLE)
# =============================================================================

def _can_use_overrideable(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None,
    dropout_p: float,
    is_causal: bool,
    scale: float | None,
    enable_gqa: bool,
) -> bool:
    if not _HOOK_CONFIG["enabled"]:
        return False
    # Respect `with torch.nn.attention.sdpa_kernel(SDPBackend.MATH):`!
    if hasattr(torch._C, "_get_overrideable_sdp_enabled"):
        if not torch._C._get_overrideable_sdp_enabled():
            return False
    if dropout_p != 0.0:
        return False
    if not (query.is_cuda and key.is_cuda and value.is_cuda):
        return False
    if query.device != key.device or query.device != value.device:
        return False
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        return False
    if not is_rdna2_device(query.device):
        return False
    B, Hq, NQ, D = query.shape
    Bk, Hk, NK, Dk = key.shape
    Bv, Hv, Nv, Dv = value.shape
    if B != Bk or B != Bv or Hk != Hv or NK != Nv or D != Dk or D != Dv:
        return False
    if D not in (64, 128, 256) or B <= 0 or B > 65535 or Hq <= 0 or Hq > 65535:
        return False
    if D == 256 and (attn_mask is not None or any(x.requires_grad for x in (query, key, value))):
        return False
    if Hk <= 0 or (Hq % Hk) != 0:
        return False
    if Hq != Hk and not enable_gqa:
        return False
    if NQ <= 0 or NK <= 0 or NQ > 16777215 or NK > 16777215:
        return False
    allowed_dtypes = (torch.float16, torch.bfloat16, torch.float32) if _HOOK_CONFIG["allow_bf16_fp32"] else (torch.float16,)
    if query.dtype not in allowed_dtypes or key.dtype != query.dtype or value.dtype != query.dtype:
        return False
    if scale is not None:
        sc = float(scale)
        if not math.isfinite(sc) or abs(sc) > 1.0e25:
            return False
    if attn_mask is not None:
        if is_causal:
            return False
        if torch.is_grad_enabled() and any(x.requires_grad for x in (query,key,value,attn_mask)):
            return False
        try:
            _prepare_attn_mask(attn_mask,query,NK)
        except (ValueError,RuntimeError):
            return False
    if not (_is_aligned_4d(query) and _is_aligned_4d(key) and _is_aligned_4d(value)):
        return False
    return True


def _impl_fused_sdp_choice(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    *,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> int:
    if _can_use_overrideable(query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa):
        return int(SDPBackend.OVERRIDEABLE.value)
    if hasattr(torch._C, "_get_math_sdp_enabled") and not torch._C._get_math_sdp_enabled():
        return int(SDPBackend.ERROR.value)
    return int(SDPBackend.MATH.value)


def _impl_sdpa_composite(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    *,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    # Replacing the public composite also replaces its native argument checks.
    # The internal math op alone accepts cross-dtype masks that public SDPA rejects.
    if attn_mask is not None and attn_mask.dtype not in (torch.bool,torch.float32,query.dtype):
        raise RuntimeError("Expected attn_mask dtype to be bool, float32, or the query dtype")
    if _can_use_overrideable(query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa):
        if attn_mask is not None and not torch.is_grad_enabled():
            query,key,value,attn_mask = (x.detach() if x.requires_grad else x for x in (query,key,value,attn_mask))
        return torch.ops.aten._scaled_dot_product_fused_attention_overrideable(
            query, key, value, attn_mask, 0.0, bool(is_causal), False, scale=scale
        )[0]
    with _HOOK_LOCK:
        _DISPATCH_STATS["fallback"] += 1
    if query.is_cuda and hasattr(torch._C, "_get_math_sdp_enabled") and not torch._C._get_math_sdp_enabled():
        raise RuntimeError("No available kernel. Aborting execution.")
    return torch.ops.aten._scaled_dot_product_attention_math(
        query, key, value, attn_mask, dropout_p, is_causal, scale=scale, enable_gqa=enable_gqa
    )[0]


def _impl_overrideable_fwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    return_debug_mask: bool = False,
    *,
    scale: float | None = None,
):
    load_extension()
    with _HOOK_LOCK:
        _DISPATCH_STATS["fwd"] += 1
    B, Hq, NQ, D = query.shape
    Hk = key.shape[1]
    NK = key.shape[2]
    sc = _check_scale(scale, D)
    need_grad = query.requires_grad or key.requires_grad or value.requires_grad
    approx = _HOOK_CONFIG["approx"]

    if attn_bias is not None:
        if any(x.requires_grad for x in (query,key,value,attn_bias)):
            raise RuntimeError("Masked overrideable backward is unsupported; use F.scaled_dot_product_attention for the MATH fallback")
        out = _masked_forward(query,key,value,attn_bias,is_causal,sc)
        lse = torch.empty((B,Hq,NQ),device=query.device,dtype=torch.float32)
    elif (not need_grad) and approx in _SAGE_MODES and D in (64, 128) and Hq == Hk and (D == 128 or approx != "sage_v35"):
        out = sage_attention(query, key, value, is_causal=is_causal, scale=sc, smooth_k=True, mode=approx)
        lse = torch.empty((B, Hq, NQ), device=query.device, dtype=torch.float32)
    elif (not need_grad) and D == 64 and not is_causal and Hq == Hk and (NK <= 64 or (NK >= 512 and NQ >= 512)):
        out = flash_attention(query, key, value, is_causal=False, scale=sc)
        lse = torch.empty((B, Hq, NQ), device=query.device, dtype=torch.float32)
    else:
        out = torch.empty_like(query)
        lse = torch.empty((B, Hq, NQ), device=query.device, dtype=torch.float32)
        lse_arg = lse if need_grad else None
        rc = int(torch.ops.torch_rdna2.sdpa_v2_fwd(query, key, value, out, lse_arg, bool(is_causal), sc))
        if rc != 0:
            raise RuntimeError(f"torch_rdna2 overrideable fwd failed with rc={rc}")

    empty_i32 = torch.empty((0,), device=query.device, dtype=torch.int32)
    empty_u64 = torch.empty((0,), device=query.device, dtype=torch.int64)
    debug_mask = torch.empty((0,), device=query.device, dtype=query.dtype)
    return (out, lse, empty_i32, empty_i32, NQ, NK, empty_u64, empty_u64, debug_mask)


def _impl_overrideable_bwd(
    grad_out: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: torch.Tensor | None,
    grad_input_mask: list[bool],
    out: torch.Tensor,
    logsumexp: torch.Tensor,
    cum_seq_q: torch.Tensor,
    cum_seq_k: torch.Tensor,
    max_q: int,
    max_k: int,
    dropout_p: float,
    is_causal: bool,
    philox_seed: torch.Tensor,
    philox_offset: torch.Tensor,
    *,
    scale: float | None = None,
):
    with _HOOK_LOCK:
        _DISPATCH_STATS["bwd"] += 1
    sc = _check_scale(scale, query.shape[3])
    dq, dk, dv = _run_fa2_bwd(
        grad_out, query, key, value, out, logsumexp,
        is_causal=bool(is_causal),
        scale=sc,
    )
    need_q, need_k, need_v, need_b = (bool(x) for x in grad_input_mask)
    empty_bias = torch.empty((0,), device=query.device, dtype=query.dtype)
    return (
        dq if need_q else torch.empty((0,), device=query.device, dtype=query.dtype),
        dk if need_k else torch.empty((0,), device=query.device, dtype=query.dtype),
        dv if need_v else torch.empty((0,), device=query.device, dtype=query.dtype),
        empty_bias,
    )


def install_sdpa_override(*, approx: ApproxMode = "none", allow_bf16_fp32: bool = False) -> None:
    """Install reversible aten SDPA hooks routing through SDPBackend.OVERRIDEABLE."""
    global _ATEN_CUDA_LIB, _ATEN_CIA_LIB
    if approx != "none" and approx not in _SAGE_MODES:
        raise ValueError(f"Unsupported sdpa_approx={approx!r}")
    load_extension()
    with _HOOK_LOCK:
        _HOOK_CONFIG["enabled"] = True
        _HOOK_CONFIG["approx"] = approx
        _HOOK_CONFIG["allow_bf16_fp32"] = bool(allow_bf16_fp32)
        if _ATEN_CUDA_LIB is None:
            lib_cuda = torch.library.Library("aten", "IMPL", "CUDA")
            lib_cuda.impl("_fused_sdp_choice", _impl_fused_sdp_choice)
            lib_cuda.impl("_scaled_dot_product_fused_attention_overrideable", _impl_overrideable_fwd)
            lib_cuda.impl("_scaled_dot_product_fused_attention_overrideable_backward", _impl_overrideable_bwd)
            _ATEN_CUDA_LIB = lib_cuda
        if _ATEN_CIA_LIB is None:
            lib_cia = torch.library.Library("aten", "IMPL", "CompositeImplicitAutograd")
            lib_cia.impl("scaled_dot_product_attention", _impl_sdpa_composite)
            _ATEN_CIA_LIB = lib_cia


def remove_sdpa_override() -> None:
    """Cleanly uninstall aten SDPA hooks and restore stock PyTorch dispatch."""
    global _ATEN_CUDA_LIB, _ATEN_CIA_LIB
    with _HOOK_LOCK:
        _HOOK_CONFIG["enabled"] = False
        _HOOK_CONFIG["approx"] = "none"
        _HOOK_CONFIG["allow_bf16_fp32"] = False
        if _ATEN_CIA_LIB is not None:
            _ATEN_CIA_LIB._destroy()
            _ATEN_CIA_LIB = None
        if _ATEN_CUDA_LIB is not None:
            _ATEN_CUDA_LIB._destroy()
            _ATEN_CUDA_LIB = None


def dispatch_stats() -> dict[str, int]:
    return dict(_DISPATCH_STATS)


def reset_dispatch_stats() -> None:
    for k in _DISPATCH_STATS:
        _DISPATCH_STATS[k] = 0


def sdpa_override_status() -> dict[str, Any]:
    with _HOOK_LOCK:
        st = dict(_HOOK_CONFIG)
        st["stats"] = dict(_DISPATCH_STATS)
        return st


# Imported after dense APIs to keep the guarded sparse implementation reusable.
from .sparse import (
    DynamicSparseConfig,
    block_sparse_sage_attention,
    build_dynamic_sparse_lut,
    dynamic_block_sparse_sage_attention,
)
