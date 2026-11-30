# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""torch-rdna2: MIT Direct HIP Wave32 acceleration suite for AMD RDNA2 (gfx1030/31/32).

Importing this package has ZERO global side effects (never patches aten::* or F.*).
Call `torch_rdna2.enable(...)` or use `with torch_rdna2.enabled(...):` to opt in.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

from . import brick, comfy, comfy_gguf, conv, fused, gguf, int8, norm_optim, runtime, sdpa, sparse, varlen
from .comfy import (
    ComfyBridgeHandle,
    ComfyGGUFHandle,
    comfy_gguf_bridge,
    install_comfy_gguf_bridge,
    comfy_bridge,
    comfy_bridge_status,
    evict_zombie_vram,
    install_comfy_bridge,
    remove_comfy_bridge,
)
from .conv import (conv1d_direct, unit_temporal_conv2d, fp16_conv3d, fp16_conv2d,
                   causal_conv3d, fp16_causal_conv3d, causal_vae_accelerated,
                   patch_wan_vae, CausalVAEHandle)
from .gguf import gguf_linear, quantize_q8_1
from .brick import BrickSparseConfig, BrickSparsePlan, make_brick_sparse_plan, brick_sparse_sage_attention
from .fused import head_rmsnorm_rope, head_rmsnorm_rope_, nd_rope_frequencies
from .varlen import flash_attention_varlen, sliding_window_attention
from .int8 import convrot256_quant, int8_gemm_dequant
from .norm_optim import ExactFP64AdamW, l2norm_scale, rmsnorm, swiglu
from .runtime import check_miopen_guards, device_profile, doctor_report, is_rdna2_device
from .sdpa import ApproxMode, flash_attention, pope_attention, sage_attention
from .sparse import (
    DynamicSparseConfig,
    SparseQualityPolicy,
    SparseSchedule,
    VideoSparsePlan,
    block_sparse_sage_attention,
    build_dynamic_sparse_lut,
    dynamic_block_sparse_sage_attention,
    make_video_sparse_plan,
)

__version__ = "0.4.0"


class EnableHandle:
    """Reversible handle returned by `torch_rdna2.enable(...)`."""

    def __init__(self, *, sdpa_enabled: bool, conv_t1_enabled: bool) -> None:
        self._sdpa = sdpa_enabled
        self._conv_t1 = conv_t1_enabled
        self._active = True

    def remove(self) -> None:
        if not self._active:
            return
        self._active = False
        if self._sdpa:
            sdpa.remove_sdpa_override()
        if self._conv_t1:
            conv.disable_unit_temporal_conv2d()

    def __enter__(self) -> "EnableHandle":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.remove()


def enable(
    *,
    sdpa_override: bool = True,
    sdpa_approx: ApproxMode = "none",
    sdpa_allow_bf16_fp32: bool = False,
    conv_t1_3d: bool = True,
    miopen_guards: str = "warn",
) -> EnableHandle:
    """Opt-in reversible activation of RDNA2 PyTorch acceleration hooks.

    Default uses the Exact Track ONLY (Exact FP16 Flash Fwd+Bwd via
    SDPBackend.OVERRIDEABLE, exact-geometry T=1 Conv3d->Conv2d, MIOpen check).
    """
    check_miopen_guards(mode=miopen_guards)
    if sdpa_override:
        sdpa.install_sdpa_override(approx=sdpa_approx, allow_bf16_fp32=sdpa_allow_bf16_fp32)
    if conv_t1_3d:
        conv.enable_unit_temporal_conv2d()
    return EnableHandle(sdpa_enabled=sdpa_override, conv_t1_enabled=conv_t1_3d)


def disable() -> None:
    """Cleanly remove active RDNA2 dispatcher overrides."""
    sdpa.remove_sdpa_override()
    conv.disable_unit_temporal_conv2d()


@contextmanager
def enabled(**kwargs: Any) -> Iterator[EnableHandle]:
    """Scoped context manager around `torch_rdna2.enable(...)`."""
    handle = enable(**kwargs)
    try:
        yield handle
    finally:
        handle.remove()


def status() -> dict[str, Any]:
    return {
        "version": __version__,
        "sdpa_override": sdpa.sdpa_override_status(),
        "miopen_guards": check_miopen_guards(mode="ignore"),
    }


__all__ = [
    "__version__",
    "EnableHandle",
    "enable",
    "disable",
    "enabled",
    "status",
    "device_profile",
    "is_rdna2_device",
    "check_miopen_guards",
    "doctor_report",
    "flash_attention",
    "flash_attention_varlen",
    "sliding_window_attention",
    "head_rmsnorm_rope",
    "head_rmsnorm_rope_",
    "nd_rope_frequencies",
    "gguf_linear",
    "quantize_q8_1",
    "BrickSparseConfig",
    "BrickSparsePlan",
    "make_brick_sparse_plan",
    "brick_sparse_sage_attention",
    "sage_attention",
    "pope_attention",
    "SparseSchedule",
    "SparseQualityPolicy",
    "VideoSparsePlan",
    "make_video_sparse_plan",
    "block_sparse_sage_attention",
    "DynamicSparseConfig",
    "build_dynamic_sparse_lut",
    "dynamic_block_sparse_sage_attention",
    "int8_gemm_dequant",
    "convrot256_quant",
    "fp16_conv3d",
    "fp16_conv2d",
    "causal_conv3d",
    "fp16_causal_conv3d",
    "causal_vae_accelerated",
    "patch_wan_vae",
    "CausalVAEHandle",
    "unit_temporal_conv2d",
    "conv1d_direct",
    "rmsnorm",
    "swiglu",
    "l2norm_scale",
    "ExactFP64AdamW",
    "ComfyBridgeHandle",
    "ComfyGGUFHandle",
    "comfy_gguf_bridge",
    "install_comfy_gguf_bridge",
    "install_comfy_bridge",
    "remove_comfy_bridge",
    "comfy_bridge",
    "comfy_bridge_status",
    "evict_zombie_vram",
    "comfy",
    "comfy_gguf",
    "brick",
    "fused",
    "gguf",
    "varlen",
    "sdpa",
    "sparse",
    "int8",
    "conv",
    "norm_optim",
    "runtime",
]
