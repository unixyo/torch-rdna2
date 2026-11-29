# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""AOT binary loader for torch-rdna2 (librdna2_kernels.so + _C.abi3.so).

Zero silent JIT compilation; promotes already-loaded libtorch C-shim symbols
to RTLD_GLOBAL so one abi3 extension spans PyTorch 2.11+rocm10.0 and 2.12+rocm10.2.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import threading
import warnings
from pathlib import Path
from typing import Any

import torch

_LOAD_LOCK = threading.Lock()
_C_MOD: Any = None
_META: dict[str, Any] = {}
_FAKE_REGISTERED = False


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _promote_torch_shim_symbols() -> None:
    """Expose already-loaded libtorch_cpu/hip C-shim symbols for abi3 resolution."""
    tlib = Path(torch.__file__).resolve().parent / "lib"
    flags = getattr(os, "RTLD_NOW", 2) | getattr(os, "RTLD_GLOBAL", 256)
    for name in ("libtorch_cpu.so", "libtorch_hip.so"):
        cand = tlib / name
        if cand.exists():
            ctypes.CDLL(str(cand), mode=flags)


def _register_fake_ops() -> None:
    global _FAKE_REGISTERED
    if _FAKE_REGISTERED:
        return
    ops_ret_int = [
        "q8_1_quant_v03",
        "gguf_gemm_v03",
        "sdpa_sage_v35",
        "brick_prepare_v03",
        "brick_attention_v03",
        "sdpa_v03_fwd",
        "fa2_v03_bwd",
        "head_rmsnorm_rope_",
        "sdpa_v2_fwd",
        "sdpa_v2_masked_fwd",
        "fa2_bwd_strided",
        "sdpa_block_sparse_sage_v3",
        "fa2_bwd",
        "sdpa_idol_flash_d64",
        "sdpa_idol_sage_d64",
        "sdpa_seplab_d64",
        "sdpa_pope_fwd",
        "sdpa_sage_v3",
        "sdpa_sage2_v4",
        "int8_gemm",
        "convrot256_quant_v2",
        "rmsnorm_fwd",
        "rmsnorm_bwd",
        "swiglu_fwd",
        "swiglu_bwd",
        "l2norm_scale",
        "conv1d_fwd",
        "exact_adamw_multi",
    ]
    for name in ops_ret_int:
        try:
            torch.library.register_fake(f"torch_rdna2::{name}")(lambda *args, **kwargs: 0)
        except Exception as exc:
            warnings.warn(
                f"torch_rdna2: failed to register fake impl for {name}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
    _FAKE_REGISTERED = True


def load_extension() -> Any:
    """Load the pre-built _C.abi3.so and librdna2_kernels.so once per process."""
    global _C_MOD, _META
    if _C_MOD is not None:
        return _C_MOD
    with _LOAD_LOCK:
        if _C_MOD is not None:
            return _C_MOD
        pkg_dir = Path(__file__).resolve().parent
        kernel_so = pkg_dir / "_lib" / "librdna2_kernels.so"
        ext_so = pkg_dir / "_C.abi3.so"
        if not kernel_so.exists():
            raise RuntimeError(
                f"Missing prebuilt kernel library: {kernel_so}. "
                "Run scripts/build.py to build librdna2_kernels.so."
            )
        if not ext_so.exists():
            raise RuntimeError(
                f"Missing prebuilt abi3 binding: {ext_so}. "
                "Run scripts/build.py to build _C.abi3.so."
            )
        if torch.version.hip is None:
            raise RuntimeError(
                "torch-rdna2 requires a ROCm-enabled PyTorch build (torch.version.hip is None)."
            )
        _promote_torch_shim_symbols()
        from . import _C  # type: ignore[attr-defined]

        _register_fake_ops()
        _C_MOD = _C
        _META = {
            "kernel_so": str(kernel_so),
            "kernel_sha256": _sha256(kernel_so),
            "ext_so": str(ext_so),
            "ext_sha256": _sha256(ext_so),
            "torch_version": torch.__version__,
            "hip_version": torch.version.hip,
        }
        return _C_MOD


def loader_metadata() -> dict[str, Any]:
    load_extension()
    return dict(_META)
