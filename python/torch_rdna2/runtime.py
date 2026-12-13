# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""RDNA2 hardware 2-Tier CU detection and MIOpen gfx1030 bug diagnostics."""
from __future__ import annotations

import os
import warnings
from typing import Any

import torch

from ._loader import load_extension, loader_metadata

REQUIRED_MIOPEN_ENV = {
    "MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1": "0",
    # One switch, two names: MIOpen reads only OCL up to ROCm 7.2.x and only HIP
    # after rocm-libraries#6935, so a check of one name passes where it has no effect.
    "MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53": "0",
    "MIOPEN_DEBUG_CONV_DIRECT_OCL_WRW53": "0",
}

_PROFILE_CACHE: dict[int, dict[str, Any]] = {}


def device_profile(device: int | torch.device | None = None) -> dict[str, Any]:
    """Query cached RDNA2 2-Tier profile (Universal gfx103x vs Flagship 80-CU)."""
    if isinstance(device, torch.device):
        idx = 0 if device.index is None else int(device.index)
    elif device is None:
        idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
    else:
        idx = int(device)
    if idx in _PROFILE_CACHE:
        return dict(_PROFILE_CACHE[idx])
    ext = load_extension()
    if torch.cuda.is_available():
        # Ensure HIP/HSA runtime is initialized before HSA agent topology query.
        torch.cuda.init()
    prof = dict(ext.device_profile(idx))
    prof["tier"] = "flagship_80cu" if prof.get("is_flagship_80cu") else (
        "universal_rdna2" if prof.get("is_rdna2") else "unsupported"
    )
    _PROFILE_CACHE[idx] = prof
    return dict(prof)


def is_rdna2_device(device: int | torch.device | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return bool(device_profile(device).get("is_rdna2", 0))
    except Exception:
        return False


def check_miopen_guards(mode: str = "warn") -> dict[str, Any]:
    """Check known broken gfx1030 MIOpen solver env vars (V4R1 / WRW53)."""
    missing: dict[str, dict[str, str | None]] = {}
    for key, expected in REQUIRED_MIOPEN_ENV.items():
        actual = os.environ.get(key)
        if actual != expected:
            missing[key] = {"expected": expected, "actual": actual}
    ok = len(missing) == 0
    if not ok and mode != "ignore":
        msg = (
            "RDNA2 (gfx1030) MIOpen bug-guard env vars are not set: "
            + ", ".join(f"{k}={v['expected']} (got {v['actual']!r})" for k, v in missing.items())
            + ". Export them before importing/running Conv2d/Conv1d workloads to avoid silent "
              "bad-output or crash bugs in MIOpen V4R1 / WRW53 solvers."
              " MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53 and MIOPEN_DEBUG_CONV_DIRECT_OCL_WRW53 are one"
              " switch; each MIOpen build reads only one of them, so both are checked."
        )
        if mode == "strict":
            raise RuntimeError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return {"ok": ok, "missing": missing}


def doctor_report() -> dict[str, Any]:
    """Collect full diagnostic report for `torch-rdna2 doctor`."""
    meta = loader_metadata()
    cuda_ok = torch.cuda.is_available()
    dev_count = torch.cuda.device_count() if cuda_ok else 0
    profiles = [device_profile(i) for i in range(dev_count)] if cuda_ok else []
    miopen = check_miopen_guards(mode="ignore")
    overrideable_avail = hasattr(torch.nn.attention.SDPBackend, "OVERRIDEABLE")
    return {
        "torch_version": torch.__version__,
        "hip_version": torch.version.hip,
        "cuda_available": cuda_ok,
        "device_count": dev_count,
        "devices": profiles,
        "sdp_overrideable_supported": overrideable_avail,
        "miopen_guards": miopen,
        "artifacts": {
            "kernel_sha256": meta["kernel_sha256"],
            "ext_sha256": meta["ext_sha256"],
        },
    }
