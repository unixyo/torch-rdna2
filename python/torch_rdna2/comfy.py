# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Zero-patch reversible ComfyUI SDPA priority bridge and zombie-VRAM eviction helpers.

Importing this module has ZERO side effects and never imports ComfyUI eagerly.
All hooks resolve `comfy.ops` / `comfy.model_management` lazily when invoked and
restore original module attributes bit-for-bit on removal.
"""
from __future__ import annotations

import functools
import gc
import importlib
import inspect
import sys
import threading
from contextlib import contextmanager
from typing import Any, Iterator

import torch
from torch.nn.attention import SDPBackend

from . import conv, sdpa
from .runtime import check_miopen_guards
from .sdpa import ApproxMode
from .comfy_gguf import ComfyGGUFHandle, comfy_gguf_bridge, install_comfy_gguf_bridge

_BRIDGE_LOCK = threading.RLock()
_BRIDGE_STATE: dict[str, Any] = {
    "active": False,
    "generation": 0,
    "ops_mod": None,
    "orig_priority_obj": None,
    "orig_priority_items": None,
    "orig_priority_is_list": False,
    "patched_priority": False,
    "mm_mod": None,
    "orig_unload_fn": None,
    "patched_unload": False,
    "prev_sdpa_config": None,
    "enabled_sdpa_here": False,
    "enabled_conv_t1_here": False,
}


def _resolve_submodule(pkg_name: str, sub_name: str) -> Any | None:
    full = f"{pkg_name}.{sub_name}"
    mod = sys.modules.get(full)
    if mod is not None:
        return mod
    pkg = sys.modules.get(pkg_name)
    if pkg is not None and hasattr(pkg, sub_name):
        sub = getattr(pkg, sub_name)
        if sub is not None:
            return sub
    try:
        return importlib.import_module(full)
    except Exception:
        return None


def _vram_stats_mib() -> tuple[float, float]:
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        alloc = float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0)
        resv = float(torch.cuda.memory_reserved()) / (1024.0 * 1024.0)
        return alloc, resv
    return 0.0, 0.0


def _call_soft_empty_cache(mm_mod: Any) -> bool:
    fn = getattr(mm_mod, "soft_empty_cache", None)
    if not callable(fn):
        return False
    try:
        sig = inspect.signature(fn)
        if len(sig.parameters) >= 1:
            fn(True)
        else:
            fn()
    except (TypeError, ValueError):
        try:
            fn(True)
        except TypeError:
            fn()
    return True


def evict_zombie_vram(aggressive: bool = True) -> dict[str, Any]:
    """Evict cached/zombie stage models and release unused ROCm allocator blocks.

    When `comfy.model_management` is loaded:
      - calls `unload_all_models()` if `aggressive=True`,
      - calls `soft_empty_cache(True)`.
    Always runs `gc.collect()` and (when CUDA/HIP is already initialized)
    `torch.cuda.empty_cache()`, without initializing CUDA on CPU-only callers.
    """
    before_alloc, before_resv = _vram_stats_mib()
    mm_mod = _resolve_submodule("comfy", "model_management")
    unloaded_models = False
    soft_empty_called = False

    if mm_mod is not None:
        if aggressive:
            unload_fn = getattr(mm_mod, "unload_all_models", None)
            if callable(unload_fn):
                unload_fn()
                unloaded_models = True
        soft_empty_called = _call_soft_empty_cache(mm_mod)

    gc_collected = int(gc.collect())
    cuda_emptied = False
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()
        cuda_emptied = True

    after_alloc, after_resv = _vram_stats_mib()
    return {
        "aggressive": bool(aggressive),
        "comfy_model_management_found": mm_mod is not None,
        "unloaded_models": unloaded_models,
        "soft_empty_cache_called": soft_empty_called,
        "gc_collected": gc_collected,
        "cuda_empty_cache_called": cuda_emptied,
        "before_allocated_mib": before_alloc,
        "after_allocated_mib": after_alloc,
        "freed_allocated_mib": before_alloc - after_alloc,
        "before_reserved_mib": before_resv,
        "after_reserved_mib": after_resv,
        "freed_reserved_mib": before_resv - after_resv,
    }


class ComfyBridgeHandle:
    """Reversible handle returned by `install_comfy_bridge(...)`."""

    def __init__(self, generation: int) -> None:
        self._active = True
        self._generation = generation

    @property
    def active(self) -> bool:
        with _BRIDGE_LOCK:
            return (
                self._active
                and bool(_BRIDGE_STATE["active"])
                and _BRIDGE_STATE["generation"] == self._generation
            )

    def remove(self) -> None:
        with _BRIDGE_LOCK:
            if not self._active:
                return
            self._active = False
            if _BRIDGE_STATE["active"] and _BRIDGE_STATE["generation"] == self._generation:
                remove_comfy_bridge()

    def __enter__(self) -> "ComfyBridgeHandle":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


def install_comfy_bridge(
    *,
    enable_sdpa: bool = True,
    sdpa_allow_bf16_fp32: bool = False,
    sdpa_approx: ApproxMode = "none",
    conv_t1_3d: bool = False,
    patch_backend_priority: bool = True,
    evict_on_unload: bool = False,
    miopen_guards: str = "ignore",
) -> ComfyBridgeHandle:
    """Install reversible ComfyUI dispatch & VRAM lifecycle hooks.

    Fixes the silent 0%-hit issue where `comfy.ops.SDPA_BACKEND_PRIORITY` omits
    `SDPBackend.OVERRIDEABLE` inside `with sdpa_kernel(SDPA_BACKEND_PRIORITY, set_priority=True):`.
    """
    check_miopen_guards(mode=miopen_guards)
    with _BRIDGE_LOCK:
        if _BRIDGE_STATE["active"]:
            remove_comfy_bridge()

        prev_sdpa = sdpa.sdpa_override_status()
        _BRIDGE_STATE["prev_sdpa_config"] = {
            "enabled": bool(prev_sdpa["enabled"]),
            "approx": prev_sdpa["approx"],
            "allow_bf16_fp32": bool(prev_sdpa["allow_bf16_fp32"]),
        }

        try:
            if enable_sdpa:
                sdpa.install_sdpa_override(
                    approx=sdpa_approx,
                    allow_bf16_fp32=sdpa_allow_bf16_fp32,
                )
                _BRIDGE_STATE["enabled_sdpa_here"] = True
            else:
                _BRIDGE_STATE["enabled_sdpa_here"] = False

            if conv_t1_3d:
                conv.enable_unit_temporal_conv2d()
                _BRIDGE_STATE["enabled_conv_t1_here"] = True
            else:
                _BRIDGE_STATE["enabled_conv_t1_here"] = False

            if patch_backend_priority:
                ops_mod = _resolve_submodule("comfy", "ops")
                if ops_mod is not None and hasattr(ops_mod, "SDPA_BACKEND_PRIORITY"):
                    orig_prio = getattr(ops_mod, "SDPA_BACKEND_PRIORITY")
                    if isinstance(orig_prio, (list, tuple)):
                        orig_items = list(orig_prio)
                        new_items = [
                            SDPBackend.OVERRIDEABLE,
                            *(b for b in orig_items if b != SDPBackend.OVERRIDEABLE),
                        ]
                        _BRIDGE_STATE["ops_mod"] = ops_mod
                        _BRIDGE_STATE["orig_priority_obj"] = orig_prio
                        _BRIDGE_STATE["orig_priority_items"] = orig_items
                        _BRIDGE_STATE["orig_priority_is_list"] = isinstance(orig_prio, list)
                        if isinstance(orig_prio, list):
                            orig_prio[:] = new_items
                            setattr(ops_mod, "SDPA_BACKEND_PRIORITY", orig_prio)
                        else:
                            setattr(ops_mod, "SDPA_BACKEND_PRIORITY", tuple(new_items))
                        _BRIDGE_STATE["patched_priority"] = True

            if evict_on_unload:
                mm_mod = _resolve_submodule("comfy", "model_management")
                orig_unload = getattr(mm_mod, "unload_all_models", None) if mm_mod is not None else None
                if mm_mod is not None and callable(orig_unload):
                    @functools.wraps(orig_unload)
                    def _wrapped_unload(*args: Any, **kwargs: Any) -> Any:
                        out = orig_unload(*args, **kwargs)
                        _call_soft_empty_cache(mm_mod)
                        gc.collect()
                        if torch.cuda.is_available() and torch.cuda.is_initialized():
                            torch.cuda.empty_cache()
                        return out

                    _BRIDGE_STATE["mm_mod"] = mm_mod
                    _BRIDGE_STATE["orig_unload_fn"] = orig_unload
                    setattr(mm_mod, "unload_all_models", _wrapped_unload)
                    _BRIDGE_STATE["patched_unload"] = True
        except Exception:
            remove_comfy_bridge()
            raise

        gen = int(_BRIDGE_STATE["generation"]) + 1
        _BRIDGE_STATE["generation"] = gen
        _BRIDGE_STATE["active"] = True
        return ComfyBridgeHandle(gen)


def remove_comfy_bridge() -> None:
    """Uninstall ComfyUI bridge hooks and restore original module state bit-for-bit."""
    with _BRIDGE_LOCK:
        if _BRIDGE_STATE["patched_unload"]:
            mm_mod = _BRIDGE_STATE["mm_mod"]
            orig_unload = _BRIDGE_STATE["orig_unload_fn"]
            if mm_mod is not None and orig_unload is not None:
                setattr(mm_mod, "unload_all_models", orig_unload)

        if _BRIDGE_STATE["patched_priority"]:
            ops_mod = _BRIDGE_STATE["ops_mod"]
            orig_obj = _BRIDGE_STATE["orig_priority_obj"]
            orig_items = _BRIDGE_STATE["orig_priority_items"]
            if ops_mod is not None and orig_obj is not None and orig_items is not None:
                if _BRIDGE_STATE["orig_priority_is_list"] and isinstance(orig_obj, list):
                    orig_obj[:] = orig_items
                setattr(ops_mod, "SDPA_BACKEND_PRIORITY", orig_obj)

        if _BRIDGE_STATE["enabled_conv_t1_here"]:
            conv.disable_unit_temporal_conv2d()

        if _BRIDGE_STATE["enabled_sdpa_here"]:
            prev = _BRIDGE_STATE["prev_sdpa_config"]
            if prev is not None and prev.get("enabled"):
                sdpa.install_sdpa_override(
                    approx=prev["approx"],
                    allow_bf16_fp32=prev["allow_bf16_fp32"],
                )
            else:
                sdpa.remove_sdpa_override()

        _BRIDGE_STATE.update(
            {
                "active": False,
                "ops_mod": None,
                "orig_priority_obj": None,
                "orig_priority_items": None,
                "orig_priority_is_list": False,
                "patched_priority": False,
                "mm_mod": None,
                "orig_unload_fn": None,
                "patched_unload": False,
                "prev_sdpa_config": None,
                "enabled_sdpa_here": False,
                "enabled_conv_t1_here": False,
            }
        )


@contextmanager
def comfy_bridge(**kwargs: Any) -> Iterator[ComfyBridgeHandle]:
    """Scoped context manager around `install_comfy_bridge(...)`."""
    handle = install_comfy_bridge(**kwargs)
    try:
        yield handle
    finally:
        handle.remove()


def comfy_bridge_status() -> dict[str, Any]:
    """Inspect active ComfyUI bridge state without mutating modules."""
    with _BRIDGE_LOCK:
        ops_mod = sys.modules.get("comfy.ops")
        prio = getattr(ops_mod, "SDPA_BACKEND_PRIORITY", None) if ops_mod is not None else None
        prio_names = [getattr(b, "name", str(b)) for b in prio] if isinstance(prio, (list, tuple)) else None
        return {
            "active": bool(_BRIDGE_STATE["active"]),
            "patched_backend_priority": bool(_BRIDGE_STATE["patched_priority"]),
            "patched_unload_hook": bool(_BRIDGE_STATE["patched_unload"]),
            "current_backend_priority": prio_names,
            "sdpa_override": sdpa.sdpa_override_status(),
        }
