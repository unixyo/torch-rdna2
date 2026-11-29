# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Reversible opt-in packed-GGUF Linear bridge with explicit additive LoRA support.

The integration uses tensor metadata and public module calls. It imports no
external implementation source, and unsupported patch contracts use the original
module. LoRA factors are applied to the original activation, not its Q8 copy.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import functools
import math
import sys

import torch
import torch.nn.functional as F

_SUPPORTED = {"Q4_0", "Q4_K", "Q5_K", "Q8_0"}


class UnsupportedGGUFContract(ValueError):
    pass


def _quant_name(value):
    name = getattr(value, "name", None)
    if name is not None:
        return name
    return {2: "Q4_0", 12: "Q4_K", 13: "Q5_K", 8: "Q8_0",
            0: "F32", 1: "F16"}.get(value)


def _lora_terms(weight, shape):
    """Accept only the observed additive public LoRAAdapter contract."""
    groups = getattr(weight, "patches", ())
    if groups is None:
        groups = ()
    if not isinstance(groups, (tuple, list)):
        raise UnsupportedGGUFContract("unknown_patch_container")
    result = []
    n, k = shape
    for group in groups:
        if not isinstance(group, (tuple, list)) or len(group) != 2:
            raise UnsupportedGGUFContract("unknown_patch_group")
        patches, key = group
        if not isinstance(key, str) or not isinstance(patches, (tuple, list)):
            raise UnsupportedGGUFContract("unknown_patch_group_fields")
        for item in patches:
            if not isinstance(item, (tuple, list)) or len(item) != 5:
                raise UnsupportedGGUFContract("unknown_patch_record")
            strength, adapter, model_strength, offset, fn = item
            if model_strength != 1.0 or offset is not None or fn is not None:
                raise UnsupportedGGUFContract("nonadditive_or_sliced_patch")
            if (type(adapter).__name__ != "LoRAAdapter" or
                    type(adapter).__module__ != "comfy.weight_adapter.lora"):
                raise UnsupportedGGUFContract("unknown_weight_adapter")
            values = getattr(adapter, "weights", None)
            if not isinstance(values, (tuple, list)) or len(values) != 6:
                raise UnsupportedGGUFContract("unknown_lora_weights")
            up, down, alpha, mid, dora, reshape = values
            if mid is not None or dora is not None or reshape is not None:
                raise UnsupportedGGUFContract("nonlinear_or_reshaped_lora")
            if (not isinstance(up, torch.Tensor) or not isinstance(down, torch.Tensor)
                    or up.ndim != 2 or down.ndim != 2 or up.shape[0] != n
                    or down.shape[1] != k or up.shape[1] != down.shape[0]
                    or down.shape[0] <= 0):
                raise UnsupportedGGUFContract("lora_factor_shape")
            if up.dtype not in (torch.float16, torch.bfloat16, torch.float32) or down.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                raise UnsupportedGGUFContract("lora_factor_dtype")
            if not isinstance(strength, (int, float)) or isinstance(strength, bool):
                raise UnsupportedGGUFContract("lora_strength_type")
            if alpha is not None and (not isinstance(alpha, (int, float)) or isinstance(alpha, bool)):
                raise UnsupportedGGUFContract("lora_alpha_type")
            gain = float(strength) * (1.0 if alpha is None else float(alpha) / down.shape[0])
            if not math.isfinite(gain):
                raise UnsupportedGGUFContract("nonfinite_lora_gain")
            result.append((up, down, gain))
    return result


def _add_lora_(result, input, terms):
    """Accumulate low-rank corrections in-place with only M-by-rank scratch."""
    if not terms:
        return result
    x = input.float().reshape(-1, input.shape[-1])
    target = result.reshape(-1, result.shape[-1])
    with torch.autocast(device_type=input.device.type, enabled=False):
        for up, down, gain in terms:
            if gain == 0:
                continue
            d = down.to(device=input.device, dtype=torch.float32)
            u = up.to(device=input.device, dtype=torch.float32)
            hidden = F.linear(x, d)
            target.addmm_(hidden, u.T, beta=1.0, alpha=gain)
    return result


def _discover_linear_classes():
    classes = []
    for name, module in tuple(sys.modules.items()):
        if module is None or not name.endswith(".ops"):
            continue
        group = vars(module).get("GGMLOps")
        cls = getattr(group, "Linear", None)
        if isinstance(cls, type) and cls not in classes:
            classes.append(cls)
    return classes


class ComfyGGUFHandle:
    def __init__(self, classes, *, min_out_features=256, min_rows=256, predicate=None):
        self.active = True
        self.enabled = True
        self.min_out_features = int(min_out_features)
        self.min_rows = int(min_rows)
        self.predicate = predicate
        self.stats = Counter()
        self.shapes = Counter()
        self._originals = []
        for cls in classes:
            original = getattr(cls, "forward_comfy_cast_weights", None)
            if not callable(original) or getattr(original, "_rdna2_gguf_wrapper", False):
                continue
            had_own = "forward_comfy_cast_weights" in cls.__dict__
            own_descriptor = cls.__dict__.get("forward_comfy_cast_weights")
            handle = self

            @functools.wraps(original)
            def wrapped(module, input, *args, __original=original, **kwargs):
                if not handle.active or not handle.enabled or (handle.predicate is not None and not handle.predicate()):
                    return __original(module, input, *args, **kwargs)
                try:
                    return handle._forward(module, input, args, kwargs)
                except UnsupportedGGUFContract as exc:
                    handle.stats["fallback"] += 1
                    handle.stats["fallback:" + str(exc)] += 1
                    return __original(module, input, *args, **kwargs)
                except (RuntimeError, ValueError) as exc:
                    if isinstance(exc, getattr(torch, "OutOfMemoryError", ())):
                        raise
                    handle.stats["fallback"] += 1
                    handle.stats["fallback:runtime_error"] += 1
                    return __original(module, input, *args, **kwargs)

            wrapped._rdna2_gguf_wrapper = True
            self._originals.append((cls, wrapped, had_own, own_descriptor))
            setattr(cls, "forward_comfy_cast_weights", wrapped)
        if not self._originals:
            raise RuntimeError("No loaded GGUF Linear public method found")

    def _forward(self, module, input, args, kwargs):
        if args or kwargs:
            raise UnsupportedGGUFContract("extra_forward_arguments")
        if (not isinstance(input, torch.Tensor) or input.device.type != "cuda"
                or input.ndim < 2 or input.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                or torch.is_grad_enabled() or input.requires_grad):
            raise UnsupportedGGUFContract("input_contract")
        from .runtime import is_rdna2_device
        if not is_rdna2_device(input.device.index or 0):
            raise UnsupportedGGUFContract("non_rdna2_device")
        if getattr(module, "weight_function", None) or getattr(module, "bias_function", None):
            raise UnsupportedGGUFContract("custom_weight_or_bias_function")
        weight = getattr(module, "weight", None)
        if not isinstance(weight, torch.Tensor):
            raise UnsupportedGGUFContract("missing_weight")
        kind = _quant_name(getattr(weight, "tensor_type", None))
        shape = getattr(weight, "tensor_shape", None)
        if kind not in _SUPPORTED or not isinstance(shape, (tuple, list, torch.Size)) or len(shape) != 2:
            raise UnsupportedGGUFContract("unsupported_quantization")
        n, k = (int(v) for v in shape)
        if n < self.min_out_features:
            raise UnsupportedGGUFContract("tiny_output")
        if input.numel() // max(k, 1) < self.min_rows:
            raise UnsupportedGGUFContract("tiny_activation_rows")
        if k != input.shape[-1] or n <= 0 or k <= 0:
            raise UnsupportedGGUFContract("weight_shape")
        if k % (256 if kind in ("Q4_K", "Q5_K") else 32):
            raise UnsupportedGGUFContract("quant_block_alignment")
        terms = _lora_terms(weight, (n, k))
        patch_dtype = getattr(module, "patch_dtype", None)
        if terms and patch_dtype not in (None, torch.float32):
            raise UnsupportedGGUFContract("non_fp32_patch_precision")
        bias = getattr(module, "bias", None)
        if bias is not None:
            if (not isinstance(bias, torch.Tensor) or tuple(bias.shape) != (n,)
                    or bias.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                    or getattr(bias, "patches", ())
                    or _quant_name(getattr(bias, "tensor_type", None)) not in (None, "F32", "F16")):
                raise UnsupportedGGUFContract("bias_contract")
            bias = bias.as_subclass(torch.Tensor).to(device=input.device, dtype=torch.float32)
        raw = weight.as_subclass(torch.Tensor)
        if raw.dtype != torch.uint8:
            raise UnsupportedGGUFContract("packed_storage_dtype")
        # Transfer only compressed bytes. The local reference owns their lifetime
        # through all launches; the original parameter and offload state are intact.
        raw = raw.to(device=input.device, non_blocking=True).contiguous()
        from .gguf import gguf_linear
        with torch.autocast(device_type="cuda", enabled=False):
            result = gguf_linear(input, raw, kind, (n, k), bias=None, out_dtype=torch.float32)
            _add_lora_(result, input, terms)
            if bias is not None:
                result.add_(bias)
            result = result.to(input.dtype)
        self.stats["fused"] += 1
        self.stats["lora_fused" if terms else "unpatched_fused"] += 1
        self.stats["lora_terms"] += len(terms)
        self.shapes[(kind, input.numel() // k, n, k)] += 1
        return result

    def status(self):
        return {"active": self.active, "enabled": self.enabled,
                "stats": dict(self.stats), "min_rows": self.min_rows,
                "min_out_features": self.min_out_features,
                "shapes": [{"quant_type": key[0], "M": key[1], "N": key[2], "K": key[3], "calls": value}
                           for key, value in sorted(self.shapes.items())],
                "weight_precision": "exact stored GGUF affine values with Q8_1 activations",
                "lora_precision": "FP32 additive low-rank factors on original activations",
                "lora_scratch": "M-by-rank intermediate; in-place addmm into the base output, no dense delta weight/output",
                "native_dequant_rounding": "The opt-in fused base does not reproduce eager BF16 dequant intermediate rounding."}

    def reset_stats(self):
        self.stats.clear()
        self.shapes.clear()

    def remove(self):
        if not self.active:
            return
        self.active = False
        for cls, wrapped, had_own, own_descriptor in reversed(self._originals):
            if cls.__dict__.get("forward_comfy_cast_weights") is wrapped:
                if had_own:
                    setattr(cls, "forward_comfy_cast_weights", own_descriptor)
                else:
                    delattr(cls, "forward_comfy_cast_weights")
        self._originals.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.remove()


def install_comfy_gguf_bridge(*, linear_classes=None, min_out_features=256, min_rows=256, predicate=None):
    """Install after the GGUF runtime is loaded; every unsupported contract falls back."""
    classes = _discover_linear_classes() if linear_classes is None else list(linear_classes)
    return ComfyGGUFHandle(classes, min_out_features=min_out_features, min_rows=min_rows, predicate=predicate)


@contextmanager
def comfy_gguf_bridge(**kwargs):
    handle = install_comfy_gguf_bridge(**kwargs)
    try:
        yield handle
    finally:
        handle.remove()
