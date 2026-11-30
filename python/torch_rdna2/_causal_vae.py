# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Reversible instance-scoped Wan VAE integration; no import-time hooks.

Only convolution and layout plumbing are replaced. Wan's RMS_norm, activation,
attention, and FP16-rounded residual additions retain their original semantics.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import functools
import inspect
import os
import sys
import threading
import types

import torch
import torch.nn.functional as F

from .runtime import is_rdna2_device

_SCOPE = ContextVar("torch_rdna2_causal_vae_scope", default=None)
_LOCK = threading.RLock()
_FUNCTION_REFS = 0
_FUNCTION_ORIG = {}
_FUNCTION_WRAPPERS = {}
_PATCH_CHAINS = {}
_MISSING = object()


def _comfy_run_every_op():
    ops = sys.modules.get("comfy.ops")
    if ops is not None:
        fn = getattr(ops, "run_every_op", None)
        if callable(fn):
            fn()


def _is_footprint_exceeded(exc):
    return isinstance(exc, RuntimeError) and "code -3" in str(exc)


def _is_comfy_causal_conv3d(module):
    if not isinstance(module, torch.nn.Conv3d):
        return False
    pad = getattr(module, "_padding", None)
    if not isinstance(pad, int) or isinstance(pad, bool) or pad < 0:
        return False
    if (type(module).__name__ == "CausalConv3d"
            or type(module).__module__.endswith(("wan.vae", "wan.vae2_2"))):
        return True
    try:
        return "cache_x" in inspect.signature(module.forward).parameters
    except (TypeError, ValueError):
        return False


def _version(tensor):
    try:
        return tensor._version
    except RuntimeError:  # Inference tensors have no version counter.
        return None


def _supported(input, weight, rank, dilation=1, groups=1, bias=None):
    from .conv import _conv_tuple
    if (not isinstance(input, torch.Tensor) or not isinstance(weight, torch.Tensor)
            or input.ndim != rank or weight.ndim != rank
            or not input.is_cuda or input.dtype != torch.float16
            or weight.dtype != torch.float16 or input.device != weight.device
            or groups != 1
            or not is_rdna2_device(input.device)):
        return False
    if torch.is_grad_enabled() and (input.requires_grad or weight.requires_grad):
        return False
    if bias is not None:
        if (not isinstance(bias, torch.Tensor) or bias.dtype != torch.float16
                or bias.ndim != 1 or bias.shape != (weight.shape[0],)
                or (torch.is_grad_enabled() and bias.requires_grad)):
            return False
    try:
        return _conv_tuple(dilation, rank - 2, "dilation", positive=True) == (1,) * (rank - 2)
    except ValueError:
        return False


def _module_supported(module, x):
    if (getattr(module, "padding_mode", "zeros") != "zeros"
            or isinstance(getattr(module, "padding", 0), str)
            or getattr(module, "weight_function", ())
            or getattr(module, "bias_function", ())):
        return False
    return _supported(x, module.weight, module.weight.ndim, module.dilation,
                      module.groups, bias=getattr(module, "bias", None))


def _functional_conv(rank, original, input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    handle = _SCOPE.get()
    if handle is None or not handle.active:
        return original(input, weight, bias, stride, padding, dilation, groups)
    if isinstance(padding, str) or not _supported(input, weight, rank, dilation, groups, bias=bias):
        handle.stats["unsupported_calls"] += 1
        return original(input, weight, bias, stride, padding, dilation, groups)
    _comfy_run_every_op()
    try:
        out = handle._conv_dispatch(input, weight, bias, stride, padding)
    except RuntimeError as exc:
        if _is_footprint_exceeded(exc):
            handle.stats["unsupported_calls"] += 1
            return original(input, weight, bias, stride, padding, dilation, groups)
        raise
    handle.stats[f"conv{rank - 2}d_calls"] += 1
    handle.record_layout(input)
    return out


def _functional_wrapper(rank, original):
    # A call may already be executing in another thread when the final scope
    # removes the global wrappers. Its original must outlive the registry, and
    # must remain the callable captured at this installation (including custom
    # wrappers), even if a later scope installs a different original.
    @functools.wraps(original)
    def wrapped(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        return _functional_conv(rank, original, input, weight, bias, stride, padding, dilation, groups)
    return wrapped


def _install_functions():
    global _FUNCTION_REFS
    with _LOCK:
        if _FUNCTION_REFS == 0:
            _FUNCTION_ORIG.update({4: F.conv2d, 5: F.conv3d})
            _FUNCTION_WRAPPERS.update({rank: _functional_wrapper(rank, original)
                                       for rank, original in _FUNCTION_ORIG.items()})
            F.conv2d, F.conv3d = _FUNCTION_WRAPPERS[4], _FUNCTION_WRAPPERS[5]
        _FUNCTION_REFS += 1


def _remove_functions():
    global _FUNCTION_REFS
    with _LOCK:
        _FUNCTION_REFS -= 1
        if _FUNCTION_REFS == 0:
            if F.conv2d is _FUNCTION_WRAPPERS[4]:
                F.conv2d = _FUNCTION_ORIG[4]
            if F.conv3d is _FUNCTION_WRAPPERS[5]:
                orig = _FUNCTION_ORIG[5]
                while getattr(orig, "_rdna2_state", None) is not None and not orig._rdna2_state["active"]:
                    orig = orig._rdna2_orig
                F.conv3d = orig
            _FUNCTION_WRAPPERS.clear()
            _FUNCTION_ORIG.clear()


def _global_module_hooks_present():
    hooks = torch.nn.modules.module
    return any(getattr(hooks, name, {}) for name in
               ("_global_forward_hooks", "_global_forward_pre_hooks",
                "_global_backward_hooks", "_global_backward_pre_hooks"))


def _local_call_interceptors(module):
    return (any(getattr(module, name, {}) for name in
                ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks"))
            or getattr(module, "_compiled_call_impl", None) is not None)


def _frames_to_2d(x):
    n, c, t, h, w = x.shape
    # For NDHWC this is a storage-sharing NHWC view, including B > 1.
    return x.permute(0, 2, 3, 4, 1).reshape(n * t, h, w, c).permute(0, 3, 1, 2)


def _frames_from_2d(x, n, t):
    _, c, h, w = x.shape
    return x.permute(0, 2, 3, 1).reshape(n, t, h, w, c).permute(0, 4, 1, 2, 3)


def _temporal_shuffle(x, original_channels):
    n, _, t, h, w = x.shape
    return (x.permute(0, 2, 3, 4, 1)
            .reshape(n, t, h, w, 2, original_channels)
            .permute(0, 1, 4, 2, 3, 5)
            .reshape(n, t * 2, h, w, original_channels)
            .permute(0, 4, 1, 2, 3))



def _dupup_t1_kind(shortcut, x):
    """Recognize the exact Wan2.2 channel-to-spatial duplication for T=1."""
    if (shortcut is None or type(shortcut).__name__ != "DupUp3D"
            or not type(shortcut).__module__.endswith("wan.vae2_2")
            or not isinstance(x, torch.Tensor) or x.ndim != 5 or x.shape[2] != 1
            or shortcut.factor_s != 2 or shortcut.factor_t not in (1, 2)
            or shortcut.in_channels != x.shape[1] or shortcut.out_channels <= 0
            or shortcut.factor != shortcut.factor_t * 4
            or shortcut.repeats * shortcut.in_channels != shortcut.out_channels * shortcut.factor):
        return None
    if shortcut.in_channels == shortcut.out_channels:
        return "same"
    if shortcut.in_channels == 2 * shortcut.out_channels:
        return "odd" if shortcut.factor_t == 2 else "row"
    return None


def _dupup_t1_add_(x, out, kind):
    """Add the T1 shortcut through views, retaining the original Half add_ step.

    For output (c,dy,dx), the repeated-channel source index is
      floor(((c*factor_t + factor_t-1)*4 + dy*2 + dx) / repeats).
    The supported three cases reduce to c, 2*c+1, and 2*c+dy.
    No repeated channels, shuffled tensor, or full shortcut is materialized.
    """
    n, ci, t, h, w = x.shape
    co = ci if kind == "same" else ci // 2
    if (kind not in ("same", "odd", "row") or t != 1 or ci % (1 if kind == "same" else 2)
            or out.shape != (n, co, 1, h * 2, w * 2)
            or out.dtype != x.dtype or out.device != x.device):
        raise ValueError("unexpected Wan2.2 T1 shortcut geometry")
    target = out.unflatten(-2, (h, 2)).unflatten(-1, (w, 2))
    if kind == "row":
        source = x.unflatten(1, (co, 2)).permute(0, 1, 3, 4, 2, 5).unsqueeze(-1)
    else:
        source = (x if kind == "same" else x[:, 1::2]).unsqueeze(-2).unsqueeze(-1)
    target.add_(source)
    return out


class CausalVAEHandle:
    """A reversible patch and its counters, returned by patch_wan_vae.

    model=None scopes F.conv2d/F.conv3d to this ContextVar only; other threads
    see their originals. Passing a model changes only that model's methods,
    and is the preferred decode path. No parameters or on-disk source change.
    """

    def __init__(self, model=None, *, cache_weights=None):
        self.model = model
        self.fused_norm = os.environ.get("TORCH_RDNA2_VAE_FUSED_NORM", "1") == "1"
        self.packed_weight = os.environ.get("TORCH_RDNA2_VAE_PACKED_WEIGHT", "1") == "1"
        self.cache_weights = (
            os.environ.get("TORCH_RDNA2_VAE_WEIGHT_CACHE", "1") == "1"
            if cache_weights is None else bool(cache_weights)
        )
        self.dupup_t1 = os.environ.get("TORCH_RDNA2_VAE_DUPUP_T1", "1") == "1"
        self.implicit_upsample = os.environ.get("TORCH_RDNA2_VAE_IMPLICIT_UPSAMPLE", "1") == "1"
        self.fused_residual = os.environ.get("TORCH_RDNA2_VAE_FUSED_RESIDUAL", "1") == "1"
        self.tile_core = int(os.environ.get("TORCH_RDNA2_VAE_TILE_CORE", "40") or "0")
        if self.tile_core < 0:
            raise ValueError("TORCH_RDNA2_VAE_TILE_CORE must be nonnegative")
        self.active = False
        self.stats = {
            "conv3d_calls": 0, "conv2d_calls": 0, "causal_calls": 0,
            "t1_slice_calls": 0, "cache_frames_read": 0,
            "causal_cat_bytes_avoided": 0, "layout_copies": 0,
            "layout_copy_bytes": 0, "weight_packs": 0, "weight_pack_bytes": 0,
            "resample_calls": 0, "single_image_cache_elisions": 0, "unsupported_calls": 0,
            "conv_workspace_bytes": 0, "fused_norm_calls": 0, "fused_norm_silu_calls": 0,
            "ck8_calls": 0, "ck8_weight_packs": 0, "ck8_weight_pack_bytes": 0,
            "ck8_t1_shared_views": 0,
            "dupup_t1_calls": 0, "dupup_intermediate_bytes_avoided": 0,
            "implicit_upsample_calls": 0, "implicit_upsample_bytes_avoided": 0,
            "fused_residual_dense_calls": 0, "fused_residual_dupup_calls": 0,
        }
        self._patches = []
        self._weights = {}
        self._token = None
        self._scope_parent = None

    def invalidate_weights(self, weight=None):
        """Release cached packed filters (e.g. after raw weight.data.copy_() or offload)."""
        if weight is None:
            self._weights.clear()
            return
        wid = id(weight)
        for key in [k for k in self._weights if k[0] == wid]:
            del self._weights[key]

    @staticmethod
    def _record_pack_stream(packed):
        if packed.device.type == "cuda":
            packed.record_stream(torch.cuda.current_stream(packed.device))

    def record_layout(self, x):
        if (x.stride(1) != 1 and x.shape[1] != 1) or any(s <= 0 for s in x.stride()):
            self.stats["layout_copies"] += 1
            self.stats["layout_copy_bytes"] += x.numel() * x.element_size()

    def packed(self, weight, last_temporal=False):
        fmt = torch.channels_last_3d if weight.ndim == 5 else torch.channels_last
        if not self.cache_weights:
            view = weight[:, :, -1:] if last_temporal else weight
            packed = view.contiguous(memory_format=fmt)
            if packed.data_ptr() != view.data_ptr():
                self.stats["weight_packs"] += 1
                self.stats["weight_pack_bytes"] += packed.numel() * packed.element_size()
            self._record_pack_stream(packed)
            return packed
        key = (id(weight), last_temporal)
        version = (_version(weight), weight.data_ptr(), weight.device, weight.dtype,
                   tuple(weight.shape), tuple(weight.stride()))
        old = self._weights.get(key)
        if version[0] is not None and old is not None and old[0] is weight and old[1] == version:
            self._record_pack_stream(old[2])
            return old[2]
        view = weight[:, :, -1:] if last_temporal else weight
        packed = view.contiguous(memory_format=fmt)
        self._weights[key] = (weight, version, packed)
        if packed.data_ptr() != view.data_ptr():
            self.stats["weight_packs"] += 1
            self.stats["weight_pack_bytes"] += packed.numel() * packed.element_size()
        self._record_pack_stream(packed)
        return packed


    def _use_ck8(self, weight):
        return self.packed_weight and weight.shape[1] % 8 == 0 and weight.shape[0] > 16

    def packed_ck8(self, weight, last_temporal=False):
        """One-copy [KT,KH,KW,CI/8,CO,8] pack from the original filter storage."""
        if weight.ndim not in (4, 5) or weight.shape[1] % 8:
            raise ValueError("CK8 packing requires a rank-4/5 filter with CI divisible by 8")
        logical = weight if weight.ndim == 5 else weight.unsqueeze(2)
        last_temporal = bool(last_temporal and logical.shape[2] > 1)
        if not self.cache_weights:
            view = logical[:, :, -1:] if last_temporal else logical
            packed = (view.unflatten(1, (view.shape[1] // 8, 8))
                          .permute(3, 4, 5, 1, 0, 2).contiguous())
            if packed.data_ptr() != view.data_ptr():
                size = packed.numel() * packed.element_size()
                self.stats["weight_packs"] += 1
                self.stats["weight_pack_bytes"] += size
                self.stats["ck8_weight_packs"] += 1
                self.stats["ck8_weight_pack_bytes"] += size
            self._record_pack_stream(packed)
            return packed
        key = (id(weight), "ck8", last_temporal)
        version = (_version(weight), weight.data_ptr(), weight.device, weight.dtype,
                   tuple(weight.shape), tuple(weight.stride()))

        def current(entry):
            return (version[0] is not None and entry is not None
                    and entry[0] is weight and entry[1] == version)

        old = self._weights.get(key)
        if current(old):
            self._record_pack_stream(old[2])
            return old[2]
        if last_temporal:
            full = self._weights.get((id(weight), "ck8", False))
            if current(full):
                packed = full[2][-1:]
                self._weights[key] = (weight, version, packed)
                self.stats["ck8_t1_shared_views"] += 1
                self._record_pack_stream(packed)
                return packed
        view = logical[:, :, -1:] if last_temporal else logical
        packed = (view.unflatten(1, (view.shape[1] // 8, 8))
                      .permute(3, 4, 5, 1, 0, 2).contiguous())
        self._weights[key] = (weight, version, packed)
        if packed.data_ptr() != view.data_ptr():
            size = packed.numel() * packed.element_size()
            self.stats["weight_packs"] += 1
            self.stats["weight_pack_bytes"] += size
            self.stats["ck8_weight_packs"] += 1
            self.stats["ck8_weight_pack_bytes"] += size
        if not last_temporal and logical.shape[2] > 1:
            last_key = (id(weight), "ck8", True)
            # A first-frame-only decode never builds the full temporal filter.
            # Once video needs it, release the separate T1 pack and share its
            # final temporal plane, but only for the identical tracked version.
            if current(self._weights.get(last_key)):
                self._weights[last_key] = (weight, version, packed[-1:])
                self.stats["ck8_t1_shared_views"] += 1
        self._record_pack_stream(packed)
        return packed

    def _conv_dispatch(self, x, weight, bias, stride, padding, *, upsample2x=False,
                       residual=None, residual_mode=0):
        from .conv import _conv_tuple, _direct_conv3d, fp16_conv2d, fp16_conv3d
        rank = weight.ndim
        ck8 = self._use_ck8(weight)
        if not ck8 and not upsample2x and residual is None and not residual_mode:
            fn = fp16_conv3d if rank == 5 else fp16_conv2d
            return fn(x, self.packed(weight), bias, stride=stride, padding=padding)
        s = _conv_tuple(stride, rank - 2, "stride", positive=True)
        p = _conv_tuple(padding, rank - 2, "padding", positive=False)
        x5 = x if rank == 5 else x.unsqueeze(2)
        packed = self.packed_ck8(weight) if ck8 else None
        metadata = weight if ck8 else self.packed(weight)
        w5 = metadata if rank == 5 else metadata.unsqueeze(2)
        if rank == 4:
            s, p = (1, *s), (0, *p)
        self.stats["ck8_calls"] += int(ck8)
        residual5 = residual.unsqueeze(2) if residual is not None and residual.ndim == 4 else residual
        out = _direct_conv3d(x5, w5, bias, residual5, None, s, p, 0,
                             packed_weight=packed, upsample2x=upsample2x,
                             residual_mode=residual_mode)
        return out if rank == 5 else out.squeeze(2)

    def _patch(self, module, implementation, name="forward", *, scoped=True):
        with _LOCK:
            prior = module.__dict__.get(name, _MISSING)
            original = getattr(module, name)
            owner = self

            @functools.wraps(original)
            def bound(slf, *args, **kwargs):
                if not owner.active or (scoped and _SCOPE.get() is not owner):
                    return original(*args, **kwargs)
                return implementation(slf, original, *args, **kwargs)

            replacement = types.MethodType(bound, module)
            setattr(module, name, replacement)
            node = [owner, prior, replacement]
            chain_key = (id(module), name)
            _PATCH_CHAINS.setdefault(chain_key, []).append(node)
            self._patches.append((module, name, chain_key, node))

    def _on_apply(self, module, original, fn):
        res = original(fn)
        self.invalidate_weights()
        return res

    def _on_load_state_dict(self, module, original, *args, **kwargs):
        try:
            return original(*args, **kwargs)
        finally:
            self.invalidate_weights()

    def _conv(self, module, original, x, *args, **kwargs):
        if not _module_supported(module, x) or args or kwargs:
            self.stats["unsupported_calls"] += 1
            return original(x, *args, **kwargs)
        _comfy_run_every_op()
        rank = module.weight.ndim
        try:
            out = self._conv_dispatch(x, module.weight, module.bias, module.stride, module.padding)
        except RuntimeError as exc:
            if _is_footprint_exceeded(exc):
                self.stats["unsupported_calls"] += 1
                return original(x, *args, **kwargs)
            raise
        self.stats[f"conv{rank - 2}d_calls"] += 1
        self.record_layout(x)
        return out

    def _causal(self, module, original, x, cache_x=None, cache_list=None, cache_idx=None,
                *extra_args, fused_residual=None, residual_mode=0, **extra_kwargs):
        from .conv import _direct_conv3d, causal_conv3d
        pad = getattr(module, "_padding", None)
        pad_ok = isinstance(pad, int) and not isinstance(pad, bool) and pad >= 0
        if extra_args or extra_kwargs or not pad_ok or not _module_supported(module, x):
            self.stats["unsupported_calls"] += 1
            result = original(x, cache_x, cache_list, cache_idx, *extra_args, **extra_kwargs) if (extra_args or extra_kwargs) else original(x, cache_x=cache_x, cache_list=cache_list, cache_idx=cache_idx)
            return result + fused_residual if residual_mode else result
        effective_cache = cache_list[cache_idx] if cache_list is not None else cache_x
        if pad == 0:
            effective_cache = None
        if effective_cache is not None:
            if (not isinstance(effective_cache, torch.Tensor) or effective_cache.ndim != 5
                    or effective_cache.device != x.device
                    or effective_cache.dtype != torch.float16
                    or (torch.is_grad_enabled() and effective_cache.requires_grad)):
                self.stats["unsupported_calls"] += 1
                result = original(x, cache_x=cache_x, cache_list=cache_list, cache_idx=cache_idx)
                return result + fused_residual if residual_mode else result
        _comfy_run_every_op()
        orig_cache_x = cache_x
        saved_list_entry = None
        if cache_list is not None:
            saved_list_entry = cache_list[cache_idx]
            cache_x = saved_list_entry
            cache_list[cache_idx] = None
        # Follow the upstream rule: kT=1 / temporal pad=0 ignores cache.
        if pad == 0:
            cache_x = None
        if cache_x is not None and cache_x.shape[2] == 0:
            cache_x = None
        t1 = cache_x is None and x.shape[2] == 1
        ck8 = self._use_ck8(module.weight)
        if ck8:
            weight = module.weight[:, :, -1:] if t1 else module.weight
            packed_weight = self.packed_ck8(module.weight, last_temporal=t1)
        else:
            weight = self.packed(module.weight, last_temporal=t1)
        try:
            if ck8 or residual_mode:
                cache_t = 0 if cache_x is None else cache_x.shape[2]
                pad_zero_t = 0 if t1 else max(0, pad - cache_t)
                out = _direct_conv3d(x, weight, module.bias, fused_residual, cache_x,
                                     module.stride, module.padding, pad_zero_t,
                                     packed_weight=packed_weight if ck8 else None,
                                     residual_mode=residual_mode)
            else:
                out = causal_conv3d(
                    x, weight, module.bias, cache_x=cache_x,
                    stride=module.stride, padding=module.padding,
                    causal_padding=0 if t1 else pad)
        except RuntimeError as exc:
            if _is_footprint_exceeded(exc):
                if cache_list is not None:
                    cache_list[cache_idx] = saved_list_entry
                self.stats["unsupported_calls"] += 1
                result = original(x, cache_x=orig_cache_x, cache_list=cache_list, cache_idx=cache_idx)
                return result + fused_residual if residual_mode else result
            raise
        self.stats["conv3d_calls"] += 1
        self.stats["causal_calls"] += 1
        self.stats["t1_slice_calls"] += int(t1 and module.weight.shape[2] > 1)
        self.stats["ck8_calls"] += int(ck8 and (ck8 or residual_mode))
        self.record_layout(x)
        if cache_x is not None:
            self.record_layout(cache_x)
            self.stats["cache_frames_read"] += cache_x.shape[2]
        if pad > 0 and not t1:
            prefix = max(pad, 0 if cache_x is None else cache_x.shape[2])
            self.stats["causal_cat_bytes_avoided"] += (
                x.shape[0] * x.shape[1] * (prefix + x.shape[2])
                * x.shape[3] * x.shape[4] * x.element_size())
        return out

    @staticmethod
    def _is_wan_norm(module):
        return (type(module).__name__ == "RMS_norm"
                and type(module).__module__.endswith(("wan.vae", "wan.vae2_2")))

    def _norm(self, module, x, silu=False):
        from ._loader import load_extension
        if (not self.fused_norm or not isinstance(x, torch.Tensor)
                or x.ndim not in (4, 5) or not x.is_cuda
                or x.dtype != torch.float16 or torch.is_grad_enabled()
                or not is_rdna2_device(x.device)
                or not getattr(module, "channel_first", False)
                or x.shape[1] not in (64, 96, 128, 144, 192, 256, 288, 384, 512, 576, 1152)
                or module.gamma.dtype != torch.float16 or module.gamma.device != x.device
                or (module.bias is not None and (
                    module.bias.dtype != torch.float16 or module.bias.device != x.device))):
            return None
        fmt = torch.channels_last_3d if x.ndim == 5 else torch.channels_last
        if not x.is_contiguous(memory_format=fmt):
            self.stats["layout_copies"] += 1
            self.stats["layout_copy_bytes"] += x.numel() * x.element_size()
            x = x.contiguous(memory_format=fmt)
        load_extension()
        self.stats["fused_norm_calls"] += 1
        self.stats["fused_norm_silu_calls"] += int(silu)
        return torch.ops.torch_rdna2.causal_vae_norm(
            x, module.gamma.reshape(-1).contiguous(),
            None if module.bias is None else module.bias.reshape(-1).contiguous(),
            float(module.scale), silu)

    def _norm_forward(self, module, original, x):
        out = self._norm(module, x)
        return original(x) if out is None else out

    def _norm_silu_pair(self, layers, index, x):
        if (index + 1 >= len(layers) or not self._is_wan_norm(layers[index])
                or not isinstance(layers[index + 1], torch.nn.SiLU)):
            return None
        # Fusing must not suppress externally registered hooks or compiled callables.
        if _global_module_hooks_present():
            return None
        for layer in layers[index:index + 2]:
            if _local_call_interceptors(layer):
                return None
        return self._norm(layers[index], x, silu=True)

    def _sequential(self, module, original, x):
        layers = list(module)
        index = 0
        while index < len(layers):
            out = self._norm_silu_pair(layers, index, x)
            if out is not None:
                x = out
                index += 2
            else:
                x = layers[index](x)
                index += 1
        return x


    def _fused_dense_residual(self, module, x):
        # Cached Wan streaming retains its original update/evaluation order.
        # This helper is only reached for cache-free inference blocks.
        if (not self.fused_residual or not isinstance(x, torch.Tensor) or x.ndim != 5
                or not x.is_cuda or x.dtype != torch.float16 or torch.is_grad_enabled()
                or type(module).__name__ != "ResidualBlock"
                or not type(module).__module__.endswith(("wan.vae", "wan.vae2_2"))
                or _global_module_hooks_present()
                or not isinstance(module.residual, torch.nn.Sequential)):
            return None
        layers = list(module.residual)
        if (len(layers) != 7 or not self._is_wan_norm(layers[0])
                or not isinstance(layers[1], torch.nn.SiLU)
                or not self._is_wan_norm(layers[3])
                or not isinstance(layers[4], torch.nn.SiLU)
                or not isinstance(layers[5], torch.nn.Dropout)
                or (layers[5].training and layers[5].p != 0)
                or any(not isinstance(layers[i], torch.nn.Conv3d)
                       or not hasattr(layers[i], "_padding")
                       or type(layers[i]).__name__ != "CausalConv3d"
                       or not type(layers[i]).__module__.endswith(("wan.vae", "wan.vae2_2"))
                       for i in (2, 6))):
            return None
        final = layers[-1]
        shortcut = module.shortcut
        if (tuple(final.kernel_size)[1:] != (3, 3) or final.kernel_size[0] not in (1, 3)
                or tuple(final.padding) != (0, 1, 1) or tuple(final.stride) != (1, 1, 1)
                or not _module_supported(final, x)
                or any(_local_call_interceptors(node) for node in module.residual.modules())
                or _local_call_interceptors(shortcut)):
            return None
        if isinstance(shortcut, torch.nn.Identity):
            if x.shape[1] != final.out_channels:
                return None
        elif (not isinstance(shortcut, torch.nn.Conv3d) or not hasattr(shortcut, "_padding")
              or type(shortcut).__name__ != "CausalConv3d"
              or not type(shortcut).__module__.endswith(("wan.vae", "wan.vae2_2"))
              or tuple(shortcut.kernel_size) != (1, 1, 1)
              or tuple(shortcut.stride) != (1, 1, 1) or tuple(shortcut.padding) != (0, 0, 0)
              or shortcut._padding != 0 or not _module_supported(shortcut, x)):
            return None
        value, index = x, 0
        while index < len(layers) - 1:
            fused = self._norm_silu_pair(layers, index, value)
            if fused is not None:
                value, index = fused, index + 2
            else:
                value = layers[index](value)
                index += 1
        # The unhooked pointwise shortcut is independent of the final conv.
        # Its Half result is supplied to a private conv->Half->add->Half epilogue.
        residual = shortcut(x)
        result = self._causal(final, final.forward, value,
                              fused_residual=residual, residual_mode=1)
        self.stats["fused_residual_dense_calls"] += 1
        return result

    def _residual(self, module, original, x, feat_cache=None, feat_idx=None, **kwargs):
        if feat_idx is None:
            feat_idx = [0]
        if feat_cache is None and self.fused_residual:
            fused = self._fused_dense_residual(module, x)
            if fused is not None:
                return fused
        # Wan 2.2 temporal cache maintenance has different two-chunk semantics.
        # Keep that exact path when it is present; its convs still use pointers.
        if feat_cache is not None:
            if self.fused_norm and type(module).__module__.endswith("wan.vae"):
                old_x = x
                layers = list(module.residual)
                index = 0
                while index < len(layers):
                    out = self._norm_silu_pair(layers, index, x)
                    if out is not None:
                        x = out
                        index += 2
                        continue
                    layer = layers[index]
                    if _is_comfy_causal_conv3d(layer):
                        idx = feat_idx[0]
                        cached = x[:, :, -2:]
                        x = layer(x, cache_list=feat_cache, cache_idx=idx)
                        feat_cache[idx] = cached
                        feat_idx[0] += 1
                    else:
                        x = layer(x)
                    index += 1
                return x + module.shortcut(old_x)
            return original(x, feat_cache=feat_cache, feat_idx=feat_idx, **kwargs)
        # No global statistics occur in Wan RMS_norm. Native convolution slabs
        # bound dispatches, so avoid strip_apply's full NCDHW result assembly.
        return module.residual(x) + module.shortcut(x)


    def _up_residual(self, module, original, x, feat_cache=None, feat_idx=None, first_chunk=False):
        shortcut = module.avg_shortcut
        kind = _dupup_t1_kind(shortcut, x)
        if (not self.dupup_t1 or feat_cache is not None or not first_chunk or kind is None
                or not x.is_cuda or x.dtype != torch.float16 or torch.is_grad_enabled()
                or type(module).__name__ != "Up_ResidualBlock"
                or not type(module).__module__.endswith("wan.vae2_2")
                or not x.is_contiguous(memory_format=torch.channels_last_3d)
                or _global_module_hooks_present()
                or _local_call_interceptors(shortcut)
                or any(m.weight.shape[2] != 1 for m in module.upsamples.modules()
                       if isinstance(m, torch.nn.Conv3d))):
            return original(x, feat_cache=feat_cache, feat_idx=[0] if feat_idx is None else feat_idx,
                            first_chunk=first_chunk)
        if feat_idx is None:
            feat_idx = [0]
        out = x
        residual_fused = False
        children = list(module.upsamples)
        for index, child in enumerate(children):
            if (self.fused_residual and index == len(children) - 1
                    and type(child).__name__ == "Resample" and not _local_call_interceptors(child)
                    and out.ndim == 5 and out.shape[2] == 1
                    and out.shape[0] == x.shape[0] and out.shape[3:] == x.shape[3:]):
                mode = {"same": 2, "odd": 3, "row": 4}[kind]
                image = self._implicit_upsample_conv(child, _frames_to_2d(out),
                                                     residual=x, residual_mode=mode)
                if image is not None:
                    out = _frames_from_2d(image, x.shape[0], 1)
                    self.stats["resample_calls"] += 1
                    self.stats["fused_residual_dupup_calls"] += 1
                    residual_fused = True
                    continue
            out = child(out, feat_cache, feat_idx)
        if not residual_fused:
            _dupup_t1_add_(x, out, kind)
        self.stats["dupup_t1_calls"] += 1
        # repeat_interleave's intermediate includes factor_t frames; the
        # permutation materializes it again before first_chunk discards frames.
        self.stats["dupup_intermediate_bytes_avoided"] += (
            2 * x.shape[0] * shortcut.out_channels * shortcut.factor_t
            * x.shape[3] * 2 * x.shape[4] * 2 * x.element_size())
        return out


    def _implicit_upsample_conv(self, module, image, *, residual=None, residual_mode=0):
        """Return fused nearest2x/Conv2d, or None to preserve the original calls."""
        if (not self.implicit_upsample or type(module).__name__ != "Resample"
                or not type(module).__module__.endswith(("wan.vae", "wan.vae2_2"))
                or module.mode not in ("upsample2d", "upsample3d")
                or not isinstance(module.resample, torch.nn.Sequential)
                or len(module.resample) != 2):
            return None
        up, conv = module.resample
        if not isinstance(up, torch.nn.Upsample) or not isinstance(conv, torch.nn.Conv2d):
            return None
        scale = up.scale_factor
        if isinstance(scale, (int, float)):
            scale = (scale, scale)
        if (scale is None or tuple(scale) != (2., 2.) or up.size is not None
                or up.mode != "nearest-exact"
                or tuple(conv.kernel_size) != (3, 3) or tuple(conv.stride) != (1, 1)
                or tuple(conv.padding) != (1, 1) or tuple(conv.dilation) != (1, 1)
                or not _module_supported(conv, image)):
            return None
        # Skipping the Sequential/Upsample/Conv2d calls must not skip user hooks,
        # including hooks registered globally on torch.nn.Module.
        hook_names = ("_forward_hooks", "_forward_pre_hooks",
                      "_backward_hooks", "_backward_pre_hooks")
        if any(getattr(child, name, {}) for child in (module.resample, up, conv)
               for name in hook_names):
            return None
        if _global_module_hooks_present():
            return None
        if any(getattr(child, "_compiled_call_impl", None) is not None
               for child in (module.resample, up, conv)):
            return None
        if residual_mode:
            source_c = conv.out_channels if residual_mode == 2 else 2 * conv.out_channels
            if (residual_mode not in (2, 3, 4) or residual is None
                    or tuple(residual.shape) != (image.shape[0], source_c, 1, image.shape[2], image.shape[3])):
                return None
        _comfy_run_every_op()
        try:
            out = self._conv_dispatch(image, conv.weight, conv.bias, conv.stride, conv.padding,
                                      upsample2x=True, residual=residual, residual_mode=residual_mode)
        except RuntimeError as exc:
            if _is_footprint_exceeded(exc):
                return None
            raise
        self.stats["conv2d_calls"] += 1
        self.record_layout(image)
        self.stats["implicit_upsample_calls"] += 1
        self.stats["implicit_upsample_bytes_avoided"] += 4 * image.numel() * image.element_size()
        return out

    def _resample(self, module, original, x, feat_cache=None, feat_idx=None, **kwargs):
        if module.mode not in ("none", "upsample2d", "upsample3d"):
            return original(x, feat_cache=feat_cache, feat_idx=feat_idx, **kwargs)
        if feat_idx is None:
            feat_idx = [0]
        wan22 = type(module).__module__.endswith("vae2_2")
        # Retain Wan2.2's cache extension when streaming (not part of Wan2.1's
        # zero-copy 81f route). Normalize its output only if needed.
        if wan22 and feat_cache is not None:
            y = original(x, feat_cache=feat_cache, feat_idx=feat_idx, **kwargs)
            self.record_layout(y)
            return y.contiguous(memory_format=torch.channels_last_3d)
        self.stats["resample_calls"] += 1
        n, c, _, _, _ = x.shape
        if module.mode == "upsample3d" and feat_cache is not None:
            idx = feat_idx[0]
            cached = feat_cache[idx]
            if cached is None:
                feat_cache[idx] = "Rep"
                feat_idx[0] += 1
            else:
                cache_x = x[:, :, -2:]
                x = module.time_conv(x, None if isinstance(cached, str) else cached)
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
                x = _temporal_shuffle(x, c)
        t = x.shape[2]
        image = _frames_to_2d(x)
        fused = self._implicit_upsample_conv(module, image)
        image = module.resample(image) if fused is None else fused
        return _frames_from_2d(image, n, t)

    def _decode_spatial_video(self, module, original, z):
        from ._vae_tiling_v04 import supported_wan21, decode_spatially_tiled
        if supported_wan21(module, z, self.tile_core):
            return decode_spatially_tiled(module, z, self.tile_core, self.stats)
        self.stats["spatial_tile_declined"] = self.stats.get("spatial_tile_declined", 0) + 1
        return original(z)

    def _decode_single_image(self, module, original, z):
        # A five-dimensional one-frame Wan2.2 input otherwise creates a cache
        # for every layer although its checkpoint has no temporal filter taps.
        # Preserve the 5D API, first_chunk cropping, and exact unpatchify order.
        if (z.ndim == 5 and z.shape[2] == 1 and not torch.is_grad_enabled()
                and z.dtype == torch.float16 and z.is_cuda):
            source_decode = inspect.unwrap(original)
            source_decode = getattr(source_decode, "__func__", source_decode)
            unpatchify = getattr(source_decode, "__globals__", {}).get("unpatchify")
            if not callable(unpatchify):
                return original(z)
            self.stats["single_image_cache_elisions"] += 1
            out = module.decoder(module.conv2(z), first_chunk=True)
            return unpatchify(out, patch_size=module.patch_size)
        return original(z)

    def install(self):
        if self.active:
            return self
        self.active = True
        self._scope_parent = _SCOPE.get()
        self._token = _SCOPE.set(self)
        try:
            if self.model is None:
                _install_functions()
            else:
                if not isinstance(self.model, torch.nn.Module):
                    raise TypeError("model must be a torch.nn.Module")
                self._patch(self.model, self._on_apply, name="_apply", scoped=False)
                self._patch(self.model, self._on_load_state_dict, name="load_state_dict", scoped=False)
                # Snapshot avoids surprises if a custom modules iterator changes.
                for module in list(self.model.modules()):
                    if (self.tile_core > 0 and type(module).__module__.endswith("wan.vae")
                            and type(module).__name__ == "WanVAE"):
                        self._patch(module, self._decode_spatial_video, name="decode")
                    if (type(module).__module__.endswith("wan.vae2_2")
                            and type(module).__name__ == "WanVAE"
                            and all(m.weight.shape[2] == 1 for m in module.decoder.modules()
                                    if isinstance(m, torch.nn.Conv3d))):
                        self._patch(module, self._decode_single_image, name="decode")
                    if isinstance(module, torch.nn.Conv3d) and hasattr(module, "_padding"):
                        if _is_comfy_causal_conv3d(module):
                            self._patch(module, self._causal)
                    elif isinstance(module, (torch.nn.Conv2d, torch.nn.Conv3d)):
                        self._patch(module, self._conv)
                    elif self.fused_norm and isinstance(module, torch.nn.Sequential):
                        layers = list(module)
                        if any(self._is_wan_norm(layer) for layer in layers):
                            self._patch(module, self._sequential)
                    elif type(module).__module__.endswith(("wan.vae", "wan.vae2_2")):
                        if type(module).__name__ == "Resample":
                            self._patch(module, self._resample)
                        elif type(module).__name__ == "ResidualBlock":
                            self._patch(module, self._residual)
                        elif (self.dupup_t1 and type(module).__name__ == "Up_ResidualBlock"
                              and type(module).__module__.endswith("wan.vae2_2")):
                            self._patch(module, self._up_residual)
                        elif self.fused_norm and self._is_wan_norm(module):
                            self._patch(module, self._norm_forward)
            return self
        except BaseException:
            self.remove()
            raise

    def remove(self):
        if not self.active:
            return
        self.active = False
        if self.model is None:
            _remove_functions()
        with _LOCK:
            for module, name, chain_key, node in reversed(self._patches):
                chain = _PATCH_CHAINS.get(chain_key)
                _, prior, replacement = node
                if chain is not None and node in chain:
                    idx = chain.index(node)
                    is_top = (idx == len(chain) - 1)
                    chain.pop(idx)
                    if is_top:
                        if module.__dict__.get(name) is replacement:
                            if prior is _MISSING:
                                delattr(module, name)
                            else:
                                setattr(module, name, prior)
                    else:
                        chain[idx][1] = prior
                    if not chain:
                        _PATCH_CHAINS.pop(chain_key, None)
                elif module.__dict__.get(name) is replacement:
                    if prior is _MISSING:
                        delattr(module, name)
                    else:
                        setattr(module, name, prior)
        self._patches.clear()
        self._weights.clear()
        token = self._token
        self._token = None
        parent = self._scope_parent
        if token is not None:
            if _SCOPE.get() is self:
                ancestor = parent
                while ancestor is not None and not ancestor.active:
                    ancestor = ancestor._scope_parent
                try:
                    _SCOPE.reset(token)
                except ValueError:
                    pass
                else:
                    if ancestor is not parent:
                        _SCOPE.set(ancestor)
            # If another handle is currently active on top (non-LIFO removal),
            # leave _SCOPE intact so the active outer/inner scope stays alive.

    def __enter__(self):
        return self.install()

    def __exit__(self, exc_type, exc, tb):
        self.remove()


def patch_wan_vae(model, *, cache_weights=None):
    """Install an instance-only reversible patch; remove it or use it with with."""
    return CausalVAEHandle(model, cache_weights=cache_weights).install()


@contextmanager
def causal_vae_accelerated(model=None, *, cache_weights=None):
    """Opt in for one scope and restore every patch, including on exceptions."""
    handle = CausalVAEHandle(model, cache_weights=cache_weights)
    try:
        handle.install()
        yield handle
    finally:
        handle.remove()
