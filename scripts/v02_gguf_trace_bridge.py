# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Pause our observer around actual GGML parameters; bridge public module contracts.

This helper imports no GGUF implementation. It uses runtime parameter metadata and
PyTorch module interfaces. It never changes an input, parameter, output, or dtype.
Only the observer at the top of the current thread's mode stack may be paused.
The caller must start tracing without another pre-existing dispatch mode.
"""
from __future__ import annotations
import copy
import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode, _pop_mode_temporarily

_SPATIAL = {"batch", "time", "height", "width"}


def _tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _tensors(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _tensors(item)


def _direct_ggml_parameters(module):
    # Deliberately direct parameters only: pausing an enclosing DiT would hide
    # all token operations and could not establish token order.
    found = []
    for name, value in module._parameters.items():
        if (isinstance(value, torch.Tensor) and
                hasattr(value, "tensor_type") and hasattr(value, "tensor_shape")):
            found.append(name)
    return found


def _failure(tracker, module, reason):
    record = {"operator": "module_contract_bridge",
              "module": type(module).__module__ + "." + type(module).__name__,
              "error": str(reason), "type": "UnverifiedModuleContract"}
    if len(tracker.observer_errors) < 10:
        tracker.observer_errors.append(record)


def _forget_outputs(tracker, result):
    for tensor in _tensors(result):
        tracker.invalidate_storage(tensor)


def _triple(value):
    if isinstance(value, int):
        return (value,) * 3
    if isinstance(value, (tuple, list)) and len(value) == 3:
        return tuple(int(item) for item in value)
    raise ValueError("Conv3d requires an observed numeric three-axis configuration")


def _feature_atoms_only(groups):
    # Inner patch coordinates may be features; whole/outer video coordinates
    # may not be silently collapsed into a feature dimension.
    return all(atom["base"] not in _SPATIAL or atom["extent"] == 1 or
               atom.get("part") == "inner" for group in groups for atom in group)


def _bridge_metadata(module, source, result, metadata):
    if not isinstance(result, torch.Tensor):
        raise ValueError("The public tensor module returned a non-tensor value")
    if module._forward_pre_hooks or module._forward_hooks:
        raise ValueError("Additional module hooks make the bare module contract insufficient")
    meta = copy.deepcopy(metadata)
    if isinstance(module, torch.nn.Linear):
        if (source.ndim < 2 or result.ndim != source.ndim or
                source.shape[-1] != module.in_features or
                result.shape[-1] != module.out_features or
                tuple(source.shape[:-1]) != tuple(result.shape[:-1])):
            raise ValueError("Linear did not preserve every leading row axis")
        if "axis" in meta:
            if meta["axis"] == source.ndim - 1 or source.shape[meta["axis"]] != meta["sequence"]:
                raise ValueError("Linear's transformed axis contains sequence positions")
        elif "axes" in meta:
            if len(meta["axes"]) != source.ndim or not _feature_atoms_only(meta["axes"][-1:]):
                raise ValueError("Linear's feature axis contains whole video coordinates")
            meta["axes"][-1] = [{"base": "channel", "extent": int(result.shape[-1]), "part": "whole"}]
        else:
            raise ValueError("Linear input has no position metadata")
        return meta, "public_linear_rows", {"in_features": module.in_features,
                                            "out_features": module.out_features}
    if isinstance(module, torch.nn.Conv3d):
        labels = ["batch", "channel", "time", "height", "width"]
        axes = meta.get("axes", [])
        if (source.ndim != 5 or result.ndim != 5 or len(axes) != 5 or
                [group[0]["base"] if len(group) == 1 else None for group in axes] != labels or
                [group[0]["extent"] for group in axes] != list(source.shape)):
            raise ValueError("Conv3d input is not linked B,C,T,H,W video")
        kernel = _triple(module.kernel_size)
        stride = _triple(module.stride)
        padding = _triple(module.padding)
        dilation = _triple(module.dilation)
        if (module.padding_mode != "zeros" or min(kernel + stride + dilation) <= 0 or
                min(padding) < 0 or source.shape[1] != module.in_channels):
            raise ValueError("Conv3d configuration is outside the observed contract")
        grid = [(int(n) + 2*p - d*(k-1) - 1)//s + 1
                for n,p,d,k,s in zip(source.shape[-3:], padding, dilation, kernel, stride)]
        if list(result.shape) != [int(source.shape[0]), module.out_channels, *grid]:
            raise ValueError("Conv3d output does not match its public spatial-size formula")
        meta["axes"] = [[{"base": label, "extent": int(size), "part": "whole"}]
                        for label,size in zip(labels,result.shape)]
        meta["conv_corroborated"] = True
        return meta, "public_conv3d_video_grid", {"grid": grid, "kernel_size": kernel,
                "stride": stride, "padding": padding, "dilation": dilation, "groups": module.groups}
    norm_types = (torch.nn.LayerNorm,)
    if hasattr(torch.nn, "RMSNorm"):
        norm_types += (torch.nn.RMSNorm,)
    if isinstance(module, norm_types):
        normalized = tuple(int(v) for v in module.normalized_shape)
        if (not normalized or source.shape != result.shape or len(normalized) > source.ndim or
                tuple(source.shape[-len(normalized):]) != normalized):
            raise ValueError("Normalization shape does not match its public contract")
        first_normalized = source.ndim - len(normalized)
        if "axis" in meta:
            if meta["axis"] >= first_normalized:
                raise ValueError("Normalization includes the sequence axis")
        elif "axes" in meta:
            if not _feature_atoms_only(meta["axes"][first_normalized:]):
                raise ValueError("Normalization mixes whole video coordinates")
        else:
            raise ValueError("Normalization input has no position metadata")
        return meta, "public_feature_normalization", {"normalized_shape": normalized}
    raise ValueError("Opaque GGML parameter module has no approved position contract")


def call_quantized_module(tracker, module, args, kwargs, original_call):
    """Return (native_result, True), or (None, False) when caller should run it.

    A handled native call executes exactly once. Its exceptions propagate after
    restoring the mode. Metadata failures preserve the result and invalidate the
    capture through tracker.observer_errors. Pausing remains necessary when
    recording=False until the outer mode context exits.
    """
    names = _direct_ggml_parameters(module)
    if not names or _get_current_dispatch_mode() is not tracker:
        return None, False
    source = args[0] if args else kwargs.get("input")
    metadata = None
    metadata_error = None
    if tracker.active and tracker.recording and isinstance(source, torch.Tensor):
        try:
            metadata = copy.deepcopy(tracker.get(source))
        except Exception as exc:
            metadata_error = exc
    # This context restores precisely our mode on both success and exception.
    with _pop_mode_temporarily() as popped:
        if popped is not tracker:
            raise RuntimeError("The observer mode stack changed before a GGML module call")
        result = original_call(module, *args, **kwargs)
    counts = getattr(tracker, "bridge_counts", None)
    if counts is None:
        counts = tracker.bridge_counts = {}
    name = type(module).__module__ + "." + type(module).__name__
    counts[name] = counts.get(name, 0) + 1
    try:
        _forget_outputs(tracker, result)
        if metadata_error is not None:
            raise ValueError("Input metadata could not be read: " + str(metadata_error))
        if not tracker.active or not tracker.recording:
            return result, True
        approved = (torch.nn.Linear, torch.nn.Conv3d, torch.nn.LayerNorm)
        if hasattr(torch.nn, "RMSNorm"):
            approved += (torch.nn.RMSNorm,)
        if not isinstance(module, approved):
            raise ValueError("Opaque GGML parameter module has no approved position contract")
        if metadata is None:
            # Unknown conditioning branches cannot create video provenance.
            return result, True
        meta, kind, details = _bridge_metadata(module, source, result, metadata)
        event = tracker.event(kind, module=name, ggml_parameters=names,
                              input_shape=list(source.shape), output_shape=list(result.shape),
                              input_dtype=str(source.dtype), output_dtype=str(result.dtype), **details)
        tracker.attach(result, meta, event)
    except Exception as exc:
        _failure(tracker, module, exc)
    return result, True
