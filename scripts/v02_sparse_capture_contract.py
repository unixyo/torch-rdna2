# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""CPU-only provenance gate for captured sparse-video benchmark inputs.

This validates recorded evidence and its internal consistency. It does not infer
a 3D grid from sequence length, infer denoising steps from forward-call counts,
or turn an unverified runtime trace into proof. The producer must verify the
actual tensor-axis lineage and sampler schedule before setting the flags.
"""
from __future__ import annotations

import json
import math
from typing import Any
import torch

CAPTURE_SCHEMA = "torch_rdna2.video_qkv.v2"
VERIFIED_FLAGS = (
    "video_grid_verified",
    "time_major_video_order_verified",
    "prefix_video_order_verified",
    "step_layer_hooks_verified",
    "denoising_step_verified",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError("Unverified sparse capture: " + message)


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    _require(isinstance(value, int) and not isinstance(value, bool) and value >= minimum,
             name + " must be an integer >= " + str(minimum))
    return value


def _evidence(source: dict, key: str) -> dict:
    item = source.get(key)
    _require(isinstance(item, dict), key + " must contain actual runtime observations")
    observations = item.get("observations")
    _require(isinstance(observations, list) and len(observations) > 0,
             key + ".observations must not be empty")
    _require(all(isinstance(row, dict) and len(row) > 0 for row in observations),
             key + " observations must be structured, nonempty records")
    return item


def _float(value: Any, name: str) -> float:
    _require(isinstance(value, (float, int)) and not isinstance(value, bool),
             name + " must be a number")
    value = float(value)
    _require(math.isfinite(value), name + " must be finite")
    return value


def validate_capture(capture: Any) -> dict[str, Any]:
    """Validate before CUDA initialization/upload; preserve real dtype and scale.

    Required source evidence:
      grid_evidence: video_grid, flatten_order=["time","height","width"],
                     observations=[runtime axis/patchification records]
      token_order_evidence: video_offset, video_tokens, global_suffix,
                            step_index, layer_index, qkv_linked=True,
                            observations=[records linked to these Q/K/V]
      step_evidence: step_index, total_steps, layer_index, num_layers,
                     observations=[actual sampler schedule/module records]

    A file name ending in h3_qkv.pt has no authority. Old, rounded, guessed-grid,
    forward-ordinal-only, masked, causal, or dropout captures are rejected.
    """
    _require(isinstance(capture, dict), "payload must be a dict")
    source = capture.get("source")
    _require(isinstance(source, dict), "source must be structured provenance")
    _require(source.get("capture_schema") == CAPTURE_SCHEMA, "capture_schema must be " + CAPTURE_SCHEMA)
    for flag in VERIFIED_FLAGS:
        _require(source.get(flag) is True, flag + " is not established")
    try:
        json.dumps(source, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Unverified sparse capture: source must be finite JSON metadata") from exc

    grid = capture.get("video_grid")
    _require(isinstance(grid, (list, tuple)) and len(grid) == 3, "video_grid must be explicit T,H,W")
    grid = tuple(_integer(value, "video_grid axis", 1) for value in grid)
    video_tokens = math.prod(grid)
    _require(grid[0] >= 2 and video_tokens >= 12000, "video grid needs time>=2 and at least12000 video tokens")
    prefix = _integer(capture.get("prefix_tokens"), "prefix_tokens")
    _require(source.get("video_grid") == list(grid), "source and payload video_grid disagree")
    _require(source.get("prefix_tokens") == prefix, "source and payload prefix_tokens disagree")

    step = _integer(source.get("step_index"), "step_index")
    steps = _integer(source.get("total_steps"), "total_steps", 1)
    layer = _integer(source.get("layer_index"), "layer_index")
    layers = _integer(source.get("num_layers"), "num_layers", 1)
    _require(step < steps and layer < layers, "actual sampler step/block is out of range")
    grid_evidence = _evidence(source, "grid_evidence")
    _require(grid_evidence.get("video_grid") == list(grid), "grid evidence is for another grid")
    _require(grid_evidence.get("flatten_order") == ["time", "height", "width"],
             "time-major spatial flatten order is not established")
    token_evidence = _evidence(source, "token_order_evidence")
    expected_order = {
        "video_offset": prefix, "video_tokens": video_tokens, "global_suffix": 0,
        "step_index": step, "layer_index": layer, "qkv_linked": True,
    }
    for key, expected in expected_order.items():
        _require(token_evidence.get(key) == expected, "token-order evidence disagrees at " + key)
    _require(token_evidence.get("qkv_linked") is True, "token trace is not linked to captured Q/K/V")
    step_evidence = _evidence(source, "step_evidence")
    for key in ("step_index", "total_steps", "layer_index", "num_layers"):
        _require(step_evidence.get(key) == source[key], "sampler/module evidence disagrees at " + key)

    contract = source.get("attention_contract")
    _require(isinstance(contract, dict), "attention_contract is missing")
    _require(contract.get("layout") == "BHSD", "only explicit BHSD captures are accepted")
    for key in ("is_causal", "attn_mask_present", "enable_gqa"):
        _require(contract.get(key) is False, "unsupported or unknown attention contract: " + key)
    _require(_float(contract.get("dropout_p"), "dropout_p") == 0.0, "dropout is unsupported")
    _require("scale_argument" in source, "original scale_argument is missing")
    scale = _float(source.get("softmax_scale"), "softmax_scale")
    _require(abs(scale) <= 1.0e25, "scale exceeds the public dense/sparse supported range")
    scale_arg = source["scale_argument"]
    expected_scale = 128 ** -0.5 if scale_arg is None else _float(scale_arg, "scale_argument")
    _require(math.isclose(scale, expected_scale, rel_tol=1e-6, abs_tol=0.0),
             "effective scale does not match the actual call argument/default")

    tensors = [capture.get(name) for name in ("q", "k", "v")]
    _require(all(isinstance(t, torch.Tensor) for t in tensors), "q/k/v must be tensors")
    shape = tuple(tensors[0].shape)
    _require(len(shape) == 4 and shape[0] > 0 and shape[1] > 0 and shape[-1] == 128,
             "q must have nonempty [B,H,S,128] shape")
    _require(shape[2] == prefix + video_tokens, "sequence does not equal prefix + video-grid tokens")
    _require(all(tuple(t.shape) == shape for t in tensors), "capture must be equal-shaped self attention")
    allowed = (torch.float16, torch.bfloat16, torch.float32)
    _require(all(t.device.type == "cpu" and t.dtype in allowed and t.is_contiguous() for t in tensors),
             "saved tensors must be CPU-contiguous FP16/BF16/FP32")
    _require(all(not t.requires_grad for t in tensors), "saved inference tensors must be detached")
    _require(all(t.dtype == tensors[0].dtype for t in tensors), "public sparse requires one shared Q/K/V dtype")
    actual_dtypes = [str(t.dtype) for t in tensors]
    _require(source.get("precision_scope") == "original_dtype_saved", "original dtype was not retained in capture")
    _require(source.get("source_qkv_dtypes") == actual_dtypes, "source dtype differs from stored tensor dtype")
    _require(source.get("saved_qkv_dtypes") == actual_dtypes, "saved dtype metadata disagrees with tensors")
    for name, tensor in zip(("q", "k", "v"), tensors):
        _require(source.get("shape_" + name) == list(tensor.shape), "source shape_" + name + " disagrees")
    ranges = []
    for name, tensor in zip(("q", "k", "v"), tensors):
        lo, hi = float(tensor.amin()), float(tensor.amax())
        _require(math.isfinite(lo) and math.isfinite(hi), name + " contains nonfinite source values")
        _require(max(abs(lo), abs(hi)) <= 65504.0, name + " is outside safe FP16 conversion range")
        ranges.append({"tensor": name, "min": lo, "max": hi})

    return {
        "schema": CAPTURE_SCHEMA, "provenance_validated": True,
        "video_grid": list(grid), "prefix_tokens": prefix, "source_dtypes": actual_dtypes,
        "softmax_scale": scale, "source_input_ranges": ranges,
        "schedule": {"step_index": step, "total_steps": steps,
                     "block_index": layer, "total_blocks": layers},
        "precision": {
            "capture_storage": "original dtype retained",
            "raw_working_dtype": "torch.float16",
            "raw_input_conversion_excluded_from_abba": True,
            "public_input_conversion_included_in_timing": True,
            "input_upload_excluded_from_timing": True,
            "quality_reference": "exact dense Flash on FP16-converted Q/K/V",
            "original_precision_or_whole_video_quality_proven": False,
        },
        "source": source,
    }
