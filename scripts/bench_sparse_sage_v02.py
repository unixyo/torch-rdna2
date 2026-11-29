#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Paired ABBA dense Sage-v3 vs block-sparse Sage-v3, with honest quality status.

Run under the project's serialized GPU/pre/post guard wrapper. Default tensors
are SYNTHETIC SHAPE THROUGHPUT inputs, not evidence of H3/Wan video quality.
--capture accepts only a target-local, verified v2 original-dtype QKV capture.
Unverified geometry/order/sampler metadata is rejected before CUDA initialization.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
import torch
import torch_rdna2
from v02_sparse_capture_contract import validate_capture
from torch_rdna2.sparse import (
    make_video_sparse_plan, block_sparse_sage_attention,
    _raw_sparse_sage, _quality_metrics,
)


def measure(fn):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    start.record()
    out = fn()
    end.record()
    torch.cuda.synchronize()
    row = {
        "gpu_ms": start.elapsed_time(end),
        "wall_ms": (time.perf_counter() - t0) * 1000,
        "peak_delta_mib": (torch.cuda.max_memory_allocated() - baseline) / 2**20,
    }
    del out
    return row


def abba(a, b, epochs):
    for _ in range(2):
        a()
        b()
    torch.cuda.synchronize()
    observations = []
    for epoch in range(epochs):
        for label in ("A", "B", "B", "A"):
            observations.append({"epoch": epoch, "arm": label, **measure(a if label == "A" else b)})
    medians = {}
    for label in ("A", "B"):
        rows = [r for r in observations if r["arm"] == label]
        medians[label] = {key: statistics.median(r[key] for r in rows)
                          for key in ("gpu_ms", "wall_ms", "peak_delta_mib")}
    return {
        "A": "dense_sage_v3", "B": "sparse_sage_v3",
        "median": medians,
        "gpu_speedup": medians["A"]["gpu_ms"] / medians["B"]["gpu_ms"],
        "wall_speedup": medians["A"]["wall_ms"] / medians["B"]["wall_ms"],
        "observations": observations,
    }


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="results/sparse_sage_v02_abba.json")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--capture", type=Path)
    ap.add_argument("--case", choices=("all", "h3", "wan"), default="all")
    args = ap.parse_args()
    if args.epochs < 2:
        ap.error("ABBA requires at least two complete epochs")
    # The provenance gate is deliberately before get_device_name/any GPU upload.
    capture = None
    capture_meta = None
    capture_path = None
    if args.capture:
        capture_path = args.capture.resolve()
        if not capture_path.is_relative_to(ROOT):
            raise ValueError("capture must be stored within the isolated torch-rdna2 repository")
        capture = torch.load(capture_path, map_location="cpu", weights_only=True)
        capture_meta = validate_capture(capture)
    torch.manual_seed(6203)
    torch_rdna2.disable()
    result = {
        "torch": torch.__version__, "hip": torch.version.hip,
        "device": torch.cuda.get_device_name(0),
        "binary": torch_rdna2._loader.loader_metadata(),
        "scope": "synthetic shape throughput; not real video quality",
        "image_dit": "NO-GO for S <= 5000; public minimum S=12000 and time>=2",
        "cases": [],
    }
    shapes = []
    if capture is not None:
        shapes.append(("captured_video_activations", tuple(capture_meta["video_grid"]),
                       capture_meta["prefix_tokens"], capture["q"].shape[1], False))
        result["scope"] = ("verified original-dtype captured video layer; operator timing and "
                           "sampled FP16-reference accuracy, not original-precision or whole-video quality")
        result["capture"] = {"path": str(capture_path.relative_to(ROOT)),
                             "sha256": file_sha(capture_path), **capture_meta}
    else:
        # These requested lengths/head counts come from the handoff.
        # Both grids are synthetic benchmark choices. The representative H3
        # 14800-video + 1300-prefix split has no actual token-order proof.
        if args.case in ("all", "h3"):
            shapes.append(("H3_shape_S16100_H56", (37, 20, 20), 1300, 56, True))
        if args.case in ("all", "wan"):
            shapes.append(("Wan_shape_S24000_H40", (24, 25, 40), 0, 40, True))
    outpath = ROOT / args.output
    if not outpath.resolve().is_relative_to(ROOT):
        raise ValueError("output must stay inside the isolated repository")
    outpath.parent.mkdir(parents=True, exist_ok=True)

    for label, grid, prefix_tokens, heads, synthetic_grid in shapes:
        n = prefix_tokens + math.prod(grid)
        if capture is not None:
            q_input, k_input, v_input = (capture[key].to(device="cuda").contiguous()
                                       for key in ("q", "k", "v"))
            scale = capture_meta["softmax_scale"]
            schedule = dict(capture_meta["schedule"])
        else:
            q_input = torch.randn(1, heads, n, 128, device="cuda", dtype=torch.float16) * 0.35
            k_input = torch.randn_like(q_input) * 0.35
            v_input = torch.randn_like(q_input) * 0.35
            scale = 128 ** -0.5
            schedule = dict(step_index=8, total_steps=30, block_index=4, total_blocks=30)
        # Raw operator ABBA starts from FP16 inputs; public timing receives the
        # original source dtype so its conversion/allocation costs stay included.
        q, k, v = (tensor.to(torch.float16).contiguous()
                   for tensor in (q_input, k_input, v_input))
        for sparsity in (0.50, 0.65, 0.75):
            t0 = time.perf_counter()
            plan = make_video_sparse_plan(grid, sparsity=sparsity, prefix_tokens=prefix_tokens, device=q.device)
            plan_ms = (time.perf_counter() - t0) * 1000
            dense = lambda: torch_rdna2.sage_attention(q, k, v, mode="sage_v3", scale=scale)
            sparse = lambda: _raw_sparse_sage(q, k, v, plan.lut, plan.valid_block_num, scale=scale)
            timings = abba(dense, sparse, args.epochs)
            first = sparse()
            second = sparse()
            deterministic = torch.equal(first, second)
            del second
            idx = torch.linspace(0, n - 1, 32, device=q.device).round().long()
            dense_sample = torch_rdna2.flash_attention(q.index_select(2, idx), k, v, scale=scale, prefer_v2=True)
            numerical = _quality_metrics(first.index_select(2, idx), dense_sample)
            del first, dense_sample

            def public():
                return block_sparse_sage_attention(
                    q_input, k_input, v_input, plan=plan, enabled=True,
                    scale=scale, **schedule, return_info=True,
                )
            public_timing = measure(public)
            exact_dense_timing = measure(lambda: torch_rdna2.flash_attention(q_input, k_input, v_input, scale=scale, prefer_v2=True))
            output, public_info = public()
            del output
            case = {
                "case": label, "shape": list(q.shape), "video_grid": list(grid),
                "video_grid_is_synthetic": synthetic_grid, "prefix_tokens": prefix_tokens,
                "activations_are_synthetic": capture is None,
                "source_input_dtypes": [str(t.dtype) for t in (q_input, k_input, v_input)],
                "raw_working_dtype": str(q.dtype), "softmax_scale": scale,
                "public_schedule": schedule,
                "raw_abba_scope": "FP16 operator diagnostic; schedule and quality guard excluded",
                "raw_input_conversion_excluded": True,
                "public_input_conversion_included": True,
                "quality_reference_scope": "FP16-converted QKV dense Flash; not full original-precision/video validation",
                "requested_sparsity": sparsity, "actual_sparsity": plan.actual_sparsity,
                "plan_fingerprint": plan.fingerprint,
                "plan_construction_ms_excluded": plan_ms,
                "raw_abba": timings, "deterministic": deterministic,
                "sampled_vs_exact_dense": numerical,
                "public_guard": public_info, "public_guard_timing": public_timing,
                "exact_dense_timing": exact_dense_timing,
                "usable_sparse_speedup_vs_sage": timings["gpu_speedup"] if public_info.get("quality_passed") else None,
                "public_effective_speedup_vs_exact": exact_dense_timing["wall_ms"] / public_timing["wall_ms"],
            }
            result["cases"].append(case)
            checked = sum("quality_passed" in c["public_guard"] for c in result["cases"])
            accepted = sum(bool(c["public_guard"].get("quality_passed")) for c in result["cases"])
            result["quality_gate"] = {
                "accepted": accepted, "checked": checked,
                "schedule_dense_not_checked": len(result["cases"]) - checked,
                "reject_rate": 1.0 - accepted / checked if checked else None,
            }
            outpath.write_text(json.dumps(result, indent=2) + "\n")
            print(json.dumps({"case": label, "sparsity": sparsity,
                              "actual": plan.actual_sparsity, "speedup": timings["gpu_speedup"],
                              "dense_ms": timings["median"]["A"]["gpu_ms"],
                              "sparse_ms": timings["median"]["B"]["gpu_ms"],
                              "public_path": public_info["path"],
                              "quality": public_info.get("quality")}), flush=True)
            del plan
        del q, k, v, q_input, k_input, v_input
        gc.collect()
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
