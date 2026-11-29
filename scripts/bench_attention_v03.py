#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""v0.3 Sage and 3D-brick measurements, including paired ABBA and strict fallback.

Run inside scripts/run_guarded_v03.py or the equivalent flock + MIOpen guards
and pre/post protected-repository checks. No model or external code is imported.
Capture metadata is validated on CPU before any CUDA initialization.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import torch
import torch_rdna2
from torch_rdna2._loader import load_extension, loader_metadata
from torch_rdna2.sdpa import flash_attention, sage_attention
from torch_rdna2.brick import (
    BrickSparseConfig, make_brick_sparse_plan, brick_sparse_sage_attention, _raw_brick,
)
from v02_sparse_capture_contract import validate_capture


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor(value):
    return value[0] if isinstance(value, tuple) else value


def _event_sample(fn):
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    wall = time.perf_counter()
    start.record()
    result = fn()
    stop.record()
    stop.synchronize()
    wall_ms = (time.perf_counter() - wall) * 1000
    ms = start.elapsed_time(stop)
    del result
    return {"gpu_ms": ms, "synchronized_wall_ms": wall_ms}


def paired_abba(a, b, rounds, warmup):
    for _ in range(warmup):
        del_a, del_b = a(), b()
        del del_a, del_b
    torch.cuda.synchronize()
    raw = []
    for index in range(rounds):
        # Alternating ABBA/BAAB balances both launch and thermal order.
        order = "ABBA" if index % 2 == 0 else "BAAB"
        samples = [{"which": name, **_event_sample(a if name == "A" else b)} for name in order]
        raw.append({"round": index, "order": order, "samples": samples})
    times = {name: [x["gpu_ms"] for r in raw for x in r["samples"] if x["which"] == name] for name in "AB"}
    paired_ratios = []
    for r in raw:
        med = {name: statistics.median(x["gpu_ms"] for x in r["samples"] if x["which"] == name) for name in "AB"}
        paired_ratios.append(med["A"] / med["B"])
    return {
        "a_median_ms": statistics.median(times["A"]),
        "b_median_ms": statistics.median(times["B"]),
        "paired_speedup_b_over_a": statistics.median(paired_ratios),
        "paired_speedup_rounds": paired_ratios, "raw": raw,
    }


def memory_call(fn):
    gc.collect()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    value = fn()
    torch.cuda.synchronize()
    out = _tensor(value)
    output_bytes = out.numel() * out.element_size()
    peak = torch.cuda.max_memory_allocated() - baseline
    data = {
        "input_and_other_live_bytes_excluded": baseline,
        "additional_peak_bytes": peak,
        "output_bytes": output_bytes,
        "temporary_peak_excluding_output_bytes": max(0, peak - output_bytes),
        "additional_peak_mib": peak / 2 ** 20,
        "temporary_peak_excluding_output_mib": max(0, peak - output_bytes) / 2 ** 20,
    }
    del value
    return data


def metrics(candidate, reference):
    a, b = candidate.float(), reference.float()
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    if not finite:
        return {"finite": False, "nrmse": None, "cosine": None, "snr_db": None}
    delta = a - b
    err = delta.square().mean()
    power = b.square().mean()
    nrmse = float(torch.sqrt(err / power.clamp_min(1e-30)))
    cosine = float((a * b).sum() / torch.sqrt(a.square().sum() * b.square().sum()).clamp_min(1e-30))
    row_nrmse = delta.square().mean(-1).sqrt() / b.square().mean(-1).sqrt().clamp_min(1e-12)
    return {
        "finite": True, "nrmse": nrmse, "cosine": cosine,
        "snr_db": -20 * math.log10(max(nrmse, 1e-30)),
        "max_row_nrmse": float(row_nrmse.max()),
        "max_absolute": float(delta.abs().max()),
    }


def sample_rows(n, count):
    if count >= n:
        return torch.arange(n, device="cuda", dtype=torch.long)
    return torch.linspace(0, n - 1, count, device="cuda").round().long().unique()


def fp64_reference(q, k, v, rows, causal, scale):
    # Exact score/softmax/PV in FP64 on sampled *original-index* rows.
    # This avoids the top-left causal shift caused by treating samples as rows0..R.
    scores = torch.matmul(q.index_select(2, rows).double(), k.double().transpose(-1, -2)) * scale
    if causal:
        keys = torch.arange(k.shape[2], device=q.device)
        scores.masked_fill_(keys.view(1, 1, 1, -1) > rows.view(1, 1, -1, 1), -math.inf)
    return torch.matmul(scores.softmax(-1), v.double())


def _tf(q, nk, ms, causal=False):
    nq = q.shape[2]
    pairs = nq * nk
    if causal:
        common = min(nq, nk)
        pairs = common * (common + 1) // 2 + max(0, nq - nk) * nk
    return 4 * q.shape[0] * q.shape[1] * pairs * q.shape[-1] / (ms * 1e9)


def dense_case(q, k, v, causal, scale, args):
    exact_fn = lambda: flash_attention(q, k, v, is_causal=causal, scale=scale, prefer_v2=True)
    legacy_fn = lambda: sage_attention(q, k, v, is_causal=causal, scale=scale, mode="sage_v3_legacy")
    exact = exact_fn()
    rows = sample_rows(q.shape[2], args.reference_rows)
    ref64 = fp64_reference(q, k, v, rows, causal, scale)
    result = {
        "shape_q": list(q.shape), "shape_k": list(k.shape), "dtype": str(q.dtype),
        "q_strides": list(q.stride()), "k_strides": list(k.stride()), "causal": causal,
        "scale": scale, "sampled_fp64_rows": rows.cpu().tolist(),
        "exact_flash_vs_sampled_fp64": metrics(exact.index_select(2, rows), ref64),
        "modes": {},
    }
    modes = ["sage_v3_legacy", "sage_v35"]
    if args.sage2:
        modes.append("sage2_v4")
    if hasattr(torch.ops.torch_rdna2, "sdpa_sage2_v5"):
        modes.append("sage2_v5")
    else:
        result["sage2_v5"] = {"availability": "not_in_loaded_binary"}
    for mode in modes:
        fn = lambda mode=mode: sage_attention(q, k, v, is_causal=causal, scale=scale, mode=mode)
        value = fn()
        item = {
            "full_vs_exact_flash": metrics(value, exact),
            "sampled_vs_fp64": metrics(value.index_select(2, rows), ref64),
            "bitwise_repeat": bool(torch.equal(value, fn())),
        }
        del value
        baseline = exact_fn if mode == "sage_v3_legacy" else legacy_fn
        item["baseline"] = "exact_flash" if mode == "sage_v3_legacy" else "sage_v3_legacy"
        item["abba"] = paired_abba(baseline, fn, args.rounds, args.warmup)
        item["effective_tflops"] = _tf(q, k.shape[2], item["abba"]["b_median_ms"], causal)
        item["memory"] = memory_call(fn)
        item["precision_gate_passed"] = bool(
            item["sampled_vs_fp64"]["finite"] and item["sampled_vs_fp64"]["nrmse"] <= .05
            and item["sampled_vs_fp64"]["cosine"] >= .999
        )
        result["modes"][mode] = item
        print(json.dumps({"case": list(q.shape), "causal": causal, "mode": mode,
                          "ms": item["abba"]["b_median_ms"], "tflops": item["effective_tflops"],
                          "nrmse": item["sampled_vs_fp64"]["nrmse"]}), flush=True)
    del ref64, exact
    return result


def brick_case(q, k, v, metadata, args, checkpoint=None):
    grid, prefix = tuple(metadata["video_grid"]), metadata["prefix_tokens"]
    plan = make_brick_sparse_plan(grid, prefix_tokens=prefix).to(q.device)
    scale = metadata["softmax_scale"]
    schedule = metadata["schedule"]
    exact_fn = lambda: flash_attention(q, k, v, scale=scale, prefer_v2=True).contiguous()
    exact = exact_fn()
    rows = sample_rows(q.shape[2], args.reference_rows)
    ref64 = fp64_reference(q, k, v, rows, False, scale)
    result = {
        "grid": list(grid), "prefix": prefix, "source_schedule": schedule,
        "shape": list(q.shape), "dtype": str(q.dtype),
        "brick": [4, 4, 4], "padded_length": plan.padded_length,
        "padding_tokens": plan.padded_length - plan.sequence_length,
        "plan_fingerprint": plan.fingerprint, "cases": [],
        "scope": "captured layer attention; full generated-video quality is separate",
    }
    if checkpoint is not None:
        checkpoint(result)
    for name, cfg in (
        ("topk50", BrickSparseConfig(sparsity=.50)),
        ("topk65", BrickSparseConfig(sparsity=.65)),
        ("cdf90", BrickSparseConfig(mode="cdf", cdf_threshold=.90)),
    ):
        raw_fn = lambda cfg=cfg: _raw_brick(q, k, v, plan, cfg, scale)
        candidate, actual = _raw_brick(q, k, v, plan, cfg, scale, compute_sparsity=True)
        item = {
            "name": name, "requested_sparsity": cfg.sparsity if cfg.mode == "topk" else None,
            "cdf_threshold": cfg.cdf_threshold if cfg.mode == "cdf" else None,
            "actual_sparsity": actual, "candidate_full_vs_exact": metrics(candidate, exact),
            "candidate_sampled_vs_fp64": metrics(candidate.index_select(2, rows), ref64),
        }
        del candidate
        item["raw_candidate_abba"] = paired_abba(exact_fn, raw_fn, args.rounds, args.warmup)
        item["raw_candidate_memory"] = memory_call(raw_fn)
        # Preserve the actual captured step/block for the default production policy.
        public_fn = lambda cfg=cfg: brick_sparse_sage_attention(
            q, k, v, plan=plan, enabled=True, config=cfg, scale=scale,
            return_info=True, **schedule,
        )
        safe_out, safe_info = public_fn()
        item["strict_default"] = safe_info
        item["strict_default_full_vs_exact"] = metrics(safe_out, exact)
        del safe_out
        item["strict_default_abba"] = paired_abba(exact_fn, public_fn, args.rounds, args.warmup)
        item["strict_default_memory"] = memory_call(public_fn)
        # Keep the production schedule policy. An explicitly labelled midpoint
        # selects its eligible interior solely to evaluate this captured layer;
        # these evaluation indices are not asserted to be capture provenance.
        evaluation_schedule = {
            **schedule, "step_index": schedule["total_steps"] // 2,
            "block_index": schedule["total_blocks"] // 2,
        }
        if cfg.schedule.dense_reason(**evaluation_schedule) is not None:
            raise ValueError("capture schedule has no eligible midpoint for quality evaluation")
        eval_fn = lambda: brick_sparse_sage_attention(
            q, k, v, plan=plan, enabled=True, config=cfg, scale=scale,
            return_info=True, **evaluation_schedule,
        )
        gated, gate_info = eval_fn()
        item["quality_evaluation_schedule"] = {
            "evaluation_only": True, "captured_schedule": schedule,
            "effective_schedule": evaluation_schedule,
            "production_warmup_fraction": cfg.schedule.warmup_fraction,
            "production_boundary_blocks": cfg.schedule.boundary_blocks,
        }
        item["strict_quality_evaluation"] = gate_info
        item["strict_quality_full_vs_exact"] = metrics(gated, exact)
        del gated
        item["strict_quality_abba"] = paired_abba(exact_fn, eval_fn, args.rounds, args.warmup)
        item["strict_quality_memory"] = memory_call(eval_fn)
        item["usable_sparse_speedup_demonstrated"] = bool(
            gate_info.get("path") == "brick_sparse" and gate_info.get("quality_passed") is True
            and item["strict_quality_abba"]["paired_speedup_b_over_a"] > 1
        )
        result["cases"].append(item)
        if checkpoint is not None:
            checkpoint(result)
        print(json.dumps({"brick": name, "sparsity": actual,
                          "raw_speedup": item["raw_candidate_abba"]["paired_speedup_b_over_a"],
                          "default_path": safe_info["path"], "quality_path": gate_info["path"],
                          "quality": gate_info.get("quality")}), flush=True)
    del exact, ref64, plan
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", default="results/v03_attention_bench.json")
    ap.add_argument("--capture", default="results/e2e_v02/h3_capture24/h3_qkv.pt")
    ap.add_argument("--skip-capture", action="store_true")
    ap.add_argument("--skip-synthetic", action="store_true")
    ap.add_argument("--skip-brick", action="store_true")
    ap.add_argument("--sage2", action="store_true", help="also time the existing opt-in Sage2 v4")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--reference-rows", type=int, default=32)
    args = ap.parse_args()
    if args.rounds < 1 or args.warmup < 0 or args.reference_rows < 1:
        ap.error("rounds/reference rows must be positive and warmup nonnegative")
    captured, metadata = None, None
    if not args.skip_capture:
        path = Path(args.capture)
        path = path if path.is_absolute() else ROOT / path
        captured = torch.load(path, map_location="cpu", weights_only=True)
        metadata = validate_capture(captured)
        # Report only validated portable metadata; never copy source-local paths.
        metadata = {key: metadata[key] for key in (
            "schema", "provenance_validated", "video_grid", "prefix_tokens",
            "source_dtypes", "softmax_scale", "source_input_ranges", "schedule",
        )}
        metadata["capture_sha256"] = _sha(path)
        metadata["capture_file"] = path.name
    load_extension()
    torch_rdna2.disable()
    if not torch.cuda.is_available():
        raise RuntimeError("RDNA2 GPU required")
    torch.manual_seed(303)
    loader = loader_metadata()
    report = {
        "schema": "torch_rdna2.attention_benchmark.v03",
        "torch": torch.__version__, "hip": torch.version.hip,
        "device": torch.cuda.get_device_name(0),
        "binary_sha256": {"kernel": loader["kernel_sha256"], "abi3": loader["ext_sha256"]},
        "seed": 303, "rounds": args.rounds, "warmup": args.warmup,
        "timing_scope": "public allocations, conversions, quantization and attention; upload excluded",
        "pairing": "alternating ABBA and BAAB; median of per-round paired medians",
        "memory_scope": "allocated peak above live inputs/reference; subtract final output for temporary estimate",
        "synthetic": [], "run_status": "running",
    }
    out = Path(args.output)
    out = out if out.is_absolute() else ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)

    def save_report():
        temporary = out.with_name(out.name + ".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(out)

    def brick_checkpoint(value):
        report["h3_brick"] = value
        save_report()

    save_report()
    with torch.no_grad():
        if not args.skip_synthetic:
            for causal in (False, True):
                q, k, v = (torch.randn(2, 16, 4096, 128, device="cuda", dtype=torch.float16) for _ in range(3))
                report["synthetic"].append(dense_case(q, k, v, causal, 128 ** -.5, args))
                save_report()
                del q, k, v
        if captured is not None:
            q, k, v = (captured[name].to("cuda") for name in ("q", "k", "v"))
            del captured
            report["h3_capture"] = metadata
            report["h3_dense"] = dense_case(q, k, v, False, metadata["softmax_scale"], args)
            save_report()
            if not args.skip_brick:
                report["h3_brick"] = brick_case(q, k, v, metadata, args, checkpoint=brick_checkpoint)
            del q, k, v
    report["run_status"] = "complete"
    save_report()
    print(json.dumps({"saved": out.name}), flush=True)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
