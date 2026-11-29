#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Real H3 packed-GGUF ABBA and Q8_1 accuracy on the final production binary.

Use run_guarded_v03.py. Existing read-only model/dequant dependencies are imported,
never copied. Timings include fresh activation quantization and exclude no weight
dequantization from the reference. Paths are supplied by arguments/environment.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import gguf
import numpy as np
import torch
import torch.nn.functional as F

from bench_gguf_w4a8_baseline_v03 import (
    PRIVATE_PATH_RE, _error_metrics, _extract_exact_gguf_subblocks32,
    _find_gguf_tensor, _inspect_captured_h3_qkv_stats, _load_external_dequant_module,
    _logical_2d_shape, _quantize_q8_1_blocks, _w4a8_q8_1_exact_gemm_oracle,
)
from torch_rdna2.gguf import gguf_linear, quantize_q8_1
from v02_bench_common import binary_proof, paired_abba, target_path

DEFAULT_LAYERS = ("blocks.0.attn.qkv_proj.weight", "blocks.0.attn.out_proj.weight",
                  "blocks.0.mlp.fc1.weight", "blocks.0.mlp.fc2.weight")


def save(path, report):
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if PRIVATE_PATH_RE.search(text):
        raise RuntimeError("refusing private path in public benchmark evidence")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def time_one(fn, warmup=2, iterations=7):
    for _ in range(warmup):
        result = fn()
        del result
    torch.cuda.synchronize()
    samples = []
    for _ in range(iterations):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        result = fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(float(start.elapsed_time(end)))
        del result
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def peak_bytes(fn):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    output = result.numel() * result.element_size()
    del result
    return {"delta_peak_bytes": peak, "output_bytes": output,
            "temporary_peak_bytes_including_activation_q8": max(0, peak - output)}


def accuracy_suite(raw, kind, shape, dequant, act_std, real_slice, rows):
    n, k = shape
    wref = dequant.dequantize(raw, kind, shape, dtype=torch.float32).float()
    qi, dw, mw = _extract_exact_gguf_subblocks32(raw, kind, shape)
    reconstructed = (qi.float() * dw.unsqueeze(-1) - mw.unsqueeze(-1)).reshape(n, k)
    parser_error = float((reconstructed - wref).abs().max())
    del reconstructed
    torch.manual_seed(20261129)
    normal = torch.randn((rows, k), device="cuda", dtype=torch.float32) * act_std
    outlier = normal.clone()
    columns = torch.arange(0, min(k, 512), 16, device="cuda")
    outlier[:, columns] *= 35.0
    outlier[::32, :8] = torch.linspace(-185.0, 195.0, 8, device="cuda")
    impulse = normal[:128].clone()
    impulse[0, 0] = 80000.0
    if rows > 1:
        impulse[1, 1] = -80000.0
    extreme = normal[:128].clone()
    extreme[0, :32] = 80000.0
    if rows > 1:
        extreme[1, 32:64] = -75000.0
    regimes = [("normal", normal, 0.006), ("outlier", outlier, 0.012),
               ("isolated_impulse", impulse, None), ("extreme", extreme, None)]
    if real_slice is not None and k == real_slice.shape[-1]:
        regimes.append(("real_h3_v", real_slice[:rows].cuda().float(), 0.006))
    results = {}
    passed = parser_error <= 1e-5
    for label, x, max_nrmse in regimes:
        qref, dref, sref = _quantize_q8_1_blocks(x)
        q, metadata = quantize_q8_1(x)
        metadata_error = float((metadata - torch.stack((dref, sref), dim=-1)).abs().max())
        quant_exact = bool(torch.equal(q.reshape_as(qref), qref))
        metadata_ok = bool(torch.allclose(metadata, torch.stack((dref, sref), dim=-1), rtol=2e-6, atol=2e-6))
        candidate = gguf_linear(x, raw, kind.name, shape, out_dtype=torch.float32)
        deterministic = bool(torch.equal(candidate, gguf_linear(x, raw, kind.name, shape, out_dtype=torch.float32)))
        reference = F.linear(x, wref)
        oracle = _w4a8_q8_1_exact_gemm_oracle(x, qi, dw, mw, n_chunk=256)
        quality = _error_metrics(candidate, reference)
        arithmetic = _error_metrics(candidate, oracle)
        oracle_quality = _error_metrics(oracle, reference)
        if label == "isolated_impulse":
            quality_pass = quality["finite"] and quality["nrmse"] <= oracle_quality["nrmse"] + 2e-6
        else:
            quality_pass = quality["finite"] and (quality["snr_db"] >= 85.0 if label == "extreme"
                                                 else quality["nrmse"] <= max_nrmse)
        arithmetic_pass = arithmetic["finite"] and arithmetic["nrmse"] <= 2e-5
        gate = bool(quality_pass and arithmetic_pass and deterministic and quant_exact and metadata_ok)
        results[label] = {
            "rows": x.shape[0], "activation_abs_max": float(x.abs().max()),
            "vs_fp32_original": quality, "vs_q8_1_oracle": arithmetic,
            "q8_1_oracle_vs_fp32_original": oracle_quality,
            "bitwise_repeat": deterministic, "activation_codes_match_oracle": quant_exact,
            "metadata_dtype": str(metadata.dtype), "metadata_max_abs_error": metadata_error,
            "metadata_matches_oracle": metadata_ok,
            "accuracy_gate_passed": gate,
        }
        passed = passed and gate
        del qref, dref, sref, q, metadata, candidate, reference, oracle
    del wref, qi, dw, mw, normal, outlier, impulse, extreme, regimes
    gc.collect()
    torch.cuda.empty_cache()
    return {"parser_max_abs_vs_eager_fp32": parser_error, "regimes": results,
            "accuracy_gate_passed": bool(passed),
            "oracle_note": "Per-32 integer dots are exact; FP32 reduction order differs. Numerical parity and repeated-kernel bitwise determinism are separate gates."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--q4-gguf", type=Path, default=os.environ.get("TORCH_RDNA2_Q4_GGUF"))
    parser.add_argument("--q5-gguf", type=Path, default=os.environ.get("TORCH_RDNA2_Q5_GGUF"))
    parser.add_argument("--dequant-py", type=Path, default=os.environ.get("TORCH_RDNA2_DEQUANT_PY"))
    parser.add_argument("--captured-qkv", type=Path, default=os.environ.get("TORCH_RDNA2_CAPTURED_QKV"))
    parser.add_argument("--out", type=Path, default=ROOT / "results/v03_gguf_bench.json")
    parser.add_argument("--m-sizes", type=int, nargs="+", default=[4800, 16200])
    parser.add_argument("--layers", nargs="+", default=list(DEFAULT_LAYERS))
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--oracle-m", type=int, default=128)
    parser.add_argument("--skip-accuracy", action="store_true")
    parser.add_argument("--skip-fp16", action="store_true")
    args = parser.parse_args()
    if not args.q4_gguf and not args.q5_gguf:
        parser.error("at least one real GGUF checkpoint is required")
    if args.dequant_py is None:
        parser.error("--dequant-py or TORCH_RDNA2_DEQUANT_PY is required")
    if min(args.m_sizes + [args.rounds, args.iterations, args.oracle_m]) <= 0 or args.warmup < 0:
        parser.error("sizes, rounds and iterations must be positive")
    out = target_path(args.out)
    if out.exists():
        parser.error("output already exists; choose a distinct artifact to preserve evidence")
    guards = ("MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1", "MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53")
    if any(os.environ.get(key) != "0" for key in guards) or os.environ.get("PYTHONDONTWRITEBYTECODE") != "1":
        raise RuntimeError("run through run_guarded_v03.py with both MIOpen guards")
    if not torch.cuda.is_available():
        raise RuntimeError("RDNA2 ROCm required")
    calibration, real_slice = _inspect_captured_h3_qkv_stats(args.captured_qkv)
    act_std = calibration["v_std"] if calibration else 2.444399
    dequant = _load_external_dequant_module(args.dequant_py)
    proof = binary_proof()
    report = {"schema": "torch_rdna2.v03.gguf_fused.v1",
              "torch": torch.__version__, "hip": torch.version.hip,
              "device": torch.cuda.get_device_name(),
              "binary_sha256": proof, "calibration": calibration,
              "timing": "CUDA-event ABBA/BAAB, eager dequant baseline vs quantize+fused GEMM",
              "rounds": args.rounds, "iterations": args.iterations,
              "warmup": args.warmup, "oracle_rows": args.oracle_m,
              "accuracy_requested": not args.skip_accuracy, "layers": [],
              "note": "Real checkpoint layer replay. Activation timing inputs are seeded synthetic; real H3 V is a separate accuracy regime. This is not full-model E2E."}
    start_wall = time.perf_counter()
    all_accuracy = not args.skip_accuracy
    for checkpoint in (args.q4_gguf, args.q5_gguf):
        if checkpoint is None:
            continue
        reader = gguf.GGUFReader(str(checkpoint), mode="r")
        for key in args.layers:
            tensor = _find_gguf_tensor(reader, key)
            shape = _logical_2d_shape(reader, tensor)
            n, k = shape
            kind = tensor.tensor_type
            if kind.name not in ("Q4_0", "Q5_K"):
                raise RuntimeError("baseline exact helper only covers Q4_0/Q5_K")
            raw = torch.from_numpy(np.array(tensor.data, copy=True)).to(device="cuda", dtype=torch.uint8).contiguous()
            row = {"checkpoint_name": checkpoint.name, "tensor_key": key, "quant_type": kind.name,
                   "shape_NK": list(shape), "source_tensor_sha256": hashlib.sha256(memoryview(tensor.data).cast("B")).hexdigest(),
                   "compressed_weight_bytes": raw.numel(), "timings": []}
            if not args.skip_accuracy:
                row["accuracy"] = accuracy_suite(raw, kind, shape, dequant, act_std, real_slice, args.oracle_m)
                all_accuracy = all_accuracy and row["accuracy"]["accuracy_gate_passed"]
            for m in args.m_sizes:
                torch.manual_seed(20261129)
                x = torch.randn((m, k), device="cuda", dtype=torch.float32) * act_std
                def candidate():
                    return gguf_linear(x, raw, kind.name, shape, out_dtype=torch.float32)
                def fp32():
                    w = dequant.dequantize(raw, kind, shape, dtype=None).float()
                    return F.linear(x, w)
                def fp16():
                    w = dequant.dequantize(raw, kind, shape, dtype=torch.float16).half()
                    return F.linear(x.half(), w)
                pair = paired_abba(fp32, candidate, rounds=args.rounds,
                                   iterations=args.iterations, warmup=args.warmup)
                ops = 2.0 * m * n * k
                peak = peak_bytes(candidate)
                entry = {"M": m, "N": n, "K": k, "operations": int(ops),
                         "candidate_output_dtype": "float32",
                         "fp32_ABBA": pair, "speedup_vs_fp32": pair["a_median_ms"] / pair["b_median_ms"],
                         "candidate_tops": ops / (pair["b_median_ms"] * 1e9),
                         "activation_quantizer": time_one(lambda: quantize_q8_1(x)),
                         "peak": peak, "activation_q8_payload_bytes": m * k * 5 // 4,
                         "full_dequant_weight_buffer_bytes": 0,
                         "weight_buffer_evidence": "API retains raw packed weight; no unpacked full-weight allocation. Peak includes activation quantization and output allocator rounding."}
                if not args.skip_fp16:
                    hp = paired_abba(fp16, candidate, rounds=args.rounds,
                                     iterations=args.iterations, warmup=args.warmup)
                    entry["fp16_ABBA"] = hp
                    entry["fp16_reference_output_dtype"] = "float16"
                    entry["speedup_vs_fp16"] = hp["a_median_ms"] / hp["b_median_ms"]
                row["timings"].append(entry)
                print(json.dumps({"tensor": key, "type": kind.name, "M": m,
                                  "tops": entry["candidate_tops"],
                                  "speedup_fp32": entry["speedup_vs_fp32"]}), flush=True)
                del x
                gc.collect()
                torch.cuda.empty_cache()
            report["layers"].append(row)
            report["elapsed_wall_s"] = time.perf_counter() - start_wall
            report["binaries_unchanged"] = binary_proof() == proof
            report["all_accuracy_gates_passed"] = all_accuracy
            save(out, report)
            del raw
            gc.collect()
            torch.cuda.empty_cache()
        del reader
    report["elapsed_wall_s"] = time.perf_counter() - start_wall
    report["binaries_unchanged"] = binary_proof() == proof
    report["all_accuracy_gates_passed"] = all_accuracy
    save(out, report)
    if not report["binaries_unchanged"]:
        raise RuntimeError("binary pair changed during benchmark")
    if not args.skip_accuracy and not all_accuracy:
        raise RuntimeError("GGUF accuracy gate failed; raw evidence retained")
    print(json.dumps({"artifact": str(out.relative_to(ROOT)), "layers": len(report["layers"]),
                      "all_accuracy_gates_passed": all_accuracy}), flush=True)


if __name__ == "__main__":
    main()
