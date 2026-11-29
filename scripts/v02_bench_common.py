#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Shared measurements for v0.2 benchmarks. No GPU is initialized by importing this file."""
from __future__ import annotations
import hashlib, json, math, statistics, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def target_path(path):
    p = Path(path).resolve()
    if not p.is_relative_to(ROOT):
        raise ValueError(f"Output must be inside {ROOT}: {p}")
    return p

def binary_proof():
    names = ("python/torch_rdna2/_C.abi3.so", "python/torch_rdna2/_lib/librdna2_kernels.so")
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}

def save_json(path, data):
    p = target_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")

def tensor_sha(t):
    return hashlib.sha256(t.detach().contiguous().cpu().view(__import__("torch").uint8).numpy().tobytes()).hexdigest()

def errors(out, ref):
    import torch
    a, b = out.detach().double().cpu(), ref.detach().double().cpu()
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    if not finite:
        return {"finite": False}
    d = a - b
    mse = float(d.square().mean())
    rms = float(b.square().mean().sqrt())
    rmse = math.sqrt(mse)
    return {"finite": True, "rmse": rmse, "nrmse": rmse / max(rms, 1e-30),
            "max_abs": float(d.abs().max()), "snr_db": 300.0 if rmse == 0 else 20 * math.log10(max(rms, 1e-30) / rmse),
            "psnr_unit_db": 300.0 if mse == 0 else -10 * math.log10(mse),
            "bit_equal": tensor_sha(out) == tensor_sha(ref)}

def measure(fn, iterations=1):
    import torch
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iterations):
        result = fn()
    b.record()
    torch.cuda.synchronize()
    return float(a.elapsed_time(b) / iterations), result

def paired_abba(a, b, rounds=2, iterations=3, warmup=2):
    """Retain every sample from alternating ABBA and BAAB blocks."""
    for _ in range(warmup):
        a(); b()
    rows, ta, tb = [], [], []
    for block in range(rounds):
        order = "ABBA" if block % 2 == 0 else "BAAB"
        for arm in order:
            ms, result = measure(a if arm == "A" else b, iterations)
            del result
            (ta if arm == "A" else tb).append(ms)
            rows.append({"block": block, "arm": arm, "ms": ms})
    ma, mb = statistics.median(ta), statistics.median(tb)
    return {"a_median_ms": ma, "b_median_ms": mb, "b_over_a": mb / ma,
            "raw": rows, "rounds": rounds, "iterations": iterations, "warmup": warmup}

def paired_wall_abba(a, b, rounds=1):
    """Synchronized end-to-end wall time, including host overlap-add work."""
    import torch
    rows, ta, tb = [], [], []
    for block in range(rounds):
        for arm in ("ABBA" if block % 2 == 0 else "BAAB"):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            result = (a if arm == "A" else b)()
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000
            del result
            (ta if arm == "A" else tb).append(ms)
            rows.append({"block": block, "arm": arm, "ms": ms})
    ma, mb = statistics.median(ta), statistics.median(tb)
    return {"a_median_ms": ma, "b_median_ms": mb, "b_over_a": mb / ma,
            "raw": rows, "rounds": rounds, "iterations": 1,
            "timer": "synchronized perf_counter wall"}

def delta_vram(fn):
    import torch
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    result = (torch.cuda.max_memory_allocated() - base) / 1048576
    del out
    return result
