# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""CLI entrypoint for `python -m torch_rdna2 {doctor,bench}`."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import torch_rdna2


def _time_cuda_ms(fn, warmup: int = 3, iters: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        times.append(ev0.elapsed_time(ev1))
    return float(statistics.median(times))


def cmd_doctor(as_json: bool, *, strict: bool = False) -> int:
    rep = torch_rdna2.doctor_report()
    status = 1 if strict and not rep["miopen_guards"]["ok"] else 0
    if as_json:
        print(json.dumps(rep, indent=2))
        return status
    print(f"torch-rdna2 {torch_rdna2.__version__} | PyTorch {rep['torch_version']} | HIP {rep['hip_version']}")
    print(f"SDPBackend.OVERRIDEABLE: {rep['sdp_overrideable_supported']}")
    print(f"MIOpen gfx1030 guards OK: {rep['miopen_guards']['ok']}")
    if not rep["miopen_guards"]["ok"]:
        for k, v in rep["miopen_guards"]["missing"].items():
            print(f"  WARN: export {k}={v['expected']} (currently {v['actual']!r})")
    for d in rep["devices"]:
        print(
            f"  GPU {d['device_index']}: {d['arch']} tier={d['tier']} "
            f"phys_CU={d['physical_compute_units']} (HIP MP={d['reported_multiprocessors']}, "
            f"verified={bool(d['cu_count_verified'])}) VRAM={d['total_global_bytes'] / (1 << 30):.2f} GiB"
        )
    print(f"librdna2_kernels.so sha256: {rep['artifacts']['kernel_sha256'][:16]}...")
    print(f"_C.abi3.so          sha256: {rep['artifacts']['ext_sha256'][:16]}...")
    return status


def cmd_bench() -> int:
    if not torch.cuda.is_available() or not torch_rdna2.is_rdna2_device(0):
        print("ERROR: No AMD RDNA2 ROCm GPU detected.", file=sys.stderr)
        return 1
    prof = torch_rdna2.device_profile(0)
    print(f"Benchmarking torch-rdna2 {torch_rdna2.__version__} on {prof['arch']} ({prof['tier']}, {prof['physical_compute_units']} CU)")
    torch.manual_seed(0)

    # 1. SDPA D=128 NC & Causal
    for label, B, H, S, D, causal in [
        ("SDPA D=128 4096 NC", 2, 16, 4096, 128, False),
        ("SDPA D=128 4096 Causal", 2, 16, 4096, 128, True),
        ("SDPA D=64  4096 NC", 2, 16, 4096, 64, False),
    ]:
        q = torch.randn(B, H, S, D, device="cuda", dtype=torch.float16)
        k = torch.randn(B, H, S, D, device="cuda", dtype=torch.float16)
        v = torch.randn(B, H, S, D, device="cuda", dtype=torch.float16)
        flops = 4.0 * B * H * S * S * D * (0.5 if causal else 1.0)
        with sdpa_kernel(SDPBackend.MATH):
            ms_math = _time_cuda_ms(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal), 2, 5)
        with torch_rdna2.enabled(miopen_guards="ignore"):
            ms_ours = _time_cuda_ms(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal), 3, 10)
        tfs = flops / (ms_ours * 1e-3) / 1e12
        print(f"  {label:24s}: math={ms_math:7.2f} ms | torch-rdna2={ms_ours:6.2f} ms ({ms_math / ms_ours:5.2f}x, {tfs:5.2f} TF/s)")
        del q, k, v

    # 2. INT8 GEMM (4800 x 7168 x 5376, H3 to_out)
    M, N, K = 4800, 7168, 5376
    a = torch.randint(-127, 128, (M, K), device="cuda", dtype=torch.int8)
    b = torch.randint(-127, 128, (N, K), device="cuda", dtype=torch.int8)
    sa = torch.ones((M,), device="cuda", dtype=torch.float32) * 0.01
    sb = torch.ones((N,), device="cuda", dtype=torch.float32) * 0.01
    ms_g = _time_cuda_ms(lambda: torch_rdna2.int8_gemm_dequant(a, b, sa, sb), 3, 10)
    tops = (2.0 * M * N * K) / (ms_g * 1e-3) / 1e12
    print(f"  {'INT8 GEMM 4800x7168x5376':24s}: torch-rdna2={ms_g:6.2f} ms ({tops:5.2f} TOPS)")
    del a, b, sa, sb
    torch.cuda.empty_cache()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="torch-rdna2")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_doc = sub.add_parser("doctor", help="Inspect RDNA2 tier, ABI, and MIOpen guards")
    p_doc.add_argument("--json", action="store_true")
    p_doc.add_argument(
        "--strict", action="store_true",
        help="Exit 1 after printing the report if the MIOpen environment guard check fails",
    )
    sub.add_parser("bench", help="Run quick reproducible RDNA2 benchmark")
    args = ap.parse_args(argv)
    if args.cmd == "doctor":
        return cmd_doctor(args.json, strict=args.strict)
    if args.cmd == "bench":
        return cmd_bench()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
