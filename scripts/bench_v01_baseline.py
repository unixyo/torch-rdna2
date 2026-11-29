#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Reproducible paired ABBA baseline benchmark for torch-rdna2 v0.1.0.

Measures:
  1. Attention Head-to-Head (torch-rdna2 vs optional read-only 2kiss ref vs PyTorch MATH)
     across D=128 (NC, Qwen BSHD, Causal, 4:1 GQA, Anima Self/Cross),
     D=64 (Idol 12294, Roformer single-tile 9208x1x62), and PoPE 128/64.
  2. FA2 Backward via official SDPBackend.OVERRIDEABLE (F+B & VRAM vs MATH SDPA).
  3. MiniMax H3 INT8 GEMM + Unlimited-K BF16 ConvRot256 (K=5376 to_out & K=14336 mlp.fc2).
  4. Real 12-Layer Transformer + LoRA Training Step (SDPA + RMSNorm + SwiGLU + ExactFP64AdamW).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import torch_rdna2


def _measure_single_ms(fn, iters: int = 8) -> float:
    times = []
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1))
    return float(statistics.median(times))


def abba_compare(fn_a, fn_b, blocks: int = 4, iters: int = 6) -> tuple[float, float]:
    # Warmup both arms
    for _ in range(3):
        fn_a()
        fn_b()
    torch.cuda.synchronize()
    ta, tb = [], []
    for blk in range(blocks):
        if blk % 2 == 0:
            ta.append(_measure_single_ms(fn_a, iters))
            tb.append(_measure_single_ms(fn_b, iters))
        else:
            tb.append(_measure_single_ms(fn_b, iters))
            ta.append(_measure_single_ms(fn_a, iters))
    return float(statistics.median(ta)), float(statistics.median(tb))


def measure_delta_vram_mib(fn) -> float:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del out
    return round((peak - base) / (1024 * 1024), 2)


def run_attention_suite(twokiss_mod) -> list[dict]:
    print("\n=== 1. Attention Forward Head-to-Head (Paired ABBA, FP16) ===")
    rows = []
    cases = [
        ("D128_4096_NC", 2, 16, 16, 4096, 4096, 128, False, False),
        ("D128_Qwen_BSHD", 1, 24, 24, 2400, 4964, 128, False, True),
        ("D128_4096_Causal", 2, 16, 16, 4096, 4096, 128, True, False),
        ("D128_4096_GQA4_Causal", 2, 32, 8, 4096, 4096, 128, True, False),
        ("D128_Anima_1024_Self_BSHD", 2, 16, 16, 4096, 4096, 128, False, True),
        ("D128_Anima_1024_Cross", 2, 16, 16, 4096, 256, 128, False, False),
        ("D64_Idol_12294_NC", 1, 12, 12, 12294, 12294, 64, False, False),
        ("D64_Roformer_SingleTile_9208", 9208, 1, 1, 62, 62, 64, False, False),
    ]
    for name, B, Hq, Hk, NQ, NK, D, causal, bshd in cases:
        torch.manual_seed(0)
        if bshd:
            q = torch.randn(B, NQ, Hq, D, device="cuda", dtype=torch.float16).transpose(1, 2)
            k = torch.randn(B, NK, Hk, D, device="cuda", dtype=torch.float16).transpose(1, 2)
            v = torch.randn(B, NK, Hk, D, device="cuda", dtype=torch.float16).transpose(1, 2)
        else:
            q = torch.randn(B, Hq, NQ, D, device="cuda", dtype=torch.float16)
            k = torch.randn(B, Hk, NK, D, device="cuda", dtype=torch.float16)
            v = torch.randn(B, Hk, NK, D, device="cuda", dtype=torch.float16)
        sc = 1.0 / math.sqrt(D)
        flops = 4.0 * B * Hq * NQ * NK * D * (0.5 if causal else 1.0)

        fn_ours = lambda: torch_rdna2.flash_attention(q, k, v, is_causal=causal, scale=sc)
        vram_ours = measure_delta_vram_mib(fn_ours)

        # Compare vs PyTorch MATH (skip OOM shapes like Idol 12294)
        ms_math = None
        if NQ * NK * B * Hq <= 2 * 32 * 4096 * 4096:
            try:
                def fn_math():
                    with sdpa_kernel(SDPBackend.MATH):
                        return F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=sc, enable_gqa=(Hq != Hk))
                ms_ours_m, ms_math = abba_compare(fn_ours, fn_math, blocks=4, iters=5)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                ms_math = None
                ms_ours_m = _measure_single_ms(fn_ours, 8)
        else:
            for _ in range(3):
                fn_ours()
            torch.cuda.synchronize()
            ms_ours_m = _measure_single_ms(fn_ours, 8)

        ms_2kiss = None
        ms_ours_2k = ms_ours_m
        vram_2kiss = None
        if twokiss_mod is not None:
            fn_2k = lambda: twokiss_mod.twokiss_fwd_batched_nolse(q, k, v, sc, causal)
            vram_2kiss = measure_delta_vram_mib(fn_2k)
            ms_ours_2k, ms_2kiss = abba_compare(fn_ours, fn_2k, blocks=4, iters=6)

        tfs_ours = flops / (ms_ours_2k * 1e-3) / 1e12
        tfs_2k = (flops / (ms_2kiss * 1e-3) / 1e12) if ms_2kiss else None
        rec = {
            "case": name,
            "ours_ms": round(ms_ours_2k, 3),
            "ours_tfs": round(tfs_ours, 2),
            "ours_dvram_mib": vram_ours,
            "math_ms": round(ms_math, 3) if ms_math else "OOM/skip",
            "speedup_vs_math": round(ms_math / ms_ours_m, 2) if ms_math else None,
            "twokiss_ms": round(ms_2kiss, 3) if ms_2kiss else None,
            "twokiss_tfs": round(tfs_2k, 2) if tfs_2k else None,
            "twokiss_dvram_mib": vram_2kiss,
            "ratio_ours_vs_2kiss": round(ms_2kiss / ms_ours_2k, 3) if ms_2kiss else None,
        }
        rows.append(rec)
        print(
            f"  {name:28s}: ours={rec['ours_ms']:6.3f}ms ({rec['ours_tfs']:5.2f} TF/s, {rec['ours_dvram_mib']:6.1f}MiB) "
            f"| 2kiss={str(rec['twokiss_ms']):>7s}ms ({str(rec['twokiss_tfs']):>5s} TF/s, ratio={rec['ratio_ours_vs_2kiss']}) "
            f"| math={str(rec['math_ms']):>8s}ms ({rec['speedup_vs_math']}x)"
        )
        del q, k, v
        torch.cuda.empty_cache()

    # PoPE asymmetric 128/64
    q = torch.randn(496, 1, 1151, 128, device="cuda", dtype=torch.float16)
    k = torch.randn(496, 1, 1151, 128, device="cuda", dtype=torch.float16)
    v = torch.randn(496, 1, 1151, 64, device="cuda", dtype=torch.float16)
    fn_pope = lambda: torch_rdna2.pope_attention(q, k, v)
    vram_p = measure_delta_vram_mib(fn_pope)
    for _ in range(3):
        fn_pope()
    torch.cuda.synchronize()
    ms_p = _measure_single_ms(fn_pope, 8)
    rec_p = {"case": "PoPE_496x1x1151_128qk_64v", "ours_ms": round(ms_p, 3), "ours_dvram_mib": vram_p}
    rows.append(rec_p)
    print(f"  {'PoPE_496x1x1151_128qk_64v':28s}: ours={rec_p['ours_ms']:6.3f}ms ({rec_p['ours_dvram_mib']:6.1f}MiB)")
    del q, k, v
    torch.cuda.empty_cache()
    return rows


def run_backward_suite() -> list[dict]:
    print("\n=== 2. Official SDPBackend.OVERRIDEABLE Flash Fwd+Bwd vs MATH SDPA ===")
    rows = []
    for name, B, H, S, D, causal in [
        ("FA2_FB_D64_4096_Causal", 2, 16, 4096, 64, True),
        ("FA2_FB_D128_4096_Causal", 2, 16, 4096, 128, True),
    ]:
        torch.manual_seed(0)
        q0 = torch.randn(B, H, S, D, device="cuda", dtype=torch.float16) * 0.4
        k0 = torch.randn(B, H, S, D, device="cuda", dtype=torch.float16) * 0.4
        v0 = torch.randn(B, H, S, D, device="cuda", dtype=torch.float16) * 0.4
        do = torch.randn_like(q0) * 0.4

        def step_math():
            q, k, v = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
            with sdpa_kernel(SDPBackend.MATH):
                o = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
            o.backward(do)

        def step_ours():
            q, k, v = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
            with torch_rdna2.enabled(miopen_guards="ignore"):
                o = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
                o.backward(do)

        torch.cuda.reset_peak_memory_stats()
        step_math()
        torch.cuda.synchronize()
        peak_math = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)

        torch.cuda.reset_peak_memory_stats()
        step_ours()
        torch.cuda.synchronize()
        peak_ours = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)

        ms_ours, ms_math = abba_compare(step_ours, step_math, blocks=4, iters=4)
        rec = {
            "case": name,
            "ours_ms": round(ms_ours, 3),
            "math_ms": round(ms_math, 3),
            "speedup": round(ms_math / ms_ours, 2),
            "ours_peak_mib": peak_ours,
            "math_peak_mib": peak_math,
        }
        rows.append(rec)
        print(
            f"  {name:28s}: ours={rec['ours_ms']:6.2f}ms ({rec['ours_peak_mib']:6.1f}MiB) "
            f"| math={rec['math_ms']:6.2f}ms ({rec['math_peak_mib']:6.1f}MiB) -> {rec['speedup']:.2f}x"
        )
        del q0, k0, v0, do
        torch.cuda.empty_cache()
    return rows


def run_h3_int8_suite() -> list[dict]:
    print("\n=== 3. MiniMax H3 INT8 Linear (Unlimited-K BF16 ConvRot256 + 0-ULP INT8 GEMM) ===")
    rows = []
    for name, M, K, N in [
        ("H3_to_out_BF16_4800x5376x7168", 4800, 5376, 7168),
        ("H3_mlp_fc2_BF16_4800x14336x5376", 4800, 14336, 5376),
    ]:
        torch.manual_seed(0)
        x_bf16 = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.5
        w_i8 = torch.randint(-127, 128, (N, K), device="cuda", dtype=torch.int8)
        w_sc = torch.ones((N,), device="cuda", dtype=torch.float32) * 0.01
        w_bf16 = (w_i8.to(torch.float32) * w_sc.unsqueeze(1)).to(torch.bfloat16)

        def fn_ours():
            xq, xsc = torch_rdna2.convrot256_quant(x_bf16, act_mode="none", do_convrot=True)
            return torch_rdna2.int8_gemm_dequant(xq, w_i8, xsc, w_sc, out_dtype=torch.bfloat16)

        def fn_bf16_linear():
            return F.linear(x_bf16, w_bf16)

        ms_ours, ms_base = abba_compare(fn_ours, fn_bf16_linear, blocks=4, iters=6)
        # Pure GEMM TOPS
        xq0, xsc0 = torch_rdna2.convrot256_quant(x_bf16, act_mode="none", do_convrot=True)
        for _ in range(3):
            torch_rdna2.int8_gemm_dequant(xq0, w_i8, xsc0, w_sc, out_dtype=torch.float32)
        torch.cuda.synchronize()
        ms_gemm = _measure_single_ms(lambda: torch_rdna2.int8_gemm_dequant(xq0, w_i8, xsc0, w_sc, out_dtype=torch.float32), 8)
        tops = (2.0 * M * N * K) / (ms_gemm * 1e-3) / 1e12
        rec = {
            "case": name,
            "ours_e2e_ms": round(ms_ours, 3),
            "bf16_linear_ms": round(ms_base, 3),
            "speedup_vs_bf16": round(ms_base / ms_ours, 2),
            "pure_gemm_ms": round(ms_gemm, 3),
            "pure_gemm_tops": round(tops, 2),
        }
        rows.append(rec)
        print(
            f"  {name:34s}: ours={rec['ours_e2e_ms']:6.3f}ms | bf16_linear={rec['bf16_linear_ms']:6.3f}ms "
            f"({rec['speedup_vs_bf16']:.2f}x) | pure_gemm={rec['pure_gemm_ms']:6.3f}ms ({rec['pure_gemm_tops']:.2f} TOPS)"
        )
        del x_bf16, w_i8, w_sc, w_bf16, xq0, xsc0
        torch.cuda.empty_cache()
    return rows


def run_lora_train_smoke() -> dict:
    print("\n=== 4. 12-Layer Transformer + LoRA Training Step (B=1, S=2048, D_model=1024, H=16, D=64) ===")
    torch.manual_seed(0)
    B, S, Dm, H, D = 1, 2048, 1024, 16, 64

    class Block(nn.Module):
        def __init__(self, use_ours: bool):
            super().__init__()
            self.use_ours = use_ours
            self.n1 = nn.Parameter(torch.ones(Dm, dtype=torch.float16))
            self.qkv = nn.Linear(Dm, 3 * Dm, bias=False, dtype=torch.float16)
            self.proj = nn.Linear(Dm, Dm, bias=False, dtype=torch.float16)
            self.n2 = nn.Parameter(torch.ones(Dm, dtype=torch.float16))
            self.w12 = nn.Linear(Dm, 4 * Dm, bias=False, dtype=torch.float16)
            self.w3 = nn.Linear(2 * Dm, Dm, bias=False, dtype=torch.float16)
            # LoRA adapter (FP32 master params)
            self.lora_a = nn.Parameter(torch.randn(Dm, 16, dtype=torch.float32) * 0.02)
            self.lora_b = nn.Parameter(torch.zeros(16, Dm, dtype=torch.float32))

        def forward(self, x):
            if self.use_ours:
                h = torch_rdna2.rmsnorm(x, self.n1)
            else:
                hf = x.float()
                h = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6)).half() * self.n1
            qkv = self.qkv(h).view(B, S, 3, H, D)
            q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, S, Dm)
            x = x + self.proj(a) + ((h.float() @ self.lora_a) @ self.lora_b).half()
            if self.use_ours:
                h2 = torch_rdna2.rmsnorm(x, self.n2)
                ff = self.w3(torch_rdna2.swiglu(self.w12(h2)))
            else:
                hf2 = x.float()
                h2 = (hf2 * torch.rsqrt(hf2.pow(2).mean(-1, keepdim=True) + 1e-6)).half() * self.n2
                g, u = self.w12(h2).chunk(2, dim=-1)
                ff = self.w3(F.silu(g) * u)
            return x + ff

    def build_model(use_ours: bool):
        layers = nn.ModuleList([Block(use_ours) for _ in range(12)]).cuda()
        lora_params = []
        for blk in layers:
            for p in blk.parameters():
                p.requires_grad_(False)
            blk.lora_a.requires_grad_(True)
            blk.lora_b.requires_grad_(True)
            lora_params.extend([blk.lora_a, blk.lora_b])
        return layers, lora_params

    x_in = torch.randn(B, S, Dm, device="cuda", dtype=torch.float16) * 0.2

    m_base, p_base = build_model(False)
    opt_base = torch.optim.AdamW(p_base, lr=1e-4)

    def step_base():
        opt_base.zero_grad(set_to_none=True)
        with sdpa_kernel(SDPBackend.MATH):
            y = x_in
            for blk in m_base:
                y = blk(y)
            loss = y.float().pow(2).mean()
        loss.backward()
        opt_base.step()

    torch.cuda.reset_peak_memory_stats()
    step_base()
    torch.cuda.synchronize()
    peak_base = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    ms_base = _measure_single_ms(step_base, 5)
    del m_base, p_base, opt_base
    torch.cuda.empty_cache()

    m_ours, p_ours = build_model(True)
    opt_ours = torch_rdna2.ExactFP64AdamW(p_ours, lr=1e-4)

    def step_ours():
        opt_ours.zero_grad(set_to_none=True)
        with torch_rdna2.enabled(miopen_guards="ignore"):
            y = x_in
            for blk in m_ours:
                y = blk(y)
            loss = y.float().pow(2).mean()
            loss.backward()
        opt_ours.step()

    torch.cuda.reset_peak_memory_stats()
    step_ours()
    torch.cuda.synchronize()
    peak_ours = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    ms_ours = _measure_single_ms(step_ours, 5)
    finite_grads = all(torch.isfinite(p.grad).all().item() for p in p_ours if p.grad is not None)
    del m_ours, p_ours, opt_ours, x_in
    torch.cuda.empty_cache()

    rec = {
        "ours_step_ms": round(ms_ours, 2),
        "math_step_ms": round(ms_base, 2),
        "speedup": round(ms_base / ms_ours, 2),
        "ours_peak_mib": peak_ours,
        "math_peak_mib": peak_base,
        "vram_saved_mib": round(peak_base - peak_ours, 1),
        "finite_grads": finite_grads,
    }
    print(
        f"  12L LoRA S=2048: ours={rec['ours_step_ms']:.2f}ms ({rec['ours_peak_mib']:.1f}MiB) "
        f"| math={rec['math_step_ms']:.2f}ms ({rec['math_peak_mib']:.1f}MiB) "
        f"-> {rec['speedup']:.2f}x, -{rec['vram_saved_mib']:.1f} MiB VRAM, finite={finite_grads}"
    )
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--twokiss-dir", default=None, help="Optional read-only dir containing attn_bench_shims")
    ap.add_argument("--out", default=str(ROOT / "results" / "v01_baseline_bench.json"))
    args = ap.parse_args()

    twokiss_mod = None
    if args.twokiss_dir:
        sys.path.insert(0, args.twokiss_dir)
        try:
            import attn_bench_shims as twokiss_mod  # type: ignore[import-not-found]
        except Exception as e:
            print(f"[warn] Could not load optional 2kiss reference shim: {e}")

    data = {
        "torch_version": torch.__version__,
        "hip_version": torch.version.hip,
        "device": torch_rdna2.device_profile(0),
        "attention_fwd": run_attention_suite(twokiss_mod),
        "attention_fb_overrideable": run_backward_suite(),
        "h3_int8_linear": run_h3_int8_suite(),
        "lora_train_12l": run_lora_train_smoke(),
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"\n[bench] Wrote {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
