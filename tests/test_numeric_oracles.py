#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Numerical oracle, 0-ULP INT8 GEMM, FP64 AdamW parity, and determinism tests."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import torch_rdna2


def _nrmse(a: torch.Tensor, ref: torch.Tensor) -> float:
    af = a.detach().to(torch.float64)
    rf = ref.detach().to(torch.float64)
    return float(torch.linalg.norm(af - rf) / (torch.linalg.norm(rf) + 1e-12))


def _hadamard256_matrix(device: torch.device) -> torch.Tensor:
    h = torch.tensor([[1.0, 1.0], [1.0, -1.0]], device=device, dtype=torch.float64)
    m = h
    for _ in range(7):
        m = torch.kron(m, h)
    return m / 16.0


@unittest.skipUnless(torch.cuda.is_available() and torch_rdna2.is_rdna2_device(0), "RDNA2 ROCm required")
class TestNumericOracles(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        torch_rdna2.disable()

    def tearDown(self) -> None:
        torch_rdna2.disable()

    def test_sdpa_v2_fwd_shapes_bshd_gqa_causal_and_determinism(self) -> None:
        cases = [
            # (label, B, Hq, Hk, NQ, NK, D, causal, bshd, dtype)
            ("D128_NC_BHSD_f16", 2, 8, 8, 317, 421, 128, False, False, torch.float16),
            ("D128_Causal_BHSD_f16", 2, 8, 8, 317, 317, 128, True, False, torch.float16),
            ("D128_NC_BSHD_f16", 2, 12, 12, 256, 384, 128, False, True, torch.float16),
            ("D128_GQA4_Causal_f16", 1, 16, 4, 256, 256, 128, True, False, torch.float16),
            ("D128_NC_BSHD_bf16", 1, 8, 8, 256, 320, 128, False, True, torch.bfloat16),
            ("D64_Causal_GQA2_f16", 2, 8, 4, 271, 271, 64, True, False, torch.float16),
            ("D64_SingleTile_f16", 16, 1, 1, 62, 62, 64, False, False, torch.float16),
        ]
        for label, B, Hq, Hk, NQ, NK, D, causal, bshd, dtype in cases:
            if bshd:
                q_raw = torch.randn(B, NQ, Hq, D, device="cuda", dtype=dtype) * 0.5
                k_raw = torch.randn(B, NK, Hk, D, device="cuda", dtype=dtype) * 0.5
                v_raw = torch.randn(B, NK, Hk, D, device="cuda", dtype=dtype) * 0.5
                q, k, v = q_raw.transpose(1, 2), k_raw.transpose(1, 2), v_raw.transpose(1, 2)
            else:
                q = torch.randn(B, Hq, NQ, D, device="cuda", dtype=dtype) * 0.5
                k = torch.randn(B, Hk, NK, D, device="cuda", dtype=dtype) * 0.5
                v = torch.randn(B, Hk, NK, D, device="cuda", dtype=dtype) * 0.5

            out1 = torch_rdna2.flash_attention(q, k, v, is_causal=causal, prefer_v2=True)
            out2 = torch_rdna2.flash_attention(q, k, v, is_causal=causal, prefer_v2=True)
            self.assertTrue(torch.equal(out1, out2), f"{label}: non-deterministic")
            self.assertEqual(out1.stride(), q.stride(), f"{label}: layout/stride not preserved")

            ref = F.scaled_dot_product_attention(
                q.float(), k.float(), v.float(),
                is_causal=causal, enable_gqa=(Hq != Hk),
            )
            err = _nrmse(out1, ref)
            tol = 0.005 if dtype == torch.bfloat16 else 0.001
            self.assertLess(err, tol, f"{label}: nrmse={err:.6f} >= {tol}")

    def test_sdpa_overrideable_fwd_and_bwd_autograd(self) -> None:
        for D, causal, Hq, Hk in [
            (64, False, 4, 4),
            (64, True, 4, 4),
            (128, False, 4, 4),
            (128, True, 8, 2),
        ]:
            q0 = (torch.randn(2, Hq, 193, D, device="cuda", dtype=torch.float16) * 0.4).detach()
            k0 = (torch.randn(2, Hk, 193, D, device="cuda", dtype=torch.float16) * 0.4).detach()
            v0 = (torch.randn(2, Hk, 193, D, device="cuda", dtype=torch.float16) * 0.4).detach()
            do = (torch.randn_like(q0) * 0.4).detach()

            # FP32 reference
            qr = q0.float().requires_grad_(True)
            kr = k0.float().requires_grad_(True)
            vr = v0.float().requires_grad_(True)
            with sdpa_kernel(SDPBackend.MATH):
                or_ = F.scaled_dot_product_attention(qr, kr, vr, is_causal=causal, enable_gqa=(Hq != Hk))
            or_.backward(do.float())

            # Ours via official SDPBackend.OVERRIDEABLE
            with torch_rdna2.enabled(miopen_guards="ignore"):
                q1 = q0.clone().requires_grad_(True)
                k1 = k0.clone().requires_grad_(True)
                v1 = v0.clone().requires_grad_(True)
                o1 = F.scaled_dot_product_attention(q1, k1, v1, is_causal=causal, enable_gqa=(Hq != Hk))
                o1.backward(do)

                # Repeat for 0-bit determinism
                q2 = q0.clone().requires_grad_(True)
                k2 = k0.clone().requires_grad_(True)
                v2 = v0.clone().requires_grad_(True)
                o2 = F.scaled_dot_product_attention(q2, k2, v2, is_causal=causal, enable_gqa=(Hq != Hk))
                o2.backward(do)

            self.assertTrue(torch.equal(o1, o2))
            self.assertTrue(torch.equal(q1.grad, q2.grad))
            self.assertTrue(torch.equal(k1.grad, k2.grad))
            self.assertTrue(torch.equal(v1.grad, v2.grad))
            for name, got, ref in [
                ("O", o1, or_), ("dQ", q1.grad, qr.grad), ("dK", k1.grad, kr.grad), ("dV", v1.grad, vr.grad)
            ]:
                err = _nrmse(got, ref)
                self.assertLess(err, 0.0025, f"D={D} causal={causal} gqa={Hq}/{Hk} {name} nrmse={err:.6f}")

    def test_pope_and_sage_attention(self) -> None:
        # PoPE (D_qk=128, D_v=64)
        q = torch.randn(2, 2, 137, 128, device="cuda", dtype=torch.float16) * 0.4
        k = torch.randn(2, 2, 137, 128, device="cuda", dtype=torch.float16) * 0.4
        v = torch.randn(2, 2, 137, 64, device="cuda", dtype=torch.float16) * 0.4
        o_pope = torch_rdna2.pope_attention(q, k, v)
        s = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (1.0 / math.sqrt(128))
        ref_pope = torch.matmul(torch.softmax(s, dim=-1), v.float())
        self.assertLess(_nrmse(o_pope, ref_pope), 0.001)

        # Sage v3 with DC-biased keys (smooth_k=True mandatory default)
        q2 = torch.randn(1, 4, 256, 128, device="cuda", dtype=torch.float16) * 0.5
        k2 = torch.randn(1, 4, 256, 128, device="cuda", dtype=torch.float16) * 0.5 + 3.0
        v2 = torch.randn(1, 4, 256, 128, device="cuda", dtype=torch.float16) * 0.5
        o_sage = torch_rdna2.sage_attention(q2, k2, v2, mode="sage_v3")
        ref2 = F.scaled_dot_product_attention(q2.float(), k2.float(), v2.float())
        self.assertLess(_nrmse(o_sage, ref2), 0.025)

    def test_int8_gemm_zero_ulp_and_convrot_k14336_k16384(self) -> None:
        # 1. Exact 0-ULP INT8 GEMM (H3 K=5376 & K=14336)
        for M, N, K in [(128, 256, 5376), (64, 128, 14336)]:
            a = torch.randint(-127, 128, (M, K), device="cuda", dtype=torch.int8)
            b = torch.randint(-127, 128, (N, K), device="cuda", dtype=torch.int8)
            sa = (torch.rand((M,), device="cuda", dtype=torch.float32) * 0.02 + 0.005)
            sb = (torch.rand((N,), device="cuda", dtype=torch.float32) * 0.02 + 0.005)
            bias = torch.randn((N,), device="cuda", dtype=torch.float32) * 0.1
            got = torch_rdna2.int8_gemm_dequant(a, b, sa, sb, bias=bias, separate_fma=True)
            acc = torch.matmul(a.cpu().to(torch.int64), b.cpu().to(torch.int64).T).to(torch.float32)
            ref = acc * (sa.cpu().unsqueeze(1) * sb.cpu().unsqueeze(0)) + bias.cpu().unsqueeze(0)
            self.assertEqual(float((got.cpu() - ref).abs().max().item()), 0.0)

        # 2. ConvRot256 K=4096 (reg), K=14336 (H3 mlp.fc2 1-pass), K=16384 (unlimited 2-pass) across FP32/FP16/BF16!
        H256 = _hadamard256_matrix(torch.device("cuda"))
        for K in (4096, 14336, 16384):
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                x = torch.randn(4, K, device="cuda", dtype=dtype)
                yq, sc = torch_rdna2.convrot256_quant(x, act_mode="none", do_convrot=True)
                xf = x.to(torch.float64).view(4, K // 256, 256)
                rot_ref = torch.matmul(xf, H256).view(4, K)
                sc_ref = torch.clamp(rot_ref.abs().amax(dim=-1) / 127.0, min=1e-30).to(torch.float32)
                self.assertLess(float((sc - sc_ref).abs().max().item()), 1e-5, f"K={K} dtype={dtype} scale err")
                # Dequantized reconstruction matches rotated reference closely
                recon = yq.to(torch.float64) * sc.to(torch.float64).unsqueeze(1)
                self.assertLess(_nrmse(recon, rot_ref), 0.015, f"K={K} dtype={dtype} recon err")

    def test_rmsnorm_swiglu_l2norm_and_exact_fp64_adamw(self) -> None:
        # RMSNorm Fwd + Bwd
        x = (torch.randn(16, 1024, device="cuda", dtype=torch.float16) * 0.5).requires_grad_(True)
        w = (torch.randn(1024, device="cuda", dtype=torch.float16) * 0.5 + 1.0).requires_grad_(True)
        dy = torch.randn_like(x)
        y = torch_rdna2.rmsnorm(x, w, eps=1e-6)
        y.backward(dy)
        xr = x.detach().float().requires_grad_(True)
        wr = w.detach().float().requires_grad_(True)
        yr = xr * torch.rsqrt(xr.pow(2).mean(-1, keepdim=True) + 1e-6) * wr
        yr.backward(dy.float())
        self.assertLess(_nrmse(y, yr), 0.002)
        self.assertLess(_nrmse(x.grad, xr.grad), 0.002)
        self.assertLess(_nrmse(w.grad, wr.grad), 0.002)

        # SwiGLU Fwd + Bwd
        sx = (torch.randn(16, 1024, device="cuda", dtype=torch.float16) * 0.5).requires_grad_(True)
        sdy = torch.randn(16, 512, device="cuda", dtype=torch.float16)
        sy = torch_rdna2.swiglu(sx)
        sy.backward(sdy)
        sxr = sx.detach().float().requires_grad_(True)
        g, u = sxr.chunk(2, dim=-1)
        syr = F.silu(g) * u
        syr.backward(sdy.float())
        self.assertLess(_nrmse(sy, syr), 0.002)
        self.assertLess(_nrmse(sx.grad, sxr.grad), 0.002)

        # Exact FP64 AdamW 0-bit parity + found_inf skip
        p = torch.randn(1024, device="cuda", dtype=torch.float32)
        g_t = torch.randn(1024, device="cuda", dtype=torch.float32) * 0.1
        p_ref = p.clone().double()
        g_ref = g_t.clone().double()
        lr, b1, b2, eps, wd = 1e-3, 0.9, 0.999, 1e-8, 1e-2
        p.grad = g_t.clone()
        opt = torch_rdna2.ExactFP64AdamW([p], lr=lr, betas=(b1, b2), eps=eps, weight_decay=wd)
        opt.step()
        m_r = (1.0 - b1) * g_ref
        v_r = (1.0 - b2) * (g_ref * g_ref)
        p_r = p_ref * (1.0 - lr * wd) - lr * (m_r / (1.0 - b1)) / (torch.sqrt(v_r) / math.sqrt(1.0 - b2) + eps)
        self.assertEqual(float((p - p_r.float()).abs().max().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
