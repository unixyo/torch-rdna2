#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Fail-closed guard, zero-side-effect import, and SDPBackend.OVERRIDEABLE reversibility tests."""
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


class TestFailClosedAndReversibility(unittest.TestCase):
    def setUp(self) -> None:
        torch_rdna2.disable()

    def tearDown(self) -> None:
        torch_rdna2.disable()

    def test_zero_side_effects_on_import(self) -> None:
        st = torch_rdna2.status()
        self.assertFalse(st["sdpa_override"]["enabled"])

    @unittest.skipUnless(torch.cuda.is_available() and torch_rdna2.is_rdna2_device(0), "RDNA2 ROCm required")
    def test_sdpa_override_choice_math_bypass_and_disable(self) -> None:
        q = torch.randn(1, 4, 128, 128, device="cuda", dtype=torch.float16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)

        # Disabled -> stock PyTorch chooses MATH (0) on gfx1030
        c0 = int(torch.ops.aten._fused_sdp_choice(q, k, v))
        self.assertEqual(c0, int(SDPBackend.MATH.value))

        with torch_rdna2.enabled(miopen_guards="ignore"):
            torch_rdna2.sdpa.reset_dispatch_stats()
            c_on = int(torch.ops.aten._fused_sdp_choice(q, k, v))
            self.assertEqual(c_on, int(SDPBackend.OVERRIDEABLE.value))

            # Verify F.scaled_dot_product_attention actually invokes our Fwd + Bwd kernels!
            qg = q.clone().requires_grad_(True)
            kg0 = k.clone().requires_grad_(True)
            vg0 = v.clone().requires_grad_(True)
            og = F.scaled_dot_product_attention(qg, kg0, vg0, is_causal=True)
            og.sum().backward()
            st_hit = torch_rdna2.sdpa.dispatch_stats()
            self.assertEqual(st_hit["fwd"], 1)
            self.assertEqual(st_hit["bwd"], 1)

            # Explicit sdpa_kernel(MATH) MUST bypass torch_rdna2 (0 fwd/bwd hits!)
            torch_rdna2.sdpa.reset_dispatch_stats()
            with sdpa_kernel(SDPBackend.MATH):
                c_math = int(torch.ops.aten._fused_sdp_choice(q, k, v))
                self.assertEqual(c_math, int(SDPBackend.MATH.value))
                om = F.scaled_dot_product_attention(qg, kg0, vg0, is_causal=True)
                om.sum().backward()
            st_math = torch_rdna2.sdpa.dispatch_stats()
            self.assertEqual(st_math["fwd"], 0)
            self.assertEqual(st_math["bwd"], 0)
            self.assertGreaterEqual(st_math["fallback"], 1)

            # Unsupported head dim D=96 -> fail-closed to MATH
            q96 = torch.randn(1, 4, 128, 96, device="cuda", dtype=torch.float16)
            self.assertEqual(int(torch.ops.aten._fused_sdp_choice(q96, q96, q96)), int(SDPBackend.MATH.value))

            # Unsupported dropout_p > 0 -> fail-closed to MATH
            self.assertEqual(
                int(torch.ops.aten._fused_sdp_choice(q, k, v, None, 0.1, False)),
                int(SDPBackend.MATH.value),
            )

            # Unsupported NaN scale -> fail-closed to MATH
            self.assertEqual(
                int(torch.ops.aten._fused_sdp_choice(q, k, v, None, 0.0, False, scale=float("nan"))),
                int(SDPBackend.MATH.value),
            )

            # GQA without enable_gqa -> fail-closed; with enable_gqa=True -> OVERRIDEABLE!
            kg = torch.randn(1, 2, 128, 128, device="cuda", dtype=torch.float16)
            vg = torch.randn_like(kg)
            self.assertEqual(
                int(torch.ops.aten._fused_sdp_choice(q, kg, vg, enable_gqa=False)),
                int(SDPBackend.MATH.value),
            )
            self.assertEqual(
                int(torch.ops.aten._fused_sdp_choice(q, kg, vg, enable_gqa=True)),
                int(SDPBackend.OVERRIDEABLE.value),
            )

        # Clean restoration after exiting context
        c_after = int(torch.ops.aten._fused_sdp_choice(q, k, v))
        self.assertEqual(c_after, int(SDPBackend.MATH.value))

    @unittest.skipUnless(torch.cuda.is_available() and torch_rdna2.is_rdna2_device(0), "RDNA2 ROCm required")
    def test_int8_and_sage_guards(self) -> None:
        # INT8 K > 131071 overflow proof rejection
        a_bad = torch.empty((16, 131104), device="cuda", dtype=torch.int8)
        b_bad = torch.empty((16, 131104), device="cuda", dtype=torch.int8)
        sa = torch.ones((16,), device="cuda", dtype=torch.float32)
        with self.assertRaises(ValueError):
            torch_rdna2.int8_gemm_dequant(a_bad, b_bad, sa, sa)
        del a_bad, b_bad

        # Sage smooth_k=False rejected on sage_v3
        q = torch.randn(1, 2, 128, 128, device="cuda", dtype=torch.float16)
        with self.assertRaises(ValueError):
            torch_rdna2.sage_attention(q, q, q, smooth_k=False, mode="sage_v3")

        # Sage requires_grad rejected
        qg = q.clone().requires_grad_(True)
        with self.assertRaises(RuntimeError):
            torch_rdna2.sage_attention(qg, q, q)

        # ConvRot256 NaN propagation
        x_nan = torch.randn(4, 512, device="cuda", dtype=torch.bfloat16)
        x_nan[2, 17] = float("nan")
        _, sc = torch_rdna2.convrot256_quant(x_nan)
        self.assertTrue(bool(torch.isnan(sc[2]).item()))
        self.assertFalse(bool(torch.isnan(sc[0]).item()))

    @unittest.skipUnless(torch.cuda.is_available() and torch_rdna2.is_rdna2_device(0), "RDNA2 ROCm required")
    def test_unit_temporal_conv2d_and_restore(self) -> None:
        orig_fn = F.conv3d
        x1 = torch.randn(1, 8, 1, 16, 16, device="cuda", dtype=torch.float16)
        w1 = torch.randn(8, 8, 1, 3, 3, device="cuda", dtype=torch.float16)
        x3 = torch.randn(1, 8, 3, 16, 16, device="cuda", dtype=torch.float16)
        w3 = torch.randn(8, 8, 3, 3, 3, device="cuda", dtype=torch.float16)
        with torch_rdna2.unit_temporal_conv2d() as stats:
            y1 = F.conv3d(x1, w1, padding=(0, 1, 1))
            y3 = F.conv3d(x3, w3, padding=(1, 1, 1))
        self.assertIs(F.conv3d, orig_fn)
        self.assertEqual(stats["lowered"], 1)
        self.assertEqual(stats["fallback"], 1)
        self.assertEqual(tuple(y1.shape), (1, 8, 1, 16, 16))
        self.assertEqual(tuple(y3.shape), (1, 8, 3, 16, 16))


if __name__ == "__main__":
    unittest.main()
