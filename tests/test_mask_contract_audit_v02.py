# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Regression tests for audited masked-SDPA numeric and API contracts."""
import sys
import unittest
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
import torch_rdna2
from torch_rdna2.sdpa import dispatch_stats, reset_dispatch_stats


@unittest.skipUnless(torch.cuda.is_available() and torch_rdna2.is_rdna2_device(0), "RDNA2 ROCm GPU required")
class TestMaskContractAuditV02(unittest.TestCase):
    def tearDown(self):
        torch_rdna2.disable()

    @torch.no_grad()
    def test_extreme_finite_bias_stays_uniform_distinct_from_negative_infinity(self):
        # A finite common score offset cancels in softmax. Multiplication by
        # log2(e) before subtracting the maximum used to overflow +/-FLT_MAX.
        for d in (64, 128):
            q = torch.zeros((1, 2, 17, d), device="cuda", dtype=torch.float16)
            k = torch.zeros((1, 2, 31, d), device="cuda", dtype=torch.float16)
            v = torch.ones_like(k)
            for bias in (-torch.finfo(torch.float32).max, -1e38, 1e38,
                         torch.finfo(torch.float32).max, float("-inf")):
                mask = torch.full((17, 31), bias, device="cuda", dtype=torch.float32)
                with sdpa_kernel(SDPBackend.MATH):
                    ref = F.scaled_dot_product_attention(
                        q.double(), k.double(), v.double(), attn_mask=mask.double())
                direct = torch_rdna2.flash_attention(q, k, v, attn_mask=mask)
                torch.testing.assert_close(direct.double(), ref, rtol=0, atol=1e-6)
                with torch_rdna2.enabled(miopen_guards="ignore"):
                    hooked = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                torch.testing.assert_close(hooked.double(), ref, rtol=0, atol=1e-6)
                # Exercise the raw binding too; this verifies the fixed HIP
                # specialization rather than a Python-only special-case.
                out = torch.empty_like(q)
                rc = torch.ops.torch_rdna2.sdpa_v2_masked_fwd(
                    q, mask[None, None], k, v, out, None, False, d ** -0.5)
                self.assertEqual(int(rc), 0)
                torch.testing.assert_close(out.double(), ref, rtol=0, atol=1e-6)

    @torch.no_grad()
    def test_causal_and_explicit_mask_match_installed_math_rejection(self):
        q = torch.randn((1, 2, 17, 64), device="cuda", dtype=torch.float16)
        mask = torch.ones((17, 17), device="cuda", dtype=torch.bool)
        with sdpa_kernel(SDPBackend.MATH):
            with self.assertRaisesRegex(RuntimeError, "attn_mask.*is_causal"):
                F.scaled_dot_product_attention(q, q, q, attn_mask=mask, is_causal=True)
        with torch_rdna2.enabled(miopen_guards="ignore"):
            with self.assertRaises((RuntimeError, ValueError)):
                F.scaled_dot_product_attention(q, q, q, attn_mask=mask, is_causal=True)
        with self.assertRaises((RuntimeError, ValueError)):
            torch_rdna2.flash_attention(q, q, q, attn_mask=mask, is_causal=True)

    @torch.no_grad()
    def test_cross_floating_mask_dtype_is_rejected_and_fp32_mask_is_allowed(self):
        q = torch.randn((1, 2, 17, 64), device="cuda", dtype=torch.float16) * 0.2
        invalid = torch.zeros((17, 17), device="cuda", dtype=torch.bfloat16)
        with sdpa_kernel(SDPBackend.MATH):
            with self.assertRaisesRegex(RuntimeError, "attn_mask dtype"):
                F.scaled_dot_product_attention(q, q, q, attn_mask=invalid)
        with torch_rdna2.enabled(miopen_guards="ignore"):
            with self.assertRaises((RuntimeError, ValueError)):
                F.scaled_dot_product_attention(q, q, q, attn_mask=invalid)
        with self.assertRaises((RuntimeError, ValueError)):
            torch_rdna2.flash_attention(q, q, q, attn_mask=invalid)
        valid = torch.randn((17, 17), device="cuda", dtype=torch.float32) * 0.1
        with sdpa_kernel(SDPBackend.MATH):
            ref = F.scaled_dot_product_attention(q.double(), q.double(), q.double(), attn_mask=valid.double())
        actual = torch_rdna2.flash_attention(q, q, q, attn_mask=valid)
        self.assertLess(float((actual.double() - ref).norm() / ref.norm()), 0.001)

    def test_raw_masked_override_rejects_training_but_no_grad_public_call_works(self):
        q = torch.randn((1,2,17,64),device="cuda",dtype=torch.float16,requires_grad=True)
        mask = torch.zeros((17,17),device="cuda",dtype=torch.float32,requires_grad=True)
        with torch_rdna2.enabled(miopen_guards="ignore"):
            with self.assertRaisesRegex(RuntimeError,"Masked overrideable backward"):
                torch.ops.aten._scaled_dot_product_fused_attention_overrideable(q,q,q,mask,0.0,False,False)
            with torch.no_grad():
                out=F.scaled_dot_product_attention(q,q,q,attn_mask=mask)
                self.assertTrue(bool(torch.isfinite(out).all()))
                self.assertFalse(out.requires_grad)

    def test_masked_gqa_training_matches_all_four_native_gradients(self):
        torch.manual_seed(6031)
        q0 = torch.randn((1, 17, 4, 64), device="cuda", dtype=torch.float16).transpose(1, 2) * 0.3
        k0 = torch.randn((1, 23, 2, 64), device="cuda", dtype=torch.float16).transpose(1, 2) * 0.3
        v0 = torch.randn_like(k0) * 0.3
        bias0 = torch.randn((1, 1, 17, 23), device="cuda", dtype=torch.float32) * 0.1
        do = torch.randn_like(q0) * 0.3
        reference = [x.detach().clone().requires_grad_() for x in (q0, k0, v0, bias0)]
        with sdpa_kernel(SDPBackend.MATH):
            out_ref = F.scaled_dot_product_attention(*reference[:3], attn_mask=reference[3], enable_gqa=True)
            out_ref.backward(do)
        actual = [x.detach().clone().requires_grad_() for x in (q0, k0, v0, bias0)]
        reset_dispatch_stats()
        with torch_rdna2.enabled(miopen_guards="ignore"):
            out = F.scaled_dot_product_attention(*actual[:3], attn_mask=actual[3], enable_gqa=True)
            out.backward(do)
        self.assertEqual(dispatch_stats()["fwd"], 0)
        self.assertEqual(dispatch_stats()["bwd"], 0)
        self.assertGreater(dispatch_stats()["fallback"], 0)
        torch.testing.assert_close(out, out_ref, rtol=0, atol=0)
        for got, expected in zip(actual, reference):
            self.assertIsNotNone(got.grad)
            self.assertTrue(bool(torch.isfinite(got.grad).all()))
            torch.testing.assert_close(got.grad, expected.grad, rtol=1e-5, atol=1e-6)
