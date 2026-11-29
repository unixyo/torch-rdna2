#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Regression & oracle tests for v0.2.1:
1. D=128 v0.2 BM128/BN128+DPP fast path for FP32 & BF16 (BHSD, BSHD, GQA, causal, masks).
2. Content-adaptive Dynamic SpargeAttn (Top-K & CDF LUT invariants, guards, end-to-end).
"""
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
from torch_rdna2.sparse import (
    DynamicSparseConfig,
    SparseQualityPolicy,
    SparseSchedule,
    _raw_sparse_sage,
    build_dynamic_sparse_lut,
    dynamic_block_sparse_sage_attention,
)


class TestDynamicSparseGuardsCPU(unittest.TestCase):
    def test_config_validation_fail_closed(self) -> None:
        with self.assertRaises(ValueError):
            DynamicSparseConfig(mode="invalid")  # type: ignore[arg-type]
        for bad_sp in (-0.01, 0.76, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                DynamicSparseConfig(sparsity=bad_sp)
        for bad_cdf in (0.49, 1.0, float("nan")):
            with self.assertRaises(ValueError):
                DynamicSparseConfig(mode="cdf", cdf_threshold=bad_cdf)
        with self.assertRaises(ValueError):
            DynamicSparseConfig(prefix_tokens=-1)
        with self.assertRaises(ValueError):
            DynamicSparseConfig(prefix_tokens=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            DynamicSparseConfig(sink_blocks=0)
        with self.assertRaises(ValueError):
            DynamicSparseConfig(min_sequence_length=4096)

    def test_explicit_opt_in_and_no_grad_required(self) -> None:
        q = torch.empty((1, 1, 12032, 128))
        kwargs = dict(step_index=8, total_steps=30, block_index=4, total_blocks=30)
        with self.assertRaisesRegex(ValueError, "enabled=True"):
            dynamic_block_sparse_sage_attention(q, q, q, **kwargs)
        with torch.enable_grad():
            with self.assertRaisesRegex(RuntimeError, "no_grad"):
                dynamic_block_sparse_sage_attention(q, q, q, enabled=True, **kwargs)
        with torch.no_grad():
            short = torch.empty((1, 1, 4096, 128))
            with self.assertRaisesRegex(ValueError, "12000"):
                dynamic_block_sparse_sage_attention(short, short, short, enabled=True, **kwargs)


@unittest.skipUnless(
    torch.cuda.is_available() and torch_rdna2.is_rdna2_device(0),
    "RDNA2 ROCm GPU required",
)
class TestV021FastPathAndDynamicSpargeGPU(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(20261129)
        torch_rdna2.disable()

    def tearDown(self) -> None:
        torch_rdna2.disable()

    @torch.no_grad()
    def test_d128_v02_fastpath_fp32_and_bf16_exactness_and_determinism(self) -> None:
        """Verify D=128 FP32/BF16 BHSD, strided BSHD, GQA, causal, and masked outputs."""
        for dtype, tol in ((torch.float32, 1.5e-3), (torch.bfloat16, 1.2e-2)):
            for layout in ("bhsd", "bshd"):
                for causal in (False, True):
                    if layout == "bhsd":
                        q = torch.randn(2, 4, 271, 128, device="cuda", dtype=dtype) * 0.35
                        k = torch.randn(2, 2, 313, 128, device="cuda", dtype=dtype) * 0.35
                        v = torch.randn_like(k) * 0.35
                    else:
                        q = (torch.randn(2, 271, 4, 128, device="cuda", dtype=dtype) * 0.35).transpose(1, 2)
                        k = (torch.randn(2, 313, 2, 128, device="cuda", dtype=dtype) * 0.35).transpose(1, 2)
                        v = (torch.randn(2, 313, 2, 128, device="cuda", dtype=dtype) * 0.35).transpose(1, 2)
                    out1 = torch_rdna2.flash_attention(q, k, v, is_causal=causal, prefer_v2=True)
                    out2 = torch_rdna2.flash_attention(q, k, v, is_causal=causal, prefer_v2=True)
                    self.assertEqual(out1.dtype, dtype)
                    self.assertEqual(out1.stride(), q.stride())
                    self.assertTrue(torch.equal(out1, out2), f"non-deterministic {dtype}/{layout}/causal={causal}")
                    with sdpa_kernel(SDPBackend.MATH):
                        ref = F.scaled_dot_product_attention(
                            q.double(), k.double(), v.double(), is_causal=causal, enable_gqa=True,
                        )
                    nrmse = float((out1.double() - ref).norm() / ref.norm())
                    self.assertLess(nrmse, tol, f"{dtype}/{layout}/causal={causal} nrmse={nrmse}")

            # Masked D=128 FP32/BF16 with fully masked row
            q = torch.randn(1, 4, 145, 128, device="cuda", dtype=dtype) * 0.35
            k = torch.randn(1, 2, 193, 128, device="cuda", dtype=dtype) * 0.35
            v = torch.randn_like(k) * 0.35
            bmask = torch.rand(1, 1, 145, 193, device="cuda") > 0.25
            bmask[:, :, 19, :] = False
            amask = torch.where(bmask, torch.zeros_like(bmask, dtype=torch.float32), -torch.inf)
            for mask in (bmask, amask):
                out = torch_rdna2.flash_attention(q, k, v, attn_mask=mask)
                with sdpa_kernel(SDPBackend.MATH):
                    ref = F.scaled_dot_product_attention(
                        q.double(), k.double(), v.double(),
                        attn_mask=mask.double() if mask.dtype != torch.bool else mask,
                        enable_gqa=True,
                    )
                nrmse = float((out.double() - ref).norm() / ref.norm())
                self.assertLess(nrmse, tol, f"masked {dtype} ({mask.dtype}) nrmse={nrmse}")
                self.assertTrue(torch.equal(out[:, :, 19], torch.zeros_like(out[:, :, 19])))

    def test_d128_v02_fastpath_fp32_and_bf16_autograd_lse_backward(self) -> None:
        """Verify WRITE_LSE=true on D=128 FP32/BF16 matches FP64 autograd dQ/dK/dV."""
        for dtype, tol in ((torch.float32, 3.0e-3), (torch.bfloat16, 2.5e-2)):
            for causal in (False, True):
                q0 = torch.randn(1, 4, 149, 128, device="cuda", dtype=dtype) * 0.3
                k0 = torch.randn(1, 2, 149, 128, device="cuda", dtype=dtype) * 0.3
                v0 = torch.randn(1, 2, 149, 128, device="cuda", dtype=dtype) * 0.3
                go = torch.randn_like(q0) * 0.3

                q = q0.clone().requires_grad_(True)
                k = k0.clone().requires_grad_(True)
                v = v0.clone().requires_grad_(True)
                out = torch_rdna2.flash_attention(q, k, v, is_causal=causal, prefer_v2=True)
                out.backward(go)

                qr = q0.double().detach().requires_grad_(True)
                kr = k0.double().detach().requires_grad_(True)
                vr = v0.double().detach().requires_grad_(True)
                with sdpa_kernel(SDPBackend.MATH):
                    ref = F.scaled_dot_product_attention(qr, kr, vr, is_causal=causal, enable_gqa=True)
                ref.backward(go.double())

                for name, got, exp in (
                    ("O", out, ref), ("dQ", q.grad, qr.grad), ("dK", k.grad, kr.grad), ("dV", v.grad, vr.grad),
                ):
                    self.assertIsNotNone(got)
                    self.assertEqual(got.dtype, dtype)
                    nrmse = float((got.detach().double() - exp.detach()).norm() / exp.detach().norm())
                    self.assertLess(nrmse, tol, f"bwd {dtype}/causal={causal} {name} nrmse={nrmse}")

    @torch.no_grad()
    def test_dynamic_lut_invariants_topk_and_cdf_and_masked_oracle_parity(self) -> None:
        """Check sorted/unique/in-range LUTs, prefix/sink/diagonal anchors, and exact kernel parity."""
        B, H, NQ, NK = 2, 3, 271, 313
        n_qb, n_kb = math.ceil(NQ / 128), math.ceil(NK / 64)
        q = torch.randn(B, H, NQ, 128, device="cuda", dtype=torch.float16) * 0.3
        k = torch.randn(B, H, NK, 128, device="cuda", dtype=torch.float16) * 0.3
        v = torch.randn_like(k) * 0.3

        # 1) sparsity=0.0 Top-K must match dense Sage v3 bitwise
        cfg0 = DynamicSparseConfig(mode="topk", sparsity=0.0, prefix_tokens=0)
        lut0, cnt0, sp0 = build_dynamic_sparse_lut(q, k, config=cfg0)
        self.assertAlmostEqual(sp0, 0.0, places=6)
        out_sp0 = _raw_sparse_sage(q, k, v, lut0, cnt0, scale=128 ** -0.5, lut_per_head=True)
        out_dense_sage = torch_rdna2.sage_attention(q, k, v, mode="sage_v3_legacy")
        self.assertTrue(torch.equal(out_sp0, out_dense_sage), "sparsity=0 dynamic LUT must match Sage v3 bitwise")

        # 2) Top-K with prefix_tokens and CDF mode invariants + masked FP32 oracle parity
        for cfg in (
            DynamicSparseConfig(mode="topk", sparsity=0.50, prefix_tokens=100, sink_blocks=1, local_diagonal=True),
            DynamicSparseConfig(mode="cdf", cdf_threshold=0.80, prefix_tokens=100, sink_blocks=1, local_diagonal=True),
        ):
            lut, cnt, actual_sp = build_dynamic_sparse_lut(q, k, config=cfg)
            self.assertEqual(lut.dtype, torch.int32)
            self.assertEqual(cnt.dtype, torch.int32)
            self.assertTrue(lut.is_contiguous() and cnt.is_contiguous())
            self.assertEqual(lut.shape[0], B * H * n_qb)
            self.assertEqual(cnt.shape, (B * H * n_qb,))
            self.assertGreaterEqual(actual_sp, 0.0)
            self.assertLess(actual_sp, 1.0)

            prefix_qb = math.ceil(cfg.prefix_tokens / 128)
            prefix_kb = math.ceil(cfg.prefix_tokens / 64)
            mask = torch.zeros((B, H, NQ, NK), device="cuda", dtype=torch.bool)
            lut_cpu = lut.cpu().tolist()
            cnt_cpu = cnt.cpu().tolist()
            for bh in range(B * H):
                b, h = divmod(bh, H)
                for qb in range(n_qb):
                    r = bh * n_qb + qb
                    c = cnt_cpu[r]
                    self.assertGreaterEqual(c, 1)
                    self.assertLessEqual(c, lut.shape[1])
                    active = lut_cpu[r][:c]
                    self.assertEqual(active, sorted(set(active)), "LUT row must be strictly sorted and unique")
                    self.assertTrue(all(0 <= idx < n_kb for idx in active))
                    self.assertIn(0, active)
                    for pk in range(prefix_kb):
                        self.assertIn(pk, active)
                    if qb < prefix_qb:
                        self.assertEqual(c, n_kb, "prefix/mixed query tile must stay fully dense")
                    else:
                        self.assertIn(min(n_kb - 1, 2 * qb), active)
                        self.assertIn(min(n_kb - 1, 2 * qb + 1), active)
                    for kb in active:
                        mask[b, h, qb * 128:min(NQ, (qb + 1) * 128), kb * 64:min(NK, (kb + 1) * 64)] = True

            out_dyn = _raw_sparse_sage(q, k, v, lut, cnt, scale=128 ** -0.5, lut_per_head=True)
            with sdpa_kernel(SDPBackend.MATH):
                ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=mask)
            nrmse = float((out_dyn.float() - ref).norm() / ref.norm())
            self.assertLess(nrmse, 0.015, f"mode={cfg.mode} masked-oracle parity NRMSE={nrmse}")

    @torch.no_grad()
    def test_dynamic_public_api_schedule_dtypes_and_optional_quality_gate(self) -> None:
        shape = (1, 2, 12032, 128)
        q_f32 = torch.randn(shape, device="cuda", dtype=torch.float32) * 0.25
        k_f32 = torch.randn_like(q_f32) * 0.25
        v_f32 = torch.randn_like(q_f32) * 0.25
        cfg_topk = DynamicSparseConfig(
            mode="topk", sparsity=0.65, prefix_tokens=1024,
            schedule=SparseSchedule(warmup_fraction=0.25, boundary_blocks=2),
        )
        # Warmup step -> exact dense
        out_warm, info_warm = dynamic_block_sparse_sage_attention(
            q_f32, k_f32, v_f32, enabled=True,
            step_index=0, total_steps=4, block_index=5, total_blocks=20,
            config=cfg_topk, return_info=True,
        )
        self.assertEqual(info_warm["path"], "dense_warmup")
        self.assertEqual(info_warm["quality_mode"], "sampled_dense_gate")
        self.assertEqual(out_warm.dtype, torch.float32)
        self.assertTrue(out_warm.is_contiguous())
        dense_ref = torch_rdna2.flash_attention(q_f32, k_f32, v_f32, prefer_v2=True)
        self.assertTrue(torch.equal(out_warm, dense_ref))

        # Boundary block -> exact dense
        out_bnd, info_bnd = dynamic_block_sparse_sage_attention(
            q_f32, k_f32, v_f32, enabled=True,
            step_index=1, total_steps=4, block_index=19, total_blocks=20,
            config=cfg_topk, return_info=True,
        )
        self.assertEqual(info_bnd["path"], "dense_boundary_block")
        self.assertTrue(torch.equal(out_bnd, dense_ref))

        # Default quality=SparseQualityPolicy() rejects random sparse -> exact dense fallback
        out_fb, info_fb = dynamic_block_sparse_sage_attention(
            q_f32, k_f32, v_f32, enabled=True,
            step_index=1, total_steps=4, block_index=5, total_blocks=20,
            config=cfg_topk, return_info=True,
        )
        self.assertEqual(info_fb["path"], "dense_quality_fallback")
        self.assertEqual(info_fb["quality_mode"], "sampled_dense_gate")
        self.assertFalse(info_fb["quality_passed"])
        self.assertTrue(torch.equal(out_fb, dense_ref))

        # Passing quality=None without allow_unchecked=True must fail closed
        with self.assertRaisesRegex(ValueError, "allow_unchecked=True"):
            dynamic_block_sparse_sage_attention(
                q_f32, k_f32, v_f32, enabled=True,
                step_index=1, total_steps=4, block_index=5, total_blocks=20,
                config=cfg_topk, quality=None,
            )

        # Explicit unchecked opt-in (quality=None + allow_unchecked=True) -> dynamic_sparse + deterministic
        out_s1, info_s1 = dynamic_block_sparse_sage_attention(
            q_f32, k_f32, v_f32, enabled=True,
            step_index=1, total_steps=4, block_index=5, total_blocks=20,
            config=cfg_topk, quality=None, allow_unchecked=True, return_info=True,
        )
        out_s2 = dynamic_block_sparse_sage_attention(
            q_f32, k_f32, v_f32, enabled=True,
            step_index=1, total_steps=4, block_index=5, total_blocks=20,
            config=cfg_topk, quality=None, allow_unchecked=True, return_info=False,
        )
        self.assertEqual(info_s1["path"], "dynamic_sparse")
        self.assertEqual(info_s1["quality_mode"], "unchecked_opt_in")
        self.assertGreater(info_s1["actual_sparsity"], 0.45)
        self.assertEqual(out_s1.dtype, torch.float32)
        self.assertTrue(out_s1.is_contiguous())
        self.assertTrue(torch.equal(out_s1, out_s2))

        # Compatible with torch.inference_mode() and consistent contiguous output for BSHD views
        q_bshd = q_f32.transpose(1, 2).contiguous().transpose(1, 2)
        k_bshd = k_f32.transpose(1, 2).contiguous().transpose(1, 2)
        v_bshd = v_f32.transpose(1, 2).contiguous().transpose(1, 2)
        with torch.inference_mode():
            out_inf_warm = dynamic_block_sparse_sage_attention(
                q_bshd, k_bshd, v_bshd, enabled=True,
                step_index=0, total_steps=4, block_index=5, total_blocks=20,
                config=cfg_topk, quality=None, allow_unchecked=True,
            )
            out_inf_sp = dynamic_block_sparse_sage_attention(
                q_bshd, k_bshd, v_bshd, enabled=True,
                step_index=1, total_steps=4, block_index=5, total_blocks=20,
                config=cfg_topk, quality=None, allow_unchecked=True,
            )
        self.assertTrue(out_inf_warm.is_contiguous())
        self.assertTrue(out_inf_sp.is_contiguous())
        self.assertEqual(out_inf_warm.stride(), out_inf_sp.stride())

        # CDF mode on BF16 (unchecked opt-in)
        q_bf16, k_bf16, v_bf16 = q_f32.bfloat16(), k_f32.bfloat16(), v_f32.bfloat16()
        cfg_cdf = DynamicSparseConfig(mode="cdf", cdf_threshold=0.90, prefix_tokens=1024)
        out_cdf, info_cdf = dynamic_block_sparse_sage_attention(
            q_bf16, k_bf16, v_bf16, enabled=True,
            step_index=1, total_steps=4, block_index=5, total_blocks=20,
            config=cfg_cdf, quality=None, allow_unchecked=True, return_info=True,
        )
        self.assertEqual(info_cdf["path"], "dynamic_sparse")
        self.assertEqual(out_cdf.dtype, torch.bfloat16)

    @torch.no_grad()
    def test_fp32_bf16_fp16_range_contract_boundaries(self) -> None:
        """Document and test the FP16-compute range contract for BF16/FP32 fast paths."""
        for dtype in (torch.float32, torch.bfloat16):
            q = torch.zeros((1, 1, 1, 128), device="cuda", dtype=dtype)
            k = torch.zeros((1, 1, 1, 128), device="cuda", dtype=dtype)
            # Subnormal below FP16 min (~5.96e-8) flushes to 0 under FP16 internal compute
            v_tiny = torch.full((1, 1, 1, 128), 2.0 ** -26, device="cuda", dtype=dtype)
            out_tiny = torch_rdna2.flash_attention(q, k, v_tiny, prefer_v2=True)
            self.assertTrue(torch.equal(out_tiny, torch.zeros_like(out_tiny)))
            # Magnitude > 65504 overflows FP16 on load -> non-finite output (expected per contract)
            v_huge = torch.full((1, 1, 1, 128), 1.0e5, device="cuda", dtype=dtype)
            out_huge = torch_rdna2.flash_attention(q, k, v_huge, prefer_v2=True)
            self.assertFalse(torch.isfinite(out_huge).all())

    def test_misaligned_contiguous_offset_view_and_math_policy(self) -> None:
        """Contiguous offset views (data_ptr % 16 != 0) must not fail with rc=-4."""
        n_elem = 1 * 2 * 32 * 128
        raw_q = torch.randn(n_elem + 1, device="cuda", dtype=torch.float16) * 0.3
        raw_k = torch.randn(n_elem + 1, device="cuda", dtype=torch.float16) * 0.3
        raw_v = torch.randn(n_elem + 1, device="cuda", dtype=torch.float16) * 0.3
        q = raw_q[1:].view(1, 2, 32, 128)
        k = raw_k[1:].view(1, 2, 32, 128)
        v = raw_v[1:].view(1, 2, 32, 128)
        self.assertTrue(q.is_contiguous())
        self.assertNotEqual(q.data_ptr() & 15, 0)

        with torch.no_grad():
            out = torch_rdna2.flash_attention(q, k, v, prefer_v2=True)
            with sdpa_kernel(SDPBackend.MATH):
                ref = F.scaled_dot_product_attention(q.double(), k.double(), v.double())
            self.assertLess(float((out.double() - ref).norm() / ref.norm()), 1.5e-3)

        # Autograd path on misaligned contiguous view
        qt = q.detach().clone()
        raw_gt = torch.randn(n_elem + 1, device="cuda", dtype=torch.float16) * 0.3
        qv = raw_gt[1:].view(1, 2, 32, 128).requires_grad_(True)
        kv = raw_k[1:].view(1, 2, 32, 128).detach().requires_grad_(True)
        vv = raw_v[1:].view(1, 2, 32, 128).detach().requires_grad_(True)
        o_tr = torch_rdna2.flash_attention(qv, kv, vv, prefer_v2=True)
        o_tr.sum().backward()
        self.assertTrue(torch.isfinite(qv.grad).all())
        del qt

        # Composite fallback must honor disabled MATH backend on CUDA
        q32 = torch.randn(1, 2, 32, 128, device="cuda", dtype=torch.float32) * 0.3
        with torch_rdna2.enabled(sdpa_allow_bf16_fp32=False, miopen_guards="ignore"):
            with sdpa_kernel(SDPBackend.OVERRIDEABLE):
                with self.assertRaises(RuntimeError):
                    F.scaled_dot_product_attention(q32, q32, q32)

    @torch.no_grad()
    def test_dynamic_lut_per_head_ranking_and_local_diagonal_false(self) -> None:
        """Different heads with distinct peak blocks must get distinct per-head LUT entries."""
        B, H, S, D = 1, 2, 512, 128  # 4 Q blocks, 8 K blocks
        q = torch.zeros((B, H, S, D), device="cuda", dtype=torch.float16)
        k = torch.zeros((B, H, S, D), device="cuda", dtype=torch.float16)
        q[:, :, :, 0] = 2.0
        # Head 0 peaks strongly on KV block 6; Head 1 peaks strongly on KV block 3
        k[0, 0, 6 * 64:7 * 64, 0] = 4.0
        k[0, 1, 3 * 64:4 * 64, 0] = 4.0
        cfg = DynamicSparseConfig(mode="topk", sparsity=0.75, sink_blocks=1, local_diagonal=False)
        lut, cnt, _ = build_dynamic_sparse_lut(q, k, config=cfg)
        # n_kb=8, target_k=2 -> sink 0 + peak block per head
        self.assertEqual(lut.shape, (H * 4, 2))
        for qb in range(4):
            self.assertEqual(lut[0 * 4 + qb, :int(cnt[0 * 4 + qb])].cpu().tolist(), [0, 6])
            self.assertEqual(lut[1 * 4 + qb, :int(cnt[1 * 4 + qb])].cpu().tolist(), [0, 3])


if __name__ == "__main__":
    unittest.main()
