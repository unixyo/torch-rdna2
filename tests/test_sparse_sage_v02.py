#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Sparse topology, mandatory guard, masked-oracle and full-density parity tests."""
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
    SparseSchedule, SparseQualityPolicy, make_video_sparse_plan,
    block_sparse_sage_attention, _raw_sparse_sage, _quality_metrics,
)


class TestSparseGuardsCPU(unittest.TestCase):
    def test_image_short_sequence_and_invalid_policies_rejected(self):
        for grid in ((1, 128, 128), (3, 32, 32), (0, 128, 128)):
            with self.assertRaises(ValueError):
                make_video_sparse_plan(grid)
        for value in (0.0, 0.19, 0.26, float("nan")):
            with self.assertRaises(ValueError):
                SparseSchedule(warmup_fraction=value)
        for value in (0, 1, 5):
            with self.assertRaises(ValueError):
                SparseSchedule(boundary_blocks=value)
        for kwargs in ({"max_nrmse": 0.1}, {"min_cosine": 0.9}, {"sample_rows": 8}):
            with self.assertRaises(ValueError):
                SparseQualityPolicy(**kwargs)

    def test_dense_schedule_boundary_and_warmup(self):
        s = SparseSchedule()
        self.assertEqual(s.dense_reason(7, 30, 8, 30), "dense_warmup")
        self.assertIsNone(s.dense_reason(8, 30, 2, 30))
        self.assertEqual(s.dense_reason(8, 30, 1, 30), "dense_boundary_block")
        self.assertEqual(s.dense_reason(29, 30, 28, 30), "dense_boundary_block")
        self.assertIsNone(s.dense_reason(29, 30, 27, 30))
        with self.assertRaises(ValueError):
            s.dense_reason(30, 30, 5, 30)

    def test_local_union_anchor_retention_and_plan_mutation(self):
        n = 3 * 64 * 64
        qb, kb = math.ceil(n / 128), math.ceil(n / 64)
        union = torch.zeros((qb, kb), dtype=torch.bool)
        union[17, kb - 1] = True
        plan = make_video_sparse_plan((3, 64, 64), sparsity=0.75,
                                      anchor_blocks=(3,), union_mask=union)
        for i in range(qb):
            row = plan.lut[i, :int(plan.valid_block_num[i])].tolist()
            self.assertEqual(row, sorted(set(row)))
            self.assertIn(0, row)  # sink retained even if omitted from anchor_blocks
            self.assertIn(3, row)
        self.assertIn(kb - 1, plan.lut[17, :int(plan.valid_block_num[17])].tolist())
        # Token (time=1,y=32,x=32) must retain the same spatial point at time=0.
        query_token = 64 * 64 + 32 * 64 + 32
        previous_frame_key = 32 * 64 + 32
        row = plan.lut[query_token // 128, :int(plan.valid_block_num[query_token // 128])].tolist()
        self.assertIn(previous_frame_key // 64, row)
        self.assertLessEqual(plan.actual_sparsity, 0.75)
        q_view = torch.empty(1).expand(1, 1, n, 128)
        plan.validate_for(q_view)
        plan.lut[0, 0] = 5
        with self.assertRaisesRegex(ValueError, "modified"):
            plan.validate_for(q_view)

    def test_h3_global_prefix_and_mixed_query_tiles_stay_dense(self):
        prefix = 1300
        plan = make_video_sparse_plan((37, 20, 20), prefix_tokens=prefix, sparsity=0.75)
        kb = math.ceil(16100 / 64)
        self.assertEqual(plan.sequence_length, 16100)
        for qb in range(math.ceil(prefix / 128)):
            self.assertEqual(int(plan.valid_block_num[qb]), kb)
        for qb in range(plan.lut.shape[0]):
            row = set(plan.lut[qb, :int(plan.valid_block_num[qb])].tolist())
            self.assertTrue(set(range(math.ceil(prefix / 64))).issubset(row))
        self.assertLess(plan.actual_sparsity, 0.75)

    def test_no_implicit_opt_in_or_autograd(self):
        q = torch.empty(1)
        kwargs = dict(plan=None, step_index=8, total_steps=30, block_index=4, total_blocks=30)
        with self.assertRaisesRegex(ValueError, "enabled=True"):
            block_sparse_sage_attention(q, q, q, **kwargs)
        with torch.enable_grad():
            with self.assertRaisesRegex(RuntimeError, "no_grad"):
                block_sparse_sage_attention(q, q, q, enabled=True, **kwargs)
        with torch.no_grad():
            with self.assertRaises(TypeError):
                block_sparse_sage_attention(q, q, q, enabled=True, **kwargs)

    def test_measured_quality_rejects_bad_and_nonfinite_outputs(self):
        r = torch.tensor([1.0, 2.0, 3.0])
        good = _quality_metrics(r, r)
        self.assertEqual(good["nrmse"], 0.0)
        self.assertAlmostEqual(good["cosine"], 1.0)
        self.assertGreater(_quality_metrics(-r, r)["nrmse"], 1.0)
        self.assertFalse(_quality_metrics(r * float("nan"), r)["finite"])
        self.assertEqual(_quality_metrics(torch.zeros(3), torch.zeros(3))["cosine"], 1.0)


@unittest.skipUnless(torch.cuda.is_available() and torch_rdna2.is_rdna2_device(0),
                     "RDNA2 ROCm required")
class TestSparseKernel(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(61)
        torch_rdna2.disable()

    @torch.no_grad()
    def test_full_lut_matches_dense_sage_bitwise_and_deterministic(self):
        q = torch.randn(1, 2, 193, 128, device="cuda", dtype=torch.float16) * 0.3
        k = torch.randn(1, 2, 257, 128, device="cuda", dtype=torch.float16) * 0.3
        v = torch.randn_like(k) * 0.3
        lut = torch.arange(5, device="cuda", dtype=torch.int32).repeat(2, 1)
        counts = torch.full((2,), 5, device="cuda", dtype=torch.int32)
        a = _raw_sparse_sage(q, k, v, lut, counts, scale=128 ** -0.5)
        b = torch_rdna2.sage_attention(q, k, v, mode="sage_v3_legacy")
        c = _raw_sparse_sage(q, k, v, lut, counts, scale=128 ** -0.5)
        self.assertTrue(torch.equal(a, b), "full LUT must preserve Sage v3 arithmetic")
        self.assertTrue(torch.equal(a, c), "sparse kernel must be bitwise deterministic")

    @torch.no_grad()
    def test_sparse_tail_and_per_head_lut_against_masked_fp32_oracle(self):
        q = torch.randn(1, 2, 193, 128, device="cuda", dtype=torch.float16) * 0.3
        k = torch.randn(1, 2, 257, 128, device="cuda", dtype=torch.float16) * 0.3
        v = torch.randn_like(k) * 0.3
        rows = [[0, 2, 4], [0, 1, 4], [1, 3, 4], [0, 2, 3]]
        lut = torch.tensor(rows, device="cuda", dtype=torch.int32)
        counts = torch.full((4,), 3, device="cuda", dtype=torch.int32)
        a = _raw_sparse_sage(q, k, v, lut, counts, scale=128 ** -0.5, lut_per_head=True)
        mask = torch.zeros((1, 2, 193, 257), device="cuda", dtype=torch.bool)
        for h in range(2):
            for qb in range(2):
                for kb in rows[h * 2 + qb]:
                    mask[0, h, qb * 128:min(193, (qb + 1) * 128), kb * 64:min(257, (kb + 1) * 64)] = True
        with sdpa_kernel(SDPBackend.MATH):
            ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=mask)
        nrmse = float((a.float() - ref).norm() / ref.norm())
        self.assertLess(nrmse, 0.01, f"masked Sage NRMSE={nrmse}")

    @torch.no_grad()
    def test_public_quality_accepts_constant_v_and_rejects_random_sparse(self):
        shape = (1, 1, 12032, 128)
        q = torch.randn(shape, device="cuda", dtype=torch.float16) * 0.3
        k = torch.randn_like(q) * 0.3
        v = torch.linspace(0.2, 1.2, 128, device="cuda", dtype=torch.float16).view(1, 1, 1, 128).expand(shape).contiguous()
        plan = make_video_sparse_plan((2, 47, 128), sparsity=0.75, local_radius=(0, 0, 0), device=q.device)
        kwargs = dict(plan=plan, enabled=True, step_index=8, total_steps=30,
                      block_index=4, total_blocks=30, return_info=True)
        out, info = block_sparse_sage_attention(q, k, v, **kwargs)
        self.assertEqual(info["path"], "sparse")
        self.assertTrue(info["quality_passed"])
        self.assertLess(float((out.float() - v.float()).norm() / v.float().norm()), 0.001)
        vr = torch.randn_like(q)
        rejected, miss = block_sparse_sage_attention(q, k, vr, **kwargs)
        self.assertEqual(miss["path"], "dense_quality_fallback")
        dense = torch_rdna2.flash_attention(q, k, vr, prefer_v2=True)
        self.assertTrue(torch.equal(rejected, dense))
        warm, warm_info = block_sparse_sage_attention(q, k, vr, **{**kwargs, "step_index": 0})
        self.assertEqual(warm_info["path"], "dense_warmup")
        self.assertTrue(torch.equal(warm, dense))


if __name__ == "__main__":
    unittest.main()
