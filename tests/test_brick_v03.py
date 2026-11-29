#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Brick padding, fused pools, inverse output, sparse oracle and safety gates."""
from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import torch_rdna2
from torch_rdna2._loader import load_extension
from torch_rdna2.brick import (
    BrickSparseConfig, BrickSparsePlan, make_brick_sparse_plan, brick_sparse_sage_attention,
    _prepare_brick, _build_brick_lut, _run_brick, _raw_brick,
)
from torch_rdna2.runtime import is_rdna2_device


class TestBrickGeometryCPU(unittest.TestCase):
    def test_incomplete_brick_inverse_and_padding(self):
        p = make_brick_sparse_plan((5, 5, 5), prefix_tokens=3)
        self.assertEqual(p.sequence_length, 128)
        self.assertEqual(p.padded_length, 640)
        self.assertEqual(p.padded_prefix_tokens, 128)
        self.assertTrue(torch.equal(p.index_map[p.inverse_map.long()], torch.arange(128, dtype=torch.int32)))
        self.assertEqual(int(p.valid_counts.sum()), 128)
        self.assertEqual(p.valid_counts[1].item(), 0)
        self.assertTrue(bool(p.mandatory[:2].all()))
        self.assertTrue(bool(p.mandatory[:, :2].all()))
        for qb in range(2, 10):
            self.assertTrue(bool(p.mandatory[qb, qb]))
        # Every non-prefix block remains one 4x4x4 brick, including edge padding.
        for start in range(128, 640, 64):
            ids = p.index_map[start:start+64]
            ids = ids[ids >= 0].tolist()
            coords = [(i - 3) // 25 for i in ids]
            self.assertLessEqual(max(coords) - min(coords), 3)

    def test_h3_geometry_prefix_and_time_tail(self):
        p = make_brick_sparse_plan((37, 20, 20), prefix_tokens=1400)
        self.assertEqual((p.sequence_length, p.padded_length), (16200, 17408))
        self.assertEqual(p.prefix_blocks, 22)
        self.assertEqual(p.valid_counts.numel(), 272)
        self.assertEqual(sorted(set(p.valid_counts.tolist())), [16, 56, 64])
        self.assertTrue(bool(p.mandatory[:22].all()))
        self.assertTrue(bool(p.mandatory[:, :22].all()))
        self.assertTrue(torch.equal(p.index_map[p.inverse_map.long()], torch.arange(16200, dtype=torch.int32)))
        moved = p.to("cpu")
        self.assertEqual(p.fingerprint, moved.fingerprint)
        with self.assertRaisesRegex(TypeError, "make_brick_sparse_plan"):
            BrickSparsePlan()
        with self.assertRaisesRegex(TypeError, "make_brick_sparse_plan"):
            replace(p, index_map=torch.full_like(p.index_map, -1))
        p.index_map[0] = -1
        with self.assertRaisesRegex(ValueError, "modified"):
            p.to("cpu")

    def test_invalid_policies_and_opt_in(self):
        for grid in ((0, 4, 4), (True, 4, 4), (4, 4)):
            with self.assertRaises(ValueError):
                make_brick_sparse_plan(grid)
        for kwargs in ({"sparsity": 0.9}, {"sparsity": float("nan")}, {"cdf_threshold": 0.2}, {"mode": "wrong"}):
            with self.assertRaises(ValueError):
                BrickSparseConfig(**kwargs)
        q = torch.empty(1)
        args = dict(plan=None, step_index=0, total_steps=4, block_index=0, total_blocks=8)
        with self.assertRaisesRegex(ValueError, "enabled=True"):
            brick_sparse_sage_attention(q, q, q, **args)
        with torch.enable_grad():
            with self.assertRaisesRegex(RuntimeError, "no_grad"):
                brick_sparse_sage_attention(q, q, q, enabled=True, **args)
        with torch.no_grad():
            with self.assertRaises(TypeError):
                brick_sparse_sage_attention(q, q, q, enabled=True, **args)


@unittest.skipUnless(torch.cuda.is_available(), "ROCm device required")
class TestBrickGPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not is_rdna2_device(0):
            raise unittest.SkipTest("RDNA2 required")
        load_extension()

    def setUp(self):
        torch.manual_seed(314159)
        torch_rdna2.disable()

    @torch.no_grad()
    def test_fused_pool_matches_valid_token_means(self):
        p = make_brick_sparse_plan((5, 5, 5), prefix_tokens=3, device="cuda")
        q = torch.randn(1, 2, 128, 128, device="cuda", dtype=torch.float16) * 0.3
        k = torch.randn_like(q) * 0.3 + 1.5
        quant, qp, kp = _prepare_brick(q, k, p, 128 ** -0.5)
        mapping = p.index_map.cpu()
        mean = k.float().mean(dim=2).reshape(2, 128)
        qf, kf = q.float().reshape(2, 128, 128), k.float().reshape(2, 128, 128)
        for block in range(p.padded_length // 64):
            ids = mapping[block*64:(block+1)*64]
            ids = ids[ids >= 0].to(device="cuda", dtype=torch.long)
            if ids.numel():
                qref = qf.index_select(1, ids).mean(dim=1)
                kref = kf.index_select(1, ids).mean(dim=1) - mean
            else:
                qref = torch.zeros_like(mean)
                kref = torch.zeros_like(mean)
            self.assertLess(float((qp[:, block] - qref).abs().max()), 1e-5)
            self.assertLess(float((kp[:, block] - kref).abs().max()), 1e-5)
        self.assertFalse(bool(quant.qbad.any()))
        self.assertFalse(bool(quant.kbad.any()))

    @torch.no_grad()
    def test_full_density_dtypes_strides_and_determinism(self):
        p = make_brick_sparse_plan((5, 5, 5), prefix_tokens=3, device="cuda")
        cfg = BrickSparseConfig(sparsity=0.0)
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for strided in (False, True):
                values = [torch.randn(1, 2, 128, 128, device="cuda", dtype=dtype) * 0.35 for _ in range(3)]
                if strided:
                    values = [x.transpose(1, 2).contiguous().transpose(1, 2) for x in values]
                q, k, v = values
                got, actual = _raw_brick(q, k, v, p, cfg, 128 ** -0.5)
                again, _ = _raw_brick(q, k, v, p, cfg, 128 ** -0.5)
                with sdpa_kernel(SDPBackend.MATH):
                    ref = F.scaled_dot_product_attention(q.double(), k.double(), v.double())
                self.assertEqual(actual, 0.0)
                self.assertEqual(got.dtype, dtype)
                self.assertTrue(got.is_contiguous())
                self.assertTrue(torch.equal(got, again))
                error = float((got.double() - ref).norm() / ref.norm())
                self.assertLess(error, 0.025, (dtype, strided, error))

    @torch.no_grad()
    def test_padding_is_excluded_and_output_is_unpermuted(self):
        p = make_brick_sparse_plan((5, 5, 5), prefix_tokens=3, device="cuda")
        q = torch.zeros((1, 1, 128, 128), device="cuda", dtype=torch.float32)
        v = torch.arange(128, device="cuda", dtype=torch.float32).view(1, 1, 128, 1).expand_as(q).contiguous()
        out, _ = _raw_brick(q, q, v, p, BrickSparseConfig(sparsity=0.0), 128 ** -0.5)
        # Padding outnumbers real tokens by four to one. A missing -inf mask
        # would dilute this result to 12.7 instead of the correct 63.5.
        self.assertLess(float((out - 63.5).abs().max()), 0.001)

    @torch.no_grad()
    def test_topk_cdf_lut_and_masked_oracle(self):
        p = make_brick_sparse_plan((5, 5, 5), prefix_tokens=3, device="cuda")
        q, k, v = [torch.randn(1, 2, 128, 128, device="cuda", dtype=torch.float16) * 0.4 for _ in range(3)]
        quant, qp, kp = _prepare_brick(q, k, p, 128 ** -0.5)
        mapping = p.index_map.cpu().tolist()
        nb = p.padded_length // 64
        mandatory = p.mandatory.cpu()
        for cfg in (BrickSparseConfig(sparsity=0.65), BrickSparseConfig(mode="cdf", cdf_threshold=0.75)):
            lut, counts, actual = _build_brick_lut(qp, kp, p, cfg, 128 ** -0.5, compute_sparsity=True)
            rows, lengths = lut.cpu().tolist(), counts.cpu().tolist()
            mask = torch.zeros((1, 2, 128, 128), device="cuda", dtype=torch.bool)
            for bh in range(2):
                for qb in range(nb):
                    r = bh * nb + qb
                    active = rows[r][:lengths[r]]
                    self.assertEqual(active, sorted(set(active)))
                    self.assertTrue(all(0 <= kb < nb for kb in active))
                    required = mandatory[qb].nonzero().flatten().tolist()
                    self.assertTrue(set(required).issubset(active))
                    qids = [i for i in mapping[qb*64:(qb+1)*64] if i >= 0]
                    kids = [i for kb in active for i in mapping[kb*64:(kb+1)*64] if i >= 0]
                    if qids:
                        qi = torch.tensor(qids, device="cuda", dtype=torch.long)
                        ki = torch.tensor(kids, device="cuda", dtype=torch.long)
                        mask[0, bh, qi[:, None], ki[None, :]] = True
            got = _run_brick(v, p, quant, lut, counts)
            with sdpa_kernel(SDPBackend.MATH):
                ref = F.scaled_dot_product_attention(q.double(), k.double(), v.double(), attn_mask=mask)
            self.assertTrue(0 <= actual <= 0.75)
            self.assertLess(float((got.double() - ref).norm() / ref.norm()), 0.025)

    @torch.no_grad()
    def test_short_scratch_rejected_before_launch(self):
        p = make_brick_sparse_plan((5, 5, 5), prefix_tokens=3, device="cuda")
        q = torch.randn(1, 1, 128, 128, device="cuda", dtype=torch.float16)
        quant, qp, kp = _prepare_brick(q, q, p, 128 ** -0.5)
        mean = torch.empty((1, 128), device="cuda", dtype=torch.float32)
        rc = int(torch.ops.torch_rdna2.brick_prepare_v03(
            q, q, p.index_map, p.valid_counts, quant.qq, quant.kq, quant.qs, quant.ks,
            mean, qp.flatten()[:-1], kp, quant.qbad, quant.kbad, 128 ** -0.5,
        ))
        self.assertLess(rc, 0)
        nb = p.padded_length // 64
        lut = torch.arange(nb, device="cuda", dtype=torch.int32).repeat(nb, 1)
        counts = torch.full((nb,), nb, device="cuda", dtype=torch.int32)
        out = torch.full_like(q, 7)
        rc = int(torch.ops.torch_rdna2.brick_attention_v03(
            q, p.index_map, lut, counts, quant.qq, quant.kq, quant.qs, quant.ks,
            quant.qbad.flatten()[:-1], quant.kbad, out,
        ))
        self.assertLess(rc, 0)
        self.assertTrue(bool((out == 7).all()))

    @torch.no_grad()
    def test_public_schedule_strict_quality_and_unchecked_gate(self):
        p = make_brick_sparse_plan((4, 64, 64), device="cuda")
        q = torch.zeros((1, 1, 16384, 128), device="cuda", dtype=torch.float32)
        v = torch.full_like(q, 3.0)
        args = dict(plan=p, enabled=True, total_steps=4, block_index=3, total_blocks=8)
        warm, warm_info = brick_sparse_sage_attention(q, q, v, step_index=0, return_info=True, **args)
        self.assertEqual(warm_info["path"], "dense_warmup")
        self.assertTrue(bool((warm == 3).all()))
        good, info = brick_sparse_sage_attention(q, q, v, step_index=1, return_info=True, **args)
        self.assertEqual(info["path"], "brick_sparse")
        self.assertTrue(info["quality_passed"])
        self.assertLess(float((good - 3).abs().max()), 0.001)
        with self.assertRaisesRegex(ValueError, "allow_unchecked=True"):
            brick_sparse_sage_attention(q, q, v, step_index=1, quality=None, **args)
        unchecked, info = brick_sparse_sage_attention(
            q, q, v, step_index=1, quality=None, allow_unchecked=True, return_info=True, **args)
        self.assertEqual(info["quality_mode"], "unchecked_opt_in")
        self.assertTrue(torch.equal(unchecked, good))
        random_v = torch.randn_like(v)
        fallback, fallback_info = brick_sparse_sage_attention(
            q, q, random_v, step_index=1, return_info=True, **args)
        self.assertEqual(fallback_info["path"], "dense_quality_fallback")
        self.assertFalse(fallback_info["quality_passed"])
        reference = torch_rdna2.flash_attention(q, q, random_v, prefer_v2=True)
        self.assertTrue(torch.equal(fallback, reference))


if __name__ == "__main__":
    unittest.main()
