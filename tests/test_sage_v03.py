#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Sage v3.5/v5 arithmetic, layout, nonfinite and padded V-scratch contracts."""
from __future__ import annotations

import math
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
from torch_rdna2.runtime import is_rdna2_device
from torch_rdna2.sdpa import sage_attention


def _nrmse(a, b):
    a, b = a.double(), b.double()
    return float((a - b).square().mean().sqrt() / b.square().mean().sqrt().clamp_min(1e-12))


def _math(q, k, v, causal=False, scale=None):
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(
            q.double(), k.double(), v.double(), is_causal=causal, scale=scale,
        )


def _bshd(x):
    return x.transpose(1, 2).contiguous().transpose(1, 2)


@unittest.skipUnless(torch.cuda.is_available(), "ROCm GPU required")
class TestSageV03(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not is_rdna2_device(0):
            raise unittest.SkipTest("RDNA2 required")
        load_extension()

    def setUp(self):
        torch_rdna2.disable()
        torch.manual_seed(303)

    def _modes(self):
        modes = ["sage_v35"]
        if hasattr(torch.ops.torch_rdna2, "sdpa_sage2_v5"):
            modes.append("sage2_v5")
        return modes

    @torch.no_grad()
    def test_mixed_dtype_strided_causal_and_tail_math_oracle(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for nk in (65, 127, 129):
                q = _bshd(torch.randn(2, 2, 133, 128, device="cuda", dtype=dtype))
                k = _bshd(torch.randn(2, 2, nk, 128, device="cuda", dtype=dtype))
                v = _bshd(torch.randn_like(k))
                for causal in (False, True):
                    reference = _math(q, k, v, causal)
                    for mode in self._modes():
                        with self.subTest(dtype=dtype, nk=nk, causal=causal, mode=mode):
                            out = sage_attention(q, k, v, mode=mode, is_causal=causal)
                            self.assertEqual(out.dtype, dtype)
                            self.assertEqual(out.shape, q.shape)
                            self.assertTrue(bool(out.isfinite().all()))
                            self.assertLess(_nrmse(out, reference), .04 if mode == "sage2_v5" else .025)

    @torch.no_grad()
    def test_v35_legacy_centering_determinism_and_layout(self):
        q, k, v = (torch.randn(1, 3, 385, 128, device="cuda", dtype=torch.float16) for _ in range(3))
        k = k + 7
        baseline = sage_attention(q, k, v, mode="sage_v3_legacy")
        reference = _math(q, k, v)
        out = sage_attention(_bshd(q), _bshd(k), _bshd(v), mode="sage_v35")
        again = sage_attention(_bshd(q), _bshd(k), _bshd(v), mode="sage_v35")
        self.assertTrue(torch.equal(out, again))
        self.assertLess(_nrmse(out, reference), .025)
        # Same 64-token Q/K quantizers, different 128-token online-softmax/PV grouping.
        self.assertLess(_nrmse(out, baseline), .006)
        contiguous = sage_attention(q, k, v, mode="sage_v35")
        self.assertLess(_nrmse(contiguous, out), 1e-7)
        self.assertTrue(torch.equal(sage_attention(q, k, v), contiguous))
        with self.assertRaises(ValueError):
            sage_attention(q, k, v, mode="sage_v35", smooth_k=False)

    @torch.no_grad()
    def test_zero_and_negative_scale(self):
        q = torch.randn(1, 2, 141, 128, device="cuda", dtype=torch.float16)
        k, v = (torch.randn(1, 2, 257, 128, device="cuda", dtype=torch.float16) for _ in range(2))
        for scale in (0.0, -128 ** -.5):
            for causal in (False, True):
                reference = _math(q, k, v, causal, scale)
                for mode in self._modes():
                    with self.subTest(mode=mode, scale=scale, causal=causal):
                        out = sage_attention(q, k, v, mode=mode, scale=scale, is_causal=causal)
                        self.assertTrue(bool(out.isfinite().all()))
                        self.assertLess(_nrmse(out, reference), .04 if mode == "sage2_v5" else .025)

    @torch.no_grad()
    def test_nonfinite_q_rows_and_causal_k_mask(self):
        q, k, v = (torch.randn(1, 1, 129, 128, device="cuda", dtype=torch.float16) for _ in range(3))
        for mode in self._modes():
            for bad in (math.nan, math.inf):
                with self.subTest(mode=mode, bad=bad):
                    qb = q.clone()
                    qb[0, 0, 66, 2] = bad
                    out = sage_attention(qb, k, v, mode=mode)
                    self.assertTrue(bool(out[0, 0, 66].isnan().all()))
                    self.assertTrue(bool(out[0, 0, :66].isfinite().all()))
                    self.assertTrue(bool(out[0, 0, 67:].isfinite().all()))
            kb = k.clone()
            kb[0, 0, 70, 2] = math.nan
            out = sage_attention(q, kb, v, mode=mode, is_causal=True)
            self.assertTrue(bool(out[0, 0, :70].isfinite().all()))
            self.assertTrue(bool(out[0, 0, 70:].isnan().all()))

    @torch.no_grad()
    def test_v4_v5_tail_padding_and_short_scratch_rejection(self):
        modes = ["sage2_v4"] + [m for m in self._modes() if m == "sage2_v5"]
        for nk in (65, 127, 129):
            q = torch.randn(1, 1, 131, 128, device="cuda", dtype=torch.float16)
            k, v = (torch.randn(1, 1, nk, 128, device="cuda", dtype=torch.float16) for _ in range(2))
            ref = _math(q, k, v)
            nb = (nk + 63) // 64
            for mode in modes:
                with self.subTest(mode=mode, nk=nk):
                    out = sage_attention(q, k, v, mode=mode)
                    self.assertTrue(bool(out.isfinite().all()))
                    self.assertLess(_nrmse(out, ref), .05)
                    op = getattr(torch.ops.torch_rdna2, "sdpa_" + mode)
                    qq, kq = torch.empty_like(q, dtype=torch.int8), torch.empty_like(k, dtype=torch.int8)
                    qs = torch.empty((1, 4), device="cuda")
                    ks = torch.empty((1, nb), device="cuda")
                    mean = torch.empty((1, 128), device="cuda")
                    pack = torch.empty((1, nb * 16, 128), device="cuda", dtype=torch.int32)
                    scales = torch.empty((1, nb, 128), device="cuda")
                    sums = torch.empty((1, nb, 128), device="cuda", dtype=torch.int32)
                    vm = torch.empty((1, 128), device="cuda")
                    canary = torch.full_like(q, 17)
                    for short in ("pack", "scale", "sum"):
                        args = [
                            q, k, v, qq, kq, qs, ks, mean,
                            pack.flatten()[:-1] if short == "pack" else pack,
                            scales.flatten()[:-1] if short == "scale" else scales,
                            sums.flatten()[:-1] if short == "sum" else sums,
                            vm, canary, False, True, 128 ** -.5,
                        ]
                        self.assertLess(int(op(*args)), 0)
                        self.assertTrue(bool((canary == 17).all()))

    @torch.no_grad()
    def test_misaligned_views_and_grad_rejection(self):
        n = 129
        xs = []
        for _ in range(3):
            storage = torch.randn(n * 128 + 1, device="cuda", dtype=torch.float16)
            xs.append(storage[1:].view(1, 1, n, 128))
        for mode in self._modes():
            with self.subTest(mode=mode):
                out = sage_attention(*xs, mode=mode)
                self.assertLess(_nrmse(out, _math(*xs)), .04 if mode == "sage2_v5" else .025)
                with self.assertRaises(RuntimeError):
                    sage_attention(xs[0].detach().requires_grad_(), xs[1], xs[2], mode=mode)


if __name__ == "__main__":
    unittest.main()
