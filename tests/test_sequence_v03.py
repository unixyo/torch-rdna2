# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Independent FP32/FP64 oracles for v0.3 sequence and head-fusion kernels."""
from __future__ import annotations
import math
from pathlib import Path
import sys
import unittest
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
import torch.nn.functional as F
import torch_rdna2
from torch_rdna2.varlen import flash_attention_varlen, sliding_window_attention
from torch_rdna2.fused import head_rmsnorm_rope_, nd_rope_frequencies


def nrmse(x, y):
    return float(torch.linalg.vector_norm(x.detach().double()-y.detach().double()) /
                 torch.linalg.vector_norm(y.detach().double()).clamp_min(1e-20))


def reference(q, k, v, causal=False, window=(-1, -1)):
    nq, nk = q.shape[-2], k.shape[-2]
    iq = torch.arange(nq, device=q.device)[:, None]
    ik = torch.arange(nk, device=q.device)[None, :]
    mask = torch.ones((nq, nk), device=q.device, dtype=torch.bool)
    if causal:
        mask &= ik <= iq
    if window[0] >= 0:
        mask &= ik >= iq-window[0]
    if window[1] >= 0:
        mask &= ik <= iq+window[1]
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                               enable_gqa=q.shape[-3] != k.shape[-3])


@unittest.skipUnless(torch.cuda.is_available() and torch_rdna2.is_rdna2_device(0), "RDNA2 required")
class TestSequenceV03(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(301)
        torch_rdna2.disable()

    def tearDown(self):
        torch_rdna2.disable()

    def test_d256_strided_gqa_causal(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for causal in (False, True):
                q = (torch.randn(2, 139, 8, 256, device="cuda", dtype=dtype)*.4).transpose(1, 2)
                k = (torch.randn(2, 173, 2, 256, device="cuda", dtype=dtype)*.4).transpose(1, 2)
                v = (torch.randn_like(k)*.4)
                got = torch_rdna2.flash_attention(q, k, v, is_causal=causal, prefer_v2=True)
                ref = reference(q.float(), k.float(), v.float(), causal)
                self.assertLess(nrmse(got, ref), .006 if dtype == torch.bfloat16 else .0015)
                self.assertTrue(torch.equal(got, torch_rdna2.flash_attention(q, k, v, is_causal=causal, prefer_v2=True)))

    def test_window_forward_backward_edges(self):
        for d in (64, 128):
            for causal, window in ((False, (0, 0)), (False, (31, 17)), (True, (128, 0)), (False, (-1, 5))):
                q = (torch.randn(1, 6, 137, d, device="cuda", dtype=torch.float16)*.3).requires_grad_()
                k = (torch.randn(1, 2, 193, d, device="cuda", dtype=torch.float16)*.3).requires_grad_()
                v = (torch.randn_like(k)*.3).requires_grad_()
                qr, kr, vr = (x.detach().float().requires_grad_() for x in (q, k, v))
                got = sliding_window_attention(q, k, v, is_causal=causal, window_size=window)
                ref = reference(qr, kr, vr, causal, window)
                do = torch.randn_like(got)*.3
                got.backward(do); ref.backward(do.float())
                self.assertLess(nrmse(got, ref), .0015)
                for a, b in ((q.grad, qr.grad), (k.grad, kr.grad), (v.grad, vr.grad)):
                    if bool(torch.count_nonzero(b) == 0):
                        # A one-key softmax has exactly zero Q/K derivative.
                        # Relative error is undefined for this zero oracle;
                        # allow only 2e-7 of absolute noise in this FP16 result.
                        self.assertLessEqual(float(a.detach().abs().max()), 2e-7)
                    else:
                        self.assertLess(nrmse(a, b), .004)
                again = sliding_window_attention(q.detach(), k.detach(), v.detach(), is_causal=causal, window_size=window)
                self.assertTrue(torch.equal(got, again))

    def test_varlen_gqa_empty_sequences_forward_backward(self):
        qlens, klens = [0, 1, 65, 130], [11, 0, 79, 73]
        cql, ckl = [0], [0]
        for n in qlens:cql.append(cql[-1]+n)
        for n in klens:ckl.append(ckl[-1]+n)
        cq = torch.tensor(cql, device="cuda", dtype=torch.int32)
        ck = torch.tensor(ckl, device="cuda", dtype=torch.int32)
        for d in (64, 128):
            for causal, window in ((False, (-1, -1)), (True, (47, 0))):
                q = (torch.randn(cql[-1], 6, d, device="cuda", dtype=torch.float16)*.3).requires_grad_()
                k = (torch.randn(ckl[-1], 2, d, device="cuda", dtype=torch.float16)*.3).requires_grad_()
                v = (torch.randn_like(k)*.3).requires_grad_()
                qr, kr, vr = (x.detach().float().requires_grad_() for x in (q, k, v))
                refs = []
                for b, (nq, nk) in enumerate(zip(qlens, klens)):
                    qb = qr[cql[b]:cql[b+1]].transpose(0, 1).unsqueeze(0)
                    kb = kr[ckl[b]:ckl[b+1]].transpose(0, 1).unsqueeze(0)
                    vb = vr[ckl[b]:ckl[b+1]].transpose(0, 1).unsqueeze(0)
                    if nq == 0:
                        continue
                    if nk == 0:
                        refs.append(qr[cql[b]:cql[b+1]]*0)
                    else:
                        refs.append(reference(qb, kb, vb, causal, window).squeeze(0).transpose(0, 1))
                ref = torch.cat(refs, dim=0)
                got, status = flash_attention_varlen(q, k, v, cq, ck, max(qlens), max(klens),
                                                     is_causal=causal, window_size=window, return_status=True)
                self.assertEqual(status.item(), 0)
                self.assertLess(nrmse(got, ref), .0015)
                do = torch.randn_like(got)*.3
                got.backward(do); ref.backward(do.float())
                for a, b in ((q.grad, qr.grad), (k.grad, kr.grad), (v.grad, vr.grad)):
                    self.assertLess(nrmse(a, b), .004)
                again = flash_attention_varlen(q.detach(), k.detach(), v.detach(), cq, ck, max(qlens), max(klens),
                                               is_causal=causal, window_size=window)
                self.assertTrue(torch.equal(got, again))
                # A sequence with no query tokens contributes exactly zero KV gradients.
                self.assertEqual(float(k.grad[:klens[0]].abs().max()), 0.0)
                self.assertEqual(float(v.grad[:klens[0]].abs().max()), 0.0)

    def test_varlen_bad_device_offsets_fail_closed(self):
        q = torch.randn(16, 4, 64, device="cuda", dtype=torch.float16, requires_grad=True)
        k = torch.randn(16, 2, 64, device="cuda", dtype=torch.float16, requires_grad=True)
        v = torch.randn_like(k, requires_grad=True)
        ck = torch.tensor([0, 8, 16], device="cuda", dtype=torch.int32)
        for bad in ([0, -1, 16], [0, 17, 16], [0, 8, 15], [0, -2147483648, 2147483647]):
            cq = torch.tensor(bad, device="cuda", dtype=torch.int32)
            out, status = flash_attention_varlen(q, k, v, cq, ck, 8, 8, return_status=True)
            self.assertNotEqual(status.item(), 0)
            self.assertEqual(float(out.detach().abs().max()), 0.0)
            out.sum().backward()
            for x in (q, k, v):
                self.assertEqual(float(x.grad.abs().max()), 0.0)
                x.grad = None

    def test_varlen_all_empty_queries(self):
        cq = torch.tensor([0, 0, 0], device="cuda", dtype=torch.int32)
        ck = torch.tensor([0, 3, 7], device="cuda", dtype=torch.int32)
        q = torch.empty(0, 4, 64, device="cuda", dtype=torch.float16, requires_grad=True)
        k = torch.randn(7, 2, 64, device="cuda", dtype=torch.float16, requires_grad=True)
        v = torch.randn_like(k, requires_grad=True)
        out, status = flash_attention_varlen(q, k, v, cq, ck, 0, 4, return_status=True)
        self.assertEqual(out.numel(), 0)
        self.assertEqual(status.item(), 0)
        out.sum().backward()
        self.assertEqual(float(k.grad.abs().max()), 0.0)
        self.assertEqual(float(v.grad.abs().max()), 0.0)

    def test_head_norm_rope_h3_shared_qkv_gamma_and_tail(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            base = torch.randn(1, 17, 3*4*128, device="cuda", dtype=dtype)*2
            q, k, v = (x.view(1, 17, 4, 128) for x in base.split(4*128, dim=-1))
            q0, k0, v0 = q.clone(), k.clone(), v.clone()
            qg = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16)*.1+1
            kg = torch.randn(128, device="cuda", dtype=torch.float32)*.1+1
            angles = torch.randn(1, 17, 1, 48, device="cuda")*.7
            f = torch.stack((angles.cos(), -angles.sin(), angles.sin(), angles.cos()), dim=-1).view(1,17,1,48,2,2)
            def oracle(x, g):
                z = x.double()*torch.rsqrt(x.double().square().mean(-1, keepdim=True)+1e-5)*g.double()
                a, b = z[..., :48], z[..., 48:96]
                ff = f.double()
                return torch.cat((a*ff[...,0,0]+b*ff[...,0,1],
                                  a*ff[...,1,0]+b*ff[...,1,1], z[...,96:]), dim=-1)
            qr, kr = oracle(q0,qg), oracle(k0,kg)
            metadata = (q.stride(), k.stride(), q.storage_offset(), k.storage_offset())
            self.assertIsNone(head_rmsnorm_rope_(q,k,f,qg,kg,eps=1e-5,rot_dim=96))
            self.assertLess(nrmse(q,qr), .006 if dtype == torch.bfloat16 else .001 if dtype == torch.float16 else 2e-6)
            self.assertLess(nrmse(k,kr), .006 if dtype == torch.bfloat16 else .001 if dtype == torch.float16 else 2e-6)
            self.assertTrue(torch.equal(v,v0))
            self.assertEqual(metadata,(q.stride(),k.stride(),q.storage_offset(),k.storage_offset()))

    def test_head_norm_rope_all_static_gamma_routes(self):
        # Every D / activation / Q-gamma / K-gamma specialization is exercised.
        # Unequal head counts also cover inactive K waves in the shared grid.
        types = (torch.float32, torch.float16, torch.bfloat16)
        for d, rot in ((64, 48), (128, 96), (256, 224)):
            half = rot//2
            angles = torch.randn(2, 3, 1, half, device="cuda")*.7
            f = torch.stack((angles.cos(), -angles.sin(), angles.sin(), angles.cos()),
                            dim=-1).view(2, 3, 1, half, 2, 2)
            ff = f.double()
            for dtype in types:
                for qdt in types:
                    for kdt in types:
                        with self.subTest(d=d, io=dtype, qgamma=qdt, kgamma=kdt):
                            q = torch.randn(2, 3, 3, d, device="cuda", dtype=dtype)*2
                            k = torch.randn(2, 3, 2, d, device="cuda", dtype=dtype)*2
                            qg = torch.randn(3, d, device="cuda", dtype=qdt)*.1+1
                            # Cover shared and per-head K gamma with every IO/D.
                            kgshape = (d,) if qdt == torch.float32 else (2, d)
                            kg = torch.randn(kgshape, device="cuda", dtype=kdt)*.1+1
                            def oracle(x, g):
                                z = x.double()*torch.rsqrt(x.double().square().mean(-1, keepdim=True)+1e-5)*g.double()
                                a, b = z[..., :half], z[..., half:rot]
                                return torch.cat((a*ff[...,0,0]+b*ff[...,0,1],
                                                  a*ff[...,1,0]+b*ff[...,1,1],
                                                  z[...,rot:]), dim=-1)
                            qr, kr = oracle(q, qg), oracle(k, kg)
                            head_rmsnorm_rope_(q, k, f, qg, kg, eps=1e-5, rot_dim=rot)
                            tol = .006 if dtype == torch.bfloat16 else .001 if dtype == torch.float16 else 2e-6
                            self.assertLess(nrmse(q, qr), tol)
                            self.assertLess(nrmse(k, kr), tol)

    def test_nd_positions_and_offsets_independent_of_storage(self):
        pos = torch.tensor([[[0,1,2],[3,4,5]]], device="cuda")
        inv = torch.tensor([1., .1, .01, .001], device="cuda")
        got = nd_rope_frequencies(pos,inv,(2,2,4),offsets=(10,-2,.5))
        theta = torch.stack((pos[...,0]+10,(pos[...,1]-2)*.1,
                             (pos[...,2]+.5)*.01,(pos[...,2]+.5)*.001),dim=-1)
        self.assertTrue(torch.allclose(got[:,:,0,:,0,0],theta.cos()))
        self.assertTrue(torch.allclose(got[:,:,0,:,1,0],theta.sin()))


if __name__ == "__main__":
    unittest.main()
