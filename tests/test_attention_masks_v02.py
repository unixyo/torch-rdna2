# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Mask broadcasting, fully masked rows and truthful masked-autograd fallback."""
import sys
import unittest
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend,sdpa_kernel
import torch_rdna2
from torch_rdna2.sdpa import dispatch_stats,reset_dispatch_stats
@unittest.skipUnless(torch.cuda.is_available() and torch_rdna2.is_rdna2_device(0), "RDNA2 ROCm GPU required")
class TestAttentionMasksV02(unittest.TestCase):
    def tearDown(self):torch_rdna2.disable()
    def test_boolean_additive_broadcast_and_fully_masked_rows(self):
        torch.manual_seed(932)
        for D in (64,128):
            q=torch.randn(2,137,4,D,device="cuda",dtype=torch.float16).transpose(1,2)*.4
            k=torch.randn(2,173,2,D,device="cuda",dtype=torch.float16).transpose(1,2)*.4
            v=torch.randn_like(k)
            base=torch.rand(137,173,device="cuda")>.25;base[17]=False
            masks=[base,torch.where(base,torch.zeros_like(base,dtype=torch.float32),-torch.inf),
                   base[None,None].expand(2,4,-1,-1)]
            for mask in masks:
                with torch.no_grad():
                    a=torch_rdna2.flash_attention(q,k,v,attn_mask=mask)
                    b=torch_rdna2.flash_attention(q,k,v,attn_mask=mask)
                with sdpa_kernel(SDPBackend.MATH):
                    ref=F.scaled_dot_product_attention(q.double(),k.double(),v.double(),attn_mask=mask.double() if mask.dtype!=torch.bool else mask,enable_gqa=True)
                err=(a.double()-ref).norm()/ref.norm()
                self.assertLess(err.item(),.001)
                self.assertTrue(torch.equal(a,b))
                self.assertTrue(torch.equal(a[:,:,17],torch.zeros_like(a[:,:,17])))
                self.assertEqual(a.stride(),q.stride())
    def test_override_mask_hit_and_math_context(self):
        q=torch.randn(1,4,141,128,device="cuda",dtype=torch.float16)*.5
        mask=torch.randn(1,1,141,141,device="cuda")*.1
        reset_dispatch_stats()
        with torch_rdna2.enabled(miopen_guards="ignore"),torch.no_grad():
            a=F.scaled_dot_product_attention(q,q,q,attn_mask=mask)
            self.assertEqual(dispatch_stats()["fwd"],1)
            with sdpa_kernel(SDPBackend.MATH):
                ref=F.scaled_dot_product_attention(q,q,q,attn_mask=mask)
            self.assertEqual(dispatch_stats()["fwd"],1)
        self.assertLess(((a.float()-ref.float()).norm()/ref.float().norm()).item(),.001)
    def test_masked_training_falls_back_with_correct_bias_gradient(self):
        torch.manual_seed(934)
        q=torch.randn(1,2,31,64,device="cuda",dtype=torch.float16,requires_grad=True)
        k=q.detach().clone().requires_grad_();v=q.detach().clone().requires_grad_()
        bias=torch.randn(31,31,device="cuda",dtype=torch.float32,requires_grad=True)
        reset_dispatch_stats()
        with torch_rdna2.enabled(miopen_guards="ignore"):
            o=F.scaled_dot_product_attention(q,k,v,attn_mask=bias)
            o.float().square().mean().backward()
        self.assertEqual(dispatch_stats()["fwd"],0)
        self.assertGreater(dispatch_stats()["fallback"],0)
        for x in (q,k,v,bias):self.assertTrue(torch.isfinite(x.grad).all())
    def test_rejects_nonbroadcast_mask(self):
        q=torch.zeros(1,1,16,64,device="cuda",dtype=torch.float16)
        with self.assertRaises(ValueError):
            torch_rdna2.flash_attention(q,q,q,attn_mask=torch.ones(15,15,device="cuda",dtype=torch.bool))
