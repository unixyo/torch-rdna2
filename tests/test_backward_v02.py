#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Native BSHD/GQA backward: strict oracle, no-copy contract and FP64 finite differences."""
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend,sdpa_kernel
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"python"))
import torch_rdna2
from torch_rdna2.sdpa import _run_fa2_bwd
from torch_rdna2._loader import load_extension

def nrmse(a,b):
    a=a.detach().double();b=b.detach().double()
    return float(torch.linalg.vector_norm(a-b)/(torch.linalg.vector_norm(b)+1e-20))

@unittest.skipUnless(torch.cuda.is_available() and torch_rdna2.is_rdna2_device(0),"RDNA2 ROCm required")
class TestNativeBackwardV02(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(571);torch_rdna2.disable();load_extension()
    def tearDown(self):
        torch_rdna2.disable()
    def tensors(self,D=128,NQ=97,NK=113,Hq=8,Hk=2,B=2):
        def x(H,S):
            return (torch.randn(B,S,H,D,device="cuda",dtype=torch.float16)*0.4).transpose(1,2)
        return x(Hq,NQ),x(Hk,NK),x(Hk,NK)
    def forward_buffers(self,q,k,v,causal=False):
        o=torch.empty_like(q);lse=torch.empty(q.shape[:3],device=q.device,dtype=torch.float32)
        rc=torch.ops.torch_rdna2.sdpa_v2_fwd(q,k,v,o,lse,causal,1/math.sqrt(q.shape[-1]))
        self.assertEqual(int(rc),0)
        return o,lse
    def test_native_bshd_gqa_strict_gradients_and_determinism(self):
        for D in(64,128):
          for causal in(False,True):
            q,k,v=self.tensors(D=D,NK=97 if causal else 113)
            o,lse=self.forward_buffers(q,k,v,causal);go=torch.randn_like(q)*0.4
            grads=_run_fa2_bwd(go,q,k,v,o,lse,is_causal=causal,scale=1/math.sqrt(D))
            twice=_run_fa2_bwd(go,q,k,v,o,lse,is_causal=causal,scale=1/math.sqrt(D))
            qr,kr,vr=[x.double().detach().requires_grad_() for x in(q,k,v)]
            with sdpa_kernel(SDPBackend.MATH):
                ref=F.scaled_dot_product_attention(qr,kr,vr,is_causal=causal,enable_gqa=True)
            refs=torch.autograd.grad(ref,(qr,kr,vr),go.double())
            self.assertLess(nrmse(o,ref),0.001)
            for got,again,target,inp in zip(grads,twice,refs,(q,k,v)):
                self.assertEqual(got.stride(),inp.stride())
                self.assertTrue(torch.equal(got,again))
                self.assertLess(nrmse(got,target),0.001)
    def test_aligned_native_backward_does_not_materialize_inputs(self):
        q,k,v=self.tensors();o,lse=self.forward_buffers(q,k,v);go=torch.randn_like(q)
        with patch.object(torch.Tensor,"contiguous",side_effect=AssertionError("unexpected contiguous copy")),patch.object(torch.Tensor,"repeat_interleave",side_effect=AssertionError("unexpected grouped KV expansion")):
            grads=_run_fa2_bwd(go,q,k,v,o,lse,is_causal=False,scale=1/math.sqrt(128))
        for g in grads:self.assertTrue(bool(torch.isfinite(g).all()))
    def test_fp64_central_difference_at_fp16_representable_points(self):
        q,k,v=self.tensors(D=128,NQ=7,NK=9,Hq=4,Hk=2,B=1)
        o,lse=self.forward_buffers(q,k,v);go=torch.randn_like(q)*0.4
        grad=_run_fa2_bwd(go,q,k,v,o,lse,is_causal=False,scale=1/math.sqrt(128))
        xs=[x.detach().double() for x in(q,k,v)];go64=go.double();h=1e-4
        def loss():
            kk=xs[1].repeat_interleave(2,dim=1);vv=xs[2].repeat_interleave(2,dim=1)
            return (((xs[0]@kk.transpose(-2,-1))/math.sqrt(128)).softmax(-1)@vv*go64).sum()
        fd=[];got=[]
        for j,x in enumerate(xs):
          n=x.numel()
          for pos in(0,n//13,n//7,n//3,n//2,n-1):
            idx=tuple(int(v) for v in torch.unravel_index(torch.tensor(pos),x.shape))
            value=float(x[idx]);x[idx]=value+h;plus=float(loss());x[idx]=value-h;minus=float(loss());x[idx]=value
            fd.append((plus-minus)/(2*h));got.append(float(grad[j][idx]))
        self.assertLess(nrmse(torch.tensor(got,dtype=torch.float64),torch.tensor(fd,dtype=torch.float64)),0.001)
if __name__=="__main__":unittest.main()
