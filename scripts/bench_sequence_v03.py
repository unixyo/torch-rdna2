#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Paired ABBA timings for the v0.3 D256, sequence and fused head kernels."""
from __future__ import annotations
import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
import torch_rdna2
from torch_rdna2.varlen import flash_attention_varlen, sliding_window_attention
from torch_rdna2.fused import head_rmsnorm_rope_


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def err(a, b):
    x, y = a.detach().double(), b.detach().double()
    return float(torch.linalg.vector_norm(x-y)/torch.linalg.vector_norm(y).clamp_min(1e-20))


def paired(a, b, cycles, reset=None):
    def one(fn):
        if reset:
            reset()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        result = fn()
        end.record()
        end.synchronize()
        return start.elapsed_time(end), result
    for _ in range(3):
        one(a); one(b)
    rows = {"a": [], "b": []}
    for _ in range(cycles):
        for tag, fn in (("a", a), ("b", b), ("b", b), ("a", a)):
            t, value = one(fn)
            rows[tag].append(t)
            del value
    ma, mb = (statistics.median(rows[x]) for x in ("a", "b"))
    return {"order": "ABBA", "a_raw_ms": rows["a"], "b_raw_ms": rows["b"],
            "a_median_ms": ma, "b_median_ms": mb, "speedup": ma/mb}


def math_attention(q, k, v, mask=None):
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(q,k,v,attn_mask=mask,enable_gqa=q.shape[1]!=k.shape[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=5)
    ap.add_argument("--out", default="results/sequence_fusion_bench_v03.json")
    args = ap.parse_args()
    if args.cycles < 2:
        raise ValueError("At least two ABBA cycles are required")
    torch_rdna2.disable()
    torch.manual_seed(303)
    records = {}

    # Same mathematical dense topology, MATH versus the D256 Flash specialization.
    q = torch.randn(2,16,4096,256,device="cuda",dtype=torch.float16)*.4
    k, v = torch.randn_like(q)*.4, torch.randn_like(q)*.4
    ref = math_attention(q,k,v)
    got = torch_rdna2.flash_attention(q,k,v,prefer_v2=True)
    row = paired(lambda:math_attention(q,k,v),lambda:torch_rdna2.flash_attention(q,k,v,prefer_v2=True),args.cycles)
    row.update(shape=list(q.shape),a="PyTorch MATH",b="D256 Flash",nrmse=err(got,ref),
               useful_tflops=4*2*16*4096*4096*256/(row["b_median_ms"]*1e9))
    records["d256_dense"] = row
    del q,k,v,ref,got

    q = torch.randn(1,8,4096,128,device="cuda",dtype=torch.float16)*.4
    k, v = torch.randn_like(q)*.4, torch.randn_like(q)*.4
    i = torch.arange(4096,device="cuda")
    mask = (i[None,:] <= i[:,None]) & (i[None,:] >= i[:,None]-128)
    ref = math_attention(q,k,v,mask)
    got = sliding_window_attention(q,k,v,window_size=(128,0),is_causal=True)
    row = paired(lambda:math_attention(q,k,v,mask),
                 lambda:sliding_window_attention(q,k,v,window_size=(128,0),is_causal=True),args.cycles)
    row.update(shape=list(q.shape),window=[128,0],a="Masked MATH",b="Native tile clamp",nrmse=err(got,ref))
    records["sliding_causal_w128"] = row
    del q,k,v,mask,ref,got,i

    lengths = [127,513,1024,2048]
    offsets = [0]
    for n in lengths:offsets.append(offsets[-1]+n)
    cu = torch.tensor(offsets,device="cuda",dtype=torch.int32)
    q = (torch.randn(offsets[-1],8,128,device="cuda",dtype=torch.float16)*.4).requires_grad_()
    k = (torch.randn_like(q)*.4).requires_grad_()
    v = (torch.randn_like(q)*.4).requires_grad_()
    do = torch.randn_like(q)*.3
    def loop_fwd():
        outs=[]
        for a,b in zip(offsets[:-1],offsets[1:]):
            qq,kk,vv=(x[a:b].transpose(0,1).unsqueeze(0) for x in (q,k,v))
            outs.append(torch_rdna2.flash_attention(qq,kk,vv,is_causal=True,prefer_v2=True).squeeze(0).transpose(0,1))
        return torch.cat(outs)
    def packed_fwd():
        return flash_attention_varlen(q,k,v,cu,cu,max(lengths),max(lengths),is_causal=True)
    def fb(fn):
        out=fn()
        grads=torch.autograd.grad(out,(q,k,v),do)
        return out,grads
    ref,got=loop_fwd(),packed_fwd()
    row=paired(loop_fwd,packed_fwd,args.cycles)
    row.update(lengths=lengths,a="Per-sequence Flash loop",b="Packed device cu_seqlens",nrmse=err(got,ref),
               padding_fraction=1-sum(lengths)/(len(lengths)*max(lengths)))
    records["varlen_forward"]=row
    records["varlen_forward_backward"]=paired(lambda:fb(loop_fwd),lambda:fb(packed_fwd),args.cycles)
    del q,k,v,ref,got,do,cu

    original=torch.randn(1,4096,3*32*128,device="cuda",dtype=torch.float32)
    buf=original.clone()
    q,k,v=(x.view(1,4096,32,128) for x in buf.split(32*128,dim=-1))
    gamma=torch.randn(128,device="cuda",dtype=torch.bfloat16)*.1+1
    angle=torch.randn(1,4096,1,48,device="cuda")
    f=torch.stack((angle.cos(),-angle.sin(),angle.sin(),angle.cos()),dim=-1).reshape(1,4096,1,48,2,2)
    def reset():buf.copy_(original)
    def eager():
        for x in (q,k):
            y=x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-5)*gamma
            a,b=y[...,:48],y[...,48:96]
            y=torch.cat((a*f[...,0,0]+b*f[...,0,1],a*f[...,1,0]+b*f[...,1,1],y[...,96:]),dim=-1)
            x.copy_(y)
        return q,k
    def fused():
        head_rmsnorm_rope_(q,k,f,gamma,gamma,eps=1e-5,rot_dim=96)
        return q,k
    reset();eager();qr,kr=q.clone(),k.clone()
    reset();fused()
    error=max(err(q,qr),err(k,kr))
    row=paired(eager,fused,args.cycles,reset)
    row.update(shape=list(q.shape),rot_dim=96,gamma_dtype=str(gamma.dtype),
               a="Eager RMS and split-half rotation",b="Fused Wave32",nrmse=error)
    records["head_rmsnorm_rope"]=row
    del original,buf,q,k,v,gamma,angle,f,qr,kr
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    report={"schema":1,"torch":torch.__version__,"hip":torch.version.hip,
            "device":torch.cuda.get_device_name(0),"cases":records,
            "binaries":{p.name:digest(p) for p in (ROOT/"python/torch_rdna2/_C.abi3.so",ROOT/"python/torch_rdna2/_lib/librdna2_kernels.so")},
            "timing":"CUDA event paired ABBA; warmup3; input reset excluded for in-place fusion",
            "finite_numeric_gates":all(v.get("nrmse",0)<.006 for v in records.values())}
    path=(ROOT/args.out).resolve()
    if not path.is_relative_to(ROOT):raise ValueError("Output must remain inside the workspace")
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
    return 0 if report["finite_numeric_gates"] else 1


if __name__=="__main__":
    raise SystemExit(main())
