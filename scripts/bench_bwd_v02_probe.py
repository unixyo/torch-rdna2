#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Native-layout backward parity, FP64 central differences and paired ABBA."""
import argparse, ctypes as C, gc, json, math, statistics, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"python"))
import torch_rdna2
torch_rdna2.disable()
P=C.c_void_p; I=C.c_int; F32=C.c_float
def load(path):
    lib=C.CDLL(str(path))
    lib.fa2_v3_bwd.argtypes=[P]*10+[C.POINTER(C.c_int64)]+[I]*8+[F32,P]
    lib.fa2_v3_bwd.restype=I
    lib.fa2_v2_bwd.argtypes=[P]*10+[I]*6+[F32,P]
    lib.fa2_v2_bwd.restype=I
    return lib
def nrmse(a,b):
    a=a.detach().double();b=b.detach().double()
    return float(torch.linalg.vector_norm(a-b)/(torch.linalg.vector_norm(b)+1e-20))
def allocate(B,Hq,Hk,NQ,NK,D,bshd=False):
    def t(H,S):
        x=torch.randn((B,S,H,D) if bshd else (B,H,S,D),device="cuda",dtype=torch.float16)*0.4
        return x.transpose(1,2) if bshd else x
    q,k,v=t(Hq,NQ),t(Hk,NK),t(Hk,NK)
    o=torch.empty_like(q);do=torch.randn_like(q)*0.4
    lse=torch.empty((B,Hq,NQ),device="cuda",dtype=torch.float32)
    delta=torch.empty_like(lse);dq,dk,dv=torch.empty_like(q),torch.empty_like(k),torch.empty_like(v)
    return [q,k,v,o,do,lse,delta,dq,dk,dv]
def forward(ts,causal):
    q,k,v,o,do,lse,delta,dq,dk,dv=ts
    rc=int(torch.ops.torch_rdna2.sdpa_v2_fwd(q,k,v,o,lse,causal,1/math.sqrt(q.shape[-1])))
    if rc:raise RuntimeError(("forward",rc))
def runner(lib,ts,causal,variant=1,old=False):
    q,k,v,o,do,lse,delta,dq,dk,dv=ts
    B,Hq,NQ,D=q.shape;Hk=k.shape[1];NK=k.shape[2]
    vals=(C.c_int64*24)(*[s for t in(q,k,v,o,do,dq,dk,dv) for s in t.stride()[:3]])
    ptrs=[P(t.data_ptr()) for t in ts]
    stream=P(torch.cuda.current_stream().cuda_stream)
    if old:
        def fn():
            rc=lib.fa2_v2_bwd(*ptrs,B*Hq,NQ,NK,D,int(causal),variant,1/math.sqrt(D),stream)
            if rc:raise RuntimeError(("old_backward",rc))
    else:
        def fn():
            rc=lib.fa2_v3_bwd(*ptrs,vals,B,Hq,Hk,NQ,NK,D,int(causal),variant,1/math.sqrt(D),stream)
            if rc:raise RuntimeError(("new_backward",rc))
    return fn
def oracle(ts,causal):
    q,k,v,o,do,*_=ts
    qr,kr,vr=[x.detach().double().requires_grad_() for x in(q,k,v)]
    groups=q.shape[1]//k.shape[1]
    kk=kr.repeat_interleave(groups,dim=1);vv=vr.repeat_interleave(groups,dim=1)
    s=qr@kk.transpose(-2,-1)/math.sqrt(q.shape[-1])
    if causal:
        m=torch.ones(s.shape[-2:],device=s.device,dtype=torch.bool).tril()
        s=s.masked_fill(~m,-float("inf"))
    ref=s.softmax(-1)@vv
    grads=torch.autograd.grad(ref,(qr,kr,vr),do.double())
    return ref.detach(),[g.detach() for g in grads]
def timed(fn,repeat=5):
    a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(repeat):fn()
    b.record();b.synchronize()
    return a.elapsed_time(b)/repeat
def abba(a,b,rounds=4):
    for _ in range(3):a();b()
    torch.cuda.synchronize()
    rows=[]
    for _ in range(rounds):
        rows.append([timed(a),timed(b),timed(b),timed(a)])
    av=[x[j] for x in rows for j in(0,3)];bv=[x[j] for x in rows for j in(1,2)]
    return {"abba_ms":rows,"a_median_ms":statistics.median(av),"b_median_ms":statistics.median(bv),"speedup":statistics.median(av)/statistics.median(bv)}
def main():
    p=argparse.ArgumentParser();p.add_argument("--library",default="build/bwd_probe/libbwd_v3_probe.so");p.add_argument("--output",default="results/backward_v02_probe01.json");p.add_argument("--skip-bench",action="store_true");p.add_argument("--variants",default="0,1");a=p.parse_args();variants=tuple(map(int,a.variants.split(",")))
    torch.manual_seed(571)
    from torch_rdna2._loader import load_extension
    load_extension()
    lib=load(ROOT/a.library);result={"torch":torch.__version__,"library":a.library,"numeric":[],"bench":[]}
    for D in(64,128):
      for causal in(False,True):
       for bshd,Hq,Hk in((False,4,4),(True,4,4),(True,8,2)):
        ts=allocate(2,Hq,Hk,193,193 if causal else 227,D,bshd)
        forward(ts,causal);ref,gr=oracle(ts,causal)
        for variant in(variants if D==128 else (0,)):
            fn=runner(lib,ts,causal,variant);fn();torch.cuda.synchronize()
            first=[x.clone() for x in ts[7:]]
            fn();torch.cuda.synchronize()
            errs=[nrmse(x,y) for x,y in zip([ts[3],*ts[7:]],[ref,*gr])]
            det=all(torch.equal(x,y) for x,y in zip(first,ts[7:]))
            row={"D":D,"causal":causal,"bshd":bshd,"Hq":Hq,"Hk":Hk,"variant":variant,"nrmse_O_dQ_dK_dV":errs,"deterministic":det}
            result["numeric"].append(row);print(json.dumps(row),flush=True)
            if max(errs)>0.001 or not det:raise AssertionError(row)
        del ts,ref,gr,first;gc.collect();torch.cuda.empty_cache()
    # Central finite differences are evaluated in FP64 at exact FP16-representable points.
    # Compare all sampled components jointly to avoid meaningless per-element relative
    # division by near-zero derivatives.
    ts=allocate(1,4,2,7,9,128,True);forward(ts,False);runner(lib,ts,False,variants[-1])()
    torch.cuda.synchronize()
    x=[v.detach().double() for v in ts[:3]];go=ts[4].double();h=1e-4
    def loss():
        k=x[1].repeat_interleave(2,dim=1);v=x[2].repeat_interleave(2,dim=1)
        return ((x[0]@k.transpose(-2,-1)/math.sqrt(128)).softmax(-1)@v*go).sum()
    numeric=[];analytic=[]
    for ti in range(3):
        n=x[ti].numel()
        for flat in [0,n//13,n//7,n//3,n//2,n-1]:
            b,hh,s,d=torch.unravel_index(torch.tensor(flat),x[ti].shape)
            idx=(int(b),int(hh),int(s),int(d))
            val=float(x[ti][idx]);x[ti][idx]=val+h;plus=float(loss())
            x[ti][idx]=val-h;minus=float(loss());x[ti][idx]=val
            numeric.append((plus-minus)/(2*h));analytic.append(float(ts[7+ti][idx]))
    fd=torch.tensor(numeric,dtype=torch.float64);an=torch.tensor(analytic,dtype=torch.float64)
    err=nrmse(fd,an)
    result["central_fp64_finite_difference"]={"epsilon":h,"samples":18,"relative_l2_error":err,"numeric":numeric,"kernel":analytic}
    print(json.dumps(result["central_fp64_finite_difference"]),flush=True)
    if err>=0.001:raise AssertionError(("FP64 finite difference",err))
    del ts,x,go;gc.collect();torch.cuda.empty_cache()
    if not a.skip_bench:
      for D in(64,128):
       for causal in(False,True):
        ts=allocate(2,16,16,4096,4096,D,False);forward(ts,causal)
        base=runner(lib,ts,causal,1 if D==128 else 0,True)
        for variant in(variants if D==128 else (0,)):
            new=runner(lib,ts,causal,variant)
            row={"D":D,"B":2,"H":16,"S":4096,"causal":causal,"variant":variant,**abba(base,new)}
            # QK, dP, dQ, dK, dV = five GEMMs; factor 1/2 for causal.
            flops=10*2*16*4096**2*D*(0.5 if causal else 1)
            row["bwd_tfs"]=flops/(row["b_median_ms"]*1e9)
            result["bench"].append(row);print(json.dumps(row),flush=True)
        del ts;gc.collect();torch.cuda.empty_cache()
    (ROOT/a.output).write_text(json.dumps(result,indent=2)+"\n")
    print("PASS "+a.output,flush=True)
if __name__=="__main__":main()
