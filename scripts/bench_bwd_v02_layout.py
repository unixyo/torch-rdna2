#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""End-to-end backward comparison including the removed native-layout/GQA copies."""
import argparse,ctypes as C,gc,json,math,sys
from pathlib import Path
import torch
from bench_bwd_v02_probe import load,allocate,forward,runner,abba,nrmse
ROOT=Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--library",default="build/bwd_probe/candidate_r8.so");ap.add_argument("--variant",type=int,default=3);ap.add_argument("--output",default="results/backward_v02_native_layout.json");a=ap.parse_args()
    from torch_rdna2._loader import load_extension
    load_extension();lib=load(ROOT/a.library);torch.manual_seed(75)
    rows=[]
    for B,Hq,Hk,N,D in((2,16,16,2048,128),(2,16,4,2048,128),(2,16,4,2048,64)):
        ts=allocate(B,Hq,Hk,N,N,D,True);forward(ts,True)
        q,k,v,o,go,lse,*_=ts
        def old():
            qc,oc,doc=q.contiguous(),o.contiguous(),go.contiguous()
            g=Hq//Hk
            kc=k.contiguous() if g==1 else k.repeat_interleave(g,dim=1).contiguous()
            vc=v.contiguous() if g==1 else v.repeat_interleave(g,dim=1).contiguous()
            delta=torch.empty_like(lse);dq=torch.empty_like(qc);dk=torch.empty_like(kc);dv=torch.empty_like(vc)
            rc=lib.fa2_v2_bwd(*[C.c_void_p(t.data_ptr()) for t in(qc,kc,vc,oc,doc,lse,delta,dq,dk,dv)],B*Hq,N,N,D,1,int(D==128),1/math.sqrt(D),C.c_void_p(torch.cuda.current_stream().cuda_stream))
            if rc:raise RuntimeError(rc)
            if g!=1:
                dk=dk.view(B,Hk,g,N,D).sum(2,dtype=torch.float32).half();dv=dv.view(B,Hk,g,N,D).sum(2,dtype=torch.float32).half()
            return dq,dk,dv
        def new():
            delta=torch.empty_like(lse);dq,dk,dv=torch.empty_like(q),torch.empty_like(k),torch.empty_like(v)
            nt=[q,k,v,o,go,lse,delta,dq,dk,dv]
            runner(lib,nt,True,a.variant if D==128 else 0)()
            return dq,dk,dv
        def peak(fn):
            gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
            base=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
            ans=fn();torch.cuda.synchronize()
            p=(torch.cuda.max_memory_allocated()-base)/2**20
            return p,ans
        pm,ref=peak(old);pn,got=peak(new)
        errs=[nrmse(x,y) for x,y in zip(got,ref)]
        row={"B":B,"Hq":Hq,"Hk":Hk,"S":N,"D":D,"bshd":True,"old_extra_peak_mib":pm,"new_extra_peak_mib":pn,"nrmse_vs_old":errs,**abba(old,new,rounds=3)}
        print(json.dumps(row),flush=True);rows.append(row)
        if max(errs)>0.001:raise AssertionError(row)
        del ts,ref,got;gc.collect();torch.cuda.empty_cache()
    (ROOT/a.output).write_text(json.dumps(rows,indent=2)+"\n")
if __name__=="__main__":main()
