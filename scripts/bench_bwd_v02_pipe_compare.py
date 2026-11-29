#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Paired ABBA for next-feature global prefetch vs serialized loads."""
import gc,json,sys
from pathlib import Path
import torch
from bench_bwd_v02_probe import load,allocate,forward,runner,abba,nrmse
ROOT=Path(__file__).resolve().parents[1]
from torch_rdna2._loader import load_extension
load_extension();torch.manual_seed(1423)
old=load(ROOT/"build/bwd_probe/candidate_exp.so");new=load(ROOT/"build/bwd_probe/candidate_pipe.so")
rows=[]
for D in(64,128):
 for causal in(False,True):
    ts=allocate(2,16,16,4096,4096,D,False);forward(ts,causal)
    a=runner(old,ts,causal,7 if D==128 else 0)
    b=runner(new,ts,causal,39 if D==128 else 0)
    a();torch.cuda.synchronize();before=[x.clone() for x in ts[7:]]
    b();torch.cuda.synchronize()
    errs=[nrmse(x,y) for x,y in zip(ts[7:],before)]
    row={"D":D,"causal":causal,"nrmse_grad_vs_nonprefetch":errs,**abba(a,b,rounds=4)}
    print(json.dumps(row),flush=True);rows.append(row)
    if max(errs)>0.001:raise AssertionError(row)
    del ts,before;gc.collect();torch.cuda.empty_cache()
(ROOT/"results/backward_v02_prefetch_abba.json").write_text(json.dumps(rows,indent=2)+"\n")
