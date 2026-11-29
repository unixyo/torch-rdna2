#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Paired binary-only 2kiss / MIT backward head-to-head."""
import argparse,gc,hashlib,json,math,sys,statistics
from pathlib import Path
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
import torch.nn.functional as F
from bench_bwd_v02_probe import load,allocate,forward,runner,oracle,nrmse,abba
from prior_art_bwd_abi import PriorBackward
ROOT=Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--library",default="python/torch_rdna2/_lib/librdna2_kernels.so");ap.add_argument("--variant",type=int,default=1);ap.add_argument("--output",default="results/prior_art_backward_v02.json");ap.add_argument("--profile-kernels",action="store_true");a=ap.parse_args()
    from torch_rdna2._loader import load_extension
    load_extension();torch.manual_seed(414)
    lib=load(ROOT/a.library)
    result={"torch":torch.__version__,"library":a.library,"variant":a.variant,"library_sha256":hashlib.sha256((ROOT/a.library).read_bytes()).hexdigest(),"flop_definition":"whole Bwd: 10*B*Hq*NQ*NK*D; causal half-count; includes preprocess+dK/dV+dQ elapsed time","prior_art":"external binary only; ABI declarations read, zero implementation lines used","numeric":[],"bench":[]}
    for D,causal,bshd,Hq,Hk in((64,False,False,4,4),(128,False,True,4,4),(128,True,False,4,4),(128,True,True,8,2)):
        ts=allocate(2,Hq,Hk,193,193,D,bshd);forward(ts,causal)
        prior=PriorBackward(ts[0],ts[1],ts[2],ts[4],causal);prior.fb();torch.cuda.synchronize()
        ref,gr=oracle(ts,causal)
        errs=[nrmse(x,y) for x,y in zip([prior.tensors[3],*prior.tensors[7:]],[ref,*gr])]
        before=[x.clone() for x in prior.tensors[7:]]
        prior.backward();torch.cuda.synchronize()
        repeat=all(torch.equal(x,y) for x,y in zip(before,prior.tensors[7:]))
        ours_check=runner(lib,ts,causal,a.variant if D==128 else 0)
        ours_check();torch.cuda.synchronize()
        ours_errs=[nrmse(x,y) for x,y in zip([ts[3],*ts[7:]],[ref,*gr])]
        ours_before=[x.clone() for x in ts[7:]]
        ours_check();torch.cuda.synchronize()
        ours_repeat=all(torch.equal(x,y) for x,y in zip(ours_before,ts[7:]))
        row={"D":D,"causal":causal,"bshd":bshd,"Hq":Hq,"Hk":Hk,"prior_nrmse_O_dQ_dK_dV":errs,"prior_repeat_bitwise":repeat,"ours_nrmse_O_dQ_dK_dV":ours_errs,"ours_repeat_bitwise":ours_repeat}
        result["numeric"].append(row);print(json.dumps(row),flush=True)
        if any(not math.isfinite(x) or x>0.001 for x in errs+ours_errs) or not repeat or not ours_repeat:
            result["prior_abi_gate"]="FAILED";(ROOT/a.output).write_text(json.dumps(result,indent=2)+"\n");raise AssertionError(row)
        del ts,prior,ref,gr,before,ours_before,ours_check;gc.collect();torch.cuda.empty_cache()
    for D in(64,128):
      for causal in(False,True):
        ts=allocate(2,16,16,4096,4096,D,False);forward(ts,causal)
        ours=runner(lib,ts,causal,a.variant if D==128 else 0)
        prior=PriorBackward(ts[0],ts[1],ts[2],ts[4],causal);prior.forward()
        row={"D":D,"causal":causal,"B":2,"H":16,"S":4096,**abba(prior.backward,ours,rounds=3)}
        flop=10*2*16*4096**2*D*(0.5 if causal else 1)
        row["prior_tfs"]=flop/(row["a_median_ms"]*1e9);row["ours_tfs"]=flop/(row["b_median_ms"]*1e9)
        def ours_fb():
            forward(ts,causal);ours()
        row["preallocated_abi_fwd_bwd"]=abba(prior.fb,ours_fb,rounds=3)
        if causal:
            import torch_rdna2
            qtrain,ktrain,vtrain=[x.detach().requires_grad_() for x in ts[:3]]
            go=ts[4]
            def train_step(use_math):
                if use_math:
                    with sdpa_kernel(SDPBackend.MATH):
                        out=F.scaled_dot_product_attention(qtrain,ktrain,vtrain,is_causal=True)
                else:
                    out=F.scaled_dot_product_attention(qtrain,ktrain,vtrain,is_causal=True)
                return torch.autograd.grad(out,(qtrain,ktrain,vtrain),go)
            def peak(fn):
                gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
                base=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
                out=fn();torch.cuda.synchronize()
                ans=(torch.cuda.max_memory_allocated()-base)/2**20
                del out
                return ans
            with torch_rdna2.enabled(miopen_guards="ignore"):
                math_fn=lambda:train_step(True)
                ours_fn=lambda:train_step(False)
                row["official_fwd_bwd_math_vs_ours"]=abba(math_fn,ours_fn,rounds=3)
                row["official_fwd_bwd_math_vs_ours"]["math_extra_peak_mib"]=peak(math_fn)
                row["official_fwd_bwd_math_vs_ours"]["ours_extra_peak_mib"]=peak(ours_fn)
            del qtrain,ktrain,vtrain,go
        if a.profile_kernels:
            # Diagnostic only: profiler timings are not used for the ABBA performance gate.
            try:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                    for _ in range(3):
                        ours()
                    torch.cuda.synchronize()
                groups={}
                for event in prof.events():
                    if "fa2_bwd_" not in event.name or "CPU" in str(event.device_type):
                        continue
                    record=groups.setdefault(event.name,{"name":event.name,"count":0,"total_us":0.0})
                    record["count"]+=1
                    record["total_us"]+=float(event.time_range.elapsed_us())
                for record in groups.values():
                    record["mean_ms"]=record["total_us"]/record["count"]/1000
                    if "dkdv" in record["name"]:
                        # Kernel evaluates QK, dP, dV, dK: four GEMMs including recomputation.
                        record["executed_gemm_tfs"]=8*2*16*4096**2*D*(0.5 if causal else 1)/(record["mean_ms"]*1e9)
                    elif "_dq_" in record["name"]:
                        record["executed_gemm_tfs"]=6*2*16*4096**2*D*(0.5 if causal else 1)/(record["mean_ms"]*1e9)
                row["kernel_profile_diagnostic"]={"kernels":list(groups.values()),"note":"device timestamps; 3 launches per kernel; executed GEMM FLOPs, separate from conventional whole-Bwd FLOPs"}
                if not groups:
                    row["kernel_profile_diagnostic"]["status"]="UNAVAILABLE: profiler exposed no device kernel events"
            except Exception as exc:
                row["kernel_profile_diagnostic"]={"status":"UNAVAILABLE","error":str(exc)}
        result["bench"].append(row);print(json.dumps(row),flush=True)
        del ts,prior;gc.collect();torch.cuda.empty_cache()
    result["prior_abi_gate"]="PASS"
    (ROOT/a.output).write_text(json.dumps(result,indent=2)+"\n")
    print("PASS "+a.output,flush=True)
if __name__=="__main__":main()
