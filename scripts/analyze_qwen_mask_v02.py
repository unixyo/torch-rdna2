#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""CPU-only actual-Qwen mask contract audit; no upstream source is read."""
import os
for name in ("CUDA_VISIBLE_DEVICES","HIP_VISIBLE_DEVICES","ROCR_VISIBLE_DEVICES"):
    os.environ[name]=""
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse,json,hashlib
from pathlib import Path
import torch
from v02_bench_common import errors,save_json,target_path
ap=argparse.ArgumentParser()
ap.add_argument("--capture-dir",required=True)
ap.add_argument("--output",required=True)
cfg=ap.parse_args()
torch.set_num_threads(8)
assert not torch.cuda.is_initialized()
rows=[]
for path in sorted(target_path(cfg.capture_dir).glob("qwen_numeric_*.pt")):
    saved=torch.load(path,map_location="cpu",weights_only=False)
    mask=saved.get("mask")
    if mask is None: continue
    q,k,v=(saved[name].double() for name in ("q","k","v"))
    b,h,s,d=q.shape
    native=saved["native"].reshape(b,s,h,d).transpose(1,2).double()
    score=torch.matmul(q,k.transpose(-2,-1))*saved["metadata"]["effective_sdpa_scale"]
    assert mask.dtype==torch.bool and mask.ndim==2
    variants={"bool_true_allowed":score.masked_fill(~mask,-float("inf")),
              "bool_false_allowed":score.masked_fill(mask,-float("inf")),
              "float_0_1_additive":score+mask.double(),
              "float_0_minus1_additive":score-mask.double(),
              "mask_ignored":score}
    result={}
    for name,logits in variants.items():
        probs=torch.nan_to_num(logits.softmax(-1),nan=0.)
        output=probs@v
        result[name]=errors(output,native)
    row={"capture":str(path),"capture_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
         "q_shape":list(q.shape),"k_shape":list(k.shape),"mask_shape":list(mask.shape),
         "mask_true_count":int(mask.sum()),"mask_numel":mask.numel(),
         "mask_true_per_query":{"min":int(mask.sum(-1).min()),"max":int(mask.sum(-1).max())},
         "reference":"Original native optimized_attention output captured with RDNA2 registrations fully removed",
         "controls":"CPU FP64 qk, softmax, pv using identical real QKV and scale; every query/head compared",
         "comparisons":result}
    rows.append(row)
    print(json.dumps(row),flush=True)
save_json(target_path(cfg.output),{"scope":"Two actual masked first-call contracts, not all layers/steps",
    "cuda_initialized":torch.cuda.is_initialized(),"rows":rows})
assert not torch.cuda.is_initialized()
