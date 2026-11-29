#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Replay actual H3 scatter mask on CPU; no model implementation source access."""
import os,sys,json
from pathlib import Path
for key in ("CUDA_VISIBLE_DEVICES","HIP_VISIBLE_DEVICES","ROCR_VISIBLE_DEVICES"):os.environ[key]=""
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import torch
from v02_runtime_observer import VideoTokenTracker
torch.set_num_threads(2)
ROOT=Path(__file__).resolve().parents[1]
records=torch.load(ROOT/"results/e2e_v02/h3_capture14/runtime_scatter_indices.pt",map_location="cpu",weights_only=True)
actual=records[0]["tensor"];assert actual.dtype==torch.bool and actual.shape==(15200,)
assert torch.equal(actual.nonzero().flatten(),torch.arange(400,15200))
t=VideoTokenTracker({"forward_ordinal":0,"layer_index":0})
with torch.inference_mode():
    x=torch.arange(8*37*20*20).float().reshape(1,8,37,20,20)
    t.begin_video_boundary(x,"CPU actual-mask replay",{})
    try:
        v=x.permute(0,2,3,4,1).reshape(14800,8)
        destination=torch.zeros(15200,8)
        destination.index_put_((actual,),v)
        m=t.get(destination)
        assert m["axis"]==0 and m["grid"]==[37,20,20] and m["video_offset"]==400 and m["global_suffix"]==0,m
        assert torch.equal(destination[actual],v)
        destination.index_put_((~actual,),torch.ones(400,8))
        assert t.get(destination)["video_offset"]==400
        complete_video=destination[400:15200]
        assert t.get(complete_video)["grid"]==[37,20,20] and t.get(complete_video)["video_offset"]==0
        assert t.get(destination[:400]) is None
        assert t.get(destination[401:]) is None and t.get(destination[400::2]) is None
        q=destination.reshape(1,15200,2,4).transpose(1,2)
        assert t.capture_evidence(q,q,q)["verified"]
        preserved={"grid":m["grid"],"prefix":400,"actual_mask_sha256":records[0]["metadata"]["index_sha256"]}
        # Unknown data overlapping known video rows must invalidate provenance.
        destination.index_put_((actual,),torch.zeros_like(v))
        assert t.get(destination) is None
        # Accumulation, duplicated/reversed integer indices and non-contiguous
        # boolean selection cannot create the contiguous video contract.
        accumulation=torch.zeros(15200,8);accumulation.index_put_((actual,),v,accumulate=True)
        assert t.get(accumulation) is None
        duplicate=torch.zeros(15200,8);duplicate.index_put_((torch.zeros(14800,dtype=torch.long),),v)
        assert t.get(duplicate) is None
        reverse=torch.zeros(15200,8);reverse.index_put_((torch.arange(15199,399,-1),),v)
        assert t.get(reverse) is None
        spaced=actual.clone();spaced[0]=True;spaced[400]=False
        noncontig=torch.zeros(15200,8);noncontig.index_put_((spaced,),v)
        assert t.get(noncontig) is None
    finally:t.end_video_boundary()
assert not torch.cuda.is_initialized()
report={"native_values_exact":True,"full_QKV_order_verified":True,"global_complement_preserved":True,
        "overlap_rejected":True,"accumulate_rejected":True,"duplicate_rejected":True,
        "reversed_indices_rejected":True,"noncontiguous_rejected":True,
        "preserved":preserved,"cuda_initialized":False}
(ROOT/"results/e2e_v02/h3_scatter_observer_cpu.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report))
