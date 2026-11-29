#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Validate metadata axis propagation against independently checked CPU cases."""
import os,json
from pathlib import Path
for key in ("CUDA_VISIBLE_DEVICES","HIP_VISIBLE_DEVICES","ROCR_VISIBLE_DEVICES"):os.environ[key]=""
import torch
from v02_runtime_observer import VideoTokenTracker
torch.set_num_threads(2)
root=Path(__file__).resolve().parents[1]
cases=json.loads((root/"results/e2e_v02/h3_axis_contracts_cpu.json").read_text())["cases"]
def meta(axis,S):
 return {"axis":axis,"grid":[1,1,S],"video_offset":0,"video_tokens":S,"global_suffix":0,"sequence":S,
         "origin":{"boundary":1,"argument":"CPU metadata-axis fixture","forward_ordinal":0},"root_argument":"fixture",
         "video_source_verified":True,"chain":[],"grid_chain":[]}
with torch.inference_mode():
 for row in cases:
  shape=row["shape"];axis=1 if shape==[1,7,1,5] else 2
  t=VideoTokenTracker({"forward_ordinal":0,"layer_index":0})
  x=torch.arange(torch.tensor(shape).prod().item()).reshape(shape).float()
  t.put(x,meta(axis,shape[axis]));t.active=True;t.mode_owner="guider";t.__enter__()
  try:
   op=row["operation"]
   if op=="unsqueeze":result=torch.unsqueeze(x,row["dimension"])
   elif op=="squeeze":
    dims=row["requested_dims"]
    if isinstance(dims,list):dims=tuple(dims)
    result=torch.squeeze(x) if dims is None else torch.squeeze(x,dims)
   else:result=torch.movedim(x,row["source"],row["destination"])
   observed=t.get(result)
   assert observed and observed["axis"]==row["new_token_axis"],(row,observed)
   assert observed["sequence"]==shape[axis]
  finally:t.end_video_boundary()
 t=VideoTokenTracker({"forward_ordinal":0})
 x=torch.arange(1*7*2*4).reshape(1,7,2,4).float()
 t.put(x,meta(1,7));t.active=True;t.mode_owner="guider";t.__enter__()
 try:
  for index in (0,-1):
   selected=x.select(0,index)
   assert t.get(selected)["axis"]==0 and torch.equal(selected,x.squeeze(0))
  assert t.get(x.select(1,0)) is None
 finally:t.end_video_boundary()
 t=VideoTokenTracker({"forward_ordinal":0})
 x=torch.ones(1,1,4);t.put(x,meta(1,1));t.active=True;t.mode_owner="guider";t.__enter__()
 try:assert t.get(x.squeeze(1)) is None
 finally:t.end_video_boundary()
assert not torch.cuda.is_initialized()
report={"scope":"CPU metadata-axis regression; values independently checked in h3_axis_contracts_cpu.json",
        "case_count":len(cases),"all_token_axes_correct":True,"removing_sequence_axis_rejected":True,"cuda_initialized":False}
(root/"results/e2e_v02/h3_axis_observer_cpu.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report))
