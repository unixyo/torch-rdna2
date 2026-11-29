#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""CPU symbolic-order tests for observed contiguous row-view writes."""
import os,json
from pathlib import Path
for key in ("CUDA_VISIBLE_DEVICES","HIP_VISIBLE_DEVICES","ROCR_VISIBLE_DEVICES"):os.environ[key]=""
import torch
from v02_runtime_observer import VideoTokenTracker
torch.set_num_threads(2)
with torch.inference_mode():
 t=VideoTokenTracker({"forward_ordinal":0,"layer_index":0})
 x=torch.arange(8*3*4*6).float().reshape(1,8,3,4,6)
 t.begin_video_boundary(x,"CPU view-write fixture",{})
 try:
  v=x.permute(0,2,3,4,1).reshape(72,8)
  base=torch.zeros(83,8)
  base[11:83].copy_(v)
  assert t.get(base)["video_offset"]==11 and t.get(base)["global_suffix"]==0
  assert torch.equal(base[11:],v)
  base[:11].copy_(torch.randn(11,8))
  assert t.get(base)["video_offset"]==11
  q=base.reshape(1,83,2,4).transpose(1,2)
  assert t.capture_evidence(q,q,q)["verified"]
  # Valid rowwise transform can replace exactly the same proven video rows.
  transformed=base[11:]*2
  base[11:].copy_(transformed)
  assert t.get(base)["video_offset"]==11 and torch.equal(base[11:],v*2)
  base[:3].mul_(2);base[3:11].add_(7)
  assert t.get(base)["video_offset"]==11 and torch.equal(base[11:],v*2)
  base[11:].mul_(0.5);base[11:].add_(1)
  assert t.get(base)["video_offset"]==11 and torch.equal(base[11:],v+1)
  # Actual observed residual contract: self += gate * attention_output.
  # Global-only row writes leave every video row and parent coordinate intact.
  before=base.clone()
  branch=v*2
  gate=torch.arange(8).float()
  base[:3].addcmul_(torch.ones(3,8),gate,value=2)
  base[3:11].addcmul_(torch.ones(8,8),gate,value=2)
  assert t.get(base)["video_offset"]==11 and torch.equal(base[11:],before[11:])
  expected=before[11:]+branch*gate*2
  base[11:].addcmul_(branch,gate,value=2)
  assert t.get(base)["video_offset"]==11 and torch.equal(base[11:],expected)
  q=base.reshape(1,83,2,4).transpose(1,2)
  assert t.capture_evidence(q,q,q)["verified"]
  # A known RHS does not give an unknown destination a token identity.
  unknown=torch.arange(72*8).float().reshape(72,8)
  unknown.addcmul_(branch,gate)
  assert t.get(unknown) is None
  # A reordered, untracked partial-video alias cannot regain the parent.
  partial=base[11:20];partial.mul_(2)
  assert t.get(base) is None
  # Re-establish a fresh parent for unknown-copy overlap rejection.
  base=torch.zeros(83,8);base[11:].copy_(v)
  q=base.reshape(1,83,2,4).transpose(1,2)
  # Unknown overlapping writes erase every alias's provenance.
  base[20:30].copy_(torch.randn(10,8))
  assert t.get(base) is None and t.get(q) is None
  # Overlapping physical rows cannot create a valid scatter or parent proof.
  backing=torch.empty(100)
  overlap=backing.as_strided((83,8),(1,1))
  mask=torch.zeros(83,dtype=torch.bool);mask[11:]=True
  overlap.index_put_((mask,),v)
  assert t.get(overlap) is None
  copy_overlap=torch.empty(100).as_strided((72,8),(1,1))
  copy_overlap.copy_(v)
  assert t.get(copy_overlap) is None
  # Matching shape alone without an observed row slice never grants the parent.
  parent=torch.zeros(83,8)
  untracked=parent.as_strided((72,8),(8,1),storage_offset=88)
  untracked.copy_(v)
  assert t.get(parent) is None
  # Strided destination views cannot seed a parent.
  rows=torch.zeros(144,8);rows[::2].copy_(v)
  assert t.get(rows) is None
 finally:t.end_video_boundary()
assert not torch.cuda.is_initialized()
report={"scope":"CPU synthetic-value mathematical observer regression, not real H3 QKV evidence",
 "copy_rows_exact":True,"global_complement_preserved":True,"rowwise_same_origin_replacement":True,
 "unknown_overlap_rejected":True,"physical_overlap_rejected":True,"unobserved_alias_rejected":True,
 "strided_view_rejected":True,"addcmul_global_complement_preserved":True,
 "addcmul_full_video_residual_exact":True,"addcmul_unknown_lhs_rejected":True,"cuda_initialized":False}
root=Path(__file__).resolve().parents[1]
(root/"results/e2e_v02/h3_row_view_observer_cpu.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report))
