#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""CPU geometry tests of the observer bridge, separate from the native-op oracle."""
import os,json,copy
from pathlib import Path
for key in ("CUDA_VISIBLE_DEVICES","HIP_VISIBLE_DEVICES","ROCR_VISIBLE_DEVICES"):os.environ[key]=""
import torch
from v02_runtime_observer import VideoTokenTracker
from v02_rms_rope_public_bridge import bridge_rms_rope_metadata
torch.set_num_threads(2)
with torch.inference_mode():
 state={"forward_ordinal":0,"layer_index":0,"rms_rope_public_contract":{"validated":True,"report":"CPU geometry fixture only","sha256":"fixture","scale_dtype":"torch.float32"}}
 t=VideoTokenTracker(state);S,H,D=72,56,128
 packed=torch.randn(S,3*H*D)
 meta={"axis":0,"grid":[3,4,6],"video_offset":0,"video_tokens":72,"global_suffix":0,"sequence":72,
       "origin":{"boundary":1,"argument":"synthetic geometry fixture","forward_ordinal":0},"root_argument":"fixture",
       "video_source_verified":True,"chain":[],"grid_chain":[]}
 t.put(packed,meta);t.active=True;t.mode_owner="guider";t.__enter__()
 try:
  qq,kk,vv=packed.split(H*D,-1)
  q=qq.view(1,S,H,D);k=kk.view(1,S,H,D);v=vv.view(S,H,D)
  freq=torch.randn(1,S,1,48,2,2);qs=torch.ones(D);ks=torch.ones(D)
  args=(q,k,freq,qs,ks,1e-5,96)
  original=packed.clone()
  assert bridge_rms_rope_metadata(t,args,{})
  assert t.get(q)["sequence"]==S and t.get(k)["sequence"]==S and t.get(v)["sequence"]==S
  assert torch.equal(packed,original)
  ev=next(row for row in reversed(t.observations) if row["kind"]=="validated_public_rms_rope_rows")
  assert ev["qk_v_disjoint"] and ev["v_feature_interval"]==[2*H*D,3*H*D]
  assert not bridge_rms_rope_metadata(t,(q,q,freq,qs,ks,1e-5,96),{})
  assert not bridge_rms_rope_metadata(t,(q,k.clone(),freq,qs,ks,1e-5,96),{})
  assert not bridge_rms_rope_metadata(t,(q,k,freq,qs,ks,1e-5,94),{})
  state["rms_rope_public_contract"]["validated"]=False
  assert not bridge_rms_rope_metadata(t,args,{})
 finally:t.end_video_boundary()
assert not torch.cuda.is_initialized()
report={"scope":"CPU synthetic geometry tests only; native RMS/RoPE math tested separately",
        "metadata_and_values_unchanged":True,"shared_qkv_disjoint_v_found":True,
        "overlapping_qk_rejected":True,"separate_storage_rejected":True,
        "unsupported_rotation_rejected":True,"missing_contract_rejected":True,"cuda_initialized":False,
        "runtime_geometry":ev}
root=Path(__file__).resolve().parents[1]
(root/"results/e2e_v02/h3_rms_rope_bridge_cpu.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report))
