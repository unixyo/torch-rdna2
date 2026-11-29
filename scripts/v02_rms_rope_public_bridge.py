# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Guarded metadata bridge for an externally validated public tokenwise operator.

No implementation source is imported or copied. This module only examines runtime
schema/input geometry and a test report supplied by the capture harness.
"""
from __future__ import annotations
import copy,math
import torch

OPERATOR="comfy_kitchen.rms_rope_split_half_.default"

def bridge_rms_rope_metadata(tracker,args,kwargs):
    def reject(condition):
        rows=[{"argument":i,"shape":list(value.shape),"dtype":str(value.dtype),"device":str(value.device),
               "stride":list(value.stride()),"storage_offset":int(value.storage_offset()),
               "known_metadata":None if tracker.get(value) is None else
                  {key:val for key,val in tracker.get(value).items() if key in ("axis","grid","sequence","origin","video_offset","global_suffix")}}
              for i,value in enumerate(args) if isinstance(value,torch.Tensor)]
        aliases=[]
        if args and isinstance(args[0],torch.Tensor):
            pointer=args[0].untyped_storage().data_ptr()
            for reference,metadata,storage in tracker.records.values():
                tensor=reference()
                if tensor is not None and storage==(str(args[0].device),pointer):
                    aliases.append({"shape":list(tensor.shape),"stride":list(tensor.stride()),"storage_offset":int(tensor.storage_offset()),
                                    "axis":metadata.get("axis"),"sequence":metadata.get("sequence"),"origin":metadata.get("origin")})
        tracker.event("public_rms_rope_contract_rejected",condition=condition,tensor_arguments=rows,live_storage_aliases=aliases)
        return False
    proof=tracker.state.get("rms_rope_public_contract")
    if not isinstance(proof,dict) or not proof.get("validated",False):return reject("if not isinstance(proof,dict) or not proof.get(\"validated\",False)")
    if len(args)<4:return reject("if len(args)<4")
    q,k,freqs,qscale=args[:4]
    kscale=args[4] if len(args)>4 else kwargs.get("k_scale")
    epsilon=args[5] if len(args)>5 else kwargs.get("epsilon",1e-6)
    rot_dim=args[6] if len(args)>6 else kwargs.get("rot_dim",0)
    if not all(isinstance(t,torch.Tensor) for t in (q,k,freqs,qscale,kscale)):return reject("if not all(isinstance(t,torch.Tensor) for t in (q,k,freqs,qscale,kscale))")
    if q.ndim!=4 or q.shape!=k.shape or q.shape[0]!=1 or q.shape[-2:]!=(56,128):return reject("if q.ndim!=4 or q.shape!=k.shape or q.shape[0]!=1 or q.shape[-2:]!=(56,128)")
    if not all(t.dtype==torch.float32 for t in (q,k,freqs)):return reject("Q/K/frequencies dtype differs from validated FP32 inputs")
    if str(qscale.dtype)!=proof.get("scale_dtype") or str(kscale.dtype)!=proof.get("scale_dtype"):return reject("scale dtype differs from the independently validated public-op report")
    if int(rot_dim)!=96 or float(epsilon)!=1e-5:return reject("if int(rot_dim)!=96 or float(epsilon)!=1e-5")
    batch,sequence,heads,dim=map(int,q.shape);block=heads*dim
    if list(freqs.shape)!=[1,sequence,1,48,2,2] or list(qscale.shape)!=[128] or list(kscale.shape)!=[128]:return reject("if list(freqs.shape)!=[1,sequence,1,48,2,2] or list(qscale.shape)!=[128] or list(kscale.shape)!=[128]")
    if q.device!=k.device or any(t.device!=q.device for t in (freqs,qscale,kscale)):return reject("if q.device!=k.device or any(t.device!=q.device for t in (freqs,qscale,kscale))")
    qm,km=tracker.get(q),tracker.get(k)
    if qm is None or km is None or qm.get("axis")!=1 or not tracker.known_equal(qm,km):return reject("if qm is None or km is None or qm.get(\"axis\")!=1 or not tracker.known_equal(qm,km)")
    pointer=q.untyped_storage().data_ptr()
    if pointer!=k.untyped_storage().data_ptr():return reject("if pointer!=k.untyped_storage().data_ptr()")
    row_stride=int(q.stride(1))
    if row_stride!=k.stride(1) or row_stride!=3*block:return reject("if row_stride!=k.stride(1) or row_stride!=3*block")
    if q.stride(-1)!=1 or k.stride(-1)!=1 or q.stride(-2)!=dim or k.stride(-2)!=dim:return reject("if q.stride(-1)!=1 or k.stride(-1)!=1 or q.stride(-2)!=dim or k.stride(-2)!=dim")
    intervals=[(int(t.storage_offset()),int(t.storage_offset())+block) for t in (q,k)]
    if max(intervals[0][0],intervals[1][0])<min(intervals[0][1],intervals[1][1]):return reject("if max(intervals[0][0],intervals[1][0])<min(intervals[0][1],intervals[1][1])")
    row_base=min(start for start,end in intervals)//row_stride*row_stride
    if any(start<row_base or end>row_base+row_stride for start,end in intervals):return reject("if any(start<row_base or end>row_base+row_stride for start,end in intervals)")
    storage_key=(str(q.device),pointer)
    compatible=[];v_intervals=set();incompatible=[]
    logical_keys=("grid","video_offset","video_tokens","global_suffix","sequence","origin","video_source_verified")
    for key,(reference,metadata,storage) in list(tracker.records.items()):
        if storage!=storage_key:continue
        tensor=reference()
        if tensor is None:
            incompatible.append(key);continue
        axis=metadata.get("axis")
        ok=(axis is not None and all(metadata.get(key)==qm.get(key) for key in logical_keys) and
            tensor.dtype==q.dtype and int(tensor.shape[axis])==sequence and int(tensor.stride(axis))==row_stride)
        if ok:
            start=int(tensor.storage_offset())
            span=1+sum((int(size)-1)*int(stride) for index,(size,stride) in enumerate(zip(tensor.shape,tensor.stride())) if index!=axis)
            end=start+span
            ok=start>=row_base and end<=row_base+row_stride and all(stride>=0 for stride in tensor.stride())
        if not ok:
            incompatible.append(key);continue
        compatible.append((tensor,copy.deepcopy(metadata)))
        if span==block and tensor.numel()==sequence*block and all(max(start,a)>=min(end,b) for a,b in intervals):
            v_intervals.add((start,end))
    if len(v_intervals)!=1:return reject("if len(v_intervals)!=1")
    v_interval=next(iter(v_intervals))
    # The tested op writes only Q/K feature blocks within each sequence row.
    # V is a distinct observed feature interval in the same allocation.
    event=tracker.event("validated_public_rms_rope_rows",op=OPERATOR,
        q_shape=list(q.shape),k_shape=list(k.shape),freqs_shape=list(freqs.shape),
        q_stride=list(q.stride()),k_stride=list(k.stride()),
        q_storage_offset=int(q.storage_offset()),k_storage_offset=int(k.storage_offset()),
        v_feature_interval=list(v_interval),row_stride=row_stride,row_base=row_base,
        qk_v_disjoint=True,rot_dim=int(rot_dim),epsilon=float(epsilon),
        report=proof.get("report"),report_sha256=proof.get("sha256"),
        preserved_aliases=[{"shape":list(t.shape),"stride":list(t.stride()),"storage_offset":int(t.storage_offset()),"token_axis":m["axis"]} for t,m in compatible])
    for key in incompatible:tracker.records.pop(key,None)
    for tensor,metadata in compatible:tracker.attach(tensor,metadata,event)
    return True
