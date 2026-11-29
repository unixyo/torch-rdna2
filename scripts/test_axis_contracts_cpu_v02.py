#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""CPU shape-only API contracts; these are not actual video provenance claims."""
import os,sys,json,hashlib
from pathlib import Path
for key in ("CUDA_VISIBLE_DEVICES","HIP_VISIBLE_DEVICES","ROCR_VISIBLE_DEVICES"):os.environ[key]=""
sys.dont_write_bytecode=True
import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
torch.set_num_threads(2)
class Recorder(TorchDispatchMode):
    def __init__(self):super().__init__();self.names=[]
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        self.names.append(str(func));return func(*args,**(kwargs or {}))
def observe(call):
    recorder=Recorder()
    with torch.inference_mode(),recorder:result=call()
    return result,sorted(set(recorder.names))
cases=[]
for shape,axis in [((1,7,1,5),1),((2,3,3,5),2)]:
    array=np.arange(np.prod(shape),dtype=np.float32).reshape(shape)
    tensor=torch.from_numpy(array.copy());rank=len(shape)
    for dim in range(-rank-1,rank+1):
        actual,ops=observe(lambda:torch.unsqueeze(tensor,dim))
        normalized=dim%(rank+1);new_axis=axis+(normalized<=axis)
        expected=np.expand_dims(array,dim)
        assert np.array_equal(actual.numpy(),expected)
        assert actual.shape[new_axis]==shape[axis]
        cases.append({"operation":"unsqueeze","shape":shape,"dimension":dim,"new_token_axis":new_axis,"exact_values":True,"observed_aten":ops})
    for dims in (None,0,1,2,(0,2),(-4,-2)):
        selected=range(rank) if dims is None else ([dims] if isinstance(dims,int) else dims)
        removed=sorted({d%rank for d in selected if shape[d%rank]==1})
        actual,ops=observe(lambda:torch.squeeze(tensor) if dims is None else torch.squeeze(tensor,dims))
        expected=np.squeeze(array,axis=tuple(removed)) if removed else array
        assert np.array_equal(actual.numpy(),expected)
        assert axis not in removed
        new_axis=axis-sum(d<axis for d in removed)
        assert actual.shape[new_axis]==shape[axis]
        cases.append({"operation":"squeeze","shape":shape,"requested_dims":dims,"removed_unit_dims":removed,"new_token_axis":new_axis,"exact_values":True,"observed_aten":ops})
    for source,destination in ((0,3),(3,0),(1,2),(-1,1),((0,2),(2,0)),((3,0),(1,2)),((-1,-3),(0,3))):
        src=(source,) if isinstance(source,int) else source
        dst=(destination,) if isinstance(destination,int) else destination
        src=tuple(i%rank for i in src);dst=tuple(i%rank for i in dst)
        order=[i for i in range(rank) if i not in src]
        for target,original in sorted(zip(dst,src)):order.insert(target,original)
        actual,ops=observe(lambda:torch.movedim(tensor,source,destination))
        expected=np.moveaxis(array,source,destination)
        assert np.array_equal(actual.numpy(),expected)
        assert np.array_equal(actual.numpy(),np.transpose(array,order))
        new_axis=order.index(axis)
        cases.append({"operation":"movedim","shape":shape,"source":source,"destination":destination,"permutation":order,"new_token_axis":new_axis,"exact_values":True,"observed_aten":ops})
negatives=[]
for source,destination in (((0,0),(1,2)),((0,1),(2,2)),(4,0)):
    try:torch.movedim(torch.empty(2,3,4,5),source,destination)
    except (RuntimeError,IndexError) as exc:negatives.append({"source":source,"destination":destination,"rejected":True,"error_type":type(exc).__name__})
    else:raise AssertionError("Invalid movedim accepted")
assert not torch.cuda.is_initialized()
report={"scope":"CPU shape-only API contracts checked against independent NumPy values; no actual model/capture verification",
        "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cases":cases,"negative_movedim":negatives,"case_count":len(cases),"all_exact":True,"cuda_initialized":False,
        "rules":{"unsqueeze":"Insert a unit axis at normalized dim; add1 to token_axis iff dim<=old token_axis.",
                 "squeeze":"Remove only requested axes whose actual size is1; nonunit squeeze is a no-op. Never remove the tracked sequence axis.",
                 "movedim":"Normalize and require unique source/destination axes; remove source axes, insert each at sorted destination positions. new_token_axis=permutation.index(old_token_axis)."}}
root=Path(__file__).resolve().parents[1]
out=root/"results/e2e_v02/h3_axis_contracts_cpu.json";out.write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps({"case_count":len(cases),"negative_count":len(negatives),"all_exact":True,"observed_aten":sorted({op for row in cases for op in row["observed_aten"]}),"cuda_initialized":False}))
