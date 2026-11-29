# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Compare the native Qwen API, explicit FP32 SDPA layout, and RDNA2."""
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend,sdpa_kernel
from torch_rdna2 import sdpa as rd_sdpa
from v02_bench_common import errors,save_json

def compare(state,out,q,k,v,heads,mask,attn_precision,kwargs,native,tensors,result):
    assert kwargs.get("dropout_p",0.0)==0.0, "Diagnostic requires dropout=0"
    assert not kwargs.get("is_causal",False), "Diagnostic requires noncausal attention"
    assert not kwargs.get("enable_gqa",False), "Diagnostic requires equal query/KV heads"
    scale=kwargs.get("scale")
    mask_key=None if mask is None else (tuple(mask.shape),str(mask.dtype),mask.data_ptr())
    key=(tuple(q.shape),tuple(k.shape),tuple(v.shape),tuple(str(x.dtype) for x in (q,k,v)),
         heads,str(attn_precision),scale,mask_key)
    seen=state.setdefault("qwen_numeric_seen",set())
    if key in seen:return
    seen.add(key)
    index=len(seen)-1
    ambient={"enabled":torch.is_autocast_enabled("cuda"),"dtype":str(torch.get_autocast_dtype("cuda")),
             "float32_matmul_precision":torch.get_float32_matmul_precision()}
    config=rd_sdpa.sdpa_override_status()
    before=rd_sdpa.dispatch_stats()
    # CPU FP64 actual-QKV audit established the native model API adds bool 0/1.
    # This conversion is local to the Qwen adapter; core SDPA bool semantics stay intact.
    fp32_mask=mask.float() if mask is not None else None
    # Remove registrations, not just the enabled flag: stock must use native dispatch.
    rd_sdpa.remove_sdpa_override()
    try:
        stock=native(q,k,v,heads,mask=mask,attn_precision=attn_precision,
                     skip_reshape=False,skip_output_reshape=False,**kwargs)
        with torch.amp.autocast("cuda",enabled=False),sdpa_kernel(SDPBackend.MATH):
            full=F.scaled_dot_product_attention(*(x.float() for x in tensors),attn_mask=fp32_mask,scale=scale)
            rounded=F.scaled_dot_product_attention(*(x.half().float() for x in tensors),attn_mask=fp32_mask,scale=scale)
        after=rd_sdpa.dispatch_stats()
        delta={name:after.get(name,0)-before.get(name,0) for name in set(before)|set(after)}
        assert all(x==0 for x in delta.values()), "Reference computation re-entered RDNA2 hooks"
    finally:
        if config["enabled"]:
            rd_sdpa.install_sdpa_override(approx=config["approx"],allow_bf16_fp32=config["allow_bf16_fp32"])
    restored=rd_sdpa.sdpa_override_status()
    assert all(restored[name]==config[name] for name in ("enabled","approx","allow_bf16_fp32"))
    full=full.transpose(1,2).reshape(q.shape)
    rounded=rounded.transpose(1,2).reshape(q.shape)
    row={"index":index,"scope":"first observed call of this shape/precision contract, not every layer or step",
         "shape_q":list(q.shape),"shape_k":list(k.shape),"shape_v":list(v.shape),"heads":heads,
         "input_dtype":[str(x.dtype) for x in (q,k,v)],"original_strides":[list(x.stride()) for x in (q,k,v)],
         "bhsd_strides":[list(x.stride()) for x in tensors],"scale_argument":scale,
         "effective_sdpa_scale":tensors[0].shape[-1]**-.5 if scale is None else scale,
         "attn_precision":str(attn_precision),"extra_kwargs":{str(a):str(b) for a,b in kwargs.items()},
         "mask":None if mask is None else {"shape":list(mask.shape),"dtype":str(mask.dtype)},
         "native_mask_contract":"additive 0/1 for bool; actual-QKV CPU audit mask_contract_cpu.json",
         "sdpa_mask_dtype":None if fp32_mask is None else str(fp32_mask.dtype),
         "ambient_autocast":ambient,"reference_dispatch_delta":delta,"hook_config_restored":True,
         "output_dtype":{"native":str(stock.dtype),"adapter_math":str(full.dtype),"rdna2":str(result.dtype)},
         "adapter_math_vs_native":errors(full,stock),
         "adapter_math_cast_vs_native":errors(full.to(stock.dtype),stock),
         "rdna2_vs_native":errors(result,stock),"rdna2_vs_adapter_math":errors(result,full),
         "rounded_qkv_math_vs_adapter_math":errors(rounded,full),
         "rdna2_vs_rounded_qkv_math":errors(result,rounded),
         "rdna2_vs_rounded_qkv_math_output_cast":errors(result,rounded.to(result.dtype)),
         "input_range":[{"min":float(x.min()),"max":float(x.max()),"rms":float(x.float().square().mean().sqrt())} for x in tensors]}
    rows=state.setdefault("qwen_numeric",[]);rows.append(row)
    save_json(Path(out)/"qwen_numeric.json",rows)
    torch.save({"q":tensors[0].detach().cpu().contiguous(),"k":tensors[1].detach().cpu().contiguous(),
                "v":tensors[2].detach().cpu().contiguous(),"native":stock.detach().cpu(),
                "adapter_math":full.detach().cpu(),"rounded_qkv_math":rounded.detach().cpu(),
                "rdna2":result.detach().cpu(),"mask":None if mask is None else mask.detach().cpu(),
                "sdpa_mask":None if fp32_mask is None else fp32_mask.detach().cpu(),"metadata":row},
               Path(out)/f"qwen_numeric_{index:02d}.pt")
    print("QWEN_NUMERIC "+__import__("json").dumps(row),flush=True)
