# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Benchmark-only adapter to the external Qwen runtime's existing INT8 API.

The external activation/rotation/quantization implementation is called as an
unchanged dependency. Only integer GEMM is replaced; no external source is copied.
"""
import sys
from pathlib import Path

def install(rd, state, lab):
    import torch
    import comfy_kitchen.backends.eager.quantization as quant
    from comfy_kitchen.registry import registry
    sys.path.insert(0,str(Path(lab)/"custom_nodes/RDNA2-Qwen21-INT8"))
    from int8_fused_kernel import triton_quantize_rowwise
    get_orig=registry.get_implementation
    linear_orig=get_orig("int8_linear",kwargs={})
    parity=set()
    def linear(x,weight,weight_scale,bias=None,out_dtype=torch.bfloat16,convrot=False,convrot_groupsize=256,
               input_act=None,input_act_weight=None,input_act_eps=0.0,residual=None,residual_scale=None):
        kwargs=dict(bias=bias,out_dtype=out_dtype,convrot=convrot,convrot_groupsize=convrot_groupsize,
                    input_act=input_act,input_act_weight=input_act_weight,input_act_eps=input_act_eps,
                    residual=residual,residual_scale=residual_scale)
        if state["mode"]!="rdna2":
            return linear_orig(x,weight,weight_scale,**kwargs)
        z=quant._apply_input_act(x,input_act,input_act_weight,input_act_eps)
        if convrot:
            h=quant._build_hadamard(convrot_groupsize,device=z.device,dtype=z.dtype)
            z=quant._rotate_activation(z,h,convrot_groupsize)
        z=z.reshape(-1,z.shape[-1])
        if weight_scale.numel()>1:z=z.float()
        a,sa=triton_quantize_rowwise(z)
        w=weight.to(device=a.device).contiguous()
        sb=weight_scale.to(device=a.device,dtype=torch.float32).reshape(-1)
        if a.shape[-1]%32 or a.shape[-1]>131071:
            state["hits"]["int8_fallback"]+=1
            return linear_orig(x,weight,weight_scale,**kwargs)
        y=rd.int8_gemm_dequant(a,w,sa,sb,bias=bias,out_dtype=out_dtype,scalar_b=sb.numel()==1)
        y=y.reshape(*x.shape[:-1],w.shape[0])
        if residual is not None:y=quant._apply_residual(y,residual,residual_scale)
        state["hits"]["int8_gemm"]+=1
        key=(tuple(a.shape),tuple(w.shape),str(out_dtype),bias is not None,residual is not None)
        if state.get("parity_mode") and key not in parity:
            ref=linear_orig(x,weight,weight_scale,**kwargs)
            equal=bool(torch.equal(y,ref))
            state.setdefault("int8_parity",[]).append({"shape":key,"bit_equal":equal,
                "max_abs":float((y.float()-ref.float()).abs().max())})
            if not equal:raise AssertionError(f"INT8 0-ULP failed: {key}")
            parity.add(key)
        return y
    def get(name,*args,**kwargs):
        return linear if name=="int8_linear" else get_orig(name,*args,**kwargs)
    registry.get_implementation=get
    quant.int8_linear=linear
    try:
        import comfy_kitchen.backends.eager.w4a8_int8 as w4
        w4.int8_linear=linear
    except ImportError:pass
