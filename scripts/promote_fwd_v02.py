#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Promote measured clean-room D128 candidate while retaining v0.1 fallback."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/"scripts"))
from tune_fwd_v02 import make_source,VARIANTS
CHOSEN="b128n128fullfast"
src=make_source(CHOSEN,VARIANTS[CHOSEN])
src=src.replace("rdna2_sdpa_v2_fwd_kernel_"+CHOSEN,"rdna2_sdpa_v02_d128_kernel")
src=src.replace("rdna2_sdpa_v2_fwd_launch_"+CHOSEN,"rdna2_sdpa_v02_d128_fwd_launch")
head=src.index("#include <hip/hip_runtime.h>")
src="""// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// Clean-room v0.2 D128 exact Flash: BM128 BN128, 256 threads, 8x8 QK/PV.
// 64 KiB LDS; static 16-lane DPP broadcasts remove PV ds_bpermute waits.
// Online softmax uses DPP row_xmask reduction; hardware exp2 is validated
// against FP64 and deterministic. Optional masks use natural-unit maxima
// to preserve finite finfo.min/max additive-bias semantics.
// Selected by paired ABBA; see results/fwd_ablation_v02_dpp_exp.json.
"""+src[head:]
src=src.replace("template <int D, int IO_DTYPE, bool CAUSAL, bool WRITE_LSE>","template <int D, int IO_DTYPE, bool CAUSAL, bool WRITE_LSE, bool HAS_MASK>")
src=src.replace("    float sm_scale_log2e\n) {","    float sm_scale_log2e,\n    const void* __restrict__ Mask, int mask_dtype,\n    size_t m_sb, size_t m_sh, size_t m_sq, size_t m_sk\n) {")
old="                p[j] = ok ? (sf[i][j] * sm_scale_log2e) : -INFINITY;"
new="""                float bias=0.0f;
                if constexpr(HAS_MASK) {
                    if(qr<NQ && kc<NK) {
                        const size_t mo=static_cast<size_t>(b)*m_sb+static_cast<size_t>(hq)*m_sh+
                                        static_cast<size_t>(qr)*m_sq+static_cast<size_t>(kc)*m_sk;
                        if(mask_dtype==0) ok=ok && static_cast<const uint8_t*>(Mask)[mo]!=0;
                        else if(mask_dtype==1) bias=static_cast<const float*>(Mask)[mo];
                        else if(mask_dtype==2) bias=__half2float(static_cast<const __half*>(Mask)[mo]);
                        else bias=bf16_to_f32_v2(static_cast<const uint16_t*>(Mask)[mo]);
                    }
                }
                const float score_scale=HAS_MASK?sm_scale_log2e*0.6931471805599453f:sm_scale_log2e;
                p[j]=ok?(sf[i][j]*score_scale+bias):-INFINITY;"""
assert old in src;src=src.replace(old,new)
src=src.replace("exp2_fast_v02(m[i] - mn)","exp2_fast_v02((m[i] - mn)*(HAS_MASK?1.4426950408889634f:1.0f))")
src=src.replace("exp2_fast_v02(p[j] - mn)","exp2_fast_v02((p[j] - mn)*(HAS_MASK?1.4426950408889634f:1.0f))")
src=src.replace("(m[i] + __log2f(l[i]))","(m[i]*(HAS_MASK?1.4426950408889634f:1.0f) + __log2f(l[i]))")
src=src.replace("template <int D, int IO_DTYPE>\nstatic int launch_sdpa_v2_typed","template <int D, int IO_DTYPE, bool HAS_MASK>\nstatic int launch_sdpa_v2_typed")
src=src.replace("    int causal, float sm_scale_log2e, hipStream_t stream\n) {","    int causal, float sm_scale_log2e, hipStream_t stream,\n    const void* Mask, int mask_dtype, size_t m_sb, size_t m_sh, size_t m_sq, size_t m_sk\n) {")
for c in ("true","false"):
    for l in ("true","false"):
        src=src.replace(f"rdna2_sdpa_v02_d128_kernel<D, IO_DTYPE, {c}, {l}>",f"rdna2_sdpa_v02_d128_kernel<D, IO_DTYPE, {c}, {l}, HAS_MASK>")
src=src.replace("LSE, Hq, gqa_ratio, NQ, NK, sm_scale_log2e);","LSE, Hq, gqa_ratio, NQ, NK, sm_scale_log2e, Mask,mask_dtype,m_sb,m_sh,m_sq,m_sk);")
src=src.replace("    int io_dtype, int causal, float sm_scale, hipStream_t stream\n) {","    int io_dtype, int causal, float sm_scale, hipStream_t stream,\n    const void* Mask, int mask_dtype, size_t m_sb, size_t m_sh, size_t m_sq, size_t m_sk\n) {")
old="    return launch_sdpa_v2_typed<128, 1>(Q,q_sb,q_sh,q_ss,K,k_sb,k_sh,k_ss,V,v_sb,v_sh,v_ss,O,o_sb,o_sh,o_ss,LSE,B,Hq,gqa_ratio,NQ,NK,causal,sm_scale_log2e,stream);"
args="Q,q_sb,q_sh,q_ss,K,k_sb,k_sh,k_ss,V,v_sb,v_sh,v_ss,O,o_sb,o_sh,o_ss,LSE,B,Hq,gqa_ratio,NQ,NK,causal,sm_scale_log2e,stream,Mask,mask_dtype,m_sb,m_sh,m_sq,m_sk"
assert old in src
src=src.replace(old,f"    if(Mask) return launch_sdpa_v2_typed<128,1,true>({args});\n    return launch_sdpa_v2_typed<128,1,false>({args});")
(ROOT/"csrc/hip/sdpa_flash_v02_d128.hip").write_text(src)
# Wire the measured specialization into existing C ABI; all other types/shapes
# keep the established dispatch. No ABI or packaging redesign is involved.
path=ROOT/"csrc/hip/sdpa_flash_v2.hip";base=path.read_text()
decl="""extern "C" int rdna2_sdpa_v02_d128_fwd_launch(
 const void*,size_t,size_t,size_t,const void*,size_t,size_t,size_t,
 const void*,size_t,size_t,size_t,void*,size_t,size_t,size_t,float*,
 int,int,int,int,int,int,int,int,float,hipStream_t,
 const void*,int,size_t,size_t,size_t,size_t);

"""
if "extern \"C\" int rdna2_sdpa_v02_d128_fwd_launch" not in base:
    base=base.replace("namespace {",decl+"namespace {",1)
    needle="    const int gqa_ratio = Hq / Hk;"
    sections=base.split('extern "C" int rdna2_sdpa_v2_masked_fwd_launch')
    call="rdna2_sdpa_v02_d128_fwd_launch(Q,q_sb,q_sh,q_ss,K,k_sb,k_sh,k_ss,V,v_sb,v_sh,v_ss,O,o_sb,o_sh,o_ss,LSE,B,Hq,Hk,NQ,NK,D,io_dtype,causal,sm_scale,stream,"
    sections[0]=sections[0].replace(needle,"    if(D==128 && io_dtype==1) return "+call+"nullptr,0,0,0,0,0);\n"+needle)
    sections[1]=sections[1].replace(needle,"    if(D==128 && io_dtype==1) return "+call+"Mask,mask_dtype,m_sb,m_sh,m_sq,m_sk);\n"+needle)
    base='extern "C" int rdna2_sdpa_v2_masked_fwd_launch'.join(sections)
base=base.replace("p[j] = ok ? (sf[i][j] * sm_scale_log2e + bias * 1.4426950408889634f) : -INFINITY;","p[j] = ok ? (sf[i][j] * (HAS_MASK?sm_scale_log2e*0.6931471805599453f:sm_scale_log2e) + bias) : -INFINITY;")
base=base.replace("exp2f(m[i] - mn)","exp2f((m[i] - mn)*(HAS_MASK?1.4426950408889634f:1.0f))")
base=base.replace("exp2f(p[j] - mn)","exp2f((p[j] - mn)*(HAS_MASK?1.4426950408889634f:1.0f))")
base=base.replace("(m[i] + __log2f(l[i]))","(m[i]*(HAS_MASK?1.4426950408889634f:1.0f) + __log2f(l[i]))")
path.write_text(base)
print("Promoted",CHOSEN,"to",ROOT/"csrc/hip/sdpa_flash_v02_d128.hip")
