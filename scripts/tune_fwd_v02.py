#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Reproducible clean-room Fwd ablations; isolated DSOs, no production edits."""
from __future__ import annotations
import argparse, concurrent.futures, ctypes, gc, hashlib, json, os, re, statistics, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
WORK=ROOT/"build"/"fwd_probe"
sys.path.insert(0,str(ROOT/"scripts"))
from build import parse_resource_log
VARIANTS={
 "base":{},
 "u2":{"unroll":2},
 "u4":{"unroll":4},
 "free":{"free":True},
 "u2free":{"unroll":2,"free":True},
 "u4free":{"unroll":4,"free":True},
 "vp":{"vp":True},
 "vpu2":{"vp":True,"unroll":2},
 "u2scale":{"unroll":2,"scale":True},
 "vpu2scale":{"vp":True,"unroll":2,"scale":True},
 "bm128":{"bm128":True},
 "bm128u2":{"bm128":True,"unroll":2},
 "bm128vp":{"bm128":True,"vp":True},
 "bm128free":{"bm128":True,"free":True,"unroll":2},
 "bn128":{"bn128":True},
 "bn128u2":{"bn128":True,"unroll":2},
 "bn128free":{"bn128":True,"free":True,"unroll":2},
 "b128n128":{"bm128":True,"bn128":True},
 "b128n128free":{"bm128":True,"bn128":True,"free":True,"unroll":2},
 "b128n128u4":{"bm128":True,"bn128":True,"free":True,"unroll":4},
 "b128n128soft":{"bm128":True,"bn128":True,"dppsoft":True},
 "b128n128full":{"bm128":True,"bn128":True,"dppsoft":True,"dpppv":"full"},
 "b128n128rot":{"bm128":True,"bn128":True,"dppsoft":True,"dpppv":"rotate"},
 "bm128rot":{"bm128":True,"free":True,"unroll":2,"dppsoft":True,"dpppv":"rotate"},
 "b128n128scale":{"bm128":True,"bn128":True,"scale":True},
 "b128n128u2":{"bm128":True,"bn128":True,"unroll":2},
 "b128n128fast":{"bm128":True,"bn128":True,"fast_exp":True},
 "b128n128softfast":{"bm128":True,"bn128":True,"dppsoft":True,"fast_exp":True},
 "b128n128rotfast":{"bm128":True,"bn128":True,"dppsoft":True,"dpppv":"rotate","fast_exp":True},
 "b128n128fullfast":{"bm128":True,"bn128":True,"dppsoft":True,"dpppv":"full","fast_exp":True},
 "bm128softfast":{"bm128":True,"free":True,"unroll":2,"dppsoft":True,"fast_exp":True},
 "b128n128scalefast":{"bm128":True,"bn128":True,"dppsoft":True,"scale":True,"fast_exp":True},
}
def make_source(name, cfg):
    src=subprocess.check_output(["git","show","ad0b71e:csrc/hip/sdpa_flash_v2.hip"],cwd=ROOT,text=True)
    if cfg.get("unroll"):
        src=src.replace("#pragma nounroll\n        for (int d = 0;",f"#pragma unroll {cfg['unroll']}\n        for (int d = 0;")
    if cfg.get("free"):
        src=src.replace("            __builtin_amdgcn_sched_barrier(0);","")
        src=src.replace("                __builtin_amdgcn_sched_barrier(0);","")
    if cfg.get("scale"):
        src=src.replace("if (mn > m[i] && l[i] > 0.0f) {","{")
    if cfg.get("vp"):
        marker="        // 3. QK^T:"
        pos=src.index(marker)
        pre="""        // Load future V while QK/softmax consumes LDS K.
        uint4 vp_a[32 / ROWS_PER_IT], vp_b[32 / ROWS_PER_IT];
        #pragma unroll
        for (int it = 0; it < 32 / ROWS_PER_IT; ++it) {
            const int rp = it * ROWS_PER_IT + ld_r0;
            const int gn0 = ks0 + rp * 2;
            const int gn1 = gn0 + 1;
            vp_a[it] = (gn0 < NK) ? ld8_as_h2x4_v2<IO_DTYPE>(V, v_head + static_cast<size_t>(gn0) * v_ss + ld_c8) : make_uint4(0u,0u,0u,0u);
            vp_b[it] = (gn1 < NK) ? ld8_as_h2x4_v2<IO_DTYPE>(V, v_head + static_cast<size_t>(gn1) * v_ss + ld_c8) : make_uint4(0u,0u,0u,0u);
        }
        __builtin_amdgcn_sched_barrier(0);

"""
        src=src[:pos]+pre+src[pos:]
        start=src.index("            const int gn0 =",src.index("// 5. K is dead"))
        end=src.index("            uint4 vlo, vhi;",start)
        src=src[:start]+"            uint4 va = vp_a[it];\n            uint4 vb = vp_b[it];\n"+src[end:]
    if cfg.get("bm128"):
        src=src.replace("amdgpu_waves_per_eu(8, 8)","amdgpu_waves_per_eu(4, 4)")
        src=src.replace("constexpr int BM = 64;","constexpr int BM = 128;")
        src=src.replace("constexpr int R  = 4;","constexpr int R  = 8;")
        src=src.replace("const int qo  = ty * 4;","const int qo  = ty * 8;")
        src=src.replace("dim3 grid((NQ + 63) / 64, Hq, B);","dim3 grid((NQ + 127) / 128, Hq, B);")
        where=src.index("// V LDS swizzle:")
        helper="""template <int F>
__device__ __forceinline__ int q_swz128(int feat,int tok) {
    return feat*128+(tok ^ ((feat/(F/4))*8));
}

"""
        src=src[:where]+helper+src[where:]
        src=src.replace("qlds[qk_swz<F>(", "qlds[q_swz128<F>(")
        start=src.index("            uint4 qa =",src.index("// 3. QK"))
        end=src.index("\n        }",start)
        dots="""            uint4 qa0 = *reinterpret_cast<const uint4*>(&qlds[q_swz128<F>(d, qo)]);
            uint4 qa1 = *reinterpret_cast<const uint4*>(&qlds[q_swz128<F>(d, qo+4)]);
            uint4 kb = *reinterpret_cast<const uint4*>(&kvlds[qk_swz<F>(d, ko)]);
"""
        if not cfg.get("free"): dots+="            __builtin_amdgcn_sched_barrier(0);\n"
        for ri in range(8):
            qa=f"qa{ri//4}."+["x","y","z","w"][ri%4]
            for cj,ch in enumerate("xyzw"):
                dots+=f"            sf[{ri}][{cj}] = fdot2_v2({qa},kb.{ch},sf[{ri}][{cj}]);\n"
        if not cfg.get("free"): dots+="            __builtin_amdgcn_sched_barrier(0);\n"
        src=src[:start]+dots+src[end:]
    if cfg.get("bn128"):
        src=src.replace("amdgpu_waves_per_eu(8, 8)","amdgpu_waves_per_eu(4, 4)")
        src=src.replace("constexpr int BN = 64;","constexpr int BN = 128;")
        src=src.replace("const int ko  = tx * 4;","const int ko  = tx * 8;")
        src=src.replace("return feat * 64 +","return feat * 128 +")
        if not cfg.get("bm128"):
            at=src.index("// V LDS swizzle:")
            src=src[:at]+"""template<int F> __device__ __forceinline__ int q_swz64(int feat,int tok) {
    return feat*64+(tok^((feat/(F/4))*8));
}
"""+src[at:]
            src=src.replace("qlds[qk_swz<F>(","qlds[q_swz64<F>(")
        src=src.replace("float sf[R][4];","float sf[R][8];")
        src=src.replace("sf[i][3] = 0.0f;","sf[i][3] = 0.0f; sf[i][4] = 0.0f; sf[i][5] = 0.0f; sf[i][6] = 0.0f; sf[i][7] = 0.0f;")
        start=src.index("            uint4 qa",src.index("// 3. QK"))
        end=src.index("\n        }",start)
        R=8 if cfg.get("bm128") else 4
        qsw="q_swz128" if cfg.get("bm128") else "q_swz64"
        dots=""
        for a in range(R//4):dots+=f"            uint4 qa{a} = *reinterpret_cast<const uint4*>(&qlds[{qsw}<F>(d,qo+{a*4})]);\n"
        for a in range(2):dots+=f"            uint4 kb{a} = *reinterpret_cast<const uint4*>(&kvlds[qk_swz<F>(d,ko+{a*4})]);\n"
        if not cfg.get("free"):dots+="            __builtin_amdgcn_sched_barrier(0);\n"
        for ri in range(R):
            for cj in range(8):
                qa=f"qa{ri//4}."+"xyzw"[ri%4];kb=f"kb{cj//4}."+"xyzw"[cj%4]
                dots+=f"            sf[{ri}][{cj}] = fdot2_v2({qa},{kb},sf[{ri}][{cj}]);\n"
        if not cfg.get("free"):dots+="            __builtin_amdgcn_sched_barrier(0);\n"
        src=src[:start]+dots+src[end:]
        src=src.replace("uint32_t pp0[R], pp1[R];","uint32_t pp0[R], pp1[R], pp2[R], pp3[R];")
        src=src.replace("float p[4];","float p[8];")
        src=src.replace("j < 4; ++j)","j < 8; ++j)")
        src=src.replace("float rm = fmaxf(fmaxf(p[0], p[1]), fmaxf(p[2], p[3]));","float rm = fmaxf(fmaxf(fmaxf(p[0],p[1]),fmaxf(p[2],p[3])), fmaxf(fmaxf(p[4],p[5]),fmaxf(p[6],p[7])));")
        src=src.replace("float sum = (p[0] + p[1]) + (p[2] + p[3]);","float sum = ((p[0]+p[1])+(p[2]+p[3]))+((p[4]+p[5])+(p[6]+p[7]));")
        src=src.replace("pp1[i] = pack_h2_f32_v2(p[2], p[3]);","pp1[i] = pack_h2_f32_v2(p[2], p[3]);\n            pp2[i] = pack_h2_f32_v2(p[4], p[5]);\n            pp3[i] = pack_h2_f32_v2(p[6], p[7]);")
        src=src.replace("32 / ROWS_PER_IT","64 / ROWS_PER_IT")
        src=src.replace("h < 2; ++h","h < 4; ++h").replace("const int rp = pair * 2 + h;","const int rp = pair * 4 + h;")
        src=src.replace("__shfl(h ? pp1[i] : pp0[i], pair, 16)","__shfl(h==0?pp0[i]:h==1?pp1[i]:h==2?pp2[i]:pp3[i], pair, 16)")
    if cfg.get("dppsoft") or cfg.get("dpppv"):
        at=src.index("template <int D, int IO_DTYPE, bool CAUSAL")
        helper="""template<int CTRL> __device__ __forceinline__ uint32_t dpp_v02(uint32_t x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_mov_dpp(x,CTRL,0xf,0xf,false);
#else
    return x;
#endif
}

"""
        src=src[:at]+helper+src[at:]
    if cfg.get("dppsoft"):
        old="            #pragma unroll\n            for (int off = 8; off > 0; off >>= 1) rm = fmaxf(rm, __shfl_xor(rm, off, 16));"
        new="\n".join(f"            rm = fmaxf(rm,__uint_as_float(dpp_v02<{0x160+x}>(__float_as_uint(rm))));" for x in (8,4,2,1))
        assert old in src;src=src.replace(old,new)
        old="            #pragma unroll\n            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 16);"
        new="\n".join(f"            sum += __uint_as_float(dpp_v02<{0x160+x}>(__float_as_uint(sum)));" for x in (8,4,2,1))
        assert old in src;src=src.replace(old,new)
    if cfg.get("dpppv"):
        a=src.index("        #pragma nounroll\n        for (int pair")
        b=src.index("        __syncthreads();",a)
        chunk=src[a:b]
        expr="h==0?pp0[i]:h==1?pp1[i]:h==2?pp2[i]:pp3[i]" if cfg.get("bn128") else "h ? pp1[i] : pp0[i]"
        old=f"__shfl({expr}, pair, 16)"
        assert old in chunk
        if cfg["dpppv"]=="rotate":
            chunk=chunk.replace(old,f"dpp_v02<0x150>({expr})")
            p=chunk.rfind("        }\n")
            rotate="            #pragma unroll\n            for(int i=0;i<R;++i) {\n"
            for j in range(4 if cfg.get("bn128") else 2):rotate+=f"                pp{j}[i]=dpp_v02<0x12f>(pp{j}[i]);\n"
            rotate+="            }\n"
            chunk=chunk[:p]+rotate+chunk[p:]
        else:
            header="        #pragma nounroll\n        for (int pair = 0; pair < 16; ++pair) {"
            assert chunk.startswith(header)
            body=chunk[len(header):chunk.rfind("        }\n")]
            chunk=""
            for pair in range(16):
                part=body.replace(old,f"dpp_v02<{0x150+pair}>({expr})")
                chunk+=f"        {{ constexpr int pair={pair};"+part+"        }\n"
        src=src[:a]+chunk+src[b:]
    if cfg.get("fast_exp"):
        src=src.replace("exp2f(","exp2_fast_v02(")
        at=src.index("template <int D, int IO_DTYPE, bool CAUSAL")
        helper="""__device__ __forceinline__ float exp2_fast_v02(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    float y;
    asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
    return y;
#else
    return exp2f(x);
#endif
}

"""
        src=src[:at]+helper+src[at:]
    # Experimental FP16/D128 only keeps compilation compact; final build covers full dispatch.
    start=src.index("    if (D == 128) {",src.index('extern "C"'))
    src=src[:start]+"""    if (D != 128 || io_dtype != 1) return -2;
    return launch_sdpa_v2_typed<128, 1>(Q,q_sb,q_sh,q_ss,K,k_sb,k_sh,k_ss,V,v_sb,v_sh,v_ss,O,o_sb,o_sh,o_ss,LSE,B,Hq,gqa_ratio,NQ,NK,causal,sm_scale_log2e,stream);
}
"""
    src=src.replace("rdna2_sdpa_v2_fwd_kernel", "rdna2_sdpa_v2_fwd_kernel_"+name)\
           .replace("rdna2_sdpa_v2_fwd_launch", "rdna2_sdpa_v2_fwd_launch_"+name)
    return src
def compile_one(name, arches):
    WORK.mkdir(parents=True,exist_ok=True)
    src=make_source(name,VARIANTS[name])
    path=WORK/(name+".hip"); path.write_text(src)
    cmd=["hipcc","-O3","-fno-strict-aliasing","-fPIC","-shared","-Wall","-Wextra","-Wno-unused-parameter","-Wno-unused-function","-Rpass-analysis=kernel-resource-usage",
         "--rocm-device-lib-path=/usr/lib/llvm-22/lib/clang/22/amdgcn/bitcode",*[f"--offload-arch={a}" for a in arches],str(path),"-o",str(WORK/(name+".so"))]
    t=time.monotonic(); p=subprocess.run(cmd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (WORK/(name+".log")).write_text(p.stdout)
    st=parse_resource_log(p.stdout);st.update(variant=name,rc=p.returncode,seconds=time.monotonic()-t,source_sha256=hashlib.sha256(src.encode()).hexdigest())
    print(json.dumps(st),flush=True)
    return st
def bench(names, outpath):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(1234)
    libs={}
    for name in names:
        lib=ctypes.CDLL(str(WORK/(name+".so")))
        fn=getattr(lib,"rdna2_sdpa_v2_fwd_launch_"+name)
        fn.restype=ctypes.c_int
        fn.argtypes=([ctypes.c_void_p,ctypes.c_size_t,ctypes.c_size_t,ctypes.c_size_t]*4+
                     [ctypes.c_void_p]+[ctypes.c_int]*8+[ctypes.c_float,ctypes.c_void_p])
        libs[name]=(lib,fn)
    result={"torch":torch.__version__,"variants":names,"cases":[]}
    cases=[("4096_NC",2,16,16,4096,4096,False,False),
           ("Qwen_BSHD",1,24,24,2400,4964,False,True),
           ("4096_C",2,16,16,4096,4096,True,False),
           ("GQA4_C",2,32,8,4096,4096,True,False)]
    for case,B,H,Hk,NQ,NK,causal,bshd in cases:
        def make(h,n):
            if bshd: return torch.randn((B,n,h,128),device="cuda",dtype=torch.float16).transpose(1,2)
            return torch.randn((B,h,n,128),device="cuda",dtype=torch.float16)
        q,k,v=make(H,NQ),make(Hk,NK),make(Hk,NK)
        out=torch.empty_like(q)
        args=[]
        for x in (q,k,v,out): args += [x.data_ptr(),*x.stride()[:3]]
        args += [None,B,H,Hk,NQ,NK,128,1,int(causal),128**-0.5,torch.cuda.current_stream().cuda_stream]
        def run(n):
            rc=libs[n][1](*args)
            if rc: raise RuntimeError((n,rc))
        def timing(n):
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(3): run(n)
            b.record();b.synchronize()
            return a.elapsed_time(b)/3
        run("base");ref=out.clone()
        row={"case":case,"variants":{}}
        for n in names:
            run(n);torch.cuda.synchronize()
            err=((out.float()-ref.float()).square().mean()/ref.float().square().mean()).sqrt().item()
            run(n);twice=out.clone();run(n);torch.cuda.synchronize()
            det=torch.equal(out,twice)
            for _ in range(2): run(n)
            vals=[];bs=[];ratios=[]
            for _ in range(3):
                a1=timing("base");b1=timing(n);b2=timing(n);a2=timing("base")
                vals.extend([b1,b2]);bs.extend([a1,a2]);ratios.append((a1+a2)/(b1+b2))
            ms=statistics.median(vals)
            row["variants"][n]={"ms":ms,"base_ms":statistics.median(bs),"paired_speedup":statistics.median(ratios),
                                "tfs":4*B*H*NQ*NK*128/(ms*1e9)*(0.5 if causal else 1),"nrmse_to_baseline":err,"deterministic":det,"samples":vals,"base_samples":bs}
            print(json.dumps({"case":case,"name":n,**row["variants"][n]}),flush=True)
        result["cases"].append(row)
        Path(outpath).write_text(json.dumps(result,indent=2)+"\n")
        del q,k,v,out,ref,twice;gc.collect();torch.cuda.empty_cache()
    return result
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--compile",action="store_true");ap.add_argument("--bench",action="store_true")
    ap.add_argument("--variants",default=",".join(VARIANTS));ap.add_argument("--arches",default="gfx1030");ap.add_argument("--out",default=str(ROOT/"results"/"fwd_ablation_v02.json"))
    args=ap.parse_args();names=args.variants.split(",")
    if args.compile:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            rows=list(ex.map(lambda n:compile_one(n,args.arches.split(",")),names))
        (WORK/"compile_stats.json").write_text(json.dumps(rows,indent=2)+"\n")
        if any(r["rc"] or r["vgpr_spill_count"] or r["sgpr_spill_count"] or r["scratch_gt0_count"] or r["warning_count"] for r in rows): return 1
    if args.bench: bench(names,args.out)
    return 0
if __name__=="__main__":raise SystemExit(main())
