#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Compile only our own experimental device sources and retain gfx1030 ISA."""
import collections,json,re,shutil,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
P=ROOT/"build"/"fwd_probe"
rows=[]
for name in ("base","bm128free","b128n128free"):
    hs=P/(name+".s")
    cmd=["hipcc","-O3","-fno-strict-aliasing","-S","--cuda-device-only","--offload-arch=gfx1030",
         "--rocm-device-lib-path=/usr/lib/llvm-22/lib/clang/22/amdgcn/bitcode",str(P/(name+".hip")),"-o",str(hs)]
    p=subprocess.run(cmd,capture_output=True,text=True)
    if p.returncode:raise RuntimeError(p.stderr)
    objdump=shutil.which("llvm-objdump") or shutil.which("llvm-objdump-22") or "/usr/lib/llvm-22/bin/llvm-objdump"
    asm=hs.read_text()
    (P/(name+".isa.txt")).write_text(asm)
    ops=collections.Counter(re.findall(r"^\s+([a-z][a-z0-9_]+)\s",asm,re.M))
    row={"variant":name,"isa":str((P/(name+".isa.txt")).relative_to(ROOT)),
         "instructions":dict(ops),"bytes":hs.stat().st_size}
    rows.append(row);print(json.dumps(row),flush=True)
(ROOT/"results"/"isa_fwd_v02.json").write_text(json.dumps(rows,indent=2)+"\n")
