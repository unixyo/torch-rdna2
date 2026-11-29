#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
import subprocess,sys,json,importlib.util
from pathlib import Path
root=Path(__file__).resolve().parents[1]
name=sys.argv[1]
d=root/"build/bwd_probe"
cmd=["hipcc","-O3","-fno-strict-aliasing","-fPIC","-shared","-Wall","-Wextra","-Wno-unused-parameter","-Wno-unused-function","-Rpass-analysis=kernel-resource-usage","--rocm-device-lib-path=/usr/lib/llvm-22/lib/clang/22/amdgcn/bitcode","--offload-arch=gfx1030","--offload-arch=gfx1031","--offload-arch=gfx1032",str(d/(name+".hip")),"-o",str(d/(name+".so"))]
p=subprocess.run(cmd,text=True,capture_output=True)
text=p.stdout+p.stderr
(d/(name+".log")).write_text(text)
spec=importlib.util.spec_from_file_location("build_probe",root/"scripts/build.py");m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
r=m.parse_resource_log(text);r["returncode"]=p.returncode
(d/(name+".json")).write_text(json.dumps(r,indent=2)+"\n");print(json.dumps(r,indent=2),flush=True)
if p.returncode:print(text[-8000:])
raise SystemExit(p.returncode or bool(r["vgpr_spill_count"] or r["sgpr_spill_count"] or r["scratch_gt0_count"] or r["warning_count"]))
