#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Isolated CPU-only compile/resource probe for native backward variants."""
import argparse, importlib.util, json, os, subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument("--arches",default="gfx1030,gfx1031,gfx1032")
a=p.parse_args()
spec=importlib.util.spec_from_file_location("build_probe",root/"scripts/build.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
d=root/"build/bwd_probe";d.mkdir(parents=True,exist_ok=True)
result=m.compile_hip_tu("sdpa_flash_bwd.hip",a.arches.split(","),m.detect_bitcode_flags(),d,d,rebuild=True)
(d/"resources.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2),flush=True)
if result["returncode"]:print(Path(result["log"]).read_text()[-8000:])
raise SystemExit(result["returncode"] or bool(result["vgpr_spill_count"] or result["sgpr_spill_count"] or result["scratch_gt0_count"] or result["warning_count"]))
