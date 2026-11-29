#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Persist the final isolated backward resource proof without compiling or GPU work."""
import hashlib,json,re,subprocess,ast
from pathlib import Path
root=Path(__file__).resolve().parents[1]
probe=root/"build/bwd_probe"
log=(probe/"sdpa_flash_bwd.log").read_text()
records=[]
for part in log.split("Function Name: ")[1:]:
    name=part.split()[0]
    vals={}
    for line in part.splitlines():
        match=re.search(r"remark:\s+(.+?):\s+([0-9]+)\s+\[-Rpass-analysis",line)
        if match: vals[match.group(1)]=int(match.group(2))
    records.append({"name":name,**vals})
summary=json.loads((probe/"resources.json").read_text())
summary["arches"]=["gfx1030","gfx1031","gfx1032"]
summary["source_sha256"]={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/"csrc/hip/sdpa_flash_bwd.hip",root/"csrc/hip/sdpa_flash_bwd_v3.inc")}
summary["note"]="Each template appears once per requested architecture; raw remarks retained. These are compiler resource estimates, not measured occupancy."
summary["records"]=records
names=[r["name"] for r in records]
demangled=subprocess.check_output(["/usr/bin/c++filt",*names],text=True).splitlines()
for record,name in zip(records,demangled):record["demangled"]=name
out=root/"results/backward_v02_resources.json"
out.write_text(json.dumps(summary,indent=2)+"\n")
(root/"results/backward_v02_resources.log").write_text(log)
for path in (root/"scripts").glob("*bwd*v02*.py"):ast.parse(path.read_text(),filename=str(path))
for path in (root/"tests").glob("*backward*v02*.py"):ast.parse(path.read_text(),filename=str(path))
print(json.dumps({k:v for k,v in summary.items() if k!="records"},indent=2))
seen=set()
for r in records:
    if "_v3" in r["demangled"] and r["name"] not in seen:
        print(json.dumps(r));seen.add(r["name"])
