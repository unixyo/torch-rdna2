#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
import json,math,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
p=subprocess.run([sys.executable,"-B","scripts/bench_bwd_v02_probe.py","--library","build/bwd_probe/candidate_c8.so","--variants","3,7,11,19,27","--output","results/backward_v02_refine.json"])
if p.returncode:raise SystemExit(p.returncode)
r=json.loads((root/"results/backward_v02_refine.json").read_text())
times={}
for row in r["bench"]:
    if row["D"]==128:times.setdefault(row["variant"],[]).append(row["b_median_ms"]/row["a_median_ms"])
score={v:math.prod(x)**(1/len(x)) for v,x in times.items()}
winner=min(score,key=score.get)
choice={"tuning_choice":winner,"geomean_ratio_to_v01":score,"criterion":"All NC/causal D128 cases, same paired ABBA; final frozen confirmation required."}
(root/"results/backward_v02_refine_choice.json").write_text(json.dumps(choice,indent=2)+"\n")
print(json.dumps(choice),flush=True)
p=subprocess.run([sys.executable,"-B","scripts/bench_bwd_v02_layout.py","--library","build/bwd_probe/candidate_c8.so","--variant",str(winner),"--output","results/backward_v02_native_layout.json"])
raise SystemExit(p.returncode)
