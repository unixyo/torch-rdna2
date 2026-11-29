#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
import subprocess,sys
commands=[
["scripts/bench_bwd_v02_probe.py","--library","build/bwd_probe/candidate_r8.so","--variants","3","--output","results/backward_v02_probe_r8.json"],
["scripts/bench_bwd_v02_headtohead.py"]
]
for c in commands:
    p=subprocess.run([sys.executable,"-B",*c])
    if p.returncode:raise SystemExit(p.returncode)
