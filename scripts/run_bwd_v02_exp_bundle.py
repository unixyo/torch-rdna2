#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
import subprocess,sys
for command in [
["scripts/bench_bwd_v02_probe.py","--library","build/bwd_probe/candidate_exp.so","--variants","7","--output","results/backward_v02_fast_exp_probe.json"],
["scripts/bench_bwd_v02_exp_compare.py"]
]:
    p=subprocess.run([sys.executable,"-B",*command])
    if p.returncode:raise SystemExit(p.returncode)
