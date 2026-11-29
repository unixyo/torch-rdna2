#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
import subprocess,sys
for command in [
["scripts/bench_bwd_v02_probe.py","--library","build/bwd_probe/candidate_pipe.so","--variants","39","--output","results/backward_v02_prefetch_probe.json"],
["scripts/bench_bwd_v02_pipe_compare.py"]
]:
    p=subprocess.run([sys.executable,"-B",*command])
    if p.returncode:raise SystemExit(p.returncode)
