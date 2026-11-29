#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Run one GPU child with global serialization, immutable upstreams and evidence."""
import argparse, fcntl, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--label",required=True)
    ap.add_argument("--timeout",type=int,default=1800);ap.add_argument("command",nargs=argparse.REMAINDER)
    a=ap.parse_args();cmd=a.command
    if cmd and cmd[0]=="--":cmd=cmd[1:]
    if not cmd:ap.error("command is required")
    folder=ROOT/"results"/"runs";folder.mkdir(parents=True,exist_ok=True)
    if not all(c.isalnum() or c in "-_" for c in a.label):ap.error("invalid label")
    cache=ROOT/"build"/"runtime_cache";cache.mkdir(parents=True,exist_ok=True)
    for name in ("tmp","xdg","torch","triton","miopen","hf"):
        (cache/name).mkdir(exist_ok=True)
    env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
        MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1="0",MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53="0",
        TMPDIR=str(cache/"tmp"),XDG_CACHE_HOME=str(cache/"xdg"),TORCH_HOME=str(cache/"torch"),
        TORCHINDUCTOR_CACHE_DIR=str(cache/"torch"/"inductor"),TRITON_CACHE_DIR=str(cache/"triton"),
        MIOPEN_USER_DB_PATH=str(cache/"miopen"),MIOPEN_CUSTOM_CACHE_DIR=str(cache/"miopen"),
        HF_HOME=str(cache/"hf"),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
        PYTHONPATH=str(ROOT/"python")+os.pathsep+os.environ.get("PYTHONPATH",""))
    record={"label":a.label,"command":cmd,"time_start":time.time()}
    binary=[ROOT/"python/torch_rdna2/_C.abi3.so",ROOT/"python/torch_rdna2/_lib/librdna2_kernels.so"]
    record["binary_sha256"]={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in binary if p.exists()}
    path=folder/(a.label+".json");log=folder/(a.label+".log")
    with open("/tmp/rdna2_gpu_swarm.lock","a") as lock:
        print("Waiting for global GPU lock",flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
        def gate(limit, settle_seconds=0):
            # Keep the global lock while the driver releases exited-process BOs.
            # Every observation is retained; limits and protected-path checks never change.
            deadline=time.monotonic()+settle_seconds
            attempts=[]
            while True:
                p=subprocess.run([sys.executable,"-B",str(ROOT/"scripts/check_protected_and_gpu.py"),"--check-protected","--max-vram-mib",str(limit)],cwd=ROOT,env=env,text=True,capture_output=True)
                print(p.stdout+p.stderr,flush=True)
                observed={"returncode":p.returncode,"stdout":p.stdout,"stderr":p.stderr}
                attempts.append(observed)
                if p.returncode!=3 or "dGPU VRAM gate failed" not in p.stderr or time.monotonic()>=deadline:
                    return {**observed,"attempts":attempts}
                time.sleep(0.5)
        record["pre"]=gate(100)
        if record["pre"]["returncode"]:
            path.write_text(json.dumps(record,indent=2)+"\n");return 90
        bwrap=shutil.which("bwrap")
        if not bwrap:raise RuntimeError("bwrap required for read-only protection")
        actual=[bwrap,"--die-with-parent","--ro-bind","/","/","--bind",str(ROOT),str(ROOT),
                "--dev-bind","/dev","/dev","--proc","/proc","--tmpfs","/tmp","--chdir",str(ROOT),"--",*cmd]
        record["readonly_sandbox"]=True
        try:
            with log.open("w") as f:
                p=subprocess.run(actual,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=a.timeout)
            record["returncode"]=p.returncode
        except subprocess.TimeoutExpired:
            record["returncode"]=124;record["timeout"]=True
        finally:
            record["post"]=gate(50,settle_seconds=15);record["time_end"]=time.time()
            path.write_text(json.dumps(record,indent=2)+"\n")
        print(json.dumps({"record":str(path),"log":str(log),"returncode":record["returncode"],"post":record["post"]}),flush=True)
        return record["returncode"] or record["post"]["returncode"]
if __name__=="__main__":raise SystemExit(main())
