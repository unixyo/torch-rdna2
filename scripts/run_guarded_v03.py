#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Serialized v0.3 GPU execution with immutable upstreams and 50 MiB gates."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
PRIVATE = re.compile(r"/(?:home|mnt|Users)/[^\s\"']+")
BINARY_NAMES = ("python/torch_rdna2/_C.abi3.so", "python/torch_rdna2/_lib/librdna2_kernels.so")


def binary_hashes():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in BINARY_NAMES if (ROOT / name).is_file()}


def sanitize(value):
    if isinstance(value, str):
        value = value.replace(str(ROOT) + "/", "")
        return PRIVATE.sub(lambda m: "external/" + Path(m.group(0)).name, value)
    if isinstance(value, list):
        return [sanitize(v) for v in value]
    if isinstance(value, dict):
        return {sanitize(str(k)): sanitize(v) for k, v in value.items()}
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--allow-binary-change", action="store_true",
                        help="Explicit build-only mode; records changed hashes but does not require frozen binaries")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command or not all(c.isalnum() or c in "-_" for c in args.label):
        parser.error("a safe label and command are required")
    folder = ROOT / "results" / "runs"
    folder.mkdir(parents=True, exist_ok=True)
    record_path = folder / (args.label + ".json")
    log_path = folder / (args.label + ".log")
    if record_path.exists() or log_path.exists():
        parser.error("label already exists; use a new label to preserve prior evidence")
    cache = ROOT / "build" / "runtime_cache"
    for name in ("tmp", "xdg", "torch", "triton", "miopen", "hf"):
        (cache / name).mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
               MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1="0",
               MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53="0",
               TMPDIR=str(cache / "tmp"), XDG_CACHE_HOME=str(cache / "xdg"),
               TORCH_HOME=str(cache / "torch"),
               TORCHINDUCTOR_CACHE_DIR=str(cache / "torch" / "inductor"),
               TRITON_CACHE_DIR=str(cache / "triton"),
               MIOPEN_USER_DB_PATH=str(cache / "miopen"),
               MIOPEN_CUSTOM_CACHE_DIR=str(cache / "miopen"),
               HF_HOME=str(cache / "hf"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONPATH=str(ROOT / "python") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    record = {"schema": 3, "label": args.label, "command": sanitize(command),
              "time_start": time.time(), "pre_vram_limit_mib": 50,
              "post_vram_limit_mib": 50, "returncode": None,
              "allow_binary_change": args.allow_binary_change,
              "lock": "/tmp/rdna2_gpu_swarm.lock",
              "miopen_guards": {key: env[key] for key in
                  ("MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1",
                   "MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53")},
              "python_dont_write_bytecode": env["PYTHONDONTWRITEBYTECODE"]}

    def save():
        record_path.write_text(json.dumps(sanitize(record), indent=2, allow_nan=False) + "\n")

    with open("/tmp/rdna2_gpu_swarm.lock", "a") as lock:
        print("Waiting for global GPU lock", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        record["lock_acquired_unix"] = time.time()
        record["binary_sha256"] = binary_hashes()

        def gate(settle_seconds=0):
            deadline = time.monotonic() + settle_seconds
            attempts = []
            while True:
                result = subprocess.run(
                    [sys.executable, "-B", str(ROOT / "scripts/check_protected_and_gpu.py"),
                     "--check-protected", "--max-vram-mib", "50"],
                    cwd=ROOT, env=env, text=True, capture_output=True)
                print(result.stdout + result.stderr, flush=True)
                observation = {"returncode": result.returncode,
                               "stdout": result.stdout, "stderr": result.stderr}
                attempts.append(observation)
                if (result.returncode != 3 or "dGPU VRAM gate failed" not in result.stderr
                        or time.monotonic() >= deadline):
                    return {**observation, "attempts": attempts}
                time.sleep(0.5)

        record["pre"] = gate()
        if record["pre"]["returncode"]:
            record["returncode"] = 90
            record["time_end"] = time.time()
            save()
            return 90
        bwrap = shutil.which("bwrap")
        if not bwrap:
            record["returncode"] = 91
            record["error"] = "bwrap required for read-only upstream protection"
            save()
            return 91
        actual = [bwrap, "--die-with-parent", "--ro-bind", "/", "/",
                  "--bind", str(ROOT), str(ROOT), "--dev-bind", "/dev", "/dev",
                  "--proc", "/proc", "--tmpfs", "/tmp", "--chdir", str(ROOT),
                  "--", *command]
        record["readonly_sandbox"] = True
        try:
            with log_path.open("w") as log:
                result = subprocess.run(actual, cwd=ROOT, env=env, stdout=log,
                                        stderr=subprocess.STDOUT, timeout=args.timeout)
            record["returncode"] = result.returncode
        except subprocess.TimeoutExpired:
            record["returncode"] = 124
            record["timeout"] = True
        except Exception as exc:
            record["returncode"] = 125
            record["error"] = type(exc).__name__ + ": " + str(exc)
        finally:
            record["post"] = gate(settle_seconds=15)
            record["binary_sha256_after"] = binary_hashes()
            record["binaries_unchanged"] = record["binary_sha256_after"] == record["binary_sha256"]
            record["time_end"] = time.time()
            if log_path.is_file():
                # Seal a portable log; keep private host paths out of release evidence.
                raw = log_path.read_text(encoding="utf-8", errors="replace")
                portable = sanitize(raw)
                if portable != raw:
                    log_path.write_text(portable, encoding="utf-8")
                record["log_sha256"] = hashlib.sha256(log_path.read_bytes()).hexdigest()
            save()
        print(json.dumps({"record": str(record_path.relative_to(ROOT)),
                          "log": str(log_path.relative_to(ROOT)),
                          "returncode": record["returncode"],
                          "post_returncode": record["post"]["returncode"],
                          "binaries_unchanged": record["binaries_unchanged"]}), flush=True)
        return record["returncode"] or record["post"]["returncode"] or (0 if record["binaries_unchanged"] or args.allow_binary_change else 92)


if __name__ == "__main__":
    raise SystemExit(main())
