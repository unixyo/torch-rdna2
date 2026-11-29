#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Seal one tested v0.3 binary pair using two complete suites and guarded runs.

This is a CPU-only evidence validator. It does not launch tests, query the GPU,
rebuild binaries, or accept skipped tests. Inputs must be completed records from
run_tests_v03.py nested in run_guarded_v03.py.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time

sys.dont_write_bytecode = True
from run_tests_v03 import (
    BINARY_NAMES, MARKER, REQUIRED_ENV, ROOT, SCHEMA,
    binary_hashes, portable_path, sanitize, sha256_file, source_hashes, suite_passes,
)

ARCHES = ("gfx1030", "gfx1031", "gfx1032")
RESOURCE_KEYS = ("vgpr_spill_count", "sgpr_spill_count", "scratch_gt0_count", "warning_count")
RESOURCE_PATTERNS = {
    "vgpr_spill_count": r"VGPRs Spill:\s*(\d+)",
    "sgpr_spill_count": r"SGPRs Spill:\s*(\d+)",
    "scratch_gt0_count": r"ScratchSize \[bytes/lane\]:\s*(\d+)",
}


def require(condition, message: str):
    if not condition:
        raise ValueError(message)


def read_json(root: Path, relative: str) -> dict:
    path = root / portable_path(relative, root)
    data = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(data, dict), "Evidence JSON must contain an object: " + relative)
    return data


def exact_nonnegative_int(value, description: str) -> int:
    require(type(value) is int and value >= 0, "Invalid nonnegative integer: " + description)
    return value


def finite_number(value, description: str) -> float:
    require(type(value) in (int, float) and math.isfinite(value), "Invalid finite number: " + description)
    return float(value)


def check_version(record: dict, torch_minor: str, rocm_minor: str):
    version = record.get("torch_version")
    require(isinstance(version, str) and "+" in version, "Missing ROCm-tagged PyTorch version")
    base, tag = version.split("+", 1)
    require(re.match(r"^" + re.escape(torch_minor) + r"(?:\.|$)", base) is not None,
            "Wrong PyTorch version for this suite")
    require(re.match(r"^rocm" + re.escape(rocm_minor) + r"(?:[.a-z_-]|$)", tag) is not None,
            "Wrong ROCm package tag for this suite")
    hip = record.get("hip_version")
    require(isinstance(hip, str) and bool(hip), "Missing actual torch.version.hip")
    require(record.get("loader_versions") == {"torch": version, "hip": hip},
            "Loader and runtime version evidence differs")


def check_gate(gate: dict, name: str) -> dict:
    require(isinstance(gate, dict) and gate.get("returncode") == 0, name + " gate failed or is absent")
    stdout = gate.get("stdout")
    require(isinstance(stdout, str), name + " gate lacks stdout evidence")
    protected = re.findall(r"PROTECTED REPOS OK \((\d+) checked, (\d+) drift\)", stdout)
    require(len(protected) == 1 and protected[0] == ("10", "0"),
            name + " must prove all 10 protected repos and zero drift")
    vram = re.findall(r"RX 6900 XT VRAM:\s*([0-9.]+) MiB \(gate <= ([0-9.]+) MiB\)", stdout)
    require(len(vram) == 1, name + " lacks an unambiguous RX 6900 XT VRAM observation")
    used, limit = map(float, vram[0])
    require(math.isfinite(used) and math.isfinite(limit) and 0 <= used <= limit <= 50,
            name + " exceeds the 50 MiB VRAM gate")
    return {"protected_repositories_checked": 10, "protected_drift": 0,
            "dgpu_vram_mib": used, "vram_limit_mib": limit}


def output_argument(command: list[str], root: Path) -> str:
    require(isinstance(command, list) and all(isinstance(x, str) for x in command),
            "Guard command is not an argument vector")
    runners = [i for i, token in enumerate(command)
               if token in ("scripts/run_tests_v03.py", "./scripts/run_tests_v03.py")]
    require(len(runners) == 1, "Guard command must execute scripts/run_tests_v03.py directly")
    args = command[runners[0] + 1:]
    values = []
    for i, token in enumerate(args):
        if token == "--out":
            require(i + 1 < len(args), "Guard command has an incomplete --out argument")
            values.append(args[i + 1])
        elif token.startswith("--out="):
            values.append(token.partition("=")[2])
    require(len(values) == 1, "Guard command must name exactly one suite output")
    return portable_path(values[0], root)


def validate_suite(root: Path, suite_rel: str, guard_rel: str,
                   torch_minor: str, rocm_minor: str,
                   binaries: dict, sources: dict, build_sha: str) -> tuple[dict, list[str]]:
    suite_rel, guard_rel = portable_path(suite_rel, root), portable_path(guard_rel, root)
    record, guard = read_json(root, suite_rel), read_json(root, guard_rel)
    require(record.get("schema") == SCHEMA and record.get("release") == "0.3.0",
            "Wrong suite schema or release")
    require(record.get("runner") == "scripts/run_tests_v03.py" and record.get("output") == suite_rel,
            "Suite runner/output identity differs")
    require(record.get("full_pass") is True and record.get("returncode") == 0 and suite_passes(record),
            "Suite is not a complete zero-skip, zero-failure pass: " + suite_rel)
    check_version(record, torch_minor, rocm_minor)
    for key in ("binary_sha256", "binary_sha256_after", "loader_binary_sha256"):
        require(record.get(key) == binaries, "Suite binary pair differs: " + key)
    for key in ("source_sha256", "source_sha256_after"):
        require(record.get(key) == sources, "Current source differs from tested source: " + key)
    for key in ("build_manifest_sha256", "build_manifest_sha256_after"):
        require(record.get(key) == build_sha, "Suite build manifest differs from current build")
    require(guard.get("schema") == 3 and guard.get("returncode") == 0,
            "Guarded test run did not complete successfully")
    require(guard.get("allow_binary_change") is False and guard.get("binaries_unchanged") is True,
            "Test run allowed or observed a binary replacement")
    require(guard.get("readonly_sandbox") is True, "Read-only upstream sandbox evidence is missing")
    require(guard.get("lock") == "/tmp/rdna2_gpu_swarm.lock", "Wrong GPU lock")
    require(guard.get("python_dont_write_bytecode") == "1", "Bytecode guard was not enabled")
    wanted_miopen = {key: value for key, value in REQUIRED_ENV.items() if key != "PYTHONDONTWRITEBYTECODE"}
    require(guard.get("miopen_guards") == wanted_miopen, "MIOpen guards differ")
    for key in ("pre_vram_limit_mib", "post_vram_limit_mib"):
        require(finite_number(guard.get(key), key) == 50, "Guard did not request the 50 MiB limit")
    for key in ("binary_sha256", "binary_sha256_after"):
        require(guard.get(key) == binaries, "Guard pre/post binary pair differs: " + key)
    pre, post = check_gate(guard.get("pre"), "Pre"), check_gate(guard.get("post"), "Post")
    require(output_argument(guard.get("command"), root) == suite_rel,
            "Guard command names a different suite JSON")
    start = finite_number(guard.get("time_start"), "guard time_start")
    lock = finite_number(guard.get("lock_acquired_unix"), "lock acquisition")
    suite_start = finite_number(record.get("time_start"), "suite time_start")
    suite_end = finite_number(record.get("time_end"), "suite time_end")
    end = finite_number(guard.get("time_end"), "guard time_end")
    require(start <= lock <= suite_start <= suite_end <= end,
            "Suite timestamps are outside the locked guarded run")
    suite_sha = sha256_file(root / suite_rel)
    log_rel = portable_path(Path(guard_rel).with_suffix(".log"), root)
    log_sha = sha256_file(root / log_rel)
    require(guard.get("log_sha256") == log_sha, "Guard log hash differs")
    marker = f"{MARKER} {suite_rel} {suite_sha}"
    log = (root / log_rel).read_text(encoding="utf-8", errors="replace")
    require(log.splitlines().count(marker) == 1, "Guard log does not bind this exact suite JSON")
    detail = {
        "suite": suite_rel, "suite_sha256": suite_sha,
        "guard_run": guard_rel, "guard_run_sha256": sha256_file(root / guard_rel),
        "log": log_rel, "log_sha256": log_sha,
        "torch_version": record["torch_version"], "hip_version": record["hip_version"],
        "python_version": record.get("python_version"), "seed": record.get("seed"),
        "invocation_uuid": record.get("invocation_uuid"),
        "tests_discovered": record["tests_discovered"], "tests_run": record["tests_run"],
        "tests_passed": record["tests_passed"], "tests_failed": 0, "tests_errors": 0,
        "tests_skipped": 0, "tests_expected_failures": 0, "tests_unexpected_successes": 0,
        "device_profile": record.get("device_profile"), "pre": pre, "post": post,
    }
    return detail, sorted(record["discovered_test_ids"])


def validate_build(root: Path, build_rel: str, binaries: dict) -> dict:
    build = read_json(root, build_rel)
    hip, cpp = build.get("hip"), build.get("cpp_abi3")
    require(isinstance(hip, dict) and isinstance(cpp, dict), "Build manifest lacks HIP or host abi3 evidence")
    require(sorted(hip.get("arches", [])) == list(ARCHES), "Final build must contain gfx1030/1031/1032")
    for part, name in ((hip, BINARY_NAMES[1]), (cpp, BINARY_NAMES[0])):
        require(part.get("so_path") == name and part.get("so_sha256") == binaries[name],
                "Build manifest binary does not match the current pair")
    require(hip.get("so_bytes") == (root / BINARY_NAMES[1]).stat().st_size,
            "HIP binary size differs from the build manifest")
    tus = hip.get("tus")
    require(isinstance(tus, list) and bool(tus), "Build manifest has no translation units")
    seen, total, log_hashes = set(), 0, {}
    for tu in tus:
        name = tu.get("tu")
        require(isinstance(name, str) and name not in seen, "Invalid or duplicate translation unit")
        seen.add(name)
        require(tu.get("returncode") == 0, "A HIP translation unit failed")
        count = exact_nonnegative_int(tu.get("kernel_code_objects"), name + " kernel count")
        total += count
        for key in RESOURCE_KEYS:
            require(exact_nonnegative_int(tu.get(key), name + " " + key) == 0,
                    "Build resource gate failed: " + name + " " + key)
        log_rel = portable_path(tu.get("log"), root)
        log = (root / log_rel).read_text(encoding="utf-8", errors="replace")
        require(len(re.findall(r"Function Name:\s*", log)) == count,
                "Resource log kernel count differs: " + name)
        for key, pattern in RESOURCE_PATTERNS.items():
            values = [int(v) for v in re.findall(pattern, log)]
            require(len(values) == count and all(v == 0 for v in values),
                    "Resource log fails or omits " + key + ": " + name)
        require(re.search(r"\b(?:warning|error):", log, re.IGNORECASE) is None,
                "Compiler diagnostics contain warning/error: " + name)
        log_hashes[log_rel] = sha256_file(root / log_rel)
    require(total > 0 and hip.get("total_kernel_code_objects") == total,
            "Build total kernel count is missing or inconsistent")
    for part in (hip, cpp):
        needed = part.get("dt_needed")
        require(isinstance(needed, list) and needed and all(isinstance(n, str) for n in needed),
                "ELF dependency evidence is missing")
        require(not any(n.startswith(("libtorch", "libc10", "libhsa", "libpython")) for n in needed),
                "Torch/Python/HSA hard dependency violates ABI isolation")
    require("librdna2_kernels.so" in cpp["dt_needed"], "Host abi3 binding is not linked to the kernel library")
    cpp_log = "build/logs/stable_ops_cpp.log"
    text = (root / cpp_log).read_text(encoding="utf-8", errors="replace")
    require(re.search(r"\b(?:warning|error):", text, re.IGNORECASE) is None,
            "Host g++ diagnostics contain warning/error")
    log_hashes[cpp_log] = sha256_file(root / cpp_log)
    return {
        "manifest": build_rel, "manifest_sha256": sha256_file(root / build_rel),
        "architectures": list(ARCHES), "kernel_code_objects": total,
        **{key: 0 for key in RESOURCE_KEYS},
        "hip_dt_needed": hip["dt_needed"], "cpp_dt_needed": cpp["dt_needed"],
        "built_with_torch_headers": cpp.get("built_with_torch_headers"),
        "compile_log_sha256": log_hashes,
    }


def validate_release(root: Path, suite211: str, guard211: str,
                     suite212: str, guard212: str,
                     build_rel: str = "results/build_manifest.json") -> dict:
    root = root.resolve()
    build_rel = portable_path(build_rel, root)
    binaries, sources = binary_hashes(root), source_hashes(root)
    build = validate_build(root, build_rel, binaries)
    suites, ids = [], []
    for s, g, t, r in ((suite211, guard211, "2.11", "10.0"), (suite212, guard212, "2.12", "10.2")):
        proof, test_names = validate_suite(root, s, g, t, r, binaries, sources, build["manifest_sha256"])
        suites.append(proof)
        ids.append(test_names)
    require(ids[0] == ids[1], "The two PyTorch environments did not run the same complete test inventory")
    require(suites[0]["invocation_uuid"] and suites[0]["invocation_uuid"] != suites[1]["invocation_uuid"],
            "Dual-suite records must describe distinct invocations")
    require(binary_hashes(root) == binaries and source_hashes(root) == sources,
            "Binaries or sources changed while validating the freeze")
    require(sha256_file(root / build_rel) == build["manifest_sha256"],
            "Build manifest changed while validating the freeze")
    return {
        "schema": "torch-rdna2.frozen.v03",
        "release": "0.3.0",
        "created_unix": time.time(),
        "baseline_commit": "10488c5",
        "binary_sha256": binaries,
        "source_sha256": sources,
        "source_scope": ["csrc/**", "python/**", "tests/**", "scripts/**", "pyproject.toml", "LICENSE"],
        "build_manifest_sha256": build["manifest_sha256"],
        "arches": list(ARCHES),
        "kernel_code_objects": build["kernel_code_objects"],
        **{key: 0 for key in RESOURCE_KEYS},
        "build_evidence": build,
        "dual_torch_tests": suites,
        "test_ids": ids[0],
        "freeze_policy": (
            "One unchanged binary pair; complete zero-skip tests under PyTorch 2.11+rocm10.0 and "
            "2.12+rocm10.2; source, loader, build, suite and guarded-run evidence match. "
            "Every pre/post run checked all 10 protected repos with zero drift and VRAM at most 50 MiB. "
            "Performance targets and E2E quality are assessed by their separate measured evidence."
        ),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite211", required=True)
    parser.add_argument("--guard211", required=True)
    parser.add_argument("--suite212", required=True)
    parser.add_argument("--guard212", required=True)
    parser.add_argument("--build-manifest", default="results/build_manifest.json")
    parser.add_argument("--out", default="results/frozen_manifest_v03.json")
    args = parser.parse_args(argv)
    try:
        out_rel = portable_path(args.out)
        out = ROOT / out_rel
        require(out.suffix == ".json" and not out.exists(),
                "Freeze output must be a new JSON file; preserve existing evidence")
        record = validate_release(ROOT, args.suite211, args.guard211, args.suite212,
                                  args.guard212, args.build_manifest)
        record["branch"] = subprocess.check_output(
            ["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
        record["head_at_freeze"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        record = sanitize(record)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(record, indent=2, allow_nan=False) + "\n")
        print(json.dumps({
            "frozen_manifest": out_rel, "sha256": sha256_file(out),
            "binary_sha256": record["binary_sha256"],
            "tests_per_environment": [s["tests_run"] for s in record["dual_torch_tests"]],
            "kernel_code_objects": record["kernel_code_objects"],
        }, indent=2))
        return 0
    except Exception as exc:
        print(sanitize("Freeze rejected: " + type(exc).__name__ + ": " + str(exc)), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
