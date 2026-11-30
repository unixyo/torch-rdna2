#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Run the complete release unittest suite under scripts/run_guarded_v03.py.

This script does not acquire the GPU lock itself. Invoke it only as the child
command of the guarded runner. Imports are CPU-only until main() verifies the
required environment; importing this module for evidence helpers never loads
PyTorch or executes tests.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
import traceback
import unittest
import uuid

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
SCHEMA = "torch-rdna2.tests.v03"
BINARY_NAMES = (
    "python/torch_rdna2/_C.abi3.so",
    "python/torch_rdna2/_lib/librdna2_kernels.so",
)
SOURCE_DIRS = ("csrc", "python", "tests", "scripts")
CODE_EXTS = {".py", ".hip", ".h", ".hpp", ".cuh", ".cpp", ".cc", ".inc"}
SOURCE_EXTRAS = ("pyproject.toml", "LICENSE")
REQUIRED_ENV = {
    "PYTHONDONTWRITEBYTECODE": "1",
    "MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1": "0",
    "MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53": "0",
}
PRIVATE = re.compile(r"/(?:home|mnt|Users)/[^\s\"']+")
MARKER = "TORCH_RDNA2_SUITE_JSON"
DISCOVERY = {
    "start_directory": "tests",
    "top_level_directory": "tests",
    "pattern": "test*.py",
    "full_discovery": True,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def portable_path(path: str | Path, root: Path = ROOT) -> str:
    p = Path(path)
    p = (p if p.is_absolute() else root / p).resolve()
    try:
        return p.relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError("Evidence paths must remain inside the checkout") from exc


def sanitize(value, root: Path = ROOT):
    if isinstance(value, str):
        value = value.replace(str(root.resolve()) + "/", "")
        return PRIVATE.sub(lambda m: "external/" + Path(m.group(0)).name, value)
    if isinstance(value, dict):
        return {sanitize(str(k), root): sanitize(v, root) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(v, root) for v in value]
    return value


def binary_hashes(root: Path = ROOT) -> dict[str, str]:
    return {name: sha256_file(root / name) for name in BINARY_NAMES}


def source_hashes(root: Path = ROOT) -> dict[str, str]:
    paths = set()
    for folder in SOURCE_DIRS:
        base = root / folder
        if not base.is_dir():
            raise ValueError("Missing source directory: " + folder)
        for path in base.rglob("*"):
            if path.is_file() and path.suffix.lower() in CODE_EXTS:
                paths.add(portable_path(path, root))
    paths.update(SOURCE_EXTRAS)
    return {rel: sha256_file(root / rel) for rel in sorted(paths)}


def test_ids(suite) -> list[str]:
    ids = []
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            ids.extend(test_ids(test))
        else:
            ids.append(test.id())
    return ids


def suite_passes(record: dict) -> bool:
    zeros = ("tests_failed", "tests_errors", "tests_skipped",
             "tests_expected_failures", "tests_unexpected_successes")
    counts = ("tests_discovered", "tests_run", "tests_passed", *zeros)
    if any(type(record.get(k)) is not int or record[k] < 0 for k in counts):
        return False
    discovered = record["tests_discovered"]
    if discovered <= 0 or record["tests_run"] != discovered or record["tests_passed"] != discovered:
        return False
    if any(record[k] for k in zeros):
        return False
    expected = record.get("discovered_test_ids", [])
    executed = record.get("executed_test_ids", [])
    passed = record.get("passed_test_ids", [])
    if not all(isinstance(ids, list) and len(ids) == discovered for ids in (expected, executed, passed)):
        return False
    if len(set(expected)) != discovered or sorted(expected) != sorted(executed) or sorted(expected) != sorted(passed):
        return False
    return bool(
        record.get("discovery") == DISCOVERY
        and not record.get("fatal_error")
        and not record.get("discovery_errors")
        and record.get("guard_environment") == REQUIRED_ENV
        and record.get("cuda_available") is True
        and record.get("binaries_unchanged") is True
        and record.get("sources_unchanged") is True
        and record.get("build_manifest_unchanged") is True
        and record.get("loader_binary_sha256") == record.get("binary_sha256")
        and record.get("binary_sha256") == record.get("binary_sha256_after")
        and set(record.get("binary_sha256", {})) == set(BINARY_NAMES)
        and record.get("source_sha256") == record.get("source_sha256_after")
    )


class PortableStream:
    def __init__(self, stream):
        self.stream = stream

    def write(self, text):
        return self.stream.write(sanitize(text))

    def flush(self):
        return self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


class RecordingResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.executed_ids = []
        self.passed_ids = []

    def startTest(self, test):
        self.executed_ids.append(test.id())
        super().startTest(test)

    def addSuccess(self, test):
        self.passed_ids.append(test.id())
        super().addSuccess(test)


def summarize_result(result: RecordingResult) -> dict:
    return {
        "tests_run": result.testsRun,
        "tests_passed": len(result.passed_ids),
        "tests_failed": len(result.failures),
        "tests_errors": len(result.errors),
        "tests_skipped": len(result.skipped),
        "tests_expected_failures": len(result.expectedFailures),
        "tests_unexpected_successes": len(result.unexpectedSuccesses),
        "executed_test_ids": result.executed_ids,
        "passed_test_ids": result.passed_ids,
        "failures": [{"test": test.id(), "traceback": text} for test, text in result.failures],
        "errors": [{"test": test.id(), "traceback": text} for test, text in result.errors],
        "skips": [{"test": test.id(), "reason": reason} for test, reason in result.skipped],
        "expected_failures": [{"test": test.id(), "traceback": text} for test, text in result.expectedFailures],
        "unexpected_successes": [test.id() for test in result.unexpectedSuccesses],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="New checkout-relative suite evidence JSON")
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--verbosity", type=int, choices=(1, 2), default=2)
    args = parser.parse_args(argv)
    if not 0 <= args.seed <= 0xffffffff:
        parser.error("seed must be an unsigned 32-bit integer")
    try:
        out_rel = portable_path(args.out)
    except ValueError as exc:
        parser.error(str(exc))
    out = ROOT / out_rel
    if out.suffix != ".json" or out.exists():
        parser.error("--out must name a new .json file; preserve prior evidence")
    record = {
        "schema": SCHEMA,
        "release": None,  # Filled from the package actually loaded below.
        "runner": "scripts/run_tests_v03.py",
        "output": out_rel,
        "invocation_uuid": str(uuid.uuid4()),
        "time_start": time.time(),
        "seed": args.seed,
        "guard_environment": {key: os.environ.get(key) for key in REQUIRED_ENV},
        "python_version": sys.version.split()[0],
        "discovery": dict(DISCOVERY),
        "tests_discovered": 0,
        "tests_run": 0,
        "tests_passed": 0,
        "tests_failed": 0,
        "tests_errors": 0,
        "tests_skipped": 0,
        "tests_expected_failures": 0,
        "tests_unexpected_successes": 0,
        "discovered_test_ids": [],
        "executed_test_ids": [],
        "passed_test_ids": [],
        "full_pass": False,
        "returncode": 1,
    }
    result = None
    torch = None
    stdout, stderr = PortableStream(sys.stdout), PortableStream(sys.stderr)
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            if record["guard_environment"] != REQUIRED_ENV:
                raise RuntimeError("Run through scripts/run_guarded_v03.py with both MIOpen guards and bytecode disabled")
            record["binary_sha256"] = binary_hashes()
            record["source_sha256"] = source_hashes()
            record["build_manifest_sha256"] = sha256_file(ROOT / "results/build_manifest.json")
            sys.path.insert(0, str(ROOT / "python"))
            import torch
            from torch_rdna2._loader import loader_metadata
            from torch_rdna2.runtime import device_profile
            from torch_rdna2 import __version__ as package_version

            record["release"] = package_version
            record["torch_version"] = torch.__version__
            record["hip_version"] = torch.version.hip
            record["cuda_available"] = bool(torch.cuda.is_available())
            if not record["cuda_available"] or not torch.version.hip:
                raise RuntimeError("The complete release suite requires an available ROCm GPU")
            random.seed(args.seed)
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)
            try:
                import numpy as np
                np.random.seed(args.seed)
                record["numpy_seeded"] = True
            except ModuleNotFoundError:
                record["numpy_seeded"] = False
            meta = loader_metadata()
            record["loader_binary_sha256"] = {
                BINARY_NAMES[0]: meta["ext_sha256"],
                BINARY_NAMES[1]: meta["kernel_sha256"],
            }
            record["loader_versions"] = {
                "torch": meta["torch_version"], "hip": meta["hip_version"]
            }
            record["device_profile"] = device_profile(0)
            loader = unittest.TestLoader()
            suite = loader.discover(str(ROOT / "tests"), pattern="test*.py", top_level_dir=str(ROOT / "tests"))
            ids = test_ids(suite)
            record["discovered_test_ids"] = ids
            record["tests_discovered"] = len(ids)
            record["discovery_errors"] = list(loader.errors)
            runner = unittest.TextTestRunner(stream=sys.stderr, verbosity=args.verbosity,
                                             resultclass=RecordingResult, failfast=False)
            result = runner.run(suite)
            record.update(summarize_result(result))
            torch.cuda.synchronize()
        except BaseException as exc:
            record["fatal_error"] = {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            }
            traceback.print_exc()
        finally:
            if result is not None:
                record.update(summarize_result(result))
            try:
                record["binary_sha256_after"] = binary_hashes()
                record["source_sha256_after"] = source_hashes()
                record["build_manifest_sha256_after"] = sha256_file(ROOT / "results/build_manifest.json")
                record["binaries_unchanged"] = record.get("binary_sha256") == record["binary_sha256_after"]
                record["sources_unchanged"] = record.get("source_sha256") == record["source_sha256_after"]
                record["build_manifest_unchanged"] = record.get("build_manifest_sha256") == record["build_manifest_sha256_after"]
            except Exception as exc:
                record["post_snapshot_error"] = type(exc).__name__ + ": " + str(exc)
            record["time_end"] = time.time()
            record["seconds"] = record["time_end"] - record["time_start"]
            record["full_pass"] = suite_passes(record)
            record["returncode"] = 0 if record["full_pass"] else 1
            record = sanitize(record)
            out.parent.mkdir(parents=True, exist_ok=True)
            # Exclusive creation preserves an existing evidence record.
            with out.open("x", encoding="utf-8") as handle:
                handle.write(json.dumps(record, indent=2, allow_nan=False) + "\n")
    digest = sha256_file(out)
    print(f"{MARKER} {out_rel} {digest}", flush=True)
    print(json.dumps({key: record[key] for key in
                      ("full_pass", "tests_run", "tests_passed", "tests_failed",
                       "tests_errors", "tests_skipped", "returncode")}), flush=True)
    return record["returncode"]


if __name__ == "__main__":
    raise SystemExit(main())
