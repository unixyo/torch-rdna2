#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""CPU-only release evidence audit; never initializes a GPU or changes core files.

Final example:
  python3 -B scripts/audit_release_v02.py --run forward-label --run backward-label
Working snapshot while final runs are pending:
  python3 -B scripts/audit_release_v02.py --static-only

The separate live protected-folder/VRAM gate remains the release owner's task.
Only explicitly selected completed run records are evaluated; failed experiments
are preserved and are not silently selected as release evidence.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SUFFIXES = {".py", ".hip", ".h", ".hpp", ".cuh", ".cpp", ".inc", ".c", ".cc", ".sh"}
EXPECTED_COUNTS = {"binary": 2, "source": 51, "build_manifest": 1, "dual_test_record": 2, "dual_test_log": 2}
EXPECTED_BINARY_PATHS = {
    "python/torch_rdna2/_C.abi3.so",
    "python/torch_rdna2/_lib/librdna2_kernels.so",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", default=[], metavar="LABEL_OR_JSON",
                        help="Repeat for each final guarded run label or repository-relative JSON path.")
    parser.add_argument("--static-only", action="store_true",
                        help="Audit current static files without claiming final run coverage.")
    parser.add_argument("--report", action="append", metavar="PATH",
                        help="Markdown file to check; defaults to REPORT_TORCH_RDNA2_V02.md and README.md.")
    parser.add_argument("--out", default="results/release_audit_v02.json")
    args = parser.parse_args()
    if not args.static_only and not args.run:
        parser.error("Supply final --run labels, or explicitly request --static-only.")
    return args


class Audit:
    def __init__(self):
        self.failures = []
        self.snapshots = {}

    def fail(self, check, message, path=None):
        row = {"check": check, "message": message}
        if path is not None:
            row["path"] = str(path)
        self.failures.append(row)

    def local(self, relative):
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError("Audit paths must remain inside the target repository")
        return path

    def read(self, relative):
        path = self.local(relative)
        before = path.stat()
        data = path.read_bytes()
        after = path.stat()
        signature = (after.st_size, after.st_mtime_ns)
        self.snapshots[str(path.relative_to(ROOT))] = signature
        if (before.st_size, before.st_mtime_ns) != signature:
            self.fail("snapshot", "File changed while being read; rerun after editing stops.", relative)
        return data

    def git(self, *arguments):
        return subprocess.run(["git", *arguments], cwd=ROOT, capture_output=True, check=False)

    def frozen(self):
        raw = self.read("results/frozen_manifest.json")
        manifest = json.loads(raw)
        expected = []
        for group, field in (("binary", "binary_sha256"), ("source", "source_sha256")):
            for relative, digest in manifest[field].items():
                expected.append((group, relative, digest))
        expected.append(("build_manifest", "results/build_manifest.json", manifest["build_manifest_sha256"]))
        for suite in manifest["dual_torch_tests"]:
            expected.append(("dual_test_record", suite["run"], suite["record_sha256"]))
            expected.append(("dual_test_log", str(Path(suite["run"]).with_suffix(".log")), suite["log_sha256"]))
        counts = dict(Counter(group for group, _, _ in expected))
        if counts != EXPECTED_COUNTS or len(expected) != 58:
            self.fail("frozen_hashes", "Frozen manifest does not enumerate the expected 58 records.")
        if set(manifest["binary_sha256"]) != EXPECTED_BINARY_PATHS:
            self.fail("frozen_hashes", "Frozen manifest does not identify the required production binary pair.")
        matched = 0
        for _, relative, digest in expected:
            try:
                actual = hashlib.sha256(self.read(relative)).hexdigest()
                if actual == digest:
                    matched += 1
                else:
                    self.fail("frozen_hashes", "SHA-256 differs from frozen manifest.", relative)
            except (OSError, ValueError) as exc:
                self.fail("frozen_hashes", type(exc).__name__ + ": " + str(exc), relative)
        return manifest, {
            "manifest_sha256": hashlib.sha256(raw).hexdigest(),
            "expected": 58, "enumerated": len(expected), "matched": matched,
            "group_counts": counts,
        }

    def guarded_stage(self, stage, label, name, threshold):
        problems = []
        if not isinstance(stage, dict):
            self.fail("run_" + name, "Missing completed " + name + " gate.", label)
            return {"passed": False}
        if type(stage.get("returncode")) is not int or stage["returncode"] != 0:
            problems.append("gate returncode must be integer 0")
        stdout = stage.get("stdout", "")
        if not isinstance(stdout, str):
            stdout = ""
        memory = re.findall(r"\bVRAM:\s*([0-9]+(?:\.[0-9]+)?)\s*MiB\b", stdout)
        vram = float(memory[0]) if len(memory) == 1 else None
        if vram is None or not math.isfinite(vram) or not 0 <= vram < threshold:
            problems.append("observed VRAM must be strictly below " + str(threshold) + " MiB")
        attempts = stage.get("attempts", [])
        if not isinstance(attempts, list):
            problems.append("attempts must be a list when present")
            attempts = []
        # Earlier post-VRAM settling observations may exceed the limit; their
        # protected-folder checks must still pass. Only the final observation
        # determines the post-VRAM gate, matching the existing runner contract.
        for item in [stage, *attempts]:
            text = item.get("stdout", "") if isinstance(item, dict) else ""
            protection = re.findall(r"PROTECTED REPOS OK \((\d+) checked, (\d+) drift\)", text)
            if not protection or any((int(n), int(d)) != (10, 0) for n, d in protection):
                problems.append("every recorded observation must show 10 protected repos and 0 drift")
                break
        for problem in problems:
            self.fail("run_" + name, problem, label)
        return {"passed": not problems, "vram_mib": vram, "strict_limit_mib": threshold,
                "recorded_attempts": len(attempts) or 1}

    def runs(self, values, binary_pair):
        result = []
        selected = set()
        for value in values:
            relative = "results/runs/" + value + ".json" if re.fullmatch(r"[A-Za-z0-9_-]+", value) else value
            if relative in selected:
                continue
            selected.add(relative)
            before = len(self.failures)
            try:
                raw = self.read(relative)
                record = json.loads(raw)
                if record.get("binary_sha256") != binary_pair:
                    self.fail("run_binary_pair", "Run does not identify the frozen production pair.", relative)
                if type(record.get("returncode")) is not int or record["returncode"] != 0:
                    self.fail("run_returncode", "Final child returncode must be integer 0.", relative)
                if record.get("readonly_sandbox") is not True:
                    self.fail("run_readonly", "Run must record readonly_sandbox=true.", relative)
                pre = self.guarded_stage(record.get("pre"), relative, "pre", 100)
                post = self.guarded_stage(record.get("post"), relative, "post", 50)
                result.append({
                    "label": record.get("label"), "path": relative,
                    "record_sha256": hashlib.sha256(raw).hexdigest(),
                    "passed": len(self.failures) == before,
                    "pre": pre, "post": post,
                })
            except (OSError, ValueError, TypeError, KeyError) as exc:
                self.fail("run_record", type(exc).__name__ + ": " + str(exc), relative)
                result.append({"path": relative, "passed": False})
        return result

    def source_headers(self, baseline):
        changed = self.git("diff", "--name-only", "--diff-filter=ACMR", "-z", baseline, "--")
        untracked = self.git("ls-files", "--others", "--exclude-standard", "-z")
        if changed.returncode or untracked.returncode:
            self.fail("source_headers", "Cannot enumerate changed/new source files with git.")
            return {"checked": 0}
        names = set(changed.stdout.decode().split("\0")) | set(untracked.stdout.decode().split("\0"))
        checked = 0
        digest = hashlib.sha256()
        for relative in sorted(names):
            if not relative or Path(relative).suffix not in SOURCE_SUFFIXES:
                continue
            try:
                data = self.read(relative)
                head = data[:2048].decode("utf-8", errors="replace")
                checked += 1
                digest.update(relative.encode() + b"\0" + hashlib.sha256(data).digest())
                if not re.search(r"(?m)SPDX-License-Identifier:[ \t]*MIT[ \t]*(?:\*/)?$", head):
                    self.fail("source_headers", "Missing exact SPDX MIT identifier in source header.", relative)
                if "Copyright (c) 2026 unixyo" not in head:
                    self.fail("source_headers", "Missing required 2026 unixyo copyright header.", relative)
            except (OSError, ValueError) as exc:
                self.fail("source_headers", type(exc).__name__ + ": " + str(exc), relative)
        return {"checked": checked, "baseline": baseline,
                "source_snapshot_sha256": digest.hexdigest(),
                "scope": "Changed/new source files relative to baseline, including untracked nonignored source."}

    def links(self, reports):
        result = []
        for relative in reports:
            try:
                data = self.read(relative)
                body = data.decode("utf-8")
                # Example code blocks do not introduce actual document links.
                body = re.sub(r"(?ms)^\s*\x60\x60\x60[^\n]*\n.*?^\s*\x60\x60\x60\s*$", "", body)
                targets = re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", body)
                targets += re.findall(r"(?m)^\s*\[[^\]]+\]:\s*(\S+)", body)
                checked = 0
                for target in targets:
                    target = target.strip()
                    if target.startswith("<") and ">" in target:
                        target = target[1:target.index(">")]
                    else:
                        target = target.split(" ", 1)[0]
                    parsed = urlsplit(target)
                    if parsed.scheme or parsed.netloc or not parsed.path or Path(parsed.path).is_absolute():
                        continue
                    path = (self.local(relative).parent / unquote(parsed.path)).resolve()
                    checked += 1
                    if not path.exists():
                        self.fail("relative_links", "Missing relative target: " + target, relative)
                result.append({"path": relative, "sha256": hashlib.sha256(data).hexdigest(),
                               "relative_links_checked": checked})
            except (OSError, ValueError, UnicodeError) as exc:
                self.fail("relative_links", type(exc).__name__ + ": " + str(exc), relative)
        return result

    def whitespace(self):
        result = []
        for arguments in (("diff", "--check"), ("diff", "--cached", "--check")):
            completed = self.git(*arguments)
            diagnostic = (completed.stdout + completed.stderr).decode("utf-8", errors="replace").strip()
            if completed.returncode:
                self.fail("git_diff_check", diagnostic or "git diff --check failed")
            result.append({"command": "git " + " ".join(arguments), "returncode": completed.returncode})
        return result

    def stable_snapshot(self):
        changed = []
        for relative, signature in self.snapshots.items():
            try:
                stat = self.local(relative).stat()
                if (stat.st_size, stat.st_mtime_ns) != signature:
                    changed.append(relative)
            except OSError:
                changed.append(relative)
        for relative in changed:
            self.fail("snapshot", "File changed during this audit; rerun after editing stops.", relative)
        return not changed


def main():
    args = parse_args()
    audit = Audit()
    report = {
        "schema": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "static_only" if args.static_only else "selected_final_runs",
        "scope": "CPU file/evidence audit only; live protected-folder and GPU/VRAM gate is separate.",
        "gpu_execution": False,
        "selected_run_count": len(set(args.run)),
    }
    try:
        manifest, report["frozen_hashes"] = audit.frozen()
        report["run_records"] = audit.runs(args.run, manifest["binary_sha256"])
        report["source_headers"] = audit.source_headers(manifest["baseline_commit"])
        report["relative_links"] = audit.links(args.report or ["REPORT_TORCH_RDNA2_V02.md", "README.md"])
        report["git_diff_check"] = audit.whitespace()
        report["snapshot_stable"] = audit.stable_snapshot()
    except (OSError, ValueError, TypeError, KeyError) as exc:
        audit.fail("audit_input", type(exc).__name__ + ": " + str(exc))
    report["failures"] = audit.failures
    report["passed"] = not audit.failures
    destination = audit.local(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    os.replace(temporary, destination)
    print(json.dumps({
        "output": str(destination.relative_to(ROOT)), "mode": report["mode"],
        "passed": report["passed"], "frozen_hashes_matched": report.get("frozen_hashes", {}).get("matched"),
        "selected_runs": len(report.get("run_records", [])),
        "source_headers_checked": report.get("source_headers", {}).get("checked"),
        "relative_links_checked": sum(x["relative_links_checked"] for x in report.get("relative_links", [])),
        "snapshot_stable": report.get("snapshot_stable"), "failures": audit.failures,
    }, indent=2), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
