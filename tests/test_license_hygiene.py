#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Automated MIT license & path-privacy hygiene gate for torch-rdna2."""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent.parent

# Forbidden copyleft / incompatible / third-party attribution strings inside core source trees
FORBIDDEN_LICENSE_RE = re.compile(
    r"AGPL|GPL-?[23]|LGPL|Apache-2\.0|Apache License|CC-BY|Creative Commons|"
    r"Comfy Org|NVIDIA CORPORATION|patientx|2kiss/flash-attention-rdna2.*copy|"
    r"LuXuxue/sageattention",
    re.IGNORECASE,
)

# Generic local filesystem / machine-path leak patterns (no personal identifiers stored here)
FORBIDDEN_PRIVACY_RE = re.compile(
    r"/home/[A-Za-z0-9_.-]+|/mnt/[A-Za-z0-9_.-]+|/Users/[A-Za-z0-9_.-]+|C:\\\\Users\\\\",
    re.IGNORECASE,
)

SCAN_DIRS = ["csrc", "python", "tests"]
EXTRA_PUBLIC_FILES = [
    "README.md",
    "pyproject.toml",
    "scripts/build.py",
    "results/build_manifest.json",
]
CODE_EXTS = {".hip", ".cuh", ".cpp", ".cc", ".h", ".hpp", ".inc", ".py"}


class TestLicenseAndPrivacyHygiene(unittest.TestCase):
    def test_root_license_is_mit(self) -> None:
        lic = (ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("MIT License", lic)
        self.assertIn("Copyright (c) 2026 unixyo", lic)

    def test_zero_forbidden_licenses_in_core(self) -> None:
        hits = []
        for sub in ("csrc", "python"):
            base = ROOT / sub
            if not base.exists():
                continue
            for path in sorted(base.rglob("*")):
                if not path.is_file() or path.suffix.lower() not in CODE_EXTS:
                    continue
                text = path.read_text(encoding="utf-8", errors="ignore")
                if "SPDX-License-Identifier: MIT" not in text[:500]:
                    hits.append(f"MISSING_MIT_SPDX: {path.relative_to(ROOT)}")
                m = FORBIDDEN_LICENSE_RE.search(text)
                if m:
                    hits.append(f"FORBIDDEN_LICENSE({m.group(0)}): {path.relative_to(ROOT)}")
        self.assertEqual(hits, [], f"License hygiene violations: {hits}")

    def test_zero_private_paths_in_public_surface(self) -> None:
        hits = []
        targets: list[Path] = []
        for sub in SCAN_DIRS:
            base = ROOT / sub
            if base.exists():
                for path in sorted(base.rglob("*")):
                    if path.is_file() and path.suffix.lower() in CODE_EXTS:
                        targets.append(path)
        for rel in EXTRA_PUBLIC_FILES:
            p = ROOT / rel
            if p.is_file():
                targets.append(p)
        for path in targets:
            if path.resolve() == Path(__file__).resolve():
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            m = FORBIDDEN_PRIVACY_RE.search(text)
            if m:
                hits.append(f"LOCAL_PATH({m.group(0)}): {path.relative_to(ROOT)}")
        self.assertEqual(hits, [], f"Privacy hygiene violations: {hits}")


if __name__ == "__main__":
    unittest.main()
