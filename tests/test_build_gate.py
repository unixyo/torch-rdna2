#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Build & ELF hygiene gate tests for librdna2_kernels.so and _C.abi3.so."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "results" / "build_manifest.json"
KERNEL_SO = ROOT / "python" / "torch_rdna2" / "_lib" / "librdna2_kernels.so"
ABI3_SO = ROOT / "python" / "torch_rdna2" / "_C.abi3.so"


class TestBuildAndElfGate(unittest.TestCase):
    def test_manifest_zero_spills_and_three_arches(self) -> None:
        self.assertTrue(MANIFEST.exists(), f"Missing {MANIFEST}")
        data = json.loads(MANIFEST.read_text(encoding="utf-8"))
        hip = data["hip"]
        self.assertEqual(hip["arches"], ["gfx1030", "gfx1031", "gfx1032"])
        self.assertGreater(hip["total_kernel_code_objects"], 1800)
        for tu in hip["tus"]:
            self.assertEqual(tu["returncode"], 0, tu["tu"])
            self.assertEqual(tu["vgpr_spill_count"], 0, tu["tu"])
            self.assertEqual(tu["sgpr_spill_count"], 0, tu["tu"])
            self.assertEqual(tu["scratch_gt0_count"], 0, tu["tu"])
            self.assertEqual(tu["warning_count"], 0, tu["tu"])

    def test_kernel_so_elf_dependencies(self) -> None:
        self.assertTrue(KERNEL_SO.exists())
        out = subprocess.check_output(["readelf", "-d", str(KERNEL_SO)], text=True)
        needed = re.findall(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]", out)
        self.assertIn("libamdhip64.so.7", needed)
        for dep in needed:
            self.assertFalse(dep.startswith("libtorch"), f"Disallowed dep {dep}")
            self.assertFalse(dep.startswith("libc10"), f"Disallowed dep {dep}")
            self.assertFalse(dep.startswith("libhsa"), f"Hard HSA dep {dep} (must use dlopen)")
            self.assertFalse(dep.startswith("libpython"), f"Disallowed dep {dep}")

    def test_abi3_so_isolation_and_no_venv_runpath(self) -> None:
        self.assertTrue(ABI3_SO.exists())
        out = subprocess.check_output(["readelf", "-d", str(ABI3_SO)], text=True)
        needed = re.findall(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]", out)
        self.assertIn("librdna2_kernels.so", needed)
        for dep in needed:
            self.assertFalse(dep.startswith(("libtorch", "libc10", "libhsa", "libpython")), dep)
        self.assertNotIn("/.venv", out)
        self.assertNotIn("/site-packages/", out)


if __name__ == "__main__":
    unittest.main()
