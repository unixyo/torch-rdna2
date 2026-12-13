#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Exercise the doctor CLI without requiring PyTorch, built extensions or a GPU."""
from __future__ import annotations

import io
import json
import runpy
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

CLI = Path(__file__).resolve().parents[1] / "python" / "torch_rdna2" / "cli.py"
WRW53 = "MIOPEN_DEBUG_CONV_DIRECT_OCL_WRW53"


class TestDoctorCLI(unittest.TestCase):
    def check_output(self, *, ok: bool, as_json: bool) -> None:
        missing = {} if ok else {WRW53: {"expected": "0", "actual": None}}
        report = {
            "torch_version": "test", "hip_version": "test",
            "sdp_overrideable_supported": True, "devices": [],
            "miopen_guards": {"ok": ok, "missing": missing},
            "artifacts": {"kernel_sha256": "kernel", "ext_sha256": "ext"},
        }
        # Stub only the imports and the report source; run the real CLI parser and renderer.
        modules = {name: mock.Mock() for name in (
            "torch", "torch.nn", "torch.nn.functional", "torch.nn.attention", "torch_rdna2",
        )}
        modules["torch_rdna2"].__version__ = "test"
        modules["torch_rdna2"].doctor_report.return_value = report
        outputs = []
        for strict in (False, True):
            argv = [str(CLI), "doctor"]
            if as_json:
                argv.append("--json")
            if strict:
                argv.append("--strict")
            output = io.StringIO()
            with mock.patch.dict(sys.modules, modules), mock.patch.object(sys, "argv", argv), \
                    redirect_stdout(output), self.assertRaises(SystemExit) as exit_info:
                runpy.run_path(str(CLI), run_name="__main__")
            self.assertEqual(exit_info.exception.code, 1 if strict and not ok else 0)
            outputs.append(output.getvalue())
        self.assertEqual(outputs[0], outputs[1])
        if as_json:
            self.assertEqual(json.loads(outputs[0]), report)
        else:
            self.assertIn(f"MIOpen gfx1030 guards OK: {ok}", outputs[0])
            self.assertEqual(f"WARN: export {WRW53}=0" in outputs[0], not ok)
            self.assertIn("_C.abi3.so", outputs[0])

    def test_text_pass(self):
        self.check_output(ok=True, as_json=False)

    def test_text_fail(self):
        self.check_output(ok=False, as_json=False)

    def test_json_pass(self):
        self.check_output(ok=True, as_json=True)

    def test_json_fail(self):
        self.check_output(ok=False, as_json=True)


if __name__ == "__main__":
    unittest.main()
