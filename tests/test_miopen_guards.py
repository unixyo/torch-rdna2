#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""MIOpen gfx1030 guard check: both names of the WrW53 switch must be set."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import torch_rdna2

V4R1 = "MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1"
WRW53_HIP = "MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53"
WRW53_OCL = "MIOPEN_DEBUG_CONV_DIRECT_OCL_WRW53"


def guards_with(env: dict[str, str]) -> dict:
    cleared = {k: v for k, v in os.environ.items() if not k.startswith("MIOPEN_DEBUG_")}
    with mock.patch.dict(os.environ, {**cleared, **env}, clear=True):
        return torch_rdna2.check_miopen_guards(mode="ignore")


class TestMiopenGuards(unittest.TestCase):
    def test_wrw53_name_read_by_rocm_7_2_is_required(self) -> None:
        rep = guards_with({V4R1: "0", WRW53_HIP: "0"})
        self.assertFalse(rep["ok"])
        self.assertEqual(list(rep["missing"]), [WRW53_OCL])

    def test_wrw53_name_read_after_the_rename_is_required(self) -> None:
        rep = guards_with({V4R1: "0", WRW53_OCL: "0"})
        self.assertFalse(rep["ok"])
        self.assertEqual(list(rep["missing"]), [WRW53_HIP])

    def test_all_three_exports_pass(self) -> None:
        rep = guards_with({V4R1: "0", WRW53_HIP: "0", WRW53_OCL: "0"})
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["missing"], {})


if __name__ == "__main__":
    unittest.main()
