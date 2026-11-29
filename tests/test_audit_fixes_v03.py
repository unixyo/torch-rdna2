#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Regression tests for v0.3.0 external-audit hardening fixes."""
from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch.nn.attention import SDPBackend

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import torch_rdna2
from torch_rdna2.comfy_gguf import install_comfy_gguf_bridge


def _load_build_module():
    spec = importlib.util.spec_from_file_location("rdna2_build_script", ROOT / "scripts" / "build.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestAuditFixesV03(unittest.TestCase):
    def setUp(self) -> None:
        torch_rdna2.remove_comfy_bridge()
        torch_rdna2.disable()

    def tearDown(self) -> None:
        torch_rdna2.remove_comfy_bridge()
        torch_rdna2.disable()

    def test_comfy_bridge_stale_handle_does_not_remove_newer_install(self) -> None:
        saved = {k: sys.modules.get(k) for k in ("comfy", "comfy.ops")}
        pkg = types.ModuleType("comfy")
        ops_mod = types.ModuleType("comfy.ops")
        ops_mod.SDPA_BACKEND_PRIORITY = [SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]
        pkg.ops = ops_mod
        sys.modules["comfy"] = pkg
        sys.modules["comfy.ops"] = ops_mod
        try:
            h1 = torch_rdna2.install_comfy_bridge(enable_sdpa=False, patch_backend_priority=True)
            self.assertTrue(h1.active)
            h2 = torch_rdna2.install_comfy_bridge(enable_sdpa=False, patch_backend_priority=True)
            self.assertFalse(h1.active)
            self.assertTrue(h2.active)
            # Removing stale handle h1 must not tear down h2.
            h1.remove()
            self.assertTrue(h2.active)
            self.assertTrue(torch_rdna2.comfy_bridge_status()["active"])
            self.assertEqual(ops_mod.SDPA_BACKEND_PRIORITY[0], SDPBackend.OVERRIDEABLE)
            h2.remove()
            self.assertFalse(h2.active)
            self.assertEqual(ops_mod.SDPA_BACKEND_PRIORITY, [SDPBackend.FLASH_ATTENTION, SDPBackend.MATH])
        finally:
            torch_rdna2.remove_comfy_bridge()
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_comfy_bridge_rollback_on_mid_install_exception(self) -> None:
        with mock.patch.object(torch_rdna2.conv, "enable_unit_temporal_conv2d", side_effect=RuntimeError("boom")):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                torch_rdna2.install_comfy_bridge(enable_sdpa=True, conv_t1_3d=True, patch_backend_priority=False)
        st = torch_rdna2.comfy_bridge_status()
        self.assertFalse(st["active"])
        self.assertFalse(st["sdpa_override"]["enabled"])

    def test_comfy_gguf_fallback_and_inherited_method_restoration(self) -> None:
        class BaseLinear:
            def forward_comfy_cast_weights(self, x):
                return x + 1.0

        class SubLinear(BaseLinear):
            pass

        self.assertNotIn("forward_comfy_cast_weights", SubLinear.__dict__)
        handle = install_comfy_gguf_bridge(linear_classes=[SubLinear], min_out_features=32, min_rows=1)
        try:
            self.assertIn("forward_comfy_cast_weights", SubLinear.__dict__)
            mod = SubLinear()
            x = torch.randn(4, 32, requires_grad=True)
            with torch.no_grad():
                out = mod.forward_comfy_cast_weights(x)
            self.assertTrue(torch.equal(out, x + 1.0))
            self.assertEqual(handle.stats["fallback"], 1)
            self.assertEqual(handle.stats["fallback:input_contract"], 1)
        finally:
            handle.remove()
        self.assertNotIn("forward_comfy_cast_weights", SubLinear.__dict__)
        self.assertIs(SubLinear.forward_comfy_cast_weights, BaseLinear.forward_comfy_cast_weights)

    def test_build_resource_gate_rejects_empty_or_mismatched_diagnostics(self) -> None:
        b = _load_build_module()
        empty = b.parse_resource_log("")
        self.assertFalse(b._resource_diagnostics_complete("sage_v35.hip", empty))
        self.assertTrue(b._resource_diagnostics_complete("runtime_info.hip", empty))
        partial = b.parse_resource_log("Function Name: k1\nVGPRs Spill: 0\n")
        self.assertFalse(b._resource_diagnostics_complete("sage_v35.hip", partial))
        complete = b.parse_resource_log(
            "Function Name: k1\nVGPRs Spill: 0\nSGPRs Spill: 0\nScratchSize [bytes/lane]: 0\n"
        )
        self.assertTrue(b._resource_diagnostics_complete("sage_v35.hip", complete))

    @unittest.skipUnless(torch.cuda.is_available() and torch_rdna2.is_rdna2_device(0), "RDNA2 ROCm required")
    def test_raw_v03_ops_reject_aliasing_self_overlap_and_misaligned_q8(self) -> None:
        torch_rdna2._loader.load_extension()
        B, H, N, D = 1, 2, 128, 128
        q = torch.randn(B, H, N, D, device="cuda", dtype=torch.float16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        qq = torch.empty(B * H, N, D, device="cuda", dtype=torch.int8)
        kq = torch.empty_like(qq)
        qs = torch.empty(B * H, 2, device="cuda", dtype=torch.float32)
        ks = torch.empty(B * H, 2, device="cuda", dtype=torch.float32)
        km = torch.empty(B * H, D, device="cuda", dtype=torch.float32)

        # 1) Sage v3.5 out aliasing q must fail closed
        rc_alias = int(torch.ops.torch_rdna2.sdpa_sage_v35(q, k, v, qq, kq, qs, ks, km, q, False, D ** -0.5))
        self.assertLess(rc_alias, 0)

        # 2) Sage v3.5 self-overlapping out (stride 0) must fail closed
        out_bcast = torch.empty(B, H, 1, D, device="cuda", dtype=torch.float16).expand(B, H, N, D)
        rc_overlap = int(torch.ops.torch_rdna2.sdpa_sage_v35(q, k, v, qq, kq, qs, ks, km, out_bcast, False, D ** -0.5))
        self.assertLess(rc_overlap, 0)

        # 3) GGUF raw op must reject 16B-misaligned q8 and overlapping buffers
        raw_buf = torch.zeros(4 * 32 + 16, device="cuda", dtype=torch.int8)
        misaligned_q = raw_buf[1 : 1 + 4 * 32].view(4, 32)
        ds = torch.zeros(4, 1, 2, device="cuda", dtype=torch.float32)
        w = torch.zeros(32 * 18, device="cuda", dtype=torch.uint8)
        c = torch.zeros(4, 32, device="cuda", dtype=torch.float32)
        rc_align = int(torch.ops.torch_rdna2.gguf_gemm_v03(misaligned_q, ds, w, c, None, 2))
        self.assertLess(rc_align, 0)

        aligned_q = raw_buf[: 4 * 32].view(4, 32)
        overlap_c = aligned_q.view(torch.float32).view(4, 8)
        w_small = torch.zeros(8 * 18, device="cuda", dtype=torch.uint8)
        rc_gguf_alias = int(torch.ops.torch_rdna2.gguf_gemm_v03(aligned_q, ds, w_small, overlap_c, None, 2))
        self.assertLess(rc_gguf_alias, 0)


if __name__ == "__main__":
    unittest.main()
