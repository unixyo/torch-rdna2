#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Unit tests for the reversible ComfyUI SDPA priority bridge and zombie-VRAM evictor."""
from __future__ import annotations

import sys
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import torch_rdna2


@contextmanager
def _mock_comfy_modules(*, use_tuple_priority: bool = False) -> Iterator[tuple[types.ModuleType, types.ModuleType, dict]]:
    saved = {k: sys.modules.get(k) for k in ("comfy", "comfy.ops", "comfy.model_management")}
    for k in ("comfy", "comfy.ops", "comfy.model_management"):
        sys.modules.pop(k, None)

    pkg = types.ModuleType("comfy")
    ops_mod = types.ModuleType("comfy.ops")
    mm_mod = types.ModuleType("comfy.model_management")

    base_items = [
        SDPBackend.FLASH_ATTENTION,
        SDPBackend.CUDNN_ATTENTION,
        SDPBackend.EFFICIENT_ATTENTION,
        SDPBackend.MATH,
    ]
    ops_mod.SDPA_BACKEND_PRIORITY = tuple(base_items) if use_tuple_priority else list(base_items)

    tracker = {"unload_calls": 0, "soft_empty_calls": 0, "soft_empty_args": [], "zombie_tensors": []}

    def unload_all_models() -> None:
        tracker["unload_calls"] += 1
        tracker["zombie_tensors"].clear()

    def soft_empty_cache(force: bool = False) -> None:
        tracker["soft_empty_calls"] += 1
        tracker["soft_empty_args"].append(force)

    mm_mod.unload_all_models = unload_all_models
    mm_mod.soft_empty_cache = soft_empty_cache
    pkg.ops = ops_mod
    pkg.model_management = mm_mod

    sys.modules["comfy"] = pkg
    sys.modules["comfy.ops"] = ops_mod
    sys.modules["comfy.model_management"] = mm_mod
    try:
        yield ops_mod, mm_mod, tracker
    finally:
        torch_rdna2.remove_comfy_bridge()
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


class TestComfyBridgeV03(unittest.TestCase):
    def setUp(self) -> None:
        torch_rdna2.remove_comfy_bridge()
        torch_rdna2.disable()

    def tearDown(self) -> None:
        torch_rdna2.remove_comfy_bridge()
        torch_rdna2.disable()

    def test_zero_side_effects_and_standalone_without_comfy(self) -> None:
        saved = {k: sys.modules.pop(k, None) for k in ("comfy", "comfy.ops", "comfy.model_management")}
        try:
            st0 = torch_rdna2.comfy_bridge_status()
            self.assertFalse(st0["active"])
            self.assertFalse(st0["patched_backend_priority"])

            with torch_rdna2.comfy_bridge(enable_sdpa=False) as handle:
                self.assertTrue(handle.active)
                st1 = torch_rdna2.comfy_bridge_status()
                self.assertTrue(st1["active"])
                self.assertFalse(st1["patched_backend_priority"])

            self.assertFalse(handle.active)
            ev = torch_rdna2.evict_zombie_vram(aggressive=True)
            self.assertFalse(ev["comfy_model_management_found"])
            self.assertFalse(ev["unloaded_models"])
        finally:
            for k, v in saved.items():
                if v is not None:
                    sys.modules[k] = v

    def test_priority_injection_and_bit_exact_restoration_list_and_tuple(self) -> None:
        for use_tuple in (False, True):
            with self.subTest(use_tuple=use_tuple):
                with _mock_comfy_modules(use_tuple_priority=use_tuple) as (ops_mod, mm_mod, tracker):
                    orig_obj = ops_mod.SDPA_BACKEND_PRIORITY
                    orig_snapshot = list(orig_obj)
                    orig_unload = mm_mod.unload_all_models

                    handle = torch_rdna2.install_comfy_bridge(
                        enable_sdpa=False,
                        patch_backend_priority=True,
                        evict_on_unload=True,
                    )
                    self.assertTrue(handle.active)
                    self.assertEqual(ops_mod.SDPA_BACKEND_PRIORITY[0], SDPBackend.OVERRIDEABLE)
                    self.assertEqual(list(ops_mod.SDPA_BACKEND_PRIORITY[1:]), orig_snapshot)
                    if not use_tuple:
                        # In-place mutation preserves imported list references across modules.
                        self.assertIs(ops_mod.SDPA_BACKEND_PRIORITY, orig_obj)

                    mm_mod.unload_all_models()
                    self.assertEqual(tracker["unload_calls"], 1)
                    self.assertEqual(tracker["soft_empty_calls"], 1)
                    self.assertEqual(tracker["soft_empty_args"], [True])

                    handle.remove()
                    self.assertFalse(handle.active)
                    self.assertIs(ops_mod.SDPA_BACKEND_PRIORITY, orig_obj)
                    self.assertEqual(list(ops_mod.SDPA_BACKEND_PRIORITY), orig_snapshot)
                    self.assertIs(mm_mod.unload_all_models, orig_unload)

    @unittest.skipUnless(torch.cuda.is_available() and torch_rdna2.is_rdna2_device(0), "RDNA2 ROCm required")
    def test_sdpa_hits_inside_comfy_priority_context_and_reverts(self) -> None:
        with _mock_comfy_modules(use_tuple_priority=False) as (ops_mod, mm_mod, tracker):
            # Exceed ComfyUI's 1024 * 128 = 131072 element threshold (1 * 8 * 256 * 128 = 262144).
            q = torch.randn(1, 8, 256, 128, device="cuda", dtype=torch.float16)
            k = torch.randn_like(q)
            v = torch.randn_like(q)

            # 1. Reproduce the exact 0%-hit bug when ONLY torch_rdna2.enabled() is active
            #    without patching SDPA_BACKEND_PRIORITY.
            with torch_rdna2.enabled(miopen_guards="ignore"):
                torch_rdna2.sdpa.reset_dispatch_stats()
                with sdpa_kernel(ops_mod.SDPA_BACKEND_PRIORITY, set_priority=True):
                    _ = F.scaled_dot_product_attention(q, k, v, is_causal=False)
                bug_stats = torch_rdna2.sdpa.dispatch_stats()
                self.assertEqual(bug_stats["fwd"], 0)
                self.assertGreaterEqual(bug_stats["fallback"], 1)

            # 2. With install_comfy_bridge(), the exact same sdpa_kernel(SDPA_BACKEND_PRIORITY)
            #    context hits torch_rdna2 Fwd + Bwd cleanly!
            with sdpa_kernel(SDPBackend.MATH):
                ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=True).half()

            with torch_rdna2.comfy_bridge(
                enable_sdpa=True,
                sdpa_allow_bf16_fp32=True,
                patch_backend_priority=True,
            ):
                torch_rdna2.sdpa.reset_dispatch_stats()
                qg = q.clone().requires_grad_(True)
                kg = k.clone().requires_grad_(True)
                vg = v.clone().requires_grad_(True)
                with sdpa_kernel(ops_mod.SDPA_BACKEND_PRIORITY, set_priority=True):
                    out = F.scaled_dot_product_attention(qg, kg, vg, is_causal=True)
                    out.sum().backward()
                hit_stats = torch_rdna2.sdpa.dispatch_stats()
                self.assertEqual(hit_stats["fwd"], 1)
                self.assertEqual(hit_stats["bwd"], 1)
                self.assertEqual(hit_stats["fallback"], 0)

                nrmse = float((out.detach().float() - ref.float()).norm() / ref.float().norm())
                self.assertLess(nrmse, 1e-3)

                # Explicit caller-forced MATH is still respected!
                torch_rdna2.sdpa.reset_dispatch_stats()
                with sdpa_kernel(SDPBackend.MATH):
                    _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                math_stats = torch_rdna2.sdpa.dispatch_stats()
                self.assertEqual(math_stats["fwd"], 0)

            # 3. Verify zombie-VRAM eviction frees held model tensors and allocator cache.
            tracker["zombie_tensors"].append(torch.empty((64 * 1024 * 1024 // 4,), device="cuda", dtype=torch.float32))
            ev = torch_rdna2.evict_zombie_vram(aggressive=True)
            self.assertTrue(ev["comfy_model_management_found"])
            self.assertTrue(ev["unloaded_models"])
            self.assertTrue(ev["soft_empty_cache_called"])
            self.assertTrue(ev["cuda_empty_cache_called"])
            self.assertGreaterEqual(ev["before_allocated_mib"], 63.0)
            self.assertGreaterEqual(ev["freed_allocated_mib"], 63.0)


if __name__ == "__main__":
    unittest.main()
