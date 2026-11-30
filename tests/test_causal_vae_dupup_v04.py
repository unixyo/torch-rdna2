# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""CPU oracle for Wan2.2 T1 DupUp3D view addition and scoped restoration."""
from __future__ import annotations
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
import torch
from torch import nn
import torch.nn.functional as F
from torch_rdna2 import causal_vae_accelerated
from torch_rdna2._causal_vae import _dupup_t1_add_, _dupup_t1_kind

class DupUp3D(nn.Module):
    __module__ = "comfy.ldm.wan.vae2_2"

    def __init__(self, ci, co, factor_t):
        super().__init__()
        self.in_channels, self.out_channels = ci, co
        self.factor_t, self.factor_s = factor_t, 2
        self.factor = factor_t * 4
        self.repeats = co * self.factor // ci

    def forward(self, x, first_chunk=False):
        # Independent oracle: exact source repeat -> shuffle -> first crop.
        x = x.repeat_interleave(self.repeats, dim=1)
        x = x.view(x.shape[0], self.out_channels, self.factor_t, 2, 2,
                   x.shape[2], x.shape[3], x.shape[4])
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        x = x.view(x.shape[0], self.out_channels, x.shape[2] * self.factor_t,
                   x.shape[4] * 2, x.shape[6] * 2)
        return x[:, :, self.factor_t - 1:] if first_chunk else x

class MainPath(nn.Module):
    def __init__(self, co):
        super().__init__()
        self.co = co

    def forward(self, x, feat_cache=None, feat_idx=None):
        y = F.interpolate(x[:, :self.co, 0], scale_factor=2, mode="nearest-exact")
        return (y * 0.375).unsqueeze(2).contiguous(memory_format=torch.channels_last_3d)

class Up_ResidualBlock(nn.Module):
    __module__ = "comfy.ldm.wan.vae2_2"

    def __init__(self, ci=8, co=4, factor_t=1):
        super().__init__()
        self.avg_shortcut = DupUp3D(ci, co, factor_t)
        self.upsamples = nn.Sequential(MainPath(co))

    def forward(self, x, feat_cache=None, feat_idx=None, first_chunk=False):
        out = x
        for layer in self.upsamples:
            out = layer(out, feat_cache, feat_idx)
        return out.add_(self.avg_shortcut(x, first_chunk))

class TestCausalVAEDupUpV04(unittest.TestCase):
    def test_views_match_repeat_shuffle_half_add_without_materialization(self):
        torch.manual_seed(411)
        for batch in (1, 2):
            for ci, co, factor_t, kind in ((8, 8, 1, "same"), (8, 8, 2, "same"),
                                          (8, 4, 2, "odd"), (8, 4, 1, "row")):
                with self.subTest(batch=batch, ci=ci, co=co, factor_t=factor_t):
                    x = torch.randn((batch, ci, 1, 3, 5), dtype=torch.float16).contiguous(
                        memory_format=torch.channels_last_3d)
                    source_copy = x.clone()
                    shortcut = DupUp3D(ci, co, factor_t)
                    self.assertEqual(_dupup_t1_kind(shortcut, x), kind)
                    initial = torch.randn((batch, co, 1, 6, 10), dtype=torch.float16).contiguous(
                        memory_format=torch.channels_last_3d)
                    expected = initial + shortcut(x, first_chunk=True)
                    actual = initial.clone()
                    pointer = actual.data_ptr()
                    with mock.patch.object(torch.Tensor, "repeat_interleave",
                                           side_effect=AssertionError("repeat allocated")), \
                         mock.patch.object(torch.Tensor, "contiguous",
                                           side_effect=AssertionError("copy allocated")):
                        returned = _dupup_t1_add_(x, actual, kind)
                    self.assertIs(returned, actual)
                    self.assertEqual(actual.data_ptr(), pointer)
                    self.assertTrue(actual.is_contiguous(memory_format=torch.channels_last_3d))
                    self.assertTrue(torch.equal(actual, expected))
                    self.assertTrue(torch.equal(x, source_copy))
        # The last upsample has factor_t=1: alternate channels by output ROW.
        x = torch.arange(6, dtype=torch.float16).reshape(1, 6, 1, 1, 1)
        out = torch.zeros((1, 3, 1, 2, 2), dtype=torch.float16)
        _dupup_t1_add_(x, out, "row")
        for channel in range(3):
            self.assertTrue(torch.equal(out[0, channel, 0],
                                        torch.tensor([[2*channel, 2*channel],
                                                      [2*channel+1, 2*channel+1]], dtype=torch.float16)))

    def test_structure_and_temporal_guards(self):
        x = torch.zeros((1, 8, 1, 3, 5), dtype=torch.float16)
        shortcut = DupUp3D(8, 4, 1)
        self.assertEqual(_dupup_t1_kind(shortcut, x), "row")
        self.assertIsNone(_dupup_t1_kind(shortcut, x.expand(1, 8, 2, 3, 5)))
        shortcut.factor_s = 3
        self.assertIsNone(_dupup_t1_kind(shortcut, x))
        shortcut.factor_s = 2
        shortcut.repeats += 1
        self.assertIsNone(_dupup_t1_kind(shortcut, x))
        shortcut.repeats -= 1
        self.assertIsNone(_dupup_t1_kind(DupUp3D(8, 2, 1), x))
        with self.assertRaises(ValueError):
            _dupup_t1_add_(x, torch.zeros((1, 4, 1, 5, 10), dtype=torch.float16), "row")

    def test_nested_scope_restoration_and_hook_fallback(self):
        model = Up_ResidualBlock().eval()
        original = model.forward
        x = torch.randn((1, 8, 1, 3, 5), dtype=torch.float16).contiguous(
            memory_format=torch.channels_last_3d)
        with torch.no_grad():
            expected = model(x, first_chunk=True)
            with mock.patch.dict(os.environ, {"TORCH_RDNA2_VAE_DUPUP_T1": "1"}), \
                 mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock,
                                   return_value=True):
                with causal_vae_accelerated(model) as outer:
                    outer_forward = model.forward
                    with mock.patch.object(model.avg_shortcut, "forward",
                                           side_effect=AssertionError("shortcut materialized")):
                        self.assertTrue(torch.equal(model(x, first_chunk=True), expected))
                    self.assertEqual(outer.stats["dupup_t1_calls"], 1)
                    with self.assertRaisesRegex(RuntimeError, "restore"):
                        with causal_vae_accelerated(model) as inner:
                            self.assertTrue(torch.equal(model(x, first_chunk=True), expected))
                            self.assertEqual(inner.stats["dupup_t1_calls"], 1)
                            raise RuntimeError("restore")
                    self.assertIs(model.forward, outer_forward)
                    seen = []
                    hook = model.avg_shortcut.register_forward_hook(lambda *args: seen.append(True))
                    try:
                        self.assertTrue(torch.equal(model(x, first_chunk=True), expected))
                        self.assertEqual(len(seen), 1)
                        self.assertEqual(outer.stats["dupup_t1_calls"], 1)
                    finally:
                        hook.remove()

                    for pre in (False, True):
                        seen = []
                        def post_hook(layer, args, result):
                            if layer is model.avg_shortcut:
                                seen.append(True)
                                return result + 1
                        def pre_hook(layer, args):
                            if layer is model.avg_shortcut:
                                seen.append(True)
                                return (args[0] + 1, *args[1:])
                        registry = torch.nn.modules.module
                        hook = (registry.register_module_forward_pre_hook(pre_hook) if pre
                                else registry.register_module_forward_hook(post_hook))
                        try:
                            expected_hooked = original(x, first_chunk=True)
                            seen.clear()
                            actual = model(x, first_chunk=True)
                            self.assertTrue(torch.equal(actual, expected_hooked))
                            self.assertEqual(len(seen), 1)
                            self.assertEqual(outer.stats["dupup_t1_calls"], 1)
                        finally:
                            hook.remove()
            self.assertEqual(model.forward, original)
            self.assertNotIn("forward", model.__dict__)
            with mock.patch.dict(os.environ, {"TORCH_RDNA2_VAE_DUPUP_T1": "1"}):
                with causal_vae_accelerated(model) as cpu_scope:
                    self.assertTrue(torch.equal(model(x, first_chunk=True), expected))
                    self.assertEqual(cpu_scope.stats["dupup_t1_calls"], 0)

if __name__ == "__main__":
    unittest.main()
