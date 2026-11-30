#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Regression tests for v0.4 external cross-audit (Sol + Opus) fixes.

Covers non-LIFO & cross-context handle removal, non-RDNA2 fallback,
non-ComfyUI 6-tuple _padding safety, CPU cache fallback, bias.requires_grad
and string padding fallback, footprint (-3) fallback, _norm_silu_pair
_compiled_call_impl guard, ComfyUI run_every_op cancellation hook,
invalidate_weights / cache_weights=False / model.to('cpu') / load_state_dict
eviction, disable_unit_temporal_conv2d coexistence, direct BN96 (C_out=96/192)
GPU oracle, and direct supported_wan21 structural contract tests.
"""
from __future__ import annotations

import contextvars
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_rdna2
from torch_rdna2 import conv
from torch_rdna2._causal_vae import (
    CausalVAEHandle,
    _SCOPE,
    causal_vae_accelerated,
    patch_wan_vae,
)
from torch_rdna2._vae_tiling_v04 import decode_spatially_tiled, supported_wan21


class _DiffusersStyleCausalConv3d(nn.Conv3d):
    """Official Wan / diffusers-style Conv3d with 6-tuple _padding."""

    def __init__(self, ci=8, co=8):
        super().__init__(ci, co, (3, 3, 3), padding=0, dtype=torch.float16)
        self._padding = (1, 1, 1, 1, 2, 0)
        self.calls = 0

    def forward(self, x, cache_x=None):
        self.calls += 1
        x = F.pad(x, self._padding)
        return super().forward(x)


class _ComfyStyleCausalConv3d(nn.Conv3d):
    __module__ = "comfy.ldm.wan.vae"

    def __init__(self, ci=8, co=8, kernel=(3, 3, 3)):
        super().__init__(ci, co, kernel, padding=(0, kernel[1] // 2, kernel[2] // 2),
                         dtype=torch.float16)
        self._padding = kernel[0] - 1
        self.orig_calls = 0

    def forward(self, x, cache_x=None, cache_list=None, cache_idx=None):
        self.orig_calls += 1
        if cache_list is not None:
            cache_x = cache_list[cache_idx]
            cache_list[cache_idx] = None
        if cache_x is not None:
            cache_x = cache_x.to(device=x.device, dtype=x.dtype)
        w = self.weight
        if cache_x is None and x.shape[2] == 1:
            w = w[:, :, -1:]
        elif self._padding > 0:
            pieces = []
            pad = max(0, self._padding - (0 if cache_x is None else cache_x.shape[2]))
            if pad:
                pieces.append(x.new_zeros(x.shape[0], x.shape[1], pad, *x.shape[3:]))
            if cache_x is not None:
                pieces.append(cache_x)
            pieces.append(x)
            x = torch.cat(pieces, dim=2)
        return F.conv3d(x, w, self.bias, stride=self.stride, padding=self.padding)


_ComfyStyleCausalConv3d.__name__ = "CausalConv3d"


def _build_synthetic_wan21_vae():
    """Minimal WanVAE structure matching supported_wan21's exact contract."""

    class RMS_norm(nn.Module):
        __module__ = "comfy.ldm.wan.vae"

        def __init__(self, dim):
            super().__init__()
            self.channel_first = True
            self.scale = dim ** 0.5
            self.gamma = nn.Parameter(torch.ones((dim, 1, 1, 1), dtype=torch.float16))
            self.bias = None

        def forward(self, x):
            return F.normalize(x, dim=1) * self.scale * self.gamma

    class ResidualBlock(nn.Module):
        __module__ = "comfy.ldm.wan.vae"

        def __init__(self, dim):
            super().__init__()
            self.residual = nn.Sequential(
                RMS_norm(dim),
                nn.SiLU(),
                _ComfyStyleCausalConv3d(dim, dim, (3, 3, 3)),
                RMS_norm(dim),
                nn.SiLU(),
                nn.Dropout(0.0),
                _ComfyStyleCausalConv3d(dim, dim, (3, 3, 3)),
            )
            self.shortcut = nn.Identity()

        def forward(self, x, feat_cache=None, feat_idx=None):
            return x

    class AttentionBlock(nn.Module):
        __module__ = "comfy.ldm.wan.vae"

        def forward(self, x, feat_cache=None, feat_idx=None):
            return x

    class Resample(nn.Module):
        __module__ = "comfy.ldm.wan.vae"

        def __init__(self, dim, mode):
            super().__init__()
            self.dim = dim
            self.mode = mode
            self.resample = nn.Sequential(
                nn.Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim, 3, padding=1, dtype=torch.float16),
            )
            if mode == "upsample3d":
                self.time_conv = _ComfyStyleCausalConv3d(dim, dim * 2, (3, 1, 1))

        def forward(self, x, feat_cache=None, feat_idx=None):
            return x

    class Decoder3d(nn.Module):
        __module__ = "comfy.ldm.wan.vae"

        def __init__(self, dim=8):
            super().__init__()
            self.conv1 = _ComfyStyleCausalConv3d(dim, dim, (3, 3, 3))
            self.middle = nn.Sequential(ResidualBlock(dim), AttentionBlock(), ResidualBlock(dim))
            ups = []
            for idx in range(15):
                if idx in (3, 7):
                    ups.append(Resample(dim, "upsample3d"))
                elif idx == 11:
                    ups.append(Resample(dim, "upsample2d"))
                else:
                    ups.append(ResidualBlock(dim))
            self.upsamples = nn.ModuleList(ups)
            self.head = nn.Sequential(
                RMS_norm(dim),
                nn.SiLU(),
                _ComfyStyleCausalConv3d(dim, 3, (3, 3, 3)),
            )

        def run_up(self, start, xs, feat_cache, feat_idx, collector):
            return None

    class WanVAE(nn.Module):
        __module__ = "comfy.ldm.wan.vae"

        def __init__(self, dim=8):
            super().__init__()
            self.conv2 = _ComfyStyleCausalConv3d(dim, dim, (1, 1, 1))
            self.decoder = Decoder3d(dim)

        def decode(self, z):
            return z

    return WanVAE().eval()


class TestAuditFixesV04(unittest.TestCase):
    def test_non_lifo_handle_removal_preserves_active_scope_and_clean_restore(self):
        layer = nn.Conv2d(8, 8, 1, dtype=torch.float16)
        orig_forward = layer.forward
        h1 = patch_wan_vae(layer)
        h2 = patch_wan_vae(layer)
        self.assertIs(_SCOPE.get(), h2)
        # Non-LIFO: remove outer h1 while inner h2 is still active.
        h1.remove()
        self.assertFalse(h1.active)
        self.assertTrue(h2.active)
        self.assertIs(_SCOPE.get(), h2)
        # h2 still accelerates calls and intercepts forward.
        with mock.patch("torch_rdna2._causal_vae._module_supported", return_value=True), \
             mock.patch.object(h2, "_conv_dispatch", return_value=torch.zeros(1)) as disp:
            out = layer(torch.zeros((1, 8, 2, 2), dtype=torch.float16))
            self.assertEqual(disp.call_count, 1)
            self.assertEqual(tuple(out.shape), (1,))
        # Removing h2 restores the true original method (not dead h1 wrapper).
        h2.remove()
        self.assertFalse(h2.active)
        self.assertIsNone(_SCOPE.get())
        self.assertNotIn("forward", layer.__dict__)
        self.assertNotIn("_apply", layer.__dict__)
        self.assertNotIn("load_state_dict", layer.__dict__)
        self.assertEqual(layer.forward, orig_forward)

    def test_three_level_non_lifo_removal_restores_outer_live_scope(self):
        layer = nn.Conv2d(8, 8, 1, dtype=torch.float16)
        h1 = patch_wan_vae(layer)
        h2 = patch_wan_vae(layer)
        h3 = patch_wan_vae(layer)
        self.assertIs(_SCOPE.get(), h3)
        h2.remove()
        self.assertIs(_SCOPE.get(), h3)
        h3.remove()
        # Skips dead h2 and returns directly to live h1.
        self.assertIs(_SCOPE.get(), h1)
        h1.remove()
        self.assertIsNone(_SCOPE.get())
        self.assertNotIn("forward", layer.__dict__)

    def test_cross_context_remove_does_not_raise_and_restores_model(self):
        layer = nn.Conv2d(4, 4, 1, dtype=torch.float16)
        handle = patch_wan_vae(layer)
        self.assertIn("forward", layer.__dict__)
        ctx = contextvars.copy_context()
        ctx.run(handle.remove)
        self.assertFalse(handle.active)
        self.assertNotIn("forward", layer.__dict__)
        self.assertNotIn("_apply", layer.__dict__)

    def test_non_rdna2_device_falls_back_cleanly_for_conv_and_norm(self):
        conv_layer = nn.Conv2d(8, 8, 3, padding=1, dtype=torch.float16)
        x = torch.randn((1, 8, 4, 4), dtype=torch.float16)

        class RMS_norm(nn.Module):
            __module__ = "comfy.ldm.wan.vae"

            def __init__(self):
                super().__init__()
                self.channel_first = True
                self.scale = 8.0
                self.gamma = nn.Parameter(torch.ones((64, 1, 1), dtype=torch.float16))
                self.bias = None

            def forward(self, val):
                return val + 2.0

        norm_layer = RMS_norm()
        xn = torch.randn((1, 64, 2, 2), dtype=torch.float16)

        with torch.no_grad(), \
             mock.patch("torch_rdna2._causal_vae.is_rdna2_device", return_value=False), \
             mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True):
            with causal_vae_accelerated(conv_layer) as h_conv:
                with mock.patch.object(h_conv, "_conv_dispatch", side_effect=AssertionError("must fall back")):
                    y = conv_layer(x)
                self.assertEqual(h_conv.stats["unsupported_calls"], 1)
                self.assertEqual(h_conv.stats["conv2d_calls"], 0)
                self.assertTrue(torch.equal(y, F.conv2d(x, conv_layer.weight, conv_layer.bias, padding=1)))

            with causal_vae_accelerated(norm_layer) as h_norm:
                yn = norm_layer(xn)
                self.assertEqual(h_norm.stats["fused_norm_calls"], 0)
                self.assertTrue(torch.equal(yn, xn + 2.0))

    def test_diffusers_six_tuple_padding_conv3d_keeps_original_method(self):
        layer = _DiffusersStyleCausalConv3d(8, 8).eval()
        x = torch.randn((1, 8, 2, 4, 4), dtype=torch.float16)
        with torch.no_grad():
            expected = layer(x)
            layer.calls = 0
            with causal_vae_accelerated(layer) as handle:
                self.assertNotIn("forward", layer.__dict__)
                actual = layer(x)
            self.assertEqual(layer.calls, 1)
            self.assertEqual(handle.stats["causal_calls"], 0)
            self.assertEqual(handle.stats["conv3d_calls"], 0)
            self.assertTrue(torch.equal(actual, expected))

    def test_bias_requires_grad_and_string_padding_fall_back(self):
        same_conv = nn.Conv2d(8, 8, 3, padding="same", dtype=torch.float16)
        grad_bias_conv = nn.Conv2d(8, 8, 3, padding=1, dtype=torch.float16)
        grad_bias_conv.weight.requires_grad_(False)
        grad_bias_conv.bias.requires_grad_(True)
        x = torch.randn((1, 8, 4, 4), dtype=torch.float16)
        with mock.patch("torch_rdna2._causal_vae.is_rdna2_device", return_value=True), \
             mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True):
            with causal_vae_accelerated(same_conv) as h1:
                with mock.patch.object(h1, "_conv_dispatch", side_effect=AssertionError("must fall back")):
                    _ = same_conv(x)
                self.assertEqual(h1.stats["unsupported_calls"], 1)
            with causal_vae_accelerated(grad_bias_conv) as h2:
                with mock.patch.object(h2, "_conv_dispatch", side_effect=AssertionError("must fall back")):
                    _ = grad_bias_conv(x)
                self.assertEqual(h2.stats["unsupported_calls"], 1)

    def test_cpu_cache_x_and_footprint_error_fall_back_in_causal(self):
        layer = _ComfyStyleCausalConv3d(8, 8, (3, 3, 3)).eval()
        if not torch.cuda.is_available():
            raise RuntimeError("GPU required for cross-device cache fallback test")
        layer = layer.cuda()
        x = torch.randn((1, 8, 2, 4, 4), dtype=torch.float16, device="cuda")
        cpu_cache = torch.randn((1, 8, 2, 4, 4), dtype=torch.float16, device="cpu")
        with torch.no_grad():
            expected = layer(x, cache_x=cpu_cache)
            layer.orig_calls = 0
            with causal_vae_accelerated(layer) as h:
                actual = layer(x, cache_x=cpu_cache)
                self.assertEqual(layer.orig_calls, 1)
                self.assertEqual(h.stats["unsupported_calls"], 1)
                self.assertEqual(h.stats["causal_calls"], 0)
                self.assertTrue(torch.allclose(actual, expected))

            # Footprint (-3) error falls back cleanly without losing cache_list entry.
            gpu_cache = cpu_cache.cuda()
            cache_list = [gpu_cache]
            layer.orig_calls = 0
            with causal_vae_accelerated(layer) as h2:
                with mock.patch("torch_rdna2.conv._direct_conv3d",
                                side_effect=RuntimeError("fp16_conv3d: HIP launch failed, code -3")), \
                     mock.patch("torch_rdna2.conv.causal_conv3d",
                                side_effect=RuntimeError("fp16_conv3d: HIP launch failed, code -3")):
                    actual2 = layer(x, cache_list=cache_list, cache_idx=0)
                self.assertEqual(layer.orig_calls, 1)
                self.assertEqual(h2.stats["unsupported_calls"], 1)
                self.assertIsNone(cache_list[0])
                self.assertTrue(torch.allclose(actual2, expected))

    def test_norm_silu_pair_declines_compiled_call_impl(self):
        class RMS_norm(nn.Module):
            __module__ = "comfy.ldm.wan.vae"

            def forward(self, x):
                return x + 1

        norm = RMS_norm()
        silu = nn.SiLU()
        seq = nn.Sequential(norm, silu)
        x = torch.ones((1, 64, 2, 2), dtype=torch.float16)
        handle = CausalVAEHandle()
        silu._compiled_call_impl = lambda val: val
        try:
            with mock.patch.object(handle, "_norm", side_effect=AssertionError("must not fuse")):
                self.assertIsNone(handle._norm_silu_pair(list(seq), 0, x))
        finally:
            silu._compiled_call_impl = None

    def test_comfy_run_every_op_cancel_check_invoked(self):
        class _Cancelled(RuntimeError):
            pass

        calls = []

        def fake_run_every_op():
            calls.append(True)
            if len(calls) >= 2:
                raise _Cancelled("user cancelled")

        fake_ops = types.ModuleType("comfy.ops")
        fake_ops.run_every_op = fake_run_every_op
        layer = nn.Conv2d(8, 8, 1, dtype=torch.float16)
        x = torch.zeros((1, 8, 2, 2), dtype=torch.float16)
        with mock.patch.dict(sys.modules, {"comfy.ops": fake_ops}), \
             mock.patch("torch_rdna2._causal_vae._module_supported", return_value=True):
            with causal_vae_accelerated(layer) as h:
                with mock.patch.object(h, "_conv_dispatch", return_value=x):
                    layer(x)
                    with self.assertRaises(_Cancelled):
                        layer(x)
        self.assertEqual(len(calls), 2)

    def test_weight_cache_invalidation_data_copy_to_cpu_and_load_state_dict(self):
        layer = nn.Conv2d(16, 24, 3, padding=1, dtype=torch.float16)
        unpack = lambda p: p.permute(4, 3, 5, 0, 1, 2).flatten(1, 2).squeeze(2)
        with torch.no_grad():
            with causal_vae_accelerated(layer) as h:
                p1 = h.packed_ck8(layer.weight)
                # Raw .data.copy_() does not bump _version; explicit invalidate refreshes pack.
                new_w = torch.full_like(layer.weight, 0.25)
                layer.weight.data.copy_(new_w)
                h.invalidate_weights(layer.weight)
                p2 = h.packed_ck8(layer.weight)
                self.assertIsNot(p1, p2)
                self.assertTrue(torch.equal(unpack(p2), new_w))
                self.assertTrue(len(h._weights) > 0)

                # model.to(...) and load_state_dict(...) auto-invalidate caches.
                layer.to(dtype=torch.float16)
                self.assertEqual(len(h._weights), 0)
                _ = h.packed_ck8(layer.weight)
                self.assertTrue(len(h._weights) > 0)
                layer.load_state_dict({"weight": torch.zeros_like(layer.weight),
                                       "bias": torch.zeros_like(layer.bias)})
                self.assertEqual(len(h._weights), 0)

            # cache_weights=False always reflects raw .data.copy_() immediately.
            with causal_vae_accelerated(layer, cache_weights=False) as h_nocache:
                layer.weight.data.copy_(torch.ones_like(layer.weight))
                a = h_nocache.packed_ck8(layer.weight)
                layer.weight.data.copy_(torch.full_like(layer.weight, 2.0))
                b = h_nocache.packed_ck8(layer.weight)
                self.assertEqual(len(h_nocache._weights), 0)
                self.assertTrue(torch.equal(unpack(a), torch.ones_like(layer.weight)))
                self.assertTrue(torch.equal(unpack(b), torch.full_like(layer.weight, 2.0)))

    def test_unit_temporal_conv2d_coexists_with_functional_scope(self):
        orig_conv3d = F.conv3d
        conv.enable_unit_temporal_conv2d()
        try:
            with causal_vae_accelerated():
                # Disabling unit_temporal while nested under causal_vae_accelerated
                # must NOT clobber causal_vae_accelerated's F.conv3d wrapper.
                wrapper_during_scope = F.conv3d
                conv.disable_unit_temporal_conv2d()
                self.assertIs(F.conv3d, wrapper_during_scope)
                x = torch.randn((1, 4, 1, 3, 3), dtype=torch.float32)
                w = torch.randn((4, 4, 1, 1, 1), dtype=torch.float32)
                y = F.conv3d(x, w)
                self.assertTrue(torch.allclose(y, orig_conv3d(x, w)))
        finally:
            conv.disable_unit_temporal_conv2d()
        self.assertIs(F.conv3d, orig_conv3d)

    def test_supported_wan21_direct_contract_and_guards(self):
        model = _build_synthetic_wan21_vae()
        z = torch.randn((1, 8, 3, 8, 8), dtype=torch.float16)
        with torch.no_grad(), \
             mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True):
            with mock.patch("torch_rdna2.runtime.is_rdna2_device", return_value=True):
                self.assertTrue(supported_wan21(model, z, 40))
                self.assertFalse(supported_wan21(model, z, 0))
                self.assertFalse(supported_wan21(model, z[:, :, :1], 40))
                # Forward hook on any decoder submodule declines tiling.
                hook = model.decoder.head[0].register_forward_hook(lambda *a: None)
                try:
                    self.assertFalse(supported_wan21(model, z, 40))
                finally:
                    hook.remove()
            with mock.patch("torch_rdna2.runtime.is_rdna2_device", return_value=False):
                self.assertFalse(supported_wan21(model, z, 40))

    def test_bn96_output_channels_96_and_192_gpu_oracle(self):
        if not torch.cuda.is_available() or not torch_rdna2.is_rdna2_device(0):
            raise RuntimeError("Live RDNA2 GPU required for BN96 kernel oracle")
        torch.manual_seed(20261130)
        with torch.no_grad():
            for ci, co in ((96, 96), (192, 96), (192, 192)):
                with self.subTest(ci=ci, co=co):
                    x = (torch.randn((1, ci, 3, 9, 11), dtype=torch.float32) * 0.15).half().cuda()
                    x = x.contiguous(memory_format=torch.channels_last_3d)
                    w = (torch.randn((co, ci, 3, 3, 3), dtype=torch.float32) * 0.15).half().cuda()
                    b = (torch.randn((co,), dtype=torch.float32) * 0.15).half().cuda()
                    r = (torch.randn((1, co, 3, 9, 11), dtype=torch.float32) * 0.15).half().cuda()
                    r = r.contiguous(memory_format=torch.channels_last_3d)
                    ref = F.conv3d(x.float().cpu(), w.float().cpu(), b.float().cpu(),
                                   padding=(1, 1, 1)) + r.float().cpu()
                    # Exercise both plain CL3 and CK8 packed paths at C_out=96/192 (BN96).
                    y_plain = torch_rdna2.fp16_conv3d(x, w, b, r, padding=(1, 1, 1))
                    h = CausalVAEHandle()
                    y_ck8 = conv._direct_conv3d(
                        x, w, b, r, None, (1, 1, 1), (1, 1, 1), 0,
                        packed_weight=h.packed_ck8(w),
                    )
                    for got in (y_plain, y_ck8):
                        diff = got.float().cpu().double() - ref.double()
                        nrmse = float(torch.linalg.vector_norm(diff) /
                                      torch.linalg.vector_norm(ref.double()).clamp_min(1e-12))
                        self.assertLess(nrmse, 4e-4, f"BN96 C_out={co} NRMSE {nrmse}")


if __name__ == "__main__":
    unittest.main()
