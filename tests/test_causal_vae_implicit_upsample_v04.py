# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""CPU dispatch/guard tests for implicit nearest2x convolution (no GPU execution)."""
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
from torch_rdna2 import conv
from torch_rdna2._causal_vae import CausalVAEHandle, _frames_to_2d, _frames_from_2d

class Resample(nn.Module):
    __module__ = "comfy.ldm.wan.vae2_2"

    def __init__(self):
        super().__init__()
        self.mode, self.dim = "upsample2d", 16
        self.resample = nn.Sequential(
            nn.Upsample(scale_factor=(2., 2.), mode="nearest-exact"),
            nn.Conv2d(16, 32, 3, padding=1, dtype=torch.float16))

class TestCausalVAEImplicitUpsampleV04(unittest.TestCase):
    def make_handle(self, packed=True):
        with mock.patch.dict(os.environ, {"TORCH_RDNA2_VAE_IMPLICIT_UPSAMPLE": "1",
                                          "TORCH_RDNA2_VAE_PACKED_WEIGHT": str(int(packed))}):
            return CausalVAEHandle()

    def test_physical_input_view_and_private_schema_for_both_weight_layouts(self):
        x = torch.randn((2, 16, 3, 3, 5), dtype=torch.float16).contiguous(
            memory_format=torch.channels_last_3d)
        for packed in (False, True):
            with self.subTest(packed=packed):
                module, handle = Resample().eval(), self.make_handle(packed)
                native_result = torch.arange(6*32*6*10).remainder(97).reshape(6, 32, 1, 6, 10).half()
                native_result = native_result.contiguous(memory_format=torch.channels_last_3d)
                native = mock.Mock(return_value=native_result)
                with torch.no_grad(), \
                     mock.patch("torch_rdna2._causal_vae._module_supported", return_value=True), \
                     mock.patch.object(conv, "_conv_fp16_tensor"), \
                     mock.patch.object(conv, "is_rdna2_device", return_value=True), \
                     mock.patch.object(conv, "load_extension"), \
                     mock.patch.object(torch.ops.torch_rdna2, "fp16_conv3d", native, create=True), \
                     mock.patch("torch.nn.functional.interpolate",
                                side_effect=AssertionError("upsample materialized")):
                    result = handle._resample(module, None, x)
                args = native.call_args.args
                self.assertEqual(len(args), 10)
                self.assertIs(args[9], True)
                self.assertEqual(tuple(args[0].shape), (6, 16, 1, 3, 5))
                self.assertEqual(args[0].data_ptr(), x.data_ptr())
                self.assertEqual(args[6], [0, 1, 1])
                if packed:
                    self.assertIsNotNone(args[8])
                    self.assertEqual(args[1].data_ptr(), module.resample[1].weight.data_ptr())
                    self.assertTrue(all(key[1] == "ck8" for key in handle._weights))
                else:
                    self.assertIsNone(args[8])
                    self.assertEqual(args[1].stride(1), 1)
                self.assertTrue(torch.equal(result, _frames_from_2d(native_result.squeeze(2), 2, 3)))
                self.assertTrue(result.is_contiguous(memory_format=torch.channels_last_3d))
                self.assertEqual(handle.stats["implicit_upsample_calls"], 1)
                self.assertEqual(handle.stats["conv2d_calls"], 1)
                self.assertEqual(handle.stats["implicit_upsample_bytes_avoided"], x.numel()*8)


        # Mapped private fusion carries the original Up-block input directly
        # into the last implicit Resample conv, then omits the separate add.
        from test_causal_vae_dupup_v04 import DupUp3D
        class Project(nn.Module):
            def forward(self, value, feat_cache=None, feat_idx=None):
                return value[:, :16]
        up_type = type("Up_ResidualBlock", (nn.Module,), {"__module__": "comfy.ldm.wan.vae2_2"})
        for mode, source_c, factor_t in ((2, 32, 2), (3, 64, 2), (4, 64, 1)):
            with self.subTest(residual_mode=mode):
                up, handle = up_type(), self.make_handle(True)
                up.upsamples = nn.Sequential(Project(), Resample())
                up.avg_shortcut = DupUp3D(source_c, 32, factor_t)
                handle.fused_residual = True
                source = torch.randn((1, source_c, 1, 3, 5), dtype=torch.float16).contiguous(
                    memory_format=torch.channels_last_3d)
                native_result = torch.ones((1, 32, 1, 6, 10), dtype=torch.float16).contiguous(
                    memory_format=torch.channels_last_3d)
                native = mock.Mock(return_value=native_result)
                with torch.no_grad(), \
                     mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock,
                                       return_value=True), \
                     mock.patch.object(conv, "_conv_fp16_tensor"), \
                     mock.patch.object(conv, "is_rdna2_device", return_value=True), \
                     mock.patch.object(conv, "load_extension"), \
                     mock.patch.object(torch.ops.torch_rdna2, "fp16_conv3d", native, create=True), \
                     mock.patch("torch_rdna2._causal_vae._dupup_t1_add_",
                                side_effect=AssertionError("separate shortcut add survived")):
                    result = handle._up_residual(up, None, source, first_chunk=True)
                args = native.call_args.args
                self.assertEqual(len(args), 11)
                self.assertEqual(args[10], mode)
                self.assertIs(args[9], True)
                self.assertEqual(args[3].data_ptr(), source.data_ptr())
                self.assertTrue(torch.equal(result, native_result))
                self.assertEqual(handle.stats["fused_residual_dupup_calls"], 1)
                self.assertEqual(handle.stats["dupup_t1_calls"], 1)

    def test_local_and_global_module_hooks_keep_original_upsample_and_conv_calls(self):
        module, handle = Resample().eval(), self.make_handle()
        x = torch.randn((1, 16, 1, 3, 5), dtype=torch.float16).contiguous(
            memory_format=torch.channels_last_3d)
        with torch.no_grad():
            expected = _frames_from_2d(module.resample(_frames_to_2d(x)), 1, 1)
            for hooked in (module.resample, module.resample[0], module.resample[1], None):
                seen = []
                if hooked is None:
                    registration = torch.nn.modules.module.register_module_forward_hook(
                        lambda *args: seen.append(True))
                else:
                    registration = hooked.register_forward_hook(lambda *args: seen.append(True))
                try:
                    with mock.patch("torch_rdna2._causal_vae._module_supported", return_value=True), \
                         mock.patch.object(conv, "_direct_conv3d",
                                           side_effect=AssertionError("hook was bypassed")):
                        actual = handle._resample(module, None, x)
                    self.assertTrue(torch.equal(actual, expected))
                    self.assertTrue(seen)
                    self.assertEqual(handle.stats["implicit_upsample_calls"], 0)
                finally:
                    registration.remove()

    def test_exact_structure_and_opt_in_guards(self):
        module, handle = Resample().eval(), self.make_handle()
        image = torch.zeros((1, 16, 3, 5), dtype=torch.float16)
        # Real CPU tensors must keep the original PyTorch path.
        self.assertIsNone(handle._implicit_upsample_conv(module, image))
        with mock.patch("torch_rdna2._causal_vae._module_supported", return_value=True), \
             mock.patch.object(conv, "_direct_conv3d",
                               side_effect=AssertionError("unsupported structure dispatched")):
            handle.implicit_upsample = False
            self.assertIsNone(handle._implicit_upsample_conv(module, image))
            handle.implicit_upsample = True
            up, weight = module.resample
            for obj, attr, changed in ((up, "mode", "bilinear"), (up, "scale_factor", (3., 3.)),
                                       (weight, "kernel_size", (1, 1)), (weight, "stride", (2, 2)),
                                       (weight, "padding", (0, 0)), (weight, "dilation", (2, 2))):
                previous = getattr(obj, attr)
                setattr(obj, attr, changed)
                self.assertIsNone(handle._implicit_upsample_conv(module, image))
                setattr(obj, attr, previous)

if __name__ == "__main__":
    unittest.main()
