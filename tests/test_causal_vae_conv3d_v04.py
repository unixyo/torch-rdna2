#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Independent FP32 convolution oracles and v0.4 scoped VAE contracts.

Run under the project GPU guard. These tests deliberately do not skip on a
missing GPU: the release acceptance gate requires every test to execute.
"""
from __future__ import annotations

import gc
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import torch
import torch.nn.functional as F
import torch_rdna2
from torch_rdna2 import conv

CL3 = torch.channels_last_3d
CL2 = torch.channels_last


def sample(shape, memory_format=None):
    x = (torch.randn(shape, dtype=torch.float32) * 0.2).half().cuda()
    return x.contiguous(memory_format=memory_format) if memory_format else x


def reference3(x, w, bias=None, residual=None, stride=(1, 1, 1), padding=(0, 0, 0)):
    y = F.conv3d(x.detach().float().cpu(), w.detach().float().cpu(),
                 None if bias is None else bias.detach().float().cpu(), stride, padding)
    if residual is not None:
        y = y + residual.detach().float().cpu()
    return y


class TestCausalVAEConvV04(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or not torch_rdna2.is_rdna2_device(0):
            raise RuntimeError("v0.4 acceptance requires the live RDNA2 ROCm GPU")

    def setUp(self):
        torch.manual_seed(20261130)
        torch_rdna2.disable()

    def assert_fp16(self, got, ref):
        actual = got.float().cpu()
        self.assertEqual(actual.shape, ref.shape)
        self.assertTrue(torch.isfinite(actual).all().item())
        diff = actual.double() - ref.double()
        nrmse = float(torch.linalg.vector_norm(diff) /
                      torch.linalg.vector_norm(ref.double()).clamp_min(1e-12))
        max_abs = float(diff.abs().max())
        self.assertLess(nrmse, 4e-4, f"FP16 NRMSE {nrmse}")
        self.assertLessEqual(max_abs, 8e-4 * max(float(ref.abs().max()), 0.1) + 1e-5)
        self.assertEqual(got.dtype, torch.float16)
        self.assertTrue(got.is_contiguous(memory_format=CL3 if got.ndim == 5 else CL2))

    def test_conv3d_plain_and_symmetric_padding(self):
        for kernel, padding in [((1, 1, 1), (0, 0, 0)),
                                ((3, 3, 3), (1, 1, 1)),
                                ((3, 1, 1), (0, 0, 0))]:
            with self.subTest(kernel=kernel):
                x = sample((2, 16, 5, 7, 9), CL3)
                w = sample((24, 16, *kernel), CL3)
                y = torch_rdna2.fp16_conv3d(x, w, padding=padding)
                self.assert_fp16(y, reference3(x, w, padding=padding))

    def test_conv3d_temporal_and_spatial_strides(self):
        for stride in ((2, 1, 1), (1, 2, 2), (2, 2, 2)):
            with self.subTest(stride=stride):
                x = sample((2, 8, 7, 11, 13), CL3)
                w = sample((13, 8, 3, 3, 3), CL3)
                b = sample((13,))
                y = torch_rdna2.fp16_conv3d(x, w, b, stride=stride, padding=(1, 1, 1))
                self.assert_fp16(y, reference3(x, w, b, stride=stride, padding=(1, 1, 1)))

    def test_rgb_and_odd_channel_tails(self):
        for ci, co in ((1, 1), (1, 7), (7, 1), (3, 3), (3, 17), (7, 3), (19, 13)):
            with self.subTest(ci=ci, co=co):
                x = sample((1, ci, 3, 6, 8), CL3)
                w = sample((co, ci, 3, 3, 3), CL3)
                y = torch_rdna2.fp16_conv3d(x, w, padding=(1, 1, 1))
                self.assert_fp16(y, reference3(x, w, padding=(1, 1, 1)))

    def test_bias_residual_fused_fp32_epilogue(self):
        x = sample((1, 16, 3, 7, 9), CL3)
        w = sample((24, 16, 3, 3, 3), CL3)
        for use_bias, use_residual in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(bias=use_bias, residual=use_residual):
                b = sample((24,)) if use_bias else None
                r = sample((1, 24, 3, 7, 9), CL3) if use_residual else None
                # Bias and residual are added before the single FP16 rounding.
                y = torch_rdna2.fp16_conv3d(x, w, b, r, padding=(1, 1, 1))
                self.assert_fp16(y, reference3(x, w, b, r, padding=(1, 1, 1)))

    def test_conv2d_nhwc_dropin_and_stride(self):
        for ci, co, stride in ((16, 24, (1, 1)), (3, 7, (2, 2)), (17, 3, (1, 2))):
            with self.subTest(ci=ci, co=co, stride=stride):
                x = sample((2, ci, 11, 13), CL2)
                w = sample((co, ci, 3, 3), CL2)
                b = sample((co,))
                ref = F.conv2d(x.float().cpu(), w.float().cpu(), b.float().cpu(), stride, (1, 1))
                r = sample(tuple(ref.shape), CL2)
                y = torch_rdna2.fp16_conv2d(x, w, b, r, stride, (1, 1))
                self.assert_fp16(y, ref + r.float().cpu())

    def test_causal_dual_pointer_cache_lengths(self):
        for ct in (0, 1, 2):
            with self.subTest(cache_frames=ct):
                x = sample((2, 16, 4, 7, 9), CL3)
                w = sample((24, 16, 3, 3, 3), CL3)
                b = sample((24,))
                cache = sample((2, 16, ct, 7, 9), CL3) if ct else None
                prefix = torch.zeros((2, 16, 2 - ct, 7, 9), dtype=torch.float32)
                pieces = [prefix]
                if cache is not None:
                    pieces.append(cache.float().cpu())
                pieces.append(x.float().cpu())
                joined = torch.cat(pieces, dim=2)
                ref = F.conv3d(joined, w.float().cpu(), b.float().cpu(), padding=(0, 1, 1))
                y = conv.causal_conv3d(x, w, b, cache_x=cache,
                                      padding=(0, 1, 1), causal_padding=2)
                self.assert_fp16(y, ref)

    def test_causal_single_frame_matches_last_filter_slice(self):
        x = sample((1, 16, 1, 9, 11), CL3)
        w = sample((32, 16, 3, 3, 3), CL3)
        b = sample((32,))
        y = conv.causal_conv3d(x, w, b, padding=(0, 1, 1), causal_padding=2)
        ref = F.conv2d(x.squeeze(2).float().cpu(), w[:, :, -1].float().cpu(),
                       b.float().cpu(), padding=1).unsqueeze(2)
        self.assert_fp16(y, ref)

    def test_causal_temporal_stride_and_residual(self):
        x = sample((1, 8, 5, 9, 11), CL3)
        cache = sample((1, 8, 1, 9, 11), CL3)
        w = sample((13, 8, 3, 3, 3), CL3)
        joined = torch.cat([torch.zeros((1, 8, 1, 9, 11)), cache.float().cpu(), x.float().cpu()], 2)
        ref = F.conv3d(joined, w.float().cpu(), stride=(2, 2, 2), padding=(0, 1, 1))
        r = sample(tuple(ref.shape), CL3)
        y = conv.causal_conv3d(x, w, residual=r, cache_x=cache,
                              stride=(2, 2, 2), padding=(0, 1, 1), causal_padding=2)
        self.assert_fp16(y, ref + r.float().cpu())

    def test_causal_ring_uses_no_cat_or_pad_and_preserves_sources(self):
        x_storage = sample((2, 16, 5, 7, 9), CL3)
        x = x_storage[:, :, 1:3]
        cache_storage = sample((2, 16, 4, 7, 9), CL3)
        cache = cache_storage[:, :, -2:]
        self.assertFalse(x.is_contiguous(memory_format=CL3))
        self.assertFalse(cache.is_contiguous(memory_format=CL3))
        w = sample((24, 16, 3, 3, 3), CL3)
        x_before, cache_before, w_before = x.clone(), cache.clone(), w.clone()
        ref = F.conv3d(torch.cat([cache.float().cpu(), x.float().cpu()], 2),
                       w.float().cpu(), padding=(0, 1, 1))
        with mock.patch.object(torch, "cat", side_effect=AssertionError("temporal materialization forbidden")), \
             mock.patch.object(F, "pad", side_effect=AssertionError("padding materialization forbidden")):
            y = conv.causal_conv3d(x, w, cache_x=cache, padding=(0, 1, 1))
        self.assert_fp16(y, ref)
        self.assertTrue(torch.equal(x, x_before))
        self.assertTrue(torch.equal(cache, cache_before))
        self.assertTrue(torch.equal(w, w_before))

    def test_deterministic_and_nondefault_stream(self):
        x = sample((1, 16, 3, 7, 9), CL3)
        w = sample((24, 16, 3, 3, 3), CL3)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            y1 = torch_rdna2.fp16_conv3d(x, w, padding=(1, 1, 1))
            y2 = torch_rdna2.fp16_conv3d(x, w, padding=(1, 1, 1))
        torch.cuda.current_stream().wait_stream(stream)
        self.assertTrue(torch.equal(y1, y2))
        self.assert_fp16(y1, reference3(x, w, padding=(1, 1, 1)))

    def test_warmed_conv_allocates_output_only(self):
        x = sample((1, 32, 3, 9, 11), CL3)
        w = sample((64, 32, 3, 3, 3), CL3)
        warm = torch_rdna2.fp16_conv3d(x, w, padding=(1, 1, 1))
        del warm
        gc.collect()
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        y = torch_rdna2.fp16_conv3d(x, w, padding=(1, 1, 1))
        torch.cuda.synchronize()
        peak_increment = torch.cuda.max_memory_allocated() - before
        rounded_output = ((y.numel() * y.element_size() + 511) // 512) * 512
        self.assertLessEqual(peak_increment, rounded_output,
                             f"conv allocated {peak_increment} bytes for {rounded_output}-byte output")

    def test_ck8_packed_weight_oracle_views_guards_and_output_only_allocation(self):
        conv.load_extension()
        native = torch.ops.torch_rdna2.fp16_conv3d

        def pack_ck8(weight):
            co, ci, kt, kh, kw = weight.shape
            # Independent index permutation: [CO, CI8, lane8, KT, KH, KW]
            # becomes [KT, KH, KW, CI8, CO, lane8].
            return weight.reshape(co, ci // 8, 8, kt, kh, kw).permute(
                3, 4, 5, 1, 0, 2).contiguous()

        cases = ((144, 288, 1, 1, False, 5, 7),
                 (144, 288, 3, 1, False, 5, 7),
                 (144, 288, 3, 2, True, 5, 7),
                 (8, 3, 1, 2, False, 5, 7),
                 (24, 19, 3, 2, True, 5, 7),
                 (64, 400, 3, 2, True, 5, 7),
                 (32, 576, 1, 2, False, 9, 11),
                 (576, 576, 1, 1, False, 7, 9),
                 (384, 512, 3, 2, True, 5, 7))
        for ci, co, kt, frames, with_cache, height, width in cases:
            with self.subTest(ci=ci, co=co, kt=kt, frames=frames, cache=with_cache, h=height, w=width):
                storage = sample((2, ci, frames + 3, height, width), CL3)
                x = storage[:, :, 1:1 + frames]
                self.assertEqual(x.stride(1), 1)
                self.assertFalse(x.is_contiguous(memory_format=CL3))
                cache_storage = sample((2, ci, 5, height, width), CL3) if with_cache else None
                cache = cache_storage[:, :, -2:] if with_cache else None
                if cache is not None:
                    self.assertFalse(cache.is_contiguous(memory_format=CL3))
                # The raw packed path must accept ordinary NCDHW metadata.
                weight = sample((co, ci, kt, 3, 3))
                self.assertTrue(weight.is_contiguous())
                self.assertNotEqual(weight.stride(1), 1)
                packed = pack_ck8(weight)
                self.assertEqual(tuple(packed.shape), (kt, 3, 3, ci // 8, co, 8))
                self.assertEqual(packed.data_ptr() % 16, 0)
                bias = sample((co,))
                pad_zero_t = kt - 1 if cache is None else 0
                if kt == 3 and frames == 1 and cache is None:
                    reference = F.conv2d(x[:, :, 0].float().cpu(),
                        weight[:, :, -1].float().cpu(), bias.float().cpu(), padding=1).unsqueeze(2)
                else:
                    pieces = [torch.zeros((2, ci, pad_zero_t, height, width))]
                    if cache is not None:
                        pieces.append(cache.float().cpu())
                    pieces.append(x.float().cpu())
                    reference = F.conv3d(torch.cat(pieces, 2), weight.float().cpu(),
                                         bias.float().cpu(), padding=(0, 1, 1))
                residual = sample(tuple(reference.shape), CL3)
                reference += residual.float().cpu()
                with mock.patch.object(torch, "cat", side_effect=AssertionError("packed native materialized cache")), \
                     mock.patch.object(F, "pad", side_effect=AssertionError("packed native materialized padding")):
                    y = native(x, weight, bias, residual, cache,
                               [1, 1, 1], [0, 1, 1], pad_zero_t, packed)
                self.assert_fp16(y, reference)
                del y

        # All preparation, including the persistent weight pack, precedes this
        # measurement. A warmed packed dispatch may allocate only its output.
        gc.collect()
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        y = native(x, weight, bias, residual, cache,
                   [1, 1, 1], [0, 1, 1], pad_zero_t, packed)
        torch.cuda.synchronize()
        rounded_output = ((y.numel() * y.element_size() + 511) // 512) * 512
        self.assertLessEqual(torch.cuda.max_memory_allocated() - before, rounded_output)
        self.assert_fp16(y, reference)
        del y

        raw = torch.empty(packed.numel() + 1, dtype=torch.float16, device=x.device)
        unaligned = raw[1:].view(packed.shape)
        self.assertTrue(unaligned.is_contiguous())
        self.assertNotEqual(unaligned.data_ptr() % 16, 0)
        bad_shape = packed.transpose(3, 4).contiguous()
        for label, invalid in (("unaligned", unaligned), ("wrong_shape", bad_shape),
                               ("wrong_dtype", packed.float()),
                               ("noncontiguous", packed.transpose(0, 1))):
            with self.subTest(invalid=label), self.assertRaises(RuntimeError):
                native(x, weight, bias, residual, cache,
                       [1, 1, 1], [0, 1, 1], pad_zero_t, invalid)

    def test_virtual_nearest2x_conv_oracle_packed_padding_stride_and_allocation(self):
        for use_packed in (False, True):
            for ci, co, height, width, spatial_stride, spatial_padding in (
                    (144, 144, 3, 5, (1, 1), (1, 1)),
                    (144, 576, 5, 3, (2, 1), (0, 2)),
                    (144, 144, 3, 5, (2, 2), (1, 0)),
                    (32, 576, 9, 11, (1, 1), (1, 1))):
                with self.subTest(packed=use_packed, ci=ci, co=co, h=height, w=width,
                                  stride=spatial_stride, padding=spatial_padding):
                    x = sample((2, ci, 1, height, width), CL3)
                    weight = sample((co, ci, 1, 3, 3), None if use_packed else CL3)
                    packed = (weight.reshape(co, ci // 8, 8, 1, 3, 3).permute(
                        3, 4, 5, 1, 0, 2).contiguous()) if use_packed else None
                    bias = sample((co,))
                    expanded = F.interpolate(x[:, :, 0].float().cpu(),
                                             scale_factor=2, mode="nearest")
                    reference = F.conv2d(expanded, weight[:, :, 0].float().cpu(),
                                         bias.float().cpu(), spatial_stride, spatial_padding).unsqueeze(2)
                    residual = sample(tuple(reference.shape), CL3)
                    reference += residual.float().cpu()
                    stride = (1, *spatial_stride)
                    padding = (0, *spatial_padding)

                    def call():
                        return conv._direct_conv3d(x, weight, bias, residual, None,
                            stride, padding, 0, packed_weight=packed, upsample2x=True)

                    # The nearest-neighbor image exists only in the independent
                    # CPU oracle. The native path must not materialize one.
                    with mock.patch.object(F, "interpolate",
                                           side_effect=AssertionError("virtual upsample materialized input")):
                        warm = call()
                        self.assert_fp16(warm, reference)
                        del warm
                        gc.collect()
                        torch.cuda.synchronize()
                        before = torch.cuda.memory_allocated()
                        torch.cuda.reset_peak_memory_stats()
                        y = call()
                        torch.cuda.synchronize()
                        increment = torch.cuda.max_memory_allocated() - before
                    rounded_output = ((y.numel() * y.element_size() + 511) // 512) * 512
                    self.assertLessEqual(increment, rounded_output,
                        f"virtual nearest+conv allocated {increment} bytes for {rounded_output}-byte output")
                    self.assert_fp16(y, reference)
                    del y

        invalid_input = sample((2, ci, 2, height, width), CL3)
        invalid_filter = sample((co, ci, 3, 3, 3), CL3)
        for label, call in (
                ("input_time", lambda: conv._direct_conv3d(invalid_input, weight, bias, None,
                    None, stride, padding, 0, packed_weight=packed, upsample2x=True)),
                ("filter_time", lambda: conv._direct_conv3d(x, invalid_filter, bias, None,
                    None, stride, padding, 0, upsample2x=True)),
                ("cache", lambda: conv._direct_conv3d(x, weight, bias, None,
                    x, stride, padding, 0, packed_weight=packed, upsample2x=True)),
                ("zero_prefix", lambda: conv._direct_conv3d(x, weight, bias, None,
                    None, stride, padding, 1, packed_weight=packed, upsample2x=True)),
                ("time_padding", lambda: conv._direct_conv3d(x, weight, bias, None,
                    None, stride, (1, *spatial_padding), 0, packed_weight=packed, upsample2x=True)),
                ("time_stride", lambda: conv._direct_conv3d(x, weight, bias, None,
                    None, (2, *spatial_stride), padding, 0, packed_weight=packed, upsample2x=True))):
            with self.subTest(invalid=label), self.assertRaises((ValueError, RuntimeError)):
                call()

    def test_staged_half_residual_modes_bitwise_mapping_and_output_only_allocation(self):
        conv.load_extension()
        native = torch.ops.torch_rdna2.fp16_conv3d

        def pack_ck8(weight):
            co, ci, kt, kh, kw = weight.shape
            return weight.reshape(co, ci // 8, 8, kt, kh, kw).permute(
                3, 4, 5, 1, 0, 2).contiguous()

        def assert_bits(actual, expected):
            self.assertEqual(actual.dtype, torch.float16)
            self.assertEqual(actual.shape, expected.shape)
            self.assertTrue(actual.is_contiguous(memory_format=CL3))
            actual_bits = actual.detach().cpu().contiguous().view(torch.int16)
            expected_bits = expected.detach().cpu().contiguous().view(torch.int16)
            self.assertTrue(torch.equal(actual_bits, expected_bits),
                            "staged residual changed FP16 output bits")

        def legacy_dupup(source, co, mode):
            # Independent upstream oracle: materialize repeated channels, then
            # perform the original permutation and first_chunk temporal crop.
            source = source.detach().cpu()
            n, ci, frames, height, width = source.shape
            factor_t = 1 if mode == 4 else 2
            repeated = source.repeat_interleave(co * factor_t * 4 // ci, dim=1)
            mapped = repeated.reshape(n, co, factor_t, 2, 2, frames, height, width)
            mapped = mapped.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
            return mapped.reshape(n, co, frames * factor_t, height * 2, width * 2)[
                :, :, factor_t - 1:]

        cases = ((1, 8, 3, False), (1, 24, 19, False), (1, 32, 576, False),
                 (2, 144, 144, False), (2, 144, 144, True),
                 (3, 32, 576, False), (3, 32, 576, True),
                 (4, 144, 144, False), (4, 144, 144, True))
        for use_packed in (False, True):
            for mode, ci, co, virtual_up in cases:
                with self.subTest(packed=use_packed, mode=mode, ci=ci, co=co,
                                  virtual_up=virtual_up):
                    if mode == 1:
                        # N>1 temporal views retain nontrivial batch strides.
                        storage = sample((2, ci, 5, 5, 7), CL3)
                        x, cache = storage[:, :, 1:3], storage[:, :, 4:]
                        kt, pad_zero_t = 3, 1
                        residual = sample((2, co, 2, 5, 7), CL3)
                        mapped = residual.cpu()
                    else:
                        height, width = (3, 5) if virtual_up else (6, 10)
                        x = sample((2, ci, 1, height, width), CL3)
                        cache, kt, pad_zero_t = None, 1, 0
                        residual = sample((2, co if mode == 2 else 2 * co, 1, 3, 5), CL3)
                        mapped = legacy_dupup(residual, co, mode)
                    weight = sample((co, ci, kt, 3, 3), None if use_packed else CL3)
                    packed = pack_ck8(weight) if use_packed else None
                    bias = sample((co,))

                    def call(residual_arg=residual, residual_mode=mode):
                        return conv._direct_conv3d(
                            x, weight, bias, residual_arg, cache,
                            (1, 1, 1), (0, 1, 1), pad_zero_t,
                            packed_weight=packed, upsample2x=virtual_up,
                            residual_mode=residual_mode)

                    # Convolution has already rounded to Half in the unfused
                    # route. The following is an explicit Half tensor addition.
                    baseline = call(None, 0)
                    expected = baseline.detach().cpu() + mapped
                    del baseline
                    warm = call()
                    assert_bits(warm, expected)
                    del warm

                    # Measure each epilogue mode and both weight layouts after
                    # all packs, residual sources and oracle work are complete.
                    if co != 3 and (mode == 1 or virtual_up):
                        gc.collect()
                        torch.cuda.synchronize()
                        before = torch.cuda.memory_allocated()
                        torch.cuda.reset_peak_memory_stats()
                        result = call()
                        torch.cuda.synchronize()
                        increment = torch.cuda.max_memory_allocated() - before
                        rounded = ((result.numel() * result.element_size() + 511) // 512) * 512
                        self.assertLessEqual(increment, rounded,
                            f"staged residual allocated {increment} bytes for {rounded}-byte output")
                        assert_bits(result, expected)
                        del result

            # A deterministic rounding witness distinguishes the public fused
            # FP32 epilogue from the private staged Half epilogue. It also
            # detects accidentally rounding the accumulator before adding bias.
            for co in (3, 19):
                x = torch.zeros((1, 8, 1, 1, 1), device="cuda", dtype=torch.float16)
                x = x.contiguous(memory_format=CL3)
                x[:, 0], x[:, 1] = 1., 0.5
                weight = torch.zeros((co, 8, 1, 1, 1), device="cuda", dtype=torch.float16)
                weight[:, 0], weight[:, 1] = 1., 2.0**-11
                weight = weight if use_packed else weight.contiguous(memory_format=CL3)
                packed = pack_ck8(weight) if use_packed else None
                bias = torch.full((co,), 2.0**-13, device="cuda", dtype=torch.float16)
                residual = torch.full((1, co, 1, 1, 1), 2.0**-11,
                                      device="cuda", dtype=torch.float16).contiguous(memory_format=CL3)
                fused = conv._direct_conv3d(x, weight, bias, residual, None,
                    (1, 1, 1), (0, 0, 0), 0, packed_weight=packed, residual_mode=0)
                staged = conv._direct_conv3d(x, weight, bias, residual, None,
                    (1, 1, 1), (0, 0, 0), 0, packed_weight=packed, residual_mode=1)
                assert_bits(fused, torch.full_like(fused, 1.0 + 2.0**-10, device="cpu"))
                assert_bits(staged, torch.ones_like(staged, device="cpu"))

        # Invoke the raw native schema so Python conversions cannot hide an
        # invalid geometry, dtype or non-packed residual from validation.
        x = sample((1, 8, 1, 4, 6), CL3)
        weight = sample((24, 8, 1, 1, 1), CL3)
        dense = sample((1, 24, 1, 4, 6), CL3)
        mapped = sample((1, 24, 1, 2, 3), CL3)
        strided = sample((1, 24, 1, 2, 6), CL3)[:, :, :, :, ::2]
        invalid = (
            ("negative_mode", x, dense, None, -1),
            ("unknown_mode", x, dense, None, 5),
            ("missing_dense", x, None, None, 1),
            ("missing_mapped", x, None, None, 2),
            ("dense_shape", x, mapped, None, 1),
            ("mapped_shape", x, dense, None, 2),
            ("mapped_channels", x, sample((1, 23, 1, 2, 3), CL3), None, 2),
            ("odd_channel_mode", x, mapped, None, 3),
            ("row_channel_mode", x, mapped, None, 4),
            ("mapped_time", x, sample((1, 24, 2, 2, 3), CL3), None, 2),
            ("mapped_batch", x, sample((2, 24, 1, 2, 3), CL3), None, 2),
            ("mapped_nonpacked", x, strided, None, 2),
            ("mapped_dtype", x, mapped.float(), None, 2),
            ("odd_output_height", sample((1, 8, 1, 5, 6), CL3), mapped, None, 2),
            ("odd_output_width", sample((1, 8, 1, 4, 5), CL3), mapped, None, 2),
            ("mapped_temporal_input", sample((1, 8, 2, 4, 6), CL3), mapped, None, 2),
            ("mapped_cache", x, mapped, x, 2),
        )
        for label, input_arg, residual_arg, cache_arg, mode in invalid:
            with self.subTest(invalid=label), self.assertRaises(RuntimeError):
                native(input_arg, weight, None, residual_arg, cache_arg,
                       [1, 1, 1], [0, 0, 0], 0, None, False, mode)

    def test_invalid_contracts_fail_closed(self):
        x = sample((1, 8, 3, 5, 7), CL3)
        w = sample((8, 8, 3, 3, 3), CL3)
        cases = [
            lambda: torch_rdna2.fp16_conv3d(x.cpu(), w.cpu()),
            lambda: torch_rdna2.fp16_conv3d(x.float(), w.float()),
            lambda: torch_rdna2.fp16_conv3d(x, w, stride=(0, 1, 1)),
            lambda: torch_rdna2.fp16_conv3d(x, w, padding=(-1, 0, 0)),
            lambda: torch_rdna2.fp16_conv3d(x, w, residual=sample((1, 7, 1, 3, 5), CL3)),
            lambda: conv.causal_conv3d(x, w, cache_x=sample((1, 9, 2, 5, 7), CL3)),
        ]
        for index, call in enumerate(cases):
            with self.subTest(case=index), self.assertRaises((ValueError, RuntimeError, TypeError)):
                call()

    def test_model_scope_restores_methods_even_on_exception(self):
        model = torch.nn.Module()
        model.conv3 = torch.nn.Conv3d(8, 16, 3, padding=1).cuda().half().eval()
        model.conv2 = torch.nn.Conv2d(8, 16, 3, padding=1).cuda().half().eval()
        other = torch.nn.Conv3d(8, 16, 3, padding=1).cuda().half().eval()
        original3 = model.conv3.forward.__func__
        original2 = model.conv2.forward.__func__
        global3, global2 = F.conv3d, F.conv2d
        other_forward = other.forward.__func__
        params = {key: value.detach().clone() for key, value in model.state_dict().items()}
        x3, x2 = sample((1, 8, 2, 5, 7), CL3), sample((1, 8, 5, 7), CL2)
        ref3 = reference3(x3, model.conv3.weight, model.conv3.bias, padding=(1, 1, 1))
        ref2 = F.conv2d(x2.float().cpu(), model.conv2.weight.detach().float().cpu(),
                       model.conv2.bias.detach().float().cpu(), padding=1)
        class ScopeExit(Exception):
            pass
        with self.assertRaises(ScopeExit):
            with torch.no_grad(), torch_rdna2.causal_vae_accelerated(model):
                y3, y2 = model.conv3(x3), model.conv2(x2)
                self.assert_fp16(y3, ref3)
                self.assert_fp16(y2, ref2)
                self.assertIs(other.forward.__func__, other_forward)
                self.assertIs(F.conv3d, global3)
                self.assertIs(F.conv2d, global2)
                raise ScopeExit()
        self.assertIs(model.conv3.forward.__func__, original3)
        self.assertIs(model.conv2.forward.__func__, original2)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, params[key]), key)

    def test_functional_scope_nested_restore_and_cpu_fallback(self):
        x = sample((1, 8, 2, 5, 7), CL3)
        w = sample((12, 8, 3, 3, 3), CL3)
        ref = reference3(x, w, padding=(1, 1, 1))
        original2, original3 = F.conv2d, F.conv3d
        with torch.no_grad(), torch_rdna2.causal_vae_accelerated():
            y = F.conv3d(x, w, padding=1)
            self.assert_fp16(y, ref)
            with torch_rdna2.causal_vae_accelerated():
                again = F.conv3d(x, w, padding=1)
                self.assertTrue(torch.equal(again, y))
            cpu = F.conv3d(x.float().cpu(), w.float().cpu(), padding=1)
            torch.testing.assert_close(cpu, ref)
            self.assert_fp16(F.conv3d(x, w, padding=1), ref)
        self.assertIs(F.conv2d, original2)
        self.assertIs(F.conv3d, original3)

    def test_fused_causal_norm_matches_fp16_rounding_stages(self):
        import math
        torch_rdna2._loader.load_extension()
        for channels in (64, 96, 128, 144, 192, 256, 288, 384, 512, 576, 1152):
            for rank in (4, 5):
                shape = (2, channels, 3, 5) if rank == 4 else (2, channels, 2, 3, 5)
                fmt = CL2 if rank == 4 else CL3
                x = sample(shape, fmt)
                gamma = (torch.randn(channels, device="cuda") * 0.2 + 1).half()
                bias = (torch.randn(channels, device="cuda") * 0.1).half()
                broadcast = (channels,) + (1,) * (rank - 2)
                for use_bias, silu in ((False, False), (True, False), (True, True)):
                    with self.subTest(channels=channels, rank=rank, bias=use_bias, silu=silu):
                        b = bias if use_bias else None
                        ref = F.normalize(x, dim=1) * math.sqrt(channels)
                        ref = ref * gamma.view(broadcast)
                        ref = ref + (b.view(broadcast) if b is not None else 0)
                        if silu:
                            ref = F.silu(ref)
                        y = torch.ops.torch_rdna2.causal_vae_norm(x, gamma, b, math.sqrt(channels), silu)
                        torch.testing.assert_close(y, ref, rtol=0.002, atol=0.00002, equal_nan=True)
                        self.assertTrue(y.is_contiguous(memory_format=fmt))
        # F.normalize's reduction is rounded to FP16 before division: retain
        # zero/overflow/nonfinite behavior, not a silently different FP32 norm.
        channels = 128
        gamma = torch.ones(channels, device="cuda", dtype=torch.float16)
        for value in (0.0, -0.0, 2.0**-24, 2.0**-20, 10000.0, float("inf"), float("nan")):
            with self.subTest(value=value):
                x = torch.full((1, channels, 1, 2, 2), value, device="cuda",
                               dtype=torch.float16).contiguous(memory_format=CL3)
                ref = F.normalize(x, dim=1) * math.sqrt(channels)
                ref = ref * gamma.view(channels, 1, 1, 1) + 0
                y = torch.ops.torch_rdna2.causal_vae_norm(x, gamma, None, math.sqrt(channels), False)
                torch.testing.assert_close(y, ref, rtol=0.002, atol=0.00002, equal_nan=True)


if __name__ == "__main__":
    unittest.main()
