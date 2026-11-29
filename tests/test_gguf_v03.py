#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Independent packed-format oracle and guarded GPU tests for fused GGUF GEMM."""
from __future__ import annotations

import math
from pathlib import Path
import random
import struct
import sys
import unittest

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import torch
import torch_rdna2

FORMATS = {"Q4_0": (2, 32, 18), "Q4_K": (12, 256, 144),
           "Q5_K": (13, 256, 176), "Q8_0": (8, 32, 34)}


def synthetic_packed(kind, n, k, seed=20261129):
    """Create finite packed bytes directly; never requantize a dense weight."""
    _, block, size = FORMATS[kind]
    if k % block:
        raise ValueError("invalid synthetic fixture shape")
    rng = random.Random(seed)
    raw = bytearray(rng.randrange(256) for _ in range(n * (k // block) * size))
    for i in range(n * (k // block)):
        offset = i * size
        sign = -1 if i % 7 == 0 else 1
        scale = sign * (0.004 + 0.0007 * (i % 11))
        if kind in ("Q4_K", "Q5_K"):
            scale *= 0.1
            struct.pack_into("<e", raw, offset + 2, 0.0007 * (1 + i % 9))
        struct.pack_into("<e", raw, offset, scale)
    return torch.tensor(list(raw), dtype=torch.uint8)


def decode_packed_cpu(raw, kind, shape):
    """Scalar byte-address reference, independent of the HIP loading layout."""
    n, k = shape
    _, block, size = FORMATS[kind]
    buf = bytes(raw.cpu().flatten().tolist())
    if len(buf) != n * (k // block) * size:
        raise ValueError("packed byte count mismatch")
    result = torch.empty((n, k), dtype=torch.float64)
    for row in range(n):
        values = []
        for kb in range(k // block):
            offset = (row * (k // block) + kb) * size
            d = struct.unpack_from("<e", buf, offset)[0]
            if kind == "Q4_0":
                for j in range(32):
                    packed = buf[offset + 2 + j % 16]
                    q = ((packed >> (4 if j >= 16 else 0)) & 15) - 8
                    values.append(d * q)
            elif kind == "Q8_0":
                for j in range(32):
                    q = struct.unpack_from("<b", buf, offset + 2 + j)[0]
                    values.append(d * q)
            else:
                dmin = struct.unpack_from("<e", buf, offset + 2)[0]
                scales = buf[offset + 4:offset + 16]
                qoffset = 16 if kind == "Q4_K" else 48
                for sb in range(8):
                    if sb < 4:
                        sc, mn = scales[sb] & 63, scales[sb + 4] & 63
                    else:
                        sc = (scales[sb + 4] & 15) | ((scales[sb - 4] >> 6) << 4)
                        mn = (scales[sb + 4] >> 4) | ((scales[sb] >> 6) << 4)
                    for j in range(32):
                        packed = buf[offset + qoffset + (sb // 2) * 32 + j]
                        q = (packed >> (4 * (sb % 2))) & 15
                        if kind == "Q5_K":
                            q |= ((buf[offset + 16 + j] >> sb) & 1) << 4
                        values.append(d * sc * q - dmin * mn)
        result[row] = torch.tensor(values, dtype=torch.float64)
    return result


def q8_reference(x):
    """FP32 per-32 quantization, returning the exact quantized-input values."""
    x = x.detach().cpu().float().reshape(-1, x.shape[-1])
    xb = x.reshape(x.shape[0], x.shape[1] // 32, 32)
    amax = xb.abs().amax(-1)
    d = amax / 127.0
    inv = torch.where(amax > 0, 127.0 / amax, torch.zeros_like(amax))
    q = torch.round(xb * inv.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    sums = d * q.to(torch.int32).sum(-1).float()
    meta = torch.stack((d, sums), -1)
    restored = (q.double() * d.double().unsqueeze(-1)).reshape(x.shape)
    return q.reshape(x.shape), meta, restored


def nrmse(a, b):
    a, b = a.detach().cpu().double(), b.detach().cpu().double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


class TestGGUFFormatOracleV03(unittest.TestCase):
    def test_scalar_byte_layout_endpoints(self):
        # Hand-constructed blocks exercise both nibbles and signed int8.
        b = bytearray(18)
        struct.pack_into("<e", b, 0, -0.5)
        b[2:] = bytes([0xF0] * 16)
        got = decode_packed_cpu(torch.tensor(list(b), dtype=torch.uint8), "Q4_0", (1, 32))
        self.assertTrue(torch.equal(got[0, :16], torch.full((16,), 4.0, dtype=torch.float64)))
        self.assertTrue(torch.equal(got[0, 16:], torch.full((16,), -3.5, dtype=torch.float64)))
        b = bytearray(34)
        struct.pack_into("<e", b, 0, 0.25)
        b[2:] = bytes([128, 127] * 16)
        got = decode_packed_cpu(torch.tensor(list(b), dtype=torch.uint8), "Q8_0", (1, 32))
        self.assertEqual(got[0, 0].item(), -32.0)
        self.assertEqual(got[0, 1].item(), 31.75)

    def test_kquant_high_scale_bits_and_fifth_bit(self):
        # Bytes encode scale=63, min=63 in every subblock. All codes are maximal.
        for kind in ("Q4_K", "Q5_K"):
            size = FORMATS[kind][2]
            b = bytearray([255] * size)
            struct.pack_into("<e", b, 0, 0.5)
            struct.pack_into("<e", b, 2, 0.25)
            got = decode_packed_cpu(torch.tensor(list(b), dtype=torch.uint8), kind, (1, 256))
            qmax = 15 if kind == "Q4_K" else 31
            expected = 0.5 * 63 * qmax - 0.25 * 63
            self.assertTrue(torch.equal(got, torch.full_like(got, expected)))



class TestComfyGGUFContractV03(unittest.TestCase):
    def test_additive_lora_matches_dense_weight_update(self):
        from types import SimpleNamespace
        from torch_rdna2.comfy_gguf import _add_lora_, _lora_terms, UnsupportedGGUFContract
        generator = torch.Generator().manual_seed(19374)
        activation = torch.randn((17, 32), generator=generator)
        weight = torch.randn((13, 32), generator=generator)
        up = torch.randn((13, 4), generator=generator).bfloat16()
        down = torch.randn((4, 32), generator=generator).bfloat16()
        adapter_type = type("LoRAAdapter", (), {"__module__": "comfy.weight_adapter.lora"})
        adapter = adapter_type()
        adapter.weights = (up, down, 2.0, None, None, None)
        records = [(0.85, adapter, 1.0, None, None)]
        terms = _lora_terms(SimpleNamespace(patches=[(records, "weight")]), (13, 32))
        actual = _add_lora_(torch.nn.functional.linear(activation, weight), activation, terms)
        effective = weight.double() + (0.85 * 2.0 / 4) * (up.double() @ down.double())
        expected = activation.double() @ effective.T
        self.assertLess(nrmse(actual, expected), 3e-7)
        for record in ((0.85, adapter, 0.9, None, None),
                       (0.85, adapter, 1.0, (0, 0, 1), None),
                       (0.85, adapter, 1.0, None, lambda value: value)):
            with self.subTest(record=record[:3]), self.assertRaises(UnsupportedGGUFContract):
                _lora_terms(SimpleNamespace(patches=[([record], "weight")]), (13, 32))
        adapter.weights = (up, down, 2.0, torch.ones(1), None, None)
        with self.assertRaises(UnsupportedGGUFContract):
            _lora_terms(SimpleNamespace(patches=[(records, "weight")]), (13, 32))

    def test_runtime_bridge_fallback_and_exact_restore(self):
        from torch_rdna2.comfy_gguf import install_comfy_gguf_bridge
        class NativeLinear:
            def forward_comfy_cast_weights(self, input):
                return input + 3.0
        original = NativeLinear.forward_comfy_cast_weights
        module = NativeLinear()
        value = torch.tensor([[1.0, 2.0]])
        with install_comfy_gguf_bridge(linear_classes=[NativeLinear]) as handle:
            self.assertTrue(torch.equal(module.forward_comfy_cast_weights(value), value + 3.0))
            self.assertEqual(handle.stats["fallback:input_contract"], 1)
            handle.enabled = False
            self.assertTrue(torch.equal(module.forward_comfy_cast_weights(value), value + 3.0))
            self.assertEqual(handle.stats["fallback"], 1)
        self.assertIs(NativeLinear.forward_comfy_cast_weights, original)
        handle.remove()  # Repeated removal cannot change the restored public method.


@unittest.skipUnless(torch.cuda.is_available() and torch_rdna2.is_rdna2_device(0),
                     "RDNA2 ROCm required")
class TestGGUFV03(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from torch_rdna2.gguf import gguf_linear, quantize_q8_1
        cls.linear = staticmethod(gguf_linear)
        cls.quantize = staticmethod(quantize_q8_1)

    def test_quantizer_fp32_metadata_zero_and_ties(self):
        x = torch.zeros((9, 96), dtype=torch.float32)
        x[0, :9] = torch.tensor([127.0, -127.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 0.0])
        x[1, 0] = 80000.0
        x[2, :32] = 80000.0
        expected_q, expected_meta, _ = q8_reference(x)
        q, meta = self.quantize(x.cuda())
        self.assertEqual(q.dtype, torch.int8)
        self.assertEqual(meta.dtype, torch.float32)
        self.assertEqual(tuple(q.shape), (9, 96))
        self.assertEqual(tuple(meta.shape), (9, 3, 2))
        self.assertTrue(torch.equal(q.cpu(), expected_q))
        torch.testing.assert_close(meta.cpu(), expected_meta, rtol=2e-6, atol=2e-6)
        self.assertTrue(torch.isfinite(meta).all())
        self.assertGreater(meta[2, 0, 1].item(), 65504)
        self.assertTrue(torch.equal(meta[3:].cpu(), torch.zeros_like(expected_meta[3:])))

    def test_all_formats_dtypes_tail_tiles_and_bias(self):
        gen = torch.Generator().manual_seed(192837)
        base = torch.randn((2, 17, 512), generator=gen) * 2.4
        bias = torch.randn((263,), generator=gen)
        for kind, (kind_id, _, _) in FORMATS.items():
            raw = synthetic_packed(kind, 263, 512)
            w = decode_packed_cpu(raw, kind, (263, 512))
            raw_gpu = raw.cuda()
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                with self.subTest(kind=kind, dtype=dtype):
                    x = base.to(dtype)
                    _, _, xq = q8_reference(x)
                    ref = (xq @ w.T + bias.double()).reshape(2, 17, 263)
                    x_gpu = x.cuda()
                    got = self.linear(x_gpu, raw_gpu, kind, (263, 512), bias=bias.cuda())
                    again = self.linear(x_gpu, raw_gpu, kind_id, (263, 512), bias=bias.cuda())
                    self.assertEqual(got.dtype, dtype)
                    self.assertEqual(tuple(got.shape), (2, 17, 263))
                    self.assertTrue(torch.isfinite(got).all())
                    self.assertTrue(torch.equal(got, again), "repeat and string/integer format must agree")
                    tolerance = {torch.float32: 4e-6, torch.float16: 5e-4,
                                 torch.bfloat16: 4e-3}[dtype]
                    self.assertLess(nrmse(got, ref), tolerance)
                    original = (x.cpu().double().reshape(-1, 512) @ w.T + bias.double()).reshape(ref.shape)
                    self.assertLess(nrmse(got, original), 0.007)

    def test_normal_outlier_and_extreme_fp32(self):
        gen = torch.Generator().manual_seed(9328)
        normal = torch.randn((37, 512), generator=gen) * 2.4
        outlier = normal.clone()
        outlier[:, ::32] *= 35.0
        impulse = normal.clone()
        impulse[torch.arange(37), torch.arange(37) % 512] = 80000.0
        extreme = normal.clone()
        extreme[0, :32] = 80000.0
        extreme[1, 32:64] = -75000.0
        for kind in FORMATS:
            raw = synthetic_packed(kind, 259, 512, seed=943)
            w = decode_packed_cpu(raw, kind, (259, 512))
            raw_gpu = raw.cuda()
            for label, x in (("normal", normal), ("outlier", outlier), ("isolated_impulse", impulse), ("extreme", extreme)):
                with self.subTest(kind=kind, regime=label):
                    x_gpu = x.cuda()
                    got = self.linear(x_gpu, raw_gpu, kind, (259, 512), out_dtype=torch.float32)
                    _, _, xq = q8_reference(x)
                    oracle = xq @ w.T
                    ref = x.double() @ w.T
                    self.assertTrue(torch.isfinite(got).all())
                    self.assertLess(nrmse(got, oracle), 5e-6)
                    self.assertTrue(torch.equal(got, self.linear(
                        x_gpu, raw_gpu, kind, (259, 512), out_dtype=torch.float32)))
                    if label == "normal":
                        self.assertLess(nrmse(got, ref), 0.006)
                    elif label == "isolated_impulse":
                        self.assertLessEqual(nrmse(got, ref), nrmse(oracle, ref) + 2e-6)
                    elif label == "extreme":
                        self.assertGreaterEqual(-20 * math.log10(max(nrmse(got, ref), 1e-30)), 85.0)
                    # Outlier approximation depends on fixture statistics; arithmetic
                    # is held to the same exact-Q8 oracle bound without tuning a gate.

    def test_zero_tiny_and_short_symmetric_k(self):
        for kind in ("Q4_0", "Q8_0"):
            raw = synthetic_packed(kind, 7, 96).cuda()
            x = torch.zeros((3, 96), device="cuda", dtype=torch.float32)
            out = self.linear(x, raw, kind, (7, 96))
            self.assertTrue(torch.equal(out, torch.zeros((3, 7), device="cuda")))

    def test_invalid_inputs_fail_closed(self):
        x = torch.zeros((3, 256), device="cuda")
        raw = synthetic_packed("Q4_0", 257, 256).cuda()
        bad_calls = [
            lambda: self.linear(x.cpu(), raw, "Q4_0", (257, 256)),
            lambda: self.linear(x, raw.cpu(), "Q4_0", (257, 256)),
            lambda: self.linear(x, raw, "Q3_K", (257, 256)),
            lambda: self.linear(x, raw[:-1], "Q4_0", (257, 256)),
            lambda: self.linear(x, raw.float(), "Q4_0", (257, 256)),
            lambda: self.linear(x[:, :255], raw, "Q4_0", (257, 255)),
            lambda: self.linear(x.double(), raw, "Q4_0", (257, 256)),
            lambda: self.linear(x, raw, "Q4_0", (257, 256), bias=torch.zeros(256, device="cuda")),
            lambda: self.quantize(x.double()),
        ]
        for i, fn in enumerate(bad_calls):
            with self.subTest(case=i):
                with self.assertRaises((ValueError, TypeError, RuntimeError)):
                    fn()


if __name__ == "__main__":
    unittest.main()
