#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""CPU-only regression checks for real-capture provenance and precision gates."""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import torch

from v02_sparse_capture_contract import CAPTURE_SCHEMA, VERIFIED_FLAGS, validate_capture

ROOT = Path(__file__).resolve().parents[1]


class CaptureContractCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.q = torch.zeros((1, 1, 12000, 128), dtype=torch.float16)

    def payload(self):
        shape = list(self.q.shape)
        grid = [2, 60, 100]
        observation = [{"kind": "CPU regression fixture; not a real model capture"}]
        source = {
            "capture_schema": CAPTURE_SCHEMA,
            **{name: True for name in VERIFIED_FLAGS},
            "video_grid": grid, "prefix_tokens": 0,
            "step_index": 1, "total_steps": 4, "layer_index": 4, "num_layers": 50,
            "shape_q": shape, "shape_k": shape, "shape_v": shape,
            "source_qkv_dtypes": ["torch.float16"] * 3,
            "saved_qkv_dtypes": ["torch.float16"] * 3,
            "precision_scope": "original_dtype_saved",
            "scale_argument": 0.125, "softmax_scale": 0.125,
            "attention_contract": {
                "layout": "BHSD", "is_causal": False, "dropout_p": 0.0,
                "attn_mask_present": False, "enable_gqa": False,
            },
            "grid_evidence": {
                "video_grid": grid, "flatten_order": ["time", "height", "width"],
                "observations": observation,
            },
            "token_order_evidence": {
                "video_offset": 0, "video_tokens": 12000, "global_suffix": 0,
                "step_index": 1, "layer_index": 4, "qkv_linked": True,
                "observations": observation,
            },
            "step_evidence": {
                "step_index": 1, "total_steps": 4, "layer_index": 4, "num_layers": 50,
                "observations": observation,
            },
        }
        return {"q": self.q, "k": self.q, "v": self.q,
                "video_grid": grid, "prefix_tokens": 0, "source": copy.deepcopy(source)}

    def test_actual_custom_scale_and_schedule_are_preserved(self):
        result = validate_capture(self.payload())
        self.assertEqual(result["softmax_scale"], 0.125)
        self.assertEqual(result["schedule"], {
            "step_index": 1, "total_steps": 4, "block_index": 4, "total_blocks": 50})
        self.assertEqual(result["source_dtypes"], ["torch.float16"] * 3)

    def test_all_verification_flags_are_required(self):
        for name in VERIFIED_FLAGS:
            with self.subTest(flag=name):
                data = self.payload()
                data["source"][name] = False
                with self.assertRaisesRegex(ValueError, name):
                    validate_capture(data)

    def test_empty_runtime_evidence_does_not_pass_with_true_flags(self):
        for name in ("grid_evidence", "token_order_evidence", "step_evidence"):
            with self.subTest(evidence=name):
                data = self.payload()
                data["source"][name]["observations"] = []
                with self.assertRaisesRegex(ValueError, "observations"):
                    validate_capture(data)

    def test_token_order_must_match_captured_step_and_prefix(self):
        for key, value in (("video_offset", 13), ("global_suffix", 10),
                           ("step_index", 0), ("layer_index", 3), ("qkv_linked", False)):
            with self.subTest(field=key):
                data = self.payload()
                data["source"]["token_order_evidence"][key] = value
                with self.assertRaisesRegex(ValueError, "token"):
                    validate_capture(data)

    def test_grid_factorization_cannot_be_inferred_from_same_token_count(self):
        data = self.payload()
        data["source"]["grid_evidence"]["video_grid"] = [3, 40, 100]
        with self.assertRaisesRegex(ValueError, "grid evidence"):
            validate_capture(data)

    def test_hidden_pre_storage_half_rounding_is_rejected(self):
        data = self.payload()
        data["source"]["source_qkv_dtypes"] = ["torch.float32"] * 3
        with self.assertRaisesRegex(ValueError, "source dtype"):
            validate_capture(data)

    def test_scale_and_attention_semantics_must_be_explicit(self):
        data = self.payload()
        data["source"]["softmax_scale"] = 128 ** -0.5
        with self.assertRaisesRegex(ValueError, "effective scale"):
            validate_capture(data)
        for key, value in (("is_causal", True), ("attn_mask_present", True),
                           ("enable_gqa", True), ("dropout_p", 0.1)):
            with self.subTest(field=key):
                data = self.payload()
                data["source"]["attention_contract"][key] = value
                with self.assertRaises(ValueError):
                    validate_capture(data)

    def test_source_values_must_survive_fp16_conversion(self):
        data = self.payload()
        large = torch.full(self.q.shape, 65536.0, dtype=torch.float32)
        data.update(q=large, k=large, v=large)
        data["source"]["source_qkv_dtypes"] = ["torch.float32"] * 3
        data["source"]["saved_qkv_dtypes"] = ["torch.float32"] * 3
        with self.assertRaisesRegex(ValueError, "FP16 conversion"):
            validate_capture(data)

    def test_schedule_warmup_is_not_rewritten_to_a_sparse_eligible_step(self):
        data = self.payload()
        data["source"]["step_index"] = 0
        data["source"]["step_evidence"]["step_index"] = 0
        data["source"]["token_order_evidence"]["step_index"] = 0
        self.assertEqual(validate_capture(data)["schedule"]["step_index"], 0)

    def test_old_capture_rejected_before_any_cuda_device_query(self):
        spec = importlib.util.spec_from_file_location(
            "sparse_bench_contract_check", ROOT / "scripts/bench_sparse_sage_v02.py")
        bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench)
        data = self.payload()
        data["source"] = {"prefix_video_order_verified": True,
                          "step_layer_hooks_verified": True}
        with tempfile.TemporaryDirectory(dir=ROOT / "build") as tmp:
            path = Path(tmp) / "h3_qkv.pt"
            torch.save(data, path)
            with patch.object(sys, "argv", ["bench", "--capture", str(path)]):
                with patch.object(torch.cuda, "get_device_name",
                                  side_effect=AssertionError("CUDA queried before provenance rejection")):
                    with self.assertRaisesRegex(ValueError, "capture_schema"):
                        bench.main()
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main(verbosity=2)
