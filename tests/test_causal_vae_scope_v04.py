# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""CPU-only regression tests for v0.4 weight caching and reversible scopes."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import torch
import torch.nn.functional as F
from torch_rdna2 import conv
from torch_rdna2._causal_vae import (
    CausalVAEHandle, _frames_from_2d, _frames_to_2d, _temporal_shuffle,
)



def unpatchify(x, patch_size):
    # A visible final operation exposes missing/doubled unpatchify in nested scopes.
    return x * patch_size


class CPUWanDecoder(torch.nn.Module):
    def forward(self, x, first_chunk=False):
        return x + (7 if first_chunk else -7)


class WanVAE(torch.nn.Module):
    __module__ = "comfy.ldm.wan.vae2_2"

    def __init__(self):
        super().__init__()
        self.conv2 = torch.nn.Identity()
        self.decoder = CPUWanDecoder()
        self.patch_size = 2

    def decode(self, z):
        return unpatchify(self.decoder(self.conv2(z), first_chunk=True), self.patch_size)


class TestCausalVAEScopeV04(unittest.TestCase):
    def test_versioned_weight_cache_reuses_then_invalidates(self):
        weight = torch.nn.Parameter(torch.arange(5 * 3 * 2 * 3 * 4).reshape(5, 3, 2, 3, 4).half())
        handle = CausalVAEHandle()
        with torch.no_grad():
            first = handle.packed(weight)
            self.assertIs(handle.packed(weight), first)
            saved = first.clone()
            weight.add_(2)
            second = handle.packed(weight)
        self.assertIsNot(first, second)
        self.assertTrue(torch.equal(first, saved))
        self.assertTrue(torch.equal(second, weight))
        self.assertTrue(second.is_contiguous(memory_format=torch.channels_last_3d))

    def test_unversioned_inference_weight_never_returns_stale_pack(self):
        handle = CausalVAEHandle()
        with torch.inference_mode():
            weight = torch.arange(5 * 3 * 2 * 3 * 4).reshape(5, 3, 2, 3, 4).half()
            first = handle.packed(weight)
            weight.add_(3)  # No version counter is incremented for inference tensors.
            second = handle.packed(weight)
            self.assertIsNot(first, second)
            self.assertTrue(torch.equal(second, weight))
            self.assertFalse(torch.equal(first, second))

    def test_temporal_slice_and_full_filter_cache_are_independent(self):
        handle = CausalVAEHandle()
        weight = torch.arange(5 * 3 * 3 * 2 * 4).reshape(5, 3, 3, 2, 4).half()
        full = handle.packed(weight)
        last = handle.packed(weight, last_temporal=True)
        self.assertEqual(full.shape[2], 3)
        self.assertEqual(last.shape[2], 1)
        self.assertTrue(torch.equal(last, weight[:, :, -1:]))
        self.assertIs(handle.packed(weight), full)
        self.assertIs(handle.packed(weight, last_temporal=True), last)


    def test_ck8_mapping_and_temporal_storage_sharing(self):
        import os
        import weakref
        with mock.patch.dict(os.environ, {"TORCH_RDNA2_VAE_PACKED_WEIGHT": "1"}):
            handle = CausalVAEHandle()
        weight = torch.arange(24 * 16 * 3 * 2 * 3).remainder(97).reshape(24, 16, 3, 2, 3).half()
        unpack = lambda p: p.permute(4, 3, 5, 0, 1, 2).flatten(1, 2)
        self.assertTrue(handle._use_ck8(weight))
        self.assertFalse(handle._use_ck8(weight[:3]))
        self.assertFalse(handle._use_ck8(weight[:, :3]))
        last = handle.packed_ck8(weight, last_temporal=True)
        self.assertEqual(tuple(last.shape), (1, 2, 3, 2, 24, 8))
        self.assertTrue(torch.equal(unpack(last), weight[:, :, -1:]))
        self.assertIs(handle.packed_ck8(weight, last_temporal=True), last)
        original_last = weakref.ref(last)
        del last
        full = handle.packed_ck8(weight)
        self.assertTrue(torch.equal(unpack(full), weight))
        self.assertIsNone(original_last())  # Separate first-frame storage was released.
        shared = handle.packed_ck8(weight, last_temporal=True)
        self.assertTrue(shared.is_contiguous())
        self.assertEqual(shared.untyped_storage().data_ptr(), full.untyped_storage().data_ptr())
        self.assertTrue(torch.equal(unpack(shared), weight[:, :, -1:]))
        weight.add_(3)
        changed_last = handle.packed_ck8(weight, last_temporal=True)
        self.assertTrue(torch.equal(unpack(changed_last), weight[:, :, -1:]))
        self.assertNotEqual(changed_last.untyped_storage().data_ptr(), full.untyped_storage().data_ptr())
        changed_full = handle.packed_ck8(weight)
        self.assertTrue(torch.equal(unpack(changed_full), weight))
        self.assertEqual(handle.packed_ck8(weight, True).untyped_storage().data_ptr(),
                         changed_full.untyped_storage().data_ptr())
        self.assertTrue(all(key[1] == "ck8" for key in handle._weights))
        self.assertEqual(handle.stats["weight_packs"], 4)
        self.assertEqual(handle.stats["ck8_weight_packs"], 4)
        weight2d = weight[:, :, 0]
        packed2d = handle.packed_ck8(weight2d)
        self.assertTrue(torch.equal(unpack(packed2d).squeeze(2), weight2d))
        single_t = weight[:, :, :1].clone()
        self.assertIs(handle.packed_ck8(single_t, True), handle.packed_ck8(single_t))

    def test_ck8_unversioned_and_relocated_weights_invalidate(self):
        unpack = lambda p: p.permute(4, 3, 5, 0, 1, 2).flatten(1, 2)
        handle = CausalVAEHandle()
        with torch.inference_mode():
            weight = torch.randn((24, 16, 3, 2, 3), dtype=torch.float16)
            before = handle.packed_ck8(weight)
            weight.add_(1)
            after = handle.packed_ck8(weight, True)
            self.assertTrue(torch.equal(unpack(after), weight[:, :, -1:]))
            self.assertFalse(torch.equal(unpack(before)[:, :, -1:], unpack(after)))
            fresh_full = handle.packed_ck8(weight)
            fresh_last = handle.packed_ck8(weight, True)
            self.assertNotEqual(fresh_full.untyped_storage().data_ptr(),
                                fresh_last.untyped_storage().data_ptr())
        weight = torch.nn.Parameter(torch.ones((24, 16, 3, 2, 3), dtype=torch.float16))
        with torch.no_grad():
            before = handle.packed_ck8(weight)
            version = weight._version
            weight.data = torch.zeros_like(weight)
            self.assertEqual(weight._version, version)
            after = handle.packed_ck8(weight)
        self.assertIsNot(before, after)
        self.assertTrue(torch.equal(unpack(after), weight))

    def test_ck8_private_dispatch_preserves_metadata_without_cl_duplicate(self):
        import inspect
        import os
        from types import SimpleNamespace
        with mock.patch.dict(os.environ, {"TORCH_RDNA2_VAE_PACKED_WEIGHT": "1"}):
            handle = CausalVAEHandle()
        with mock.patch.dict(os.environ, {"TORCH_RDNA2_VAE_PACKED_WEIGHT": "0"}):
            self.assertTrue(handle.packed_weight)
            self.assertFalse(CausalVAEHandle().packed_weight)
        for public in (conv.fp16_conv3d, conv.fp16_conv2d, conv.causal_conv3d):
            self.assertNotIn("packed_weight", inspect.signature(public).parameters)
        x = torch.randn((1, 16, 2, 4, 5), dtype=torch.float16).contiguous(
            memory_format=torch.channels_last_3d)
        weight = torch.randn((24, 16, 3, 1, 1), dtype=torch.float16)
        result = torch.empty((1, 24, 1, 4, 5), dtype=torch.float16,
                             memory_format=torch.channels_last_3d)
        native = mock.Mock(return_value=result)
        with mock.patch.object(handle, "packed", side_effect=AssertionError("unexpected CL pack")), \
             mock.patch.object(conv, "_conv_fp16_tensor"), \
             mock.patch.object(conv, "is_rdna2_device", return_value=True), \
             mock.patch.object(conv, "load_extension"), \
             mock.patch.object(torch.ops.torch_rdna2, "fp16_conv3d", native, create=True):
            self.assertIs(handle._conv_dispatch(x, weight, None, 1, 0), result)
            args = native.call_args.args
            self.assertEqual(len(args), 9)
            self.assertIs(args[1], weight)
            self.assertEqual(args[1].data_ptr(), weight.data_ptr())
            self.assertEqual(tuple(args[8].shape), (3, 1, 1, 2, 24, 8))
            module = SimpleNamespace(weight=weight, bias=None, _padding=2,
                                     stride=(1, 1, 1), padding=(0, 0, 0))
            with mock.patch("torch_rdna2._causal_vae._module_supported", return_value=True):
                handle._causal(module, None, x[:, :, :1])
                args = native.call_args.args
                self.assertEqual(args[1].data_ptr(), weight[:, :, -1:].data_ptr())
                self.assertEqual(args[1].shape[2], 1)
                self.assertEqual(args[8].shape[0], 1)
                self.assertEqual(args[7], 0)
                handle._causal(module, None, x, cache_x=x[:, :, :1])
                self.assertIs(native.call_args.args[4]._base, x)
                self.assertEqual(native.call_args.args[7], 1)
            weight2d = weight[:, :, 0]
            out2d = handle._conv_dispatch(x[:, :, 0], weight2d, None, 1, 0)
            self.assertEqual(tuple(out2d.shape), (1, 24, 4, 5))
            self.assertEqual(native.call_args.args[1].data_ptr(), weight2d.data_ptr())
            self.assertTrue(all(key[1] == "ck8" for key in handle._weights))

            dense = torch.zeros_like(result)
            conv._direct_conv3d(x, weight, None, dense, None, (1, 1, 1), (0, 0, 0), 0,
                                packed_weight=handle.packed_ck8(weight), residual_mode=1)
            self.assertEqual(len(native.call_args.args), 11)
            self.assertEqual(native.call_args.args[10], 1)
            self.assertIs(native.call_args.args[3], dense)
            self.assertIs(native.call_args.args[9], False)
            for invalid in (-1, 5, True):
                with self.assertRaisesRegex(ValueError, "residual_mode"):
                    conv._direct_conv3d(x, weight, None, dense, None, (1, 1, 1), (0, 0, 0), 0,
                                        residual_mode=invalid)
            with self.assertRaisesRegex(ValueError, "requires a residual"):
                conv._direct_conv3d(x, weight, None, None, None, (1, 1, 1), (0, 0, 0), 0,
                                    residual_mode=1)


    def test_nested_wan22_decode_unwraps_original_unpatchify(self):
        model = WanVAE()
        original = model.decode
        z = torch.randn((1, 4, 1, 3, 5), dtype=torch.float16)
        with torch.no_grad():
            expected = model.decode(z)
            with mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock,
                                   return_value=True):
                with conv.causal_vae_accelerated(model) as outer:
                    outer_decode = model.decode
                    self.assertTrue(torch.equal(model.decode(z), expected))
                    with self.assertRaisesRegex(RuntimeError, "nested decode restore"):
                        with conv.causal_vae_accelerated(model) as inner:
                            self.assertTrue(torch.equal(model.decode(z), expected))
                            self.assertEqual(inner.stats["single_image_cache_elisions"], 1)
                            raise RuntimeError("nested decode restore")
                    self.assertIs(model.decode, outer_decode)
                    self.assertTrue(torch.equal(model.decode(z), expected))
                    self.assertEqual(outer.stats["single_image_cache_elisions"], 2)
        self.assertEqual(model.decode, original)
        self.assertNotIn("decode", model.__dict__)

    def test_validated_scoped_defaults_and_explicit_off_overrides(self):
        baseline2, baseline3 = F.conv2d, F.conv3d
        with mock.patch("torch_rdna2._causal_vae.os.environ", {}):
            default = CausalVAEHandle()
            self.assertTrue(default.fused_norm)
            self.assertTrue(default.packed_weight)
            self.assertTrue(default.dupup_t1)
            self.assertEqual(default.tile_core, 40)
            self.assertTrue(default.implicit_upsample)
            self.assertTrue(default.fused_residual)
        off = {"TORCH_RDNA2_VAE_FUSED_NORM": "0", "TORCH_RDNA2_VAE_PACKED_WEIGHT": "0",
               "TORCH_RDNA2_VAE_DUPUP_T1": "0", "TORCH_RDNA2_VAE_TILE_CORE": "0",
               "TORCH_RDNA2_VAE_IMPLICIT_UPSAMPLE": "0", "TORCH_RDNA2_VAE_FUSED_RESIDUAL": "0"}
        with mock.patch("torch_rdna2._causal_vae.os.environ", off):
            disabled = CausalVAEHandle()
            self.assertFalse(disabled.fused_norm)
            self.assertFalse(disabled.packed_weight)
            self.assertFalse(disabled.dupup_t1)
            self.assertEqual(disabled.tile_core, 0)
            self.assertFalse(disabled.implicit_upsample)
            self.assertFalse(disabled.fused_residual)
        class OtherVAE(torch.nn.Module):
            def decode(self, x):
                return x + 1
        unrelated = OtherVAE()
        original_decode = unrelated.decode
        with conv.causal_vae_accelerated(unrelated):
            self.assertEqual(unrelated.decode, original_decode)
            self.assertNotIn("decode", unrelated.__dict__)
        self.assertIs(F.conv2d, baseline2)
        self.assertIs(F.conv3d, baseline3)

        # Private dense fusion follows the source Half-conv, then Half-add
        # order, and declines hooks/compiled calls and cached execution.
        class RMS_norm(torch.nn.Module):
            __module__ = "comfy.ldm.wan.vae2_2"
            def forward(self, value):
                return value
        class CausalConv3d(torch.nn.Conv3d):
            __module__ = "comfy.ldm.wan.vae"
            def __init__(self):
                super().__init__(8, 8, (1, 3, 3), padding=(0, 1, 1), dtype=torch.float16)
                self._padding = 0
        class ResidualBlock(torch.nn.Module):
            __module__ = "comfy.ldm.wan.vae2_2"
            def __init__(self):
                super().__init__()
                self.residual = torch.nn.Sequential(RMS_norm(), torch.nn.SiLU(), CausalConv3d(),
                    RMS_norm(), torch.nn.SiLU(), torch.nn.Dropout(0), CausalConv3d())
                self.shortcut = torch.nn.Identity()
        block = ResidualBlock().eval()
        value = torch.randn((1, 8, 1, 3, 4), dtype=torch.float16).contiguous(
            memory_format=torch.channels_last_3d)
        handle = CausalVAEHandle()
        handle.fused_residual, handle.fused_norm = True, False
        def staged(layer, original, activation, *, fused_residual, residual_mode):
            self.assertEqual(residual_mode, 1)
            return F.conv3d(activation, layer.weight, layer.bias, padding=layer.padding) + fused_residual
        with torch.no_grad():
            expected = block.residual(value) + block.shortcut(value)
            with mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock,
                                   return_value=True), \
                 mock.patch.object(handle, "_causal", side_effect=staged) as last:
                self.assertTrue(torch.equal(handle._fused_dense_residual(block, value), expected))
                self.assertEqual(last.call_count, 1)
                self.assertEqual(handle.stats["fused_residual_dense_calls"], 1)
                hook = block.residual[-1].register_forward_hook(lambda *args: None)
                try:
                    self.assertIsNone(handle._fused_dense_residual(block, value))
                finally:
                    hook.remove()
                previous = block.residual[-1]._compiled_call_impl
                block.residual[-1]._compiled_call_impl = lambda x: x
                try:
                    self.assertIsNone(handle._fused_dense_residual(block, value))
                finally:
                    block.residual[-1]._compiled_call_impl = previous
                self.assertEqual(last.call_count, 1)
        cache, cursor = [None] * 4, [0]
        original = mock.Mock(return_value=value)
        with mock.patch.object(handle, "_fused_dense_residual",
                               side_effect=AssertionError("cached path was reordered")):
            self.assertIs(handle._residual(block, original, value, feat_cache=cache, feat_idx=cursor), value)
        self.assertIs(original.call_args.kwargs["feat_cache"], cache)
        self.assertIs(original.call_args.kwargs["feat_idx"], cursor)
        self.assertEqual(cache, [None] * 4)

    def test_nested_instance_scopes_restore_exact_instance_method(self):
        module = torch.nn.Conv2d(2, 3, 1)
        original = module.forward
        owned = lambda x: original(x) + 1
        module.forward = owned
        unrelated = torch.nn.Conv2d(2, 3, 1)
        other_forward = unrelated.forward
        with conv.causal_vae_accelerated(module):
            outer_forward = module.forward
            with self.assertRaisesRegex(RuntimeError, "intentional"):
                with conv.causal_vae_accelerated(module):
                    self.assertIsNot(module.forward, outer_forward)
                    raise RuntimeError("intentional")
            self.assertIs(module.forward, outer_forward)
            self.assertEqual(unrelated.forward, other_forward)
        self.assertIs(module.forward, owned)

        # A global norm hook can change values. Fusion must still call the
        # individual RMS and SiLU modules, including pre-hooks.
        class RMS_norm(torch.nn.Module):
            __module__ = "comfy.ldm.wan.vae2_2"
            def forward(self, x):
                return x + 1
        norm = RMS_norm()
        sequence = torch.nn.Sequential(norm, torch.nn.SiLU())
        x = torch.ones((1, 2, 3), dtype=torch.float16)
        for pre in (False, True):
            seen = []
            def post_hook(layer, args, result):
                if layer is norm:
                    seen.append(True)
                    return result + 10
            def pre_hook(layer, args):
                if layer is norm:
                    seen.append(True)
                    return (args[0] + 10,)
            registry = torch.nn.modules.module
            hook = (registry.register_module_forward_pre_hook(pre_hook) if pre
                    else registry.register_module_forward_hook(post_hook))
            try:
                expected = sequence(x)
                seen.clear()
                with conv.causal_vae_accelerated(sequence) as handle:
                    def native_norm(layer, value, silu=False):
                        normalized = value + 1
                        return F.silu(normalized) if silu else normalized
                    with mock.patch.object(handle, "_norm", side_effect=native_norm):
                        actual = sequence(x)
                self.assertTrue(torch.equal(actual, expected))
                self.assertEqual(len(seen), 1)
            finally:
                hook.remove()

    def test_nested_functional_scopes_restore_both_functions(self):
        original2, original3 = F.conv2d, F.conv3d
        with conv.causal_vae_accelerated():
            outer2, outer3 = F.conv2d, F.conv3d
            with conv.causal_vae_accelerated():
                self.assertIs(F.conv2d, outer2)
                self.assertIs(F.conv3d, outer3)
            self.assertIs(F.conv2d, outer2)
            self.assertIs(F.conv3d, outer3)
        self.assertIs(F.conv2d, original2)
        self.assertIs(F.conv3d, original3)

    def test_functional_scope_does_not_accelerate_another_thread(self):
        x = torch.ones((1, 2, 3, 3), dtype=torch.float16)
        weight = torch.ones((3, 2, 1, 1), dtype=torch.float16)
        sentinel = torch.tensor([-17.0])
        # Force the current-thread dispatch decision without accessing a GPU;
        # an independent thread must still go directly to the original op.
        with mock.patch("torch_rdna2._causal_vae._supported", return_value=True):
            with mock.patch("torch_rdna2.conv.fp16_conv2d", return_value=sentinel):
                with conv.causal_vae_accelerated():
                    self.assertIs(F.conv2d(x, weight), sentinel)
                    with ThreadPoolExecutor(max_workers=1) as executor:
                        other = executor.submit(F.conv2d, x, weight).result(timeout=10)
        self.assertEqual(tuple(other.shape), (1, 3, 3, 3))
        self.assertTrue(torch.equal(other, torch.full_like(other, 2)))

        # Deterministic removal race: pause a thread after it enters the
        # installed wrapper, remove the final scope, then let it continue.
        from threading import Event, get_ident
        import torch_rdna2._causal_vae as runtime
        entered, resume = Event(), Event()
        main_thread = get_ident()
        saved_scope = runtime._SCOPE
        original_conv = F.conv2d
        class ScopeProxy:
            def get(self):
                if get_ident() != main_thread:
                    entered.set()
                    if not resume.wait(5):
                        raise TimeoutError("scope race test barrier")
                return saved_scope.get()
            def set(self, value):
                return saved_scope.set(value)
            def reset(self, token):
                return saved_scope.reset(token)
        def third_party(*args, **kwargs):
            return original_conv(*args, **kwargs) + 17
        with mock.patch.object(F, "conv2d", third_party), \
             mock.patch.object(runtime, "_SCOPE", ScopeProxy()), \
             ThreadPoolExecutor(max_workers=1) as executor:
            try:
                with conv.causal_vae_accelerated() as handle:
                    retained = F.conv2d
                    future = executor.submit(retained, x, weight)
                    self.assertTrue(entered.wait(5))
                self.assertIs(F.conv2d, third_party)
            finally:
                resume.set()
            delayed = future.result(timeout=5)
            self.assertTrue(torch.equal(delayed, torch.full_like(delayed, 19)))
            self.assertEqual(handle.stats["unsupported_calls"], 0)
            # References retained by clients remain valid after uninstall too.
            self.assertTrue(torch.equal(retained(x, weight), delayed))
            def later_original(*args, **kwargs):
                return original_conv(*args, **kwargs) + 33
            with mock.patch.object(F, "conv2d", later_original):
                with conv.causal_vae_accelerated() as later:
                    fresh = F.conv2d(x, weight)  # CPU fallback in active scope.
                    self.assertTrue(torch.equal(fresh, torch.full_like(fresh, 35)))
                    self.assertEqual(later.stats["unsupported_calls"], 1)
                self.assertTrue(torch.equal(retained(x, weight), delayed))

    def test_singleton_channel_stride_normalizes_without_copy(self):
        x = torch.arange(2 * 1 * 3 * 4 * 6).reshape(2, 1, 3, 4, 6)
        view = x[:, :, 1:, 1:3]
        y = conv._conv_activation(view, 5)
        self.assertEqual(y.stride(1), 1)
        self.assertEqual(y.data_ptr(), view.data_ptr())
        self.assertEqual(y.storage_offset(), view.storage_offset())
        self.assertTrue(torch.equal(y, view))

    def test_frame_views_and_temporal_shuffle_preserve_order(self):
        x = torch.arange(2 * 10 * 3 * 4 * 6).reshape(2, 10, 3, 4, 6)
        x = x.contiguous(memory_format=torch.channels_last_3d)
        frames = _frames_to_2d(x)
        self.assertEqual(frames.data_ptr(), x.data_ptr())
        self.assertTrue(torch.equal(_frames_from_2d(frames, 2, 3), x))
        expected = torch.stack((x[:, :5], x[:, 5:]), 3).reshape(2, 5, 6, 4, 6)
        shuffled = _temporal_shuffle(x, 5)
        self.assertTrue(torch.equal(shuffled, expected))
        self.assertTrue(shuffled.is_contiguous(memory_format=torch.channels_last_3d))


if __name__ == "__main__":
    unittest.main()
