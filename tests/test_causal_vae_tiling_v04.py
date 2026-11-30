# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""CPU schedule oracle: global prefix, causal history, spatial halo and assembly."""
from __future__ import annotations
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
import torch
from torch import nn
import torch.nn.functional as F
from torch_rdna2._vae_tiling_v04 import (
    HALO, PREFIX_CACHE_SLOTS, decode_spatially_tiled, spatial_tiles, temporal_chunks,
)


class Causal(nn.Conv3d):
    def __init__(self, ci, co, kernel):
        kernel = (kernel,) * 3 if isinstance(kernel, int) else kernel
        super().__init__(ci, co, kernel, padding=(0, kernel[1] // 2, kernel[2] // 2),
                         dtype=torch.float64)
        self._padding = kernel[0] - 1

    def forward(self, x, cache_x=None):
        weight = self.weight
        if cache_x is None and x.shape[2] == 1:
            weight = weight[:, :, -1:]
        elif self._padding:
            pieces = []
            padding = max(0, self._padding - (0 if cache_x is None else cache_x.shape[2]))
            if padding:
                pieces.append(x.new_zeros(x.shape[0], x.shape[1], padding, *x.shape[3:]))
            if cache_x is not None:
                pieces.append(cache_x)
            pieces.append(x)
            x = torch.cat(pieces, dim=2)
        return F.conv3d(x, weight, self.bias, padding=self.padding)


class PixelNorm(nn.Module):
    def forward(self, x):
        return F.normalize(x, dim=1) * (x.shape[1] ** 0.5)


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([PixelNorm(), nn.SiLU(), Causal(2, 2, 3),
                                     PixelNorm(), nn.SiLU(), Causal(2, 2, 3)])

    def forward(self, x, feat_cache, feat_idx):
        old = x
        for layer in self.layers:
            if isinstance(layer, Causal):
                i = feat_idx[0]
                current = x[:, :, -2:]
                x = layer(x, feat_cache[i])
                feat_cache[i] = current
                feat_idx[0] += 1
            else:
                x = layer(x)
        return old + x


class GlobalPrefixMix(nn.Module):
    """A global spatial dependency which must be computed before tile cropping."""
    def forward(self, x, feat_cache, feat_idx):
        return x + 0.15 * x.mean(dim=(3, 4), keepdim=True)


class Resample(nn.Module):
    def __init__(self, temporal):
        super().__init__()
        self.temporal = temporal
        self.time_conv = Causal(2, 4, (3, 1, 1)) if temporal else None
        self.spatial = nn.Conv2d(2, 2, 3, padding=1, dtype=torch.float64)

    def forward(self, x, feat_cache, feat_idx):
        n, c, t, h, w = x.shape
        if self.temporal:
            i = feat_idx[0]
            previous = feat_cache[i]
            if previous is None:
                feat_cache[i] = "Rep"
            else:
                current = x[:, :, -2:]
                x = self.time_conv(x, None if isinstance(previous, str) else previous)
                feat_cache[i] = current
                x = x.reshape(n, 2, c, t, h, w)
                x = torch.stack((x[:, 0], x[:, 1]), 3).reshape(n, c, t * 2, h, w)
            feat_idx[0] += 1
        t = x.shape[2]
        y = x.permute(0, 2, 1, 3, 4).reshape(n * t, c, h, w)
        y = self.spatial(F.interpolate(y, scale_factor=2, mode="nearest-exact"))
        return y.reshape(n, t, c, h * 2, w * 2).permute(0, 2, 1, 3, 4)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = Causal(1, 2, 3)
        self.middle = nn.ModuleList([Residual(), GlobalPrefixMix(), Residual()])
        self.upsamples = nn.ModuleList(
            [Resample(i in (3, 7)) if i in (3, 7, 11) else Residual() for i in range(15)])
        self.head = nn.Sequential(PixelNorm(), nn.SiLU(), Causal(2, 1, 3))

    def run_up(self, layer_idx, x_ref, feat_cache, feat_idx, out_chunks):
        x = x_ref[0]
        x_ref[0] = None
        if layer_idx == len(self.upsamples):
            for layer in self.head:
                if isinstance(layer, Causal):
                    i = feat_idx[0]
                    current = x[:, :, -2:]
                    x = layer(x, feat_cache[i])
                    feat_cache[i] = current
                    feat_idx[0] += 1
                else:
                    x = layer(x)
            out_chunks.append(x)
            return
        layer = self.upsamples[layer_idx]
        x = layer(x, feat_cache, feat_idx)
        if isinstance(layer, Resample) and layer.temporal and x.shape[2] > 2:
            for t in range(0, x.shape[2], 2):
                self.run_up(layer_idx + 1, [x[:, :, t:t + 2]],
                            feat_cache, feat_idx.copy(), out_chunks)
        else:
            self.run_up(layer_idx + 1, [x], feat_cache, feat_idx, out_chunks)


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv2 = Causal(1, 1, 1)
        self.decoder = Decoder()

    def decode(self, z):
        cache = [None] * sum(isinstance(m, Causal) for m in self.decoder.modules())
        latent = self.conv2(z)
        chunks = []
        for start, stop in temporal_chunks(z.shape[2]):
            x = latent[:, :, start:stop]
            current = x[:, :, -2:]
            x = self.decoder.conv1(x, cache[0])
            cache[0] = current
            index = [1]
            for layer in self.decoder.middle:
                x = layer(x, cache, index)
            self.decoder.run_up(0, [x], cache, index, chunks)
        return torch.cat(chunks, dim=2)


class TestCausalVAETilingV04(unittest.TestCase):
    def test_verified_wan80_core40_geometry(self):
        tiles = list(spatial_tiles(80, 80, 40))
        self.assertEqual(len(tiles), 4)
        self.assertEqual(HALO, 7)
        self.assertEqual(PREFIX_CACHE_SLOTS, 11)
        self.assertTrue(all(t.input_shape == (47, 47) for t in tiles))
        self.assertEqual(sum(h * w for h, w in (t.input_shape for t in tiles)), 8836)
        self.assertEqual(8836 / 6400, 1.380625)
        cover = torch.zeros((640, 640), dtype=torch.uint8)
        for tile in tiles:
            cover[tile.core_top * 8:tile.core_bottom * 8,
                  tile.core_left * 8:tile.core_right * 8] += 1
        self.assertTrue(torch.equal(cover, torch.ones_like(cover)))

    def test_halo_covers_exact_backward_support(self):
        # Independent integer interval propagation through the real tail:
        # final 6 residual convs + head, then three conv/nearest2 stages.
        for a in range(0, 80, 7):
            b = min(80, a + 7)
            lo, hi = 8 * a - 7, 8 * b + 7
            for stage in range(3):
                lo, hi = (lo - 1) // 2, (hi + 1 + 1) // 2
                if stage != 2:
                    lo, hi = lo - 6, hi + 6
            self.assertEqual((lo, hi), (a - 7, b + 7))

    def test_tiled_stream_matches_complete_global_prefix_and_causal_decode(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            torch.manual_seed(304)
            model = VAE().eval()
            z = torch.randn((1, 1, 5, 17, 19), dtype=torch.float64) * 0.2
            with torch.no_grad():
                reference = model.decode(z)
                stats = {}
                actual = decode_spatially_tiled(model, z, 9, stats)
            self.assertEqual(actual.shape, (1, 1, 17, 136, 152))
            self.assertTrue(actual.is_contiguous(memory_format=torch.channels_last_3d))
            torch.testing.assert_close(actual, reference, atol=2e-11, rtol=2e-11)
            self.assertEqual(stats["spatial_tiles"], 6)
            self.assertEqual(stats["spatial_tile_halo"], 7)
            self.assertEqual(stats["spatial_prefix_bytes_max"], 1 * 2 * 5 * 17 * 19 * 8)
        finally:
            torch.set_num_threads(threads)

    def test_halo_guard_rejects_global_norm_dilation_and_stochastic_tail(self):
        from torch_rdna2._vae_tiling_v04 import _residual, _resample
        norm_type = type("RMS_norm", (nn.Module,), {"__module__": "comfy.ldm.wan.vae"})
        block_type = type("ResidualBlock", (nn.Module,), {"__module__": "comfy.ldm.wan.vae"})
        resample_type = type("Resample", (nn.Module,), {"__module__": "comfy.ldm.wan.vae"})
        a, b = norm_type(), norm_type()
        a.channel_first = b.channel_first = True
        block = block_type()
        block.residual = nn.Sequential(a, nn.SiLU(), Causal(2, 2, 3), b,
                                       nn.SiLU(), nn.Dropout(0), Causal(2, 2, 3))
        block.shortcut = nn.Identity()
        self.assertTrue(_residual(block))
        block.residual[0] = nn.GroupNorm(1, 2)
        self.assertFalse(_residual(block))
        block.residual[0] = a
        block.residual[2].dilation = (1, 2, 2)
        self.assertFalse(_residual(block))
        block.residual[2].dilation = (1, 1, 1)
        block.residual[5].p = 0.1
        self.assertFalse(_residual(block))
        block.eval()
        self.assertTrue(_residual(block))
        up = resample_type()
        up.mode, up.dim = "upsample3d", 2
        up.resample = nn.Sequential(nn.Upsample(scale_factor=(2., 2.), mode="nearest-exact"),
                                    nn.Conv2d(2, 1, 3, padding=1))
        up.time_conv = Causal(2, 4, (3, 1, 1))
        self.assertTrue(_resample(up, "upsample3d"))
        up.resample[0].mode = "bilinear"
        self.assertFalse(_resample(up, "upsample3d"))
        up.resample[0].mode = "nearest-exact"
        up.time_conv = Causal(2, 4, 3)
        self.assertFalse(_resample(up, "upsample3d"))

        # Decoder hooks are observable even when they leave shapes intact;
        # tiling bypasses decoder.__call__ and multiplies child invocations.
        from torch_rdna2._vae_tiling_v04 import _has_tiling_call_interceptors
        model = VAE()
        self.assertFalse(_has_tiling_call_interceptors(model))
        for node in (model, model.conv2, model.decoder, model.decoder.upsamples[5],
                     model.decoder.head[-1]):
            for register in (node.register_forward_hook, node.register_forward_pre_hook,
                             node.register_full_backward_hook, node.register_full_backward_pre_hook):
                hook = register(lambda *args: None)
                try:
                    self.assertTrue(_has_tiling_call_interceptors(model))
                finally:
                    hook.remove()
        for register in (torch.nn.modules.module.register_module_forward_hook,
                         torch.nn.modules.module.register_module_forward_pre_hook):
            hook = register(lambda *args: None)
            try:
                self.assertTrue(_has_tiling_call_interceptors(model))
            finally:
                hook.remove()
        for node in (model.decoder, model.decoder.upsamples[5]):
            previous = node._compiled_call_impl
            node._compiled_call_impl = lambda x: x
            try:
                self.assertTrue(_has_tiling_call_interceptors(model))
            finally:
                node._compiled_call_impl = previous
        self.assertFalse(_has_tiling_call_interceptors(model))

    def test_temporal_chunk_sequence_keeps_first_frame_and_short_final_chunk(self):
        self.assertEqual(list(temporal_chunks(5)), [(0, 1), (1, 3), (3, 5)])
        self.assertEqual(list(temporal_chunks(4)), [(0, 1), (1, 3), (3, 4)])
        with self.assertRaises(ValueError):
            list(temporal_chunks(0))


if __name__ == "__main__":
    unittest.main()
