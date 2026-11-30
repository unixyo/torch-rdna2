# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Exact spatial scheduling for the verified Wan 2.1 decoder tail.

The prefix includes decoder.conv1, middle, and upsamples[0:3]. It is evaluated
at the complete latent spatial size in the original first-1/then-2 temporal
chunks, including full-spatial attention. The retained prefix has only the
latent temporal count. Existing decoder.run_up(3, ...) evaluates each tail tile
using a separate temporal cache. No full-tile RGB video is assembled.

Halo proof (half-open intervals, output core [8*a, 8*b)):
  head + final residuals (7 conv radii): [8*a-7, 8*b+7)
  last nearest2 + conv3:                [4*a-4, 4*b+4)
  middle residuals (6 conv radii):      [4*a-10,4*b+10)
  middle nearest2 + conv3:              [2*a-6, 2*b+6)
  first residuals (6 conv radii):       [2*a-12,2*b+12)
  first nearest2 + conv3:               [a-7,   b+7)
Thus seven prefix pixels suffice on every side. Nearest2 is aligned by the
integer prefix origin; physical image boundaries are clipped, preserving the
source model's zero padding. RMS normalization is per pixel and attention is
entirely in the shared prefix. The guard rejects other tail architectures.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch

HALO = 7
SCALE = 8
PREFIX_CACHE_SLOTS = 11


@dataclass(frozen=True)
class SpatialTile:
    core_top: int
    core_bottom: int
    core_left: int
    core_right: int
    input_top: int
    input_bottom: int
    input_left: int
    input_right: int

    @property
    def input_shape(self):
        return (self.input_bottom - self.input_top,
                self.input_right - self.input_left)

    @property
    def output_crop(self):
        return (
            (self.core_top - self.input_top) * SCALE,
            (self.core_bottom - self.input_top) * SCALE,
            (self.core_left - self.input_left) * SCALE,
            (self.core_right - self.input_left) * SCALE,
        )


def temporal_chunks(length):
    """The original decoder's first frame followed by pairs, including a tail."""
    if length <= 0:
        raise ValueError("temporal length must be positive")
    yield 0, 1
    for start in range(1, length, 2):
        yield start, min(length, start + 2)


def spatial_tiles(height, width, core):
    if min(height, width, core) <= 0:
        raise ValueError("height, width, and core must be positive")
    for top in range(0, height, core):
        bottom = min(height, top + core)
        for left in range(0, width, core):
            right = min(width, left + core)
            yield SpatialTile(top, bottom, left, right,
                              max(0, top - HALO), min(height, bottom + HALO),
                              max(0, left - HALO), min(width, right + HALO))


def _wan_type(module, name):
    return (type(module).__name__ == name
            and type(module).__module__.endswith("wan.vae"))


def _causal(module, kernel, cin=None, cout=None):
    pad = getattr(module, "_padding", None)
    return (
        isinstance(module, torch.nn.Conv3d)
        and isinstance(pad, int) and not isinstance(pad, bool)
        and tuple(module.kernel_size) == kernel
        and tuple(module.stride) == (1, 1, 1)
        and tuple(module.dilation) == (1, 1, 1)
        and module.groups == 1 and module.padding_mode == "zeros"
        and tuple(module.padding) == (0, kernel[1] // 2, kernel[2] // 2)
        and pad == kernel[0] - 1
        and (cin is None or module.in_channels == cin)
        and (cout is None or module.out_channels == cout)
    )


def _norm(module):
    return _wan_type(module, "RMS_norm") and module.channel_first


def _residual(module):
    if not _wan_type(module, "ResidualBlock") or len(module.residual) != 7:
        return False
    a = module.residual
    return (
        _norm(a[0]) and isinstance(a[1], torch.nn.SiLU)
        and _causal(a[2], (3, 3, 3))
        and _norm(a[3]) and isinstance(a[4], torch.nn.SiLU)
        and isinstance(a[5], torch.nn.Dropout) and (not a[5].training or a[5].p == 0)
        and _causal(a[6], (3, 3, 3))
        and (isinstance(module.shortcut, torch.nn.Identity)
             or _causal(module.shortcut, (1, 1, 1)))
    )


def _resample(module, mode):
    if not _wan_type(module, "Resample") or module.mode != mode or len(module.resample) != 2:
        return False
    up, conv = module.resample
    if not isinstance(up, torch.nn.Upsample):
        return False
    scale = up.scale_factor
    if isinstance(scale, (int, float)):
        scale = (scale, scale)
    if not (
        isinstance(up, torch.nn.Upsample) and tuple(scale) == (2.0, 2.0)
        and up.mode == "nearest-exact" and isinstance(conv, torch.nn.Conv2d)
        and tuple(conv.kernel_size) == (3, 3) and tuple(conv.stride) == (1, 1)
        and tuple(conv.padding) == (1, 1) and tuple(conv.dilation) == (1, 1)
        and conv.groups == 1 and conv.padding_mode == "zeros"
    ):
        return False
    if mode == "upsample3d":
        return _causal(module.time_conv, (3, 1, 1), module.dim, module.dim * 2)
    return True



def _has_tiling_call_interceptors(model):
    """Tiling cannot preserve full-decoder or per-frame/tile hook semantics."""
    from ._causal_vae import _global_module_hooks_present
    if _global_module_hooks_present():
        return True
    decoder = getattr(model, "decoder", None)
    if not isinstance(decoder, torch.nn.Module):
        return True
    modules = (model, getattr(model, "conv2", None), *decoder.modules())
    for module in modules:
        if module is None:
            continue
        if (any(getattr(module, name, {}) for name in
                ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks"))
                or getattr(module, "_compiled_call_impl", None) is not None):
            return True
    return False


def supported_wan21(model, z, core):
    """Fail closed if the finite-receptive-field or temporal contract changes."""
    from .runtime import is_rdna2_device
    if (core <= 0 or not _wan_type(model, "WanVAE") or not isinstance(z, torch.Tensor)
            or z.ndim != 5 or z.shape[2] <= 1 or not z.is_cuda
            or z.dtype != torch.float16 or torch.is_grad_enabled()
            or not is_rdna2_device(z.device)):
        return False
    if _has_tiling_call_interceptors(model):
        return False
    decoder = model.decoder
    if (len(decoder.upsamples) != 15 or len(decoder.middle) != 3
            or len(decoder.head) != 3 or not callable(getattr(decoder, "run_up", None))
            or not _causal(model.conv2, (1, 1, 1))
            or not _causal(decoder.conv1, (3, 3, 3))
            or not _residual(decoder.middle[0]) or not _residual(decoder.middle[2])
            or not _wan_type(decoder.middle[1], "AttentionBlock")
            or not _norm(decoder.head[0])
            or not isinstance(decoder.head[1], torch.nn.SiLU)
            or not _causal(decoder.head[2], (3, 3, 3))):
        return False
    for index, layer in enumerate(decoder.upsamples):
        if index in (3, 7, 11):
            if not _resample(layer, "upsample3d" if index in (3, 7) else "upsample2d"):
                return False
        elif not _residual(layer):
            return False
    return True


class _CoreCollector:
    """Accept run_up's frame chunks and retain only the global output tensor."""

    def __init__(self, output, tile):
        self.output = output
        self.tile = tile
        self.time = 0
        self.chunks = 0

    def append(self, chunk):
        tile = self.tile
        top, bottom, left, right = tile.output_crop
        count = chunk.shape[2]
        expected_h, expected_w = tile.input_shape
        if (chunk.ndim != 5 or chunk.shape[0] != self.output.shape[0]
                or chunk.shape[1] != self.output.shape[1]
                or chunk.shape[3:] != (expected_h * SCALE, expected_w * SCALE)
                or count <= 0 or self.time + count > self.output.shape[2]):
            raise RuntimeError("Wan tail produced an unexpected chunk geometry")
        self.output[
            :, :, self.time:self.time + count,
            tile.core_top * SCALE:tile.core_bottom * SCALE,
            tile.core_left * SCALE:tile.core_right * SCALE,
        ].copy_(chunk[:, :, :, top:bottom, left:right])
        self.time += count
        self.chunks += 1


def decode_spatially_tiled(model, z, core, stats=None):
    """Execute the verified schedule. The caller checks supported_wan21 first.

    Kept device-independent to allow CPU tests of scheduling/cropping; the
    scoped production entry requires inference FP16 on the ROCm GPU.
    """
    from ._causal_vae import _comfy_run_every_op
    decoder = model.decoder
    n, _, latent_t, height, width = z.shape
    cache_slots = sum(isinstance(m, torch.nn.Conv3d)
                      and isinstance(getattr(m, "_padding", None), int)
                      and not isinstance(getattr(m, "_padding", None), bool)
                      for m in decoder.modules())
    if cache_slots < PREFIX_CACHE_SLOTS:
        raise RuntimeError("Wan decoder cache layout differs from the verified prefix")
    prefix_cache = [None] * cache_slots
    _comfy_run_every_op()
    latent = model.conv2(z)
    prefix = None
    for start, stop in temporal_chunks(latent_t):
        _comfy_run_every_op()
        x = latent[:, :, start:stop]
        cached = x[:, :, -2:]
        x = decoder.conv1(x, prefix_cache[0])
        prefix_cache[0] = cached
        index = [1]
        for layer in decoder.middle:
            x = layer(x, feat_cache=prefix_cache, feat_idx=index)
        for layer in decoder.upsamples[:3]:
            x = layer(x, feat_cache=prefix_cache, feat_idx=index)
        if index[0] != PREFIX_CACHE_SLOTS or x.shape[2:] != (stop-start, height, width):
            raise RuntimeError("Wan decoder prefix geometry or cache count changed")
        if prefix is None:
            prefix = torch.empty((n, x.shape[1], latent_t, height, width),
                                 dtype=x.dtype, device=x.device,
                                 memory_format=torch.channels_last_3d)
        prefix[:, :, start:stop].copy_(x)
        del x, cached
    # All prefix history and the complete conv2 output can now be released.
    del prefix_cache, latent
    output = torch.empty(
        (n, decoder.head[-1].out_channels, 4 * (latent_t - 1) + 1,
         height * SCALE, width * SCALE),
        dtype=z.dtype, device=z.device, memory_format=torch.channels_last_3d)
    tile_count = 0
    max_input_area = 0
    copied_chunks = 0
    for tile in spatial_tiles(height, width, core):
        tile_cache = [None] * cache_slots
        collector = _CoreCollector(output, tile)
        for start, stop in temporal_chunks(latent_t):
            _comfy_run_every_op()
            view = prefix[:, :, start:stop,
                          tile.input_top:tile.input_bottom,
                          tile.input_left:tile.input_right]
            decoder.run_up(3, [view], tile_cache, [PREFIX_CACHE_SLOTS], collector)
            del view
        if collector.time != output.shape[2]:
            raise RuntimeError("Wan tail produced an incorrect total frame count")
        copied_chunks += collector.chunks
        tile_count += 1
        th, tw = tile.input_shape
        max_input_area = max(max_input_area, th * tw)
        del tile_cache, collector
    if stats is not None:
        stats["spatial_tile_decode_calls"] = stats.get("spatial_tile_decode_calls", 0) + 1
        stats["spatial_tiles"] = stats.get("spatial_tiles", 0) + tile_count
        stats["spatial_tile_core"] = core
        stats["spatial_tile_halo"] = HALO
        stats["spatial_prefix_bytes_max"] = max(stats.get("spatial_prefix_bytes_max", 0),
                                               prefix.numel() * prefix.element_size())
        stats["spatial_tile_area_max"] = max(stats.get("spatial_tile_area_max", 0), max_input_area)
        stats["spatial_copied_chunks"] = stats.get("spatial_copied_chunks", 0) + copied_chunks
    return output
