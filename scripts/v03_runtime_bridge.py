# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Runtime-only v0.3 integration and independent RGB quality measurements."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import functools
import hashlib
import math
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

from v02_bench_common import ROOT
from torch_rdna2.comfy_gguf import _add_lora_, _discover_linear_classes, _lora_terms, UnsupportedGGUFContract


def validate_public_lora_contract():
    """CPU proof against the runtime's public calculate_weight API."""
    import comfy.lora
    classes = _discover_linear_classes()
    if not classes:
        raise RuntimeError("GGUF runtime has no loaded public Linear class")
    generator = torch.Generator().manual_seed(19283)
    weight = torch.randn((13, 32), generator=generator)
    up = torch.randn((13, 4), generator=generator).bfloat16()
    down = torch.randn((4, 32), generator=generator).bfloat16()
    activation = torch.randn((7, 32), generator=generator)
    patch = comfy.lora.load_lora(
        {"v03_probe.lora_A.weight": down, "v03_probe.lora_B.weight": up,
         "v03_probe.alpha": torch.tensor(2.0)},
        {"v03_probe": "weight"}, log_missing=False)["weight"]
    records = [(0.85, patch, 1.0, None, None)]
    class Metadata:
        patches = [(records, "weight")]
    terms = _lora_terms(Metadata(), (13, 32))
    expected_weight = comfy.lora.calculate_weight(records, weight.clone(), "weight", intermediate_dtype=torch.float32)
    expected = F.linear(activation, expected_weight)
    actual = _add_lora_(F.linear(activation, weight), activation, terms)
    relative = float((actual.double() - expected.double()).norm() / expected.double().norm())
    rejected = []
    for bad in ((0.85, patch, 0.9, None, None), (0.85, patch, 1.0, (0, 0, 1), None),
                (0.85, patch, 1.0, None, lambda x: x)):
        class InvalidMetadata:
            patches = [([bad], "weight")]
        try:
            _lora_terms(InvalidMetadata(), (13, 32))
        except UnsupportedGGUFContract:
            rejected.append(True)
        else:
            rejected.append(False)
    report = {"scope": "Independent CPU low-rank formula versus public runtime API",
              "adapter_type": type(patch).__module__ + "." + type(patch).__name__,
              "relative_error": relative, "max_abs": float((actual - expected).abs().max()),
              "unsupported_contracts_rejected": all(rejected),
              "rank": 4, "alpha": 2.0, "strength": 0.85,
              "passed": relative <= 1e-6 and all(rejected)}
    if not report["passed"]:
        raise RuntimeError("Public LoRA contract validation failed")
    return report


class RuntimeBridge:
    def __init__(self, state, *, workload, attention="none", use_gguf=True, use_fused_norm=True):
        import torch_rdna2 as rd
        import comfy.ops as ops
        self.rd, self.state, self.workload = rd, state, workload
        self.attention = attention
        self.stats = Counter()
        self.attention_shapes = Counter()
        self.reference_weight_dtypes = Counter()
        self._restores = []
        self._native_sdpa = F.scaled_dot_product_attention
        self.gguf = None
        self.lora_proof = None
        if workload == "h3" and use_gguf:
            from torch_rdna2.comfy_gguf import install_comfy_gguf_bridge
            self.lora_proof = validate_public_lora_contract()
            self.gguf = install_comfy_gguf_bridge(predicate=lambda: self.candidate_active)
        native_ops = ops.scaled_dot_product_attention
        wrappers = ((native_ops, self._reference_wrapper(native_ops)),
                    (self._native_sdpa, self._reference_wrapper(self._native_sdpa)))
        reference_targets = [(ops, "scaled_dot_product_attention", wrappers[0][1]),
                             (F, "scaled_dot_product_attention", wrappers[1][1])]
        for name, module in tuple(sys.modules.items()):
            if module is None or not name.startswith("comfy."):
                continue
            for key, value in tuple(vars(module).items()):
                for original, wrapped in wrappers:
                    if value is original and not any(owner is module and field == key
                                                      for owner, field, _ in reference_targets):
                        reference_targets.append((module, key, wrapped))
        for owner, key, value in reference_targets:
            self._patch(owner, key, value)
        self.stats["fp32_reference_public_aliases"] = len(reference_targets)
        for cls in _discover_linear_classes():
            native = getattr(cls, "get_weight", None)
            if not callable(native):
                continue
            @functools.wraps(native)
            def weight_reference(module, tensor, dtype, __native=native):
                if self.state.get("mode") != "dense_fp32" or self.state.get("stage") != "sampler":
                    return __native(module, tensor, dtype)
                before_dequant = getattr(module, "dequant_dtype", None)
                before_patch = getattr(module, "patch_dtype", None)
                try:
                    module.dequant_dtype = torch.float32
                    module.patch_dtype = torch.float32
                    self.stats["fp32_weight_reference"] += 1
                    result = __native(module, tensor, dtype)
                    quant = getattr(getattr(tensor, "tensor_type", None), "name", None)
                    actual_dtype = str(result.dtype) if isinstance(result, torch.Tensor) else type(result).__name__
                    shape = tuple(result.shape) if isinstance(result, torch.Tensor) else ()
                    self.reference_weight_dtypes[(str(dtype), actual_dtype, shape, quant or "native")] += 1
                    if isinstance(result, torch.Tensor) and result.ndim == 2 and quant in ("Q4_0", "Q4_K", "Q5_K", "Q8_0"):
                        self.stats["fp32_weight_reference_quantized_matrix"] += 1
                        self.stats["fp32_weight_reference_returned_" + str(result.dtype)] += 1
                    return result
                finally:
                    module.dequant_dtype = before_dequant
                    module.patch_dtype = before_patch
            self._patch(cls, "get_weight", weight_reference)
        if use_fused_norm:
            self._install_fused_norm()

    @property
    def candidate_active(self):
        return self.state.get("mode") == "candidate" and self.state.get("stage") == "sampler"

    def _patch(self, owner, name, value):
        self._restores.append((owner, name, getattr(owner, name)))
        setattr(owner, name, value)

    def _reference_wrapper(self, native):
        @functools.wraps(native)
        def invoke(q, k, v, *args, **kwargs):
            if self.state.get("stage") == "sampler":
                source = getattr(native, "__module__", "unknown")
                key = (source, tuple(q.shape), tuple(k.shape), tuple(v.shape), str(q.dtype))
                self.attention_shapes[key] += 1
            if self.state.get("mode") != "dense_fp32" or self.state.get("stage") not in ("sampler", "decode"):
                return native(q, k, v, *args, **kwargs)
            mask = args[0] if args else kwargs.get("attn_mask")
            dropout = args[1] if len(args) > 1 else kwargs.get("dropout_p", 0.0)
            causal = args[2] if len(args) > 2 else kwargs.get("is_causal", False)
            scale = kwargs.get("scale")
            gqa = kwargs.get("enable_gqa", False)
            if (q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or dropout or causal or gqa or mask is not None
                    or q.shape[:2] != k.shape[:2] or q.shape[:2] != v.shape[:2]
                    or q.shape[-1] != k.shape[-1] or q.shape[-1] != v.shape[-1]
                    or k.shape[-2] != v.shape[-2]):
                self.stats["fp32_attention_reference_fallback"] += 1
                return native(q, k, v, *args, **kwargs)
            from torch.nn.attention import SDPBackend, sdpa_kernel
            output = torch.empty_like(q)
            kf, vf = k.float(), v.float()
            # Bound dense score memory for long H3 attention without changing
            # any K/V topology or normalizing independently over K chunks.
            chunk = max(1, min(256, (256 * 1024 * 1024) // max(4 * q.shape[0] * q.shape[1] * k.shape[-2], 1)))
            with torch.autocast(device_type=q.device.type, enabled=False), sdpa_kernel(SDPBackend.MATH):
                for start in range(0, q.shape[-2], chunk):
                    output[..., start:start + chunk, :] = self._native_sdpa(
                        q[..., start:start + chunk, :].float(), kf, vf,
                        dropout_p=0.0, is_causal=False, scale=scale).to(q.dtype)
            self.stats["fp32_attention_reference"] += 1
            return output
        return invoke

    def _install_fused_norm(self):
        try:
            import comfy_kitchen
            from torch_rdna2.fused import head_rmsnorm_rope, head_rmsnorm_rope_
        except (ImportError, AttributeError):
            self.stats["fused_norm_unavailable"] += 1
            return

        def make_wrapper(native, inplace, operation):
            @functools.wraps(native)
            def fused(q, k, freqs_cis, q_scale, k_scale=None, epsilon=1e-6, rot_dim=0):
                if not self.candidate_active:
                    return native(q, k, freqs_cis, q_scale, k_scale, epsilon, rot_dim)
                if (q.device.type != "cuda" or q.ndim != 4 or k.shape != q.shape
                        or q.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                        or k.dtype != q.dtype or freqs_cis.dtype != torch.float32 or k_scale is None
                        or q.shape[-1] not in (64, 128, 256)):
                    self.stats["fused_norm_fallback"] += 1
                    return native(q, k, freqs_cis, q_scale, k_scale, epsilon, rot_dim)
                result = operation(q, k, freqs_cis, q_scale, k_scale,
                                   eps=epsilon, rot_dim=rot_dim or q.shape[-1])
                self.stats["fused_norm"] += 1
                self.stats["fused_norm_inplace" if inplace else "fused_norm_out_of_place"] += 1
                # H3's public in-place wrapper returns the original Q/K objects.
                # Anima's functional wrapper must return copies without mutation.
                return (q, k) if inplace else result
            return fused

        alias_count = 0
        for name, inplace, operation in (
                ("rms_rope_split_half_", True, head_rmsnorm_rope_),
                ("rms_rope_split_half", False, head_rmsnorm_rope)):
            native = getattr(comfy_kitchen, name, None)
            if not callable(native):
                continue
            fused = make_wrapper(native, inplace, operation)
            targets = []
            for module_name, module in tuple(sys.modules.items()):
                if module is None or not (module_name == "comfy_kitchen" or module_name.startswith("comfy.") or module_name.startswith("comfy_kitchen.")):
                    continue
                for key, value in tuple(vars(module).items()):
                    if value is native:
                        targets.append((module, key))
            for module, key in targets:
                self._patch(module, key, fused)
            alias_count += len(targets)
        self.stats["fused_norm_public_aliases"] = alias_count
        if not alias_count:
            self.stats["fused_norm_public_wrapper_missing"] += 1

    def reset(self):
        permanent = {k: v for k, v in self.stats.items() if k in ("fused_norm_unavailable", "fused_norm_public_wrapper_missing", "fused_norm_public_aliases", "fp32_reference_public_aliases")}
        self.stats.clear()
        self.attention_shapes.clear()
        self.reference_weight_dtypes.clear()
        self.stats.update(permanent)
        if self.gguf is not None:
            self.gguf.reset_stats()

    @contextmanager
    def attention_context(self):
        mode = self.state.get("mode")
        if mode not in ("baseline", "candidate"):
            yield
            return
        with self.rd.comfy_bridge(
                enable_sdpa=True, sdpa_allow_bf16_fp32=True,
                sdpa_approx=self.attention if mode == "candidate" else "none",
                patch_backend_priority=True, evict_on_unload=True,
                conv_t1_3d=self.state.get("stage") == "decode", miopen_guards="ignore"):
            yield

    def status(self):
        return {"runtime": dict(self.stats),
                "attention_shapes": [
                    {"entrypoint_module": key[0], "q": list(key[1]), "k": list(key[2]),
                     "v": list(key[3]), "dtype": key[4], "observations": count}
                    for key, count in sorted(self.attention_shapes.items())],
                "attention_shape_note": "Public entrypoint observations may include nested wrappers; dispatch counters count kernels separately.",
                "reference_weight_observations": [
                    {"requested_dtype": key[0], "returned_dtype": key[1], "shape": list(key[2]),
                     "quant_type": key[3], "calls": count}
                    for key, count in sorted(self.reference_weight_dtypes.items())],
                "reference_precision_scope": "FP32 GGUF intermediate dequant/patch and FP32 dense SDPA only. Returned weight dtype and all other native model dtypes are observed, not assumed FP32.",
                "gguf": None if self.gguf is None else self.gguf.status(),
                "lora_public_contract": self.lora_proof}

    def remove(self):
        if self.gguf is not None:
            self.gguf.remove()
        for owner, name, original in reversed(self._restores):
            setattr(owner, name, original)
        self._restores.clear()


def save_float_rgb(path, frames):
    """Persist decoded float RGB before lossy video encoding, frame by frame."""
    if frames.ndim != 4 or frames.shape[-1] not in (3, 4):
        raise ValueError("expected frame,height,width,RGB[A] tensor")
    shape = (*frames.shape[:-1], 3)
    mapped = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)
    digest = hashlib.sha256()
    finite = True
    minimum, maximum = math.inf, -math.inf
    for index, frame in enumerate(frames):
        value = frame[..., :3].detach().float().contiguous().cpu().numpy()
        mapped[index] = value
        digest.update(value.tobytes())
        finite = finite and bool(np.isfinite(value).all())
        minimum, maximum = min(minimum, float(value.min())), max(maximum, float(value.max()))
    mapped.flush()
    del mapped
    return {"shape": list(shape), "finite": finite, "minimum": minimum, "maximum": maximum,
            "float_rgb_sha256": digest.hexdigest(), "raw_file": str(Path(path).relative_to(ROOT))}


def compare_float_rgb(candidate_path, reference_path):
    """Per-frame peak=1 RGB PSNR and 11x11 Gaussian SSIM, population covariance."""
    from scipy.ndimage import gaussian_filter
    candidate = np.load(candidate_path, mmap_mode="r")
    reference = np.load(reference_path, mmap_mode="r")
    if candidate.shape != reference.shape or candidate.ndim != 4:
        raise ValueError("frame comparison geometry mismatch")
    scores = []
    for i in range(candidate.shape[0]):
        a, b = np.asarray(candidate[i], dtype=np.float64), np.asarray(reference[i], dtype=np.float64)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("nonfinite decoded RGB")
        delta = a - b
        mse = float(np.mean(delta * delta))
        kw = {"sigma": (1.5, 1.5, 0), "truncate": 10.0 / 3.0, "mode": "reflect"}
        ma, mb = gaussian_filter(a, **kw), gaussian_filter(b, **kw)
        va = gaussian_filter(a * a, **kw) - ma * ma
        vb = gaussian_filter(b * b, **kw) - mb * mb
        cov = gaussian_filter(a * b, **kw) - ma * mb
        image_ssim = ((2 * ma * mb + 0.01 ** 2) * (2 * cov + 0.03 ** 2)
                      / ((ma * ma + mb * mb + 0.01 ** 2) * (va + vb + 0.03 ** 2)))
        score = float(np.mean(image_ssim[5:-5, 5:-5, :]))
        scores.append({"frame": i, "mse": mse,
                       "psnr_db": 300.0 if mse == 0 else -10 * math.log10(mse), "ssim": score})
    all_mse = float(np.mean([v["mse"] for v in scores]))
    return {"frames": scores, "frame_count": len(scores),
            "psnr_from_all_frame_mse_db": 300.0 if all_mse == 0 else -10 * math.log10(all_mse),
            "minimum_frame_psnr_db": min(v["psnr_db"] for v in scores),
            "mean_frame_ssim": float(np.mean([v["ssim"] for v in scores])),
            "minimum_frame_ssim": min(v["ssim"] for v in scores),
            "definition": "Decoded float RGB peak1; SSIM Gaussian11 sigma1.5, population covariance, crop5, mean over RGB channels. No codec, resize, alignment or frame selection."}
