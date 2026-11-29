#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Read-only installed-PyTorch CPU MATH SDPA semantic probe."""
import json
import sys
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
ROOT = Path(__file__).resolve().parent.parent
torch.manual_seed(604)
rows = []
for qdtype in (torch.float16, torch.bfloat16, torch.float32):
    q = torch.randn(1, 2, 4, 64, dtype=qdtype)
    k, v = torch.randn_like(q), torch.randn_like(q)
    for mdtype in (torch.bool, torch.float16, torch.bfloat16, torch.float32, torch.float64):
        for causal in (False, True):
            mask = torch.ones(4, 4, dtype=mdtype) if mdtype == torch.bool else torch.zeros(4, 4, dtype=mdtype)
            row = {"q_dtype": str(qdtype), "mask_dtype": str(mdtype), "causal": causal}
            try:
                with sdpa_kernel(SDPBackend.MATH):
                    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
                row.update(ok=True, finite=bool(torch.isfinite(out).all()))
            except Exception as e:
                row.update(ok=False, error=str(e))
            rows.append(row)
q = torch.zeros(1, 1, 4, 64, dtype=torch.float16)
v = torch.ones_like(q)
sentinels = []
for val in (float("-inf"), -torch.finfo(torch.float32).max, -1e38, 1e38, torch.finfo(torch.float32).max):
    mask = torch.full((4, 4), val, dtype=torch.float32)
    with sdpa_kernel(SDPBackend.MATH):
        out = F.scaled_dot_product_attention(q, q, v, attn_mask=mask)
    sentinels.append({"bias": val, "mean": float(out.mean()), "all_finite": bool(torch.isfinite(out).all())})
result = {"torch": torch.__version__, "device": "cpu", "gpu_visibility_disabled": True,
          "matrix": rows, "finite_sentinel_cases": sentinels}
path = ROOT / "results" / ("masked_api_cpu_semantics_" + torch.__version__.split("+")[0] + ".json")
path.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
