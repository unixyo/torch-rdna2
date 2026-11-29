#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""One conservative CDF .999 quality calibration; run through the GPU guard."""
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_attention_v03 as bench
import torch
from torch_rdna2._loader import loader_metadata
from torch_rdna2.brick import BrickSparseConfig, make_brick_sparse_plan, brick_sparse_sage_attention, _raw_brick
from torch_rdna2.sdpa import flash_attention
from v02_sparse_capture_contract import validate_capture

path = ROOT / "results/e2e_v02/h3_capture24/h3_qkv.pt"
capture = torch.load(path, map_location="cpu", weights_only=True)
verified = validate_capture(capture)
source_schedule = verified["schedule"]
evaluation_schedule = {
    **source_schedule, "step_index": source_schedule["total_steps"] // 2,
    "block_index": source_schedule["total_blocks"] // 2,
}
config = BrickSparseConfig(mode="cdf", cdf_threshold=.999)
assert config.schedule.dense_reason(**evaluation_schedule) is None
metadata = loader_metadata()
with torch.no_grad():
    q, k, v = (capture[name].to("cuda") for name in ("q", "k", "v"))
    del capture
    plan = make_brick_sparse_plan(tuple(verified["video_grid"]), prefix_tokens=verified["prefix_tokens"], device=q.device)
    scale = verified["softmax_scale"]
    candidate, sparsity = _raw_brick(q, k, v, plan, config, scale, compute_sparsity=True)
    exact = flash_attention(q, k, v, scale=scale, prefer_v2=True).contiguous()
    full = bench.metrics(candidate, exact)
    del candidate
    guarded, info = brick_sparse_sage_attention(
        q, k, v, plan=plan, enabled=True, config=config, scale=scale,
        return_info=True, **evaluation_schedule,
    )
    result = {
        "schema": "torch_rdna2.brick_quality_calibration.v03",
        "quality_only": True, "speed_claim": None,
        "torch": torch.__version__, "hip": torch.version.hip,
        "binary_sha256": {"kernel": metadata["kernel_sha256"], "abi3": metadata["ext_sha256"]},
        "capture_sha256": bench._sha(path), "shape": list(q.shape), "dtype": str(q.dtype),
        "grid": verified["video_grid"], "prefix": verified["prefix_tokens"],
        "evaluation_only": True, "captured_schedule": source_schedule,
        "evaluation_schedule": evaluation_schedule,
        "production_schedule_policy": {
            "warmup_fraction": config.schedule.warmup_fraction,
            "boundary_blocks": config.schedule.boundary_blocks,
        },
        "cdf_threshold": .999, "actual_sparsity": sparsity,
        "candidate_full_vs_exact": full, "strict_quality": info,
        "returned_full_vs_exact": bench.metrics(guarded, exact),
        "decision": "eligible_for_further_e2e_validation" if info.get("quality_passed") else "strict_gate_rejected",
        "scope": "One verified captured layer, no full-video quality or timing claim.",
    }
    out = ROOT / "results/v03_brick_cdf999_calibration.json"
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)
    del guarded, exact, q, k, v, plan
torch.cuda.synchronize()
torch.cuda.empty_cache()
