#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Read-only real H3/Anima generation, paired timing and decoded RGB quality.

Run only through run_guarded_v03.py. The external runtime is imported as a
dependency. All workflow inputs are copies and all outputs/cache remain local
to this repository. Runtime API contracts are observed; no dependency implementation code is copied.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import signal
import statistics
import sys
import threading
import time
import traceback
import urllib.request

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
from v02_bench_common import binary_proof, target_path
from v02_local_runtime import assert_port_available, require_owned_listener

PRIVATE = re.compile(r"/(?:home|mnt|Users)/[^\s\"']+")


def sanitized(value):
    if isinstance(value, str):
        value = value.replace(str(ROOT) + "/", "")
        return PRIVATE.sub(lambda m: "external/" + Path(m.group(0)).name, value)
    if isinstance(value, dict):
        return {str(k): sanitized(v) for k, v in list(value.items())}
    if isinstance(value, (tuple, list)):
        return [sanitized(v) for v in value]
    return value


def save(path, data):
    # Atomic replacement keeps the last complete evidence even after OOM/timeout.
    temporary = path.with_name(path.name + "." + str(threading.get_ident()) + ".tmp")
    temporary.write_text(json.dumps(sanitized(data), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def source_proof():
    sources = set()
    for folder in ("python/torch_rdna2", "csrc"):
        for path in (ROOT / folder).rglob("*"):
            if path.is_file() and path.suffix in (".py", ".cpp", ".c", ".cc", ".cxx", ".h", ".hpp", ".hip", ".cu", ".cuh", ".inc"):
                sources.add(path)
    for relative in ("scripts/run_comfy_e2e_v03.py", "scripts/v03_runtime_bridge.py",
                     "scripts/run_guarded_v03.py", "scripts/v02_bench_common.py",
                     "scripts/v02_local_runtime.py", "scripts/v02_runtime_observer.py"):
        sources.add(ROOT / relative)
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(sources)}


def execution_proof():
    proof = {"binary_sha256": binary_proof(), "source_sha256": source_proof()}
    for relative in ("results/build_manifest.json", "results/frozen_manifest_v03.json"):
        path = ROOT / relative
        if path.is_file():
            proof[Path(relative).name + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return proof


def semantic_graph_sha256(graph):
    semantic = json.loads(json.dumps(graph))
    for node in semantic.values():
        if node.get("class_type") in ("SaveImage", "SaveVideo", "SaveLatent"):
            node["inputs"].pop("filename_prefix", None)
    return hashlib.sha256(json.dumps(semantic, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def workflow_contract(graph, workload):
    if workload == "h3":
        settings = {"width": graph["4"]["inputs"]["width"],
                    "height": graph["4"]["inputs"]["height"],
                    "frames": graph["4"]["inputs"]["length"],
                    "steps": graph["8"]["inputs"]["steps"],
                    "seed": graph["5"]["inputs"]["noise_seed"],
                    "sampler": graph["7"]["inputs"]["sampler_name"],
                    "scheduler": graph["8"]["inputs"]["scheduler"],
                    "lora_name": graph["14"]["inputs"]["lora_name"],
                    "lora_strength": graph["14"]["inputs"]["strength_model"],
                    "quantized_model": graph["1"]["inputs"]["unet_name"],
                    "dequant_dtype": graph["1"]["inputs"]["dequant_dtype"],
                    "patch_dtype": graph["1"]["inputs"]["patch_dtype"],
                    "input_image": graph["20"]["inputs"]["image"]}
        links = (graph["14"]["inputs"]["model"] == ["1", 0] and
                 graph["21"]["inputs"]["model"] == ["14", 0] and
                 graph["6"]["inputs"]["model"] == ["21", 0] and
                 graph["8"]["inputs"]["model"] == ["21", 0])
        production = (settings["width"], settings["height"], settings["frames"],
                      settings["steps"], settings["seed"], settings["sampler"],
                      settings["scheduler"], settings["lora_strength"]) == (
                      640, 640, 124, 4, 42, "euler", "simple", 0.85) and links
        production = production and settings["quantized_model"] == "minimax_h3_fl2va_pruned_fp8_Q4_0.gguf"
        production = production and settings["lora_name"] == "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
        production = production and settings["dequant_dtype"] == "bfloat16" and settings["patch_dtype"] == "default"
        if not links:
            raise ValueError("H3 model/LoRA/sigma-shift graph linkage differs from production")
        return {"production_target": production, "settings": settings,
                "lora_graph_linkage_preserved": links,
                "expected_tokens": {"prefix_tokens": 1400, "video_grid": [37, 20, 20],
                                    "sequence": 16200, "heads": 56, "head_dim": 128},
                "token_layout_scope": "Prior capture24 proves prefix/grid/order; this runner preserves topology and records live attention shapes without re-inferring token lineage.",
                "layout_evidence": {"path": "results/e2e_v02/h3_capture24/capture.json",
                    "sha256": "5491ed0f488cc7bf49535821e31e01bc1d0896dbe9c69750992276edaaeb83a6"}}
    settings = {"width": graph["6"]["inputs"]["width"], "height": graph["6"]["inputs"]["height"],
                "batch": graph["6"]["inputs"]["batch_size"], "steps": graph["7"]["inputs"]["steps"],
                "seed": graph["7"]["inputs"]["seed"], "cfg": graph["7"]["inputs"]["cfg"],
                "sampler": graph["7"]["inputs"]["sampler_name"],
                "scheduler": graph["7"]["inputs"]["scheduler"],
                "model": graph["1"]["inputs"]["unet_name"]}
    production = tuple(settings[k] for k in ("width", "height", "batch", "steps", "seed", "cfg", "sampler", "scheduler")) == (
        1024, 1024, 1, 30, 20261107, 4.0, "euler", "simple") and settings["model"] == "anima-base-v1.0.safetensors"
    return {"production_target": production, "settings": settings}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", choices=("h3", "anima"), required=True)
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--workflow", type=Path)
    parser.add_argument("--extra-model-paths", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8493)
    parser.add_argument("--modes", default="warm_baseline,warm_candidate,baseline,candidate,candidate,baseline,dense_fp32")
    parser.add_argument("--attention", default="none", choices=("none", "sage_v3", "sage_v35"))
    parser.add_argument("--no-gguf", action="store_true")
    parser.add_argument("--no-fused-norm", action="store_true")
    parser.add_argument("--require-fused-norm", action="store_true")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--timeout-per-prompt", type=int, default=2400)
    args = parser.parse_args()
    modes = args.modes.split(",")
    valid = {"baseline", "candidate", "dense_fp32", "native", "warm_baseline", "warm_candidate"}
    if not modes or any(mode not in valid for mode in modes):
        parser.error("unknown execution mode")
    out = target_path(args.out)
    if out.exists() and any(out.iterdir()):
        parser.error("output must be new/empty to preserve prior evidence")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("input", "images", "temp", "user", "raw_rgb"):
        (out / name).mkdir(exist_ok=True)
    lab = args.lab.resolve()
    runtime = (args.runtime or lab / "runtime/ComfyUI").resolve()
    workflow = args.workflow or lab / "workflows" / (
        "h3_face_crop_square640_standard4_124f_api.json" if args.workload == "h3" else "anima_t2i_1024_api.json")
    workflow_bytes = workflow.read_bytes()
    graph = json.loads(workflow_bytes)
    original_semantic_sha256 = semantic_graph_sha256(graph)
    if args.workload == "h3":
        if graph["4"]["inputs"]["width"] != 640 or graph["4"]["inputs"]["height"] != 640 or graph["4"]["inputs"]["length"] != 124:
            raise ValueError("H3 production proof requires original640x640x124f geometry")
        source = runtime / "input" / graph["20"]["inputs"]["image"]
        shutil.copyfile(source, out / "input" / source.name)
        graph["23"]["inputs"]["filename_prefix"] = "latents/h3_v03"
        save_node = "12"
        if args.steps is not None:
            graph["8"]["inputs"]["steps"] = args.steps
        if args.seed is not None:
            graph["5"]["inputs"]["noise_seed"] = args.seed
        steps = int(graph["8"]["inputs"]["steps"])
        seed = int(graph["5"]["inputs"]["noise_seed"])
        available = next((int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
                          if line.startswith("MemAvailable:")), 0)
        if available < 24 * 2 ** 30:
            raise RuntimeError("H3 run requires24GiB MemAvailable under the existing contract")
    else:
        if (graph["6"]["inputs"]["width"], graph["6"]["inputs"]["height"]) != (1024, 1024):
            raise ValueError("Anima production proof requires original1024x1024 geometry")
        if args.steps is not None:
            graph["7"]["inputs"]["steps"] = args.steps
        if args.seed is not None:
            graph["7"]["inputs"]["seed"] = args.seed
        steps = int(graph["7"]["inputs"]["steps"])
        seed = int(graph["7"]["inputs"]["seed"])
        save_node = "9"
    assert_port_available(args.port)
    proof = binary_proof()
    complete_proof = execution_proof()
    contract = workflow_contract(graph, args.workload)
    state = {"mode": None, "stage": None, "run_index": None, "run": {}, "runs": [],
             "ok": True, "bridge": None, "current_error": None}
    save(out / "case.json", {"schema": 3, "workload": args.workload, "steps": steps, "seed": seed,
         "modes": modes, "graph": graph, "binary_sha256": proof, "attention": args.attention,
         "execution_proof": complete_proof, "workflow_contract": contract,
         "workflow_file_sha256": hashlib.sha256(workflow_bytes).hexdigest(),
         "copied_input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((out / "input").iterdir()) if p.is_file()},
         "original_semantic_sha256": original_semantic_sha256,
         "effective_semantic_sha256": semantic_graph_sha256(graph),
         "explicit_steps_override": args.steps, "explicit_seed_override": args.seed,
         "cache_policy": "none: identical full workflow execution for every prompt",
         "timing_scope": {"sampler": "Synchronized sampler call including model loading/bridge context, excluding preceding zombie eviction and following CPU checkpoint",
                          "decode": "Synchronized VAE node call, excluding following float RGB persistence",
                          "request": "Full workflow HTTP wall time including input/encoder, checkpoint and RGB instrumentation, and final encoding"},
         "baseline_definition": "Current final binary exact-topology Flash bridge, original eager GGUF Linear",
         "candidate_definition": "Final Flash/Sage bridge, packed GGUF plus additive FP32 LoRA where supported, fused RMS/RoPE where observed",
         "dense_fp32_definition": "Original topology and LoRA; FP32 GGUF intermediate dequant/patch plus chunked FP32 dense SDPA. Returned weights and other model operations retain native dtypes, recorded by observations. This is not an entirely FP32 model.",
         "historical_v02_h3_seconds": {"sampler": 306.1823073639971, "request": 342.2690909340017},
         "historical_note": "Historical instrumented smoke is contextual only; paired speedup uses measured baseline/candidate arms below."})

    sys.path[:0] = [str(ROOT / "python"), str(lab / "runtime_shims"), str(runtime)]
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", HIP_VISIBLE_DEVICES="0")
    if args.workload == "h3":
        os.environ.update(H3_LAB_TE_GPU="1", H3_LAB_PROFILE_NODES="0")
    import torch
    import torch_rdna2 as rd
    from v02_runtime_observer import tensor_args, wrap_descriptor
    from v03_runtime_bridge import RuntimeBridge, compare_float_rgb, save_float_rgb
    restores = []

    def wrap(owner, name, around):
        restores.append((owner, name, inspect.getattr_static(owner, name)))
        return wrap_descriptor(owner, name, around)

    def instrument():
        import nodes
        bridge = RuntimeBridge(state, workload=args.workload, attention=args.attention,
                               use_gguf=not args.no_gguf, use_fused_norm=not args.no_fused_norm)
        state["bridge"] = bridge
        sampler = nodes.NODE_CLASS_MAPPINGS["SamplerCustomAdvanced"] if args.workload == "h3" else nodes.KSampler
        sample_name = getattr(sampler, "FUNCTION", "sample")

        def sample(raw, aa, kw):
            state["stage"] = "sampler"
            row = state["run"]
            # Evict the preceding encoder before either timing arm. Do not
            # include asymmetric zombie-model eviction in GEMM speed claims.
            row["eviction"] = rd.evict_zombie_vram(aggressive=True)
            bridge.reset()
            rd.sdpa.reset_dispatch_stats()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            begin = time.perf_counter()
            try:
                with bridge.attention_context():
                    value = raw(*aa, **kw)
                torch.cuda.synchronize()
                row["sampler_wall_s"] = time.perf_counter() - begin
                row["sampler_peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 1048576
                row["sampler_dispatch"] = rd.sdpa.dispatch_stats()
                row["sampler_bridge"] = bridge.status()
                components = {}
                metadata = []
                for name, tensor in tensor_args(value, "output"):
                    if tensor.numel() == 0:
                        continue
                    cpu = tensor.detach().contiguous().cpu()
                    components[name] = cpu
                    metadata.append({"name": name, "shape": list(cpu.shape), "dtype": str(cpu.dtype),
                                     "finite": bool(torch.isfinite(cpu).all()),
                                     "sha256": hashlib.sha256(cpu.view(torch.uint8).numpy().tobytes()).hexdigest()})
                row["sampler_tensors"] = metadata
                if not metadata or not all(item["finite"] for item in metadata):
                    raise RuntimeError("missing/nonfinite sampler tensor components")
                path = out / ("sampler_" + str(state["run_index"]).zfill(2) + ".pt")
                torch.save({"tensors": components, "metadata": metadata}, path)
                row["sampler_checkpoint"] = str(path.relative_to(ROOT))
                del components
                return value
            except Exception as exc:
                row["sampler_error"] = {"type": type(exc).__name__, "error": str(exc)}
                row["sampler_elapsed_before_failure_s"] = time.perf_counter() - begin
                row["sampler_dispatch"] = rd.sdpa.dispatch_stats()
                row["sampler_bridge"] = bridge.status()
                raise
            finally:
                save(out / "runs.json", state["runs"])
                state["stage"] = None
        wrap(sampler, sample_name, sample)
        decode = nodes.NODE_CLASS_MAPPINGS["VAEDecodeTiled"] if args.workload == "h3" else nodes.VAEDecode
        decode_name = getattr(decode, "FUNCTION", "decode")

        def decoded(raw, aa, kw):
            state["stage"] = "decode"
            row = state["run"]
            torch.cuda.synchronize()
            begin = time.perf_counter()
            try:
                with bridge.attention_context():
                    value = raw(*aa, **kw)
                torch.cuda.synchronize()
                row["decode_wall_s"] = time.perf_counter() - begin
                candidates = {id(t): t for _, t in tensor_args(value, "output")
                              if t.ndim == 4 and t.shape[-1] in (3, 4)}
                if len(candidates) != 1:
                    raise RuntimeError("ambiguous/missing decoded RGB tensor")
                frames = next(iter(candidates.values()))
                expected = (124, 640, 640, 3) if args.workload == "h3" else (1, 1024, 1024, 3)
                if (*frames.shape[:-1], 3) != expected:
                    raise RuntimeError("decoded geometry differs from requested complete workflow")
                file = out / "raw_rgb" / (str(state["run_index"]).zfill(2) + "_" + state["mode"] + ".npy")
                row["decoded_rgb"] = save_float_rgb(file, frames)
                row["bridge_after_decode"] = bridge.status()
                if not row["decoded_rgb"]["finite"]:
                    raise RuntimeError("nonfinite decoded RGB")
                return value
            except Exception as exc:
                row["decode_error"] = {"type": type(exc).__name__, "error": str(exc)}
                row["decode_elapsed_before_failure_s"] = time.perf_counter() - begin
                row["bridge_after_decode"] = bridge.status()
                raise
            finally:
                save(out / "runs.json", state["runs"])
                state["stage"] = None
        wrap(decode, decode_name, decoded)
        save(out / "integration.json", {"lora_public_contract": bridge.lora_proof,
                                      "bridge": bridge.status(), "sampler_class": sampler.__name__,
                                      "sampler_function": sample_name, "decode_class": decode.__name__})

    def request(path, payload=None):
        require_owned_listener(args.port)
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request("http://127.0.0.1:" + str(args.port) + path, data=data,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as response:
            return json.load(response)

    def collect_files(index, mode):
        token = args.workload + "_" + str(index).zfill(2) + "_" + mode
        result = []
        for file in (out / "images").rglob("*"):
            if file.is_file() and token in file.name:
                digest = hashlib.sha256()
                with file.open("rb") as stream:
                    for block in iter(lambda: stream.read(1 << 20), b""):
                        digest.update(block)
                result.append({"file": str(file.relative_to(ROOT)), "bytes": file.stat().st_size,
                               "sha256": digest.hexdigest()})
        return result

    def summarize():
        measured = [row for row in state["runs"] if row["success"] and not row["warmup"]]
        pairs = []
        timing_rows = [r for r in measured if r["mode"] in ("baseline", "candidate")]
        for index in range(0, len(timing_rows) - 3, 4):
            block = timing_rows[index:index + 4]
            order = [r["mode"] for r in block]
            if order not in (["baseline", "candidate", "candidate", "baseline"],
                             ["candidate", "baseline", "baseline", "candidate"]):
                continue
            result = {}
            for key in ("sampler_wall_s", "decode_wall_s", "request_wall_s"):
                a = statistics.median(r[key] for r in block if r["mode"] == "baseline")
                b = statistics.median(r[key] for r in block if r["mode"] == "candidate")
                result[key] = {"baseline_median_s": a, "candidate_median_s": b, "speedup": a / b}
            pairs.append({"indices": [r["index"] for r in block], "order": order, "metrics": result})
        reference = next((row for row in measured if row["mode"] == "dense_fp32"), None)
        comparisons = []
        if reference is not None:
            ref_file = ROOT / reference["decoded_rgb"]["raw_file"]
            for row in measured:
                if row["mode"] not in ("candidate", "baseline"):
                    continue
                metrics = compare_float_rgb(ROOT / row["decoded_rgb"]["raw_file"], ref_file)
                metrics.update(candidate_run_index=row["index"], reference_run_index=reference["index"],
                    candidate_float_rgb_sha256=row["decoded_rgb"]["float_rgb_sha256"],
                    reference_float_rgb_sha256=reference["decoded_rgb"]["float_rgb_sha256"],
                    reference_precision_scope="FP32 GGUF intermediate dequant/patch plus chunked FP32 dense SDPA; all other operations and returned weights use observed native model dtypes.")
                file = out / ("quality_" + str(row["index"]).zfill(2) + "_vs_dense_fp32.json")
                save(file, metrics)
                comparisons.append({"run_index": row["index"], "mode": row["mode"],
                    "reference_index": reference["index"], "file": str(file.relative_to(ROOT)),
                    **{key: value for key, value in metrics.items() if key != "frames"}})
        unchanged = binary_proof() == proof
        execution_unchanged = execution_proof() == complete_proof
        record = {"schema": 3, "workload": args.workload,
                  "all_success": state["ok"] and all(row["success"] for row in state["runs"]) and len(state["runs"]) == len(modes),
                  "production_target": contract["production_target"],
                  "workflow_semantics_preserved": semantic_graph_sha256(graph) == original_semantic_sha256,
                  "binary_sha256": proof, "binaries_unchanged": unchanged,
                  "source_and_build_proof_unchanged": execution_unchanged,
                  "completed_runs": sum(row["success"] for row in state["runs"]),
                  "requested_runs": len(modes), "pairs": pairs,
                  "dense_fp32_reference_completed": reference is not None,
                  "reference_precision_scope": "FP32 GGUF intermediate dequant/patch plus chunked FP32 dense SDPA; other operations and returned weights use observed native model dtypes.",
                  "rgb_quality": comparisons,
                  "repeat_rgb_bitwise": {mode: len({r["decoded_rgb"]["float_rgb_sha256"] for r in measured if r["mode"] == mode}) == 1
                                        for mode in {r["mode"] for r in measured}},
                  "scope": "Full real generation; quality metrics describe this fixed prompt/seed and are not a universal image/video quality guarantee."}
        save(out / "summary.json", record)
        if not unchanged or not execution_unchanged:
            raise RuntimeError("frozen binary/source/build proof changed during E2E")
        return record

    def client():
        try:
            for _ in range(240):
                try:
                    request("/system_stats")
                    break
                except (OSError, ValueError):
                    time.sleep(1)
            else:
                raise TimeoutError("local runtime startup")
            instrument()
            for index, mode in enumerate(modes):
                effective = mode.removeprefix("warm_")
                row = {"index": index, "mode": effective, "warmup": mode.startswith("warm_"), "success": False,
                       "production_target": contract["production_target"], "attention": args.attention,
                       "execution_proof_before": execution_proof(),
                       "torch": str(torch.__version__), "hip": str(torch.version.hip)}
                state.update(mode=effective, run_index=index, run=row)
                state["runs"].append(row)
                save(out / "runs.json", state["runs"])
                if row["execution_proof_before"] != complete_proof:
                    raise RuntimeError("binary/source/build proof changed before the next arm")
                current = json.loads(json.dumps(graph))
                current[save_node]["inputs"]["filename_prefix"] = args.workload + "_" + str(index).zfill(2) + "_" + effective
                if args.workload == "h3":
                    current["23"]["inputs"]["filename_prefix"] = "latents/h3_" + str(index).zfill(2) + "_" + effective
                row["semantic_graph_sha256"] = semantic_graph_sha256(current)
                row["request_started_unix"] = time.time()
                start = time.perf_counter()
                prompt_id = request("/prompt", {"prompt": current, "client_id": "torch-rdna2-v03"})["prompt_id"]
                row["prompt_id"] = prompt_id
                save(out / "runs.json", state["runs"])
                deadline = time.monotonic() + args.timeout_per_prompt
                while time.monotonic() < deadline:
                    history = request("/history/" + prompt_id)
                    if prompt_id in history:
                        break
                    time.sleep(0.25)
                else:
                    raise TimeoutError("generation prompt timed out")
                row["request_wall_s"] = time.perf_counter() - start
                row["native_workflow_success"] = history[prompt_id]["status"]["status_str"] == "success"
                row["output_files"] = collect_files(index, effective)
                row["execution_proof_after"] = execution_proof()
                row["execution_proof_unchanged"] = row["execution_proof_before"] == row["execution_proof_after"]
                if not row["native_workflow_success"]:
                    # Retain error identity/message, omitting dependency traceback source.
                    row["runtime_errors"] = [
                        {"event": item[0],
                         **{key: item[1][key] for key in ("node_id", "node_type", "exception_type", "exception_message")
                            if isinstance(item[1], dict) and key in item[1]}}
                        for item in history[prompt_id]["status"].get("messages", [])
                        if len(item) >= 2 and item[0] == "execution_error"]
                save(out / "runs.json", state["runs"])
                if not row["native_workflow_success"]:
                    raise RuntimeError("native workflow reported failure; see retained runtime_errors")
                if not row["execution_proof_unchanged"]:
                    raise RuntimeError("binary/source/build proof changed during an execution arm")
                if not row.get("sampler_tensors") or not row.get("decoded_rgb"):
                    raise RuntimeError("workflow reused cached output instead of executing measured nodes")
                if effective in ("baseline", "candidate") and row["sampler_dispatch"].get("fwd", 0) == 0:
                    raise RuntimeError("complete generation had zero accelerated attention calls")
                if effective == "candidate" and args.workload == "h3" and not args.no_gguf:
                    stats = row["sampler_bridge"].get("gguf", {}).get("stats", {})
                    if stats.get("fused", 0) == 0 or stats.get("lora_fused", 0) == 0:
                        raise RuntimeError("H3 candidate had no proven fused GGUF plus LoRA hits")
                if effective == "candidate" and args.require_fused_norm:
                    if row["sampler_bridge"]["runtime"].get("fused_norm", 0) == 0:
                        raise RuntimeError("candidate had no observed fused RMS/RoPE hits")
                if args.workload == "h3":
                    expected_shape = [1, 56, 16200, 128]
                    row["h3_expected_attention_shape_observed"] = any(
                        item["q"] == expected_shape and item["k"] == expected_shape and item["v"] == expected_shape
                        for item in row["sampler_bridge"].get("attention_shapes", []))
                    if not row["h3_expected_attention_shape_observed"]:
                        raise RuntimeError("H3 production attention sequence/head dimensions were not observed")
                if effective == "dense_fp32":
                    reference_stats = row["bridge_after_decode"]["runtime"]
                    if row["sampler_bridge"]["runtime"].get("fp32_attention_reference", 0) == 0:
                        raise RuntimeError("dense FP32 reference did not hit the reference attention")
                    if reference_stats.get("fp32_attention_reference_fallback", 0):
                        raise RuntimeError("dense FP32 reference encountered unsupported attention; cannot claim complete FP32 reference")
                    if args.workload == "h3" and reference_stats.get("fp32_weight_reference_quantized_matrix", 0) == 0:
                        raise RuntimeError("dense FP32 reference did not activate FP32 GGUF dequant/patch weights")
                row["success"] = True
                save(out / "runs.json", state["runs"])
                print("V03_E2E_RUN " + json.dumps({"index": index, "mode": mode,
                      "sampler_s": row["sampler_wall_s"], "decode_s": row["decode_wall_s"],
                      "request_s": row["request_wall_s"], "dispatch": row["sampler_dispatch"],
                      "integration": row["sampler_bridge"]}), flush=True)
                gc.collect()
            summary = summarize()
            print("V03_E2E_COMPLETE " + json.dumps(summary), flush=True)
        except Exception as exc:
            state["ok"] = False
            if state["run"]:
                state["run"]["error"] = {"type": type(exc).__name__, "error": str(exc)}
                state["run"].setdefault("execution_proof_after", execution_proof())
                state["run"]["execution_proof_unchanged"] = state["run"]["execution_proof_before"] == state["run"]["execution_proof_after"]
            save(out / "runs.json", state["runs"])
            save(out / "error.json", {"type": type(exc).__name__, "error": str(exc),
                                     "completed_runs": sum(row["success"] for row in state["runs"]),
                                     "attempted_runs": len(state["runs"]),
                                     "current_run_index": state["run_index"],
                                     "execution_proof": execution_proof(),
                                     "binary_sha256": proof, "binaries_unchanged": binary_proof() == proof})
            try:
                summarize()
            except Exception as summary_error:
                save(out / "partial_summary_error.json", {"type": type(summary_error).__name__, "error": str(summary_error)})
            traceback.print_exc()
        finally:
            os.kill(os.getpid(), signal.SIGINT)

    sys.argv = [str(runtime / "main.py"), "--listen", "127.0.0.1", "--port", str(args.port),
                "--disable-auto-launch", "--cache-none", "--use-pytorch-cross-attention",
                "--input-directory", str(out / "input"), "--output-directory", str(out / "images"),
                "--temp-directory", str(out / "temp"), "--user-directory", str(out / "user"),
                "--database-url", "sqlite:///:memory:"]
    extra = args.extra_model_paths or lab / "extra_model_paths.yaml"
    if extra.is_file():
        sys.argv.extend(["--extra-model-paths-config", str(extra)])
    if args.workload == "h3":
        sys.argv.extend(["--lowvram", "--disable-dynamic-vram", "--bf16-unet",
                         "--disable-async-offload", "--reserve-vram", "2"])
    else:
        sys.argv.append("--disable-comfy-compiler")
    os.chdir(out)
    threading.Thread(target=client, daemon=True).start()
    try:
        runpy.run_path(str(runtime / "main.py"), run_name="__main__")
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        state["ok"] = False
        if not (out / "error.json").is_file():
            save(out / "error.json", {"type": type(exc).__name__, "error": str(exc),
                                     "phase": "runtime_main", "execution_proof": execution_proof()})
        traceback.print_exc()
    finally:
        if (len(state["runs"]) != len(modes) or not all(row["success"] for row in state["runs"])) and not (out / "error.json").is_file():
            state["ok"] = False
            save(out / "error.json", {"type": "RuntimeStoppedBeforeCompletion",
                                     "completed_runs": sum(row["success"] for row in state["runs"]),
                                     "attempted_runs": len(state["runs"]),
                                     "execution_proof": execution_proof()})
            save(out / "runs.json", state["runs"])
        bridge = state.get("bridge")
        if bridge is not None:
            bridge.remove()
        for owner, name, original in reversed(restores):
            setattr(owner, name, original)
    return 0 if state["ok"] and len(state["runs"]) == len(modes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
