#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""CPU-only saved-evidence summary. This file never imports torch."""
from __future__ import annotations
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent.parent
BINARIES = ("python/torch_rdna2/_C.abi3.so", "python/torch_rdna2/_lib/librdna2_kernels.so")
PRIVATE = re.compile(r"/(?:home|mnt|Users)/[^\s\"']+")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path):
    return str(path.resolve().relative_to(ROOT))


def clean(value):
    if isinstance(value, str):
        return PRIVATE.sub(lambda m: "external/" + Path(m.group(0)).name, value.replace(str(ROOT) + "/", ""))
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def num(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}"


def table(headings, rows):
    return ["| " + " | ".join(headings) + " |",
            "| " + " | ".join("---" for _ in headings) + " |",
            *["| " + " | ".join(str(v).replace("|", "/") for v in row) + " |" for row in rows]]


def metrics(value, field="", depth=0):
    """Expose explicitly named scalar fields from other schemas without interpreting them."""
    if depth > 8:
        return
    if isinstance(value, dict):
        for key, child in value.items():
            if key in ("raw", "samples_ms", "pre_samples_ms", "global_samples_ms", "per_head_samples_ms",
                       "binary_sha256", "hashes", "source_sha256", "graph", "command", "stdout", "stderr", "frames"):
                continue
            name = field + "." + key if field else key
            if isinstance(child, (int, float, bool)) and re.search(
                    r"(^|_)(ms|s|tops|tflops|nrmse|snr|psnr|ssim|mib|bytes|speedup|passed|success|spill|scratch|warning|finite|error|hits|fused|kept|sparsity|match|unchanged)", key):
                yield {"field": name, "value": child}
            elif isinstance(child, (dict, list)):
                yield from metrics(child, name, depth + 1)
    elif isinstance(value, list) and len(value) < 200:
        for index, child in enumerate(value):
            if isinstance(child, (dict, list)):
                yield from metrics(child, field + "[" + str(index) + "]", depth + 1)



def normalized_pair(pair):
    """Map the explicit binary-key conventions used by the existing harnesses."""
    if not isinstance(pair, dict):
        return {}
    aliases = {BINARIES[0]: (BINARIES[0], "_C.abi3.so", "abi3"),
               BINARIES[1]: (BINARIES[1], "librdna2_kernels.so", "kernel")}
    result = {}
    for target, names in aliases.items():
        values = {pair[name] for name in names if isinstance(pair.get(name), str)}
        if len(values) == 1:
            result[target] = values.pop()
    return result


def join_guard(artifact, pair, guard_records, artifact_data=None):
    """Bind explicit output arguments, or an exact JSON in a hash-verified guard log."""
    pair = normalized_pair(pair)
    matches = []
    for path, record in guard_records:
        command = record.get("command", [])
        outputs = [command[index + 1] for index, item in enumerate(command[:-1])
                   if item in ("--out", "--output")]
        outputs += [item.split("=", 1)[1] for item in command if isinstance(item, str)
                    and item.startswith(("--out=", "--output="))]
        outputs = [str(Path(value)) for value in outputs if isinstance(value, str)]
        if artifact in outputs:
            matches.append((path, record, "Exact --out/--output artifact plus before/after binary SHA-256 pair"))
        elif artifact_data is not None:
            log = path.with_suffix(".log")
            if not log.is_file() or record.get("log_sha256") != sha(log):
                continue
            # The quality-only calibration prints its full JSON. Bind that exact
            # object rather than guessing from the record or script filename.
            for line in log.read_text(errors="replace").splitlines():
                if not line.lstrip().startswith("{"):
                    continue
                try:
                    printed = json.loads(line)
                except ValueError:
                    continue
                if printed == artifact_data:
                    matches.append((path, record, "Exact artifact JSON in SHA-256-verified guard log plus binary pair"))
                    break
    if len(matches) != 1:
        return {"matching_guard": None, "match_count": len(matches), "pre_post_passed": False,
                "guard_execution_accepted": False,
                "reasons": ["missing_matching_guard" if not matches else "ambiguous_matching_guards"],
                "scope": "No filename-based assumption or latest-record fallback is used."}
    path, record, match_method = matches[0]
    pre, post = record.get("pre", {}), record.get("post", {})
    pre_rc, post_rc, child_rc = pre.get("returncode"), post.get("returncode"), record.get("returncode")
    pair_match = (len(pair) == 2 and normalized_pair(record.get("binary_sha256")) == pair
                  and normalized_pair(record.get("binary_sha256_after")) == pair)
    reasons = []
    if pre_rc != 0:
        reasons.append("pre_gate_failed_or_missing")
    if post_rc != 0:
        reasons.append("post_vram_gate_failed" if "dGPU VRAM gate failed" in post.get("stderr", "")
                       else "post_gate_failed_or_missing")
    if child_rc != 0:
        reasons.append("benchmark_child_failed_or_missing")
    if record.get("binaries_unchanged") is not True or not pair_match:
        reasons.append("guard_binary_provenance_mismatch_or_changed")
    def observed_mib(gate):
        found = re.search(r"VRAM: ([0-9.]+) MiB", gate.get("stdout", ""))
        return float(found.group(1)) if found else None
    attempts = [observed_mib(item) for item in post.get("attempts", [])]
    attempts = [value for value in attempts if value is not None]
    return {"matching_guard": rel(path), "matching_guard_sha256": sha(path), "match_count": 1,
            "match_method": match_method,
            "pre_returncode": pre_rc, "post_returncode": post_rc, "child_returncode": child_rc,
            "pre_post_passed": pre_rc == 0 and post_rc == 0,
            "binary_pair_matches_artifact": pair_match,
            "binaries_unchanged": record.get("binaries_unchanged"),
            "guard_execution_accepted": not reasons, "reasons": reasons,
            "pre_observed_vram_mib": observed_mib(pre), "post_observed_vram_mib": observed_mib(post),
            "pre_vram_limit_mib": record.get("pre_vram_limit_mib"),
            "post_vram_limit_mib": record.get("post_vram_limit_mib"),
            "post_attempt_count": len(post.get("attempts", [])),
            "post_attempt_vram_range_mib": [min(attempts), max(attempts)] if attempts else None,
            "post_error": post.get("stderr", "").strip(),
            "cause_scope": "The saved gate establishes the observed VRAM condition only; it does not identify a responsible process or prove when any timing contamination began."}


def gguf_summary(path, data, current, guard_records):
    name = rel(path)
    pair = data.get("binary_sha256", {})
    guard = join_guard(name, pair, guard_records)
    accepted = (guard["guard_execution_accepted"] and data.get("all_accuracy_gates_passed") is True
                and data.get("binaries_unchanged") is True)
    reasons = list(guard["reasons"])
    if data.get("all_accuracy_gates_passed") is not True:
        reasons.append("accuracy_gate_not_passed")
    if data.get("binaries_unchanged") is not True:
        reasons.append("benchmark_binary_stability_not_passed")
    timing_status = ("accepted_intermediate_evidence" if accepted else
                     "unaccepted_due_to_post_vram_gate" if "post_vram_gate_failed" in reasons else
                     "unaccepted_due_to_failed_or_missing_evidence")
    rows, quality = [], []
    for layer in data.get("layers", []):
        quant = layer["quant_type"]
        accuracy = layer.get("accuracy", {})
        for regime_name, regime in accuracy.get("regimes", {}).items():
            quality.append({"quant_type": quant, "tensor_key": layer["tensor_key"], "regime": regime_name,
                "rows": regime.get("rows"), "activation_abs_max": regime.get("activation_abs_max"),
                "nrmse_original": regime.get("vs_fp32_original", {}).get("nrmse"),
                "snr_db": regime.get("vs_fp32_original", {}).get("snr_db"),
                "nrmse_oracle": regime.get("vs_q8_1_oracle", {}).get("nrmse"),
                "finite": regime.get("vs_fp32_original", {}).get("finite"),
                "exact_codes": regime.get("activation_codes_match_oracle"),
                "metadata_match": regime.get("metadata_matches_oracle"),
                "deterministic": regime.get("bitwise_repeat"),
                "passed": regime.get("accuracy_gate_passed")})
        for item in layer.get("timings", []):
            floor = 42.0 if quant in ("Q4_0", "Q8_0") else 36.0
            quant_ms = item.get("activation_quantizer", {}).get("median_ms")
            rows.append({"quant_type": quant, "tensor_key": layer["tensor_key"],
                "M": item["M"], "N": item["N"], "K": item["K"],
                "baseline_ms": item["fp32_ABBA"]["a_median_ms"],
                "candidate_ms": item["fp32_ABBA"]["b_median_ms"],
                "tops": item["candidate_tops"], "vs_fp32": item["speedup_vs_fp32"],
                "vs_fp16": item.get("speedup_vs_fp16"), "quantizer_ms": quant_ms,
                "nominal_q8_io_bytes_fp32_input": item["M"] * item["K"] * 21 // 4,
                "required_logical_tb_s_for_0_4ms": item["M"] * item["K"] * 5.25 / 0.0004 / 1e12,
                "effective_logical_gb_s": None if not quant_ms else item["M"] * item["K"] * 5.25 / (quant_ms / 1000) / 1e9,
                "full_dequant_weight_buffer_bytes": item.get("full_dequant_weight_buffer_bytes"),
                "temporary_peak_bytes_including_activation_q8": item.get("peak", {}).get("temporary_peak_bytes_including_activation_q8"),
                "abba_sample_count": len(item["fp32_ABBA"].get("raw", [])),
                "layer_accuracy_passed": accuracy.get("accuracy_gate_passed"),
                "tops_floor": floor, "meets_tops_floor": item["candidate_tops"] >= floor,
                "meets_2_2x_fp32": item["speedup_vs_fp32"] >= 2.2,
                "meets_1_2x_fp16": item.get("speedup_vs_fp16", 0) >= 1.2,
                "meets_quantizer_0_4ms": quant_ms is not None and quant_ms < 0.4})
    for row in rows:
        row.update(matching_guard=guard["matching_guard"],
                   guard_pre_returncode=guard.get("pre_returncode"),
                   guard_post_returncode=guard.get("post_returncode"),
                   guard_child_returncode=guard.get("child_returncode"),
                   guard_pre_post_passed=guard["pre_post_passed"],
                   guard_binary_pair_matches=guard.get("binary_pair_matches_artifact", False),
                   timing_accepted=accepted, timing_status=timing_status,
                   timing_exclusion_reasons=reasons)
        if not accepted:
            for key in ("meets_tops_floor", "meets_2_2x_fp32", "meets_1_2x_fp16", "meets_quantizer_0_4ms"):
                row[key] = None  # No performance acceptance decisions from rejected timing.
    groups = defaultdict(list)
    for row in rows:
        groups[(row["quant_type"], row["M"])].append(row)
    projections = []
    for (quant, m), group in groups.items():
        if len(group) == 4 and all(any(feature in row["tensor_key"] for row in group)
                                  for feature in ("qkv_proj", "out_proj", "fc1", "fc2")):
            baseline = sum(row["baseline_ms"] for row in group)
            candidate = sum(row["candidate_ms"] for row in group)
            projections.append({"quant_type": quant, "M": m, "baseline_four_linear_ms": baseline,
                "candidate_four_linear_ms": candidate, "speedup": baseline / candidate,
                "hypothetical_200_block_s": candidate * 0.2,
                "scope": "Repeated layer0 linear-only projection, excluding LoRA, attention, elementwise, transfer variation and VAE. Not measured E2E.",
                "timing_accepted": accepted, "timing_status": timing_status})
    expected_cases = {(quant, m, feature) for quant in ("Q4_0", "Q5_K")
                      for m in (4800, 16200) for feature in ("qkv_proj", "out_proj", "fc1", "fc2")}
    observed_cases = {(row["quant_type"], row["M"], feature) for row in rows
                      for feature in ("qkv_proj", "out_proj", "fc1", "fc2") if feature in row["tensor_key"]}
    complete_matrix = expected_cases <= observed_cases
    return {"source": name, "binary_sha256": pair, "matches_current_pair": pair == current,
            "complete_real_h3_matrix": complete_matrix, "expected_matrix_case_count": len(expected_cases),
            "observed_matrix_case_count": len(expected_cases & observed_cases),
            "guard_evidence": guard, "timing_accepted": accepted, "timing_status": timing_status,
            "timing_exclusion_reasons": reasons,
            "accuracy_passed": data.get("all_accuracy_gates_passed"),
            "binaries_unchanged": data.get("binaries_unchanged"), "oracle_rows": data.get("oracle_rows"),
            "rows": rows, "quality": quality, "linear_only_projections": projections}



def quantizer_traffic(experiments):
    eligible = [item for item in experiments if item["timing_accepted"] and item["accuracy_passed"] and
                all(any(row["quant_type"] == "Q4_0" and row["M"] == 16200 and name in row["tensor_key"]
                        for row in item["rows"]) for name in ("qkv_proj", "fc2"))]
    current = [item for item in eligible if item["matches_current_pair"]]
    chosen = (current or eligible)[-1] if eligible else None
    examples = []
    if chosen is not None:
        for row in chosen["rows"]:
            if row["quant_type"] != "Q4_0" or row["M"] != 16200 or not any(name in row["tensor_key"] for name in ("qkv_proj", "fc2")):
                continue
            elements = row["M"] * row["K"]
            examples.append({"source": chosen["source"], "tensor_key": row["tensor_key"],
                "binary_sha256": chosen["binary_sha256"], "matches_current_pair": chosen["matches_current_pair"],
                "M": row["M"], "K": row["K"], "input_mib": 4 * elements / 2**20,
                "int8_output_mib": elements / 2**20, "fp32_d_sum_output_mib": elements / 4 / 2**20,
                "input_capacity_ratio_to_128mib": 4 * elements / (128 * 2**20),
                "logical_io_mib": elements * 5.25 / 2**20,
                "required_logical_tb_s_for_0_4ms": row["required_logical_tb_s_for_0_4ms"],
                "measured_quantizer_ms": row["quantizer_ms"],
                "effective_logical_gb_s": row["effective_logical_gb_s"]})
    return {"definition": "FP32 input read 4*M*K bytes + INT8 q output M*K bytes + FP32 d,sum metadata 8*(M*K/32) bytes = 5.25*M*K logical bytes.",
            "cache_capacity_mib": 128,
            "cache_scope": "Each example FP32 input alone exceeds the stated 128 MiB Infinity Cache capacity. Capacity is not a measured hit rate or a cache-pinning guarantee.",
            "bandwidth_units": "Decimal GB/s and TB/s; binary MiB.",
            "measurement_scope": "The times are measured CUDA-event medians; bandwidth is computed from logical algorithm bytes. No DRAM transaction counters or physical memory bandwidth were measured.",
            "examples": examples}


def build_summary(data, current):
    hip = data.get("hip", {})
    tus = hip.get("tus", [])
    gates = {key: sum(item.get(key, 0) for item in tus)
             for key in ("vgpr_spill_count", "sgpr_spill_count", "scratch_gt0_count", "warning_count")}
    pair = {item["so_path"]: item["so_sha256"] for item in (hip, data.get("cpp_abi3", {}))
            if "so_path" in item and "so_sha256" in item}
    return {"arches": hip.get("arches"), "kernel_code_objects": hip.get("total_kernel_code_objects"),
            "gates": gates, "all_zero": all(v == 0 for v in gates.values()),
            "all_compile_returncodes_zero": all(item.get("returncode", 0) == 0 for item in tus),
            "matches_current_pair": pair == current,
            "translation_units": [{key: item.get(key) for key in (
                "tu", "max_vgpr", "max_sgpr", "max_lds", *gates)} for item in tus]}



def attention_summary(path, data, current, guard_records):
    pair = normalized_pair(data.get("binary_sha256"))
    guard = join_guard(rel(path), pair, guard_records)
    complete = data.get("run_status") == "complete"
    rows = []
    cases = [("synthetic_" + str(i), value) for i, value in enumerate(data.get("synthetic", []))]
    if data.get("h3_dense"):
        cases.append(("actual_h3_capture", data["h3_dense"]))
    for label, case in cases:
        for mode, value in case.get("modes", {}).items():
            timing = value.get("abba", {})
            reasons = list(guard["reasons"])
            if not complete:
                reasons.append("benchmark_incomplete")
            if value.get("precision_gate_passed") is not True:
                reasons.append("precision_gate_not_passed")
            if value.get("bitwise_repeat") is not True:
                reasons.append("bitwise_repeat_not_passed")
            accepted = not reasons
            rows.append({"case": label, "shape_q": case.get("shape_q"), "shape_k": case.get("shape_k"),
                "dtype": case.get("dtype"), "causal": case.get("causal"), "mode": mode,
                "baseline": value.get("baseline"),
                "baseline_ms": timing.get("a_median_ms"), "candidate_ms": timing.get("b_median_ms"),
                "paired_speedup": timing.get("paired_speedup_b_over_a"),
                "paired_speedup_rounds": timing.get("paired_speedup_rounds"),
                "effective_tflops": value.get("effective_tflops"),
                "full_vs_exact_flash": value.get("full_vs_exact_flash"),
                "sampled_vs_fp64": value.get("sampled_vs_fp64"),
                "sampled_fp64_rows": case.get("sampled_fp64_rows"),
                "exact_flash_vs_sampled_fp64": case.get("exact_flash_vs_sampled_fp64"),
                "precision_gate_passed": value.get("precision_gate_passed"),
                "bitwise_repeat": value.get("bitwise_repeat"), "memory": value.get("memory"),
                "matching_guard": guard["matching_guard"], "guard_pre_returncode": guard.get("pre_returncode"),
                "guard_post_returncode": guard.get("post_returncode"),
                "timing_accepted": accepted, "timing_exclusion_reasons": reasons,
                "meets_65_tflops": value.get("effective_tflops", 0) >= 65 if accepted else None})
    brick = data.get("h3_brick", {})
    brick_rows = []
    for case in brick.get("cases", []):
        raw = case.get("raw_candidate_abba", {})
        strict = case.get("strict_quality_evaluation", case.get("strict_default", {}))
        strict_timing = case.get("strict_quality_abba", case.get("strict_default_abba", {}))
        usable = (guard["guard_execution_accepted"] and complete and strict.get("quality_passed") is True
                  and case.get("usable_sparse_speedup_demonstrated") is True)
        brick_rows.append({"name": case.get("name"), "requested_sparsity": case.get("requested_sparsity"),
            "cdf_threshold": case.get("cdf_threshold"), "actual_sparsity": case.get("actual_sparsity"),
            "candidate_full_vs_exact": case.get("candidate_full_vs_exact"),
            "candidate_sampled_vs_fp64": case.get("candidate_sampled_vs_fp64"),
            "raw_baseline_ms": raw.get("a_median_ms"), "raw_candidate_ms": raw.get("b_median_ms"),
            "raw_paired_speedup": raw.get("paired_speedup_b_over_a"),
            "raw_candidate_memory": case.get("raw_candidate_memory"),
            "strict_default": case.get("strict_default"),
            "strict_default_full_vs_exact": case.get("strict_default_full_vs_exact"),
            "quality_evaluation_schedule": case.get("quality_evaluation_schedule"),
            "strict_quality_evaluation": strict,
            "strict_returned_full_vs_exact": case.get("strict_quality_full_vs_exact", case.get("strict_default_full_vs_exact")),
            "strict_baseline_ms": strict_timing.get("a_median_ms"),
            "strict_candidate_ms": strict_timing.get("b_median_ms"),
            "strict_paired_speedup": strict_timing.get("paired_speedup_b_over_a"),
            "strict_memory": case.get("strict_quality_memory", case.get("strict_default_memory")),
            "matching_guard": guard["matching_guard"], "guard_pre_returncode": guard.get("pre_returncode"),
            "guard_post_returncode": guard.get("post_returncode"),
            "measurement_conditions_accepted": guard["guard_execution_accepted"] and complete,
            "strict_quality_passed": strict.get("quality_passed"),
            "usable_sparse_speedup_demonstrated": usable,
            "raw_timing_scope": "Failed-quality diagnostic only" if strict.get("quality_passed") is not True
                                else "Captured-layer candidate; full-video quality remains separate"})
    return {"source": rel(path), "schema": data.get("schema"), "run_status": data.get("run_status"),
        "binary_sha256": pair, "matches_current_pair": pair == current, "guard_evidence": guard,
        "torch": data.get("torch"), "hip": data.get("hip"), "rounds": data.get("rounds"),
        "warmup": data.get("warmup"), "timing_scope": data.get("timing_scope"),
        "pairing": data.get("pairing"), "memory_scope": data.get("memory_scope"),
        "dense_timing_accepted": bool(rows) and all(row["timing_accepted"] for row in rows),
        "rows": rows, "h3_capture": data.get("h3_capture"),
        "brick": {key: value for key, value in brick.items() if key != "cases"},
        "brick_rows": brick_rows,
        "sage2_v5_availability": [case.get("sage2_v5") for _, case in cases],
        "scope": "Each speedup uses its own paired A arm. A captured-layer result is not full-generation E2E."}


def brick_calibration_summary(path, data, current, guard_records):
    pair = normalized_pair(data.get("binary_sha256"))
    guard = join_guard(rel(path), pair, guard_records, artifact_data=data)
    return {"source": rel(path), "binary_sha256": pair, "matches_current_pair": pair == current,
            "guard_evidence": guard, "quality_only": data.get("quality_only"),
            "timing_accepted": False, "speed_claim": data.get("speed_claim"),
            **{key: data.get(key) for key in ("capture_sha256", "shape", "dtype", "grid", "prefix",
                "evaluation_only", "captured_schedule", "evaluation_schedule", "production_schedule_policy",
                "cdf_threshold", "actual_sparsity", "candidate_full_vs_exact", "strict_quality",
                "returned_full_vs_exact", "decision", "scope")}}


def sequence_summary(path, data, current, guard_records):
    pair = normalized_pair(data.get("binaries", data.get("binary_sha256")))
    guard = join_guard(rel(path), pair, guard_records)
    accepted = guard["guard_execution_accepted"] and data.get("finite_numeric_gates") is True
    rows = []
    for name, row in data.get("cases", {}).items():
        rows.append({"case": name, **{key: value for key, value in row.items()
                    if key not in ("a_raw_ms", "b_raw_ms")},
                    "timing_accepted": accepted,
                    "matching_guard": guard["matching_guard"],
                    "guard_pre_returncode": guard.get("pre_returncode"),
                    "guard_post_returncode": guard.get("post_returncode")})
    return {"source": rel(path), "binary_sha256": pair, "matches_current_pair": pair == current,
            "guard_evidence": guard, "timing_accepted": accepted,
            "finite_numeric_gates": data.get("finite_numeric_gates"),
            "torch": data.get("torch"), "hip": data.get("hip"),
            "timing_scope": data.get("timing"), "rows": rows,
            "scope": "Recorded benchmark numeric gates only; full release suites separately cover the API contracts."}


def suite_summaries(documents, current, guard_records):
    """Reuse the release's CPU-only canonical validator; never execute a suite."""
    records = [(name, data) for name, data in documents.items()
               if data.get("schema") == "torch-rdna2.tests.v03"]
    if not records:
        return []
    from freeze_v03 import validate_suite
    from run_tests_v03 import source_hashes
    sources = source_hashes(ROOT)
    build_sha = sha(ROOT / "results/build_manifest.json")
    rows = []
    for name, data in records:
        pair = normalized_pair(data.get("binary_sha256"))
        guard = join_guard(name, pair, guard_records)
        version = data.get("torch_version", "")
        family = next((v for v in ("2.11", "2.12") if version.startswith(v + ".")), None)
        row = {"source": name, "schema": data.get("schema"), "guard_evidence": guard,
               "binary_sha256": pair, "matches_current_pair": pair == current,
               "torch_family": family, "validation_passed": False,
               **{key: data.get(key) for key in ("torch_version", "hip_version", "full_pass", "returncode",
                  "tests_discovered", "tests_run", "tests_passed", "tests_failed", "tests_errors", "tests_skipped",
                  "tests_expected_failures", "tests_unexpected_successes", "binaries_unchanged",
                  "sources_unchanged", "build_manifest_unchanged", "fatal_error")}}
        try:
            if family is None or not guard["matching_guard"]:
                raise ValueError("Recognized runtime or uniquely bound guard is missing")
            detail, ids = validate_suite(ROOT, name, guard["matching_guard"], family,
                                         "10.0" if family == "2.11" else "10.2",
                                         current, sources, build_sha)
            row.update(validation_passed=True, validation_status="accepted_current_pair_full_suite",
                       validation_detail=detail, test_inventory_sha256=hashlib.sha256(
                           json.dumps(ids, separators=(",", ":")).encode()).hexdigest())
        except Exception as exc:
            row.update(validation_status="recorded_failed_incomplete_or_stale",
                       validation_error=type(exc).__name__ + ": " + str(exc))
        rows.append(row)
    return rows


def frozen_summary(documents, current):
    name = "results/frozen_manifest_v03.json"
    data = documents.get(name)
    if data is None:
        return {"source": name, "present": False, "status": "pending", "validation_passed": False}
    result = {"source": name, "present": True, "sha256": sha(ROOT / name),
              "schema": data.get("schema"), "binary_sha256": normalized_pair(data.get("binary_sha256")),
              "validation_passed": False, "dual_torch_tests": data.get("dual_torch_tests")}
    try:
        from freeze_v03 import validate_release
        if data.get("schema") != "torch-rdna2.frozen.v03":
            raise ValueError("Unrecognized frozen-manifest schema")
        suites = data.get("dual_torch_tests", [])
        by_family = {family: [s for s in suites if s.get("torch_version", "").startswith(family + ".")]
                     for family in ("2.11", "2.12")}
        if any(len(items) != 1 for items in by_family.values()):
            raise ValueError("Frozen manifest must bind one complete suite for each required runtime")
        a, b = by_family["2.11"][0], by_family["2.12"][0]
        checked = validate_release(ROOT, a["suite"], a["guard_run"], b["suite"], b["guard_run"])
        for key in ("binary_sha256", "source_sha256", "build_manifest_sha256", "arches",
                    "kernel_code_objects", "build_evidence", "dual_torch_tests", "test_ids",
                    "vgpr_spill_count", "sgpr_spill_count", "scratch_gt0_count", "warning_count"):
            if data.get(key) != checked.get(key):
                raise ValueError("Frozen manifest differs from current verified evidence: " + key)
        if checked["binary_sha256"] != current:
            raise ValueError("Frozen binary pair differs from the summary snapshot")
        result.update(status="verified_current_pair_and_complete_dual_suites", validation_passed=True,
                      tests_per_environment=[s["tests_run"] for s in checked["dual_torch_tests"]])
    except Exception as exc:
        result.update(status="rejected_or_stale", error=type(exc).__name__ + ": " + str(exc))
    return result


def e2e_status(entry, current, guard_records):
    result = entry.get("summary", {})
    case = entry.get("case", {})
    pair = normalized_pair(result.get("binary_sha256", case.get("binary_sha256")))
    guard = join_guard(entry["directory"], pair, guard_records)
    reasons = list(guard["reasons"])
    for field in ("all_success", "production_target", "workflow_semantics_preserved",
                  "binaries_unchanged", "source_and_build_proof_unchanged", "dense_fp32_reference_completed"):
        if result.get(field) is not True:
            reasons.append(field + "_not_passed")
    if not result.get("pairs"):
        reasons.append("no_complete_paired_block")
    comparisons = [row for row in result.get("rgb_quality", []) if row.get("mode") == "candidate"]
    if not comparisons:
        reasons.append("candidate_dense_fp32_rgb_comparison_missing")
    if pair != current:
        reasons.append("not_current_binary_pair")
    workload = case.get("workload", result.get("workload"))
    expected_frames = 124 if workload == "h3" else 1 if workload == "anima" else None
    rgb_complete = bool(comparisons) and all(
        row.get("frame_count") == expected_frames and all(
            isinstance(row.get(key), (int, float)) and math.isfinite(row[key])
            for key in ("psnr_from_all_frame_mse_db", "minimum_frame_psnr_db",
                        "mean_frame_ssim", "minimum_frame_ssim")) for row in comparisons)
    if not rgb_complete:
        reasons.append("full_target_frame_rgb_metrics_missing_or_nonfinite")
    accepted = not reasons
    status = ("complete_guarded_paired_rgb_evidence" if accepted else
              "recorded_failure_or_partial" if entry.get("error") or any(
                  row.get("success") is False for row in entry.get("runs", [])) else "pending_or_unaccepted")
    return {"status": status, "execution_evidence_accepted": accepted,
            "guard_evidence": guard, "matches_current_pair": pair == current,
            "reasons": reasons, "full_frame_rgb_metrics_complete": rgb_complete,
            "quality_acceptance": "Measured PSNR/SSIM are reported without inventing an unspecified image-quality threshold.",
            "scope": "Successful execution, image quality, and performance targets are separate conclusions."}


def release_evidence_status(experiments, attention, sequence, suites, frozen, e2e):
    accepted_families = {row["torch_family"]: row for row in suites if row["validation_passed"]}
    both = set(accepted_families) == {"2.11", "2.12"}
    same_inventory = both and len({row["test_inventory_sha256"] for row in accepted_families.values()}) == 1
    e2e_rows = {}
    for workload in ("h3", "anima"):
        entries = [row for row in e2e if row.get("case", {}).get("workload") == workload]
        accepted = [row for row in entries if row["evidence_status"]["execution_evidence_accepted"]]
        e2e_rows[workload] = {"status": "complete_guarded_evidence" if accepted else
                             "recorded_partial_or_failure" if entries else "pending",
                             "accepted_directories": [row["directory"] for row in accepted],
                             "recorded_directories": [row["directory"] for row in entries]}
    return {"frozen_pair": frozen["status"],
            "dual_full_suites": "accepted_current_pair_same_inventory" if same_inventory else
                                "recorded_but_not_complete_current_pair" if suites else "pending",
            "accepted_runtime_families": sorted(accepted_families),
            "current_pair_complete_gguf": "accepted" if any(
                row["timing_accepted"] and row["complete_real_h3_matrix"] and row["matches_current_pair"]
                for row in experiments) else "pending",
            "mission2_guarded_dense": "accepted" if any(row["dense_timing_accepted"] for row in attention) else "pending",
            "mission3_guarded_benchmark": "accepted" if any(row["timing_accepted"] for row in sequence)
                                          else "recorded_unaccepted" if sequence else "pending",
            "e2e": e2e_rows,
            "scope": "Saved-evidence status only. No performance or image-quality target is implied by a suite or freeze pass."}


def generate(extra):
    current = {name: sha(ROOT / name) for name in BINARIES if (ROOT / name).is_file()}
    paths = set((ROOT / "results").glob("*v03*.json"))
    paths.update(ROOT / p for p in ("results/v021_fastpath_and_dynamic_sparge_bench.json", "results/build_manifest.json"))
    paths.update(Path(p).resolve() if Path(p).is_absolute() else ROOT / p for p in extra)
    sources, errors, experiments, additional, documents = [], [], [], [], {}
    attention, calibration, sequence = [], [], []
    guard_records = []
    for path in sorted((ROOT / "results/runs").glob("*v03*.json")):
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            errors.append({"source": rel(path), "type": type(exc).__name__})
            continue
        guard_records.append((path, record))
        sources.append({"path": rel(path), "sha256": sha(path), "schema": record.get("schema")})
    for path in sorted(paths):
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            errors.append({"source": rel(path), "type": type(exc).__name__, "error": str(exc)})
            continue
        if data.get("schema") == "torch_rdna2.v03.evidence_summary.v1":
            continue
        name = rel(path)
        documents[name] = data
        sources.append({"path": name, "sha256": sha(path), "schema": data.get("schema")})
        if data.get("schema") == "torch_rdna2.v03.gguf_fused.v1":
            experiments.append(gguf_summary(path, data, current, guard_records))
        elif data.get("schema") == "torch_rdna2.attention_benchmark.v03":
            attention.append(attention_summary(path, data, current, guard_records))
        elif data.get("schema") == "torch_rdna2.brick_quality_calibration.v03":
            calibration.append(brick_calibration_summary(path, data, current, guard_records))
        elif isinstance(data.get("cases"), dict) and "finite_numeric_gates" in data and (
                "head_rmsnorm_rope" in data["cases"] or "d256_dense" in data["cases"]):
            sequence.append(sequence_summary(path, data, current, guard_records))
        elif data.get("schema") in ("torch-rdna2.tests.v03", "torch-rdna2.frozen.v03"):
            pass  # Canonical CPU-only release validators summarize these below.
        elif path.name not in ("build_manifest.json", "v03_lpt_causal_bench.json",
                                "v03_gguf_w4a8_oracle_baseline.json", "v021_fastpath_and_dynamic_sparge_bench.json"):
            additional.append({"source": name, "schema": data.get("schema"), "metrics": list(metrics(data))})
    e2e = []
    for directory in sorted((ROOT / "results/e2e_v03").glob("*")):
        if not directory.is_dir():
            continue
        entry = {"directory": rel(directory)}
        for filename in ("case.json", "summary.json", "error.json"):
            path = directory / filename
            if path.is_file():
                data = json.loads(path.read_text())
                sources.append({"path": rel(path), "sha256": sha(path)})
                entry[filename.removesuffix(".json")] = (
                    {key: data.get(key) for key in ("workload", "workflow_contract", "binary_sha256", "modes", "attention",
                        "execution_proof", "workflow_file_sha256", "original_semantic_sha256", "effective_semantic_sha256",
                        "explicit_steps_override", "explicit_seed_override", "steps", "seed")}
                    if filename == "case.json" else data)
        path = directory / "runs.json"
        if path.is_file():
            rows = json.loads(path.read_text())
            entry["runs"] = [{key: row.get(key) for key in (
                "index", "mode", "warmup", "success", "production_target", "sampler_wall_s", "decode_wall_s",
                "request_wall_s", "sampler_dispatch", "sampler_bridge", "execution_proof_unchanged",
                "native_workflow_success", "sampler_error", "decode_error", "error", "runtime_errors",
                "execution_proof_before", "execution_proof_after", "decoded_rgb", "torch", "hip")} for row in rows]
            sources.append({"path": rel(path), "sha256": sha(path)})
        entry["evidence_status"] = e2e_status(entry, current, guard_records)
        e2e.append(entry)
    guarded = []
    for path, record in guard_records:
        log = path.with_suffix(".log")
        output = log.read_text(errors="replace") if log.is_file() else ""
        count = re.findall(r"Ran (\d+) tests", output)
        skipped = re.findall(r"OK \(skipped=(\d+)\)", output)
        ok = bool(re.search(r"^OK(?: \(skipped=\d+\))?$", output, re.M))
        guarded.append({"source": rel(path), "returncode": record.get("returncode"),
            "pre_returncode": record.get("pre", {}).get("returncode"),
            "post_returncode": record.get("post", {}).get("returncode"),
            "binaries_unchanged": record.get("binaries_unchanged"),
            "matches_current_pair": record.get("binary_sha256_after", record.get("binary_sha256")) == current,
            "tests_run": int(count[-1]) if count else None,
            "tests_skipped": int(skipped[-1]) if skipped else 0 if count and ok else None,
            "unittest_ok": ok, "timeout": record.get("timeout", False)})
    lpt = documents.get("results/v03_lpt_causal_bench.json", {})
    inherited = {"scope": "Preparation evidence, not a current-binary rerun.",
        "lpt": [{"case": name, "bitwise_exact": row.get("bitwise_exact_all_outputs"),
                 "fwd_tflops": row.get("fwd", {}).get("global_lpt_tflops"),
                 "bwd_tflops": row.get("bwd", {}).get("global_lpt_tflops")}
                for name, row in lpt.get("cases", {}).items()]}
    oracle = documents.get("results/v03_gguf_w4a8_oracle_baseline.json", {})
    inherited["gguf_q4_projection"] = oracle.get("h3_124f_50block_4step_projection_q4_0")
    sparse = documents.get("results/v021_fastpath_and_dynamic_sparge_bench.json", {}).get("actual_h3_1_56_16200_128", {}).get("dyn_sparge_topk65_fp32_unchecked", {})
    inherited["h3_topk65"] = {key: sparse.get(key) for key in (
        "median_ms", "paired_speedup_vs_fp32_native", "nrmse_vs_fp32_native", "single_call_delta_peak_mib", "strict_gate_passed")}
    suites = suite_summaries(documents, current, guard_records)
    frozen = frozen_summary(documents, current)
    readiness = release_evidence_status(experiments, attention, sequence, suites, frozen, e2e)
    return {"schema": "torch_rdna2.v03.evidence_summary.v1", "generated_utc": datetime.now(timezone.utc).isoformat(),
        "current_binary_sha256": current, "build": build_summary(documents.get("results/build_manifest.json", {}), current),
        "sources": sources, "read_errors": errors, "gguf_experiments": experiments,
        "performance_acceptance_policy": "A benchmark timing is accepted only when one exact --out/--output guard matches, pre/post/child returncodes are zero, both guard binary hashes match the artifact, and its recorded completion/accuracy/repeat/stability gates pass. A quality-only calibration can bind by exact JSON in a hash-verified guard log, without a timing claim. Rejected timing cannot establish a kernel variant regression or drive performance selection.",
        "accepted_gguf_timing_sources": [item["source"] for item in experiments if item["timing_accepted"]],
        "accepted_complete_gguf_timing_sources": [item["source"] for item in experiments
                                                 if item["timing_accepted"] and item["complete_real_h3_matrix"]],
        "rejected_gguf_timing_sources": [{"source": item["source"], "reasons": item["timing_exclusion_reasons"]}
                                         for item in experiments if not item["timing_accepted"]],
        "inherited": inherited, "quantizer_traffic_analysis": quantizer_traffic(experiments),
        "mission2_attention": attention, "mission2_brick_calibration": calibration,
        "accepted_attention_timing_sources": [row["source"] for row in attention if row["dense_timing_accepted"]],
        "mission3_sequence": sequence, "full_suite_evidence": suites, "frozen_manifest": frozen,
        "release_evidence_status": readiness,
        "additional_v03_metrics": additional, "e2e": e2e, "guarded_runs": guarded,
        "frozen_manifest_present": (ROOT / "results/frozen_manifest_v03.json").is_file(),
        "release_status": "Evidence draft only; final frozen-pair dual suites and complete real E2E require explicit review."}



def mission23_markdown(summary):
    lines = ["## Mission 2: guarded Sage and brick evidence", ""]
    if not summary["mission2_attention"]:
        lines.extend(["Attention benchmark evidence: **pending**.", ""])
    for experiment in summary["mission2_attention"]:
        guard = experiment["guard_evidence"]
        lines.extend(["### " + experiment["source"], "",
            "Run status: **" + str(experiment["run_status"]) + "**; dense timing accepted: **" +
            str(experiment["dense_timing_accepted"]) + "**; current binary pair: **" +
            str(experiment["matches_current_pair"]) + "**.",
            "Matching guard: " + str(guard["matching_guard"]) + "; pre/post/child rc: " +
            "/".join(str(guard.get(key)) for key in ("pre_returncode", "post_returncode", "child_returncode")) +
            "; binary pair matches: " + str(guard.get("binary_pair_matches_artifact")) + ".",
            "Timing: " + str(experiment["timing_scope"]) + ". " + str(experiment["pairing"]) + ".", "",
            experiment["scope"], ""])
        lines.extend(table(["Case", "Causal", "Mode", "Paired A", "A ms", "B ms", "Speedup",
                            "TF/s", "FP64 NRMSE", "FP64 cosine", "Repeat", "Precision", "Accepted"], [
            [row["case"], row["causal"], row["mode"], row["baseline"], num(row["baseline_ms"]),
             num(row["candidate_ms"]), num(row["paired_speedup"]), num(row["effective_tflops"]),
             num((row["sampled_vs_fp64"] or {}).get("nrmse"), 8),
             num((row["sampled_vs_fp64"] or {}).get("cosine"), 8), row["bitwise_repeat"],
             row["precision_gate_passed"], row["timing_accepted"]] for row in experiment["rows"]]))
        lines.extend(["", "The 65 TF/s lower target is assessed only for accepted timing; the legacy-vs-Flash A arm is never substituted into the v3.5 pair.", ""])
        if experiment["brick_rows"]:
            lines.extend(["#### 4x4x4 brick: raw candidate and strict return", "",
                "Raw timings below remain failed-quality diagnostics when the strict gate rejects. They are not usable sparse or E2E speedups.",
                "Captured and evaluation schedules are retained separately in the JSON summary.", ""])
            lines.extend(table(["Policy", "Actual sparsity", "Raw ms", "Raw speedup", "Full NRMSE",
                                "Strict NRMSE", "Worst sampled row", "Strict path", "Strict ms",
                                "Strict speedup", "Quality pass", "Usable sparse"], [
                [row["name"], num(row["actual_sparsity"], 6), num(row["raw_candidate_ms"]),
                 num(row["raw_paired_speedup"]), num((row["candidate_full_vs_exact"] or {}).get("nrmse"), 8),
                 num(row["strict_quality_evaluation"].get("quality", {}).get("nrmse"), 8),
                 num(row["strict_quality_evaluation"].get("quality", {}).get("max_row_nrmse"), 8),
                 row["strict_quality_evaluation"].get("path"), num(row["strict_candidate_ms"]),
                 num(row["strict_paired_speedup"]), row["strict_quality_passed"],
                 row["usable_sparse_speedup_demonstrated"]] for row in experiment["brick_rows"]]))
            lines.append("")
            lines.extend(table(["Policy", "Raw additional peak MiB", "Raw temporary excluding output MiB",
                                "Strict returned NRMSE", "Guard conditions accepted"], [
                [row["name"], num((row["raw_candidate_memory"] or {}).get("additional_peak_mib")),
                 num((row["raw_candidate_memory"] or {}).get("temporary_peak_excluding_output_mib")),
                 num((row["strict_returned_full_vs_exact"] or {}).get("nrmse"), 8),
                 row["measurement_conditions_accepted"]] for row in experiment["brick_rows"]]))
            lines.append("")
    for item in summary["mission2_brick_calibration"]:
        strict = item.get("strict_quality") or {}
        guard = item["guard_evidence"]
        lines.extend(["### " + item["source"], "",
            "Quality-only calibration; no timing claim. Matching guard: " + str(guard["matching_guard"]) +
            "; pre/post/child rc: " + "/".join(str(guard.get(key)) for key in
                                             ("pre_returncode", "post_returncode", "child_returncode")) +
            "; accepted execution evidence: " + str(guard["guard_execution_accepted"]) + ".",
            "Binding method: " + str(guard.get("match_method")) + ".", ""])
        lines.extend(table(["CDF", "Actual sparsity", "Full NRMSE", "Strict sampled NRMSE",
                            "Worst sampled row", "Minimum row cosine", "Decision"], [[
            item["cdf_threshold"], num(item["actual_sparsity"], 6),
            num((item["candidate_full_vs_exact"] or {}).get("nrmse"), 8),
            num(strict.get("quality", {}).get("nrmse"), 8),
            num(strict.get("quality", {}).get("max_row_nrmse"), 8),
            num(strict.get("quality", {}).get("min_row_cosine"), 8), item["decision"]]]))
        lines.extend(["", str(item.get("scope")), ""])
    lines.extend(["## Mission 3: guarded sequence and fusion benchmarks", ""])
    if not summary["mission3_sequence"]:
        lines.extend(["Benchmark evidence: **pending**. Implementation and individual tests remain distinct from completed timing evidence.", ""])
    for item in summary["mission3_sequence"]:
        guard = item["guard_evidence"]
        lines.extend(["### " + item["source"], "",
            "Timing accepted: **" + str(item["timing_accepted"]) + "**; numeric gate: **" +
            str(item["finite_numeric_gates"]) + "**; current binary pair: **" + str(item["matches_current_pair"]) + "**.",
            "Guard: " + str(guard["matching_guard"]) + "; pre/post/child rc: " +
            "/".join(str(guard.get(key)) for key in ("pre_returncode", "post_returncode", "child_returncode")) + ".",
            str(item["timing_scope"]), ""])
        lines.extend(table(["Case", "Reference", "Candidate", "A ms", "B ms", "Speedup", "NRMSE",
                            "TF/s", "Accepted"], [[
            row["case"], row.get("a"), row.get("b"), num(row.get("a_median_ms")),
            num(row.get("b_median_ms")), num(row.get("speedup")), num(row.get("nrmse"), 8),
            num(row.get("useful_tflops")), row["timing_accepted"]] for row in item["rows"]]))
        lines.extend(["", item["scope"], ""])
    return lines


def release_markdown(summary):
    state = summary["release_evidence_status"]
    frozen = summary["frozen_manifest"]
    lines = ["## Final-pair and complete-suite status", ""]
    lines.extend(table(["Requirement", "Observed status"], [
        [key, state[key]] for key in ("frozen_pair", "dual_full_suites", "current_pair_complete_gguf",
                                     "mission2_guarded_dense", "mission3_guarded_benchmark")]))
    lines.extend(["", state["scope"], ""])
    if frozen.get("error"):
        lines.extend(["Frozen evidence validation error: " + frozen["error"], ""])
    lines.extend(table(["Runtime", "Artifact", "Passed / run / discovered", "Failed / errors / skipped",
                        "Guard", "Current pair", "Canonical validation"], [
        [row["torch_version"], row["source"],
         "/".join(str(row.get(key)) for key in ("tests_passed", "tests_run", "tests_discovered")),
         "/".join(str(row.get(key)) for key in ("tests_failed", "tests_errors", "tests_skipped")),
         row["guard_evidence"]["matching_guard"], row["matches_current_pair"], row["validation_status"]]
        for row in summary["full_suite_evidence"]]))
    if not summary["full_suite_evidence"]:
        lines.extend(["", "Complete dual-runtime suite evidence: **pending**. Individual test logs do not substitute for full-suite records."])
    lines.extend(["", "Frozen manifest validation reuses scripts/freeze_v03.py; no GPU work or test rerun is performed by this summary.", ""])
    lines.extend(table(["Workload", "Guarded paired RGB status", "Accepted directories"], [
        [workload, value["status"], ", ".join(value["accepted_directories"]) or "none"]
        for workload, value in state["e2e"].items()]))
    lines.append("")
    return lines


def markdown(summary):
    lines = ["# torch-rdna2 v0.3 quantitative evidence draft", "",
        "Generated from saved evidence. Intermediate binaries and failed experiments remain visible. This draft does not assert release completion.", "",
        "## Build snapshot", "",
        "Current HIP SHA: " + summary["current_binary_sha256"].get(BINARIES[1], "missing"),
        "Current abi3 SHA: " + summary["current_binary_sha256"].get(BINARIES[0], "missing"), "",
        "Kernel code objects: " + str(summary["build"]["kernel_code_objects"]) + "; arches: " + ", ".join(summary["build"]["arches"] or []) + ".",
        "Resource gates: " + json.dumps(summary["build"]["gates"], sort_keys=True) + ".",
        "Build manifest matches current pair: **" + str(summary["build"]["matches_current_pair"]) + "**.",
        "Frozen manifest present: **" + str(summary["frozen_manifest_present"]) + "**. File existence alone does not prove dual-runtime acceptance.", "",
        "## Mission 1: every recorded real-GGUF experiment", "", summary["performance_acceptance_policy"], "",
        "Accepted complete 16-condition H3 linear evidence: " +
        (", ".join(summary["accepted_complete_gguf_timing_sources"]) or "none") +
        ". Limited experiments remain scoped to their actually measured cases.", ""]
    for experiment in summary["gguf_experiments"]:
        guard = experiment["guard_evidence"]
        lines.extend(["### " + experiment["source"], "",
            "**Timing status: " + experiment["timing_status"] + ".**",
            "H3 matrix coverage: " + str(experiment["observed_matrix_case_count"]) + "/" +
            str(experiment["expected_matrix_case_count"]) + " conditions; complete matrix: " +
            str(experiment["complete_real_h3_matrix"]) + ".",
            "Matching guard: " + str(guard["matching_guard"]) + "; pre rc " +
            str(guard.get("pre_returncode")) + "; post rc " + str(guard.get("post_returncode")) +
            "; child rc " + str(guard.get("child_returncode")) + "; before/after binary pair matches artifact: " +
            str(guard.get("binary_pair_matches_artifact")) + ".", "",
            "Pre observed VRAM: " + num(guard.get("pre_observed_vram_mib"), 2) +
            " MiB; final post observed VRAM: " + num(guard.get("post_observed_vram_mib"), 2) +
            " MiB (limit " + num(guard.get("post_vram_limit_mib"), 1) + " MiB).", "",
            *(["Post gate observation: " + guard["post_error"], ""] if guard.get("post_error") else []),
            *(["**Unaccepted timing: excluded from official performance ranking and target decisions.** Reasons: " +
               ", ".join(experiment["timing_exclusion_reasons"]) + ".",
               guard.get("cause_scope", "Missing guard evidence does not establish safe measurement conditions."), ""]
              if not experiment["timing_accepted"] else []),
            "Accuracy gates: **" + str(experiment["accuracy_passed"]) + "**; binary stable: **" +
            str(experiment["binaries_unchanged"]) + "**; matches current pair: **" +
            str(experiment["matches_current_pair"]) + "**; normal/outlier oracle rows: **" + str(experiment["oracle_rows"]) + "**.", "",
            "HIP SHA: " + experiment["binary_sha256"].get(BINARIES[1], "missing"), ""])
        lines.extend(table(["Format", "Layer", "M", "Recorded ms", "Recorded TOPS", "vs FP32", "vs FP16", "Q8 ms", "Guard pre/post", "Timing accepted", "TOPS floor"], [
            [r["quant_type"], r["tensor_key"].replace("blocks.0.", "").replace(".weight", ""), r["M"],
             num(r["candidate_ms"]), num(r["tops"], 2), num(r["vs_fp32"]), num(r["vs_fp16"]),
             num(r["quantizer_ms"]), str(r["guard_pre_returncode"]) + "/" + str(r["guard_post_returncode"]),
             r["timing_accepted"], "not assessed" if not r["timing_accepted"] else
             "yes" if r["meets_tops_floor"] else "miss"] for r in experiment["rows"]]))
        lines.extend(["", "Target floors are 42 TOPS for Q4_0/Q8_0 and 36 TOPS for Q4_K/Q5_K; further targets are 2.2x FP32, 1.2x FP16 and quantizer <0.4 ms.", ""])
        lines.extend(table(["Format", "Layer", "Regime", "Rows", "NRMSE original", "SNR dB", "NRMSE oracle", "Q8 codes exact", "Repeat exact", "Gate"], [
            [r["quant_type"], r["tensor_key"].replace("blocks.0.", "").replace(".weight", ""),
             r["regime"], r["rows"], num(r["nrmse_original"], 8), num(r["snr_db"], 2),
             num(r["nrmse_oracle"], 8), r["exact_codes"], r["deterministic"], r["passed"]]
            for r in experiment["quality"]]))
        lines.append("")
        for row in experiment["linear_only_projections"]:
            lines.append("- " + ("ACCEPTED INTERMEDIATE" if row["timing_accepted"] else "UNACCEPTED RAW PROJECTION") +
                " " + row["quant_type"] + " M=" + str(row["M"]) + ": four layer0 linears " +
                num(row["baseline_four_linear_ms"]) + " -> " + num(row["candidate_four_linear_ms"]) +
                " ms (" + num(row["speedup"]) + "x), repeated-200-block projection " +
                num(row["hypothetical_200_block_s"]) + " s. This excludes LoRA and all non-linear work; it is not measured E2E.")
        lines.append("")
    traffic = summary["quantizer_traffic_analysis"]
    lines.extend(["## Activation quantizer logical traffic", "", traffic["definition"], "",
                  traffic["cache_scope"], "", traffic["measurement_scope"], ""])
    lines.extend(table(["Evidence", "M", "K", "FP32 input MiB", "Input / 128MiB", "Q8 MiB", "FP32 d,sum MiB", "Total logical MiB", "TB/s for 0.4ms", "Measured ms", "Effective GB/s"], [
        [row["source"], row["M"], row["K"], num(row["input_mib"], 2),
         num(row["input_capacity_ratio_to_128mib"], 3), num(row["int8_output_mib"], 2),
         num(row["fp32_d_sum_output_mib"], 2), num(row["logical_io_mib"], 2),
         num(row["required_logical_tb_s_for_0_4ms"], 3), num(row["measured_quantizer_ms"], 3),
         num(row["effective_logical_gb_s"], 1)] for row in traffic["examples"]]))
    lines.extend(["", "The 0.4 ms target remains a recorded miss for these large tensors. The required logical bandwidth and observed logical throughput explain the size dependence; neither is a DRAM-counter measurement.", ""])
    lines.extend(["## Correctness and interpretation", "",
        "- Stored GGUF affine weights are preserved; Q8_1 uses per-32 activation blocks with FP32 d and sum. Arithmetic is checked numerically against an independent Q8 oracle, while repeat determinism is checked bitwise.",
        "- Benchmark01 retained real activation-code and metadata mismatches. The later kernel fix matches framework reciprocal-then-multiply rounding; successful newer results do not erase that failure.",
        "- The baseline extreme fixture fills whole 32-element blocks with +80000/-75000. A separate isolated impulse erases ordinary neighbors within its block and is retained under exact-code/oracle/finite/determinism checks without claiming the homogeneous-block 85 dB threshold.",
        "- The FP32 candidate and FP16 reference have explicitly different output precision. Speeds below 1x FP16 are regressions for that reference.",
        "- No expanded-weight buffer does not imply no temporary memory: Q8 activations and FP32 metadata remain; large FP32 output buffers dominate peak VRAM.",
        "- A one-pass FP32 Q8 quantizer requests at least (4+1+8/32)*M*K=5.25*M*K bytes of logical read/write traffic. At M=16200, K=5376 this is 436.05 MiB and requires 1.143 TB/s for 0.4 ms; K=14336 is 1162.79 MiB and requires 3.048 TB/s. The input alone exceeds 128 MiB. These are logical byte counts, not measured DRAM transactions.",
        "- The opt-in runtime bridge preserves supported additive LoRA through original activations and in-place addmm with M-by-rank scratch. Unsupported patches use the native method. Exact GGUF affine values do not reproduce intermediate BF16 dequant rounding.",
        "- The dense_fp32 reference mode means FP32 GGUF intermediate dequant/patch plus chunked FP32 dense SDPA. It does not mean the entire model runs in FP32: returned weights and other operations keep observed native dtypes.",
        "", "## Inherited preparation evidence", ""])
    lines.extend(table(["Case", "Fwd TF/s", "Bwd TF/s", "Bitwise"], [
        [r["case"], num(r["fwd_tflops"], 4), num(r["bwd_tflops"], 4), r["bitwise_exact"]]
        for r in summary["inherited"]["lpt"]]))
    sparse = summary["inherited"]["h3_topk65"]
    lines.extend(["", "The prior H3 raster top-k65 experiment measured " +
        num(sparse.get("paired_speedup_vs_fp32_native")) + "x, NRMSE " +
        num(sparse.get("nrmse_vs_fp32_native"), 6) + ", temporary peak " +
        num(sparse.get("single_call_delta_peak_mib")) + " MiB; strict quality gate **" +
        str(sparse.get("strict_gate_passed")) + "**. This is a failed-quality baseline, not an accepted v0.3 result.", ""])
    lines.extend(mission23_markdown(summary))
    lines.extend(["## Other saved v0.3 metrics", ""])
    if not summary["additional_v03_metrics"]:
        lines.extend(["No additional v0.3 metric artifacts were available. Implementation or draft code is not measurement evidence.", ""])
    for record in summary["additional_v03_metrics"]:
        lines.extend(["### " + record["source"], ""])
        lines.extend(table(["Explicit JSON field", "Recorded value"], [
            [v["field"], v["value"]] for v in record["metrics"][:100]]))
        if len(record["metrics"]) > 100:
            lines.append("More scalar fields remain available in the JSON summary.")
        lines.append("")
    lines.extend(["## Mission 4: complete real generation", ""])
    if not summary["e2e"]:
        lines.extend(["No v0.3 E2E output directory exists yet. Historical H3 306.182 s sampler / 342.269 s request is an instrumented dense smoke run, not a new paired baseline or a Dense FP32 RGB reference.", ""])
    for entry in summary["e2e"]:
        lines.extend(["### " + entry["directory"], "",
            "Evidence status: **" + entry["evidence_status"]["status"] + "**.",
            "Matching guard: " + str(entry["evidence_status"]["guard_evidence"]["matching_guard"]) + ".",
            "Unaccepted reasons: " + (", ".join(entry["evidence_status"]["reasons"]) or "none") + ".", ""])
        if "error" in entry:
            lines.extend(["Recorded failure: " + json.dumps(clean(entry["error"]), sort_keys=True), ""])
        lines.extend(table(["Run", "Mode", "Warmup", "Pass", "Sampler s", "Decode s", "Request s", "Provenance stable"], [
            [r["index"], r["mode"], r["warmup"], r["success"], num(r["sampler_wall_s"]),
             num(r["decode_wall_s"]), num(r["request_wall_s"]), r["execution_proof_unchanged"]]
            for r in entry.get("runs", [])]))
        result = entry.get("summary", {})
        for pair in result.get("pairs", []):
            lines.append("")
            lines.extend(table(["Paired metric", "Baseline s", "Candidate s", "Speedup"], [
                [name, num(v["baseline_median_s"]), num(v["candidate_median_s"]), num(v["speedup"])]
                for name, v in pair["metrics"].items()]))
        for q in result.get("rgb_quality", []):
            lines.append("- Run " + str(q["run_index"]) + " " + q["mode"] +
                ": all-frame PSNR " + num(q["psnr_from_all_frame_mse_db"]) +
                " dB; minimum frame PSNR " + num(q["minimum_frame_psnr_db"]) +
                " dB; mean SSIM " + num(q["mean_frame_ssim"], 6) +
                "; minimum SSIM " + num(q["minimum_frame_ssim"], 6) +
                "; frame count " + str(q["frame_count"]) + ".")
        lines.append("")
    lines.extend(release_markdown(summary))
    lines.extend(["## Guard and test evidence", ""])
    lines.extend(table(["Record", "Child rc", "Pre rc", "Post rc", "Same binary", "Current pair", "Tests", "Skipped", "OK"], [
        [r["source"], r["returncode"], r["pre_returncode"], r["post_returncode"], r["binaries_unchanged"],
         r["matches_current_pair"], r["tests_run"], r["tests_skipped"], r["unittest_ok"]]
        for r in summary["guarded_runs"]]))
    lines.extend(["", "A rejected pre-gate means the child was unexecuted. Binary-change exceptions are for explicit builds. Final acceptance requires both complete runtime suites on the same sealed pair.", "", "## Source hashes", ""])
    lines.extend(table(["Artifact", "SHA-256"], [[r["path"], r["sha256"]] for r in summary["sources"]]))
    if summary["read_errors"]:
        lines.extend(["", "Read/parse errors: " + json.dumps(summary["read_errors"], sort_keys=True)])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", default="results/v03_evidence_summary.json")
    parser.add_argument("--out-markdown", default="build/v03_design/REPORT_EVIDENCE_V03_DRAFT.md")
    parser.add_argument("--extra", nargs="*", default=[])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    outputs = [(ROOT / name).resolve() for name in (args.out_json, args.out_markdown)]
    for path in outputs:
        if not path.is_relative_to(ROOT):
            raise ValueError("Output must remain inside the project")
        if path.exists() and not args.overwrite:
            raise ValueError("Output exists; choose a new name or explicit --overwrite")
        path.parent.mkdir(parents=True, exist_ok=True)
    data = clean(generate(args.extra))
    outputs[0].write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    outputs[1].write_text(markdown(data))
    print(json.dumps({"json": rel(outputs[0]), "markdown": rel(outputs[1]),
        "gguf_experiments": len(data["gguf_experiments"]), "attention_experiments": len(data["mission2_attention"]),
        "sequence_experiments": len(data["mission3_sequence"]), "full_suites": len(data["full_suite_evidence"]),
        "e2e_directories": len(data["e2e"]),
        "parse_errors": len(data["read_errors"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
