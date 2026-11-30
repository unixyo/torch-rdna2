#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Build script for torch-rdna2:
1. Compiles all pure C-ABI HIP kernel TUs into one universal fat binary
   librdna2_kernels.so (--offload-arch=gfx1030;gfx1031;gfx1032) using hipcc
   with ZERO PyTorch headers.
2. Enforces 0 VGPR spills, 0 SGPR spills, 0 scratch bytes/lane, and 0 warnings
   across every kernel and every target architecture.
3. Verifies ELF DT_NEEDED hygiene via readelf (only libamdhip64.so.7 + C/C++
   runtime; zero libtorch / libhsa hard dependencies).
4. Compiles the host-only C++ PyTorch stable ABI extension (_C.abi3.so) with
   host g++ (NEVER hipcc!) so one binary spans PyTorch 2.11+rocm10.0 and
   2.12+rocm10.2 without rocthrust-dev.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import time
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent.parent
CSRC = ROOT / "csrc"
HIP_DIR = CSRC / "hip"
BIND_DIR = CSRC / "torch_bindings"
PKG_DIR = ROOT / "python" / "torch_rdna2"
LIB_DIR = PKG_DIR / "_lib"
BUILD_DIR = ROOT / "build"

DEFAULT_ARCHES = ["gfx1030", "gfx1031", "gfx1032"]

# Top-level HIP translation units (sub-included .hip/.inc files are compiled via these TUs)
HIP_TUS = [
    "runtime_info.hip",
    "norm_optim.hip",
    "sdpa_flash_bwd.hip",
    "sdpa_flash_v2.hip",
    "sdpa_flash_v02_d128.hip",
    "sdpa_block_sparse_sage_v3.hip",
    "convrot_k16k.hip",
    "causal_conv3d_v04.hip",
    "causal_vae_aux_v04.hip",
    "gguf_w4a8_gemm.hip",
    "sage_v35.hip",
    "sparge_brick_v03.hip",
    "sdpa_sequence_v03.hip",
    "head_norm_rope.hip",
    "diffusion/rdna2_diffusion.hip",
    "diffusion/rdna2_attention_v3.hip",
    "diffusion/rdna2_attention_v4.hip",
    "diffusion/rdna2_idol_attention_v3.hip",
    "seplab/rdna2_seplab.hip",
    "applio/rdna2_applio_full.hip",
]
HOST_ONLY_TUS = {"runtime_info.hip"}


def detect_bitcode_flags() -> list[str]:
    """Auto-detect Ubuntu ROCm/LLVM-22 device bitcode path if /usr lacks it."""
    env_path = os.environ.get("ROCM_DEVICE_LIB_PATH")
    if env_path and Path(env_path).is_dir():
        return [f"--rocm-device-lib-path={env_path}"]
    candidates = [
        "/usr/lib/llvm-22/lib/clang/22/amdgcn/bitcode",
        "/opt/rocm/amdgcn/bitcode",
        "/usr/lib/x86_64-linux-gnu/amdgcn/bitcode",
    ]
    hipcc = shutil.which("hipcc") or "/usr/bin/hipcc"
    if hipcc.startswith("/usr/"):
        for c in candidates:
            if Path(c).is_dir() and any(Path(c).glob("ocml*.bc")):
                return [f"--rocm-device-lib-path={c}"]
    return []


def parse_resource_log(log_text: str) -> dict:
    kernels = re.findall(r"Function Name:\s*(.+)", log_text)
    vgpr_all = [int(m.group(1)) for m in re.finditer(r"VGPRs Spill:\s*(\d+)", log_text)]
    sgpr_all = [int(m.group(1)) for m in re.finditer(r"SGPRs Spill:\s*(\d+)", log_text)]
    scratch_all = [int(m.group(1)) for m in re.finditer(r"ScratchSize \[bytes/lane\]:\s*(\d+)", log_text)]
    vgpr_spills = [v for v in vgpr_all if v > 0]
    sgpr_spills = [v for v in sgpr_all if v > 0]
    scratch_gt0 = [v for v in scratch_all if v > 0]
    max_vgpr = max(
        [int(m.group(1)) for m in re.finditer(r"VGPRs:\s*(\d+)", log_text)] or [0]
    )
    max_sgpr = max(
        [int(m.group(1)) for m in re.finditer(r"SGPRs:\s*(\d+)", log_text)] or [0]
    )
    max_lds = max(
        [int(m.group(1)) for m in re.finditer(r"(?:LDSByteSize|LDS Size \[bytes/block\]|LocalMemory):\s*(\d+)", log_text)] or [0]
    )
    warnings = [
        ln for ln in log_text.splitlines()
        if re.search(r"\bwarning:", ln, re.IGNORECASE)
        and "remark:" not in ln.lower()
    ]
    return {
        "kernel_code_objects": len(kernels),
        "vgpr_spill_records": len(vgpr_all),
        "sgpr_spill_records": len(sgpr_all),
        "scratch_records": len(scratch_all),
        "vgpr_spill_count": len(vgpr_spills),
        "sgpr_spill_count": len(sgpr_spills),
        "scratch_gt0_count": len(scratch_gt0),
        "warning_count": len(warnings),
        "warnings_sample": warnings[:10],
        "max_vgpr": max_vgpr,
        "max_sgpr": max_sgpr,
        "max_lds": max_lds,
    }


def _resource_diagnostics_complete(tu_rel: str, stats: dict) -> bool:
    co = stats["kernel_code_objects"]
    if tu_rel in HOST_ONLY_TUS:
        return (
            stats["vgpr_spill_records"] == co
            and stats["sgpr_spill_records"] == co
            and stats["scratch_records"] == co
        )
    return (
        co > 0
        and stats["vgpr_spill_records"] == co
        and stats["sgpr_spill_records"] == co
        and stats["scratch_records"] == co
    )


def _newest_mtime(src: Path) -> float:
    mt = src.stat().st_mtime
    for d in (CSRC / "common", src.parent):
        if d.is_dir():
            for p in d.iterdir():
                if not p.is_file():
                    continue
                if p.suffix in {".h", ".hpp", ".cuh", ".inc"}:
                    mt = max(mt, p.stat().st_mtime)
                elif p.suffix == ".hip" and src.parent != HIP_DIR:
                    mt = max(mt, p.stat().st_mtime)
    return mt


def _hipcc_version_sig() -> str:
    try:
        out = subprocess.check_output(["hipcc", "--version"], text=True, stderr=subprocess.STDOUT)
        return " ".join(out.splitlines()[:2]).strip()
    except Exception:
        return "unknown"


def _tu_dependency_hashes(src: Path) -> dict[str, str]:
    deps: dict[str, str] = {src.relative_to(ROOT).as_posix(): sha256_file(src)}
    for d in (CSRC / "common", src.parent):
        if d.is_dir():
            for p in sorted(d.iterdir()):
                if not p.is_file():
                    continue
                if p.suffix in {".h", ".hpp", ".cuh", ".inc"} or (p.suffix == ".hip" and src.parent != HIP_DIR):
                    deps[p.relative_to(ROOT).as_posix()] = sha256_file(p)
    return deps


def _build_cache_key(tu_rel: str, arches: list[str], bitcode_flags: list[str]) -> str:
    src = HIP_DIR / tu_rel
    payload = json.dumps({
        "tu": tu_rel,
        "arches": arches,
        "bitcode": bitcode_flags,
        "hipcc": _hipcc_version_sig(),
        "build_py_sha256": sha256_file(Path(__file__).resolve()),
        "dep_sha256": _tu_dependency_hashes(src),
    }, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compile_hip_tu(tu_rel: str, arches: list[str], bitcode_flags: list[str], obj_dir: Path, log_dir: Path, rebuild: bool = False) -> dict:
    src = HIP_DIR / tu_rel
    safe_name = tu_rel.replace("/", "_").replace(".hip", "")
    obj = obj_dir / f"{safe_name}.o"
    log_path = log_dir / f"{safe_name}.log"
    key_path = obj_dir / f"{safe_name}.cache_key"
    cache_key = _build_cache_key(tu_rel, arches, bitcode_flags)
    if not rebuild and obj.exists() and log_path.exists() and key_path.exists():
        if key_path.read_text(encoding="utf-8").strip() == cache_key and obj.stat().st_mtime >= _newest_mtime(src):
            cached_log = log_path.read_text(encoding="utf-8", errors="ignore")
            stats = parse_resource_log(cached_log)
            if (
                _resource_diagnostics_complete(tu_rel, stats)
                and stats["warning_count"] == 0
                and stats["vgpr_spill_count"] == 0
                and stats["sgpr_spill_count"] == 0
                and stats["scratch_gt0_count"] == 0
            ):
                stats.update({
                    "tu": tu_rel,
                    "obj": str(obj.relative_to(ROOT)),
                    "log": str(log_path.relative_to(ROOT)),
                    "returncode": 0,
                    "seconds": 0.0,
                    "cached": True,
                })
                return stats
    cmd = [
        "hipcc",
        "-O3",
        "-fno-strict-aliasing",
        "-fPIC",
        "-c",
        "-Wall",
        "-Wextra",
        "-Wno-unused-parameter",
        "-Wno-unused-function",
        "-Rpass-analysis=kernel-resource-usage",
        f"-I{CSRC / 'common'}",
        f"-I{src.parent}",
        *bitcode_flags,
        *[f"--offload-arch={a}" for a in arches],
        str(src),
        "-o",
        str(obj),
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    dt = round(time.time() - t0, 2)
    log_path.write_text(proc.stdout, encoding="utf-8")
    if proc.returncode == 0:
        key_path.write_text(cache_key + "\n", encoding="utf-8")
    stats = parse_resource_log(proc.stdout)
    stats.update({
        "tu": tu_rel,
        "obj": str(obj.relative_to(ROOT)),
        "log": str(log_path.relative_to(ROOT)),
        "returncode": proc.returncode,
        "seconds": dt,
        "cached": False,
    })
    return stats


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def readelf_needed(so_path: Path) -> list[str]:
    out = subprocess.check_output(["readelf", "-d", str(so_path)], text=True)
    return re.findall(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]", out)


def build_hip_library(arches: list[str], jobs: int, rebuild: bool = False) -> dict:
    obj_dir = BUILD_DIR / "obj"
    log_dir = BUILD_DIR / "logs"
    obj_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    LIB_DIR.mkdir(parents=True, exist_ok=True)

    missing_tus = [tu for tu in HIP_TUS if not (HIP_DIR / tu).exists()]
    if missing_tus:
        raise RuntimeError(f"Missing required HIP TUs under {HIP_DIR}: {missing_tus}")
    present_tus = list(HIP_TUS)

    bitcode_flags = detect_bitcode_flags()
    print(f"[build] Compiling {len(present_tus)} HIP TUs for {arches} (jobs={jobs}, rebuild={rebuild}, bitcode={bitcode_flags})")

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
        futs = [ex.submit(compile_hip_tu, tu, arches, bitcode_flags, obj_dir, log_dir, rebuild) for tu in present_tus]
        for fut in concurrent.futures.as_completed(futs):
            st = fut.result()
            results.append(st)
            print(
                f"  [{st['tu']}] rc={st['returncode']} dt={st['seconds']}s "
                f"co={st['kernel_code_objects']} max_vgpr={st['max_vgpr']} max_lds={st['max_lds']} "
                f"vspill={st['vgpr_spill_count']} sspill={st['sgpr_spill_count']} "
                f"scratch={st['scratch_gt0_count']} warn={st['warning_count']}"
            )

    results.sort(key=lambda r: r["tu"])
    failures = []
    for st in results:
        if st["returncode"] != 0:
            failures.append(f"{st['tu']}: compile rc={st['returncode']} (see {st['log']})")
        if not _resource_diagnostics_complete(st["tu"], st):
            failures.append(
                f"{st['tu']}: incomplete resource diagnostics "
                f"(co={st['kernel_code_objects']} vrec={st['vgpr_spill_records']} "
                f"srec={st['sgpr_spill_records']} screc={st['scratch_records']})"
            )
        if st["vgpr_spill_count"] > 0 or st["sgpr_spill_count"] > 0 or st["scratch_gt0_count"] > 0:
            failures.append(
                f"{st['tu']}: spill/scratch gate failed "
                f"(v={st['vgpr_spill_count']} s={st['sgpr_spill_count']} scr={st['scratch_gt0_count']})"
            )
        if st["warning_count"] > 0:
            failures.append(f"{st['tu']}: {st['warning_count']} warnings: {st['warnings_sample'][:3]}")
    if failures:
        raise RuntimeError("HIP build gate FAILED:\n  " + "\n  ".join(failures))

    so_out = LIB_DIR / "librdna2_kernels.so"
    link_cmd = [
        "hipcc",
        "-shared",
        "-fPIC",
        *bitcode_flags,
        *[f"--offload-arch={a}" for a in arches],
        *[str(ROOT / st["obj"]) for st in results],
        "-o",
        str(so_out),
    ]
    print(f"[build] Linking {so_out.name} ({len(results)} objects)...")
    t0 = time.time()
    proc = subprocess.run(link_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Link failed (rc={proc.returncode}):\n{proc.stdout}")
    link_warnings = [
        ln for ln in proc.stdout.splitlines()
        if re.search(r"\bwarning:", ln, re.IGNORECASE) and "remark:" not in ln.lower()
    ]
    if link_warnings:
        raise RuntimeError(f"Link produced {len(link_warnings)} warning(s):\n" + "\n".join(link_warnings[:10]))
    link_s = round(time.time() - t0, 2)

    needed = readelf_needed(so_out)
    allowed_prefixes = ("libamdhip64.so.7", "libstdc++.so.", "libm.so.", "libgcc_s.so.", "libc.so.", "ld-linux")
    bad_needed = [n for n in needed if not n.startswith(allowed_prefixes)]
    if bad_needed:
        raise RuntimeError(f"ELF DT_NEEDED hygiene gate failed: disallowed deps {bad_needed} (all={needed})")

    total_co = sum(st["kernel_code_objects"] for st in results)
    print(f"[build] OK {so_out} ({so_out.stat().st_size / 1e6:.2f} MB, {total_co} code objects, link={link_s}s, needed={needed})")
    return {
        "arches": arches,
        "bitcode_flags": bitcode_flags,
        "so_path": str(so_out.relative_to(ROOT)),
        "so_sha256": sha256_file(so_out),
        "so_bytes": so_out.stat().st_size,
        "total_kernel_code_objects": total_co,
        "dt_needed": needed,
        "link_seconds": link_s,
        "tus": results,
    }


def build_stable_cpp_binding(python_bin: str) -> dict:
    src = BIND_DIR / "stable_ops.cpp"
    if not src.exists():
        print("[build] stable_ops.cpp not present yet; skipping C++ binding step.")
        return {"skipped": True}

    probe = subprocess.check_output(
        [
            python_bin,
            "-B",
            "-c",
            (
                "import json, sysconfig, torch; "
                "from pathlib import Path; "
                "tdir = Path(torch.__file__).parent; "
                "print(json.dumps({"
                "'py_inc': sysconfig.get_path('include'), "
                "'torch_inc': str(tdir / 'include'), "
                "'torch_lib': str(tdir / 'lib'), "
                "'cxx11_abi': int(torch._C._GLIBCXX_USE_CXX11_ABI), "
                "'torch_ver': torch.__version__"
                "}))"
            ),
        ],
        text=True,
    )
    info = json.loads(probe)
    out_so = PKG_DIR / "_C.abi3.so"
    log_path = BUILD_DIR / "logs" / "stable_ops_cpp.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    # Host g++ ONLY (never hipcc!) so <torch/csrc/stable/*> never hits <thrust/complex.h>.
    # Link against librdna2_kernels.so via $ORIGIN/_lib (zero hardcoded venv RUNPATH!).
    # Resolve torch C-shim symbols from already-loaded libtorch_cpu.so in the Python process.
    cmd = [
        "g++",
        "-O3",
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-fno-strict-aliasing",
        "-DPy_LIMITED_API=0x030a0000",
        "-DTORCH_TARGET_VERSION=0x020a000000000000ULL",
        "-DUSE_ROCM",
        f"-D_GLIBCXX_USE_CXX11_ABI={info['cxx11_abi']}",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wno-unused-parameter",
        f"-I{info['py_inc']}",
        f"-I{info['torch_inc']}",
        f"-I{CSRC / 'common'}",
        str(src),
        f"-L{LIB_DIR}",
        "-lrdna2_kernels",
        "-Wl,-rpath,$ORIGIN/_lib",
        "-o",
        str(out_so),
    ]
    print(f"[build] Compiling host-g++ abi3 binding {out_so.name} against PyTorch headers ({info['torch_ver']})...")
    t0 = time.time()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log_path.write_text(proc.stdout, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"stable_ops.cpp compile failed:\n{proc.stdout}")

    needed = readelf_needed(out_so)
    # Ensure NO libtorch*, libc10*, or libhsa* hard DT_NEEDED (only librdna2_kernels.so + std C++)
    bad_needed = [
        n for n in needed
        if n.startswith(("libtorch", "libc10", "libhsa", "libpython"))
    ]
    if bad_needed:
        raise RuntimeError(f"_C.abi3.so ABI isolation failed: hard deps {bad_needed} (all={needed})")

    # Verify NO hardcoded venv RUNPATH
    rd_out = subprocess.check_output(["readelf", "-d", str(out_so)], text=True)
    if "/.venv" in rd_out or "/site-packages/" in rd_out:
        raise RuntimeError(f"_C.abi3.so contains hardcoded venv RUNPATH!\n{rd_out}")

    dt = round(time.time() - t0, 2)
    print(f"[build] OK {out_so} ({dt}s, needed={needed})")
    return {
        "so_path": str(out_so.relative_to(ROOT)),
        "so_sha256": sha256_file(out_so),
        "dt_needed": needed,
        "built_with_torch_headers": info["torch_ver"],
        "seconds": dt,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arches", default=",".join(DEFAULT_ARCHES))
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--hip-only", action="store_true")
    ap.add_argument("--cpp-only", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    arches = [a.strip() for a in args.arches.replace(";", ",").split(",") if a.strip()]
    manifest_path = ROOT / "results" / "build_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    if not args.cpp_only:
        manifest["hip"] = build_hip_library(arches, args.jobs, rebuild=args.rebuild)
    if not args.hip_only:
        manifest["cpp_abi3"] = build_stable_cpp_binding(args.python)

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[build] Wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
