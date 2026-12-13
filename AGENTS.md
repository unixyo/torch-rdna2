# AGENTS.md — install and verify `torch-rdna2` (`v0.4.0`)

For coding agents asked to install this repository on a user's PC. Host pre-flight, hard stops, isolation rules and the completion contract are shared by all RDNA 2 repositories and live in the hub: <https://github.com/unixyo/rdna2-gfx1030-ai-handbook/blob/main/AGENTS.md>. Read it first; this file only adds what is specific to `torch-rdna2`.

## Scope

- **Release:** tag `v0.4.0` = commit `6c7565b63d42f31b680641f60fdaa051de12ff29`.
- **Targets:** one fat binary for `gfx1030;gfx1031;gfx1032`. Runtime measurements were taken on an RX 6900 XT (`gfx1030`) only; compiling for `gfx1031` / `gfx1032` is not a test on those cards.
- **No individual environment support:** if a gate below fails, report the exact output to the user; the maintainer does not troubleshoot individual machines.

## Requirements

- Linux, a discrete `gfx1030` / `gfx1031` / `gfx1032` GPU usable by the user (`render` / `video` groups), no `HSA_OVERRIDE_GFX_VERSION`.
- A HIP 7 `hipcc` that can target `gfx1030;gfx1031;gfx1032`, host `g++`, `readelf` (binutils). The build's ELF gate requires `librdna2_kernels.so` to link `libamdhip64.so.7`, so an older HIP toolchain fails there. The `v0.4.0` build manifest was produced with Ubuntu's packaged `hipcc` (HIP `7.15`).
- Python `>= 3.10` with its development header `Python.h`, and a dedicated virtualenv (`$VENV` below, created as in the hub's "PyTorch virtualenv") with a ROCm PyTorch `>= 2.11` and `setuptools >= 77.0.3`. The editable install runs with `--no-build-isolation`, so the venv's own setuptools must read `pyproject.toml`'s `license = "MIT"`. Verified PyTorch builds: `2.11.0+rocm10.0.0` and `2.12.0+rocm10.2.0a20261011`.

Pre-checks (all inside `$VENV`; never install into the system Python):

```bash
"$VENV/bin/python" -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available(), torch.cuda.get_device_properties(0).gcnArchName)"
"$VENV/bin/python" -c "import setuptools; print('setuptools', setuptools.__version__)"   # upgrade with "$VENV/bin/pip" install "setuptools>=77.0.3" if older
"$VENV/bin/python" -c "import os, sysconfig; p = os.path.join(sysconfig.get_paths()['include'], 'Python.h'); print(p, os.path.isfile(p))"
HIPCC=$(command -v hipcc); echo "hipcc: $HIPCC"                                       # scripts/build.py uses the first hipcc on PATH
"$HIPCC" --version | grep -m1 'HIP version'                                        # expect "HIP version: 7.x"
ROCM_ROOT=$("$(dirname "$HIPCC")/hipconfig" --rocmpath); echo "ROCm root of that hipcc: $ROCM_ROOT"
bash -c 'for d in "$1/lib" "$1/lib64" "$1/lib/$(gcc -print-multiarch)"; do if [ -e "$d/libamdhip64.so.7" ]; then echo "found: $d/libamdhip64.so.7"; exit 0; fi; done; echo "libamdhip64.so.7 not found under $1" >&2; exit 1' _ "$ROCM_ROOT"
```

Expected: a `+rocm` PyTorch with `True` and your `gfx103x` as device `0`; setuptools `77.0.3` or newer; `Python.h ... True`; HIP 7 from the `hipcc` the build will use; and a `found: .../libamdhip64.so.7` line with exit status `0` from the last command, which looks under that `hipcc`'s own ROCm root in `lib`, `lib64` and the multiarch directory a distribution package uses (e.g. `/usr/lib/x86_64-linux-gnu` for Ubuntu's `/usr/bin/hipcc`); one of the three is enough, and exit status `1` means none of them has it. A `libamdhip64.so.7` that belongs to another ROCm does not count: put the intended ROCm's `bin` first on `PATH` and check again.

### Device libraries and the privacy gate

`scripts/build.py` chooses the device bitcode path like this, and writes the chosen flag into `results/build_manifest.json`:

| Toolchain | What to do | What the manifest records |
|---|---|---|
| Ubuntu / system `hipcc` under `/usr` | nothing; the LLVM 22 bitcode (or `/opt/rocm/amdgcn/bitcode`) is found by itself | a system path such as `/usr/lib/llvm-22/...` |
| User-local ROCm (for example a TheRock tree in your home directory) with its `bin` first on `PATH` | leave `ROCM_DEVICE_LIB_PATH` **unset**; that `hipcc` uses its own device libraries | no bitcode flag |
| `ROCM_DEVICE_LIB_PATH` set | only for a system location outside `/home` and `/mnt` | that path |

`tests/test_license_hygiene.py` rejects paths under `/home`, `/mnt` and `/Users` in `results/build_manifest.json` and the other public files. If you point `ROCM_DEVICE_LIB_PATH` under your home directory, the build succeeds and that test then fails, by design. Fix it by unsetting the variable and rebuilding; do not edit or skip the test, and never commit a locally built `results/build_manifest.json`.

## Install

```bash
git clone --branch v0.4.0 https://github.com/unixyo/torch-rdna2.git
cd torch-rdna2
git rev-parse HEAD        # expect 6c7565b63d42f31b680641f60fdaa051de12ff29

export MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1=0
export MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53=0   # MIOpen with rocm-libraries#6935, e.g. ROCm 10.0 and 10.2
export MIOPEN_DEBUG_CONV_DIRECT_OCL_WRW53=0   # the same switch under the name MIOpen uses in ROCm 7.2.x and earlier

# 1. HIP fat binary (gfx1030;gfx1031;gfx1032) + host-g++ abi3 extension
python3 -B scripts/build.py --jobs 6 --python "$VENV/bin/python"

# 2. Editable install into the venv (or use PYTHONPATH=python instead)
"$VENV/bin/pip" install --no-build-isolation --no-deps -e .
```

- Keep the default `--arches`. `tests/test_build_gate.py` requires the manifest to list exactly `gfx1030`, `gfx1031`, `gfx1032`.
- The build stops with `HIP build gate FAILED` on any VGPR / SGPR spill, scratch use or compiler warning, and with an ELF hygiene error if `librdna2_kernels.so` links anything beyond `libamdhip64.so.7` and the C/C++ runtime or if `_C.abi3.so` hard-links `libtorch*` / `libc10*` / `libhsa*` / `libpython*` or carries a venv `RUNPATH`. Report such a failure with its log lines (`build/logs/`); do not edit kernels or the gate.
- The build rewrites the tracked file `results/build_manifest.json`; `git status` showing it as modified is expected.
- These variables switch off two MIOpen solvers on `gfx1030`, `ConvHipImplicitGemmV4R1Fwd` and `ConvOclBwdWrW53`; the two `WRW53` lines are one switch under its two names, and each MIOpen build reads only one of them. On an RX 6900 XT with MIOpen 3.5.1, 3.6.0 and 3.6.2, MIOpen chose `ConvHipImplicitGemmV4R1Fwd` and gave wrong FP16 convolution output for all three forward shapes tested when `torch.backends.cudnn.benchmark = True`, and for two of them with `MIOPEN_FIND_MODE=NORMAL`; with the V4R1 variable set, all three were correct ([ROCm/rocm-libraries#17748](https://github.com/ROCm/rocm-libraries/issues/17748)). The [handbook](https://github.com/unixyo/rdna2-gfx1030-ai-handbook) also recorded NaN FP32 weight gradients from `ConvOclBwdWrW53` under NORMAL find on ROCm 10.0 and 10.2. Keep them exported in every shell that runs the package.

## Verification gates

Run in this order.

### 1. CPU-only checks (no GPU work)

```bash
python3 -B -m unittest discover -s tests -p 'test_license_hygiene.py' -v
python3 -B -m unittest discover -s tests -p 'test_build_gate.py' -v
```

**Pass:** each prints `Ran 3 tests` and `OK`. `test_build_gate.py` reads the freshly written manifest and the two `.so` files with `readelf`, so it fails if step 1 of the install did not finish.

### 2. Hardware check

```bash
"$VENV/bin/python" -B -m torch_rdna2 doctor
```

**Pass:** look for `torch-rdna2 0.4.0`, `MIOpen gfx1030 guards OK: True`, and a `GPU <n>: gfx103x tier=...` line for the selected card. Confirm all three exports above: the pinned tag checks only the HIP name of WRW53, not the OCL name. A plain `doctor` exits 0 even for a failed guard check.

On `main` only, `doctor --strict` checks both WRW53 names and exits 1 after printing the report if `miopen_guards.ok` is false. It also works with `--json`. The tag does not support this flag. Check the GPU line separately in either case.

### 3. Full test suite (GPU)

```bash
"$VENV/bin/python" -B -m unittest discover -s tests -v
```

**Pass:** `Ran 140 tests` followed by `OK`, with no failures, errors or skips. The published run record, `results/frozen_v04_vae.json` (`dual_torch_tests`), shows 127 tests run and passed with 0 skips on both PyTorch `2.12.0+rocm10.2.0a20261011` and `2.11.0+rocm10.0.0` on `gfx1030`, for the pre-release frozen build; the 13 tests in `tests/test_audit_fixes_v04.py` were added after it, and no published record shows a 140-test run. Run it on an idle GPU.

### 4. Optional microbenchmark

```bash
"$VENV/bin/python" -B -m torch_rdna2 bench
```

It prints timings for SDPA and one INT8 GEMM shape. There is no pass threshold; report the numbers as the user's own measurements.

## Using it

- SDPA hook (reversible, default exact FP16 track): `with torch_rdna2.enabled(): ...` around `F.scaled_dot_product_attention` calls.
- Wan 2.1 / Wan 2.2 causal VAE decode (inference, FP16 weights and latents on the RDNA 2 GPU): `with torch.no_grad(), torch_rdna2.causal_vae_accelerated(vae): vae.decode(z)`. Unsupported module structures and non-RDNA 2 GPUs keep their original methods.
- ComfyUI: `torch_rdna2.install_comfy_bridge()` (reversible dispatch and VRAM hooks) and, for an already initialized ComfyUI-GGUF runtime, `torch_rdna2.comfy_gguf_bridge()`. Both are explicit opt-ins; importing the package changes nothing.
- Precision contracts, the approximate (Sage, sparse) APIs and their limits are in [`README.md`](README.md) and [`REPORT_TORCH_RDNA2_V04_VAE.md`](REPORT_TORCH_RDNA2_V04_VAE.md). Eager mode is the verified path; `torch.compile` is not.

## Do not run

`scripts/run_guarded_v03.py`, `scripts/run_comfy_e2e_v03.py` and similar replay scripts are the maintainer's internal canonical replay: they need local model weights, specific ComfyUI / GGUF runtimes and a machine-specific protected-repository manifest that is not in this repository. They are not an install check.

## Report

Follow the hub's completion contract. Include the commit, the `hipcc` and PyTorch versions, the `[build] OK` lines (code-object count), the `doctor` output, and the `Ran ... tests` / `OK` lines of gates 1 and 3.
