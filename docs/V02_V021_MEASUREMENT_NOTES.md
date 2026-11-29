# `torch-rdna2` v0.2.0 / v0.2.1 Measurement & Verification Notes

This public snapshot carries the clean-room MIT source tree, build & ELF/spill hygiene gates, unit tests, and sanitized v0.2.1 measurement manifests from RX 6900 XT (`gfx1030`, Ryzen 7 7800X3D, 64 GiB RAM, Ubuntu Linux, ROCm).

## 1. Frozen v0.2.1 Build & Dual-PyTorch Evidence

All 13 HIP translation units were clean-rebuilt (`--rebuild`) for `gfx1030;gfx1031;gfx1032` with `0` VGPR spills, `0` SGPR spills, `0` kernel scratch bytes/lane, and `0` HIP compiler warnings (`2,157` compiled kernel code objects):

- Build manifest (relative paths): [results/build_manifest.json](../results/build_manifest.json)
- Sealed source, binary, and dual-PyTorch test hashes: [results/frozen_manifest_v021.json](../results/frozen_manifest_v021.json)
- PyTorch `2.11.0+rocm10.0.0` (`45/45` passed, `0` skipped): [results/runs/dual-torch211-v021.json](../results/runs/dual-torch211-v021.json)
- PyTorch `2.12.0+rocm10.2.0a20261011` (`45/45` passed, `0` skipped): [results/runs/dual-torch212-v021.json](../results/runs/dual-torch212-v021.json)

## 2. Paired ABBA D=128 Fast Path & Dynamic SpargeAttn (`v0.2.1`)

Raw interleaved `ABBA` CUDA-event timings, input/binary SHA-256 hashes, single-call peak allocator deltas, and numerical errors are recorded in [results/v021_fastpath_and_dynamic_sparge_bench.json](../results/v021_fastpath_and_dynamic_sparge_bench.json).

### Precision Contract
- **FP16 inputs:** Exact Track (`v_dot2c_f32_f16` with FP32 online softmax accumulation and FP16 output).
- **BF16 / FP32 inputs:** FP16-compute mixed-precision fast path. Inputs are converted to FP16 on load inside the kernel (dynamic range `±65504`, `~6e-8` subnormal floor), accumulated in FP32 softmax, and written back in native dtype (backward also converts inputs to FP16). Use PyTorch `SDPBackend.MATH` when full FP32/BF16 exponent range or >11-bit mantissa precision is required.

### Standard `B=2, H=16, S=4096, D=128` Noncausal (Paired ABBA)

| Input dtype | Median (ms) | Throughput (TF/s) | Single-call ΔPeak (MiB) | Output Tensor (MiB) | Sampled FP64 NRMSE |
|---|---:|---:|---:|---:|---:|
| FP16 | `9.4538` | `29.08` | `32.0` | `32.0` | `0.000280` |
| BF16 | `10.0714` | `27.29` | `32.0` | `32.0` | `0.001674` |
| FP32 | `10.0212` | `27.43` | `64.0` | `64.0` | `0.000279` |

### Long Video DiT QKV Replay (`[1, 56, 16200, 128]`, `prefix_tokens=1400`, Paired ABBA)

| Mode | Median (ms) | Paired Speedup | Actual Sparsity | Single-call ΔPeak (MiB) | Full NRMSE vs Native FP32 | Strict Gate (`<=0.05`) |
|---|---:|---:|---:|---:|---:|---|
| Native FP32 Dense (`v0.2.1`) | `268.461` | `1.000×` | `0.0%` | `443.0` | `0.000000` | — |
| FP32 via FP16 Cast Dense | `261.313` | `1.024×` | `0.0%` | `888.0` | `0.000207` | — |
| Dynamic Top-K 50% (`unchecked_opt_in`) | `162.116` | `1.653×` | `45.7%` | `1,337.9` | `0.086030` | Rejected (fallback) |
| Dynamic Top-K 65% (`unchecked_opt_in`) | `125.792` | `2.136×` | `59.3%` | `1,337.9` | `0.145651` | Rejected (fallback) |
| Dynamic CDF `p=0.90` (`unchecked_opt_in`) | `150.595` | `1.786×` | `50.5%` | `1,337.9` | `0.125527` | Rejected (fallback) |
| Native FP16 Dense (`v0.2.1`) | `256.775` | `1.000×` (FP16) | `0.0%` | `222.0` | — | — |
| Dynamic Top-K 65% FP16 (`unchecked_opt_in`) | `120.080` | `2.138×` (FP16) | `59.3%` | `450.5` | `0.145651` (vs FP16) | Rejected (fallback) |

## 3. Summary of v0.2.0 Prior-Art & Workload Findings (Local Study Archive)

Internal raw logs, model checkpoints, prompts, and video artifacts are excluded from this public repository. Key verified v0.2.0 observations on RX 6900 XT (`gfx1030`):

- **D=128 exact FP16 forward:** `28.59 TF/s` (`9.614 ms`) at `B2/H16/S4096` noncausal (`1.074×` vs tested `2kiss` binary), `5.386 ms` Qwen BSHD (`14.0625 MiB` extra peak), winning across causal and 4:1 GQA shapes with bool/additive mask support (masked training falls back to PyTorch `MATH`).
- **D=128 native BSHD/GQA backward:** `15.98 TF/s` noncausal (`2.55×` vs `2kiss`), `14.85 TF/s` causal (`2.31×` vs `2kiss`); causal F+B `28.59 ms` vs PyTorch `MATH` `130.86 ms` (`4.58×`, `8416 → 129 MiB` extra peak). Stretch targets (`16 TF/s` NC / `27 ms` causal F+B) remain unmet because `3 × 26,112 B > 65,536 B` LDS caps DKDV at 2 WGs/CU.
- **Hardware coverage:** Code objects are compiled and metadata-checked for `gfx1030;gfx1031;gfx1032`, while runtime execution and timings are verified on `gfx1030` (RX 6900 XT).
