# `torch-rdna2`

MIT-licensed, zero-spill Direct HIP Wave32 acceleration suite for **AMD RDNA2 (`gfx1030;gfx1031;gfx1032`)** on Linux ROCm — covering the compute gaps left by PyTorch AOTriton/CK, Triton 3.9+ (`gfx10` removal), and `comfy-kitchen` (`"elementwise_only"` on RDNA2).

## v0.2.1 measured update (FP32/BF16 D128 fast path + Dynamic SpargeAttn)

- **D128 `BM128/BN128 + DPP` fast path extended to BF16 and FP32 I/O (`sdpa_flash_v02_d128.hip`):** Clean `--rebuild` across all 13 HIP TUs produces **`2,157` compiled kernel code objects** for `gfx1030;gfx1031;gfx1032` with `0` VGPR/SGPR spills, `0` kernel scratch bytes/lane, and `0` HIP compiler warnings ([results/frozen_manifest_v021.json](results/frozen_manifest_v021.json), [results/build_manifest.json](results/build_manifest.json)).
  - **Precision contract:** FP16 inputs run on the Exact Track. BF16 and FP32 inputs run an **FP16-compute mixed-precision fast path** (Q/K/V loaded and converted to FP16 for RDNA2 `v_dot2c_f32_f16`, subject to FP16 dynamic range `±65504` and `~6e-8` subnormal floor, with FP32 online softmax accumulation and native dtype output writeback; backward also casts to FP16). The global hook defaults to FP16 only (`sdpa_allow_bf16_fp32=False`).
  - **Paired ABBA standard D128 (`B2/H16/S4096`, noncausal, [results/v021_fastpath_and_dynamic_sparge_bench.json](results/v021_fastpath_and_dynamic_sparge_bench.json)):** **FP16** `9.454 ms` (`29.08 TF/s`, `32.0 MiB` output only, FP64 NRMSE `0.000280`), **BF16** `10.071 ms` (`27.29 TF/s`, `32.0 MiB`, NRMSE `0.001674`), **FP32** `10.021 ms` (`27.43 TF/s`, `64.0 MiB`, NRMSE `0.000279`).
  - **Paired ABBA real H3 QKV (`[1, 56, 16200, 128]`):** Native FP32 I/O fast path runs in **`268.46 ms` (`28.03 TF/s`, `443.0 MiB` output only, zero temporary cast buffers)** vs native FP16 I/O `256.78 ms` (`29.30 TF/s`, `222.0 MiB`).
- **Content-adaptive Dynamic SpargeAttn (`dynamic_block_sparse_sage_attention`, `build_dynamic_sparse_lut`, `DynamicSparseConfig`):** Explicit opt-in per-head `Q_pool @ K_pool^T` Top-K and pooled-score CDF block selection built on the zero-spill `sdpa_block_sparse_sage_v3` kernel (`lut_per_head=True`). Enforces `enabled=True`, `torch.no_grad()`, `S >= 12000`, dense warmup/boundary schedule (`SparseSchedule`), sink block 0 & conditioning prefix anchors (plus optional diagonal blocks), and consistent contiguous BHSD output layout.
  - **Strict gate by default:** `quality=SparseQualityPolicy()` (`max_nrmse <= 0.05`, `min_cosine >= 0.999`) is enabled by default; on the real H3 `[1, 56, 16200, 128]` layer all three tested sparse configs exceed `0.05` NRMSE and fall back to dense under the strict gate. Bypassing per-call dense checks requires explicitly passing **both** `quality=None` and `allow_unchecked=True` (`quality_mode="unchecked_opt_in"`).
  - **Paired ABBA real H3 (`[1, 56, 16200, 128]`, `prefix_tokens=1400`, `unchecked_opt_in`):**
    - FP32 I/O vs paired native FP32 dense (`268.0–268.9 ms`, `443.0 MiB` peak): **Top-K 50%** (actual `45.7%`) `162.12 ms` (`1.653×`, NRMSE `0.0860`, cos `0.9964`), **Top-K 65%** (actual `59.3%`) `125.79 ms` (`2.136×`, NRMSE `0.1457`, cos `0.9899`), **CDF `p=0.90`** (actual `50.5%`, mean-pooled softmax mass) `150.60 ms` (`1.786×`, NRMSE `0.1255`, cos `0.9925`) — single-call allocator peak `1,337.9 MiB` (`3.02×` dense FP32).
    - FP16 I/O vs paired native FP16 dense (`256.78 ms`, `222.0 MiB` peak): **Top-K 65%** `120.08 ms` (`2.138×`, NRMSE `0.1457`, single-call peak `450.5 MiB`). Note: querying `actual_sparsity` in CDF mode (`build_dynamic_sparse_lut` or `return_info=True`) performs one GPU→CPU count readback.
  - Existing v0.2.0 static `make_video_sparse_plan` / `block_sparse_sage_attention` and strict `SparseQualityPolicy` contracts are preserved unchanged.
- **Dual-PyTorch verification:** One clean-rebuilt `abi3` + HIP binary pair passes **`45/45` unit tests (`0` skipped)** on both `PyTorch 2.11.0+rocm10.0.0` and `PyTorch 2.12.0+rocm10.2.0a20261011` with `cuda_initialized_after_import=false` ([results/frozen_manifest_v021.json](results/frozen_manifest_v021.json)).

## v0.2.0 measured update

- **D128 exact FP16 forward:** 28.59 TF/s at B2/H16/S4096, 1.074× faster than the tested 2kiss binary; Qwen BSHD 5.386 ms with 14.0625 MiB extra peak memory. Causal and GQA4 comparisons also win. Bool/additive masks preserve native API semantics, and masked training uses MATH.
- **Native BSHD/GQA backward:** 128-thread D128 DKDV/DQ, deterministic KV-owner accumulation and reduced temporary memory. D128 backward is 2.55× / 2.31× faster than the tested 2kiss binary (noncausal / causal). Whole-Bwd 16–18 TF/s and causal F+B 27 ms stretch goals remain unmet: 15.9766 / 14.8502 TF/s and 28.5884 ms.
- **Guarded video sparse attention:** SGPR-LUT Sage v3 with explicit opt-in, warmup/boundary dense execution, sink/prefix/anchor retention, 3D-local union masks and sampled quality rejection. Synthetic raw throughput improves, but all six synthetic quality cases fall back. A verified real H3 step/block replay also rejects all three tested sparsities: raw 1.78–2.96× gains become 0.70–0.79× public effective ratios after quality checks and dense fallback. The current sparse candidates do not establish usable video acceleration.
- **One production pair:** 2,181 compiled kernel resource records across gfx1030/1031/1032, zero compiler warnings/spills/scratch; the same host-g++ abi3/HIP pair passes 36/36 tests on each of PyTorch 2.11 and 2.12.
- **Measured application runs:** Anima 1024²/30 steps reaches 1.768× denoise speedup with an explicit model adapter; Qwen 960×640 reaches 1.886× denoise and 3.093× VAE speedup after preserving the native model's additive-mask semantics. Actual 30-second Roformer/PoPE audio runs reach 2.698× / 1.676× and both pass the 68 dB SNR gates. H3 completes a dense 124-frame, 640×640, 24 fps video through the original decoder; this single instrumented smoke is not a paired video speed or quality claim. The seeded synthetic 12-layer LoRA step is 4.273× faster; its cross-implementation update-delta NRMSE is 0.1965, so this does not establish equivalent training trajectories. Full details and precision limits are in the report.
- The default SDPA hook is the FP16 track and respects a caller's forced MATH backend. BF16/FP32 conversion and application-specific adapters are explicit choices. Quantized sparse modes are separate opt-ins.

See [docs/V02_V021_MEASUREMENT_NOTES.md](docs/V02_V021_MEASUREMENT_NOTES.md) for measurement details, numerical limits, and verified workload summaries. [results/frozen_manifest_v021.json](results/frozen_manifest_v021.json) seals the v0.2.1 source, binary, build, and dual-PyTorch test hashes.

## Preserved v0.1.0 baseline measurements (RX 6900 XT `gfx1030`)

- **Universal 3-Arch Fat Binary (`librdna2_kernels.so`):** `2,037` compiled kernel resource records across `gfx1030;gfx1031;gfx1032` with **`0` VGPR spills, `0` SGPR spills, `0` scratch bytes, `0` warnings**, linking ONLY `libamdhip64.so.7` + standard C/C++ runtime (HSA CU topology probed lazily via `dlopen`).
- **Dual-PyTorch `abi3` Binding (`_C.abi3.so`):** Compiled strictly with host `g++` against `<torch/csrc/stable/*>` (zero `rocthrust-dev`, zero hardcoded venv `RUNPATH`). One single binary passes `15/15` unit tests on **both** `PyTorch 2.11.0+rocm10.0.0` and `PyTorch 2.12.0+rocm10.2.0a20261011`.
- **Zero-Side-Effect Import + Official Reversible SDPA Override:** `import torch_rdna2` mutates nothing; `with torch_rdna2.enabled():` hooks `F.scaled_dot_product_attention` through PyTorch's `SDPBackend.OVERRIDEABLE` Fwd+Bwd autograd path, honors `with sdpa_kernel(SDPBackend.MATH):`, and restores cleanly on `disable()`.
- **Measured v0.1.0 Speedups vs PyTorch Native:**
  - `FA2 Fwd+Bwd` via `F.scaled_dot_product_attention`: **`6.23×`** (`D=64`, `116.07 → 18.64 ms`, `−8.05 GiB` VRAM) and **`3.62×`** (`D=128`, `131.22 → 36.27 ms`, `−8.09 GiB` VRAM).
  - `12-Layer Transformer + LoRA Training Step (S=2048)`: **`4.15×`** (`309.53 → 74.67 ms`, `−3.70 GiB` VRAM, finite grads, `ExactFP64AdamW`).
  - `SDPA Fwd`: `Qwen BSHD` **`7.15×`** (`7.33 ms`, **`14.1 MiB`** ΔVRAM), `4096 Causal` **`9.53×`**, `4:1 GQA Causal` **`9.52×`**, `Roformer Single-Tile 9208×1×62` **`15.5×`** (`0.660 ms`, `1.54×` faster than `2kiss` batched), `Idol D=64 12294` **`21.45 TF/s`** (`18.0 MiB`, #1 exact), `PoPE 128/64` **`13.24 ms @ 70.0 MiB`**.
  - `INT8 Linear` (`Unlimited-K BF16 ConvRot256 + 0-ULP v_dot4 GEMM`): `H3 to_out [4800, 5376, 7168]` **`10.86×`** (`5.55 ms`, `68.1 TOPS`), `H3 mlp.fc2 [4800, 14336, 5376]` **`9.59×`** (`11.50 ms`, `68.4 TOPS`).

## Quick Start (Build from Source on Linux ROCm)

Prebuilt `.so` binaries are not committed to Git. Requires Linux, ROCm `hipcc`, `g++`, and ROCm-enabled `torch>=2.11` (verified on PyTorch `2.11+rocm10.0` and `2.12+rocm10.2` with `gfx1030`):

```bash
export MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1=0
export MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53=0

# 1. Compile universal gfx1030;gfx1031;gfx1032 HIP fat binary + host-g++ abi3 extension
python3 -B scripts/build.py --jobs 6 --python "$(which python)"

# 2. Install editable (or set PYTHONPATH=python)
pip install --no-build-isolation --no-deps -e .

# 3. Verify hardware profile, benchmarks, and unit tests
python -B -m torch_rdna2 doctor
python -B -m torch_rdna2 bench
python -B -m unittest discover -s tests -v
```

> **Note on `torch.compile`:** Eager execution is the primary verified path. Custom `torch_rdna2::*` ops return integer status codes checked by the Python wrappers in eager mode; `torch.compile` fake registrations return `0` and are not a substitute for eager runtime error checks.

```python
import torch
import torch.nn.functional as F
import torch_rdna2

with torch_rdna2.enabled():
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
```

## Sparse plan setup

Prepare and move sparse LUT plans before entering `torch.inference_mode()`. If the application already has an outer inference context, explicitly create normal tensors for the plan:

```python
from torch_rdna2.sparse import make_video_sparse_plan

with torch.inference_mode(False):
    plan = make_video_sparse_plan(
        verified_video_grid,
        prefix_tokens=verified_prefix_tokens,
        device=q.device,
    )
```

Keep the prepared plan for guarded attention calls under `no_grad()` or inference mode. Its normal tensor version counters detect mutations. Creating a plan or allocating a new device copy inside inference mode without the explicit setup block currently raises an `_version` error. Plan construction is outside reported attention timings; only use a grid and token order established for the actual model.

## License

MIT — see [LICENSE](LICENSE). Clean-room implementation with automated license & build hygiene gates in `tests/`.
