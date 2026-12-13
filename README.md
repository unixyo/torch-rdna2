# torch-rdna2

**On AMD RDNA2 (`gfx1030`) with Linux ROCm, ComfyUI's Wan-family VAE (variational autoencoder) decoded 2.0–2.5× faster with less memory on one RX 6900 XT (16 GB).**

MIOpen convolutions were reported slow on these cards before ([pytorch#146998](https://github.com/pytorch/pytorch/issues/146998); RX 6800 on Windows, [shino.dev](https://shino.dev/posts/comfyui-rx6800/)).
Version 0.4 replaces supported Wan-family VAE convolutions with its own FP16 kernels inside a scope you open explicitly (unsupported calls fall back to PyTorch/MIOpen).

**Pre-release frozen build.** The `v0.4.0` tag installed below is a later build with changed code. For it, the report's post-audit section gives repeat timings on the release checkout of 2.50×, 2.28× and 2.03× (rows in order); their raw records are not published.

| Decode | ComfyUI WanVAE module, unpatched (called directly) | torch-rdna2 | PyTorch peak allocated GPU memory |
| --- | ---: | ---: | ---: |
| Qwen-Image VAE¹ (Wan 2.1 architecture), synthetic 81-frame 640×640 decode | 38.27 s | 15.39 s (2.49×) | 7167 → 1537 MiB |
| Same weights, one 1024×1024 image | 502 ms | 220 ms (2.28×) | 2592 → 1421 MiB |
| Qwen-Image 2.1 VAE², one 1024×1024 RGBA frame | 1188 ms | 587 ms (2.02×) | 9703 → 2610 MiB |

Both arms: FP16, same weights and seeded synthetic latent, PyTorch 2.12.0+rocm10.2.0a20261011 (a pre-release build), HIP 7.17, and both install-guide MIOpen switches at 0. Not default MIOpen: the install guide switches those two `gfx1030` solvers off for documented failure modes ([AGENTS.md](https://github.com/unixyo/torch-rdna2/blob/main/AGENTS.md), [rocm-libraries#17748](https://github.com/ROCm/rocm-libraries/issues/17748)).
Per arm, video: one warm-up, one timed decode; images: three warm-ups, median of seven. Memory includes weights and output.
In the video row, torch-rdna2 also splits the decoder's convolution tail into spatial tiles; the report's full 81-frame check on an intermediate build found tiled and untiled output bitwise identical. ComfyUI's own tiled VAE decode was not compared.
RGB PSNR (peak signal-to-noise ratio) against the original FP32 decoder, same latents: 76–83 dB; Qwen-Image 2.1 alpha: 74.9 dB.

¹ `qwen_image_vae.safetensors`, Wan 2.1 architecture ([Qwen-Image report](https://arxiv.org/html/2508.02324)); official Wan 2.1 weights not measured. Not a Wan generation run. The report and release page call rows 1 and 2 “Wan 2.1” and “Anima”.
² `qwen_image_2.1_vae_bf16.safetensors`, cast to FP16.

**Not:** a ComfyUI node; the VAE path is inference-only; sampling not benchmarked; no Windows. Verified on the ComfyUI Wan modules above only. ComfyUI's [PR #17270](https://github.com/Comfy-Org/ComfyUI/pull/17270) (open draft, BF16, RTX 4090) also cuts VAE memory; not compared.

### Try it

Needs Linux and HIP 7 `hipcc`; checks are in [`AGENTS.md` on `main`](https://github.com/unixyo/torch-rdna2/blob/main/AGENTS.md) (the tag has no copy).

```bash
VENV=/path/to/venv   # a virtualenv that already holds ROCm PyTorch 2.11+
"$VENV/bin/pip" install "setuptools>=77.0.3"   # the tag's pyproject.toml says >=68; the install below uses this venv's setuptools
git clone --branch v0.4.0 https://github.com/unixyo/torch-rdna2.git && cd torch-rdna2
export MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1=0
export MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53=0   # MIOpen with rocm-libraries#6935, e.g. ROCm 10.0 and 10.2
export MIOPEN_DEBUG_CONV_DIRECT_OCL_WRW53=0   # the same switch under the name MIOpen uses in ROCm 7.2.x and earlier
python3 -B scripts/build.py --jobs 6 --python "$VENV/bin/python"
"$VENV/bin/pip" install --no-build-isolation --no-deps -e .
"$VENV/bin/python" -B -m torch_rdna2 doctor
```

**MIOpen checks:** Keep all three exports above on both versions. The `v0.4.0`
tag checks only the HIP spelling of WRW53, so a passing report there does not
verify the OCL spelling needed by older MIOpen builds. On `main`, `doctor`
checks both spellings. Both checkouts report version `0.4.0`.

**CI on main only:** `python -m torch_rdna2 doctor --strict --json` prints the
same report and exits 1 if `miopen_guards.ok` is false. Omit `--json` for text.
Without `--strict`, guard failures are diagnostic only (exit 0). The flag does
not check GPU eligibility or run kernels. The tag has no `--strict` flag.

```python
import torch, torch_rdna2
# comfy.sd.VAE is not an nn.Module: pass its first_stage_model (FP16 weights and latent on the GPU)
# also export all three MIOPEN_DEBUG_* lines above in the ComfyUI process; this scope does not check them
model = comfy_vae.first_stage_model
with torch.no_grad(), torch_rdna2.causal_vae_accelerated(model):
    frames = model.decode(latent)
```

**Support:** none for individual machines; `AGENTS.md` is written for you or your coding agent.

Full method and limits: [REPORT_TORCH_RDNA2_V04_VAE.md](REPORT_TORCH_RDNA2_V04_VAE.md).

## v0.4 causal VAE convolution

The v0.4 engine provides inference-only FP16 `fp16_conv3d` and
`fp16_conv2d` with native NDHWC/NHWC storage, FP32 `v_dot2_f32_f16`
accumulation, optional bias/residual, and no convolution scratch allocation.
It implements direct convolution on Wave32; it does not require WMMA/MFMA.
Logical PyTorch tensor dimensions remain NCDHW/NCHW.

```python
import torch
import torch_rdna2 as rd

# Preserve the existing Wan model and decode API. Scope is reversible.
vae.eval().requires_grad_(False)
with torch.no_grad(), rd.causal_vae_accelerated(vae) as acceleration:
    decoded = vae.decode(z)  # z and model weights: FP16 on the same RDNA2 GPU
    counters = dict(acceleration.stats)
```

The scoped runtime recognizes the supported Wan 2.1 and Wan 2.2 module
structures. It uses a virtual zero/cache/current temporal input instead of
materializing causal padding, retains channels-last storage between layers,
caches packed filters, and preserves the model's per-pixel RMS normalization
rounding stages. Supported Wan 2.1 videos use exact spatial tiles after the
global-attention prefix. The complete native temporal decode order and
spatial halos are retained. Unsupported module structures and non-RDNA2 GPUs
keep their original method, and leaving the context restores the original
instance methods. If weights are mutated in place via raw `weight.data.copy_()`
while a handle stays open, call `acceleration.invalidate_weights()` (or pass
`cache_weights=False`); `model.to(...)` and `load_state_dict(...)` invalidate
packed weight caches automatically.

The standalone operations are also available without a model scope:

```python
with torch.no_grad():
    y3 = rd.fp16_conv3d(x3, weight3, bias, padding=(1, 1, 1))
    y2 = rd.fp16_conv2d(x2, weight2, bias, padding=(1, 1))
    yc = rd.causal_conv3d(
        current, weight3, bias, cache_x=previous,
        padding=(0, 1, 1), causal_padding=2,
    )
```

Inputs and weights are FP16 on one RDNA2 GPU. The public wrappers normalize
layouts when necessary; native calls allocate only their output. Bias and
optional residual are added in the FP32 epilogue before the output is rounded
to FP16. These operations have no training backward. Importing the package
does not activate the VAE scope or change the model.

**Memory accounting:** zero convolution workspace does not mean zero total
GPU allocation. Inputs, outputs, activations, persistent packed weights and
the causal feature cache remain part of the reported peak. Layout conversion
and the first weight pack are not described as zero-copy; the eliminated
copies are the causal concatenations and specifically verified resampling
intermediates.

See [the v0.4 engineering report](REPORT_TORCH_RDNA2_V04_VAE.md) for exact
workloads, runtime versions, quality metrics, timing and memory evidence,
dispatch/resource limits, and the status of every acceptance gate.

## v0.3.0 gfx1030 capstone

The measured v0.3 implementation adds packed GGUF W4A8, Sage v3.5, guarded
video bricks, D256 forward, packed variable-length/window attention and fused
head RMSNorm/RoPE. [REPORT_TORCH_RDNA2_V03.md](REPORT_TORCH_RDNA2_V03.md)
records the mathematics, exact comparisons, corrected failures and unmet targets.

- **Same binary pair, two runtimes:** 2,901 code objects for gfx1030/1031/1032
  in the v0.3.0 capstone (3,258 code objects in v0.4), zero compiler
  spills/scratch/warnings, and **80/80 tests with zero skips** on both PyTorch
  2.11+rocm10.0 and 2.12+rocm10.2 in the initial v0.3 freeze
  ([Frozen v0.3 evidence](results/frozen_manifest_v03.json)), extended to
  **85/85 tests** after v0.3 post-audit hardening (current build manifest:
  [results/build_manifest.json](results/build_manifest.json)).
- **Direct packed Q4_0/Q4_K/Q5_K/Q8_0 W4A8:** no full dequantized weight buffer;
  FP32 Q8_1 scale/sum metadata, 64 MiB compressed-weight N slabs and non-temporal
  output stores. Real H3 Q4_0/Q5_K measurements reach **24.43–36.80 effective
  TOPS**. The 42/36 TOPS floors remain unmet, and two large Q5_K cases lose to the
  tested FP16 path. [Final GGUF measurements](results/v03_gguf_bench05.json).
- **Sage v3.5:** real H3 capture **207.105 ms / 36.33 TF/s / 1.333×** over
  paired legacy Sage, with sampled FP64 NRMSE 0.009414 and deterministic
  fixed-input attention repeats.
  D128 `sage_attention(mode="sage_v3")` now selects v3.5; the global SDPA hook
  continues to default to exact-topology `sdpa_approx="none"`.
- **4×4×4 video bricks:** output-inclusive allocation peak falls from the
  historical raster **1337.887 MiB to 698.807 MiB**; new output-excluded
  temporary memory is **255.838 MiB**. All evaluated H3 sparse policies fail the
  strict quality gate and return dense. Raw sparse speedups are **not** usable
  E2E speedups. Additional unchecked H3 `640²×124f` E2E checks (`topk 50%/65%`)
  likewise show negligible end-to-end gain (`152.3 / 148.9 s` vs `149.8 s`
  same-session Sage v3.5 dense) under 16 GiB `--lowvram` offload pressure, so
  `Fused GGUF W4A8 + Sage v3.5` remains the recommended H3 experimental path.
  Sage2 v5 was rejected for spills and is not shipped.
- **D256/sequence/fusion:** D256 reaches **19.99 TF/s / 2.28× MATH** (below its
  stretch targets); packed forward/F+B are **1.41×/1.52×** a per-sequence Flash
  loop. Native causal window(128,0) is **60.43× dense masked MATH** for the
  measured case, and fused RMSNorm/RoPE is **8.18× the measured eager sequence**.
  [Sequence measurements](results/v03_sequence_bench01.json).
- **H3 application measurements:** all seven 640×640×124f runs completed;
  paired sampler **207.78→141.33 s (1.470×)** and request **247.35→180.94 s
  (1.367×)**. [Full H3 evidence](results/e2e_v03/h3_pair01/summary.json).
  The combined approximate profile remains **experimental**: candidate quality
  versus the scoped FP32 reference is **29.92–33.62 dB / SSIM 0.97078–0.98709**,
  and its two repeats differ by **29.20 dB / SSIM 0.96752**.
  [Repeat measurements](results/v03_h3_repeat_quality.json).
  Removing packed GGUF still leaves **33.26 dB / SSIM 0.98543** repeat agreement;
  [the completed ablation](results/v03_h3_no_gguf_quality.json) does not establish
  the cause.
- **Anima application measurements:** all seven **1024²/30-step** runs completed,
  including **840 functional fused norm calls per candidate**. Sampler timing is
  **44.996→44.611 s (1.009×)**. Candidate reference agreement is **22.83 dB /
  SSIM 0.87764**, versus baseline **37.75 dB / 0.99185**; both measured pairs are
  individually RGB-bitwise repeatable. Follow-up single-factor isolation
  ([v03_anima_ablation_audit.json](results/v03_anima_ablation_audit.json)) confirms
  that `head_rmsnorm_rope` alone achieves **38.21 dB / SSIM 0.99221** vs dense FP32
  (**42.58 dB / SSIM 0.99738** vs baseline), whereas `Sage v3.5` alone accounts for
  the **23.39 dB / SSIM 0.89360** 30-step shift. Accordingly, `head_rmsnorm_rope`
  is accuracy-safe while the combined approximate `Sage v3.5` profile is **not
  recommended as a default** for Anima. [Full Anima evidence](results/e2e_v03/anima_pair02/summary.json).

### Public checkout vs internal canonical replay
- **Public checkout (this repository):** Self-contained clean-room MIT source build (`scripts/build.py --jobs 6`), hardware check (`python -m torch_rdna2 doctor`), microbenchmarks (`python -m torch_rdna2 bench`), and full dual-PyTorch unit suite (`python -m unittest discover -s tests -v`).
- **Internal canonical replay:** Scripts such as `scripts/run_guarded_v03.py` and `scripts/run_comfy_e2e_v03.py` require local model weights, ComfyUI/GGUF runtimes (with `comfy_kitchen` supporting `rms_rope_split_half`), and the local machine's protected-repo manifest (`check_protected_and_gpu.py`), which are intentionally excluded from public exports.
- **Public export hygiene:** The [public export policy](results/v03_public_export_policy.json) keeps machine-specific protection settings, local operational scripts, and private historical records out of public releases. Thirteen older root JSONs have [portable copies with original/derived hashes](results/v03_legacy_evidence_portability.json). Note that the standalone `cdf=0.999` calibration in [v03_brick_cdf999_calibration.json](results/v03_brick_cdf999_calibration.json) was measured on intermediate HIP binary `51663379…`, whereas all final v0.3.0 tables use the final frozen pair.

## v0.2.1 measured update (FP32/BF16 D128 fast path + Dynamic SpargeAttn)

- **D128 `BM128/BN128 + DPP` fast path extended to BF16 and FP32 I/O (`sdpa_flash_v02_d128.hip`):** Clean `--rebuild` across all 13 HIP TUs produces **`2,157` compiled kernel code objects** for `gfx1030;gfx1031;gfx1032` with `0` VGPR/SGPR spills, `0` kernel scratch bytes/lane, and `0` HIP compiler warnings ([results/frozen_manifest_v021.json](results/frozen_manifest_v021.json)).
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

See [docs/V02_V021_MEASUREMENT_NOTES.md](docs/V02_V021_MEASUREMENT_NOTES.md) for the portable v0.2.0 / v0.2.1 measurement summary, numerical limits, and reproduction notes. [results/frozen_manifest_v021.json](results/frozen_manifest_v021.json) seals the v0.2.1 source, binary, build, and dual-PyTorch test hashes.

## Preserved v0.1.0 baseline measurements (RX 6900 XT `gfx1030`)

- **Universal 3-Arch Fat Binary (`librdna2_kernels.so`):** `2,037` compiled kernel resource records across `gfx1030;gfx1031;gfx1032` with **`0` VGPR spills, `0` SGPR spills, `0` scratch bytes, `0` warnings**, linking ONLY `libamdhip64.so.7` + standard C/C++ runtime (HSA CU topology probed lazily via `dlopen`).
- **Dual-PyTorch `abi3` Binding (`_C.abi3.so`):** Compiled strictly with host `g++` against `<torch/csrc/stable/*>` (zero `rocthrust-dev`, zero hardcoded venv `RUNPATH`). One single binary passes `15/15` unit tests on **both** `PyTorch 2.11.0+rocm10.0.0` and `PyTorch 2.12.0+rocm10.2.0a20261011`.
- **Zero-Side-Effect Import + Official Reversible SDPA Override:** `import torch_rdna2` mutates nothing; `with torch_rdna2.enabled():` hooks `F.scaled_dot_product_attention` through PyTorch's `SDPBackend.OVERRIDEABLE` Fwd+Bwd autograd path, honors `with sdpa_kernel(SDPBackend.MATH):`, and restores cleanly on `disable()`.
- **Measured v0.1.0 Speedups vs PyTorch Native (`results/v01_baseline_bench.json`):**
  - `FA2 Fwd+Bwd` via `F.scaled_dot_product_attention`: **`6.23×`** (`D=64`, `116.07 → 18.64 ms`, `−8.05 GiB` VRAM) and **`3.62×`** (`D=128`, `131.22 → 36.27 ms`, `−8.09 GiB` VRAM).
  - `12-Layer Transformer + LoRA Training Step (S=2048)`: **`4.15×`** (`309.53 → 74.67 ms`, `−3.70 GiB` VRAM, finite grads, `ExactFP64AdamW`).
  - `SDPA Fwd`: `Qwen BSHD` **`7.15×`** (`7.33 ms`, **`14.1 MiB`** ΔVRAM), `4096 Causal` **`9.53×`**, `4:1 GQA Causal` **`9.52×`**, `Roformer Single-Tile 9208×1×62` **`15.5×`** (`0.660 ms`, `1.54×` faster than `2kiss` batched), `Idol D=64 12294` **`21.45 TF/s`** (`18.0 MiB`, #1 exact), `PoPE 128/64` **`13.24 ms @ 70.0 MiB`**.
  - `INT8 Linear` (`Unlimited-K BF16 ConvRot256 + 0-ULP v_dot4 GEMM`): `H3 to_out [4800, 5376, 7168]` **`10.86×`** (`5.55 ms`, `68.1 TOPS`), `H3 mlp.fc2 [4800, 14336, 5376]` **`9.59×`** (`11.50 ms`, `68.4 TOPS`).

## Quick Start (Build from Source on Linux ROCm)

Prebuilt `.so` binaries are not committed to Git. Requires Linux, a HIP 7 ROCm `hipcc`, `g++`, `Python.h`, and ROCm-enabled `torch>=2.11` (verified on PyTorch `2.11+rocm10.0` and `2.12+rocm10.2` with `gfx1030`). The commands below use a dedicated virtualenv `$VENV` that already holds the ROCm PyTorch build and `setuptools>=77.0.3`, and call its interpreter explicitly; never run them against the system Python. [`AGENTS.md`](AGENTS.md) has the full pre-checks.

```bash
export VENV=/absolute/path/to/your/rocm-torch-venv
"$VENV/bin/python" -c "import torch, setuptools; print(torch.__version__, torch.version.hip, setuptools.__version__)"
export MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1=0
export MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53=0   # MIOpen with rocm-libraries#6935, e.g. ROCm 10.0 and 10.2
export MIOPEN_DEBUG_CONV_DIRECT_OCL_WRW53=0   # the same switch under the name MIOpen uses in ROCm 7.2.x and earlier

# 1. Compile universal gfx1030;gfx1031;gfx1032 HIP fat binary + host-g++ abi3 extension
python3 -B scripts/build.py --jobs 6 --python "$VENV/bin/python"

# 2. Install editable into the venv (or set PYTHONPATH=python)
"$VENV/bin/python" -m pip install --no-build-isolation --no-deps -e .

# 3. Verify hardware profile, benchmarks, and unit tests
"$VENV/bin/python" -B -m torch_rdna2 doctor
"$VENV/bin/python" -B -m torch_rdna2 bench
"$VENV/bin/python" -B -m unittest discover -s tests -v
```

> **Note on `torch.compile`:** Eager execution is the primary verified path. Custom `torch_rdna2::*` ops return integer status codes checked by the Python wrappers in eager mode; `torch.compile` fake registrations return `0` and are not a substitute for eager runtime error checks.

```python
import torch
import torch.nn.functional as F
import torch_rdna2

with torch_rdna2.enabled():
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
```

## v0.3 packed GGUF and approximate attention APIs

```python
from torch_rdna2.gguf import gguf_linear, quantize_q8_1

# x: [..., K], packed_weight: uint8 bytes for a GGUF [N, K] tensor.
# quant_type may be "Q4_0", "Q4_K", "Q5_K", or "Q8_0".
y = gguf_linear(x, packed_weight, quant_type, shape=(N, K))
codes, scale_sum = quantize_q8_1(x.reshape(-1, K))
# scale_sum always stores FP32 (d, reconstructed_sum), including FP16/BF16 x.
```

These are inference APIs. `torch_rdna2.comfy.comfy_gguf_bridge()` is a reversible,
explicit opt-in for an already initialized ComfyUI-GGUF runtime. It preserves
supported additive LoRA using the original activation, reports fused/fallback
counts, and retains native execution for unsupported patch contracts or small
M/N. It does not copy or modify upstream implementation files.


### v0.3 Sage v3.5: measured D128 improvement

The explicit approximate API `sage_attention(..., mode="sage_v3")` now selects
the BM128/BN128 + DPP v3.5 kernel for `D=128`. `mode="sage_v35"` selects it
directly; `mode="sage_v3_legacy"` preserves the previous BN64 implementation.
D64 keeps its existing implementation. The package-wide `enabled()` default
remains `sdpa_approx="none"`; importing the package or enabling its default hook
does not opt into Sage quantization.

```python
import torch
import torch_rdna2 as rd

# Inference tensors on RDNA2, [B, H, S, D], with no requires_grad.
with torch.no_grad():
    out = rd.sage_attention(q, k, v)  # D128: Sage v3.5
    legacy = rd.sage_attention(q, k, v, mode="sage_v3_legacy")
```

Sage v3.5 supports causal and noncausal attention, equal Q/K head counts, and
FP16/BF16/FP32 I/O. It remains approximate: QK uses INT8 quantization, PV uses
FP16 compute, and FP16 range and rounding limits also apply to BF16/FP32
inputs. D128 Sage v3 requires `smooth_k=True` for K centering. It has no
training backward, attention-mask, or dropout interface. An approximate
dispatcher hook requires an explicit `sdpa_approx="sage_v3"` choice;
BF16/FP32 hook inputs separately require `sdpa_allow_bf16_fp32=True`.

Final-pair RX 6900 XT measurements include public allocations, conversion,
quantization, and attention, excluding upload. Each speedup is paired against
`sage_v3_legacy` using alternating ABBA/BAAB:

| Workload | v3.5 time | Useful TF/s | Paired speedup |
| --- | ---: | ---: | ---: |
| FP16 B2/H16/S4096/D128, noncausal | 8.174 ms | 33.63 | 1.330× |
| FP16 B2/H16/S4096/D128, causal | 4.555 ms | 30.18 | 1.375× |
| Captured H3 FP32 B1/H56/S16200/D128 | 207.105 ms | 36.33 | 1.333× |

All three precision gates and deterministic repeat checks passed. The H3
sampled FP64-reference NRMSE is `0.009414`. These are attention measurements;
generated-video quality and application speed require separate evidence.
See [final attention evidence](results/v03_attention_bench03.json).

### Experimental 4×4×4 brick video sparsity

`brick_sparse_sage_attention` is a separate explicit API. It does not activate
through the global SDPA hook or the ComfyUI bridge. Use a verified token order:
leading prefix tokens followed by raster `(time, row, column)` video tokens.
Construct a reusable plan through the factory and keep its metadata read-only.

```python
# This example uses the verified H3 capture geometry only.
plan = rd.make_brick_sparse_plan((37, 20, 20), prefix_tokens=1400, device=q.device)
with torch.no_grad():
    out, info = rd.brick_sparse_sage_attention(
        q, k, v, plan=plan, enabled=True,
        step_index=step_index, total_steps=total_steps,
        block_index=block_index, total_blocks=total_blocks,
        return_info=True,
    )
```

Pass the actual zero-based denoising step and block indices. The default
schedule keeps the first 25% of steps and the first/last two blocks dense.
The API requires equal `[B,H,S,128]` self-attention inputs, `S >= 16000`, a
video time axis of at least two, shared FP16/BF16/FP32 dtype, and inference
without trainable inputs. It does not support causal attention. Prefix
queries stay dense; prefix keys, sink/local anchors, and valid-token masks
are retained. Quantization and pooling gather directly from the source
layout, and the output is restored to the original token order.

Keep the default sampled quality policy. It checks aggregate and worst-row
NRMSE/cosine and returns dense attention on failure
(`info["path"] == "dense_quality_fallback"`). This sampled guard does not
certify final video quality. Bypassing it requires both `quality=None` and
`allow_unchecked=True`.

**Usable sparse acceleration was not demonstrated.** On the validated real H3
capture, Top-K 50%, Top-K 65%, and CDF 0.90 all failed the strict gate. Raw
candidate ratios of 1.721×–2.366× became 0.626×–0.696× after the measured
interior-step quality check and dense fallback. A separate conservative CDF
0.999 calibration also failed; its fallback matched the dense reference.
These results support no sparse E2E speed or quality claim.

For H3 Top-K, additional allocator peak is **698.807 MiB including the
442.969 MiB output**; temporary peak excluding output is **255.838 MiB**.
The older v0.2.1 dynamic path used 1337.887 MiB including output, so the
same-scope peak reduction is 47.77%. This memory reduction does not remove
the measured quality failure. See
[final attention evidence](results/v03_attention_bench03.json),
[CDF 0.999 calibration](results/v03_brick_cdf999_calibration.json), and
[previous dynamic baseline](results/v021_fastpath_and_dynamic_sparge_bench.json).

**Sage2 v5 is not shipped.** Both attempted kernels failed the zero-spill /
zero-scratch build gate, so there is no public v5 mode or performance claim.
The existing explicit `sage2_v4` mode remains separate.
See [rejected v5 build evidence](results/v03_sage2_v5_rejected.json).


## v0.3 sequence attention and head fusion

Native calls require Q/K/V on one RDNA2 device. Attention uses logical
`[B,H,S,D]` (BHSD); packed attention uses `[total_tokens,H,D]` (THD);
head RMSNorm/RoPE uses `[B,S,H,D]` (BSHD). FP16, BF16 and FP32 I/O are
accepted, with the precision contracts below.

### D256 forward

```python
import torch
from torch_rdna2 import flash_attention
from torch_rdna2.varlen import flash_attention_varlen, sliding_window_attention

q = torch.randn(1, 8, 512, 256, device="cuda", dtype=torch.float16)
k, v = torch.randn_like(q), torch.randn_like(q)
out = flash_attention(q, k, v, is_causal=True, prefer_v2=True)
```

The native D256 path supports dense or causal forward, strided BHSD views
and GQA (`Hq % Hkv == 0`). Q/K/V must have `requires_grad=False` for
native D256 execution. `flash_attention` falls back to PyTorch MATH when
D256 gradients or an explicit `attn_mask` are requested. Native D256
backward and packed D256 are not implemented.

Attention arithmetic uses FP16 Q/K/V operands and FP32 accumulation.
BF16/FP32 I/O does not imply full BF16 exponent range or FP32 matmul
precision: operands are converted to FP16. Choose PyTorch MATH when that
range or precision is required.

### Packed sequences and gradients

```python
# Three sequences, including an empty query sequence; GQA: 8 query / 2 KV heads.
q = torch.randn(192, 8, 64, device="cuda", dtype=torch.float16,
                requires_grad=True)
k = torch.randn(248, 2, 64, device="cuda", dtype=torch.float16,
                requires_grad=True)
v = torch.randn_like(k, requires_grad=True)
cu_q = torch.tensor([0, 64, 64, 192], device="cuda", dtype=torch.int32)
cu_k = torch.tensor([0, 80, 120, 248], device="cuda", dtype=torch.int32)

out, status = flash_attention_varlen(
    q, k, v, cu_q, cu_k,
    max_seqlen_q=128, max_seqlen_k=128,
    is_causal=True, window_size=(-1, -1), return_status=True,
)
# During integration, inspect int(status.item()) at an existing sync boundary.
out.float().square().mean().backward()
```

Packed forward/backward supports D64/D128. Q/K/V share dtype and device;
K/V shapes match. The wrapper makes packed tensors contiguous.
Both `cu_seqlens` tensors must be contiguous device int32 vectors of the
same length `batch+1`, starting at zero, nondecreasing, and ending at the
corresponding total token count. Host `max_seqlen_q/k` must bound every
local length. Empty sequences are allowed; queries without visible keys
return zero, and KV sequences without queries receive zero gradients.

A device validator runs before the data kernels. Invalid offset values
produce zero outputs/gradients and a device status bitmask:
`1` = bad endpoint/range, `2` = decreasing offsets, `4` = declared
maximum exceeded; `0` = valid. Structural errors raise. The default
`return_status=False` returns only `out`; use `True` when integrating
or checking an offset producer. Fail-closed zeros are not valid attention
results. The wrapper never reads offsets on the CPU. Calling
`status.item()` is an explicit caller synchronization.

**Backward precision:** the native D64/D128 backward operates on FP16
Q/K/V, forward output and upstream gradient, with FP32 intermediate
accumulation. BF16/FP32 inputs are converted to FP16 for backward, and
returned gradients are cast back to the original dtype. This contract
also applies to native sliding-window backward.

### Sliding windows: local upper-left alignment

```python
# q/k/v here have logical BHSD layout, D64/D128 for native backward.
out = sliding_window_attention(
    q_bhsd, k_bhsd, v_bhsd,
    window_size=(128, 0), is_causal=True,
)
# Equivalent public routing:
out = flash_attention(
    q_bhsd, k_bhsd, v_bhsd,
    window_size=(128, 0), is_causal=True,
)
```

For each local query index `i` and key index `j`, a window `(L,R)`
keeps `j >= i-L` when `L >= 0` and `j <= i+R` when `R >= 0`.
Causal mode additionally requires `j <= i`. An extent of `-1` is
unlimited. Thus `(128,0)` includes up to 128 previous keys **plus the
current key**.

Alignment is upper-left even when Q/K lengths differ: two queries and
five keys in causal mode see keys `[0]` and `[0,1]`. There is no
bottom-right `key_length-query_length` shift. Packed attention uses
the same local convention. An explicit dense mask cannot be combined
with `window_size`.

Native window forward supports D64/D128/D256 and requires nonempty batch
and sequences. D64/D128 support native autograd; D256 with
`requires_grad=True` raises instead of silently adding a windowed
backward fallback. Use packed attention for empty sequences.

### Fused head RMSNorm and ND split-half RoPE

```python
from torch_rdna2.fused import (
    head_rmsnorm_rope,
    head_rmsnorm_rope_,
    nd_rope_frequencies,
)

# Model-supplied positions [B,S,3] and concatenated inv_freq [48],
# on the same device as q_bshd/k_bshd.
freq = nd_rope_frequencies(
    positions, inv_freq, axis_dims=(32, 32, 32), offsets=(0.0, 0.0, 0.0),
)  # FP32 [B,S,1,48,2,2]; construct once or cache for reused positions.

# q_bshd/k_bshd: [B,S,H,128]; q_scale/k_scale: [128] or [H,128].
q_out, k_out = head_rmsnorm_rope(
    q_bshd, k_bshd, freq, q_scale, k_scale, eps=1e-5, rot_dim=96,
)
head_rmsnorm_rope_(
    q_bshd, k_bshd, freq, q_scale, k_scale, eps=1e-5, rot_dim=96,
)  # Mutates Q/K and returns None.
```

Fusion is inference-only for D64/D128/D256; none of Q/K, gamma or
frequencies may require gradients. Q/K share dtype. Each gamma independently
accepts FP16/BF16/FP32 and is shared `[D]` or per-head `[H,D]`;
both gamma arguments are required. The functional API returns two new
tensors. The in-place API preserves Q/K identity, shape, strides and offsets.

RMS covers all D features. Only the even prefix `rot_dim` rotates,
pairing its first half with its second half. For D128/rot_dim96, the pairs
are `[0:48]` with `[48:96]`; `[96:128]` remains normalized and
gamma-scaled. Omitting `rot_dim` selects D; zero selects RMS/gamma only.
The default `eps` is `1e-6`; it must stay finite and positive as FP32.

Frequencies are FP32 explicit matrices
`[B_or_1,S_or_1,H_or_1,rot_dim/2,2,2]` with contiguous final matrix
axes. The head axis is shared or matches both Q/K head counts. ND axis
widths are positive and even; `inv_freq` concatenates their half-width
frequency vectors. Coordinate offsets affect positions, independently of
tensor storage offsets. The helper uses one global split-half pairing of
the combined prefix; models with separate per-axis half layouts must
provide a matching layout explicitly.

Q/K need unit feature stride, nonoverlapping rows and disjoint writes.
Proven disjoint Q/K views in a shared QKV allocation are supported; gamma
and frequencies must not share writable Q/K storage. FP32 Q/K stay FP32
through normalization and rotation. FP16/BF16 widen to FP32 and cast back
once. The norm uses an ordinary FP32 sum of squares without overflow
rescaling.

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
