# torch-rdna2 v0.4 causal VAE engineering report

Date: 2026-11-30 (Asia/Seoul)
Release: `v0.4.0`. The final acceptance figures before *Post-audit hardening*
come from the pre-release frozen build sealed in `results/frozen_v04_vae.json`;
the `v0.4.0` tag is a later build with changed code.
Base commit: `0532f10e800e6ac867e92489364244cf8f639f00`

## Acceptance status

**All 11 recorded acceptance gates pass.** The final build's same-binary
dual-PyTorch tests, full-workload paired timings, FP32 image comparisons,
native workspace accounting, raw dispatch traces and protected repository
state are sealed in [the frozen evidence manifest](results/frozen_v04_vae.json)
and [its CSV companion](results/frozen_v04_vae.csv).

| Workload | Warm MIOpen ms | Warm accelerated ms | Speedup | Baseline peak MiB | Accelerated peak MiB | Saved GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wan 2.1, 81-frame 640 x 640 | 38272.373 | 15389.881 | 2.486853x | 7167.261 | 1537.004 | 5.498297 |
| Qwen-Image 2.1, 1024 x 1024 | 1187.736 | 587.123 | 2.022977x | 9703.183 | 2610.135 | 6.926805 |
| Anima, 1024 x 1024 | 502.039 | 220.224 | 2.279673x | 2592.192 | 1420.622 | 1.144112 |

Images use three warmups followed by seven timed decodes per arm; the table
uses their median. Wan uses one full warmup followed by one timed full
81-frame decode per arm, keeping each process inside the mandatory
120-second timeout. Every timing sample, including the Qwen 601.704 ms
sample, is retained. The pair aggregator's `baseline_samples` and
`accelerated_samples` fields count input run records (one per arm here);
the raw records contain all seven image timing samples.

Both arms construct the ComfyUI `WanVAE` module directly and call its
`decode`; the baseline arm is the unpatched module. Both run FP16 with the two
MIOpen variables listed under *Build, runtime and evidence procedure* set to 0,
on PyTorch `2.12.0+rocm10.2.0a20261011` (a pre-release build) with HIP
7.17.26405 (per the run records and the harness `scripts/vae_v04_e2e.py`, which
are not in this repository; `results/frozen_v04_vae.json` seals their SHA256,
gives each row's checkpoint SHA256, and records the same PyTorch/HIP pair for
the PyTorch 2.12 test run). The Wan 2.1 and Anima rows load `qwen_image_vae.safetensors`
(SHA256 `a70580f0…`, the Qwen-Image VAE, which uses the Wan 2.1 architecture);
the Qwen-Image 2.1 row loads `qwen_image_2.1_vae_bf16.safetensors`
(`bb21f747…`) cast to FP16. Official Wan 2.1 weights were not measured. The
quality table below uses the same checkpoints.

These are same-final-build, same-checkpoint, same-latent paired measurements.
The earlier 38.14 s / 1198.1 ms / 504.7 ms Gate #2 numbers are historical
context and are not substituted for the measured final denominators.

**Native convolution workspace is 0 bytes.** Whole-model peak allocation is
not zero: it includes weights, persistent filter packs, activations, output
and temporal feature caches. The supplied pack's concrete peak-reduction
checks are Wan >=5 GiB and Qwen >=6 GiB; both pass. The measured reductions
are the values above, not a claim that every workload saves 6-8 GiB.
Anima's baseline total allocation is only 2592.192 MiB.

The final build has 3258 code objects over gfx1030/gfx1031/gfx1032, with
zero VGPR spills, SGPR spills, scratch bytes or warnings. Both PyTorch
2.12 and 2.11 pass the same **127/127 tests**, with zero skips, using exactly
the same extension and kernel library.

- Frozen manifest SHA256:
  `0eaa415e30ad9b02e665ef1d43fe3a149224fbf0648ccf98cf2245109c3490da`
- `_C.abi3.so` SHA256:
  `55476f20a4ca04e8af99795d7eb6b0bc66207a266ece7344490f15036b929fbc`
- `librdna2_kernels.so` SHA256:
  `16bcb9f532f42d4512d7857eb17c831895ac58ab0060dc3830a5e20f475df879`

The manifest connects 146 evidence file hashes, 24 guarded GPU processes
and the same 127 test IDs. Earlier and rejected experiments remain available
and are not selected into final acceptance.

## Scope and source contracts

The engine targets the verified convolutional Wan 2.1 / Wan 2.2 decoders used by:

| Workload | Latent | Full output |
| --- | --- | --- |
| Wan 2.1 video | 1 x 16 x 21 x 80 x 80 | RGB, 640 x 640 x 81 frames |
| Qwen-Image 2.1, Wan 2.2 | 1 x 64 x 1 x 64 x 64 | RGBA, 1024 x 1024 |
| Anima, Wan 2.1 image | 1 x 16 x 1 x 128 x 128 | RGB, 1024 x 1024 |

The native public convolution functions follow the inspected comfy-kitchen
FP16 Conv3d input/weight/bias/residual/stride/padding contract at
`comfy_kitchen/backends/hip/__init__.py:1576-1636,2710-2715`.
Logical dimensions remain NCDHW/NCHW; channels-last storage is NDHWC/NHWC.
Public layout normalization may copy a boundary input or weight. The native
kernel itself allocates no convolution workspace.

The live machine is an RX 6900 XT, gfx1030, Wave32. gfx1031 and gfx1032 are
compile targets; runtime measurements here are on gfx1030 only. The new VAE
convolution uses FP16 operands and FP32 `v_dot2_f32_f16` accumulation. It does
not use Winograd, WMMA/MFMA, im2col staging, or MIOpen. MiniMax-H3 is outside
this task: its inspected VAE is a transformer decoder, not the targeted
causal CNN. No GroupNorm implementation was changed.

The complete supplied engineering pack was read before implementation:
`PACK_2_TORCH_RDNA2_CAUSAL_VAE_CONV3D.md`, SHA256
`a76302e1c97035aae9ae36ea3b35be5132919aa5561952d48d8acb074193e3f5`.

### Corrections retained from the source inspection

Qwen's actual decoder widths are 144/288/576/1152, and its output has four
channels. RGB quality is evaluated on the first three; alpha is preserved and
evaluated separately. Treating its output as three channels would be a harness
error.

Wan's existing one-frame causal-zero branch already selects the final temporal
filter plane, and the inspected Qwen checkpoint has temporal kernel size one.
The new runtime retains that behavior; it does not claim an additional 3x
gain over an upstream path that already skips those zero taps.

Peak allocation minus weight allocation includes activations, outputs and
feature caches as well as any convolution scratch. The Gate #2 historical
differences are therefore not isolated measurements of MIOpen workspace.

## Native direct convolution

### Tiling and packed weights

The kernel is a cooperative direct implicit GEMM. Each block loads contiguous
eight-half vectors, transposes them into pair-major LDS, and evaluates
register microtiles using dot2. Double buffering overlaps the next global
load with the current reduction. Output slabs are views of the destination
allocation; there is no allocated slab buffer.

The optional persistent CK8 filter has layout:

```text
[kT, kH, kW, CI / 8, CO, 8]
```

Adjacent output channels then fill cache lines even for a small channel
reduction block. CI must be divisible by eight. A packed input channel vector
is either a complete group of eight or entirely masked; unaligned input
views retain a scalar load fallback. The original filter tensor supplies
shape metadata, while the packed tensor supplies values. The cache checks
weight identity, version, data pointer, device, dtype, shape and strides.
Unversioned inference tensors are not blindly reused.

The verified Qwen 144/288/576-channel tile uses 256 threads and an 8 x 9
register microtile. Eight columns use two four-element LDS reads, covering
output channels 0..127; the ninth uses a scalar read for channel 128+tx.
This computes all 144 channels without padding and removes the irregular
18-column lane grouping of the previous 288-thread tile. Its intermediate
same-binary Qwen comparison was:

| Variant | Warm median |
| --- | ---: |
| Previous 144-channel topology plus pipelined wide tile | 630.381 ms |
| New 144-channel topology plus the same pipelined wide tile | 602.829 ms |

Both full output tensors have the same SHA256. This 27.552 ms improvement is
an observed end-to-end result, not an estimate from peak arithmetic throughput.

A final source-guided improvement extended that existing tile to packed CO=576.
BN128 requires five N tiles, computing 640 columns for 576 live columns.
BN144 requires four tiles and computes exactly 576 columns:

- Issued dot2 work ratio: `4*144 / (5*128) = 0.9`.
- Input-tile reload ratio: `4/5 = 0.8`.
- Both paths allocate the same 128-VGPR granule: 127 live VGPR for N9
  versus 125 for the former pipe2 path.

The CO576 layers consumed 154.048 ms in the preceding diagnostic profile.
A seven-sample same-binary A/B measured 594.452250 ms with the retained
`auto_combo128` selector and 584.701349 ms with the new `auto_combo`,
a 9.750901 ms E2E reduction. Complete RGBA outputs are bitwise identical
and peak allocation is unchanged. Only dispatch selection changed; it reuses
an existing kernel, BK16 reduction order and epilogue.

An earlier final candidate, before this CO576 improvement, measured
1180.987816 / 592.705052 = 1.9925x and **failed** the 2x speed gate.
Its complete `final_*_a` records and `results/build14_manifest.json`
remain preserved. They are not mixed with the final build's paired measurements.

Wider M tiles did not help. BM256 and BM192 increased operand reuse but
reduced resident workgroups enough to lose performance. BK32 variants also
lost against the selected BK16 path. Their JSON/CSV records are retained.

### Causal input without concatenation

A temporal input position selects one of three sources:

```text
t < pad_zero_t                    -> zero
t < pad_zero_t + cache_t          -> cache[t - pad_zero_t]
otherwise                        -> current[t - pad_zero_t - cache_t]
```

The kernel uses the actual N/T/H/W strides of both pointers. Channel-dense
positive-stride cache views remain views. The runtime therefore removes the
causal padding concatenation instead of allocating a larger input and then
convolving it. This does not remove the semantic feature cache required by
the model.

### Virtual nearest upsampling and residual arithmetic

Verified nearest-exact 2x spatial resampling is read through integer
coordinates `h/2,w/2` after checking virtual spatial bounds. The expanded
input is not materialized. On Qwen this removed 1044 MiB of tensor writes per
decode, preserved the entire output bitwise, reduced a paired intermediate
timing from 649.103 to 636.723 ms, and lowered peak allocation by 144 MiB.
Write-volume accounting is not a measurement of physical GDDR traffic.

The public optional residual keeps its original contract: FP32 accumulation,
then bias and residual in FP32, then one FP16 output rounding.

The private model residual modes preserve the model's distinct operation
order: first round convolution plus bias to FP16, then add the FP16 residual,
then round to FP16 again. For the verified one-frame DupUp shortcuts, the
residual is read directly from the smaller source using channel indices
`c`, `2*c+1`, or `2*c+(output_h%2)`, depending on the original temporal
shuffle and channel ratio. A dedicated test input distinguishes the public
single-round result from the private two-round result.

### Bounded dispatch footprint

Each convolution dispatch accounts for filter, input, output, optional bias
and residual cache-line footprints, with a 112 MiB budget below the 128 MiB
Infinity Cache size. The bound includes the original spatial strides.
For packed spatial inputs, a geometric union bound avoids counting the same
input rows once per filter tap. A conservative per-pixel bound remains
available for other views.

Mapped residuals use a separate bound: source channel width can be twice
output channel width, so a single-pixel tail cannot simply be bounded by its
output byte count. The implementation bounds horizontal source pairs and
complete physical source rows, taking the smaller valid upper bound.
The arithmetic cap is 200 GFLOP per dispatch, including padded tile work.
Neither bound allocates workspace. Actual dispatch duration is checked
independently by raw rocprofv3 traces.

RDNA2 has 128 KiB LDS per WGP and a 64 KiB maximum per workgroup. Wave32 VGPR
allocation granularity is 16 registers. These distinctions matter when
interpreting compiler resource counts and resident workgroups; register
count alone is not measured occupancy. The resource definitions are from the
[AMD RDNA2 ISA reference](https://docs.amd.com/api/khub/documents/Et~wpu9g~Ffl7d9q0QZ~Og/content).

| Active native path | VGPR | SGPR | LDS bytes/workgroup | Compiler waves/SIMD upper bound |
| --- | ---: | ---: | ---: | ---: |
| Packed BN96/BK32 | 113 | 70 | 29,696 | 8 |
| Packed BN144/BK16, TN256/N9 | 127 | 68 | 17,920 | 8 |
| Packed BN128/BK16, pipe2 | 125 | 65 | 16,896 | 8 |
| Packed BN128/BK16, regular | 109 | 65 | 16,896 | 9 |
| Narrow, unpacked | 64 | 75 | 0 | 16 |

These values agree across gfx1030/gfx1031/gfx1032 and the compiled implicit
upsample variants. All listed paths have zero VGPR/SGPR spills and zero scratch.
Unused experimental variants remain available for reproducible ablations;
the entire build is also checked for spills, scratch and warnings.

## Scoped model integration

`causal_vae_accelerated(vae)` patches the supplied model's instance methods
and restores their exact previous values on exit. The context is inference
only and does not modify upstream source files. No global patch is installed
by importing torch-rdna2. The optional functional scope uses ContextVar
selection so other threads retain their original convolution behavior.

Wan RMS normalization is per pixel across channels. The auxiliary kernel
retains the FP16 rounding stages of norm, division, scalar scale, gamma,
optional bias and SiLU. It is not a spatial GroupNorm replacement, and it
does not introduce global spatial statistics.

For Wan 2.1 video, the attention-containing prefix runs over the complete
spatial latent and in the original temporal chunk order. Only the subsequent
local CNN tail is spatially tiled, using core size 40 and halo 7 for the
verified architecture. The maximum clipped tile is 47 x 47 at the 80 x 80
prefix grid. Output cores are copied directly into the final tensor.
An intermediate complete 81-frame comparison checked all 99,532,800 FP16
values and found tiled and untiled output bitwise identical.

The runtime declines unsupported tiling structures and hook/compiled-call
configurations. It preserves user hooks rather than silently bypassing their
effects. Audit regressions cover global norm/SiLU and DupUp hooks, decoder
hooks, nested Wan22 scopes, and a functional-scope teardown race. Installed
functional wrappers capture their original callable in a closure, so a call
already in another thread remains valid after the last scope is removed.
Unsupported functional fallback is counted explicitly.

Zero workspace applies to accepted native convolutions. A scope can retain
original execution for unsupported operations; a nonzero fallback count
therefore prevents an all-operations MIOpen-free claim.

## Numerical validation methodology

The tests use the real local checkpoints and original Comfy model definitions.
Latents are seeded CPU FP32 normal values (seed 42), then cast to each runtime
dtype. They are synthetic latent probes, not a dataset of encoded photographs.

The reference is the original PyTorch VAE in FP32. Large reference
convolutions are evaluated in exact output-height slabs with the required
input halo. The Wan video reference is produced as 11 sequential temporal
chunks, with FP32 feature-cache state transferred between guarded processes,
and assembled into the full 81-frame tensor. This splits a long reference
job to respect the 120-second process limit; these chunk timings are never
used as warmed end-to-end performance results.

RGB is mapped by `(raw+1)/2`, clipped to [0,1], and evaluated with data
range one. SSIM uses an 11 x 11 Gaussian window, sigma 1.5, over valid
pixels of every frame. Unclipped range-two error metrics and raw maximum
absolute error are also recorded. Qwen alpha has separate metrics.

The final full-workload comparisons are:

| Workload | RGB PSNR | RGB SSIM | Evidence |
| --- | ---: | ---: | --- |
| Wan 2.1, 81 frames | 82.635215 dB | 0.999998888197 | `final_wan_quality_b.json` (not in this repository) |
| Qwen-Image 2.1 | 76.232090 dB | 0.999999357609 | `final_qwen_quality_b.json` (not in this repository) |
| Anima | 78.283668 dB | 0.999999291067 | `final_anima_quality_b.json` (not in this repository) |

All exceed the required 50.0 dB and 0.999. Wan compares every frame; its
worst-frame PSNR is 78.157433 dB and its lowest frame SSIM is 0.999998786537.
Qwen alpha is also preserved and verified: 74.892174 dB and
SSIM 0.999995892879. The final outputs of all three workloads have the same
SHA256 as the immediately preceding full-quality candidates.

FP16 arithmetic validated against FP32 is not a claim of bitwise equality
to FP32. The recorded bitwise checks compare mathematically equivalent
FP16 acceleration variants and tiled versus untiled FP16 execution.

## Build, runtime and evidence procedure

The checkout was created with `git clone --no-hardlinks` from the protected
source repository. All generated code and evidence stay in this checkout.
No venv installation or upstream source edit is required; use
`PYTHONPATH=$PWD/python`.

The build command is:

```bash
python3 -B scripts/build.py --jobs 6
```

It produces one host-g++ abi3 extension and one HIP kernel library for
gfx1030/gfx1031/gfx1032. The exact same pair is used for the full suite under:

- PyTorch 2.12+rocm10.2 (`$PY212`)
- PyTorch 2.11+rocm10.0 (`$PY211`)

The reusable suite runner's filename is `scripts/run_tests_v03.py`; it now
records the actual loaded package version, 0.4.0. It performs full test
discovery, records individual IDs, source hashes and binary hashes before
and after the run, and rejects skips or incomplete discovery.

Every GPU acceptance job ran under the local guarded runner with:

```text
PYTHONDONTWRITEBYTECODE=1
HIP_VISIBLE_DEVICES=0
MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1=0
MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53=0
flock <gpu-lock> timeout 120 <command>
```

The runner places runtime caches under this checkout, mounts the rest of the
filesystem read-only with bubblewrap, and checks
`/sys/class/drm/card1/device/mem_info_vram_used <= 52428800` after process
exit. It records immediate and settled readings separately. Observed settled
readings in all 24 final selected GPU jobs are 17,182,720 bytes (16.387 MiB).
All 11 protected repositories retain exactly their original HEAD and porcelain
status. This is a Git-state check, not a bytewise claim about all unrelated files.

The PyTorch 2.12 bundled rocprofv3 is used for dispatch traces. The external
ROCm 10.0 profiler was incompatible with that runtime's LLVM registrations;
the failed attempt was preserved and replaced with the matching bundled tool.
The final cold diagnostic traces use the exact final binary and settings:

| Workload | Total dispatches | Native conv dispatches | Native norm dispatches | All-kernel max ms | Native-conv max ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen | 471 | 155 | 98 | 6.621831 | 6.621831 |
| Anima | 318 | 78 | 57 | 39.514185 | 6.723551 |
| Wan 81f | 11,034 | 6,244 | 2,757 | 10.499550 | 6.735027 |

All observed dispatches are below 50 ms. The new native conv and auxiliary
kernels report zero scratch. These instrumented, zero-warmup runs are used
for dispatch safety only; none is used as a performance or peak-memory
acceptance sample.

The final paired measurement excludes reference, cold-only, diagnostic and
profiled runs. Model weights, latent hashes, source, binary, precision and
configuration must agree. Peak allocation includes packed weights, outputs,
activations and caches; only the native convolution scratch is exactly zero.

## Reproduce and enable

Run from the repository root (no package installation into either venv is needed):

```bash
cd <torch-rdna2-repo>
export PYTHONDONTWRITEBYTECODE=1 HIP_VISIBLE_DEVICES=0
export MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1=0
export MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53=0   # MIOpen with rocm-libraries#6935, e.g. ROCm 10.0 and 10.2
export MIOPEN_DEBUG_CONV_DIRECT_OCL_WRW53=0   # the same switch under the name MIOpen uses in ROCm 7.2.x and earlier
export TMPDIR="$PWD/build/tmp" PYTHONPATH="$PWD/python" OMP_NUM_THREADS=6
PY212=/path/to/pytorch-2.12-rocm/bin/python
PY211=/path/to/pytorch-2.11-rocm/bin/python

"$PY212" -B scripts/build.py --jobs 6

"$PY212" -B -m unittest discover -s tests -t tests -p "test*.py"
"$PY211" -B -m unittest discover -s tests -t tests -p "test*.py"
```

In the original isolated acceptance run, every GPU command was wrapped by
a serialized file lock (`timeout 120`) and a read-only upstream sandbox.
The build is CPU compilation and only takes the lock to prevent replacing a
library while a GPU process is using it.

The default runtime selects the validated settings (`TORCH_RDNA2_VAE_CONV_VARIANT=auto_combo`,
`TORCH_RDNA2_VAE_CU_MODE=0`, `TORCH_RDNA2_VAE_DUPUP_T1=1`, `TORCH_RDNA2_VAE_FUSED_NORM=1`,
`TORCH_RDNA2_VAE_FUSED_RESIDUAL=1`, `TORCH_RDNA2_VAE_GEOMETRIC_SLAB=1`,
`TORCH_RDNA2_VAE_IMPLICIT_UPSAMPLE=1`, `TORCH_RDNA2_VAE_PACKED_WEIGHT=1`,
`TORCH_RDNA2_VAE_SLAB_GFLOPS=200`, `TORCH_RDNA2_VAE_TILE_CORE=40`).

Inside an existing process, apply the scope to the loaded Comfy WanVAE
`torch.nn.Module` instance. Keep it open across repeated decodes to reuse
persistent filter packs:

```python
import torch
from torch_rdna2 import causal_vae_accelerated

# vae: loaded FP16 Comfy WanVAE module; latents: matching CUDA/HIP FP16 input
with torch.inference_mode(), causal_vae_accelerated(vae) as acceleration:
    rgb_or_rgba = vae.decode(latents)
    # Additional decodes in this scope reuse the validated weight packs.

print(acceleration.stats)
```

The scope restores the original methods at exit, including exceptions.
The public primitives are `torch_rdna2.fp16_conv3d`,
`torch_rdna2.fp16_conv2d` and `torch_rdna2.causal_conv3d`.
The explicit installation alternative is `patch_wan_vae(vae)`, whose handle
must be removed or used as a context manager.

## Evidence inventory and operational limits

- `results/build_manifest.json`: compiler toolchain metadata, all target code
  objects, resource counts, warnings and binary hashes.
- `results/runs_v04/`: immutable per-process safety records and logs.
- `results/e2e_v04/`: raw timing/memory/quality JSON with CSV companions,
  including rejected experiments and the assembled FP32 reference metadata.
- `results/rocprof_v04/`: raw dispatch traces.
- `results/protected_v04_before.json` and final post snapshot: protected
  repositories' HEAD/status comparison.
- `results/frozen_v04_vae.json` and CSV: final acceptance decisions and hashes.
- `results/e2e_v04/final_paired_b.json`, CSV and `_workloads.csv`: final paired metrics.
- `results/v04_suite_torch212_b.json` and `v04_suite_torch211_b.json`: full 127-test results.
- `results/build14_manifest.json` and `final_*_a` records: the preserved 1.9925x Qwen iteration.

Of the records listed above, only `results/build_manifest.json` and
`results/frozen_v04_vae.json` with its CSV are in this repository; the others
are not published. `results/frozen_v04_vae.json` (`evidence_sha256`) holds the
SHA256 of the 146 evidence files it accepted. The committed
`results/build_manifest.json` is from a later build than the frozen one: its
kernel library SHA256 begins `016cd412`, not `16bcb9f5`.

Large raw output arrays and reference cache state remain under `build/vae_v04`
and are not committed as source. The JSON records identify and hash them.
The report and final manifest distinguish observed measurements, conservative
bounds and source-derived write-volume estimates.

The native public functions are FP16 inference operations without backward,
groups or dilation support. Scoped unsupported calls retain their original
implementation. Runtime measurements certify this RX 6900 XT configuration;
compile success on gfx1031/1032 does not substitute for tests on those cards.

## Post-audit hardening and independent ABBA repeatability (`v0.4.0` release)

Prior to public release, independent read-only cross-audits verified 0 P0
defects in the HIP kernels and 146/146 evidence hash matches, and identified
Python scope edge cases that were fixed and covered by 13 new regression tests
(`tests/test_audit_fixes_v04.py`):

- Non-RDNA2 GPU fail-closed fallback in `_supported`, `_norm`, and `supported_wan21`.
- Strict ComfyUI `CausalConv3d` integer `_padding` guard (preserving original
  methods for diffusers/official 6-tuple `_padding` `Conv3d` subclasses).
- ComfyUI `run_every_op()` cancellation checks preserved across accelerated conv
  and Wan 2.1 spatial-tiling loops.
- Non-LIFO and cross-context `CausalVAEHandle.remove()` safety via per-module
  patch chains and live-ancestor scope restoration, plus safe coexistence with
  `disable_unit_temporal_conv2d()`.
- Explicit `handle.invalidate_weights()` / `cache_weights=False`, automatic
  invalidation on `model.to(...)` (`_apply`) and `load_state_dict(...)`, and
  `record_stream` on cached GPU weight packs.
- Clean fallback for CPU `cache_x`, `bias.requires_grad`, string padding
  (`padding="same"`), and HIP footprint (`-3`) errors; `_compiled_call_impl`
  guard in `_norm_silu_pair`; content-hash dependency keys in `scripts/build.py`;
  direct BN96 (`C_out=96/192`) and `supported_wan21` unit tests.

Post-fix verification on the clean release checkout confirmed (the suite, ABBA and
real-image A/B run records are not in this repository):
- **Build:** 3,258 code objects (`gfx1030;gfx1031;gfx1032`), 0 spills, 0 scratch, 0 warnings.
- **Dual-PyTorch suite:** **140/140 PASS (0 skips)** on both PyTorch `2.12+rocm10.2` and `2.11+rocm10.0`.
- **Independent interleaved ABBA process pairs:** Qwen-Image 2.1 **2.0292x / 2.0317x**
  (combined **2.0305x**, `1,180.92 -> 581.60 ms`, `-6.927 GiB`), Anima **2.2801x / 2.2803x**
  (combined **2.2802x**, `499.01 -> 218.85 ms`, `-1.144 GiB`), and Wan 2.1 81f
  **2.5004x** (`38.205 -> 15.280 s`, `-5.498 GiB`).
- **Real-image visual A/B (`1024x1024`):** Qwen-Image 2.1 **77.01 dB / SSIM 0.999965**
  (`+1.70 dB` closer to FP32 than Stock FP16 MIOpen) and Anima **80.32 dB / SSIM 0.999978**
  (`+3.52 dB` closer to FP32 than Stock FP16 MIOpen).
