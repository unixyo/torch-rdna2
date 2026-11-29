# torch-rdna2 v0.3.0 — gfx1030 capstone report

SPDX-License-Identifier: MIT  
Copyright (c) 2026 unixyo

## Acceptance status

**Implementation, kernel measurements, same-pair dual-runtime tests and the full H3/Anima application evaluations are complete. H3 reaches its sampler-time target but has a material approximate-profile quality/repeatability limit. Anima's combined approximate profile has negligible measured speed benefit and substantially lower reference agreement. Those profiles are not promoted to the global default.**

Starting revision: `10488c586833f4dd4f631acc92fe9b97a89191c5`, branch `perf/gpt6pro-torch-rdna2-v03-prep`. Hardware measured: RX 6900 XT, gfx1030, 80 CUs; the 128 MiB Infinity Cache capacity is the specialization premise. gfx1031/gfx1032 are compile-verified targets, not additional measured GPUs.

All accepted GPU jobs use the shared lock, both MIOpen guards, disabled Python bytecode writes, read-only upstream mounts and pre/post 50 MiB checks. The ten protected repositories have shown zero drift. An earlier unrelated graphics-memory allocation blocked execution; the gate was retained, and execution resumed at 16.39 MiB after the user released that allocation.

| Mission | Verified implementation | Measured result or limit |
| --- | --- | --- |
| 1 | Packed Q4_0/Q4_K/Q5_K/Q8_0 W4A8, FP32 Q8_1 metadata, 64 MiB N slabs, streaming A and NT C stores | Final-pair real Q4_0/Q5_K: 24.43–36.80 TOPS; all specified baseline oracle regimes pass. 42/36 TOPS floors missed. Real Q4_K/Q8_0 model timing was not measured. |
| 2 | D128 Sage v3.5, 4×4×4 video brick API | H3 Sage 36.33 TF/s, 1.333× over paired legacy Sage. Brick reduces allocation peak but every evaluated sparse policy fails the strict quality gate. |
| 2 optional | Sage2 v5 experiments | Two CPU-compiled candidates rejected for spills; not included in the binary or public mode list. |
| 3 | D256 forward, packed varlen F+B, window F+B, fused head RMSNorm/ND RoPE | 8/8 focused GPU tests including 81 fusion type routes; all five benchmark comparisons valid. D256 throughput/speedup stretch targets missed. |
| 4 | Same-pair dual-runtime full suite, release seal, full H3 and Anima generation | 80/80 on each runtime, zero skips. H3 sampler 1.470× reaches the time target, with candidate quality/repeatability limits. Anima sampler 1.009× and candidate reference SSIM 0.87764 do not justify enabling that approximate profile by default. |

The original Global-LPT causal 30.59 TF/s forward and 17.02 TF/s S=2048 backward results were inherited from the starting revision. They are not counted as new improvements in this work.

## Build and ABI evidence

The selected build has **2,901 kernel code objects in 18 HIP translation units** across gfx1030/gfx1031/gfx1032. Every resource record reports **zero VGPR spills, SGPR spills, scratch bytes and compiler warnings**. HIP remains a pure C-ABI fat binary; host g++ separately builds the CPython limited-ABI binding. No PyTorch library is linked into the HIP library.

| Component | SHA-256 |
| --- | --- |
| HIP library | `9d67d7f5b5f1fa77b0abfcc992aa7d787ee100b360ea1a3adf38ab2f8dcefafb` |
| abi3 binding | `bbd79f432456d25fd63003966801dba3249dcf9aaeb8751b8c7b66947890a4b2` |

| Runtime | Actual HIP runtime version | Full suite | Skips |
| --- | --- | --- | --- |
| PyTorch 2.11.0+rocm10.0.0 | 7.15.26333 | 80/80 | 0 |
| PyTorch 2.12.0+rocm10.2.0a20261011 | 7.17.26405 | 80/80 | 0 |

The wheel suffix and actual HIP version are recorded separately. Both suites loaded the exact pair above without rebuilding. The seal verifies the complete test inventory, source hashes, loader/binary/build hashes, guard records, log hashes and suite-marker hashes, rather than relying on a successful process exit alone. Import-side-effect and license/privacy tests are part of the full suite.

Evidence: [frozen manifest](results/frozen_manifest_v03.json), [Torch 2.11 suite](results/v03_suite_torch211.json), [Torch 2.12 suite](results/v03_suite_torch212.json), [build manifest](results/build_manifest.json), and [final linked ELF/ISA audit](results/v03_integrated_resource_audit02.json). The ELF audit checks that device objects are present byte-for-byte in the linked library and have zero private-segment/spill metadata. Earlier [CPU integration evidence](results/v03_cpu_integration.json) describes an intermediate pair and is retained as history.

The compiler's original resource logs contain workspace paths and remain local, unchanged, under the original freeze. Public [portable compiler diagnostics](results/build_logs_v03/index.json) remove only the exact workspace-root prefix: 26,307 replacements across 19 logs. The index maps each original frozen SHA to its portable-copy SHA. All 2,901 function names and VGPR/SGPR-spill/scratch vectors are identical before/after, every resource value is zero, and compiler warnings/errors and private-path matches in the public copies are zero. These derived files are not presented as byte-identical originals.

## Mission 1 — numerical design and measured selection

### Raw GGUF arithmetic

The kernel does not create an expanded full weight tensor. It decodes compressed bytes into LDS within a 128×128×64 tile, uses signed INT8 dot4 instructions, and assigns an 8×8 output accumulator to each lane. A single LDS tile with next-tile register prefetch was selected. This TU reaches at most 205 VGPR and 20,992 bytes LDS.

For each 32-element activation group, Q8_1 stores signed codes and two **FP32** values: the activation scale and reconstructed group sum. For affine decoded weights \(w_i=d_bu_i-m_b\),

\[
y_{\mathrm{group}}=d_ad_b\sum_i q_i u_i-m_b\left(d_a\sum_i q_i\right).
\]

This preserves Q4_K/Q5_K offset corrections. Symmetric formats use signed integer codes and zero affine offset. Weight scales retain their original GGUF meaning; activation quantization introduces the intended W4A8 approximation.

RNE ties require reproducing the framework oracle's operation order: reciprocal of absmax, then multiplication by 127. Initial direct division caused rare one-code differences. The kernel was corrected while exact-code tests remained in place.

N is partitioned so each compressed weight slab is bounded by 64 MiB within the stated 128 MiB Infinity Cache capacity. A uses streaming loads and C uses compiled glc/slc non-temporal stores. This is capacity-based scheduling, **not a measured cache-pinning or cache-hit guarantee**. Disassembly confirms dot4c, wide LDS reads and NT stores.

### Final-pair real GGUF evidence

[Benchmark05](results/v03_gguf_bench05.json), bound to its [accepted guard](results/runs/v03-m1-bench05.json), uses real H3 compressed tensors with M=4800/16200 and qkv/out/fc1/fc2 projections. Accuracy uses 1,024 normal/outlier rows plus separate extreme fixtures. Every accepted row includes activation quantization, allocation, packed-weight decode and GEMM. Upload and model loading are outside these event timings.

The FP32 baseline eagerly dequantizes the full weight and calls FP32 Linear. The FP16 baseline eagerly dequantizes to FP16, converts the original FP32 activation to FP16 and calls FP16 Linear. The candidate returns **FP32** in both comparisons; the FP16 baseline returns **FP16**. Thus these are complete implementation-path comparisons, not equal-output-dtype GEMM-core measurements.

| Format | Projection | M | Candidate ms | Effective TOPS | vs FP32 | vs FP16 | Q8 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Q4_0 | attn.qkv_proj | 4800 | 30.530 | 36.35 | 1.944× | 1.827× | 0.252 |
| Q4_0 | attn.qkv_proj | 16200 | 101.924 | 36.75 | 1.845× | 1.730× | 1.047 |
| Q4_0 | attn.out_proj | 4800 | 11.751 | 31.48 | 2.380× | 1.262× | 0.410 |
| Q4_0 | attn.out_proj | 16200 | 37.516 | 33.28 | 1.891× | 1.096× | 1.381 |
| Q4_0 | mlp.fc1 | 4800 | 40.245 | 36.77 | 1.975× | 1.186× | 0.254 |
| Q4_0 | mlp.fc1 | 16200 | 135.728 | 36.80 | 1.851× | 1.588× | 1.047 |
| Q4_0 | mlp.fc2 | 4800 | 24.399 | 30.32 | 1.762× | 1.482× | 0.813 |
| Q4_0 | mlp.fc2 | 16200 | 76.942 | 32.45 | 1.685× | 1.166× | 2.795 |
| Q5_K | attn.qkv_proj | 4800 | 35.707 | 31.08 | 1.759× | 1.650× | 0.253 |
| Q5_K | attn.qkv_proj | 16200 | 120.879 | 30.99 | 1.589× | 1.490× | 1.050 |
| Q5_K | attn.out_proj | 4800 | 14.497 | 25.52 | 1.945× | 1.064× | 0.410 |
| Q5_K | attn.out_proj | 16200 | 46.817 | 26.67 | 1.546× | 0.902× | 1.384 |
| Q5_K | mlp.fc1 | 4800 | 47.366 | 31.24 | 1.774× | 1.098× | 0.271 |
| Q5_K | mlp.fc1 | 16200 | 161.951 | 30.84 | 1.583× | 1.367× | 1.049 |
| Q5_K | mlp.fc2 | 4800 | 30.289 | 24.43 | 1.489× | 1.246× | 0.810 |
| Q5_K | mlp.fc2 | 16200 | 97.231 | 25.68 | 1.365× | 0.949× | 2.812 |

Performance exit-target counts are explicit: Q4_0 ≥42 / Q5_K ≥36 TOPS **0/16**; ≥2.2× FP32 **1/16**; ≥1.2× FP16 **9/16**; quantizer <0.4 ms **4/16**. Two large Q5_K cases are slower than the FP16 path. The implementation does not meet the proposed throughput envelope.

At M=16200, summing the four measured Q4_0 projections gives **639.865 → 352.109 ms (1.817×)**. Q5_K gives **653.458 → 426.877 ms (1.531×)**. Multiplying by 200 block visits gives 70.422 s and 85.375 s of candidate projection work. These are arithmetic projections from layer timings, **not measured sampler time**: attention, LoRA, memory movement and all other model work are excluded.

| Format | Projection | Normal NRMSE | Outlier NRMSE | Whole-block 80k SNR dB | Isolated 80k impulse SNR dB |
| --- | --- | --- | --- | --- | --- |
| Q4_0 | attn.qkv_proj | 0.00535025 | 0.01054647 | 94.70 | 73.98 |
| Q4_0 | attn.out_proj | 0.00534688 | 0.01090731 | 98.10 | 73.02 |
| Q4_0 | mlp.fc1 | 0.0053469 | 0.01077898 | 95.05 | 72.73 |
| Q4_0 | mlp.fc2 | 0.00534742 | 0.0106582 | 90.60 | 72.73 |
| Q5_K | attn.qkv_proj | 0.00535009 | 0.01055208 | 94.83 | 73.98 |
| Q5_K | attn.out_proj | 0.00534731 | 0.0109219 | 98.21 | 72.98 |
| Q5_K | mlp.fc1 | 0.00534743 | 0.01078727 | 95.17 | 72.70 |
| Q5_K | mlp.fc2 | 0.00534749 | 0.01066493 | 90.75 | 72.72 |

Activation codes exactly match the independent Q8_1 oracle; repeated candidate outputs are bitwise deterministic. FP32 reduction order differs from the oracle, so arithmetic parity is measured separately from repeat determinism. The original whole-32-element extreme fixture exceeds 85 dB. **An isolated 80,000 impulse is only about 73–74 dB against unquantized FP32**; finiteness, exact activation codes and close numerical agreement with the quantized oracle do not turn that into an 85 dB result. This bounds the accuracy claim to the actual fixtures, not every possible high-amplitude distribution.

Real model throughput here covers Q4_0 and Q5_K. Q4_K/Q8_0 have independent byte-layout and numerical tests; no real model throughput claim is made for those formats. The API allocates no full dequantized weight buffer; Q8 activation data, FP32 metadata and outputs still consume memory.

### Rejected and corrected experiments

- Initial NT half stores did not compile because the builtin rejected the HIP half structure. Bit-preserving uint16 stores fixed that issue.
- An early accumulator schedule spilled and was rejected before linking. Rolled sub-block work and late epilogue address formation removed the register overlap.
- Benchmark01 retains the rounding mismatch. Benchmark02 fixed it and widened integer microtile reuse. Benchmark03 added prefetch and expanded normal/outlier checks to 1,024 rows.
- Benchmark04 tested BM64, but its post-run VRAM gate failed: pre 16.39 MiB, final post 210.09 MiB. **Its timings are excluded from accepted selection.** The previously validated benchmark03 source was restored. Current graphics-client observations do not prove which activity overlapped those samples.
- The supplied extreme oracle fills whole 32-element blocks with +80000/-75000, producing 90.60–98.21 dB in the full experiment. A separate isolated impulse remains covered by exact-code/oracle/finite/determinism checks; its roughly 73 dB result is not relabeled as passing the homogeneous-block 85 dB condition.

## Activation quantizer logical traffic

For FP32 input the algorithm reads 4MK bytes and writes MK bytes of INT8 codes plus 8(MK/32) bytes of FP32 scale/sum metadata: **5.25MK logical bytes**. This calculation is not a DRAM counter or a cache-hit measurement.

| M | K | FP32 input MiB | Input / 128 MiB | Logical traffic MiB | Logical TB/s required for 0.4 ms | Measured ms | Effective logical GB/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16200 | 5376 | 332.23 | 2.596 | 436.05 | 1.143 | 1.047 | 436.8 |
| 16200 | 14336 | 885.94 | 6.921 | 1162.79 | 3.048 | 2.795 | 436.2 |

Both input working sets exceed the stated Infinity Cache capacity. The <0.4 ms target is a measured miss for these sizes. N-slab scheduling protects the weight working set by design; no evidence here establishes cache residency or the physical bandwidth that each logical byte uses.

### Additive LoRA preservation

The opt-in Comfy GGUF bridge adds supported LoRA updates using the **original unquantized activation**. An M×rank intermediate and in-place addmm avoid a dense delta-weight matrix and a second full M×N output. The real H3 qkv adapter has rank 384; other measured H3 projection adapters use rank 128.

The independent CPU formula matched the installed public LoRA API with relative error 8.44e-8 and maximum absolute error 1.91e-6. Unsupported slices, functions, model scaling, DoRA/mid/reshape variants and small M/N fall back to the native implementation. Exact decoded GGUF values differ from intermediate BF16 rounding; application-level effects must be judged using Mission 4.

## Mission 2 — Sage v3.5 and video brick sparsity

### Sage v3.5: measured default inside the explicit Sage API

The D128 kernel uses BM128/BN128, wide LDS reads, static DPP row sharing and FP16 PV after INT8 QK. The final linked ISA contains no ds_bpermute in the main attention kernels. The v3.5 TU has 33 architecture-specific objects, at most 233 VGPR and 48 KiB LDS, with zero spill/scratch/warnings.

The `sage_attention(..., mode="sage_v3")` D128 route now selects v3.5. D64 retains its existing implementation; `sage_v3_legacy` explicitly selects the old BN64 kernel. **The global SDPA hook still defaults to `sdpa_approx="none"`**; this change does not silently enable quantized attention globally.

[Final-pair benchmark03](results/v03_attention_bench03.json) uses three alternating ABBA/BAAB rounds, two warmups, public allocation/conversion/quantization costs, sampled FP64 references and whole-output comparisons. A and B below come from the same paired legacy-v3.5 comparison.

| Case | Legacy A ms | v3.5 B ms | Paired speedup | Effective TF/s | Sample FP64 NRMSE | SNR dB |
| --- | --- | --- | --- | --- | --- | --- |
| B2/H16/S4096 noncausal | 10.841 | 8.174 | 1.330× | 33.63 | 0.01303143 | 37.70 |
| B2/H16/S4096 causal | 6.301 | 4.555 | 1.375× | 30.18 | 0.00350501 | 49.11 |
| H3 B1/H56/S16200 | 276.174 | 207.105 | 1.333× | 36.33 | 0.00941386 | 40.52 |

Every precision and repeat-determinism gate passes. H3 reaches the proposed 35–38 TF/s interval; the synthetic noncausal and causal cases do not. Effective causal FLOPs count visible pairs, not the full square.

Two integration defects were corrected without weakening arithmetic tests: contiguous-but-misaligned FP16 K/V views now get aligned copies only when necessary; existing Sage2 v4 scratch allocation now rounds NK in 64-token units, matching its actual kernel accesses. NK 65/127/129 and undersized low-level buffers are regression-tested. These changes preserve existing v4 opt-in status.

### 4×4×4 brick sparse: memory improvement, quality target missed

The explicit video API maps verified raster tokens into 64-token bricks, fuses Q/K gather-quantization-pooling, gathers V in-kernel and scatters output to the original token order. It masks padding before softmax, keeps conditioning keys and uses dense conditioning queries. The H3 prefix1400 + grid(37,20,20) plan pads 16200 to 17408 tokens, including 1208 masked positions. Plan maps are factory-created and protected against mutation.

It requires inference, D128, S≥16000, a real temporal video grid, exact prefix/grid semantics and explicit enablement. It is not installed as a global attention replacement and is not used for Image-DiT. Dense warmup/boundary scheduling and the existing strict sampled-row quality policy remain active.

Sampled quality and checked-path timings below use the explicitly labelled evaluation-only interior schedule (step 2/4, block 25/50); the captured schedule is step 1/4, block 4/50. Production warmup/boundary rules are unchanged, and both evaluations reject all three candidates.

| Policy | Actual skipped fraction | Raw ms | Raw speedup vs paired dense | Whole-output NRMSE | Sample max-row NRMSE | Public speedup including quality/fallback | Result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| topk50 | 0.4596 | 158.168 | 1.721× | 0.055661 | 1.285394 | 0.626× | dense fallback |
| topk65 | 0.5947 | 121.305 | 2.234× | 0.092345 | 1.297615 | 0.685× | dense fallback |
| cdf90 | 0.6241 | 115.113 | 2.366× | 0.145572 | 2.133090 | 0.696× | dense fallback |

Raw sparse throughput does not establish usable acceleration: all three policies fail the quality gate, and the public checked path is slower after computing/rejecting the sparse candidate and returning dense output. The dense fallback is the tested result, not an invisible success reclassification.

For top-k policies, **output-inclusive additional peak is 698.807 MiB**, versus the historical raster implementation's **1337.887 MiB** on this capture (47.77% less). The new **temporary peak excluding the 442.969 MiB output is 255.838 MiB**. These scopes must not be mixed. CDF has 699.198 MiB total / 256.229 MiB temporary peak. The directly measured legacy/dense Sage temporary peak is separately 665.105 MiB.

A single [CDF 0.999 calibration](results/v03_brick_cdf999_calibration.json) reduced actual sparsity to 0.1940 and whole-output NRMSE to 0.02801, but sampled worst-row NRMSE remained 1.28001 and minimum cosine 0.49365. It was rejected; returned dense output had zero measured error. This is quality-only evidence, not a timing result. The [source archive mapping](results/v03_brick_cdf999_source_archive.json) binds the executed script to its byte-identical preserved reproduction copy. A full-density H3 brick oracle was not run, so pooling, permutation-induced quantization and worst-row errors are not attributed to a single mechanism.

Additional PV pruning remains disabled (`pvthreshd=0` only), and no real Wan S=24,000 measurement was performed.

### Sage2 v5: rejected before production

The first lifetime-aliasing attempt produced 2 VGPR spills, 12 scratch bytes/lane and 18 warnings. A later schedule produced up to 178 spills and 608 scratch bytes/lane. Both were rejected under the zero-spill rule. No GPU throughput or quality result is claimed, no v5 operation is registered, and no public `sage2_v5` mode is shipped. [Rejected-build evidence](results/v03_sage2_v5_rejected.json) preserves the attempts. The existing explicit `sage2_v4` remains separate.

## Mission 3 — sequence and fused head kernels

### Status and measurement scope

Mission 3 kernel correctness and the five-case paired benchmark passed on the
RX 6900 XT. The D256 throughput and speedup targets were **not reached**.
The table below records the successful implementation separately from that
performance shortfall.

Measurements use PyTorch 2.11.0+rocm10.0.0 (HIP runtime version
7.15.26333), the same final candidate binary pair throughout, three warmups per
arm and five ABBA cycles: ten CUDA-event samples per arm. Values are medians.
The in-place fusion benchmark restores its input before each sample and excludes
that common reset from both timed arms. These are kernel/API microbenchmarks;
H3/Anima end-to-end results belong in Mission 4.

| Case | Explicit baseline | Baseline ms | Native ms | Speedup | Numerical comparison |
| --- | --- | ---: | ---: | ---: | --- |
| D256 dense forward, B2/H16/S4096/D256, FP16 | PyTorch SDPA MATH | 62.678442 | 27.496511 | 2.2795x | NRMSE 3.31617e-4 |
| Causal window (128,0), B1/H8/S4096/D128, FP16 | Dense masked SDPA MATH | 17.070745 | 0.282485 | 60.4306x | NRMSE 3.05565e-4 |
| Packed causal forward, H8/D128, lengths 127/513/1024/2048, FP16 | Per-sequence torch-rdna2 Flash loop and concatenation | 0.693175 | 0.491670 | 1.4098x | NRMSE 0 against that loop |
| Same packed fixture, forward plus Q/K/V gradients | Per-sequence Flash loop and autograd | 3.568910 | 2.340955 | 1.5246x | Separate forward/backward correctness tests passed |
| Head RMSNorm plus partial split-half RoPE, B1/S4096/H32/D128 | Eager FP32 RMS, gamma, rotation and in-place copy | 4.111399 | 0.502620 | 8.1799x | Max Q/K NRMSE 5.84328e-8 |

Evidence:
[raw paired measurements](results/v03_sequence_bench01.json),
[benchmark guard](results/runs/v03-m3-sequence-bench01.json),
[correctness log](results/runs/v03-m3-sequence-tests02.log),
[correctness guard](results/runs/v03-m3-sequence-tests02.json).

The benchmark and regression guard both recorded ten protected repositories,
zero drift, VRAM 16.39 MiB before and after, the required lock and both MIOpen
guards, no bytecode writes, and identical binary hashes before and after.
These checks establish the conditions of these runs. They do not replace the
separate full dual-PyTorch frozen-pair test gate.

### D256: zero-spill forward extension, throughput target missed

The dense exact Flash path now supports D256 forward, including strided
logical BHSD tensors and GQA. The D256 specialization adjusts the compiler
occupancy constraint so its larger live state stays in registers. The final
fat binary builds gfx1030/gfx1031/gfx1032 with zero VGPR spill, zero SGPR spill,
zero scratch and zero compiler warnings. The isolated D256 probe measured a
maximum of 164 VGPRs and 48 SGPRs; all-architecture resource evidence is in
[v03_sequence_cpu_probe.json](results/v03_sequence_cpu_probe.json).

At the measured shape it delivers **19.9937 useful TF/s** under the dense
4*B*H*S*S*D operation-count convention. This misses the 21–25 TF/s target and
the 5–7x-over-MATH target: the measured improvement is 2.2795x. No claim of
meeting either target is made. No unsupported D80/D96/D192 work or D128
backward target chase was added to compensate for this shortfall.

D256 is inference-only in this release. Native backward and packed varlen
remain D64/D128. The explicit window API rejects D256 gradients; the general
dispatcher retains its supported fallback behavior for unsupported training
and dense-mask cases. The exact attention path retains the project's
FP16-operand, FP32-accumulation arithmetic contract even with BF16/FP32 I/O;
it is not a full-FP32 matrix-multiply precision guarantee.

### Native windows: skip invisible tiles, preserve one visibility relation

Forward and dQ clamp their K-tile range. dK/dV clamp the transposed Q-tile
range. All three apply the same final elementwise mask at partial boundaries.
This avoids constructing a dense boolean mask and avoids processing distant
tiles for a bounded window.

The measured 60.4306x compares the same windowed mathematical result against
**dense masked MATH**, which still performs dense attention work. It is not
a 60x result against another native local-attention implementation or against
the existing dense Flash kernel. For S4096 and window (128,0), each query
sees its current key and up to 128 previous keys. The exact visible-pair count
per head is 520,128, compared with 16,777,216 dense pairs. Tile boundaries add
some work beyond the visible pairs. Algorithmic work reduction and avoided
dense intermediates are central to this measured speedup. The ten native
samples ranged from 0.229690 to 0.345490 ms; the table uses the ABBA median.

Causal and window alignment is **local upper-left**: key j is visible to
query i when j <= i for causal attention and i-L <= j <= i+R for nonnegative
extents. An extent of -1 is unlimited. No key_length-query_length shift is
applied. This contract differs from bottom-right alignment for unequal
lengths and must be respected by adapters.

Gradient tests cover D64/D128, GQA, partial tiles, asymmetric Q/K lengths,
causal and noncausal windows, and (0,0). A single-key softmax has exactly zero
Q/K derivative. Its oracle is therefore checked with an absolute bound
2e-7, rather than dividing by a zero reference norm. All nonzero-reference
gradient tolerances remain NRMSE < .004. Observed zero-reference residuals
were at most 1.19209e-7, while the nonzero-reference window gradient NRMSE
range in the focused diagnostic was approximately .000278–.000390.

### Packed varlen: device offsets and native gradients

The packed API accepts THD Q/K/V and device int32 cumulative lengths. The
grid uses explicit host maxima; CTAs load sequence boundaries on the device.
The wrapper never calls .item() or .tolist() on cumulative lengths. Forward
and backward support GQA, empty individual Q/K sequences and all-empty
queries. A KV sequence with no queries receives exactly zero dK/dV.

A stream-ordered device validator checks endpoints, range, monotonicity and
declared maximum lengths before data kernels use the offsets. Bad values
fail closed to zero outputs and gradients, with a device status bitmask.
The default return_status=False preserves an output-only API; integrations
with untrusted or newly produced offsets should request return_status=True
and inspect it at an existing synchronization boundary. Zero output for bad
metadata is not a successful attention result.

The measured baseline already knows its offsets on the CPU. It slices each
sequence, calls existing Flash attention, then concatenates results. Thus
the 1.4098x forward and 1.5246x forward-plus-backward gains measure packed
execution against that loop; **they do not measure avoided device-to-host
.tolist() synchronization**. Both arms already avoid padded attention.
The fixture would waste 54.6875% of token slots in a uniformly padded
4-by-2048 representation, but that fraction is descriptive and is not an
independently measured padding speedup.

Packed forward had zero measured NRMSE against the loop on this fixture.
The benchmark does not emit a packed-backward numerical metric; independent
gradient oracle tests in the eight-test M3 regression suite validate those
gradients. The all-empty-query regression exposed zero-stride metadata from
an expanded empty upstream gradient: PyTorch treats an empty tensor as
contiguous even with zero strides. The wrapper now materializes canonical
empty THD metadata while preserving autograd, and the regression passes.

### Fused Head RMSNorm and ND split-half RoPE

One Wave32 owns one head. It loads the head into registers, computes the RMS
over all D features, applies independent shared or per-head gamma, and rotates
only the requested leading prefix with caller-supplied FP32 2-by-2 matrices.
The source head is fully read before any writes, so provably disjoint Q/K
views within a shared QKV allocation can be updated in place.

The H3-compatible D128/rot_dim96 case pairs features [0:48] with [48:96].
The final [96:128] tail is normalized and gamma-scaled without rotation.
FP32 Q/K never pass through FP16; reductions, scaling and rotation use FP32,
with one final cast for FP16/BF16 outputs. The operation is inference-only.
Its ordinary FP32 sum of squares is not overflow-rescaled, so arbitrary
finite values outside the FP32 reduction range are not promised safe.

The measured fusion case uses FP32 disjoint Q/K views in a QKV allocation,
BF16 shared gamma, the partial 96-feature prefix and an unchanged V segment.
It improves 4.111399 ms to 0.502620 ms against the stated eager operation
sequence. The functional API clones Q/K and returns their outputs; the
in-place helper returns None. Adapters preserve their public tuple-return
contract explicitly.

ND offsets apply to position coordinates before frequency construction.
They are independent of tensor storage offsets. Frequency construction is
a reusable PyTorch helper; the fused kernel consumes the matrices and does
not recompute trigonometric functions per head.

#### Actual failure, machine-code diagnosis and validated correction

The first mixed-gamma fusion regression crashed with a GPU memory aperture
violation. Controlled cases isolated the failure to BF16 gamma: FP32 shared
and per-head gamma passed with contiguous inputs and shared QKV views.
CPU-only host stubs verified all original kernel arguments and dispatch
dimensions, while source index bounds fit the input allocations.

The emitted gfx1030 D128/FP32 instructions contained a bad BF16 path in the
second rotary pair iteration. That branch bypassed the assignments that
restore v8:v9 to (lane,0), then used those registers to construct the X store
address. The BF16 branch retained a gamma-address word and a prior
floating-point result in those address registers. The report records this
observed machine-code path without assigning the defect to an unproven
specific compiler pass.

Gamma dtypes now select static Q/K template instantiations on the host.
The kernel entry selects the Q or K row routine, whose gamma type is fixed
at compile time. The public API, independent gamma dtypes and one Q+K launch
are retained. There is no eager FP32 gamma conversion to hide the problem.

The repaired fusion TU contains 243 code objects: 81 dimension/activation/
Q-gamma/K-gamma combinations per architecture across the three targets.
It has maximum 50 VGPRs, zero LDS, zero spills, zero scratch and zero warnings.
The entire combined binary contains 2,901 zero-spill/zero-scratch/zero-warning
code objects.

The eight-test M3 suite passed after the correction in 0.970 s with no
warnings, failures, errors or skips. It includes all 81 static dtype routes,
D64/D128/D256 partial rotary prefixes, unequal Q/K head counts, and the
original mixed-gamma shared-QKV regression across all three activation
dtypes. The bad source/object/disassembly identity, controlled run hashes,
specific instruction path, corrected pair and successful guard/test evidence
are preserved in
[v03_fusion_bf16_codegen_failure.json](results/v03_fusion_bf16_codegen_failure.json).

### Binary identity for these M3 results

- HIP: 9d67d7f5b5f1fa77b0abfcc992aa7d787ee100b360ea1a3adf38ab2f8dcefafb
- abi3: bbd79f432456d25fd63003966801dba3249dcf9aaeb8751b8c7b66947890a4b2

The [frozen manifest](results/frozen_manifest_v03.json) binds this exact pair
to the complete 80/80 test results on each of the two PyTorch runtimes.

The optional Tensor-returning `torch.compile`-clean operator surface and native bool-mask backward were not implemented. Packed varlen forward/backward is implemented; arbitrary masked training retains its MATH fallback.

## Mission 4 — full H3 and Anima application measurements

### H3 production workload and paired timing

The original 640×640×124-frame graph ran with four Euler/simple steps, seed 42 and Turbo LoRA strength 0.85. Warm baseline and warm candidate preceded the measured B–C–C–B arms; a separate dense FP32 reference followed. All **7/7** full generations succeeded. Every arm produced finite float RGB of shape [124,640,640,3] before video encoding. Workflow semantics, source/build/frozen proof and both binary hashes remained unchanged. The final guard recorded **16.39 MiB before and after, ten protected repositories and zero drift**.

The baseline is the **current exact-topology Flash bridge with original eager GGUF Linear**. It is not the historical v0.2 single smoke. Historical H3 sampler 306.182 s / request 342.269 s remain contextual; they are not used to calculate the speedup below. The full candidate combines Sage v3.5, packed GGUF with additive FP32 LoRA and fused head RMSNorm/RoPE.

Each table value is the median of two measured runs, excluding both warmups. Sampler timing synchronizes the sampler call and includes its model-loading/bridge context; decode timing covers the VAE call. Request timing also includes the full workflow, CPU checkpoints/RGB capture and video encoding.

| Scope | Baseline seconds | Candidate seconds | Paired speedup |
| --- | ---: | ---: | ---: |
| Sampler | 207.784706 | 141.332159 | 1.470187× |
| VAE decode | 24.272840 | 24.197468 | 1.003115× |
| Full instrumented request | 247.350443 | 180.944482 | 1.366996× |

Sampler time falls by **31.9814%**, and the **141.332159 s** candidate median reaches the requested 110–145 s interval. Individual candidate sampler times are 141.527056 s and 141.137262 s. This is a measured speed result for the combined profile; its quality and repeatability limits are reported below.

The sampler's PyTorch peak allocated memory is 11121.296875 MiB for each baseline and 10848.529297 MiB for each candidate, a 272.767578 MiB reduction. This is the allocator peak for that scope, not total process/device VRAM or an Infinity Cache measurement.

Both measured candidates record 817 fused GGUF calls, 808 additive LoRA calls, 200 in-place fused norm/RoPE calls and 202 accelerated sampler attention calls with zero sampler attention fallback. GGUF records 212 native fallbacks: 204 unsupported quantization cases and 8 tiny-output cases. Nested public-entrypoint shape observations are not counted as independent kernel launches. The expected H3 attention shape [1,56,16200,128] is observed in every arm.

Evidence: [complete H3 summary](results/e2e_v03/h3_pair01/summary.json), [arm records](results/e2e_v03/h3_pair01/runs.json), [workflow contract](results/e2e_v03/h3_pair01/case.json), and [accepted guard](results/runs/v03-h3-e2e01.json).

### H3 RGB quality against the scoped FP32 reference

The reference performs FP32 GGUF intermediate dequant/patch and chunked FP32 dense SDPA. In this H3 run, 825 quantized-matrix weight returns were actually observed as FP32. It recorded 202 reference attention calls in the sampler and 958 through decoding, with no unsupported-reference fallback. Other model operations retain their native dtypes. **This is not an entirely FP32 model.**

Reference sampler/decode/request times are 965.081553 / 67.318377 / 1045.966035 s. These are single reference-run observations and are excluded from the paired performance calculation. The Q-axis chunking retains every K/V key and the full softmax normalization domain.

Quality compares **all 124 pre-codec float RGB frames**, without resizing, alignment or frame selection. PSNR uses peak 1 and MSE over all frames. SSIM uses an 11×11 Gaussian window, sigma 1.5, population covariance, a five-pixel border exclusion and mean RGB channels. No unrequested pass/fail threshold is invented.

| Measured run / mode | All-frame-MSE PSNR dB | Minimum frame PSNR dB | Mean frame SSIM | Minimum frame SSIM |
| --- | ---: | ---: | ---: | ---: |
| 2 / baseline | 39.473061 | 34.814213 | 0.995945738 | 0.988991391 |
| 3 / candidate | 33.620652 | 29.332527 | 0.987088754 | 0.969665933 |
| 4 / candidate | 29.922856 | 25.665710 | 0.970779638 | 0.928892794 |
| 5 / baseline | 39.607469 | 34.688618 | 0.996052660 | 0.988691563 |

The baseline lies at 39.47–39.61 dB, while the candidates lie at 29.92–33.62 dB on this fixed prompt/seed. The speed gain therefore comes with observed numerical/visual differences. Both candidate measurements are retained; the better one is not selected as the sole quality result.

### H3 full-generation repeatability limit

The measured baseline pair (runs 2/5) and candidate pair (runs 3/4) both fail whole-RGB bitwise equality. Their differences have very different magnitudes:

| Repeat comparison | All-frame-MSE PSNR dB | Minimum frame PSNR dB | Mean frame SSIM | Minimum frame SSIM |
| --- | ---: | ---: | ---: | ---: |
| Baseline 2 vs 5 | 57.437355 | 54.069740 | 0.999916757 | 0.999840352 |
| Candidate 3 vs 4 | 29.203801 | 25.089060 | 0.967521205 | 0.922808685 |

All four recorded sampler-output tensor hashes already differ before decoding in each pair, despite identical workflow semantics, geometry and seed. Decoder effects cannot by themselves explain the observations. The worst candidate-repeat frame is 85; visual inspection of that frame also shows a mouth-shape difference. The source RGB arrays, sampler hashes and all 124 frame metrics are retained in [full repeat evidence](results/v03_h3_repeat_quality.json).

![All 124 H3 RGB quality and repeat-agreement curves](results/figures/v03_h3_quality.png)

The figure uses every original frame index 0–123 without smoothing or resampling. Its top panel compares each measured arm against reference 6; its bottom panel compares the two measured repetitions within each mode.

**The combined H3 approximate profile remains experimental.** Fixed-input kernel repeat tests do not establish whole-generation repeatability. A single reference run's trivially true bitwise-repeat field is not used as evidence of reference repeat determinism.

Source review found no explicit LoRA patch accumulation, persistent numeric cache, stale-pointer ownership path, overlapping norm stores or missing Sage LDS initialization/barrier. These checks do not establish the cause. Quantization is discontinuous at code boundaries, so amplification of small upstream differences is a mathematical possibility; actual input/weight/factor equality and the first divergence were not captured, so that explanation remains a hypothesis.

The bridge fuses 17 calls beyond the 800 main projections: nine M586 conditioning/refiner calls, four M414/K32 input projections and four M15200/K96 input projections. Their actual activation distributions are not covered by the 16 main benchmark cases. Candidate Sage is enabled in sampler and decoder contexts; GGUF and fused norm apply only to the sampler.

### GGUF-excluded H3 diagnostic — completed

The diagnostic retained the original graph, seed, LoRA, Sage v3.5 and fused norm, and disabled only the packed GGUF bridge. One warm candidate and two measured candidates completed all 124 frames using the frozen CLI. Each arm recorded 200 fused norm calls and 202 sampler attention calls, with zero attention fallback. The accepted guard recorded 16.39 MiB before and after and ten protected repositories with zero drift. This is a repeat-quality diagnostic, not a new paired performance claim.

The CPU comparison reverified the RGB payload hashes and matched graph, copied input, workflow settings, binaries and frozen/source proof to the main run. It used the unchanged frozen RGB comparison routine and the original main reference arm 6. All 124 frames were included.

| Comparison | All-frame-MSE PSNR dB | Minimum frame PSNR dB | Mean frame SSIM | Minimum frame SSIM |
| --- | ---: | ---: | ---: | ---: |
| No-GGUF repeat 1 vs 2 | 33.261854 | 27.508844 | 0.985434772 | 0.949485900 |
| No-GGUF arm 1 vs main reference 6 | 31.136784 | 26.038928 | 0.981334441 | 0.953345346 |
| No-GGUF arm 2 vs main reference 6 | 31.792838 | 25.860394 | 0.984137826 | 0.964391914 |

**The packed GGUF path is not necessary for the large repeat difference.** Removing it did not restore the baseline pair's 57.44 dB repeat agreement. All four recorded sampler tensor hashes already differ in the no-GGUF pair. This one ablation neither assigns a fraction of the error to GGUF nor establishes that GGUF is error-free. Sage, fused norm and native upstream differences remain unseparated; no first-divergence capture or root cause was established.

Evidence: [complete diagnostic summary](results/e2e_v03/h3_no_gguf01/summary.json), [accepted diagnostic guard](results/runs/v03-h3-no-gguf01.json), and [all-frame diagnostic quality](results/v03_h3_no_gguf_quality.json). The latter is a CPU-only companion to the GPU evidence, bound to both accepted guards and the unchanged RGB/source hashes.

### Anima — completed real generation; approximate profile not recommended as a default

The original 1024×1024, 30-step, seed 20261107, CFG 4.0 Euler/simple workflow completed **7/7** arms: two warmups, B–C–C–B measurements and one scoped FP32 reference. The baseline uses the exact-topology Flash bridge. The candidate uses Sage v3.5 plus the functional head RMSNorm/RoPE bridge; this workload has no GGUF adapter.

The functional bridge returns copied outputs and preserves input storage, while H3 uses the in-place contract. Each measured Anima candidate recorded **840 out-of-place fused norm calls** and **1,704 sampler attention calls with zero attention fallback**. Self-attention [2,16,4096,128] and cross-attention with 512 K/V tokens were observed. Nested public-entrypoint observations are not added together as independent launches. Only runtime API contracts were inspected; dependency implementation code was not copied.

The original runtime environment was selected without changing upstream files or installing packages. An earlier attempt failed before generation because its selected environment lacked `comfy_kitchen.int8_decode`; that [failed attempt](results/e2e_v03/anima_pair01/error.json) and [guard](results/runs/v03-anima-e2e01.json) remain recorded. The successful attempt used the existing Moss environment, with the same PyTorch 2.12 / HIP 7.17 runtime versions already validated. Its final guard recorded **16.39 MiB before and after, ten protected repositories, zero drift, unchanged sources and unchanged binaries**.

| Scope | Baseline seconds | Candidate seconds | Paired speedup |
| --- | ---: | ---: | ---: |
| Sampler | 44.995652 | 44.611370 | 1.008614× |
| VAE decode | 0.200952 | 0.195933 | 1.025614× |
| Full instrumented request | 46.594711 | 46.135143 | 1.009961× |

Sampler peak allocated memory was 504.218 MiB in both measured modes and 768.226 MiB in the reference arm. These are PyTorch allocator peaks, not total device VRAM.

These are medians of two measured runs per mode. The sampler point estimate improves by only 0.8540%; this small two-pair result is not evidence of a large or broadly reliable acceleration. Anima had no separate numerical speed target in the handoff.

The reference recorded 1,704 FP32 attention calls in the sampler. No GGUF weights were involved; native model and VAE operations retained their observed dtypes. Reference sampler/decode/request times were 233.935266 / 0.689465 / 235.936063 s and are excluded from paired performance. The reference is **FP32 dense attention, not a whole-model FP32 execution**.

| Measured run / mode | RGB PSNR dB vs reference 6 | RGB SSIM vs reference 6 |
| --- | ---: | ---: |
| 2 / baseline | 37.753631 | 0.991854922 |
| 3 / candidate | 22.827128 | 0.877641428 |
| 4 / candidate | 22.827128 | 0.877641428 |
| 5 / baseline | 37.753631 | 0.991854922 |

Every output is finite float RGB of shape [1,1024,1024,3]. Quality uses the same pre-codec, full-resolution definitions as H3. The baseline pair and the candidate pair each have identical RGB payload hashes; the [CPU repeat companion](results/v03_anima_repeat_quality.json) rechecks those payloads directly. This establishes repeat agreement for these measured runs only. A single reference arm does not establish reference repeat determinism.

Visual inspection of the baseline/candidate/reference contact sheet also shows changes in head/face placement and book details in the candidate.

**The approximately 0.9% sampler-time reduction does not justify the observed reference-agreement loss for this Anima profile.** No new numerical quality threshold is invented, and no cause is assigned separately to Sage or fused norm without an ablation. The global exact path remains the default.

Evidence: [complete Anima summary](results/e2e_v03/anima_pair02/summary.json), [arm records](results/e2e_v03/anima_pair02/runs.json), [workflow contract](results/e2e_v03/anima_pair02/case.json), [accepted guard](results/runs/v03-anima-e2e02.json), and [repeat evidence](results/v03_anima_repeat_quality.json).

Execution acceptance and the evidence field `production_target` describe successful full-size workload execution and preserved geometry. They do not certify fidelity or approve deployment of an approximate profile.

## Reproduction and evidence integrity

All benchmarks and complete release suites run under `scripts/run_guarded_v03.py`. Its lock is `/tmp/rdna2_gpu_swarm.lock`; it records both MIOpen guards and `PYTHONDONTWRITEBYTECODE=1`, mounts upstreams read-only, checks all ten protected repositories before/after, and requires ≤50 MiB device allocation after child exit. Guard logs are made portable before their hashes are sealed. A failed child or post gate is retained as failure evidence and is not accepted as a benchmark.

[Evidence summary](results/v03_evidence_summary.json) joins benchmark output paths and binary hashes to actual guards, preserves rejected benchmark04 and distinguishes historical from current-pair measurements. It can be regenerated without changing source using `python3 -B scripts/summarize_v03.py --overwrite`.

The complete release suites and seal can be reproduced with the two runtime executables supplied as local command arguments. Real GGUF and Comfy roots are likewise runtime arguments; private absolute paths are not embedded in release sources or evidence. Prebuilt binaries and model weights are local build/runtime artifacts, not committed to Git. Canonical freeze validation in the measured workspace also consumes the original compiler logs. A fresh clone contains the portable diagnostic copies and their original/derived hash mapping; reproducing the original canonical hash check requires restoring the original binary/log artifacts. A rebuild is not assumed to reproduce the original binary SHA.

### Public export boundary and legacy portability

A broader pre-publication audit found private paths in 213 files inherited byte-for-byte from the starting revision. None was a newly added v0.3 artifact, a kernel/library source, a test or the README. Thirteen were legacy top-level results JSONs, which fall inside the handoff's explicit public-path scope.

Those 13 records now have portable derived copies at their existing public paths. [The legacy portability map](results/v03_legacy_evidence_portability.json) records every original and derived SHA and replacement count. Exact originals remain in an ignored local archive. All 12,158 numeric leaves, structure, non-path strings and retained path suffixes were checked unchanged. No current canonical freeze input was among these files, and the existing freeze validated before and after with identical canonical input hashes. Embedded historical hashes still identify the originals; they were not rewritten to imply byte identity with the derived copies.

The remaining 200 inherited files are local operational/private historical material: the protection manifest, 12 machine-specific operational scripts, one legacy notes file, 120 older E2E records and 66 older guard records. [The explicit export policy](results/v03_public_export_policy.json) and `.gitattributes` omit exactly these files from `git archive`. All kernel, binding, Python library and test sources, every newly added v0.3 release artifact and the portable compiler diagnostics are included.

**This is a public-export boundary, not a claim that the local development Git tree or its historical commits contain no machine paths.** The local files remain unchanged so protection checks and the canonical 144-source freeze continue to refer to the actual measured environment. No Git history was rewritten.

The publication audit checks the actual archive entry set against Git attributes and verifies every included payload against its staged Git blob, including decoded JSON strings and PNG metadata. Its private-path gate applies to the entire exported artifact; the mandatory source/test/README and top-level results scopes remain included. Canonical replay still requires local operational scripts/configuration, original compiler logs/binaries and workload inputs. In particular, the old H3 layout record `results/e2e_v02/h3_capture24/capture.json` remains local canonical provenance referenced by the unchanged H3 case hash; the public archive does not relabel a derived layout record as that original.

The implementation and measurement scope is closed with the accepted final-pair evidence above. Missed performance goals, rejected sparse/v5 candidates, optional unimplemented surfaces and application-quality limits remain explicit. The containing Git commit records this report together with the source and portable evidence; the frozen manifest continues to identify the measured binary pair and original freeze revision.
