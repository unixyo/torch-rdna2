# Frozen real image-generation evidence for v0.2

Evidence is scoped to the existing local workflows, seed and checkpoints. Full-image fidelity is approximate; these experiments do not establish bit equality to native output or quality across a prompt distribution.

Frozen pair: host `49b6a7f83fcf68e16fab16603d409287550ac04bce85775405610dbdc053a12a`, HIP `0538f6e0b216bcd2b82a0c984a62e90925c277aa0c398655cdf3f5323c90d158`. All successful jobs use the global lock, read-only protected runtimes, target-only outputs/caches and pre/post VRAM gates.

## Anima: actual 1024×1024, 30 steps

`anima_direct_full30_11modes03/summary.json` and `runs.json` contain three warm generations plus symmetric native/candidate and manual_vt/candidate ABBA. Native, manual_vt and candidate each reproduce their RGB tensors bit for bit on their timed repeats.

| Paired denoising comparator | Reference median | RDNA2 median | Speedup |
|---|---:|---:|---:|
| Native | 79.456076417 s | 44.950614810 s | 1.767630471× |
| FP16 manual_vt | 55.216852878 s | 45.002030915 s | 1.226985799× |

Native-paired VAE median 0.540663911→0.185959191 s (2.907433126×); manual-paired VAE 0.541744197→0.191770392 s (2.824962657×). Timed denoising peak allocator: native 2904.556 MiB, manual_vt 3512.431 MiB, candidate 504.431 MiB. Peak denotes the PyTorch allocator after reset, not whole-process resident VRAM.

Every candidate denoiser generation executes exactly 1680 direct model-adapter calls: 840 self-attention and 840 cross-attention, actual FP16 Q=[2,16,4096,128], K length4096/512. Native runs execute zero accelerated calls. Candidate RGB PSNR versus native is 32.990535 dB; latent NRMSE is 0.057363961. Manual_vt RGB PSNR is 32.285443 dB and latent NRMSE 0.060522474 against the same native reference.

The final native/candidate 1024-pixel PNG pair was also directly inspected: character placement, head pose, book/pudding/cup positions and overall lighting remain aligned; hair contours, finger lines, brooch and page details differ. This is one actual seed pair, not a perceptual-quality guarantee across prompts.

The first global-hook-only attempt did not accelerate Anima's denoiser: its runtime explicitly disables OVERRIDEABLE while selecting MATH. The misleading 24 auxiliary-text hits did not count. That attempt was stopped and its warm records preserved. A one-step diagnostic identified the backend flag, and the explicit model-level opt-in adapter was then used for all final candidate runs. Core forced-MATH semantics are unchanged. This is application integration evidence, not automatic drop-in acceleration of a caller that forbids OVERRIDEABLE.

## Qwen: actual 960×640 edit, 8 steps, INT8 checkpoint

Final `qwen_mask_fixed02/summary.json`, `runs.json`, `qwen_numeric.json`: native denoising19.671553511→10.431001497 s (1.885873903×); VAE2.650834811→0.856943088 s (3.093361562×). Timed denoising peak allocator3736.458→1215.730 MiB. The candidate warm generation contains the numeric diagnostic and parity checks and is excluded from timing.

Each candidate performs352 actual H32 attention calls,1536 INT8 GEMMs,64 application bool-mask conversions and716 temporal-convolution lowerings. Actual H32 runtime shapes are distinct from the historical H24 microbenchmark. Six observed unique INT8 GEMM operand shapes match the native comparator at0ULP. Native paths have zero acceleration counters.

The first candidate incorrectly passed a model-API bool mask directly into PyTorch SDPA. Actual native behavior was established by CPU FP64 replay of all queries/heads for captured8×8 and156×2564 masks: the model API adds bool as numeric0/1 bias. Native versus this additive interpretation NRMSE was4.70e-7 and1.21e-6, versus0.52586 and0.39054 for bool keep-mask semantics. This is an application API mismatch, not a failure of the core SDPA bool-mask contract. See `qwen_numeric_diag01/mask_contract_cpu.json`; CUDA remained uninitialized for that replay.

The corrected model adapter casts this model's bool masks to the QKV dtype before SDPA. Core SDPA still uses True=keep. Final native versus explicit FP32-layout references are near1e-6; the remaining small attention error includes opt-in FP32→FP16 QKV rounding, probability/PV approximation and output rounding. The controls remove and restore all RDNA2 dispatcher registrations and assert zero reference dispatch hits.

Final RGB PSNR32.607406 dB and latent NRMSE0.046790904 improve over the preserved invalid-adapter run's23.222865 dB /0.19714494. Native/candidate timed repeats and candidate warm now each have the same corresponding RGB hash. This supports deterministic approximate generation, not pixel equality to native. Both final native and candidate images were visually inspected by the coordinating agent; composition and pose remain aligned, with fine detail differences.

The initial wrong-mask run and all numeric diagnostic records remain available and must not be presented as final quality evidence.
