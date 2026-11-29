# H3 complete-generation evidence

Final run: `results/e2e_v02/h3_complete05`; guarded job 191e827a-d065-4a9f-a5b6-45c4e55d3dfe, exit 0. This is a real accelerated dense-generation completion smoke. There is no matched native video generation, so neither a full-video speedup nor a native-relative visual-quality score is claimed.

The original local H3 workflow uses the Q4_0 GGUF DiT, the existing Q2_K text encoder, the existing 4-step Turbo LoRA and seed 42. It completed all 4 denoising steps, native-format video-latent extraction, VAE decode, H264 encoding and file saving. The separately replayed real Q5_K fc2 checkpoint tensor is a different checkpoint/quantization experiment and must not be conflated with this Q4_0 workflow.

## Actual execution and artifacts

- Sampler wall 306.182307 s; decoder 24.274300 s; total prompt request 342.269091 s. These are one instrumented candidate run, including loading/capture effects where applicable.
- Actual DiT adapter hits 200; observed Q=K=V=[1,56,16200,128], original FP32. Actual decoder adapter hits 756; observed Q=K=V=[3,32,1797,64], FP16.
- The application explicitly requests direct dense Flash because its caller disables OVERRIDEABLE. Global override stats fwd 0 are therefore expected; the separate actual-module counters prove the chosen path. No core forced-MATH dispatcher behavior is changed.
- The opt-in dense path uses FP16 dot inputs/probabilities with FP32 accumulation and restores the interface dtype. This is approximate attention, not a bit-equal FP32 calculation.
- Decoded tensor shape [124,640,640,3], FP32, all finite, range [0,1], float-pixel SHA256 `62daedc625a539bb1ae8189d793fa8dfce0de6a3013c3d6d574b7d59107a23cb`.
- Native-format serialized **accelerated** video latent: shape [1,24,37,40,40], FP32, finite, tensor SHA256 `54c801ee3f8006f0b03fd2eb529bda6c7b92ab2c09b849eabe7f3124c5a9ba48`. The historical word “native” in its filename denotes the serialization format; it is not an unaccelerated reference.
- Sampler CPU component checkpoint `sampler_components.pt` (11,475,723 bytes) contains the observed video/audio components from both actual NodeOutput results and permits later decoder recovery without repeating denoising.
- Saved MP4 `images/video/h3_rdna2_v02_124f_00001_.mp4`, 814,664 bytes, SHA256 `c65cc00d3789ae5c7f72e9f853929a885926147f6760904c4c95170116f9e2dd`.

CPU PyAV verification decoded every frame and asserted 124 frames, 640×640, 24 fps and 5.166666667 seconds. Raw frames 0/62/123 were extracted without resizing and directly inspected: character/background placement remains coherent and eyes/mouth visibly change; no blank or visibly corrupted frame appears in this three-frame sample. This check is not a comparison to a native-generated reference. See `video_qa/inspection.json`.

The guard verified pre/post 16.39 MiB, all 10 protected repositories at zero drift, read-only runtime sandbox and unchanged frozen host/HIP SHA256 pair. See `results/runs/h3-complete-v02-frozen05.json`.

## Scope of QKV capture and previous failures

The saved call 55 QKV is original FP32 and actual S=16200. Its sampler callback proves step 1 of 4. Lineage tracing was explicitly disabled for this successful dense video run, so grid, token-segment order and layer provenance are unverified; `h3_qkv_unverified.pt` is rejected by the strict sparse gate. The actual video-latent temporal size 37 is observed, but this alone does not establish attention token ordering. Synthetic H3 S=16100 / prefix=1300 results remain separate.

Earlier attempt 02 failed before sampling because the timing wrapper did not preserve a classmethod descriptor. Attempt 03 completed denoising but its result visitor omitted NestedTensor and stopped before decode. Attempt 04 accidentally traced a 50-layer text encoder and exposed a GGMLTensor/TorchDispatchMode constructor incompatibility. These are benchmark observer failures, not kernel failures. All raw records are preserved. Actual runtime CPU fixtures established the correct NodeOutput.result→NestedTensor.tensors traversal and the safe GGML-module pause strategy; the completed run uses tracing disabled, and a separate capture-only probe handles sparse provenance.

## Verified late QKV capture for sparse evaluation

The separate capture-only run `results/e2e_v02/h3_capture24` completed with exit 0 on guarded job `d4a9f8bc-8eac-4974-a7aa-714a6bda7d13`. It deliberately stopped at actual attention call 55 after 54 explicit dense DiT calls. Request wall time was 150.657979 s with lineage instrumentation; this is capture overhead evidence, not a generation-performance benchmark.

The captured call is **zero-based denoising step 1 of 4 and DiT block 4 of 50**, established by the actual sampler callback and active ModuleList block hooks. The model-forward ordinal is separately recorded as 1. It is past the first 25% of sampling and past even a four-block boundary guard. The first-call probe in `h3_capture22` established input ordering at step 0 / block 0 and remains ineligible as a late sparse sample.

| Captured property | Observed value |
|---|---|
| Model | Actual Q4_0 GGUF MiniMaxH3Model, existing four-step Turbo LoRA |
| Q, K, V | Each [1, 56, 16200, 128], BHSD, original FP32 |
| Saved representation | CPU contiguous copies in original FP32; no FP16 rounding before archival |
| Spatial token grid | [37, 20, 20], time → height → width order, 14,800 video tokens |
| Mandatory global tokens | 1,400 preceding video; no global suffix |
| Attention scale | Default 1/√128 = 0.08838834764831845 |
| Other attention settings | Noncausal, no mask, zero dropout, no GQA |
| Strict producer validation | Passed; all five required provenance flags true |
| Raw tensor artifact | `h3_capture24/h3_qkv.pt`, 1,393,485,272 bytes |

This ordering was observed through actual public runtime operations. The packed sampler input [1, 1, 1434048] is linked by object/storage identity to the public `unpack_latents` result, including its actual component shapes and offsets. The returned video [1, 24, 37, 40, 40] passes through the observed reshape and bijective patch permutation `nctrhpwq->nthwcrpq`, producing 14,800 rows. A measured boolean scatter inserts those rows at [400, 15200) before patch projection. A later observed contiguous row-view copy places the projected video at [1400, 16200) in the combined hidden tensor. This proves the prefix from actual data movement; it is not inferred by subtracting an assumed video length from S.

The measured global hidden segments are [0, 6), [6, 408), [408, 586), [586, 986), and [986, 1400). The corresponding runtime context contains 586 text rows, 400 condition-image patch rows and 414 audio rows. Every one of these 1,400 nonvideo rows must remain globally accessible in a sparse plan. The synthetic S=16100 / prefix=1300 benchmark is a separate geometry and is not relabeled as this capture.

Q/K/V retain the same root origin through rowwise projections, residual and FFN operations, split/view changes and the public in-place RMS/RoPE boundary. At that boundary the actual Q, K and V share token-row stride 21504 and disjoint feature intervals [0,7168), [7168,14336), [14336,21504). A bounded public-API CPU/GPU control with the actual BF16 scales, FP32 Q/K and frequencies, rot_dim 96 and epsilon 1e-5 verified an independent FP64 formula, joint token permutation and unchanged V. The actual GPU control report SHA256 is `4d7e772aec63340f152ed339e99e1ef518bc7be4f6f09eea91e635160bef1ec3`. No protected operator implementation source was read or incorporated.

Every attention before the target call was checked for preserved lineage. An unknown operation, ambiguous reshape, reordered or overlapping write, inconsistent root origin or failed observer contract rejects the capture instead of guessing. Attempt 23 stopped at call 2 because the observer lacked the actual rowwise `addcmul_` residual contract; its native operator was left unchanged. A CPU regression verified the exact per-row residual formula, preserved global complements and rejection of an unknown destination before the limited observer addition allowed attempt 24 to finish. The source trace and failure records remain separate.

See `h3_capture24/capture.json` for the full source/step/token evidence, `runtime_token_trace.json` for runtime observations, and `proof.json` for the deliberate capture termination and unchanged binary hashes. The guard again recorded pre/post 16.39 MiB and zero drift in all 10 protected repositories.

**This capture establishes the real input and its sparse-plan eligibility. It does not establish sparse numerical quality or speed.** Those conclusions require the separate strict consumer, five guards and real-QKV replay. The completed video in `h3_complete05` used dense attention throughout; it remains a distinct full-generation smoke and is not a sparse-generated video.
