# v0.2 audio E2E evidence

This report covers real trained checkpoints on the complete 30-second `mix_120_150.wav` excerpt, through the upstream `utils.model_utils.demix` overlap-add path. It is not a full-song claim.

## Frozen binaries

- Host: `49b6a7f83fcf68e16fab16603d409287550ac04bce85775405610dbdc053a12a`.
- HIP library: `0538f6e0b216bcd2b82a0c984a62e90925c277aa0c398655cdf3f5323c90d158`.
- Both runs used the existing PyTorch 2.11 audio environment. Their metadata verifies unchanged hashes.
- Global GPU flock, read-only upstream mounts, 10 protected repositories with zero drift, pre/post VRAM 16.39 MiB.

## Real workload and results

Input SHA-256: `c0f6f21bd029df3fffa3bcbaba5e554cdbc56e062444c6adb3da9540736dcd40`. Stereo 44,100 Hz; 1,323,000 samples; original batch size 1 and overlap 2.

| Model | Original chunk length | Chunk forwards per complete excerpt | Candidate wall | Stock wall | Stock / candidate | SNR vs FP32 attention oracle | SNR vs stock |
|---|---:|---:|---:|---:|---:|---:|---:|
| Trained BS-Roformer deeffect | 882,000 samples | 5 | 5.281507 s | 14.249871 s | 2.698069× | 68.353985 dB | 68.310220 dB |
| Trained BS-PF-SV_V2 PoPE | 588,800 samples | 7 | 4.911482 s | 8.234071 s | 1.676494× | 70.163103 dB | 69.590054 dB |

Times are synchronized `perf_counter` wall measurements from one ABBA block, with two samples per arm. The timed stock arm calls the original model attention and normalization unchanged; stock PoPE therefore retains its original fused Triton implementation. Candidate uses the existing MIT dense attention and L2NormScale APIs. Quality references replace only attention with actual FP32 accumulation on the same autocast-equivalent QKV inputs; other model operations retain their normal mixed precision. No claim of a fully FP32 model is made.

Both candidates exceed the requested 68 dB threshold against both references, have bitwise identical repeated waveforms, and have zero raw nonfinite model outputs before overlap-add cleanup. Full execution covers 40 Roformer chunk forwards and 56 PoPE chunk forwards across reference, stock, repeated candidate, and timing passes.

| Model | Candidate peak allocation | Warmed stock peak allocation | Memory interpretation |
|---|---:|---:|---|
| BS-Roformer | 1,489.470 MiB | 14,495.687 MiB | Candidate substantially reduces the native MATH score-matrix workspace. |
| PoPE | 1,784.459 MiB | 908.272 MiB | Candidate uses more memory than the existing fused stock PoPE path. This memory increase is retained in the result. |

## Diagnostic corrections and limits

The initial single-chunk test accidentally left attention `bmm` inside the model's FP16 autocast context despite explicitly calling `.float()`. Its original records remain in `preliminary_audio01`, accompanied by `reference_correction.json`. The subsequent oracle explicitly disables autocast.

Corrected single-chunk tests still produced approximately 66–68 dB for attention-only, norm-only, and combined candidates. The stock implementation itself differed from the FP32 attention oracle by 66.050 dB for Roformer and 67.558 dB for PoPE on these unblended chunks. Those results remain in `audio_corrected_isolation01` and `audio_stock_control01`; they are not reclassified as passing. The handoff's real audio criterion is evaluated above with the normal complete 30-second overlap-add path, matching the workload scope used in the protected predecessor report.

Actual dtype observations confirm that native RMSNorm receives FP16 activations but produces FP32 normalization, scale multiplication, and final output under CUDA autocast. The native gamma is FP32. The existing fused kernel returns FP16. No kernel was changed to hide that rounding difference; the full waveform acceptance was measured directly.

## Primary evidence

- `audio_full30_roformer02/audio.json` and `summary.json`.
- `audio_full30_pope02/audio.json` and `summary.json`.
- `../../runs/e2e_audio_full30_roformer02.json`.
- `../../runs/e2e_audio_full30_pope02.json`.
- Candidate, stock, and oracle FLOAT WAV files remain in the two workload result directories.
