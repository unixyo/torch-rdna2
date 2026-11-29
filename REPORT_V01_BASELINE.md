# `torch-rdna2` v0.1.0 Working Baseline Report (Measured on RX 6900 XT `gfx1030`)

> **Repo / Branch:** `torch-rdna2` (`perf/gpt6pro-torch-rdna2-v01`)
> **Hardware:** AMD Radeon RX 6900 XT (`gfx1030`, verified `80` physical CUs via `dlopen` HSA, `flagship_80cu`, 16 GiB GDDR6) + Ryzen 7 7800X3D + 64 GiB DDR5, Linux Ubuntu.
> **Raw Evidence:** `results/build_manifest.json`, `results/v01_baseline_bench.json`.

---

## 1. Build, ELF & Dual-PyTorch ABI Verification

- **Fat Kernel DSO (`python/torch_rdna2/_lib/librdna2_kernels.so`):**
  - 11 HIP TUs compiled with `hipcc -O3 --offload-arch=gfx1030 --offload-arch=gfx1031 --offload-arch=gfx1032 -Wall -Wextra -Rpass-analysis=kernel-resource-usage`.
  - **`2,037` code objects**, **`0` VGPR spills, `0` SGPR spills, `0` scratch bytes, `0` warnings**.
  - `readelf -d`: `['libamdhip64.so.7', 'libstdc++.so.6', 'libm.so.6', 'libgcc_s.so.1', 'libc.so.6']` (zero `libtorch*`, zero hard `libhsa-runtime64.so.1`).
- **Host `g++` Stable ABI Extension (`python/torch_rdna2/_C.abi3.so`):**
  - Compiled with host `g++ -DPy_LIMITED_API=0x030a0000 -DTORCH_TARGET_VERSION=0x020a000000000000ULL -DUSE_ROCM` (zero `hipcc`, zero `rocthrust-dev`, zero hardcoded venv `RUNPATH`).
  - `readelf -d`: `['librdna2_kernels.so', 'libstdc++.so.6', 'libgcc_s.so.1', 'libc.so.6']`.
- **Dual-Venv Verification (Same Identical `.so` Pair, Zero Recompile):**
  - `PyTorch 2.11.0+rocm10.0.0` (`HIP 7.15.26333`): **`15/15` tests PASS** (`1.31s`), `doctor` verifies `phys_CU=80, flagship_80cu`.
  - `PyTorch 2.12.0+rocm10.2.0a20261011` (`HIP 7.17.26405`): **`15/15` tests PASS** (`1.39s`), `doctor` verifies `phys_CU=80, flagship_80cu`.

### Important PyTorch 2.11/2.12 Dispatcher Finding Resolved in v0.1.0
Empirical tracing proved that on ROCm CUDA tensors, `F.scaled_dot_product_attention` does **not** invoke a Python `CUDA` override on `aten::_fused_sdp_choice` alone. Registering `aten::scaled_dot_product_attention` on `CompositeImplicitAutograd` to dispatch eligible calls directly into `aten::_scaled_dot_product_fused_attention_overrideable` (with `CUDA` impls for `_overrideable` + `_overrideable_backward`) cleanly connects PyTorch's native C++ autograd graph while respecting `with sdpa_kernel(SDPBackend.MATH):` (`0` hits) and restoring cleanly on `torch_rdna2.disable()`.

---

## 2. Paired ABBA Baseline Benchmarks (`results/v01_baseline_bench.json`, PyTorch 2.12+rocm10.2)

### 2.1 Attention Forward Head-to-Head (FP16)

| Case | `torch-rdna2` v0.1.0 | ΔVRAM | `2kiss` batched ref | Ratio (`2kiss/ours`) | PyTorch `MATH` | Speedup vs `MATH` |
|---|---:|---:|---:|---:|---:|---:|
| `D128_4096_NC` (`2×16×4096×128`) | `13.508 ms` (`20.35 TF/s`) | `32.0 MiB` | `10.228 ms` (`26.87 TF/s`) | `0.757×` | `56.204 ms` | **`4.18×`** |
| `D128_Qwen_BSHD` (`1×24×2400×4964`) | `7.325 ms` (`19.99 TF/s`) | **`14.1 MiB`** | `5.761 ms` (`25.41 TF/s`) | `0.787×` | `50.127 ms` | **`7.15×`** |
| `D128_4096_Causal` | `7.309 ms` (`18.80 TF/s`) | `32.0 MiB` | `5.733 ms` (`23.97 TF/s`) | `0.784×` | `67.432 ms` | **`9.53×`** |
| `D128_4096_GQA4_Causal` (`32q/8kv`) | `14.316 ms` (`19.20 TF/s`) | `64.0 MiB` | `11.063 ms` (`24.85 TF/s`) | `0.773×` | `134.470 ms` | **`9.52×`** |
| `D128_Anima_1024_Self_BSHD` | `13.479 ms` (`20.39 TF/s`) | `32.0 MiB` | `10.277 ms` (`26.75 TF/s`) | `0.762×` | `62.987 ms` | **`4.67×`** |
| `D128_Anima_1024_Cross` | `0.867 ms` (`19.82 TF/s`) | `32.0 MiB` | `0.693 ms` (`24.77 TF/s`) | `0.800×` | `5.605 ms` | **`6.87×`** |
| **`D64_Idol_12294_NC`** | **`21.649 ms` (`21.45 TF/s`)** | **`18.0 MiB`** | `21.968 ms` (`21.14 TF/s`) | **`1.015×` (#1)** | OOM | — |
| **`D64_Roformer_SingleTile_9208`** | **`0.660 ms` (`13.74 TF/s`)** | `70.0 MiB` | `1.017 ms` (`8.91 TF/s`) | **`1.542×` (#1)** | `10.144 ms` | **`15.50×`** |
| **`PoPE_496×1×1151_128qk_64v`** | **`13.237 ms`** | **`70.0 MiB`** | — | — | — | — |

### 2.2 Official `F.scaled_dot_product_attention` Fwd+Bwd (`SDPBackend.OVERRIDEABLE`)

| Case | `torch-rdna2` v0.1.0 | Peak VRAM | PyTorch `MATH` | Peak VRAM | Speedup | VRAM Saved |
|---|---:|---:|---:|---:|---:|---:|
| `FA2_FB_D64_4096_Causal` | **`18.64 ms`** | **`241.0 MiB`** | `116.07 ms` | `8,480.0 MiB` | **`6.23×`** | **`−8,239 MiB`** |
| `FA2_FB_D128_4096_Causal` | **`36.27 ms`** | **`417.0 MiB`** | `131.22 ms` | `8,704.0 MiB` | **`3.62×`** | **`−8,287 MiB`** |
| `12L Transformer + LoRA (S=2048)` | **`74.67 ms`** | **`912.6 MiB`** | `309.53 ms` | `4,699.2 MiB` | **`4.15×`** | **`−3,787 MiB`** |

### 2.3 MiniMax H3 INT8 Linear (New Unlimited-K BF16 `ConvRot256` + `0-ULP` INT8 GEMM)

| Layer (BF16 Input/Output) | `torch-rdna2` E2E | PyTorch BF16 `F.linear` | Speedup | Pure INT8 GEMM |
|---|---:|---:|---:|---:|
| `H3 to_out [4800, 5376, 7168]` | **`5.548 ms`** | `60.231 ms` | **`10.86×`** | `5.434 ms` (`68.08 TOPS`) |
| `H3 mlp.fc2 [4800, 14336, 5376]` (`K=14336`) | **`11.499 ms`** | `110.261 ms` | **`9.59×`** | `10.813 ms` (`68.42 TOPS`) |

---

## 3. Honest Remaining Headroom (Targeted for v0.2.0 Extreme Tuning)

1. **`sdpa_flash_v2.hip` `D=128` Exact Flash Fwd (`20.35 → 27+ TF/s`):** Currently `109 VGPRs / 32 KiB LDS / 8 waves/SIMD` leaves `~147` unused VGPRs and trails `2kiss` (`26.87 TF/s`) by `~24%`. Register-pipelined `K`/`V` double-buffering, unrolled `d`-loop / `R=8` micro-tiling, and `attn_mask` support are the #1 v0.2.0 target.
2. **`sdpa_flash_bwd.hip` `D=128 dkdv` (`11.8 → 16–18 TF/s`):** Upgrading 256-thr `dkdv` (`1 WG/CU`) to a 128-thr WG (`3 WGs/CU = 6 waves/SIMD`) plus direct strided BSHD & native GQA reduction avoids contiguous copies during training.
3. **Tier-2 Video DiT `block_sparse_sage_v3` (`S >= 12K`):** SGPR-LUT fork of `Sage v3` (`209 VGPRs, 0 spills`) with the 5 mandatory safety guards for H3 124f (`S=16100`) & Wan 2.2 (`S=24000`).
4. **Full Real-Model E2E Verification:** Real 30-step `Anima 1024²`, `MiniMax H3` DiT/VDN/ViT3D, `Qwen 960×640`, and `BS-Roformer/PoPE` E2E validation + `2kiss` Backward head-to-head.
