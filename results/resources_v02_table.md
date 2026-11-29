Final D128 production resources; register cells are **VGPR / SGPR**.

| Kernel | Threads/WG | gfx1030 | gfx1031 | gfx1032 | LDS bytes/WG | Compiler estimate, waves/SIMD |
|---|---:|---:|---:|---:|---:|---:|
| Fwd D128 FP16, mask=1, causal=0, LSE=0 | 256 | 237/54 | 237/54 | 237/54 | 65536 | 4 |
| Fwd D128 FP16, mask=1, causal=0, LSE=1 | 256 | 238/57 | 238/57 | 238/57 | 65536 | 4 |
| Fwd D128 FP16, mask=0, causal=0, LSE=0 | 256 | 217/41 | 217/41 | 217/41 | 65536 | 4 |
| Fwd D128 FP16, mask=0, causal=0, LSE=1 | 256 | 218/44 | 218/44 | 218/44 | 65536 | 4 |
| Fwd D128 FP16, mask=0, causal=1, LSE=0 | 256 | 229/41 | 229/41 | 229/41 | 65536 | 4 |
| Fwd D128 FP16, mask=0, causal=1, LSE=1 | 256 | 230/44 | 230/44 | 230/44 | 65536 | 4 |
| DKDV v3 D128, causal=1 | 128 | 246/74 | 246/74 | 246/74 | 26112 | 4 |
| DQ v3 D128 prefetch, causal=1 | 128 | 246/76 | 246/76 | 246/76 | 26112 | 4 |
| DKDV v3 D128, causal=0 | 128 | 240/71 | 240/71 | 240/71 | 26112 | 4 |
| DQ v3 D128 prefetch, causal=0 | 128 | 246/76 | 246/76 | 246/76 | 26112 | 4 |
| Sparse Sage v3 D128 SGPR LUT | 256 | 209/68 | 209/68 | 209/68 | 32768 | 4 |

All listed kernel instances have 0 VGPR spills, 0 SGPR spills, and 0 scratch bytes/lane. The complete build has 2,181 compiler kernel resource records and zero compiler warnings, spills, or nonzero scratch records. Three-architecture ELF metadata was checked directly for the selected translation units and matched the compiler logs; the ELF payloads occur byte-for-byte in the final shared library.

The waves/SIMD column is a static compiler estimate, **not measured GPU residency or achieved occupancy**. BN32 joint DKDV is an explicit comparison variant, not the D128 production default. Compiled causal+mask forward variants are excluded from the public table because the public API rejects that combination. Sparse preparation kernels and all comparison variants remain in the JSON audit.

HIP library SHA-256: 0538f6e0b216bcd2b82a0c984a62e90925c277aa0c398655cdf3f5323c90d158
