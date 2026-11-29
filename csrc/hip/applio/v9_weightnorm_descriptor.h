// SPDX-License-Identifier: MIT
// Copyright (c) 2026 unixyo
// Plain host/device ABI for v9 WeightNorm descriptor batches.
#pragma once
#include <cstdint>
struct ApplioV9WnDesc {
    uint64_t v, g, w, wh, norms, gw, gv, gg;
    int32_t rows, cols, first_block, blocks, kind, reserved;
};
struct ApplioV9WnBatch {
    ApplioV9WnDesc desc[32];
    int32_t count, blocks;
};
