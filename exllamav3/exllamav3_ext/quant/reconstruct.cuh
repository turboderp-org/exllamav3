#pragma once

#include <ATen/Tensor.h>

void reconstruct
(
    at::Tensor unpacked,
    at::Tensor packed,
    float K,
    bool mcg,
    bool mul1
);

void reconstruct_slice
(
    at::Tensor unpacked,
    at::Tensor packed,
    float K,
    bool mcg,
    bool mul1,
    int64_t n_offset
);

void reconstruct_had_slice
(
    at::Tensor unpacked,
    at::Tensor packed,
    at::Tensor suh,
    at::Tensor svh,
    float K,
    bool mcg,
    bool mul1,
    int64_t n_offset
);

#if defined(USE_ROCM)
void reconstruct_had_slice_t
(
    at::Tensor unpacked,
    at::Tensor packed,
    at::Tensor suh,
    at::Tensor svh,
    float K,
    bool mcg,
    bool mul1,
    int64_t n_offset
);
#endif

void reconstruct_had_batch
(
    at::Tensor unpacked,
    at::Tensor packed_ptrs,
    at::Tensor suh_ptrs,
    at::Tensor svh_ptrs,
    float K,
    bool mcg,
    bool mul1
);

void reconstruct_batch
(
    at::Tensor unpacked,
    at::Tensor packed_ptrs,
    float K,
    bool mcg,
    bool mul1
);

// Reconstruct rotated-basis weights directly into transposed [N_slice, K] int8 for INT8 GEMM.
// Returns the global dequantization scale S_w (W ≈ W_q * S_w).
float reconstruct_int8_slice
(
    at::Tensor unpacked,
    at::Tensor packed,
    float K,
    bool mcg,
    bool mul1,
    int64_t n_offset
);
