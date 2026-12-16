#pragma once

#include <ATen/Tensor.h>
#include <c10/util/Optional.h>
#include <tuple>

void count_inf_nan
(
    at::Tensor x,
    at::Tensor y
);

void count_inf_nan_rows
(
    at::Tensor x,
    at::Tensor inf_nan,
    c10::optional<at::Tensor> row_finite,
    c10::optional<at::Tensor> bad_rows,
    bool zero_bad_inplace
);

void syrk_packed_add
(
    at::Tensor packed_H,
    at::Tensor x,
    at::Tensor gram_scratch
);