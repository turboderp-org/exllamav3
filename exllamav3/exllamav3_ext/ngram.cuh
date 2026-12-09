#pragma once

#include <ATen/Tensor.h>
#include <string>

int64_t ngram_hash_cpu
(
    const at::Tensor& ids,
    int64_t seq_len,
    const at::Tensor& multipliers,
    const at::Tensor& offsets,
    const at::Tensor& sizes,
    int64_t heads_per_ngram,
    int64_t eos_token,
    at::Tensor uids,
    at::Tensor inverse,
    at::Tensor heads
);

void ngram_gather_cpu
(
    int64_t fd,
    int64_t base_offset,
    int64_t row_bytes,
    const at::Tensor& uids,
    int64_t uid_base,
    at::Tensor out
);

int64_t ngram_gather_start_cpu
(
    int64_t fd,
    int64_t base_offset,
    int64_t row_bytes,
    const at::Tensor& uids,
    int64_t uid_base,
    int64_t num_rows,
    at::Tensor out
);

void ngram_gather_wait_cpu
(
    int64_t handle
);

void ngram_dequant
(
    const at::Tensor& packed,
    int64_t K,
    const c10::optional<at::Tensor>& heads,
    const c10::optional<at::Tensor>& aux,
    at::Tensor out,
    bool rotate
);

void ngram_set_explicit_ram_budget(bool active);
bool ngram_gather_dontneed_for_rows(int64_t U);
bool ngram_eval_dontneed(int64_t U, const std::string& mode_str, int64_t mem_avail_mb, int64_t min_free_mb, bool explicit_mcr);
