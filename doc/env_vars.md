# Environment variables

Runtime and build-time toggles recognized by ExLlamaV3. All of these have sensible defaults;
they exist mainly for A/B testing, debugging and working around platform quirks.

Boolean-ish variables treat `0` as off and any other value as on unless noted. C++-side
variables are read once (on first use) and cached; Python-side variables are read at import
time. Either way, set them before loading a model.

A few defaults differ between the CUDA and ROCm builds. They are collected in
`exllamav3/util/backend.py` (the C++ side holds the same values where it reads a variable itself):

| Variable | CUDA | ROCm | Why |
|---|---|---|---|
| `EXL3_QKV_SLICE` | `1` | `0` | the RDNA multi-matrix GEMV has no sliced form |
| `EXL3_INT8_GEMV` | `2` | `0` | the RDNA fdot2 GEMVs are faster at these shapes |
| `EXL3_MOE_FUSED_ROWS` | `128` | `512` | the RDNA fused MoE kernel tiles the rows itself |
| `EXL3_MOE_BATCH_RECON` | `1` | `0` | same |
| `EXL3_MOE_MTILE` | `1` | `0` | same (no 32 / 64-row instances of the RDNA kernel) |

## Attention

### `EXL3_GRAPHS` (default: `1` on CUDA, `0` on ROCm)

Whether the decode paths capture their kernel sequences into device graphs and replay them. With
`0` every graphed site (attention, MLA, GDN, the MLP and block-sparse decode kernels) runs the same
C++ launch sequence eagerly on each call, kernels and order unchanged, so the switch changes only
host submission. On CUDA replay is a few percent faster at decode. On ROCm the HIP runtime launches a
graph node no faster than a plain kernel, the measured difference is within noise, and every
instantiated graph exec reserves a 2 MB device-side kernel-argument pool that grows with each
parameter update until the exec is destroyed (an open HIP runtime issue); a speculative-decoding
server holds hundreds of execs, so disabling graphs there also frees over a gigabyte of VRAM.
Set `EXL3_GRAPHS=1` on ROCm to test the graph path.

### `EXL3_BC_ATTN` (default: `1`)

Graph-captured C++ decode attention. For decode steps (bsz ≤ 8, q_len ≤ 16) the whole attention
block -- q/k/v projections, fused head norm + RoPE, cache append, flash-decoding attention and
o_proj -- runs as a single C++ call, captured as one CUDA graph per (bsz, q_len) shape and
replayed with only the input/output/position/block-table pointers patched. Removes effectively
all Python host time from the attention block; the largest gains are on host-bound setups
(small or hybrid models, fast GPUs, contended CPUs). The same flag covers the equivalent path
for MLA layers (BC_MLAttention: q projections, latent projection and staging, partial RoPE,
W_UK absorption, cache append, absorbed flash-decoding, W_UV unfold and o_proj as one graph).

Module or cache configurations the path does not support (TP, headwise gates, LayerNorm or
span-heads head norms, non-EXL3 projections, compander-enabled quant cache, ...) fall back to
the regular dispatch path by design. Unexpected errors while building the path are raised, not
swallowed. Set to `0` to disable the path entirely.

### `EXL3_BC_ATTN_TRACE` (default: `0`)

Print one line per attention module/cache-layer pair when the graph-captured decode path is
built or declined (module key, device). Activation check for A/B tests: a benchmark comparing
`EXL3_BC_ATTN` settings is only meaningful if the enabled run actually built the path.

### `EXL3_BC_DSA` (default: `1`)

DeepSeek-V4 counterpart of `EXL3_BC_ATTN`: for decode steps (bsz 1, q_len ≤ 16) the whole DSA
attention step runs as one graph-captured C++ call: the batched x-side projection fan, fused
head-norm RoPE, both compressor updates (compressed/indexer entry pools and rings), the
lightning-indexer scoring and capture-safe top-k selection (long-context regime), the
flash-decoding sparse attention with fused output de-rotation, the grouped o_proj and the
sliding-window ring append. One graph per (cache layer, job slot, q_len, dense/top-k regime);
position flows through shared device scalars (one 8-byte host write per step per job) plus a
handful of patched scalar node parameters (live pool width, causal bounds), so replays never
rebuild anything. Steps that need a host-side window ring shift or rebase (page-granular, rare)
decline to the eager path for that step, as do ineligible layer configurations (non-EXL3
projections, ...) permanently. Set to `0` to force the eager path everywhere.

### `EXL3_BC_MLA` (default: `1`)

MLA counterpart of `EXL3_BC_ATTN`: decode steps (q_len ≤ 16) of an MLA layer run as one
graph-captured C++ block (projections, absorb, latent attention, unfold, o_proj). Set to `0` to
force the eager dispatch path, for A/B testing.

### `EXL3_MOE_SHARED_COOP` (default: `1`)

MoE layers with a shared expert run it, at decode batch sizes, as a one-expert launch of the fused
expert kernels (at the shared expert's own bit width) instead of the three separate GEMV launches
of its own graph; the routed launch merges the result as before. Applies to EXL3-quantized gated
shared experts with 128-aligned widths and no post-norm. Under tensor parallelism such a shared
expert is placed whole on one rank (its contribution enters the all-reduce from that rank only)
rather than split across ranks. Set to `0` to keep the separate graph and the tensor split.

### `EXL3_MOE_SHARED_STREAM` (default: unset / auto)

Whether MoE decode runs the shared expert on a dedicated non-blocking auxiliary stream so it
overlaps routing and routed MoE execution before joining `main_stream` prior to the routed
merge. When unset (auto), the aux stream is used for pure-GPU MoE on both CUDA and ROCm, and
disabled for ROCm CPU-split decode where cross-stream `hipEvent` synchronization stalls behind
`hipStreamWaitValue64` (issue #706). Set to `0` to force single-stream execution everywhere, or `1`
to force the aux stream everywhere (including ROCm CPU-split decode).

### `EXL3_HC_FOLD` (default: `1`)

Launch-count folds for the mHC hyper-connection sites (DeepSeek V4, GLM 5.3) at decode row counts
(up to 8 rows on CUDA, 32 on ROCm): a site's residual update (`hc_apply`) is deferred and run inside
the next site's mix kernel, and the RMSNorm that follows a mix runs inside the mix's finalize
kernel, two launches fewer per site. The folded kernels repeat the unfused kernels' arithmetic in
the same order, so the outputs are bit-identical either way (`tests/test_hc_fold.py`). The row cap
is higher on ROCm, where the per-launch cost is a larger part of these small kernels. Set to `0` to
run the unfused launches.

### `EXL3_GR_MIX_TILED` (default: `1`)

Prefill-sized mixes of the Qwen3.8-style gated residual (`GatedResidual`, the low-rank
hyper-connection) run a tiled CUDA kernel whose GEMMs use exact int8 tensor-core accumulation with
a fixed fp32 combination, so the result is bit-identical on every GPU architecture and
tensor-parallel ranks compute identical streams (a prerequisite for replicating decisions such as
MoE routing across ranks instead of broadcasting them). Precision matches the fp16 path and it is
faster than the cuBLAS path it replaces. Set to `0` to fall back to the cuBLAS GEMM path
(device-dependent kernel choice, not rank-consistent). Decode-sized mixes use the fused `gr_mix`
kernel either way. Both kernels read the one resident fp16 table set; the tiled path derives its
int8 operands from it per call (a deterministic per-row split, so the same bytes every call),
and the decode kernel takes the norm weight on the stream side, written by the preceding site's
residual update. The same int8 scheme covers the MoE router projection for batched rows
(`routing_gemm.cu`), which has no switch.

On ROCm both kernels run on RDNA's int8 WMMA instructions (`rocm/det_gemm_rocm.cuh`). The
per-chunk integer sums are exact and the fp32 combination keeps the same fixed order, so ranks
agree across RDNA generations as well.

### `EXL3_GR_MIX_FAST` (default: `1`)

Single-GPU fast paths of the gated residual. Outside tensor-parallel mode, prefill-sized mixes run
fp16 tensor-core Triton kernels in place of the int8 tiled kernel above, and a site's residual
update is deferred and folded into the next site's mix. On CUDA the same deferral applies to
decode steps of one or two rows, where the update runs inside the next site's `gr_mix` launch.
Set to `0` to run every prefill mix through the deterministic tiled kernel and to apply each
residual update in its own launch. Tensor-parallel ranks take the deterministic path whatever the
setting.

### `EXL3_GR_CUDA` (default: `1`)

Native `sm_80+` CUDA tensor-core path for non-TP `GatedResidual` mixes in the `R = 9..256` range
(`hc_mix.cu`: `gr_mix_norm_apply`, `gr_mix_silu_post`, `gr_mix_gate_upx`), reading `upx_h` directly
without the per-call transpose used by `gr_mix_triton`. Set to `0` to fall back to the Triton path
for A/B testing.

### `EXL3_BC_GDN` (default: `1`)

Gated-delta-net (Qwen3-Next/3.5, KDA in GLM-5.3/Kimi Linear) counterpart of `EXL3_BC_ATTN`:
the decode step of a linear-attention layer runs as one graph-captured C++ call. Set to `0` to
force the torch path, for A/B testing.

### `EXL3_GDN_SUB_CHUNK` (default: `2048`)

Prefill of a gated-delta-net / KDA layer runs the fla chunked scan over consecutive sub-ranges
of this many tokens, carrying the fp32 recurrent state between them. The projections and the
convolution still run at the full chunk size; only the scan's temporaries (about 112 KB per
token at 48 value heads of 128) shrink from the chunk to the sub-range, e.g. 1.5 GB to 0.7 GB
per layer at a 16k chunk. The result is bit-identical to a single pass, and 2048 is also the
fastest setting measured (1024 costs about 40% more on the scan). Set to `0` to run the whole
chunk in one pass.

### `EXL3_GDN_PROJ_FP32` (default: `0`)

Prefill of a gated-delta-net / KDA layer takes its q/k/v projection out of the GEMM in fp16
instead of fp32; the values are converted to bf16 for the recurrence either way, and the
projections stay below |100| on natural text. Set to `1` for the fp32 projection (about
0.5-2.5e-3 relative difference in the layer's output, 1.5 GB less transient per 16k rows on
GLM-5.3).

### `EXL3_GDN_GATE_FP32` (default: `1`)

KDA's forget-gate and beta projections (the inputs to the per-channel decay) stay fp32. Set to
`0` for fp16: 256 MiB less per 16k rows on GLM-5.3, about 1e-3 relative difference in the
layer's output.

### `EXL3_GDN_CONV_TOKEN_MAJOR` (default: `1`)

The prefill short convolution reads the projection output in place (token-major, any float
dtype) instead of a transposed bf16 copy of it. Same kernel arithmetic; a bf16 projection is
bit-identical to the copy, an fp16 one skips its bf16 rounding. Set to `0` for the copy.

### `EXL3_ROCM_FLA_TUNE` (default: `1`, ROCm only)

ROCm-only A/B switch for the compact Triton autotune candidate lists of the four vendored
GDN chunked-prefill kernels (`exllamav3/vendor/fla/`: `chunk_fwd_kernel_o`,
`chunk_gated_delta_rule_fwd_kernel_h_blockdim64`, `chunk_gated_delta_rule_fwd_kkt_solve_kernel`,
`recompute_w_u_fwd_kernel`). On (default) AMD devices bench compact ROCm lists (24 configs
total vs 45 upstream: `num_stages = 1` for `chunk_o` / `chunk_delta_h` / `recompute_w_u`,
`num_stages = 1..2` for `kkt_solve`, default or `waves_per_eu = 2`, and RDNA4-tuned tiles).
Set to `0` to restore the unmodified upstream CUDA candidate lists as the A/B baseline. The
in-memory winner tables of the two arms are kept apart; Triton's on-disk autotune cache is
not keyed on the switch, so benchmark one arm per process or give each arm its own
`TRITON_CACHE_DIR`. No effect on NVIDIA.

### `EXL3_PLE_SUB_CHUNK` (default: `256` ROCm / `512` CUDA with the short conv, `1024` without)

Prefill of the PLE (n-gram) layer runs its fused stream pass in row slabs of this many tokens,
carrying the short-conv state between slabs and adding each slab's result into the stream in
place. The pass holds several full-width fp32 working tensors of the stream stack so the slab
bounds that. Strided reads in the short conv are slow on RDNA3 at 1024 rows (`256` is fastest
on ROCm, `512` on CUDA), while conv-less layers keep `1024`. Set to `0` to run the chunk whole.

### `EXL3_PLE_FAST` (default: `1`)

Single-token decode fast path of the PLE (n-gram) layer, for one sequence on layers that carry
recurrent state. The stream update (norms, gate, short-convolution tap and state shift) runs as
one fused kernel per stream, and when the n-gram table streams from disk the rows of the next
step are gathered ahead of time on the C++ gather pool. Layers the fused kernel does not cover
(head or value norms, branch scales, quantized or biased key/value projections) keep the general
path. Set to `0` to run decode through the general path with no decode prefetch.

### `EXL3_BC_DSA_DEBUG` (default: `0`)

Raise errors encountered while building the graphed DSA path instead of silently declining to
the eager path. Diagnostic for why a configuration falls back.

### `EXL3_DSV4_NO_XFAN` (default: `0`)

Set to disable the eager DSA path's projection fans. With the fans, the x-side projections that
share the block input (q_a, wkv, and the compressor/indexer kv/gate pairs) run as a single
per-matrix-N batched MGEMM, and q_b pairs with the indexer query projection over q_res the same
way in the top-k regime: six to eight GEMV launches collapse into two. A/B switch for the
eager path only; the graphed path (`EXL3_BC_DSA`) builds its own fan and is not affected.
Layers whose projections mix quantization formats or bitrates decline the fan by themselves.

### `EXL3_DSA_MQA_MLA` (default: `1`)

ROCm: enable the zero-spill MQA-specialized DSA attention kernels (`dsa_mqa.py`) for absorbed
MLA layers (`Q_SPLIT=1`, `OUT_LATENT=1`, e.g. HyV4Flash and GLM-5.2) in both prefill
(`dsa_triton.py`) and graphed decode (`bc_mla.py`), including non-power-of-two head counts via
tail masking. Set to `0` to keep MLA layers on the generic `_dsa_attn_kernel` and
`_dsa_attn_split_kernel` (non-MLA DSA layers are unaffected).

### `EXL3_QC_STAGING` (default: `1`)

How quantized K/V caches feed the attention kernels (replaces the former `EXL3_QC_ATTN`). Only
affects quantized caches.

- `0` - no staging: packed cache tensors feed the prefill and decode kernels directly, with
  dequantization fused into the kernel loads. Lowest memory: no staging scratch is ever
  allocated, and nothing extra is reserved during autosplit loading. Prefill pays for the
  in-kernel expansion (roughly 5–25% on the attention kernel depending on bitrate and GPU),
  which every kv tile repeats once per query block and sibling query head.
- `1` - prefill staging (default): prefill chunks of 256+ tokens dequantize the referenced
  cache window once into a shared fp16 scratch and run the fp16 kernel over it, putting
  quantized-cache prefill within ~1–3% of fp16. Decode stays on the direct path. The scratch is
  a per-call transient of one fixed size, `EXL3_QC_STAGING_PAGES` pages per sequence (default
  256 = 64k tokens; QSA layers use their bounded dense window instead), and a window wider than
  that is staged one block-table slice at a time into the same buffer, so the allocator sees the
  same request on every prefill chunk rather than a size that grows with the context. The
  autosplit measuring pass budgets it, so the space is accounted for at load time; loads with an
  explicit split map it at the first long prefill.
- `2` - full staging: legacy dequantize-then-attend path; whole cache layers are expanded into
  full-size fp16 temporaries before attention. Debug/A-B mode (same effect as the former
  `EXL3_QC_ATTN=0`); only affects decode if `EXL3_BC_ATTN` is also disabled, since the graphed
  decode path reads the packed cache directly.

### `EXL3_QC_STAGING_PAGES` (default: `256`)

The `EXL3_QC_STAGING=1` staging window, in pages of the quantized cache, per sequence. The fp16
scratch (k and v) is a fixed allocation of this many pages — `2 * pages * page_size *
num_kv_heads * head_dim` fp16 elements — and a window wider than that is staged one block-table
slice at a time into the same buffer, merging the per-slice softmax state in a shared fp32
accumulator. `0` is invalid: the window clamps to one page.

### `EXL3_QC_PF_TWO_PASS_MIN_Q` (default: `256`, `9` on Turing)

Query-length threshold for the prefill staging pass at `EXL3_QC_STAGING=1`. Chunks shorter than
this keep the direct path, which reads less global memory (relevant for short trailing chunks
over long contexts at low cache bitrates). Where the staged window feeds SDPA (`EXL3_SDPA_PREFILL`
below) every prefill chunk stages. Tuning/testing knob.

### `EXL3_QSA_UNION` (default: `1`)

Union-grouped sparse prefill for QSA layers. Consecutive query rows are processed in groups: the
blocks any row of a group selected are loaded from the K/V cache once and masked per
(query, block), which gives the same result as attending row by row. Applies to single-sequence
prefill chunks of 256 rows or more whose compression ratio and head dimension are powers of two
in the supported range. Quantized caches dequantize to FP16 once per chunk and run the FP16 union
kernel (see `EXL3_QSA_DEQUANT_TOKENS`). Set to `0` to disable.

### `EXL3_QSA_DEQUANT_TOKENS` (default: `131072`)

Transient VRAM budget, in tokens, of the FP16 K/V that a quantized QSA cache's union sparse
prefill dequantizes once instead of dequantizing each selected block every time a row group loads
it (also bounds transient staging for `sysmem=True` FP16 QSA caches). Sequences fitting within the
budget dequantize every page of their window once; longer or `sysmem=True` sequences stage only the
unique selected blocks across disjoint budget-sized KV slices so each block is read and dequantized
once. At the default `131072`, peak transient staging VRAM is up to ~256 MiB per device on
Qwen3.8 / Qwen4 (2 KiB/token). Lower to tighten VRAM headroom, or set to `0` to fall back to online
per-group dequantization with no FP16 staging buffer.

### `EXL3_SPARSE_KV_SYSMEM` (default: `0`)

Offload the large K/V pools of eligible sparse attention layers — QSA layers (`k`/`v` or quantized
`qk`/`qv`/`sk`/`sv`, plus `raw_k`), fine-grained DSA CSA layers (`compress_rate <= 16`:
`pool_c`/`pool_q`/`pool_s` and `pool_r`), and sparse indexed MLA layers (`k`/`qk`+`sk`, `v`, plus
raw `k_idx` when `k_pool` is present) — to page-locked host RAM exposed via zero-copy device views
(`pinned_cuda_view`), leaving only the compact indexer planes (`pooled` / `pool_idx` / `k_pool`,
or `k_idx` when `k_pool` is absent) and coarse HCA pools in VRAM. Decode kernels (including the
graphed `BC_Attention`, `BC_DSV4Attention`, and `BC_MLAttention` paths) read the selected tokens
directly over PCIe; multi-query prefill chunks stage only the unique referenced entries or active
pages once into transient VRAM so GPU L2 bypass does not re-read them across query groups. Each
offloaded layer is backed by a `PinnedArena` that checks `MemAvailable` against
`EXL3_HOST_MEM_RESERVE_MB` before mapping and refuses cleanly rather than triggering an OS OOM.
Equivalent to `Cache(..., sysmem=True)` (an explicit `sysmem` or `sysmem_num_layers` argument on
`Cache`, or `-csl` / `--cache_sysmem_layers` via `model_init`, overrides this variable). Ignored on
dense / non-sparse cache layers.

### `EXL3_SPARSE_KV_SYSMEM_LAYERS` (default: unset)

Integer cap on how many eligible sparse layers (first N, skipping dense MLA/attention and DSA HCA
layers) to offload to pinned system RAM: `0` disables, `-1` offloads all eligible layers, and a
positive value `N` enables sysmem offload for up to `N` layers without needing
`EXL3_SPARSE_KV_SYSMEM=1`. When set, takes precedence over `EXL3_SPARSE_KV_SYSMEM`; overridden by
`Cache(..., sysmem=False)` or an explicit `sysmem_num_layers` / `--cache_sysmem_layers` (`-csl`)
argument.

### `EXL3_QSA_HOT_TOKENS` (default: auto)

Size (in tokens) of the per-layer VRAM hot block cache placed in front of sysmem-offloaded QSA K/V
layers for graph-captured decode (`BC_Attention`). Selected blocks stay resident in VRAM across
consecutive decode steps and speculative verify rows instead of being re-read over PCIe every step.
Defaults to auto-sizing (at least `16384` tokens, capped at `65536` and the cache size) to cover the
configured batch size and speculative draft length. Set to `0` to disable the VRAM hot cache and
read offloaded QSA K/V planes directly over PCIe.

### `EXL3_SDPA_PREFILL` (default: on for sm_75, off elsewhere)

Prefill chunks (more than 8 query rows, causal, no sliding window, softcap or sinks) attend over a
dense fp16 copy of their window instead of running the Triton paged prefill kernel: the staged
dequantization of a quantized cache, or the fp16 cache's own pages, viewed where they are
consecutive and gathered otherwise, then PyTorch's memory-efficient SDPA per KV group (its
cutlass kernel refuses `enable_gqa`). Triton emits no tensor-core instructions for sm_75, so the
Triton kernel runs on scalar FMA there and prefill time grows steeply with context; the SDPA
kernel keeps Turing's HMMA units busy. Decode and draft verification stay on the Triton kernels.
`1` forces the path on any CUDA device (it is exact, so this is a testing switch), `0` forces it
off on Turing.

### `EXL3_FA75` (default: on for sm_75, off elsewhere)

On the path above, head_dim 256 attention runs the `fa75` kernel (`exllamav3_ext/turing/fa75.cu`,
`mma.sync.m16n8k8`) instead of SDPA, whose cutlass kernel handles 256-wide heads at a fraction of
its 128-wide rate. Plain PTX for sm_75 and later; `1` forces it on any CUDA device.

### `EXL3_QC_PREFILL_NS` (default: `0` = measure)

Pipeline stage count for the direct quantized-cache prefill kernel. Unset/`0`, the best of
{1, 2} is measured once per (shape family, device) at first use; a nonzero value pins it,
skipping the measurement. Only relevant where the direct path still runs (`EXL3_QC_STAGING=0`,
or short chunks below the threshold above).

### `EXL3_TRITON_SMEM_LIMIT` (default: unset)

Caps the dynamic shared memory per block that the Triton attention kernels believe the device
grants. The kernels' tile configs are sized for Ampere-class budgets; each launch site lists a
ladder of smaller configs and takes the first whose compiled footprint fits the device (Turing:
64 KB). Setting a limit below the real one walks the ladders on any GPU, which is how the
stepped-down configs are exercised without the smaller hardware. Note the picks then reflect
this device's footprints, which differ from the target architecture's. Debugging only.

### `EXL3_TRITON_SMEM_DEBUG` (default: `0`)

Prints every ladder probe (kernel, config, measured footprint, fits or over) and every graph
kernel that declines to the eager path for lack of shared memory.

### `EXL3_MLA_PREFILL` (default: `mha`)

Prefill strategy for MLA layers: `mha` up-projects past latent tiles from the compressed cache
and attends in MHA form (~2.8× fewer FLOPs per query-past pair); `absorbed` restores the
single-kernel absorbed-form prefill for A/B testing.

### `EXL3_CUDA_PAGED_QUANT` (default: `1`; CUDA `sm_80+`)

Runtime-compiled (NVRTC, disk-cached via `util/rtc.py`) CUDA paged attention kernels over
quantized K/V caches (2–8 bits; supports causal/non-causal, sliding window, logit softcapping,
and static per-head sinks): `paged_attn_quant.cuh` for decode (`head_dim` 128 or 256,
`BC_Attention` and eager) and `paged_attn_tiles.cuh` (`head_dim` 128, 256, or 512 via 2-warp
DV-split; TMA on `sm_90+`, `cp.async.cg` on `sm_80–89`) for windowed prefill
(`EXL3_QC_STAGING=1`, contexts > 512 tokens). `1` uses the measured heuristic envelope (all
`sm_80+` decode except `HD=128` at `>= 128` rows where Triton's wide kernel wins; prefill at
`HD=256` and `HD=512` on `sm_80+`); `2` forces all supported shapes (testing); `0` restores
Triton.

### `EXL3_CUDA_PAGED_FP16_PREFILL` (default: `1`; CUDA `sm_80+`)

Uses `paged_attn_tiles.cuh` (`paged_attn_pack_fp16`) for FP16 paged prefill over contexts
> 512 tokens (`1`: `head_dim` 256 and 512, ~1.1–1.5× faster at 256 and ~1.7–2.0× faster at
512 over Triton across Ampere/Ada/Blackwell; `2`: `head_dim` 128, 256, and 512; `0`: Triton).

### `EXL3_ROCM_RDNA_DECODE` (default: `1`; ROCm `gfx11*` / `gfx12*`)

Runtime-compiled (hipRTC, disk-cached via `util/rtc.py`) RDNA3/4 Flash-Decoding split kernel
(`rtc_kernels/attn_decode_rdna.cuh`) for quantized K/V caches (2–8 bits, `head_dim` 128 or 256).
`0` restores Triton. Legacy alias `EXL3_ROCM_RDNA4_DECODE` is also honored.

### `EXL3_ROCM_RDNA_PREFILL` (default: `1`; ROCm `gfx11*` / `gfx12*`)

Runtime-compiled (hipRTC) RDNA3/4 windowed prefill kernels (`rtc_kernels/attn_prefill_rdna.cuh`)
for quantized K/V caches (`EXL3_QC_STAGING=1`). `1` enables `HD=128/256` on `gfx12*` and
`HD=256, q_len < 256` on `gfx11*` (where it beats Triton by 2.2–5.4×); `2` forces all supported
shapes on both; `0` restores Triton. Legacy alias `EXL3_ROCM_RDNA4_PREFILL` is also honored.

### `EXL3_ROCM_RDNA_FP16_PREFILL` (default: `1`; ROCm `gfx11*` / `gfx12*`)

Uses `attn_prefill_rdna.cuh` (`paged_attn_pack_fp16`) for FP16 paged prefill (`1`: `head_dim == 256`
on `gfx12*`, Triton on `gfx11*`; `2`: `head_dim` 128 and 256 on both; `0`: Triton).

## EXL3 GEMM / GEMV

### `EXL3_GEMV` (default: `1`)

QTIP-style small-m fp16 GEMV path, dispatched from the main GEMM entry point when the shape
heuristic applies. `0` disables, `1` uses the measured heuristic envelope (default), `2` forces
the path wherever its hard constraints allow (testing).

### `EXL3_GEMV_SMEM` (default: `-1`)

Weight-extraction strategy inside the fp16 GEMV kernel: `-1` picks per bitrate (default), `0`
forces shuffle extraction, `1` forces shared-memory staging. Testing only.

### `EXL3_INT8_GEMV` (default: `2`)

Fused int8-activation GEMV for tensors quantized with the mul1 codebook: one cooperative launch
covering the input Hadamard, activation quantization, dp4a GEMV and output Hadamard. `2`
(default) is the plain int8 mode, `1` the error-feedback residual mode (~15–16 bit effective
activation precision, slightly slower), `0` disables the path. Single-row calls may be taken by
the FP32-exact GEMV first, see `EXL3_FP32_GEMV`.

Tensors quantized with other codebooks are unaffected and keep their regular kernels. When the
mode is enabled, gate/up (and other same-input) tensor pairs that the int8 path can take are
also *unfused* from the batched MGEMM when each matrix is wide enough to fill the GPU on its
own. See the two thresholds below. The graphed decode paths (BC modules) handle both the fused
and unfused configurations.

### `EXL3_INT8_GEMV_MAX_K` (default: per-arch)

Highest bitrate K the int8 GEMV path accepts; above it the FP32-exact GEMV (single-row calls,
see `EXL3_FP32_GEMV`) or the regular fp16 kernel runs instead.
The default is 6 on Hopper and Blackwell and 5 elsewhere: Ampere is DRAM-bound from K = 6 up,
where the int8 path's reduced per-weight compute no longer helps (and Ada is marginal there),
but on Hopper the fp16 kernel is throughput-bound at K = 6 as well. Values up to 8 can be forced
to test the crossover on unmeasured parts; the MGEMM unfusing threshold below follows this cap
automatically.

### `EXL3_FP32_GEMV` (default: `1`; CUDA only)

FP32-exact streaming GEMV for single-row (m = 1) calls on tensors quantized with the mul1
codebook at integer bitrates K = 1 to 8, on Ampere and newer. It accumulates in fp32 directly
from the codebook's byte sums, so the activations are not quantized as they are on the int8 path.
The launch is not cooperative, and the input and output widths must be multiples of 128. The same
kernels cover single-row multi-matrix (`exl3_mgemm`) bundles, sliced or not, and single-slot MoE
decode (one token, one expert) at K = 5 to 8.

`0` disables the path. `1` (default) takes every eligible call the int8 GEMV declines (K above
`EXL3_INT8_GEMV_MAX_K`, widths that are a multiple of 128 but not of 256, `EXL3_INT8_GEMV=0`) and
also goes ahead of the int8 GEMV where it is the faster of the two for the architecture, bitrate
and shape: on Ada from K = 2, on Blackwell from K = 3 and at K = 2 for output widths up to 8192,
on Ampere from K = 4, and at lower K on small matrices. Architectures it was not measured on keep
the int8 path first. `2` always tries it ahead of the int8 GEMV.

### `EXL3_MGEMM_K_THRESHOLD` (default: per-arch), `EXL3_MGEMM_N_THRESHOLD` (default: `8192`)

Unfusing heuristics applied when the int8 GEMV mode is enabled, to mul1 tensor pairs only: keep
the fused MGEMM when the bitrate K is at or above the K threshold (the int8 path declines those
anyway), or when the matrices are narrower than the N threshold (too narrow for separate GEMV
calls to fill the GPU; batching is what restores utilization there). The K threshold defaults
to one above the int8 path's per-arch K cap (see `EXL3_INT8_GEMV_MAX_K`); setting it explicitly
pins it on every device.

### `EXL3_NO_FUSED_RECONSTRUCT` (default: `0`)

Set to disable original-basis weight reconstruction on the fp16 hgemm prefill path (used when
`EXL3_INT8_PREFILL=0`, on ROCm/Turing, for non-`mul1` layers, or above `EXL3_INT8_PREFILL_MAX_K`).
Long inputs to EXL3 linears run reconstruct-then-GEMM; by default the fp16 reconstruct kernel emits
the weights in the original basis. Both 128-point Hadamard transforms and the sign vectors are
folded into the (memory-bound) reconstruct kernel's shared-memory epilogue, so the GEMM runs on the
raw input and the standalone input/output Hadamard launches disappear (previously ~14% of
long-chunk prefill GPU time; ~+6-7% prefill throughput on DeepSeek-V4-Flash). The fused kernel
does k·n-proportional extra work while the saved Hadamard traffic scales with rows·(k+n), so it
engages at 1024+ input rows (breakeven is ~400–900 depending on shape); below that, and for the
per-expert MoE dequant path (small row counts per expert), the rotated-basis pipeline
(input Hadamard → GEMM → output Hadamard) is kept. Set to `1` to force the rotated-basis
pipeline everywhere, for A/B testing.

### `EXL3_INT8_PREFILL` (default: `1`; CUDA `sm_80+` and ROCm RDNA3/RDNA4)

INT8 tensor-core prefill path for `mul1`-quantized `LinearEXL3` layers up to
`EXL3_INT8_PREFILL_MAX_K` (128-aligned shapes, fp16 activations) when the reconstruct-then-GEMM
path is taken (chunk rows past `EXL3_RECONSTRUCT_THRESHOLD` or forced reconstruct). Weights are reconstructed directly to
symmetric `int8` with a fixed per-tensor scale derived from the `mul1` codebook, activations are
Hadamard-rotated and per-row quantized to `int8` (fused directly into `silu_mul`/`gelu_mul`/
`relu2_mul` on `GatedMLP` `down_proj` inputs), and the matmul runs on INT8 tensor cores (INT8
WMMA on RDNA3/RDNA4). Layers above `EXL3_INT8_PREFILL_MAX_K` (e.g. `lm_head` at 6–8 bpw), legacy
`mcg`/`3inst` tensors, `sm_75` (Turing) devices and ROCm targets other than gfx11/gfx12
automatically fall back to the fp16 reconstruct path. On ROCm the fused MoE kernel's INT8 mainloop
has its own switch, `EXL3_ROCM_MOE_INT8`.

- `0`: disables the path (always uses fp16 reconstruct + `hgemm_recon`).
- `1` (default): custom INT8 GEMM (`igemm_had_dequant`; `mma.sync.aligned.m16n8k32` on CUDA,
  `v_wmma_i32_16x16x16_iu8` on RDNA3/RDNA4 in `rocm/igemm_had_rocm.cu`) with the 128-point output
  Hadamard, dequantization scales, and `svh` sign vector fused into the shared-memory epilogue.
  Allocates no `int32` accumulator scratch buffer and delivers ~1.5–2.3× long-chunk prefill
  speedup across Ampere, Ada, and Blackwell with negligible quality delta (`KL ~ 0.001–0.002`,
  `|ΔPPL| < 0.3%`).
- `2`: `cublasLtMatmul` (`int8 × int8 → int32`) followed by a standalone Hadamard dequantization
  kernel (`had_r_128_dequant_int32`), requiring an `int32` scratch buffer; kept for A/B comparison.

### `EXL3_INT8_PREFILL_MAX_K` (default: `5`)

Highest EXL3 bitrate `K` (integer or half-integer) eligible for `EXL3_INT8_PREFILL`. Layers with
`K` above this cap (such as high-bitrate `lm_head` projections at 6–8 bpw) remain on the fp16
reconstruct path. Set up to `8` to test higher bitrates on the INT8 path.

### `EXL3_INT8_SLICE_N` (default: `32768`)

Maximum column slice width (rounded down to a multiple of 128) used when slicing wide matrices on
the `EXL3_INT8_PREFILL` path. Matrices wider than this limit are split into balanced 128-aligned
slices to bound the `int8` weight scratch buffer (and `int32` accumulator buffer in mode `2`).

### `EXL3_RECONSTRUCT_THRESHOLD` (default: per-arch/path/L2 heuristic)

Override the row-count threshold at or below which `LinearEXL3` uses the quantized `exl3_gemm` path
instead of reconstructing weights (`reconstruct_hgemm` / INT8 prefill). By default, each layer
selects its threshold from the GPU architecture, whether INT8 prefill is eligible, and whether the
reconstructed weight matrix fits inside ~60% of L2 cache (ROCm: `64` INT8 / `96` FP16; CUDA
`sm_89`: `128`/`256` INT8, `128`/`512` FP16; CUDA `sm_80`–`sm_87`: `128` INT8 / `384` FP16; CUDA
`sm_90+`: `128` INT8, `128`/`256` FP16; CUDA `< sm_80`: `256`).

### `EXLLAMAV3_TUNE_CACHE` (default: platform cache dir)

Override the path of the on-disk autotune cache for the cooperative GEMM kernels (kernel shape
selection results, persisted across runs).

### `EXL3_RDNA3_GEMM` (ROCm; default: `1` on gfx11, `0` on gfx12)

On RDNA3 (`gfx11`), the EXL3 matmul for small `m` up to the reconstruct threshold runs on a
hipRTC-compiled split-K kernel (`rocm/quant/exl3_rdna3.cpp`, `rtc_kernels/exl3_rdna3.cuh`,
adapted from PR #547 / `exllamav3-rocm`) ahead of the RDNA GEMVs and the cooperative GEMM:
the input transform runs once per matmul, each block owns 128 output columns of up to 16 rows
and a k-range sized to fill one residency wave, `mul1` at 2–6 bits decodes raw byte sums with
the codebook's affine map folded into the epilogue, and products accumulate in fp32. `0`
restores the generic RDNA paths on `gfx11`; `1` also opts in on RDNA4 (`gfx12`) for
benchmarking/testing; other architectures never take it.

### `EXL3_RDNA_OCC_MAX` (ROCm; default: `1`)

Upper bound on the blocks per WGP the EXL3 GEMM autotuner may schedule. On ROCm the GEMM kernels
use a plain launch with a software device barrier, so every block of a grid must be resident at
once; the autotuner sizes its candidate grids from `hipOccupancyMaxActiveBlocksPerMultiprocessor`,
whose per-target resource accounting is not reliable (gfx1150 reports more blocks per WGP than its
LDS holds for these kernels, and the barrier then deadlocks with the GPU at 100%). The default
clamps grids to one block per WGP, which is what the API returns anyway for the regular shapes on
gfx1100 and gfx1201. Set higher to allow more blocks per WGP, or `0` to trust the API. The fused
MoE kernel has its own bound (`EXL3_ROCM_MOE_BPS=1` forces one block per WGP there).

### `EXL3_ROCM_MOE_INT8` (ROCm; default: `1` on RDNA4 (gfx12), `0` on RDNA3 (gfx11))

INT8 WMMA mainloop for the pipelined fused MoE kernel (`EXL3_ROCM_MOE_PIPE`), for `mul1` experts at
integer rates up to 5 bpw and half-integer rates up to 3.5 bpw. Activations are quantized to per-row
`int8` and the trellis decodes straight to `int8` weights inside the kernel, and the matmul runs on
`v_wmma_i32_16x16x16_iu8`. On RDNA4 INT8 WMMA runs at twice the FP16 rate; on RDNA3 it runs at the
FP16 rate, so the path saves only operand bandwidth there and is off by default. `1` forces it on
for any gfx11/gfx12 target (other targets are unaffected), `0` keeps the FP16 mainloop for all rows.
Dense layers and single-expert MoE calls follow `EXL3_INT8_PREFILL` instead.

### `EXL3_ROCM_MOE_INT8_MIN_ROWS` (ROCm; default: `49`)

Fewest rows an expert batch needs before it takes the `EXL3_ROCM_MOE_INT8` mainloop; smaller
batches stay on the FP16 mainloop.

### `EXL3_DEBUG_AUTOTUNE` (default: unset)

Print every GEMM autotune candidate (shape, LDS, blocks per WGP before and after the clamp, grid)
and synchronize after each probe and measurement launch, naming it first, so a launch that never
completes is identified instead of hanging silently. Autotune-only; it does not affect tuned
launches.

## Runtime LoRA

### `EXL3_LORA_GRAPH` (default: `1`)

Apply attached runtime LoRA adapters (`LoRA.from_directory()`) inside the captured C++/CUDA decode graphs (`BC_Attention`, `BC_GatedDeltaNetSplit`, `BC_GatedMLP`, `BC_MLP`, and `BC_BlockSparseMLP` shared experts) via `BC_LoRA`. Keeps adapted decode on the graphed path with zero overhead when no adapter is attached. Set to `0` to force adapted modules onto the unfused per-linear Python path (useful as an A/B reference).

### `EXL3_MOE_LORA_BANK` (default: `1`)

Batch routed-expert runtime LoRA deltas in `BlockSparseMLP` for decode-sized batches by stacking a layer's uniform-shape expert `A`/`B` tensors into contiguous `[E, r, in]` / `[E, r, out]` views (`_ExpertLoRABank`). Up to 64 `(token, expert)` assignments (and always when `num_experts > 128`) it gathers active experts with `index_select` + `bmm`; above that up to `EXL3_MOE_LORA_BANK_MAX` it uses dense masked `addmm_`. Set to `0` to run the per-expert Python loop everywhere.

### `EXL3_MOE_LORA_BANK_MAX` (default: `256`)

Maximum total `(token, expert)` assignments per layer routed through `_ExpertLoRABank` before handing back to the per-expert loop (prefill-sized batches where each active expert already has enough rows for efficient GEMMs).

## Sampling

### `EXL3_FUSED_SAMPLER` (default: `1`)

Collapse eligible sampler stacks into fused kernels at sampler construction. Stacks ending in
greedy or temperature/min-P/top-K/top-P/Gumbel steps (in the orders emitted by the preset
samplers, optionally preceded by repetition/presence/frequency penalties) run as a few custom
kernels working directly in logit space, instead of the step-by-step softmax/sort pipeline.
Collapsed temperature/min-P stacks sample the same token as the uncollapsed reference for the
same seed, up to float rounding at exact ties; top-K/top-P stacks keep the same token set as
the sort-based reference, except for ties at the exact cutoff (top-K keeps all of them, top-P
keeps all of them at the combined weight of the ties the cumulative sum reaches), but draw
their Gumbel noise by token id rather than sorted position, so individual seeds map to different
samples from the same distribution. Stacks the collapse does not recognize fall back to the
step-by-step path by design. Set to `0` to disable collapsing entirely, e.g. for A/B validation
against the reference implementation.

## CPU MoE offload

Experimental: `-mcl`/`--moe_cpu_offload` (main model) and `-dmcl`/`--draft_moe_cpu_layers`
(draft model or MTP head) run the routed experts of the first N block-sparse MoE layers on the
CPU, expert weights resident in system RAM, freeing the VRAM those layers' experts would have
used. Layer-split mode only; requires mul1-codebook experts, K ≤ 8, and uniform per-expert
biases (all or none; ineligible layers fall back to the GPU as usual). A spawned worker process
per model component (main / draft / MTP) owns its own expert weights and a job ring in pinned
shared memory; the parent's forward pass never blocks on the CPU. During prefill, hot experts
additionally stream their weights to the GPU and run there (via the fused kernel or per-expert
dequant, by size) while the CPU works the remaining tail. See `-mclt`/`-dmclt` below for 
thread configuration, and the knobs below for tuning the split.

`-mcs`/`--moe_cpu_split` (main model) and `-dmcs`/`--draft_moe_cpu_split` (draft model or MTP
head) instead run the tail N routed experts of every eligible layer on the CPU. Each component
takes one mode or the other, and N counts against that component's own number of routed experts
per layer. A draft model or MTP head stays entirely on the GPU unless it is given a setting of
its own.

These knobs are collected in `exllamav3/model/moe_cpu_host.py`'s `MoeCpuTuning` class (read once
from the environment at import); for a same-process sweep, mutate fields on the module-level
`TUNING` singleton before constructing a model instead of setting env vars. Layout policy is an
exception: set its environment flags before starting the parent and worker, and reload the model
in fresh processes to change it.

### `EXL3_MOE_CPU_OFFLOAD` (default: `0`)

Fallback value for when `-mcl` is not set.

### `-mclt` / `--moe_cpu_threads`, `-dmclt` / `--draft_moe_cpu_threads` (CLI, not env)

Worker thread count, set per component via `config.infer_params.moe_cpu_threads` /
`draft_moe_cpu_threads`. Takes precedence over `EXL3_MOE_CPU_THREADS` below when set.

### `EXL3_MOE_CPU_THREADS` (default: physical cores minus `EXL3_MOE_HOST_CORES`; `cpu_count // 2` if that is `0`, pinning is off, or the topology is unreadable)

Fallback worker thread count when the component's `-mclt`/`-dmclt` config value is not set.

### `EXL3_MOE_CPU_SLOTS` (default: `4`), `EXL3_MOE_CPU_SLOT_ROWS` (default: `64`)

Compute job-ring depth and rows per slot (the CPU-tail chunk size). Each slot holds one
in-flight chunk of the D2H-staged input, selected experts and routing weights, and the
H2D-staged fp32 output.

### `EXL3_MOE_CPU_WSLOTS` (default: `2`), `EXL3_MOE_CPU_WSLOT_MB` (default: `32`)

Depth and per-slot size of the pinned/VRAM weight-staging ring used by GPU-streamed prefill.
Each slot must be large enough to hold a batch of streamed experts' packed weights (see
`EXL3_MOE_STREAM_BATCH_EXPERTS`); if not, the batch is capped by capacity instead.

### `EXL3_MOE_CPU_STAGE_THREADS` (default: `4`)

Memcpy threads used by the worker's dedicated stager (which packs streamed experts' weights
into the pinned staging ring, concurrently with the compute pool working the CPU tail). A few
threads saturate host memcpy bandwidth; raising this mainly helps wide streamed batches on
models with many small experts (see issue trace on Qwen3.6-35B-A3B).

### `EXL3_MOE_STREAM_T` (default: per-device, bandwidth-scaled from `16`)

Minimum per-expert token-assignment count (in a prefill chunk) for an expert's weights to be
streamed to the GPU instead of computed on the CPU tail. Unset, the effective threshold scales
inversely with the measured pinned→device bandwidth (probed once per device): a chipset-attached
x4 link needs a much hotter expert to justify the weight DMA than a CPU-direct x16 one. On
Windows the driver drops an idle link to Gen1, so the probe keeps traffic on it for at least
0.5 s and until the rate is steady. Setting this explicitly pins the threshold on every device
and disables the bandwidth scaling.

### `EXL3_MOE_STREAM_FUSED_T` (default: `256`)

Maximum per-expert assignment count eligible for the fused `exl3_moe` GPU kernel (one launch
covers a whole batch of experts, up to three with the row tiles of `EXL3_MOE_MTILE`); above
this an expert still streams but runs through the batched reconstruct tier
(`EXL3_MOE_STREAM_BATCH_RECON`) or the per-expert reconstruct path instead. Same eligibility as
the GPU-resident fused path otherwise (mul1, silu/gelu/swiglu_softcap gated or relu2 gateless, no
per-expert biases, no padded dims); ineligible layers use the reconstruct path for every streamed expert
regardless of count. The default was 512 while the alternative above it was the per-expert
loop; with the batched tier there, 128-256 measure best (Qwen3.8 4090 + 3090 split, 4k
chunks: 512 -> 256 +4%; mistral-small-4 119B full offload on the PRO 6000: +2.8%), and the
fused temp buffers (concurrency x T x (2 hidden + 2 intermediate) x 2 bytes per device) halve.

### `EXL3_MOE_STREAM_MIN_ROWS` (default: `32`)

Prefill chunk size floor below which GPU streaming never engages and every expert runs on the
CPU tail as usual (decode, at 1 row per pass, always stays under this).

### `EXL3_MOE_STREAM_BATCH_EXPERTS` (default: `24`, max `256`)

Experts packed per weight-staging batch (one stage job, one DMA, and, below
`EXL3_MOE_STREAM_FUSED_T, one fused-kernel launch). Further capped by staging-slot capacity
(`EXL3_MOE_CPU_WSLOT_MB` divided by one expert's packed byte size). The hard ceiling of 256 is
the structural size of the job descriptor's expert-id array; raising the ceiling itself costs
only a small amount of shared-memory overprovisioning, not runtime.

### `EXL3_MOE_CPU_TIER` (default: `auto`)

Selects the CPU MoE kernel tier:

- `auto` (default): runs a sub-1s mini-benchmark across all SIMD tiers supported by the current CPU
  (using each tier's packed trellis layout and the worker's pinned thread pool at the model's shape
  and bitrate) when the CPU MoE worker starts, and locks both parent and worker to the fastest tier.
  Skipped immediately when only one SIMD tier is available.
- `heuristic`: selects the highest supported non-split-K tier statically (`vbmi` > `vnni` > `bw` >
  `avx_vnni` > `avx2` > `scalar`) without benchmarking (the previous default behavior).
- `vbmi`, `vnni` (`avx512`), `bw` (`avx512bw`), `avx_vnni` (`avx-vnni`), `avx_vnni_sk`, `avx2`,
  `avx2_sk`, `scalar`: pins a specific kernel tier directly (falls back to `heuristic` if
  unsupported on the current CPU or capped by `EXL3_MOE_CPU_MAX_ISA`).
  - `avx_vnni` / `avx_vnni_sk`: 256-bit VEX AVX-VNNI (`vpdpbusd`) over the band-2 planar layout
    (Intel Alder/Raptor/Meteor Lake, Zen 5).
  - `avx2_sk` / `avx_vnni_sk`: split-K along `k` for small-shape decode work balance on the band-2
    planar layout (automatically evaluated alongside non-split-K in `auto` mode).

### `EXL3_MOE_POOL_SPIN_US` (default: `4000`, on Linux `300` while other programs compete for the cores)

Wall-clock spin budget in microseconds that CPU MoE worker pool threads spin before parking between
dispatches (on Linux, transitioning into graduated naps; on Windows, parking via `WaitOnAddress`
with a Dekker wakeup handshake so hot-spinning workers avoid `WakeByAddressAll` syscalls). Set to
`0` to park immediately after the brief intra-layer `PAUSE` window. Long budgets hurt when other
programs keep the CPU busy: the scheduler charges the spinning to the threads, which then wait their turn
when a job arrives.

### `EXL3_MOE_CPU_SLICE_US` (default: `100`)

Linux 6.12 or later: time slice in microseconds the CPU MoE worker process requests from the scheduler
(`sched_setattr`, no privileges needed). A shorter slice lets its threads run sooner when they have work, without
a larger share of the CPU, which matters when other programs keep all cores busy. `0` keeps the system's slice.

### `EXL3_MOE_CLANG_CL` (default: unset)

Windows build option (setup.py and the JIT build): path to a `clang-cl.exe` that compiles the CPU MoE
kernel units (`exllamav3_ext/cpu/moe_mul1*.cpp`) in place of `cl.exe`; every other unit is unchanged.

### `EXL3_MOE_CPU_MAX_ISA` (default: unset)

Caps the CPU kernel's runtime ISA detection at `scalar`, `avx2`, `bw`/`avx512bw`,
`vnni`/`avx512`, or `vbmi`, for testing a lower-tier kernel path on hardware that supports
better. When set without `EXL3_MOE_CPU_TIER`, defaults tier selection to `heuristic` (capped at
this level) so test suites and scripts exercise the exact capped tier; set
`EXL3_MOE_CPU_TIER=auto` alongside it to benchmark only tiers up to this cap. The `bw` tier covers
AVX-512F/BW/VL hardware without VNNI (Skylake-SP/X: 1st-gen Xeon
Scalable, Core-X), which previously fell through to `avx2`: the `vnni` dword kernel with the
AVX2 tier's vpmaddubsw/vpmaddwd accumulate, ~1.5x the `avx2` tier's cold-expert decode
throughput on a Xeon Gold 6148. The `vbmi` tier
(AVX512-VBMI byte-gather state extraction, Zen 4+ / Ice Lake+; Cascade/Cooper Lake have VNNI
without VBMI and stay on the `vnni` tier) is 15-70% faster than the dword scheme depending on
bitrate. Never upgrades past what the CPU actually supports; unrecognized values are ignored.
The `scalar` tier disables packed weight layouts; `avx2` has its own layout rules (see
`EXL3_MOE_CPU_SWIZZLE`).

### `EXL3_MOE_CPU_WIDE` (default: `1`)

The CPU expert kernels take int8 activations, scaled per row to the row's largest element. A row
that is a few large elements over many small ones loses the small ones at that scale. Models
whose early layers feed every expert a large component shared by all tokens, confined to a few
dimensions, produce such rows: what distinguishes one token from the next is in the small
elements, and the experts' gates, held deep in saturation by the shared component, turn the
rounding error of their pre-activation into its exponential. A row of which more than one
activation in sixteen would round to zero is therefore carried as two int8 rows, the high and
low part of a 15-bit value, at the cost of a second row in the GEMVs that read it. Rows that
int8 holds well are computed exactly as before. `0` keeps plain int8 rows throughout, for
testing. Read once per process (parent and worker independently).

### `EXL3_MOE_CPU_SWIZZLE` (default: `1`)

Repack the CPU worker's expert trellis copies into a packed layout at load, so each GEMV band
streams sequentially from DRAM instead of in short strided runs. The layout is per kernel tier
(rule: `exl3_moe_cpu_swizzle_group`): the AVX-512 tiers (`vbmi`, `bw`, `vnni`) band output tiles
in groups of 8, except K8 tensors, which route to the dword kernel and stay native (+45-75%
cold decode GEMV throughput on a 7960X, reaching the sequential-read roofline). The `avx2` tier
bands integer rates in groups of 2 and additionally repacks each tile's 32-bit words into the
"planar" order (dword `w` moves to `8 * (w % bits) + w / bits`): under the tensor-core tile
permutation a half-row's 8 source words then live in one AVX2 register, so every weight gather
collapses to a single `vpermd` instead of walking the tile's registers, which removes the
rate-proportional extraction cost of the native layout. Half-integer rates stay native on this
tier unless `EXL3_MOE_CPU_FRACTIONAL_SWIZZLE=1`. The `scalar` tier reads the native layout.
The GPU-streaming prefill path restores native tile and word order after each DMA, into a
second VRAM ring allocated only when a layer's
experts arrive packed, so staged bytes reaching the GPU dequant are unaffected. Set to `0` to
keep the native layout.

Native AVX2 fractional kernels (1.5, 2.5 and 3.5 bpw) specialize batches of one, two or three
prepared activation rows, including high/low pairs for wide activations. These kernels remain
active with fractional packing off and need no new weight storage or allocation.

### `EXL3_MOE_CPU_FRACTIONAL_SWIZZLE` (default: `0`)

Only the literal value `1` enables this flag; all other values leave it disabled.

Opt in to same-size group-2 packing with chronological 16-bit halfword planes for AVX2
fractional experts (1.5, 2.5 and 3.5 bpw). Requires an active AVX2 tier;
`EXL3_MOE_CPU_SWIZZLE=0` disables it even when this flag is `1`. Integer, scalar and AVX-512
layout policy is unchanged. This lossless byte permutation does not change weight size,
quantization or model quality, or retain an additional persistent expert copy.

It can nevertheless increase VRAM use: the first packed layer on a device needs the existing
native-order/inverse weight ring, `EXL3_MOE_CPU_WSLOTS * EXL3_MOE_CPU_WSLOT_MB` MiB
(default **64 MiB per host/device**). A ring already allocated for packed integer experts is
reused, not duplicated. Autosplit's measured load accounts for this allocation; otherwise it
can first occur when packed experts stream to the GPU. This is why fractional packing is
explicit and default-off. Set the flag before starting both parent and worker; changing this
load-time policy requires fresh processes and a model reload.

### `EXL3_MOE_MEMOPS` (default: `1`, ROCm: `0`)

The parent enqueues its wait/publish handshake with the worker as CUDA stream memory operations
(`cuStreamWaitValue32`/`WriteValue32`, front-end executed: no SM occupancy, no per-op launch
cost) rather than the older spin-wait kernels. Set to `0` to force the kernel fallback, kept
around specifically because the memop path is not yet exercised on Windows. The kernel path's
30-second stall timeout does not apply to the memop path; a dead worker there is instead detected
by a host-side watchdog that unblocks any pending wait.

On ROCm the default is `0`: with `hipStreamWriteValue64`/`hipStreamWaitValue64` the slot copies are not reliably
ordered against the flags, so the worker or the GPU can read data from before the handoff (wrong logits under
whole-layer offload, test_moe_offload `layer`). The flag kernels are exact there and no slower.

### `EXL3_MOE_STREAM_DEBUG` (default: `0`)

Print per-layer and per-batch engagement: streamed bandwidth probe result and threshold, expert
counts, streamed-vs-tail assignment split, and fused-vs-reconstruct tier split within each
streamed batch.

### `EXL3_MOE_CPU_PROF` (default: `0`)

Accumulate per-phase wall time in the CPU compute pool and report every 512 jobs. Enabled once
per worker at startup.

### `EXL3_MOE_ARENA_DEBUG` (default: `0`)

Print each hugepage-arena chunk allocation (size, running total) as the CPU worker loads expert
weights, and confirmation when the end-of-load `MADV_COLLAPSE` pass (see
`EXL3_MOE_ARENA_HUGEPAGE`) is issued. The worker copies loaded expert tensors into a small
number of large (1 GiB) anonymous mappings instead of leaving them as many separate small
(sub-2MB) allocations, confirmed via `/proc/<pid>/smaps` that the latter cannot be backed by
transparent huge pages even under system-wide THP=always, since each is its own VMA.

### `EXL3_MOE_ARENA_HUGEPAGE` (default: `1`)

Whether to attempt hugepage promotion for the arena chunks described above. This is done as a
single `MADV_COLLAPSE` (Linux 6.1+) pass over each chunk *after* all expert weights for every
offloaded layer have been loaded, deliberately not via a live `MADV_HUGEPAGE` hint during the
per-layer writes: on hosts where `/sys/kernel/mm/transparent_hugepage/defrag` is `madvise`, that
hint makes the kernel do *synchronous* compaction on first touch of a hinted region once
easily-compactable free memory runs low, which turns into multi-second stalls per offloaded
layer partway through a large model's load. The collapse pass runs on a background thread in
the worker after it has started serving: it copies the whole arena (about 4 GiB/s on a
7960X when the chunks were faulted as 4K pages, i.e. on `transparent_hugepage/enabled =
madvise` hosts, plus any compaction the kernel needs first), so it must not sit on the
startup path; the worker reads 4K pages until each chunk lands. `EXL3_MOE_ARENA_DEBUG=1`
prints how long it took. Set to `0` to skip hugepage promotion entirely.

On Windows there is no post-hoc promotion, so the same flag instead makes each arena chunk
attempt a `MEM_LARGE_PAGES` `VirtualAlloc` at creation (requires `SeLockMemoryPrivilege` on the
account, enabled on the worker's token at runtime) and falls back to a plain mapping per chunk
when large pages cannot be supplied. A failed request is retried at half the size down to
64 MiB before giving up: Windows large pages need physically contiguous 2 MiB regions, which
a long-running system can often still supply in smaller runs even when a full 1 GiB chunk
does not fit -- a fresh boot typically can serve the full size. Later chunks start at the
size the previous one was served at, and no further attempts are made once the smallest size
has failed, so a fragmented system does not pay for the search on every chunk.

The privilege is the "Lock pages in memory" user right (Local Security Policy > Local Policies
> User Rights Assignment, or the same entry in Group Policy). It is not granted to any account
by default, and a newly granted right only takes effect after signing out and back in.
Without it nothing changes: the arena uses regular pages and prints nothing.

With it, the arena is committed up front and locked in RAM: large pages are never paged out,
so that memory is unavailable to everything else for as long as the model is loaded. The
worker prints one line after loading that states how much of the arena is on large pages, or
that none could be allocated. Set the flag to `0` to keep the arena on regular pages.

### `EXL3_HGEMM_F16ACC` (default: auto)

GeForce parts run the fp32-accumulator tensor-core MMA at half the rate of the fp16-accumulator
form (measured 2.00x on the 3090, 4090 and 5090; 1.00x on the RTX PRO 6000). The reconstruct
(prefill) GEMMs, i.e. the dense `Linear` path above the reconstruct threshold, the per-expert
and batched MoE reconstruct tiers, run through a kernel (`hgemm_f16acc.cu`) that uses the
fp16-accumulator MMA and flushes the partial sums into fp32 every 32 elements of K, so the
accumulation across K stays fp32. `auto` runs a one-time per-device rate probe and enables the
kernel where the fp16-accumulator MMA is at least 1.5x faster; `1` forces it on, `0` forces
cuBLAS. Shapes the kernel does not cover (K not a multiple of 64, N not a multiple of 128,
unsupported strides/alignment) use cuBLAS regardless. Compute capability 12.x uses swizzled
128x128 or 128x64 tiles selected by shape, and a native mixed-precision add when folding
each 32-term FP16 partial into FP32.

### `EXL3_MOE_COOP_KSPLIT` (default: unset)

Split-k factor of the fused decode MoE kernels: `n` runs every column chunk as `n` blocks over
disjoint k ranges whose partial sums the last-arriving block adds. Measured as neutral to harmful
on every GPU here, so the default is no split. Testing knob only.

### `EXL3_MOE_COOP_WIDE` (default: unset)

Tile geometry of the fused decode MoE kernels (the bsz <= 8 path of `BlockSparseMLP`): `0` forces
the narrow tile (32 columns per block, k split 16 ways), `1` the wide one (128 columns per block,
4 x 4 warps). Unset picks per stage: wide on Ampere/Ada at every shape, on Blackwell only for
k >= 4096 or k >= 2048 with 32 or more (token, expert) slots. Testing knob only.

### `EXL3_MOE_DP4A` (default: `1`; CUDA only)

Register-streaming FP32-exact kernels for the fused decode MoE path, for experts quantized with
the mul1 codebook at K = 1 to 4, including the half-integer rates 1.5, 2.5 and 3.5. Each warp
streams four adjacent tiles from global memory into registers and accumulates in fp32 from the
codebook's byte sums, in place of the fp16 tensor-core kernel. Used for single-token decode and
for sparse batches of up to four rows (no more (token, expert) slots than local experts); shared
experts and denser batches keep the tensor-core kernel. The gate/up stage and the down stage are
selected independently by their bitrates. Set to `0` to use the tensor-core kernels everywhere.

### `EXL3_ROUTING_FAST` (default: `1`)

MoE routers that produce fp32 logits (the std and std_bias forms) project prefill-sized batches of
more than 64 rows with the fp16-to-fp32 tensor-core GEMM (`ext.hgemm`) followed by
`ext.routing_std_logits`, outside tensor-parallel mode. Decode- and MTP-sized row counts keep the
fixed-order scalar kernel, which is bit-identical to batch size 1. Set to `0` to use the scalar
kernel at every row count.

### `EXL3_ROCM_GR_FIN_CPB` (default: auto)

Column quads per block of the gated-residual decode finalize kernel (`gr_finalize_decode_kernel`, 1 to 8 rows) on ROCm. Every block first rebuilds the low-rank activations of all rows from the dots workspace (rows x (rank + streams) floats) before it streams its slice of the up-projection, so with one column quad per block the 640 blocks of a 2560-wide model re-read about 23 MB of dots from L2 at 7 rows, against 6.5 MB of up-projection. With 2 or 4 quads per block (one group of four warps each) the activations are built once per block and shared, which divides those re-reads by 2 or 4. Each output column is still computed by the same arithmetic in the same order, so the output is bit-identical. Unset picks 2 up to 4 rows and 4 above on gfx1201 and keeps one quad per block on other devices (on gfx1200, an RX 9060 XT with Qwen4-35B-A3B, 2 or 4 quads per block made single-row decode about 5 % slower: 75.1 -> 71.2 tokens/s); `1` keeps one quad per block, `2` or `4` fixes the value on any device. CUDA keeps one quad per block.

### `EXL3_MOE_FUSED_DET` (default: `1`), `EXL3_MOE_RECON_DET` (default: follows `EXL3_MOE_FUSED_DET`)

Bit-reproducible MoE prefill. By default the fused MoE kernel adds each expert's weighted
output into the token row with float atomics, in whatever order the expert groups finish, and
the batched reconstruct tier accumulates its padded slab with one atomic `index_add_`;
together these are the only sources of run-to-run nondeterminism on the GPU prefill path
(Qwen3.8-Flash-Next KL ~2e-2 between identical 4k-token runs, lfm2.5 ~1e-3, Qwen3-30B-A3B
~3e-4). With `EXL3_MOE_FUSED_DET=1` every assignment of the fused and batched tiers gets a
slot in one per-call fp32 scratch (`assignments x hidden`, ~320 MB per layer call on
Qwen3.8 at 4k tokens): the fused kernel stores its weighted outputs there, the batched
tier's down-projection GEMMs write straight into their slots, and one `exl3_moe_gather` per
layer sums each token's slots in k order with the routing weights. Identical runs are then
bit-identical (verified on all three models), and since the GEMM outputs are written once
and read once either way it costs nothing measurable: Qwen3.8 6198/6219 vs 6164/6178 tok/s,
lfm2.5 25.9k vs 26.2k, Qwen3-30B-A3B 7304 vs ~7100 (atomic). The remaining atomic user is
the streamed CPU-offload tier's fused-kernel call. `EXL3_MOE_RECON_DET` only matters where
the batched tier cannot write into the slot scratch (the streamed tier, or the switch off):
`1` accumulates one expert at a time, `0` with one atomic `index_add_`. The GDN/KDA
recurrent decode kernels (Qwen3.5, Qwen3.8, GLM-5.3) reduce their per-slice partial dot
products in a fixed order unconditionally (no switch, no cost), so greedy decode on those
models is reproducible as well.

### `EXL3_MOE_PINNED_ARENA` (default: `0`)

Default for `Config.infer_params.moe_cpu_pinned_arena` (`-mcpa` / `--moe_cpu_pinned_arena` in
`model_init`). Back the CPU worker's expert-weight arena with shared chunks that the parent process also maps
and page-locks (`cudaHostRegister`), and lay each expert's gate/up/down trellis tensors out as
one contiguous block. Streamed prefill (`EXL3_MOE_STREAM_T`) then DMAs an expert's block
straight out of the arena on the copy stream instead of having the worker's stager thread
memcpy it into the pinned handoff ring first; the stager is the prefill bottleneck on fully
offloaded models (mistral-small-4 119B, 54 GiB of experts: 4k-token prefill 700 -> 1850 tok/s
on a gen5 x16 link, decode unchanged within noise). Costs: every chunk is registered with CUDA
as it appears (~0.2 s per GiB, overlapping the load) and the arena is shared memory counted in
both processes' RSS. On Linux the chunks are `memfd`s passed over the worker pipe (resolved at
runtime through libc or the raw syscall when the interpreter was built without
`os.memfd_create`, as conda builds are); shmem pages
only get transparent huge pages where `/sys/kernel/mm/transparent_hugepage/shmem_enabled`
allows it at allocation time: `within_size` (or `always`) is what works, since the chunks are
preallocated with `fallocate` and then page-locked by the parent, so neither the `advise` hint
nor the later collapse pass can convert them (on the default `never` the CPU kernels run on 4K
pages, which cost a few percent of decode on some hosts). On Windows the chunks are named
pagefile-backed sections (4K pages); each must fit both free physical RAM and commit headroom
when it is created, or the load fails naming the chunk. Page-locked memory is budgeted by the
driver on some platforms (WDDM and WSL2 allow about half of RAM per process, shared with the
pinned KV tiers): when registering a chunk fails for lack of it, the chunks already registered
keep the DMA path and the experts in the rest of the arena stream through the staged path, with
one notice at load.

### `EXL3_MOE_CPU_SWAP` (default: `1`)

Dynamic expert placement in `--moe_cpu_split` mode: between generations, after at least
`EXL3_MOE_CPU_SWAP_INTERVAL` (default `128`) decode steps, experts the CPU worker computed often trade places
with experts the GPU rarely needed. They are ranked by their share of the long-run hits (the saved profile, see
below) mixed with their share of the recent ones, so the placement fits the user's usual mix of topics and still
follows a new one. `0` keeps the placement of the load.

- `EXL3_MOE_CPU_SWAP_MAX` (default `128`): swaps per sweep over all layers, largest gain first. A swap reads two
  experts from the checkpoint (1.5-3 ms), and the end of the reply waits for the sweep.
- `EXL3_MOE_CPU_SWAP_HYST` (default `1.2`): how many times the hits of the expert it replaces an expert needs.
- `EXL3_MOE_CPU_SWAP_FLOOR` (default `1.0`): hits an expert needs, in multiples of the layer's average.

Differences within three standard deviations of the counts never cause a swap. `EXL3_MOE_CPU_SWAP_DEBUG=1` prints
the number of swaps of each sweep.

### `EXL3_MOE_CPU_PROMOTE` (default: `4`)

Spare GPU expert slots per layer for promote-on-miss in `--moe_cpu_split` mode with the pinned
arena (`EXL3_MOE_PINNED_ARENA=1`); `0` keeps the periodic swap sweep instead. Each decode step, a
routed expert the CPU worker had to compute is copied from the arena into a free spare slot on a
side stream, and once the copy has landed the placement map sends later routes to the GPU; the
least-used resident that was not routed goes the other way into the worker slot the promotion
freed, so the resident set follows the conversation token by token instead of once per sweep, and
no transfer reads the checkpoint or stops the worker. Needs the pinned arena because the parent
process DMAs the expert bytes straight between the GPU slots and the worker's memory. Up to
`EXL3_MOE_CPU_PROMOTE_BUDGET` promotions per step over all layers (one per layer), and as many
demotions; the spares' own experts start in the worker. `EXL3_MOE_CPU_SWAP_DEBUG=1` prints the
transfer counts, the hit rate and the step's bookkeeping cost every 128 steps.

Both dynamic modes save each layer's expert selection counts (the swap sweep's long-run ones, promote-on-miss's
decayed ones) to
`~/.cache/exllamav3/expert_stats/<hash>.json` (`$XDG_CACHE_HOME` if set; the hash covers the model
directory and the expert count) every 4096 decode steps and on unload, and the next load of the same
model permutes the experts hottest first from that profile, so the GPU slice starts with the frequent
experts instead of the checkpoint's arbitrary head. A profile from a different workload only costs
what the default placement costs anyway, and the map adapts from there. `EXL3_MOE_CPU_SPLIT_STATS`
(an explicit stats file in the same per-layer format) takes precedence.

### `EXL3_MOE_CPU_PROMOTE_BUDGET` (default: `6`; `3` on Windows and WSL2)

Promotions promote-on-miss may issue per decode step over all layers, at most one per layer (and
as many demotions). A step routes far more experts to the worker than the budget can move, so the
budget bounds how fast the resident set follows a change of topic or the start of a session, and it
is normally spent on every step. Each transfer also costs host time and copies on a side stream, so
the best value depends on the machine: where worker experts are expensive (fewer cores, no AVX-512)
a larger budget (e.g. `12` to `24`) raises the hit rate and decode speed, most visibly with MTP
drafting, while a CPU fast enough to hide its experts behind the GPU's own work gains nothing from
the extra transfers and can come out slightly slower. The default is lower where the GPU is driven through
WDDM (Windows, and WSL2, detected by `/dev/dxg`): streams run in submission order there, so every
transfer delays the next draft forward. `0` issues no transfers.

### `EXL3_MOE_CPU_PROMOTE_VERIFY` (default: unset)

Debug: after every landed transfer, read the expert back and compare it with the checkpoint (a
promotion's GPU slot tensors; a demotion's packed arena bytes and aux copies). Synchronizes and
reads the checkpoint per transfer, so it is for short runs.

### `EXL3_MOE_CPU_SPLIT_AUTO` (default: unset), `EXL3_MOE_CPU_SPLIT_MAP` (default: unset), `EXL3_MOE_CPU_SPLIT_MIN` / `EXL3_MOE_CPU_SPLIT_MAX`

Optional per-layer non-uniform CPU split counts for `--moe_cpu_split` (main `text` component
only; leaves draft components and uniform split untouched when unset). Preserves the exact total
CPU expert count (`N_layers * moe_cpu_split`) while shifting CPU slots away from high-entropy
early MoE layers onto heavily skewed middle/deep layers.

- `EXL3_MOE_CPU_SPLIT_AUTO=freq`: global top-frequency allocation using `EXL3_MOE_CPU_SPLIT_STATS`
  (accepts both flat `{layer_key: counts}` and `{"layers": ...}` files) or, when unset, the saved
  session profile in `~/.cache/exllamav3/expert_stats/`.
- `EXL3_MOE_CPU_SPLIT_AUTO=equal` or `equal:<batch>` (default batch `8`): discrete minimax
  water-filling that equalizes expected unique CPU experts per pass across layers.
- `EXL3_MOE_CPU_SPLIT_MAP=/path/to/map.json`: explicit `{layer_key: split_k}` override (clamped to
  `[0, num_experts - 1]`; unlisted layers keep `moe_cpu_split`).
- `EXL3_MOE_CPU_SPLIT_MIN` / `EXL3_MOE_CPU_SPLIT_MAX`: optional per-layer bounds for auto mode.

Because per-layer VRAM and CPU arena slices are allocated at model load, auto mode requires an
existing stats profile: if none is present yet on the first run, the model loads with uniform
split while saving routing stats, and the next load picks up the per-layer allocation (logged as
`CPU split auto-allocation (...)`).

### `EXL3_HOST_MEM_RESERVE_MB` (default: `2048`)

Host-memory guard for the large CPU allocations (CPU MoE expert arena chunks, the n-gram table
held in RAM with `--ngram_ram`): before each one, `MemAvailable` (from `/proc/meminfo`, or
psutil where that is unavailable, or the available physical RAM from `GlobalMemoryStatusEx` on
Windows without psutil) must cover the allocation plus this reserve, or the load fails with a
message naming the allocation. Linux has no allocation-time failure for anonymous or shmem
memory: an oversized arena only fails once the machine has swapped itself into a minutes-long
stall and the OOM killer picks a victim, and pinned pages cannot be reclaimed at all.
`0` disables the check. Plain (unpinned) arena chunks on Linux are private anonymous mappings
that only take RAM for the pages actually written, so for those the guard runs on the bytes
written, in 256 MiB steps, rather than on each whole 1 GiB chunk: a model whose experts fit no
longer fails on its last, mostly empty chunk. Pinned (shared memfd, hugetlb) and Windows chunks
are committed up front and keep the per-chunk check. When multi-NUMA offload
(`EXL3_MOE_CPU_NUMA_NODES`) binds workers to individual Linux NUMA nodes, each node's chunk
allocations are also checked against that node's `/sys/devices/system/node/node<N>/meminfo`
free + reclaimable memory using this reserve (defaulting to `1024` MiB per node when unset).

### `EXL3_MOE_CPU_LOAD_BATCH` (default: `32`)

Experts the CPU MoE worker reads per deferred-load pass while loading a layer. Each pass goes
through loader tensors that are then copied into the arena, so this bounds the transient host
memory on top of the arena to a slice of a layer instead of a whole layer (which is over a GiB
on 512-expert models). The arena layout and contents do not depend on it. `0` reads the whole
layer in one pass.

### `EXL3_MOE_ARENA_HUGE` (default: unset)

Linux only. With `EXL3_MOE_PINNED_ARENA=1`: `2m` or `1g` backs the memfd chunks with hugetlbfs
pages (`MFD_HUGETLB`) of that size instead of shmem. Requires reserved huge pages
(`vm.nr_hugepages`, or `hugepages-1048576kB` for `1g`) covering the whole arena; allocation
fails with a clear error otherwise. Rejected on Windows.

### `EXL3_MOE_MTILE` (default: `1`)

Row tiles for the fused MoE prefill kernel. The kernel dequantizes each expert's weights once
per 16-row tile, so an expert holding 100 rows re-runs the whole B pipeline seven times. With
this on, experts with 17-32 rows go through a 32-row-tile instance and experts with more than 32
rows through a 64-row one, each as its own launch over its expert range (up to three launches
per layer, largest tile first; a wide instance finishes an expert's remainder with the largest
smaller tile). The wider tiles are separate kernel instances rather than a runtime switch inside
one kernel: sharing one 128-register budget between the tiers costs the 16-row path 60-70% on
Ada / Ampere. Instantiated for the mul1 codebook as N = 128 tile-shape kernels: 30-47% less
fused-kernel time at 24-128 rows per expert on every GPU generation for Qwen3.8-class shapes,
and ~20% for dims that are multiples of 256 (gemma4, Qwen3-30B), where they replace the N = 256
16-row tiling for experts above 16 rows (the N = 256 instance stays for the small-expert
launch, where it is 10-20% faster). Model level, 4k chunks: Qwen3.8 +10% on the PRO 6000, +3%
on a 4090 + 3090 split; gemma4-26B +1-4%; Qwen3-30B neutral. Other codebooks and the
all-fused fast path (no host-side counts) keep the single launch. Outputs are bit-identical to
the 16-row tiling at equal group geometry (per-launch active counts widen the groups, which
reorders the fp32 k-slice reduction to rounding level). Set to `0` for the single launch.

### `EXL3_MOE_TILE_N` (default: `0` = automatic)

`128` keeps the N = 128 tile shape for the fused kernel's 16-row launches on dims that are
multiples of 256 (which otherwise take the N = 256 instances). Measurement knob; the N = 256
instance is faster for those launches.

### `EXL3_MOE_FUSED_ROWS_WIDE` (default: `256`)

Fused-tier row capacity per expert for layers that use the wide tiles (see `EXL3_MOE_MTILE`);
`EXL3_MOE_FUSED_ROWS` still applies to every other layer. With the wide tiles the fused kernel
beats the batched reconstruct tier up to 256 rows (Qwen3.8 4k chunk on the PRO 6000: 6.87k ->
7.06k tok/s over 128 rows), at 4 x concurrency x rows x (hidden + intermediate) x 2 bytes of
static buffers per device (Qwen3.8 on a 188-SM card: +38 MB over 128 rows).

### `EXL3_MOE_BATCH_RECON` (default: `1`), `EXL3_MOE_STREAM_BATCH_RECON` (default: `1`)

Batched reconstruct tier for prefill (`exllamav3/modules/moe_batch_recon.py`): experts with
more assigned rows than the fused MoE kernel's capacity (up to the `EXL3_MOE_RECON_TILES`
budget below) are dequantized and multiplied in count-sorted groups (one pointer-table reconstruct, one
strided-batched GEMM and one Hadamard launch per projection for the whole group, rows padded
to the largest expert of the group) instead of one expert at a time, cutting the per-expert
launch count that dominates many-expert models at large chunk sizes (Qwen3.8-Flash-Next 512
experts, 8k tokens: +16% prefill). The arithmetic is the same as the per-expert path (fp16
rotated-basis weights, fp16 activations, fp32 down-projection output; models with fp32
intermediates such as Gemma 4 keep fp32 gate/up outputs and the activation kernel writes the
fp16 input of the down projection, as in the per-expert path). `EXL3_MOE_BATCH_RECON`
covers GPU-resident experts, `EXL3_MOE_STREAM_BATCH_RECON` the streamed CPU experts (the
`EXL3_MOE_STREAM_FUSED_T` overflow tier). Set to `0` to restore the per-expert loops.

### `EXL3_MOE_RECON_TILES` (default: `0`), `EXL3_MOE_RECON_BATCH` (default: `16`), `EXL3_MOE_RECON_PAD` (default: `1.1`), `EXL3_MOE_RECON_ROWS` (default: `16384`), `EXL3_MOE_RECON_MB` (default: `256`), `EXL3_MOE_RECON_MAX_ROWS` (default: unset), `EXL3_MOE_RECON_FOLDED` (default: `1`)

Tuning for the batched reconstruct tier. By default every expert above the fused kernel's row
capacity joins the tier, up to the padded-row budget per group (`EXL3_MOE_RECON_ROWS`): the
tier's one reconstruct and one library GEMM per projection over a slab beat the per-expert path
(a reconstruct, three GEMMs and a gather and scatter per expert) at every row count, including
the experts a large chunk piles thousands of rows onto, on both the full-rate and the half-rate
fp32-accumulate GPUs. `EXL3_MOE_RECON_TILES` restores the earlier limit, a budget of output tiles
(`m/128 * n/128`) above which an expert's GEMM was assumed to fill the GPU on its own and the
expert stayed on the per-expert path; `0` batches
every expert; `EXL3_MOE_RECON_MAX_ROWS` overrides the derived row cap directly. The other
knobs: experts per group; `EXL3_MOE_RECON_PAD`, the padded-to-real row ratio a group may reach
before the planner starts a new one (groups fill largest expert first, so this splits only
groups of uneven experts: on Qwen3.8-Flash-Next at 4096 tokens a limit of 1.5 pads 32% of the
tier's rows, 1.1 pads 8% and is 2% faster overall, beating a batch of 8 at 1.5; lfm2.5 gains
2-5%); the padded-row budget per group; the dequantized-weight scratch budget, which shrinks
the group for large expert shapes. `EXL3_MOE_RECON_FOLDED=1` (default) folds both
Hadamards and the sign vectors into the dequantized weights (the formulation the dense
`Linear` prefill path uses above 1024 rows): fewer launches, about 4% faster prefill on
Qwen3.8-Flash-Next, at the cost of rounding the folded weights to fp16, which roughly doubles
the tier's error against an fp32 reference of the same quantized weights (9.6e-4 vs 4.6e-4).
Against the unquantized model that difference is invisible: lfm2.5 4.10bpw over 10 x 2048
tokens scores KL 0.0902 to the HF weights folded and 0.0907 unfolded (top-1 85.2% vs 84.9%,
perplexity 40.50 vs 40.56). Note that the two modes are far apart from each other on
routing-sensitive models (Qwen3.8 KL 2e-2, lfm2.5 6e-3) while equally far from the
baseline, so mode-to-mode distance is not a fidelity measure. `0` selects the activation-side
Hadamards.

### `EXL3_MOE_CPU_START_TIMEOUT` (default: `60`)

Seconds the parent waits for the CPU worker to signal ready after every offloaded layer has
been handed over. Startup is the shared-memory attach, layer registration and thread spawn,
so the default is only a safety net against a wedged worker; raise it on very slow hosts.

### `EXL3_MOE_CPU_PIN` (default: `1`)

Pin each worker thread (and the worker's own main thread) to a distinct physical CPU core,
SMT siblings last, instead of leaving placement to the OS scheduler. Two workers sharing a
physical core, or a worker sharing one with the host's threads, becomes the straggler at every
per-phase barrier of a job. A floating pool depends on the scheduler keeping that layout apart
on its own; that works on some hosts and loses a large share of decode throughput on others
(hosts with small L3 domains, VM guests), while the pinned layout can only lose to whatever
else lands on its cores, so pinning is the default on every platform. `0` lets the workers
float, which can be worth testing on a host that also runs other work; the reserved host core
(`EXL3_MOE_HOST_CORES`) stays in effect either way. Falls back to no pinning if the CPU
topology can't be read.

### `EXL3_MOE_CPU_SPREAD` (default: `0`)

Linux only. Set to `1` to order physical worker cores round-robin across L3 cache domains
before assigning SMT siblings. With fewer workers than physical cores, this avoids placing
the whole pool on the first one or two CCDs. It works with `-mct` / `EXL3_MOE_CPU_THREADS`
and the existing worker pinning; the reserved host cores follow the same ordering. The
default retains CPU-ID order. Unreadable L3 topology falls back to that default order.

On a 24-core Threadripper 7960X, LFM2.5-8B split decode (`-mcs 16 -mcpa`) measured about
240 tok/s with `EXL3_MOE_CPU_SPREAD=1 -mct 12`, versus 222–225 tok/s with the default 23
workers and 232 tok/s with 12 workers in the default order. Full offload was approximately
unchanged with the spread 12-worker pool. These are workload-specific measurements, not an
automatic thread-count recommendation. This changes CPU affinity only, not NUMA memory
placement; benchmark it with the actual model and allocation policy on multi-socket hosts.

### `EXL3_MOE_HOST_CORES` (default: `1`)

Physical cores kept free of worker threads and reserved for the host process. The pool runs one
compute thread per physical core; the parent process (the thread driving the forward, CUDA's
driver threads, an API server's executor threads) is otherwise free to land on a worker's logical
processor, where a pinned worker cannot move away and a floating one is only moved after the
damage, so it becomes the straggler at every per-phase barrier. The default worker count leaves
this many cores free, and once the worker has started the host process is confined to them (both
SMT siblings), whether or not the workers are pinned. If an explicit thread count
covers every core, the host is confined to the SMT siblings no worker uses instead, so it never
shares a logical processor with a worker. On hybrid CPUs whose trailing physical cores have no
SMT (e.g. Intel 12th–14th gen P+E processors), free P-cores are preferred over E-cores, falling
back to P-core SMT siblings when workers occupy every P-core so the latency-critical host thread
is not confined to slow E-cores. Measured on a 12-core Ryzen 9 7900X with an RTX 4090
(Qwen3.8-Flash-Next, 408 of 512 experts per layer on the CPU): decode 11–32 tok/s with the host
unpinned, 30–36 tok/s with a reserved core. The placement is planned once per process, from the
first worker started; workers spawned later (draft model, reload) restore the original mask before
pinning. `0` disables the reservation and the pinning. Windows applies the mask process-wide
(single processor group only; boxes with more than 64 logical processors are left unpinned with a
notice); Linux pins every current thread, and later threads inherit it. Never fails a load: OS
errors print a notice and leave the host unpinned.

### `EXL3_MOE_HOST_LPS` (default: unset)

Comma-separated list of logical processor indices (e.g. `1,3,5`) to pin the host process to when
CPU MoE offload starts, overriding the automatic placement from `EXL3_MOE_HOST_CORES` (including
when `EXL3_MOE_HOST_CORES=0` or on non-SMT hybrid CPUs). Invalid values print a notice and leave
the host unpinned. On Windows, indices must fall within a single 64-LP processor group (`0..63`).

### `EXL3_MOE_CPU_NUMA_NODES` (default: unset)

Experimental (Linux). Default for `Config.infer_params.moe_cpu_numa_nodes` (`-mcn` /
`--moe_cpu_numa_nodes` in `model_init`). Runs CPU-offloaded MoE experts tensor-parallel
(N-split along the intermediate dimension) across `2..8` worker processes — one per NUMA node —
so each worker loads, binds (`set_mempolicy(MPOL_BIND)`), and reads only its `1/W` weight slice
from local DRAM while the GPU sums the partial outputs in `moe_split_collect_add` and reassembles
slices via `moe_unswizzle_trellis_nsplit` during streamed prefill and dynamic promote/demote.
Works with both whole-layer (`-mcl`) and per-layer split (`-mcs`) offload, staged or pinned arena
(`-mcpa`); requires `intermediate_size % 128 == 0` and `intermediate_size >= 128 * W`.

Accepted values:
- unset / empty: disabled; keeps the single-worker path unchanged.
- `all`: discovers available Linux NUMA nodes (honoring the process's CPU affinity mask) and uses
  up to 8 of them; falls back to the single-worker path with a notice if fewer than 2 nodes are
  available.
- `0,1` (comma-separated node IDs, 2..8): uses those explicit NUMA nodes.
- `faux:N` (`N` in `2..8`): simulates `N` virtual NUMA nodes on a single-node CPU by partitioning
  its physical cores across `N` workers without `MPOL_BIND`, for testing the multi-worker path on
  single-socket machines.

The host process's reserved core (`EXL3_MOE_HOST_CORES`) is placed on the GPU's local NUMA node
when it is among the active nodes. Explicit thread counts (`-mclt` / `EXL3_MOE_CPU_THREADS`) are
divided across the `W` workers.

### `EXL3_MOE_FAUX_NUMA` (default: unset)

Integer `2..8`. When `EXL3_MOE_CPU_NUMA_NODES=all` (or `-mcn all`) is set, redirects node
discovery to `faux:N` (simulating `N` virtual NUMA nodes on a single-node CPU). Ignored when
`moe_cpu_numa_nodes` is unset, an explicit node list, or already `faux:N`.

### `EXL3_MOE_HANDOFF_PROF` (default: unset)

Enable GPU/CPU handoff profiling, for debug purposes. 

## Model loading

### `EXL3_EXPANDABLE_SEGMENTS` (default: `1`, ROCm: where supported)

Use expandable segments for all Torch allocations. Opt out with a value of 0 or by explicitly
setting `PYTORCH_ALLOC_CONF` or its CUDA alias `PYTORCH_CUDA_ALLOC_CONF`.

On ROCm not every driver can reserve virtual address ranges, and without that every allocation fails.
By default it is therefore tried on each device before a load, and turned off again if that fails. `1`
turns it on without the test, `0` keeps it off. An allocator configured through `PYTORCH_HIP_ALLOC_CONF`
or `PYTORCH_ALLOC_CONF` is left alone.

### `EXL3_LOAD_ARENA` (default: `1`)

Slab allocation for small weight tensors during (deferred) module loads: tensors up to 16 MB
are carved out of shared 128 MB per-device blocks (first-fit over the open blocks, so partially
filled tails are packed by later small tensors) instead of getting one CUDA caching-allocator
allocation each. MoE models with many small per-expert tensors otherwise shatter the allocator
into tens of thousands of segments with large reserved-but-unallocated overhead. Unloading a
module frees its blocks; at most one boundary block shared with a neighboring module stays
pinned. Set to `0` to fall back to per-tensor allocations.

### `EXL3_NGRAM_STREAM` (default: `1`)

Default for `Config.infer_params.ngram_stream_from_disk`: stream an n-gram embedding table
(PLE models, e.g. Qwen3.8-Flash-Next) from disk with per-forward row gathers (run-coalesced
positioned reads into pinned staging — threaded preads on Linux, overlapped `ReadFile` at high
queue depth on Windows) instead of loading the whole table into system RAM. The quantized table
is tens of GB, and streaming costs little on SSD-class storage (decode is latency-tolerant at
~30 rows/token; prefill gathers are batched). Set to `0` to hold the table in RAM — worthwhile
only when the table lives on high-latency storage (e.g. HDD, where per-row seeks make streaming
unusable). Also settable per load via `config.infer_params.ngram_stream_from_disk` or
`--ngram_ram` in `model_init`-based scripts. Under tensor parallelism the rank that owns the table
follows the main process's setting (and `EXL3_NGRAM_LOCK` / `--ngram_lock`): it reads the table into its
own RAM at load. Under TP decode the owner's row gathers sit on the critical path (the other ranks wait at
the PLE broadcast), so holding the table in RAM can pay off there even on fast storage.

### `EXL3_NGRAM_LOCK` (default: `0`)

Default for `Config.infer_params.ngram_lock`: hold the n-gram embedding table in RAM (as with
`EXL3_NGRAM_STREAM=0`) and `mlock()` its pages in place, so they are never swapped out or
reclaimed under memory pressure (a swapped-out row would cost a page-in inside the forward).
Linux only. The process's `RLIMIT_MEMLOCK` must cover the table (the soft limit is raised to the
hard limit when that suffices; `ulimit -l unlimited`, `LimitMEMLOCK=infinity` for systemd
services) or the interpreter needs `CAP_IPC_LOCK`; this is checked before the table loads. Also
`--ngram_lock` / `-ngl` in `model_init`-based scripts.

### `EXL3_NGRAM_CACHE_MB` (default: `0` on Linux/POSIX, `256` on Windows)

Default for `Config.infer_params.ngram_cache_mb`: bounded C++ RAM cache (in MiB) for a
disk-streamed n-gram embedding table (`EXL3_NGRAM_STREAM=1`). Uses a 4-way set-associative
LFU-victim cache with 4-bit decayed Count-Min Sketch (TinyLFU) admission so frequently used
n-grams stay resident and resist eviction during one-off prefill scans.

Defaults to `256` on Windows, where unbuffered streaming (`FILE_FLAG_NO_BUFFERING`) bypasses the
OS file cache so every cache hit avoids a direct random NVMe read, and to `0` on Linux/POSIX,
where warm `preadv2(RWF_NOWAIT)` / `mmap` reads from the OS page cache already match or beat the
cache at typical steady-state hit rates (set e.g. `256` or `512` on Linux if host RAM is too
tight to keep active table pages warm in the OS page cache).

Clamped to the table's row count (switching automatically to collision-free direct indexing when
the full table fits) and to available host memory minus `EXL3_HOST_MEM_RESERVE_MB` so it cannot
OOM a memory-constrained host. When an auxiliary `scale` table is present, the budget is split
proportionally between the two tables. Forwarded to the owning rank under tensor parallelism (and
skipped on the TP coordinator during export, or when `--ngram_ram` / `--ngram_lock` holds the
table in RAM). Set to `0` to disable explicitly on any platform.

### `EXL3_EMBED_STREAM` (default: `0`)

Default for `Config.infer_params.embed_stream_from_disk`: stream the token embedding table from
disk, gathering only the rows each forward pass touches, instead of holding the table in system
RAM. Applies to quantized and unquantized tables alike. The generator announces each sampled
token as soon as it is known, so the row is read while the host finishes the step (Linux; on
Windows the row is read when the next forward pass asks for it). Also settable per load via
`config.infer_params.embed_stream_from_disk` or `--embed_disk` in `model_init`-based scripts.

### `EXL3_DISK_CACHE_BG_IO` (default: `1`)

Run the `DiskPageCache` background write-behind thread at low priority so cache flushes yield the
disk and OS page cache to foreground reads (e.g. disk-streamed n-gram/embedding tables and cache
restores) instead of stalling decode or prefill. On Windows, sets `THREAD_MODE_BACKGROUND_BEGIN`
on the writer thread (background I/O, CPU and memory priority). On Linux, lowers only the writer
thread's CPU nice (`19`) and I/O priority (`IOPRIO_CLASS_IDLE`, falling back to lowest
best-effort), and paces large page/state writes with 4 MiB `sync_file_range` writeback windows
plus `posix_fadvise(POSIX_FADV_DONTNEED)` so buffered writeback does not burst NVMe queues or
evict hot read pages from the OS page cache. Set to `0` to keep normal priority and unpaced
buffered writes.

### `EXL3_AUTOSPLIT_WORSTCASE` (default: `1`)

The layer-split autosplit loader measures each module's transient VRAM with one forward of a
dummy state and keeps that much headroom per device. Some transients don't show in that
forward: attention/MLA decode statics (QSA/DSA families) and, for block-sparse MoE layers,
everything that depends on how the real workload routes tokens: the deterministic slot scratch
(all assignments slotted, `EXL3_MOE_FUSED_DET`), the batched-reconstruct group temporaries,
and the CPU-offload host's GPU side (per-device weight ring, fused-tier buffers, batched tier
statics, padded fp32 outputs), which the measuring forward skips entirely. With the switch on,
these modules allocate and drop an upper bound of those transients inside the measuring window
(`autosplit_extra_measure`), so the split leaves room for them. `0` restores the plain
measured forward.

### `EXL3_AUTOSPLIT_PREPARE` (default: `1`)

Before measuring a module's transient memory, the autosplit loader lets the module allocate
the state it would otherwise create lazily inside the measuring forward and keep for good
(CPU-offload host buffers, batched-reconstruct tables, decode graph slot statics). Measured
inside the window, that state would be budgeted twice: as resident memory and again as
transient headroom. Set to `0` to skip the preparation step, for comparison. With verbose
loading, the loader prints a notice for any module that still leaves more than a small amount
resident during its measuring forward.

### `EXL3_AUTOSPLIT_MARGIN_MB` (default: `256`)

The layer-split loader closes a device when its remaining headroom no longer covers the largest
transient measured on it. Besides the `-gs` budget, the check is made against the device
itself (free VRAM plus the allocator's reserved-but-unallocated pool): a split value at or above
the card's size otherwise plans against the several hundred MiB the CUDA context, the loaded
kernels and other processes hold, and the load passes but the first real forward fails. This
margin is added on top of the measured transient in that physical check, covering what a real
forward keeps live around a module (recurrent test states, gathered embeddings, allocator
slack). `0` disables the margin.

### `EXL3_WDDM_NVML_FREE` (default: `0`)

On Windows WDDM, `torch.cuda.mem_get_info` reflects the process's DXGI residency budget rather
than raw physical VRAM, and can reach zero while dedicated memory remains. Setting `1` queries
NVML's free dedicated VRAM (matched by CUDA device UUID so `CUDA_VISIBLE_DEVICES` and
`CUDA_DEVICE_ORDER` stay aligned) for layer-split budgets and the autosplit headroom check,
falling back with a warning if `nvml.dll` is unavailable or returns an error. Linux, HIP,
integrated GPUs, and Windows TCC always use the native CUDA query. Off by default because
allocating past WDDM's residency budget can trigger silent paging to system RAM under Windows'
default Sysmem Fallback policy; most useful when *Prefer No Sysmem Fallback* is configured or
on headless secondary WDDM cards.

### `EXL3_VISION_PINNED` (default: `0`)

Default for `Config.infer_params.vision_pinned`: store the vision component's linear-layer
weights (fp16 or EXL3 trellis) in pinned host memory instead of VRAM, computing straight from
a zero-copy device alias. Trades vision-tower speed for VRAM. Set before loading the vision
component.

### `EXL3_DFLASH2_HOST_CB` (default: `1`)

Store the DFlash2 candidate selector's predecessor and successor codebooks (`[vocab, rank]`
fp16/bf16, typically ~200–250 MiB) in pinned host RAM and serve `dflash2_selector_walk` via
a zero-copy device alias (`pinned_cuda_view`), falling back to VRAM if pinning or mapping
fails. The walk reads only ~60 KB per 7-token draft round (~6–15 µs at `bsz = 1`). Set to
`0` to keep the codebooks in VRAM.

## Multi-GPU

### `EXLLAMA_NO_P2P_COPY` (default: unset)

Controls device-to-device tensor moves (the layer split boundary, draft/MTP heads reading the
target model's states, sparse-attention selections shared between layers). On some platforms
the driver reports peer-to-peer access that the PCIe fabric does not deliver, and a direct copy
silently yields garbage. Unset: the first move between each pair of GPUs probes it (a few
random floats there and back, checked on the host) and, if the probe fails, every later move
between that pair bounces through system memory, with a warning printed once. Set to `1`: always
bounce, no probing. Set to `0`: always copy directly, no probing.

### `EXLLAMA_MASTER_ADDR` (default: `127.0.0.1`), `EXLLAMA_MASTER_PORT` (default: auto)

Rendezvous address and port for the tensor-parallel backend. The port defaults to a free port
picked at startup.

### `EXL3_TP_ROUTING_CHECK` (default: `0`)

Debug for expert-parallel MoE layers. Routing is normally replicated: every rank holds the router
and selects experts for itself on the rank-identical residual stream (the deterministic int8 GEMM
and mix kernels make the streams bit-identical across ranks and architectures), which saves two
broadcasts per MoE layer per token. With this set, the layers fall back to routing on the output
rank and broadcasting the selection, while every other rank also routes locally and compares its
top-k selection and weights with the broadcast one; the mismatch counts (split by row class:
single-row, other decode-sized, prefill) are printed at exit. Any mismatch means the streams or
the router differ between ranks, so this is the acceptance test for changes to replicated paths.

### `EXL3_TP_STREAM_HASH` (default: `0`)

Debug: set to N to print a digest of the residual stream after every module on every rank for
the first N real forward passes (warmup passes excluded), to locate where ranks stop agreeing
bit for bit.

### `EXL3_TP_NO_FWD_BARRIER` (default: `1`)

Skip the pass-start barrier in tensor-parallel forward passes. The native collectives are each
ordered by their own stage counters, so the barrier is not required for correctness; skipping it
saves one spin-kernel launch per rank per pass. Set to `0` to restore the barrier (one aligned
sync point per pass at the cost of a small amount of GPU spin time).

### `EXL3_TP_NO_FP16_WIRE` (default: `0`)

The native backend's CPU-assisted all-reduce moves fp16 payloads over an fp16 wire when the CPU
supports F16C (universal on AVX2-era hardware, probed at runtime): exactly-rounded results for
two ranks, fp16-level rounding beyond, at the same PCIe traffic as the bf16 wire. fp32 payloads
always use the bf16 wire (fp16 lacks the range for residual-stream outliers). Set to `1` to
force the bf16 wire for fp16 payloads too, e.g. for A/B comparison.

### `EXL3_TP_DIRECT_AR` (default: `1`)

Bypass the CPU reduce helper process for decode-size all-reduces in the native TP backend on small
world sizes (2 GPUs up to 128 KB wire, 3 GPUs up to 16 KB, 4 GPUs up to 8 KB). Each GPU writes its
16-byte-vectorized wire slice into a dedicated 8-slot pinned host ring, polls peer stage flags
directly, and sums contributing ranks in canonical ascending rank order in fp32 (bit-exact across
ranks). Larger payloads and larger world sizes fall back to the CPU helper path. Set to `0` to
force the CPU helper path everywhere.

### `EXL3_TP_FUSED_AR_NORM` (default: `1`)

Fuse direct GPU-SHM decode all-reduces in `TransformerBlock` with the following residual add and
`RMSNorm` (`x += reduced; y = rms_norm(x)`) into a single kernel, eliminating the intermediate
residual-add and norm launches on standard pre-norm blocks. Requires `EXL3_TP_DIRECT_AR=1`. Set
to `0` to run direct all-reduce and `RMSNorm` as separate launches.

### `EXL3_TP_NCCL_FP32` (default: `0`)

NCCL backend only: reduce fp32 payloads in fp32 instead of over a bf16 wire (which is what the
native backend always uses for fp32 sublayer outputs). Exact but roughly twice the reduction
traffic; for A/B testing of the wire rounding.

### `EXL3_TP_TRACE_WIRE` (default: `0`)

Print a line (once per process) when the fp16 all-reduce wire first activates. Activation check
for numerics A/B tests: whether the wire engages depends on the model's residual dtype, so a
comparison is only meaningful if the fp16-wire run actually used it.

### `EXL3_TP_REDUCE_MAX_ISA` (default: unset, auto-detect)

`avx`, `avx2` or `avx512`: cap the CPU all-reduce of the native tensor-parallel backend at a
lower instruction-set tier than the CPU supports, for exercising the lower tiers on a newer
machine. The tiers compute the same sums (the AVX tier does its 16-bit moves on 128-bit lanes and
its adds on 256-bit floats; the fp16 wire needs F16C on every tier). Plain AVX is the floor: a CPU
without it must use the NCCL backend.

### `EXL3_TP_REDUCE_THREADS` (default: number of participating ranks)

Number of threads slicing each large-payload accumulate in the native backend's CPU-reduce
helper (persistent workers, spin-parked between jobs; both the AVX-512 and the AVX2 path). The
default of one thread per participating rank covers the cases where a single thread's wire rate
falls behind: three or more ranks (multiple adds per chunk), PCIe 5.0 links, and hosts limited to
AVX2. Set to `1` to force the single-threaded accumulate. Decode-size reduces are always
single-threaded.

### `EXL3_TP_SPIN_RECV` (default: `0`)

Milliseconds each tensor-parallel child worker hot-polls its command pipe after finishing a
command before falling back to a blocking receive. A blocking receive pays scheduler wake
latency (tens to hundreds of microseconds, worse with deep C-states) at the start of every
forward pass; during decode the next command arrives within a few milliseconds, so a short spin
window (e.g. `4`) catches it with no wake cost, at the price of one busy core per rank for the
window. `0` disables the spin. Mostly useful on hosts where TP profiling shows a large stagger
between the main process and child workers reaching their first kernel launch.

## Debug

### `ROCPROFILER_REGISTER_ENABLED` (ROCm; set to `0` on import unless already set)

Not an ExLlamaV3 variable: it belongs to the ROCm profiler registration layer that torch loads for
`torch.profiler`. With registration active, the HSA runtime's event thread spins on one CPU core
from the first device operation until the process exits, including while it is idle. Importing
`exllamav3` therefore sets it to `0` when it is not already in the environment. Export
`ROCPROFILER_REGISTER_ENABLED=1` for profiling runs: without registration `torch.profiler` records
no device events. Ignored by CUDA builds.

### `TRITON_DEFAULT_FP_FUSION` (set to `1` on import unless already set)

Not an ExLlamaV3 variable: Triton 3.9 warns when this is unset and plans to flip its default to
disabled in Triton 3.10 (disabling FP contraction / passing `--fmad=false`). Importing `exllamav3`
sets it to `1` unless already set in the environment so FMA fusion stays enabled in Triton kernels
and the deprecation warning is silenced. Export `TRITON_DEFAULT_FP_FUSION=0` to disable FP fusion.

### `EXL3_NGRAM_GATHER_PROF` (default: unset)

Windows only: print per-gather statistics from the streamed n-gram table path (unique rows,
coalesced runs, reads completed synchronously vs left pending, span tasks drained by pool
workers vs the calling thread). Activation check for the overlapped-`ReadFile` gather when
validating a streamed-table model on Windows.

### `EXLLAMA_DEBUGLOG_<CATEGORY>` (default: unset)

Enables timestamped debug logging for the given category when the corresponding variable is
present in the environment. Categories are defined at the call sites (see
`exllamav3/util/debug.py`); mostly hooks for development.

## Build (JIT extension)

These only matter when the C++/CUDA extension is compiled at import time rather than installed
prebuilt. `EXLLAMA_EXT_LINEINFO` and `EXLLAMA_EXT_COMPRESS` apply to wheel builds as well.

### `EXLLAMA_EXT_LINEINFO` (default: unset)

Compiles the CUDA kernels with source line tables (`-lineinfo`), for profilers and debuggers that
attribute samples or faults to source lines. Off by default because the tables make up most of
the size of the embedded kernel images and have no effect on the generated code.

### `EXLLAMA_EXT_COMPRESS` (default: auto)

The embedded kernel images are stored compressed (`--compress-mode=size`) when the installed nvcc
supports it (CUDA 12.8 and later). Compression is applied to the finished images, so the kernels
themselves are identical either way. `0` disables it, which may be needed to run a locally built
extension on a driver that predates compressed images. `require` makes the build fail when nvcc
does not offer the option instead of silently building uncompressed; the release wheels are built
this way.

On ROCm the device code objects are compressed with hipcc's `--offload-compress` (`0` disables it);
the wheels carry one code object per RDNA family and would be several times larger without it.

### `TORCH_NO_COMPILER_WRAPPER` (default: unset)

torch's own switch: the JIT build puts ccache or sccache (whichever is on PATH) in front of the
host and device compilers, so a translation unit whose preprocessed input was compiled before is
taken from the cache; a rebuild of unchanged sources in a fresh extension directory then takes
seconds. torch does this for CUDA builds; ExLlamaV3 applies the same rule to ROCm builds, where
torch still skips it over an old hipcc incompatibility that ccache no longer has. The wrapper is
part of every compile command the build records, so installing or removing it (or toggling this
variable) rebuilds the extension once.

Header edits rebuild only the translation units that include them on both backends: the HIP
compile rule torch writes has no dependency file (its comment says `-MD` is unsupported by ROCm,
which is no longer true of hipcc), so the JIT build adds one.

### `CUDAHOSTCXX` (default: unset)

Host compiler passed to nvcc (`-ccbin`), for systems whose default compiler is too new for the
installed CUDA toolkit. On Windows, only `setup.py` builds use it; the JIT build prints a notice
and leaves nvcc on the same `cl.exe` as the C++ sources: that of the active MSVC developer
environment, or else the default toolset of the newest Visual Studio install, which torch sets up
with `vcvarsall.bat`. To use another toolset, build from a prompt set up with
`vcvarsall.bat x64 -vcvars_ver=<version>`.

### `TORCH_CUDA_ARCH_LIST` (default: auto)

Standard PyTorch variable; overrides the compute architectures the extension is built for. When
unset, ExLlamaV3 derives the list from the GPUs present in the system, so building the extension
(JIT or setup.py) on a machine with no visible GPU requires it.

## `EXL3_DSA_DEBUG_BOUNDS`

When set to `1`, the JIT DSA attention/indexer kernels compile with device-side bounds
asserts on every block-table page read and gathered pool index, and the DSA module range-
checks block-table contents on the host each forward. A violation traps at the faulting
kernel with the kernel name, source line and bad index instead of corrupting memory or
faulting asynchronously downstream. Debug tool for paged-pool issues; significant JIT
overhead (forces Triton debug mode globally), leave unset in production. AOT/BC graph
kernels are unaffected (compiled with asserts off).

## Quantization

### `EXL3_QT_OPTIMIZED`

On ROCm gfx1201 and CUDA (sm_80+), leaving this variable unset enables the grouped kernels for
256-weight integer tiles. Either override (`0` or `1`) bypasses them and selects one of the two
original implementations.

Forces the quantizer's dense trellis specializations (`quantize_tiles_optimized.cuh`) on (`1`) or
off (`0`) regardless of the per-architecture dispatch (on for every K on sm_120; per K and codebook
on Ada and Ampere where measured faster; the original kernels elsewhere). For experiments only: the
choice also sizes the quantizer's scratch buffers.

On ROCm gfx1201 the alternating half-integer quantizer uses a separate kernel by default.
Setting this variable to either `0` or `1` selects the generic half-integer kernel. On CUDA
(sm_80+), the shared-memory half-integer specialization is enabled by default and `0` selects
the generic kernel.
