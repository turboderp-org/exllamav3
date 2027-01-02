#include <cuda_fp16.h>

#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "stloader.h"
#include "cuda_host.h"
#include "hadamard.h"
#include "rtc_kernel.h"

#include "norm.cuh"
#include "hgemm.cuh"
#include "turing/fa75.cuh"
#include "rope.cuh"
#include "activation.cuh"
#include "softcap.cuh"
#include "sparse_head.cuh"
#include "routing.cuh"
#include "gdn.cuh"
#include "add.cuh"
#include "dflash2.cuh"
#include "attn_res.cuh"
#include "markov_head.cuh"

#include "quant/quantize.cuh"
#include "quant/pack.cuh"
#include "quant/reconstruct.cuh"
#include "quant/hadamard.cuh"
#include "quant/exl3_gemm.cuh"
#include "quant/exl3_gemv.cuh"
#include "quant/exl3_gemv_int8.cuh"
#include "quant/frac.cuh"
#include "cpu/moe_mul1.h"
#include "cpu/moe_handoff.h"
#include "quant/exl3_kernel_map.cuh"
#include "quant/util.cuh"
#include "quant/exl3_devctx.cuh"
#include "quant/exl3_moe.cuh"
#include "quant/exl3_moe_coop.cuh"

#include "generator/strings.h"
#include "generator/staging.h"
#include "generator/loop_detect.h"
#include "generator/sampling_basic.cuh"
#include "generator/sampling_extra.cuh"
#include "generator/gumbel.cuh"
#include "generator/sampling_fused.cuh"
#include "generator/rep_pen.cuh"
#include "generator/dry.cuh"
#include "moe_unswizzle.cuh"
#include "generator/cache.cuh"

#include "cache/q_cache.cuh"

#include "histogram.cuh"

#include "parallel/context.cuh"
#include "parallel/broadcast.cuh"
#include "parallel/barrier.cuh"
#include "parallel/gather.cuh"
#include "parallel/all_reduce.cuh"

#include "libtorch/gated_delta_net.h"
#include "libtorch/attention.h"
#include "libtorch/shared_kv_attention.h"
#include "libtorch/mla_attention.h"
#include "libtorch/linear.h"
#include "libtorch/gated_rmsnorm.h"
#include "libtorch/attn_residual.h"
#include "libtorch/mlp.h"
#include "libtorch/blocksparse_mlp.h"
#include "libtorch/dsv4_compressor.h"
#include "libtorch/dsv4_attn.h"
#include "dsv4_compress.cuh"
#include "dsv4_pool_quant.cuh"
#include "dsa_topk.cuh"
#include "hc_mix.cuh"
#include "dequant_blocks.cuh"
#include "ple.cuh"
#include "ngram.cuh"

#include "attention.cuh"

#include "sam.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    // Optional kernel families; Python checks these before taking a path that needs them. hgemm_f16acc is left
    // out of ROCm builds (util/cuda_flags.py, HIP_EXCLUDED_SOURCES) with its bindings below: it serves GeForce
    // parts, whose fp32-accumulate MMA runs at half rate, while RDNA's hgemm goes through the WMMA GEMM
#if defined(USE_ROCM)
    const bool cuda_only = false;
    const bool rocm_only = true;
#else
    const bool cuda_only = true;
    const bool rocm_only = false;
#endif
    m.attr("HAS_GR_MIX_TILED") = true;          // gr_mix_tiled, gr_mix_tiled_slices
    m.attr("HAS_GR_MIX_CUDA") = cuda_only;      // gr_mix_norm_apply, gr_mix_silu_post, gr_mix_gate_upx (CUDA sm_80+)
    m.attr("HAS_GR_MIX_ROCM") = rocm_only;      // same three entry points, RDNA wave32 WMMA prefill path (EXL3_GR_PREFILL_MMA)
    m.attr("HAS_DET_GEMM") = true;              // routing_gemm_det, det_quant_weight, det_math_test
    m.attr("HAS_HGEMM_F16ACC") = cuda_only;     // hgemm_f16acc, hgemm_f16acc_status, hgemm_ragged
    m.attr("HAS_INT8_PREFILL") = true;          // reconstruct_int8_slice, had_r_128_quant_int8, igemm_recon, igemm_had_dequant, had_r_128_dequant_int32
    m.attr("HAS_DFLASH2") = true;               // dflash2_dynconv, dflash2_selector_walk, dflash2_topk

    m.def("stloader_read", &stloader_read, "stloader_read");
    m.def("stloader_open_file", &stloader_open_file, "stloader_open_file");
    m.def("stloader_close_file", &stloader_close_file, "stloader_close_file");
    py::class_<TensorLoadJob>(m, "TensorLoadJob")
        .def(py::init<std::vector<uintptr_t>, size_t, size_t, uintptr_t, size_t, bool, bool, bool, int>());
    m.def("stloader_deferred_cpu", &stloader_deferred_cpu, py::arg("jobs"));
    m.def("stloader_deferred_cuda", &stloader_deferred_cuda, py::arg("jobs"), py::arg("max_chunk_size"));
    m.def("stloader_deferred_batch", &stloader_deferred_batch, py::arg("file_handles"), py::arg("loads"), py::arg("max_chunk_size"));

    m.def("cuda_host_register", &cuda_host_register, py::arg("ptr"), py::arg("nbytes"), py::arg("flags"));
    m.def("cuda_host_unregister", &cuda_host_unregister, py::arg("ptr"));
    m.def("cuda_host_get_device_pointer", &cuda_host_get_device_pointer, py::arg("ptr"));
    m.def("cuda_memcpy_async", &cuda_memcpy_async, py::arg("dst"), py::arg("src"), py::arg("nbytes"), py::arg("kind"));
    m.def("cuda_device_get_attribute", &cuda_device_get_attribute, py::arg("attr"), py::arg("device"));
    m.def("pinned_cuda_view", &pinned_cuda_view, py::arg("t"), py::arg("device"));

    m.def("rms_norm", &rms_norm, "rms_norm",
        py::arg("x"), py::arg("w"), py::arg("y"), py::arg("epsilon"),
        py::arg("constant_bias"), py::arg("constant_scale"), py::arg("span_heads"),
        py::arg("add_residual"), py::arg("w_groups") = 1);
    m.def("rms_norm_res_in", &rms_norm_res_in, "rms_norm_res_in");
    m.def("gated_rms_norm", &gated_rms_norm, "gated_rms_norm");
    m.def("softcap", &softcap, "softcap");
    m.def("sparse_head_argmax", &sparse_head_argmax, "sparse_head_argmax",
          py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(),
          py::arg("pre_scale") = 1.0f, py::arg("softcap") = 0.0f, py::arg("post_scale") = 1.0f,
          py::arg("w_scale") = py::none());

    m.def("routing_ds3_nogroup", &routing_ds3_nogroup, "routing_ds3_nogroup");
    m.def("routing_ds3_group", &routing_ds3_group, "routing_ds3_group",
          py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(),
          py::arg("bias_on_logits") = false);
    m.def("routing_gemv_f32", &routing_gemv_f32, "routing_gemv_f32");
    m.def("routing_ds3_nogroup_logits", &routing_ds3_nogroup_logits, "routing_ds3_nogroup_logits");
    m.def("routing_sel_norm", &routing_sel_norm, "routing_sel_norm");
    m.def("moe_split_map", &moe_split_map, "moe_split_map");
    m.def("moe_split_issue", &moe_split_issue, "moe_split_issue");
    m.def("moe_split_collect_add", &moe_split_collect_add, "moe_split_collect_add",
          py::arg(), py::arg(), py::arg(), py::arg(), py::arg(),
          py::arg("num_workers") = 1, py::arg("worker_stride_b") = 0, py::arg("accumulate") = true);
    m.def("dsv4_compress", &dsv4_compress, "dsv4_compress");
    m.def("dsv4_pool_quant_scatter", &dsv4_pool_quant_scatter, "dsv4_pool_quant_scatter");
    m.def("dsv4_ring_append", &dsv4_ring_append, "dsv4_ring_append");
    m.def("dsa_topk", &dsa_topk, "dsa_topk");
    m.def("dsa_topk_tile", &dsa_topk_tile, "dsa_topk_tile");
    m.def("dsa_topk_merge_tiles", &dsa_topk_merge_tiles, "dsa_topk_merge_tiles");
    m.def("hc_mix", &hc_mix, "hc_mix",
          py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(),
          py::arg(), py::arg(), py::arg(), py::arg(),
          py::arg("transpose_comb") = true);
    m.def("hc_mix_carry", &hc_mix_carry, "hc_mix_carry");
    m.def("hc_mix_nocomb", &hc_mix_nocomb, "hc_mix_nocomb");
    m.def("ple_gate", &ple_gate, "ple_gate");
    m.def("ple_forward_streams", &ple_forward_streams, "ple_forward_streams");
    m.def("ple_forward_streams_fused", &ple_forward_streams_fused, "ple_forward_streams_fused");
    m.def("ple_forward_streams_decode", &ple_forward_streams_decode, "ple_forward_streams_decode");
    m.def("ngram_hash_cpu", &ngram_hash_cpu, "ngram_hash_cpu");
    m.def("ngram_gather_cpu", &ngram_gather_cpu, "ngram_gather_cpu");
    m.def("ngram_gather_start_cpu", &ngram_gather_start_cpu, "ngram_gather_start_cpu");
    m.def("ngram_gather_wait_cpu", &ngram_gather_wait_cpu, "ngram_gather_wait_cpu");
    m.def("ngram_dequant", &ngram_dequant, "ngram_dequant");
    py::class_<NgramRowCache>(m, "NgramRowCache")
        .def(py::init<int64_t, int64_t, int64_t>(),
             py::arg("num_rows"), py::arg("row_bytes"), py::arg("budget_bytes"))
        .def("lookup", &NgramRowCache::lookup, py::arg("uids"), py::arg("out"))
        .def("commit", &NgramRowCache::commit,
             py::arg("miss_idx"), py::arg("miss_uids"), py::arg("miss_out"), py::arg("out") = c10::nullopt)
        .def("filter_uncached", &NgramRowCache::filter_uncached, py::arg("uids"))
        .def("clear", &NgramRowCache::clear)
        .def_property_readonly("cap", &NgramRowCache::cap)
        .def_property_readonly("row_bytes", &NgramRowCache::row_bytes)
        .def_property_readonly("direct", &NgramRowCache::direct)
        .def_property_readonly("cms_bytes", &NgramRowCache::cms_bytes)
        .def_property_readonly("total_bytes", &NgramRowCache::total_bytes)
        .def_property_readonly("hits", &NgramRowCache::hits)
        .def_property_readonly("misses", &NgramRowCache::misses);
    m.def("hc_head", &hc_head, "hc_head");
    m.def("hc_mix_fused", &hc_mix_fused, "hc_mix_fused",
          py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(),
          py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(),
          py::arg(), py::arg(), py::arg(), py::arg(), py::arg(),
          py::arg("transpose_comb") = true);
    m.def("dequant_blocks", &dequant_blocks, "dequant_blocks");
    m.def("hc_mix_num_chunks", &hc_mix_num_chunks, "hc_mix_num_chunks");
    m.def("hc_apply", &hc_apply, "hc_apply");
    m.def("gr_mix", &gr_mix, "gr_mix",
          py::arg("streams"), py::arg("wstreams"), py::arg("fn"), py::arg("upt"), py::arg("w"),
          py::arg("rms_eps"), py::arg("dots"), py::arg("post"), py::arg("mixed"),
          py::arg("y_prev") = py::none(), py::arg("post_prev") = py::none());
    m.def("gr_mix_tiled", &gr_mix_tiled, "gr_mix_tiled",
          py::arg("streams"), py::arg("w"), py::arg("proj_i8"), py::arg("proj_sb"),
          py::arg("up_i8"), py::arg("up_sb"), py::arg("rms_eps"), py::arg("M"),
          py::arg("dm_part"), py::arg("ss_part"), py::arg("rmr"),
          py::arg("t_i8"), py::arg("t_s"), py::arg("post"), py::arg("mixed"),
          py::arg("y_prev") = py::none(), py::arg("post_prev") = py::none());
    m.def("gr_mix_tiled_slices", &gr_mix_tiled_slices, "gr_mix_tiled_slices");
    m.def("gr_mix_norm_apply", &gr_mix_norm_apply, "gr_mix_norm_apply",
          py::arg("s3"), py::arg("y_prev"), py::arg("post_prev"),
          py::arg("w_h"), py::arg("xw_out"), py::arg("eps"));
    m.def("gr_mix_silu_post", &gr_mix_silu_post, "gr_mix_silu_post",
          py::arg("dm"), py::arg("t_out"), py::arg("post_out"), py::arg("H"));
    m.def("gr_mix_gate_upx", &gr_mix_gate_upx, "gr_mix_gate_upx",
          py::arg("t_in"), py::arg("upx_h"), py::arg("xw_in"), py::arg("mixed_out"));
    m.def("routing_std", &routing_std, "routing_std");
    m.def("routing_gemm_det", &routing_gemm_det, "routing_gemm_det");
    m.def("det_quant_weight", &det_quant_weight, "det_quant_weight");
    m.def("det_quant_upx", &det_quant_upx, "det_quant_upx");
    m.def("det_math_test", &det_math_test, "det_math_test");
    m.def("routing_std_logits", &routing_std_logits, "routing_std_logits",
          py::arg("scores"), py::arg("topk_indices"), py::arg("topk_weights"),
          py::arg("per_expert_scale"), py::arg("use_topk"), py::arg("bias") = c10::nullopt);

    m.def("had_paley", &had_paley, "had_paley");
    m.def("had_paley2", &had_paley2, "had_paley2");

    m.def("pg_init_context", &pg_init_context, "pg_init_context");
    m.def("pg_broadcast", &pg_broadcast, "pg_broadcast");
    m.def("pg_broadcast_ll", &pg_broadcast_ll, "pg_broadcast_ll");
    m.def("pg_barrier", &pg_barrier, "pg_barrier");
    m.def("pg_gather", &pg_gather, "pg_gather");
    m.def("pg_gather_small", &pg_gather_small, "pg_gather_small");
    m.def("pg_all_reduce", &pg_all_reduce, "pg_all_reduce");
    m.def("pg_all_reduce_cpu", &pg_all_reduce_cpu, "pg_all_reduce_cpu");
    m.def("pg_all_reduce_direct", &pg_all_reduce_direct, "pg_all_reduce_direct");
    m.def("pg_all_reduce_direct_resid_rmsnorm", &pg_all_reduce_direct_resid_rmsnorm, "pg_all_reduce_direct_resid_rmsnorm");
    m.def("run_cpu_reduce_jobs", &run_cpu_reduce_jobs, "run_cpu_reduce_jobs");
    m.def("end_cpu_reduce_jobs", &end_cpu_reduce_jobs, "end_cpu_reduce_jobs");

    m.def("quantize_tiles", &quantize_tiles, "quantize_tiles");
    m.def("quantize_tiles_scratch", &quantize_tiles_scratch, "quantize_tiles_scratch");
    m.def("quantize_tiles_frac_scratch", &quantize_tiles_frac_scratch, "quantize_tiles_frac_scratch");
    m.def("quantize_tiles_frac", &quantize_tiles_frac, "quantize_tiles_frac");
    m.def("ldlq_run", &ldlq_run, "ldlq_run");
    m.def("test_distribution", &test_distribution, "test_distribution");
    m.def("decode", &decode, "decode");
    m.def("pack_trellis", &pack_trellis, "pack_trellis");
    m.def("unpack_trellis", &unpack_trellis, "unpack_trellis");
    m.def("pack_trellis_frac", &pack_trellis_frac, "pack_trellis_frac");
    m.def("unpack_trellis_frac", &unpack_trellis_frac, "unpack_trellis_frac");
    m.def("pack_signs", &pack_signs, "pack_signs");
    m.def("reconstruct", &reconstruct, "reconstruct");
    m.def("reconstruct_had_slice", &reconstruct_had_slice, "reconstruct_had_slice");
    m.def("reconstruct_had_batch", &reconstruct_had_batch, "reconstruct_had_batch");
    m.def("reconstruct_batch", &reconstruct_batch, "reconstruct_batch");
    m.def("reconstruct_slice", &reconstruct_slice, "reconstruct_slice");
    m.def("had_r_128", &had_r_128, "had_r_128");
    m.def("had_r_128_batch", &had_r_128_batch, "had_r_128_batch");
    m.def("exl3_gemm", &exl3_gemm, "exl3_gemm");
    m.def("exl3_gemv", &exl3_gemv, "exl3_gemv");
    m.def("exl3_gemm_list_backends", &exl3_gemm_list_backends, "exl3_gemm_list_backends");
    m.def("exl3_gemm_run_backend", &exl3_gemm_run_backend, "exl3_gemm_run_backend");
    m.def("exl3_gemm_test_graph_replay", &exl3_gemm_test_graph_replay, "exl3_gemm_test_graph_replay");
    m.def("exl3_gemm_num_kernel_shapes", &exl3_gemm_num_kernel_shapes, "exl3_gemm_num_kernel_shapes");
    m.def("exl3_gemm_shape_compat", &exl3_gemm_shape_compat, "exl3_gemm_shape_compat",
          py::arg("shape_idx"), py::arg("size_m"), py::arg("size_k"), py::arg("size_n"), py::arg("bits"), py::arg("half_k") = false);
    m.def("g_get_cc", &g_get_cc, "g_get_cc");
    m.def("g_get_num_sms", &g_get_num_sms, "g_get_num_sms");
    m.def("g_get_smem_max", &g_get_smem_max, "g_get_smem_max");
    m.def("exl3_gemv_int8_max_k", &exl3_gemv_int8_max_k, "exl3_gemv_int8_max_k");
    m.def("exl3_moe_cpu_make_layer", &exl3_moe_cpu_make_layer, "exl3_moe_cpu_make_layer");
    m.def("exl3_moe_cpu_free_layer", &exl3_moe_cpu_free_layer, "exl3_moe_cpu_free_layer");
    m.def("exl3_moe_cpu_forward", &exl3_moe_cpu_forward, "exl3_moe_cpu_forward",
          py::call_guard<py::gil_scoped_release>());
    m.def("exl3_moe_cpu_has_avx2", &exl3_moe_cpu_has_avx2, "exl3_moe_cpu_has_avx2");
    m.def("exl3_moe_flag_write", &exl3_moe_flag_write, "exl3_moe_flag_write");
    m.def("exl3_moe_flag_wait", &exl3_moe_flag_wait, "exl3_moe_flag_wait");
    m.def("exl3_moe_split_issue_fused", &exl3_moe_split_issue_fused, "exl3_moe_split_issue_fused",
          py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(),
          py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(),
          py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(),
          py::arg("num_workers") = 1, py::arg("ext_offset") = 0);
    m.def("exl3_moe_split_collect_fused", &exl3_moe_split_collect_fused, "exl3_moe_split_collect_fused",
          py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(),
          py::arg("num_workers") = 1, py::arg("worker_stride_b") = 0);
    m.def("moe_unswizzle_trellis", &moe_unswizzle_trellis, "moe_unswizzle_trellis",
          py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(),
          py::arg("group") = 0, py::arg("planar") = 0);
    m.def("moe_unswizzle_trellis_nsplit", &moe_unswizzle_trellis_nsplit, "moe_unswizzle_trellis_nsplit");
    m.def("exl3_moe_cpu_set_memops", &exl3_moe_cpu_set_memops, "exl3_moe_cpu_set_memops");
    m.def("exl3_moe_cpu_set_prof", &exl3_moe_cpu_set_prof, "exl3_moe_cpu_set_prof");
    m.def("exl3_moe_cpu_pool_stress", &exl3_moe_cpu_pool_stress, "exl3_moe_cpu_pool_stress");
    m.def("exl3_moe_cpu_core_order", &exl3_moe_cpu_core_order, "exl3_moe_cpu_core_order");
    m.def("exl3_moe_cpu_set_core_order", &exl3_moe_cpu_set_core_order, "exl3_moe_cpu_set_core_order");
    m.def("exl3_moe_cpu_pool_pin_siblings", &exl3_moe_cpu_pool_pin_siblings, "exl3_moe_cpu_pool_pin_siblings");
    m.def("exl3_moe_cpu_worker_run", &exl3_moe_cpu_worker_run, "exl3_moe_cpu_worker_run",
          py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(),
          py::arg(), py::arg(), py::arg(), py::arg(), py::arg(),
          py::arg("worker_idx") = 0, py::arg("num_workers") = 1, py::arg("ext_offset") = 0,
          py::call_guard<py::gil_scoped_release>());
    m.def("exl3_moe_cpu_has_avx512_bw", &exl3_moe_cpu_has_avx512_bw, "exl3_moe_cpu_has_avx512_bw");
    m.def("exl3_moe_cpu_has_avx512_vnni", &exl3_moe_cpu_has_avx512_vnni, "exl3_moe_cpu_has_avx512_vnni");
    m.def("exl3_moe_cpu_has_avx512_vbmi", &exl3_moe_cpu_has_avx512_vbmi, "exl3_moe_cpu_has_avx512_vbmi");
    m.def("exl3_moe_cpu_active_tier", &exl3_moe_cpu_active_tier, "exl3_moe_cpu_active_tier");
    m.def("exl3_moe_cpu_active_tier_display", &exl3_moe_cpu_active_tier_display, "exl3_moe_cpu_active_tier_display");
    m.def("exl3_moe_cpu_supported_tiers", &exl3_moe_cpu_supported_tiers, "exl3_moe_cpu_supported_tiers");
    m.def("exl3_moe_cpu_select_tier", &exl3_moe_cpu_select_tier, "exl3_moe_cpu_select_tier");
    m.def("exl3_moe_cpu_benchmark_tiers", &exl3_moe_cpu_benchmark_tiers, "exl3_moe_cpu_benchmark_tiers",
          py::arg("threads"), py::arg("k") = 2048, py::arg("n") = 1024, py::arg("K") = 4.0,
          py::arg("swizzled") = true, py::arg("select_best") = true,
          py::call_guard<py::gil_scoped_release>());
    m.def("exl3_moe_cpu_swizzle_group", &exl3_moe_cpu_swizzle_group, "exl3_moe_cpu_swizzle_group");
    m.def("exl3_moe_cpu_planar_layout", &exl3_moe_cpu_planar_layout, "exl3_moe_cpu_planar_layout");
    m.def("exl3_mgemm", &exl3_mgemm, "exl3_mgemm",
          py::arg("A"), py::arg("B"), py::arg("C"), py::arg("suh"), py::arg("A_had"), py::arg("svh"),
          py::arg("indices"), py::arg("weights"), py::arg("K"), py::arg("force_shape_idx"), py::arg("mcg"),
          py::arg("mul1"), py::arg("min_index"), py::arg("max_index"), py::arg("force_num_sms"),
          py::arg("num_tokens") = 1, py::arg("size_n_list") = py::none(), py::arg("c_ptrs") = py::none(),
          py::arg("n_stride_list") = py::none(), py::arg("had_src_list") = py::none(), py::arg("num_had_src") = 0,
          py::arg("n_div") = 0);
    m.def("hgemm", &hgemm, "hgemm");
    m.def("hgemm_batched", &hgemm_batched, "hgemm_batched");
    m.def("hgemm_recon", &hgemm_recon, "hgemm_recon");
    m.def("igemm_recon", &igemm_recon, "igemm_recon");
    m.def("igemm_had_dequant", &igemm_had_dequant, "igemm_had_dequant");
    m.def("reconstruct_int8_slice", &reconstruct_int8_slice, "reconstruct_int8_slice");
    m.def("had_r_128_quant_int8", &had_r_128_quant_int8, "had_r_128_quant_int8");
    m.def("act_mul_had_r_128_quant_int8", &act_mul_had_r_128_quant_int8, "act_mul_had_r_128_quant_int8");
    m.def("had_r_128_dequant_int32", &had_r_128_dequant_int32, "had_r_128_dequant_int32");
#if !defined(USE_ROCM)
    m.def("hgemm_ragged", &hgemm_ragged, "hgemm_ragged");
    m.def("hgemm_f16acc", &hgemm_f16acc, "hgemm_f16acc");
    m.def("hgemm_f16acc_status", &hgemm_f16acc_status, "hgemm_f16acc_status");
    m.def("fa75_fwd", &fa75_fwd, "fa75_fwd");
    m.def("fa75_fwd_slice", &fa75_fwd_slice, "fa75_fwd_slice");
#endif
    m.def("rope", &rope, "rope");
    m.def("gen_mrope_pos_ids", &gen_mrope_pos_ids, "gen_mrope_pos_ids");
    m.def("silu_mul", &silu_mul, "silu_mul");
    m.def("silu_oai_mul", &silu_oai_mul, "silu_oai_mul");
    m.def("softcap_swiglu_mul", &softcap_swiglu_mul, "softcap_swiglu_mul");
    m.def("attn_res_mix", &attn_res_mix, "attn_res_mix");
    m.def("attn_res_mix2", &attn_res_mix2, "attn_res_mix2",
          py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(),
          py::arg("rms0") = c10::nullopt, py::arg("rms1") = c10::nullopt, py::arg("rms_eps") = 0.0f);
    m.def("attn_res_gate", &attn_res_gate, "attn_res_gate",
          py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(),
          py::arg("dvec") = c10::nullopt, py::arg("blend") = c10::nullopt,
          py::arg("rms_a") = c10::nullopt, py::arg("rms_m") = c10::nullopt);
    m.def("attn_res_apply", &attn_res_apply, "attn_res_apply");
    m.def("markov_head_step", &markov_head_step, "markov_head_step");
    m.def("markov_head_walk", &markov_head_walk, "markov_head_walk",
          py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(),
          py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(),
          py::arg("sh_w_scale") = py::none());
    m.def("row_proj", &row_proj, "row_proj");
    m.def("head_clip", &head_clip, "head_clip",
          py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg("log_alpha") = 0.0f,
          py::arg("log_floor") = 0.0f);
    m.def("gelu_mul", &gelu_mul, "gelu_mul");
    m.def("relu2_mul", &relu2_mul, "relu2_mul");
    m.def("clamped_relu2_mul", &clamped_relu2_mul, "clamped_relu2_mul");
    m.def("relu_mul", &relu_mul, "relu_mul");
    m.def("xielu", &xielu, "xielu");
    m.def("add_sigmoid_gate", &add_sigmoid_gate, "add_sigmoid_gate");
    m.def("mul_sigmoid_", &mul_sigmoid_, "mul_sigmoid_");
    m.def("deinterleave_qg", &deinterleave_qg, "deinterleave_qg");
    m.def("mul_sigmoid_broadcast_", &mul_sigmoid_broadcast_, "mul_sigmoid_broadcast_");
    m.def("mul_softplus_broadcast_", &mul_softplus_broadcast_, "mul_softplus_broadcast_");
    m.def("add_sigmoid_gate_proj", &add_sigmoid_gate_proj, "add_sigmoid_gate_proj");
    m.def("add", &add, "add");

    m.def("gated_delta_net_fused_op", &gated_delta_net_fused_op, "gated_delta_net_fused_op");
    m.def("gated_delta_net_fused_op_2", &gated_delta_net_fused_op_2, "gated_delta_net_fused_op_2");
    m.def("gdp_ba_gate_op", &gdp_ba_gate_op, "gdp_ba_gate_op");
    m.def("gdp_expand_conv", &gdp_expand_conv, "gdp_expand_conv");
    m.def("gdp_expand_qkv", &gdp_expand_qkv, "gdp_expand_qkv");
    m.def("cuda_recurrent_gated_delta_rule", &cuda_recurrent_gated_delta_rule, "cuda_recurrent_gated_delta_rule",
          py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(),
          py::arg("slots"), py::arg("history"), py::arg("slots_in") = py::none());
    m.def("mamba2_dt_op", &mamba2_dt_op, "mamba2_dt_op");
    m.def("cuda_recurrent_mamba2", &cuda_recurrent_mamba2, "cuda_recurrent_mamba2",
          py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(),
          py::arg("slots"), py::arg("history"), py::arg("slots_in") = py::none());
    m.def("cuda_causal_conv1d_update", &cuda_causal_conv1d_update, "cuda_causal_conv1d_update",
          py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg("activation"), py::arg("history"),
          py::arg("incremental") = false, py::arg("dyn") = py::none(), py::arg("token_major") = false,
          py::arg("state_offset") = 0);
    m.def("causal_conv1d_into_stack", &causal_conv1d_into_stack, "causal_conv1d_into_stack",
          py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg("push_slot"), py::arg("state_offset") = 0);
    m.def("gdn_ba_gemv", &gdn_ba_gemv, "gdn_ba_gemv");
    m.def("gdn_lowrank_gemv_f", [](const at::Tensor& x, const at::Tensor& w_t, at::Tensor& y)
        { gdn_lowrank_gemv_f_gr(x, w_t, y, nullptr); }, "gdn_lowrank_gemv_f");
    m.def("kda_gate_op", [](const at::Tensor& qkv, const at::Tensor& b, const at::Tensor& f,
                            const at::Tensor& dt_bias, const at::Tensor& a_log,
                            at::Tensor& mixed_qkv, at::Tensor& beta, at::Tensor& g,
                            float lower_bound, float beta_scale)
        { kda_gate_op_gr(qkv, b, f, dt_bias, a_log, mixed_qkv, beta, g, lower_bound, beta_scale, nullptr); },
        "kda_gate_op");

    py::class_<ConvRewindJob>(m, "ConvRewindJob")
        .def(py::init<uintptr_t, uintptr_t, int, int, int>());
    py::class_<ScanReplayJob>(m, "ScanReplayJob")
        .def(py::init<uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, int, int>(),
             py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg("prefix"), py::arg("tstride") = 1);
    m.def("batched_conv_rewind", &batched_conv_rewind, py::arg("jobs"), py::arg("device_index"));
    py::class_<RewindLayer>(m, "RewindLayer")
        .def(py::init([](int device_index, uintptr_t conv, int conv_cols, int conv_k, uintptr_t qkv, uintptr_t g, uintptr_t beta,
                         int qkv_dim, int g_dim, uintptr_t state, uintptr_t D, int kind, int num_k_heads, int num_v_heads,
                         int k_head_dim, int v_head_dim, bool state_half, int step_qkv_dim, int steps_per_token)
            { return RewindLayer{device_index, conv, conv_cols, conv_k, qkv, g, beta, qkv_dim, g_dim, state, D, kind,
                                 num_k_heads, num_v_heads, k_head_dim, v_head_dim, state_half,
                                 step_qkv_dim, steps_per_token}; }),
            py::kw_only(), py::arg("device_index"), py::arg("conv"), py::arg("conv_cols"), py::arg("conv_k"), py::arg("qkv"),
            py::arg("g"), py::arg("beta"), py::arg("qkv_dim"), py::arg("g_dim"), py::arg("state"), py::arg("D"),
            py::arg("kind"), py::arg("num_k_heads"), py::arg("num_v_heads"), py::arg("k_head_dim"),
            py::arg("v_head_dim"), py::arg("state_half"),
            py::arg("step_qkv_dim") = 0, py::arg("steps_per_token") = 1);
    m.def("rewind_recurrent_layers", &rewind_recurrent_layers, "rewind_recurrent_layers");
    m.def("batched_scan_replay", &batched_scan_replay, py::arg("jobs"), py::arg("device_index"), py::arg("kind"),
          py::arg("num_k_heads"), py::arg("num_v_heads"), py::arg("k_head_dim"), py::arg("v_head_dim"),
          py::arg("state_half") = false);

    m.def("argmax_sample", &argmax_sample, "argmax_sample");
    m.def("gumbel_sample", &gumbel_sample, "gumbel_sample");
    m.def("gumbel_noise_f16", &gumbel_noise_f16, "gumbel_noise_f16");
    m.def("gumbel_noise_f32", &gumbel_noise_f32, "gumbel_noise_f32");
    m.def("gumbel_noise_log", &gumbel_noise_log, "gumbel_noise_log");
    m.def("fused_sampler", &fused_sampler, "fused_sampler",
          py::arg("logits"), py::arg("logit_mask"), py::arg("logit_bitmask"), py::arg("out"),
          py::arg("workspace"), py::arg("size"), py::arg("inv_temp"), py::arg("minp_log"),
          py::arg("random"), py::arg("mode"), py::arg("filters"), py::arg("top_k"),
          py::arg("top_p"), py::arg("inv_temp_filter"), py::arg("histogram"),
          py::arg("n_sigma") = 0.0f);
    m.def("fused_rejection_verify", &fused_rejection_verify, "fused_rejection_verify",
          py::arg("logits"), py::arg("logit_mask"), py::arg("logit_bitmask"),
          py::arg("draft_ids"), py::arg("draft_cands"), py::arg("draft_probs"),
          py::arg("out"), py::arg("workspace"), py::arg("rej_ctrl"), py::arg("size"),
          py::arg("inv_temp"), py::arg("minp_log"), py::arg("random"), py::arg("mode"),
          py::arg("filters"), py::arg("top_k"), py::arg("top_p"), py::arg("inv_temp_filter"),
          py::arg("histogram"), py::arg("n_sigma") = 0.0f);
    m.def("draft_topk_sample", &draft_topk_sample, "draft_topk_sample");
    m.def("apply_logit_bitmask", &apply_logit_bitmask, "apply_logit_bitmask");
    m.attr("FUSED_SAMPLER_MAX_BLOCKS") = FUSED_SAMPLER_MAX_BLOCKS;
    m.attr("FUSED_SAMPLER_HIST_STRIDE") = FUSED_SAMPLER_HIST_STRIDE;
    m.attr("FUSED_SAMPLER_REJ_CTRL_BYTES") = FUSED_SAMPLER_REJ_CTRL_BYTES;
    m.attr("FUSED_SAMPLER_F_NSIGMA") = FUSED_SAMPLER_F_NSIGMA;
    m.def("apply_rep_pens", &apply_rep_pens, "apply_rep_pens");
    m.def("dry_penalty", &dry_penalty, "dry_penalty");
    m.def("apply_pres_freq_pens", &apply_pres_freq_pens, "apply_pres_freq_pens");
    m.def("adaptivep_gumbel_noise_f32", &adaptivep_gumbel_noise_f32, "adaptivep_gumbel_noise_f32");
    m.def("top_n_sigma", &top_n_sigma, "top_n_sigma");

    m.def("dflash2_dynconv", &dflash2_dynconv, "dflash2_dynconv");
    m.def("dflash2_selector_walk", &dflash2_selector_walk, "dflash2_selector_walk",
          py::arg("unary"), py::arg("cands"), py::arg("gate"), py::arg("pred_cb"), py::arg("succ_cb"),
          py::arg("anchor"), py::arg("out"), py::arg("conf"),
          py::arg("inv_temp") = py::none(), py::arg("minp_log") = py::none(),
          py::arg("out_probs") = py::none(), py::arg("seed") = 0);
    m.def("dflash2_topk", &dflash2_topk, "dflash2_topk");
    m.def("cache_rotate", &cache_rotate, "cache_rotate");
    m.def("dspark_write_rows", &dspark_write_rows, "dspark_write_rows");
    m.def("paged_kv_cache_update", &paged_kv_cache_update, "paged_kv_cache_update");

    m.def("partial_strings_match", &partial_strings_match, "partial_strings_match");
    m.def("generator_stage_decode", &generator_stage_decode, "generator_stage_decode");
    m.def("count_match_tensor", &count_match_tensor, "count_match_tensor");

    m.def("quant_cache_cont", &quant_cache_cont, "quant_cache_cont");
    m.def("dequant_cache_cont", &dequant_cache_cont, "dequant_cache_cont");
    m.def("quant_cache_paged", &quant_cache_paged, "quant_cache_paged");
    m.def("dequant_cache_paged", &dequant_cache_paged, "dequant_cache_paged");
    m.def("dequant_cache_paged_window", &dequant_cache_paged_window, "dequant_cache_paged_window");

    m.def("count_inf_nan", &count_inf_nan, "count_inf_nan");
    m.def("count_inf_nan_rows", &count_inf_nan_rows, "count_inf_nan_rows",
          py::arg("x"), py::arg("inf_nan"),
          py::arg("row_finite") = py::none(), py::arg("bad_rows") = py::none(),
          py::arg("zero_bad_inplace") = false);
    m.def("syrk_packed_add", &syrk_packed_add, "syrk_packed_add");
    m.def("moe_capture_experts", &moe_capture_experts, "moe_capture_experts",
          py::arg("x"), py::arg("ups"), py::arg("gates"),
          py::arg("act_id"), py::arg("act_limit"), py::arg("act_limit2"), py::arg("interm_fp32"),
          py::arg("down_H"), py::arg("down_inf_nan"), py::arg("down_bad_rows"),
          py::arg("tok_all"), py::arg("r_counts"), py::arg("g_routed"), py::arg("u_routed"),
          py::arg("downs") = std::vector<std::shared_ptr<BC_LinearFP16>>{},
          py::arg("routed_out") = c10::nullopt, py::arg("routed_w_all") = c10::nullopt,
          py::arg("up_packed") = std::vector<at::Tensor>{},
          py::arg("up_scales") = std::vector<c10::optional<at::Tensor>>{},
          py::arg("up_biases") = std::vector<c10::optional<at::Tensor>>{},
          py::arg("gate_packed") = std::vector<at::Tensor>{},
          py::arg("gate_scales") = std::vector<c10::optional<at::Tensor>>{},
          py::arg("gate_biases") = std::vector<c10::optional<at::Tensor>>{},
          py::arg("down_packed") = std::vector<at::Tensor>{},
          py::arg("down_scales") = std::vector<c10::optional<at::Tensor>>{},
          py::arg("down_biases") = std::vector<c10::optional<at::Tensor>>{},
          py::arg("up_meta") = std::vector<int64_t>{}, py::arg("up_gs") = 1.0,
          py::arg("down_meta") = std::vector<int64_t>{}, py::arg("down_gs") = 1.0,
          py::arg("interm_dim") = 0);
    m.def("histogram", &histogram, "histogram");

    m.def("blocksparse_mlp_routing", &blocksparse_mlp_routing, "blocksparse_mlp_routing");
    m.def("exl3_moe_max_concurrency", &exl3_moe_max_concurrency, "exl3_moe_max_concurrency");
    m.def("exl3_moe", &exl3_moe, "exl3_moe");
    m.def("exl3_moe_gather", &exl3_moe_gather, "exl3_moe_gather");
    m.def("exl3_moe_rows", &exl3_moe_rows, "exl3_moe_rows",
          py::arg("x"), py::arg("token_sorted"), py::arg("seg_start"), py::arg("seg_count"),
          py::arg("out"), py::arg("cmax") = 0);
    m.def("exl3_moe_coop", &exl3_moe_coop, "exl3_moe_coop");

    m.def("bighead_attn", &bighead_attn, "bighead_attn");
    m.def("bighead_attn_paged", &bighead_attn_paged, "bighead_attn_paged");
    m.def("bighead_attn_workspace_size", &bighead_attn_workspace_size, "bighead_attn_workspace_size");

    py::class_<RTCKernel, std::shared_ptr<RTCKernel>>(m, "RTCKernel")
        .def(py::init<py::bytes, std::string, int, int, int, int>(),
             py::arg("image"), py::arg("name"),
             py::arg("block_x"), py::arg("block_y") = 1, py::arg("block_z") = 1,
             py::arg("shared_bytes") = 0)
        .def("launch", &RTCKernel::launch_py,
             py::arg("grid"), py::arg("args"), py::arg("shared_bytes") = -1)
        .def("max_active_blocks_per_sm", &RTCKernel::max_active_blocks_per_sm,
             py::arg("shared_bytes") = -1)
        .def_readonly("name", &RTCKernel::name)
        .def_readonly("block_x", &RTCKernel::block_x)
        .def_readonly("block_y", &RTCKernel::block_y)
        .def_readonly("block_z", &RTCKernel::block_z)
        .def_readonly("shared_bytes", &RTCKernel::shared_bytes);
    m.def("rtc_get_or_compile", &rtc_get_or_compile,
          py::arg("device_id"), py::arg("cache_key"), py::arg("source_paths"), py::arg("entry_name"),
          py::arg("defines"), py::arg("options"),
          py::arg("block_x"), py::arg("block_y") = 1, py::arg("block_z") = 1,
          py::arg("shared_bytes") = 0);
    m.def("rtc_clear_cpp_cache", &rtc_clear_cpp_cache);
    m.def("rtc_cpp_cache_size", &rtc_cpp_cache_size);
    m.def("rtc_test_graph_replay", &rtc_test_graph_replay,
          py::arg("kernel"), py::arg("grid"), py::arg("init_args"), py::arg("replay_args"),
          py::arg("patch_indices"), py::arg("shared_bytes") = -1);

    #include "libtorch/linear_bc.h"
    #include "libtorch/gated_delta_net_bc.h"
    #include "libtorch/attention_bc.h"
    #include "libtorch/shared_kv_attention_bc.h"
    #include "libtorch/mla_attention_bc.h"
    #include "libtorch/gated_rmsnorm_bc.h"
    #include "libtorch/attn_residual_bc.h"
    #include "libtorch/mlp_bc.h"
    #include "libtorch/blocksparse_mlp_bc.h"
    #include "libtorch/dsv4_compressor_bc.h"
    #include "libtorch/dsv4_attn_bc.h"
    #include "sam_bc.h"

    py::class_<BC_LoopDetector, std::shared_ptr<BC_LoopDetector>>(m, "BC_LoopDetector")
        .def(py::init<int, int, int, int, int, int, double, int, int, double, double, int, double, int, int>(),
             py::arg("k") = 6,
             py::arg("max_period") = 32768,
             py::arg("min_reps") = 8,
             py::arg("min_len") = 8192,
             py::arg("exact_reps") = 4,
             py::arg("exact_len") = 1024,
             py::arg("tol") = 0.05,
             py::arg("gap") = 24,
             py::arg("max_mult") = 3,
             py::arg("min_frac") = 0.5,
             py::arg("min_recent") = 0.75,
             py::arg("lowdiv_len") = 2400,
             py::arg("prompt_frac") = 0.25,
             py::arg("max_runs") = 8,
             py::arg("ways_pos") = 4)
        .def("reset", &BC_LoopDetector::reset)
        .def("prime_tensor", &BC_LoopDetector::prime_tensor)
        .def("prime_list", &BC_LoopDetector::prime_list)
        .def("feed", &BC_LoopDetector::feed)
        .def("feed_many_tensor", &BC_LoopDetector::feed_many_tensor)
        .def("feed_many_list", &BC_LoopDetector::feed_many_list)
        .def("detected", &BC_LoopDetector::detected)
        .def("primed", &BC_LoopDetector::primed)
        .def("table_bytes", &BC_LoopDetector::table_bytes)
        .def("bloom_bytes", &BC_LoopDetector::bloom_bytes)
        .def_readonly("t", &BC_LoopDetector::t)
        .def_readonly("detected_at", &BC_LoopDetector::detected_at)
        .def_readonly("period", &BC_LoopDetector::period);
}
