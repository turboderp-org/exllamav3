#pragma once

// Getters for the pipelined-mainloop MoE kernels (exl3_moe_kernel<..., PIPE = true>).
// Defined next to the CUDA-named getters in quant/comp_units/exl3_moe_inst_*.cu (ROCm arm);
// include after quant/comp_units/exl3_moe_instances.cuh (for fp_exl3_moe_kernel).

#define EXL3_MOE_DECLARE_PIPE_GETTERS(K) \
    fp_exl3_moe_kernel exl3_moe_kernel_k##K##_n128_cb1_pipe(); \
    fp_exl3_moe_kernel exl3_moe_kernel_k##K##_n256_cb1_pipe(); \
    fp_exl3_moe_kernel exl3_moe_kernel_k##K##_n128_cb2_pipe(); \
    fp_exl3_moe_kernel exl3_moe_kernel_k##K##_n256_cb2_pipe(); \

EXL3_MOE_DECLARE_PIPE_GETTERS(0);
EXL3_MOE_DECLARE_PIPE_GETTERS(1);
EXL3_MOE_DECLARE_PIPE_GETTERS(2);
EXL3_MOE_DECLARE_PIPE_GETTERS(3);
EXL3_MOE_DECLARE_PIPE_GETTERS(4);
EXL3_MOE_DECLARE_PIPE_GETTERS(5);
EXL3_MOE_DECLARE_PIPE_GETTERS(6);
EXL3_MOE_DECLARE_PIPE_GETTERS(7);
EXL3_MOE_DECLARE_PIPE_GETTERS(8);

// OPT pipelined instances (EXL3_ROCM_MOE_PIPE_OPT): wide 80 / 96 / 128-row tiles and double-buffered
// B staging in 32 KB LDS. N = 128 uniform integer rates only (N = 256 and half-integer rates keep
// the plain pipe instances)
#define EXL3_MOE_DECLARE_PIPE_OPT_GETTERS(K) \
    fp_exl3_moe_kernel exl3_moe_kernel_k##K##_n128_cb1_pipe_opt(); \
    fp_exl3_moe_kernel exl3_moe_kernel_k##K##_n128_cb2_pipe_opt();

EXL3_MOE_DECLARE_PIPE_OPT_GETTERS(0);
EXL3_MOE_DECLARE_PIPE_OPT_GETTERS(1);
EXL3_MOE_DECLARE_PIPE_OPT_GETTERS(2);
EXL3_MOE_DECLARE_PIPE_OPT_GETTERS(3);
EXL3_MOE_DECLARE_PIPE_OPT_GETTERS(4);
EXL3_MOE_DECLARE_PIPE_OPT_GETTERS(5);
EXL3_MOE_DECLARE_PIPE_OPT_GETTERS(6);
EXL3_MOE_DECLARE_PIPE_OPT_GETTERS(7);
EXL3_MOE_DECLARE_PIPE_OPT_GETTERS(8);
#undef EXL3_MOE_DECLARE_PIPE_OPT_GETTERS

// Half-integer rates, mul1 only (quant/comp_units/exl3_moe_inst_h*_cb2.cu, ROCm arm): t_bits =
// EXL3_HALF_BITS(K), uniform gate / up / down, pipelined mainloop only
#define EXL3_MOE_DECLARE_PIPE_GETTERS_H(K) \
    fp_exl3_moe_kernel exl3_moe_kernel_h##K##_n128_cb2_pipe(); \
    fp_exl3_moe_kernel exl3_moe_kernel_h##K##_n256_cb2_pipe(); \
    fp_exl3_moe_kernel exl3_moe_kernel_h##K##_n128_cb2_pipe_i8(); \
    fp_exl3_moe_kernel exl3_moe_kernel_h##K##_n256_cb2_pipe_i8();

EXL3_MOE_DECLARE_PIPE_GETTERS_H(1);
EXL3_MOE_DECLARE_PIPE_GETTERS_H(2);
EXL3_MOE_DECLARE_PIPE_GETTERS_H(3);

// INT8 WMMA pipelined mainloop getters (mul1 only, K = 1..5)
#define EXL3_MOE_DECLARE_PIPE_I8_GETTERS(K) \
    fp_exl3_moe_kernel exl3_moe_kernel_k##K##_n128_cb2_pipe_i8(); \
    fp_exl3_moe_kernel exl3_moe_kernel_k##K##_n256_cb2_pipe_i8();

EXL3_MOE_DECLARE_PIPE_I8_GETTERS(1);
EXL3_MOE_DECLARE_PIPE_I8_GETTERS(2);
EXL3_MOE_DECLARE_PIPE_I8_GETTERS(3);
EXL3_MOE_DECLARE_PIPE_I8_GETTERS(4);
EXL3_MOE_DECLARE_PIPE_I8_GETTERS(5);

#undef EXL3_MOE_DECLARE_PIPE_I8_GETTERS
#undef EXL3_MOE_DECLARE_PIPE_GETTERS_H
#undef EXL3_MOE_DECLARE_PIPE_GETTERS
