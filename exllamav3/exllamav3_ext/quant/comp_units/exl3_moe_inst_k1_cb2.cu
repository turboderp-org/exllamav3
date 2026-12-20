#include "exl3_moe_inst_common.cuh"

fp_exl3_moe_kernel exl3_moe_kernel_k1_n128_cb2() { return exl3_moe_kernel<1, 128, 2>; }
fp_exl3_moe_kernel exl3_moe_kernel_k1_n256_cb2() { return exl3_moe_kernel<1, 256, 2>; }

#if defined(USE_ROCM)
fp_exl3_moe_kernel exl3_moe_kernel_k1_n128_cb2_pipe() { return exl3_moe_kernel<1, 128, 2, MOE_TILESIZE_M, false, true>; }
fp_exl3_moe_kernel exl3_moe_kernel_k1_n256_cb2_pipe() { return exl3_moe_kernel<1, 256, 2, MOE_TILESIZE_M, false, true>; }
fp_exl3_moe_kernel exl3_moe_kernel_k1_n128_cb2_pipe_opt() { return exl3_moe_kernel<1, 128, 2, MOE_TILESIZE_M, false, true, false, true>; }
fp_exl3_moe_kernel exl3_moe_kernel_k1_n128_cb2_pipe_i8() { return exl3_moe_kernel<1, 128, 2, MOE_TILESIZE_M, false, false, true>; }
fp_exl3_moe_kernel exl3_moe_kernel_k1_n256_cb2_pipe_i8() { return exl3_moe_kernel<1, 256, 2, MOE_TILESIZE_M, false, false, true>; }
#endif
