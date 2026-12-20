#include "exl3_moe_inst_common.cuh"

fp_exl3_moe_kernel exl3_moe_kernel_k8_n128_cb1() { return exl3_moe_kernel<8, 128, 1>; }
fp_exl3_moe_kernel exl3_moe_kernel_k8_n256_cb1() { return exl3_moe_kernel<8, 256, 1>; }

#if defined(USE_ROCM)
fp_exl3_moe_kernel exl3_moe_kernel_k8_n128_cb1_pipe() { return exl3_moe_kernel<8, 128, 1, MOE_TILESIZE_M, false, true>; }
fp_exl3_moe_kernel exl3_moe_kernel_k8_n256_cb1_pipe() { return exl3_moe_kernel<8, 256, 1, MOE_TILESIZE_M, false, true>; }
fp_exl3_moe_kernel exl3_moe_kernel_k8_n128_cb1_pipe_opt() { return exl3_moe_kernel<8, 128, 1, MOE_TILESIZE_M, false, true, false, true>; }
#endif
