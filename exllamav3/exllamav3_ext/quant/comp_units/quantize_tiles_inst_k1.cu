#include "quantize_tiles_instances.cuh"
#include "../quantize_tiles_optimized.cuh"

fp_quantize_tiles_kernel quantize_tiles_kernel_k1_cb0(bool optimized) { return optimized ? quantize_tiles_optimized_kernel<1, 0> : quantize_tiles_kernel<1, 0>; }
fp_quantize_tiles_kernel quantize_tiles_kernel_k1_cb1(bool optimized) { return optimized ? quantize_tiles_optimized_kernel<1, 1> : quantize_tiles_kernel<1, 1>; }
fp_quantize_tiles_kernel quantize_tiles_kernel_k1_cb2(bool optimized) { return optimized ? quantize_tiles_optimized_kernel<1, 2> : quantize_tiles_kernel<1, 2>; }
fp_quantize_tiles_kernel quantize_tiles_kernel_k1_cb2_row(bool optimized) { return optimized ? quantize_tiles_optimized_kernel<1, 2, 0> : quantize_tiles_kernel<1, 2, 0>; }
#if !defined(USE_ROCM)
fp_quantize_tiles_kernel quantize_tiles_grouped_k1(int cb) { return cb == 2 ? quantize_tiles_optimized_kernel<1, 2, 256, true> : cb == 1 ? quantize_tiles_optimized_kernel<1, 1, 256, true> : quantize_tiles_optimized_kernel<1, 0, 256, true>; }
#endif
