#include "quantize_tiles_instances.cuh"
#include "../quantize_tiles_frac_kernel.cuh"
#if defined(USE_ROCM)
#include "../../rocm/quant/quantize_tiles_frac_rdna.cuh"
#endif

fp_quantize_tiles_kernel quantize_tiles_frac_kernel_a1_maaaa() { return quantize_tiles_frac_kernel<1, 0xaaaau>; }
fp_quantize_tiles_kernel quantize_tiles_frac_kernel_a2_maaaa() { return quantize_tiles_frac_kernel<2, 0xaaaau>; }
fp_quantize_tiles_kernel quantize_tiles_frac_kernel_a3_maaaa() { return quantize_tiles_frac_kernel<3, 0xaaaau>; }

#if defined(USE_ROCM)
fp_quantize_tiles_kernel quantize_tiles_frac_kernel_rdna(int ka)
{
    if (ka == 1) return quantize_tiles_frac_rdna_kernel<1>;
    if (ka == 2) return quantize_tiles_frac_rdna_kernel<2>;
    if (ka == 3) return quantize_tiles_frac_rdna_kernel<3>;
    return nullptr;
}
#endif
