#include "quantize_tiles_instances.cuh"
#include "../quantize_tiles_frac_kernel.cuh"
#if defined(USE_ROCM)
#include "../../rocm/quant/quantize_tiles_frac_rdna.cuh"
#else
#include "../quantize_tiles_frac_opt.cuh"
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
#else
fp_quantize_tiles_kernel quantize_tiles_frac_kernel_opt(int ka)
{
    if (ka == 1) return quantize_tiles_frac_opt_kernel<1>;
    if (ka == 2) return quantize_tiles_frac_opt_kernel<2>;
    if (ka == 3) return quantize_tiles_frac_opt_kernel<3>;
    return nullptr;
}

int quantize_tiles_frac_opt_smem(int ka)
{
    if (ka < 1 || ka > 3) return 0;
    const int n = 65536 >> ka;
    return (n + n / 2) * (int) sizeof(half);  // 96 / 48 / 24 KiB for 1.5 / 2.5 / 3.5 bpw
}
#endif
