#pragma once

#include <cublas_v2.h>
#if !defined(USE_ROCM)
#include <cublasLt.h>
#endif

// Dynamic cuBLAS / cuBLASLt entry points resolved at runtime from the exact shared library / DLL
// PyTorch already loaded, so the CUDA extension never links against libcublas or libcublasLt
// (making a single wheel work across CUDA 12 and CUDA 13 PyTorch installs).
//
// ROCm: hipBLAS symbols are bound directly (the ROCm extension links -lhipblas).

struct CublasDrv
{
#if !defined(USE_ROCM)
    using FnGemmEx = cublasStatus_t (CUBLASWINAPI *)(
        cublasHandle_t, cublasOperation_t, cublasOperation_t,
        int, int, int,
        const void*,
        const void*, cudaDataType, int,
        const void*, cudaDataType, int,
        const void*,
        void*, cudaDataType, int,
        cublasComputeType_t, cublasGemmAlgo_t);

    using FnGemmStridedBatchedEx = cublasStatus_t (CUBLASWINAPI *)(
        cublasHandle_t, cublasOperation_t, cublasOperation_t,
        int, int, int,
        const void*,
        const void*, cudaDataType, int, long long int,
        const void*, cudaDataType, int, long long int,
        const void*,
        void*, cudaDataType, int, long long int,
        int, cublasComputeType_t, cublasGemmAlgo_t);

    decltype(&cublasSetMathMode)                set_math_mode;
#endif
    decltype(&cublasSetStream)                  set_stream;
    decltype(&cublasSetPointerMode)             set_pointer_mode;
    decltype(&cublasSetWorkspace)               set_workspace;
#if defined(USE_ROCM)
    decltype(&cublasGemmEx)                     gemm_ex;
    decltype(&cublasGemmStridedBatchedEx)       gemm_strided_batched_ex;
#else
    FnGemmEx                                    gemm_ex;
    FnGemmStridedBatchedEx                      gemm_strided_batched_ex;

    decltype(&cublasLtMatmulDescCreate)         lt_matmul_desc_create;
    decltype(&cublasLtMatmulDescDestroy)        lt_matmul_desc_destroy;
    decltype(&cublasLtMatmulDescSetAttribute)   lt_matmul_desc_set_attribute;
    decltype(&cublasLtMatrixLayoutCreate)       lt_matrix_layout_create;
    decltype(&cublasLtMatrixLayoutDestroy)      lt_matrix_layout_destroy;
    decltype(&cublasLtMatmulPreferenceCreate)   lt_matmul_preference_create;
    decltype(&cublasLtMatmulPreferenceDestroy)  lt_matmul_preference_destroy;
    decltype(&cublasLtMatmulPreferenceSetAttribute) lt_matmul_preference_set_attribute;
    decltype(&cublasLtMatmulAlgoGetHeuristic)   lt_matmul_algo_get_heuristic;
    decltype(&cublasLtMatmul)                   lt_matmul;
#endif

    static const CublasDrv& instance();
};
