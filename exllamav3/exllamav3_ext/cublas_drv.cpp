#include "cublas_drv.h"
#include <c10/util/Exception.h>
#include <cstring>
#include <string>

#if !defined(USE_ROCM)
#include <ATen/cuda/CUDAContext.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#include <link.h>
#endif

#define CUBLAS_STR2(x) #x
#define CUBLAS_STR(x) CUBLAS_STR2(x)

namespace
{

void* blas_sym(void* lib, const char* name)
{
#ifdef _WIN32
    void* fp = (void*) GetProcAddress((HMODULE) lib, name);
#else
    void* fp = dlsym(lib, name);
#endif
    TORCH_CHECK(fp, "cuBLAS symbol not found: ", name);
    return fp;
}

#ifdef _WIN32
void* find_torch_blas_lib(const char* dll_prefix)
{
    // Match the exact cublas64_XX.dll / cublasLt64_XX.dll imported by PyTorch's torch_cuda.dll,
    // even if another CUDA major version is also loaded in the process.
    HMODULE tc_mod = nullptr;
    if (!GetModuleHandleExA(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCSTR>(&at::cuda::getCurrentCUDABlasLtHandle),
            &tc_mod) || !tc_mod)
        return nullptr;

    const auto* base = reinterpret_cast<const unsigned char*>(tc_mod);
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return nullptr;
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE) return nullptr;
    const auto& dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if (!dir.VirtualAddress || !dir.Size) return nullptr;

    const size_t prefix_len = std::strlen(dll_prefix);
    const auto* imp = reinterpret_cast<const IMAGE_IMPORT_DESCRIPTOR*>(base + dir.VirtualAddress);
    for (; imp->Name; ++imp)
    {
        const char* name = reinterpret_cast<const char*>(base + imp->Name);
        if (_strnicmp(name, dll_prefix, prefix_len) == 0)
        {
            HMODULE h = GetModuleHandleA(name);
            if (h) return (void*) h;
        }
    }
    return nullptr;
}

void* load_blas_lib(const char* const* names)
{
    // Prefer a DLL already loaded in this process (by PyTorch) so we always match its CUDA version
    for (int i = 0; names[i]; ++i)
    {
        HMODULE h = GetModuleHandleA(names[i]);
        if (h) return (void*) h;
    }
    for (int i = 0; names[i]; ++i)
    {
        HMODULE h = LoadLibraryA(names[i]);
        if (h) return (void*) h;
    }
    return nullptr;
}
#else
void* find_torch_blas_lib(const char* probe_sym)
{
    // Resolve the exact libcublas / libcublasLt DSO linked by PyTorch's libtorch_cuda.so.
    // dlsym() on libtorch_cuda.so searches only its own DT_NEEDED scope, so even if another
    // library or LD_LIBRARY_PATH loaded a different CUDA major version earlier in the process,
    // we always bind the same cuBLAS instance that backs at::cuda::getCurrentCUDABlasHandle().
    Dl_info tc_info{};
    if (!dladdr(reinterpret_cast<const void*>(&at::cuda::getCurrentCUDABlasLtHandle), &tc_info) ||
        !tc_info.dli_fname || !tc_info.dli_fname[0])
        return nullptr;

    void* torch_cuda = dlopen(tc_info.dli_fname, RTLD_NOW | RTLD_NOLOAD);
    if (!torch_cuda) return nullptr;

    void* fp = dlsym(torch_cuda, probe_sym);
    if (!fp) return nullptr;

    Dl_info sym_info{};
    if (dladdr(fp, &sym_info) && sym_info.dli_fname && sym_info.dli_fname[0])
    {
        void* h = dlopen(sym_info.dli_fname, RTLD_NOW | RTLD_NOLOAD);
        if (h) return h;
    }
    return torch_cuda;
}

struct PhdrSearch
{
    const char* prefix;
    size_t prefix_len;
    std::string found;
};

int phdr_cb(struct dl_phdr_info* info, size_t /*size*/, void* data)
{
    if (!info->dlpi_name || !info->dlpi_name[0]) return 0;
    auto* s = static_cast<PhdrSearch*>(data);
    const char* slash = std::strrchr(info->dlpi_name, '/');
    const char* base = slash ? slash + 1 : info->dlpi_name;
    if (std::strncmp(base, s->prefix, s->prefix_len) == 0)
    {
        char next = base[s->prefix_len];
        if (next == '\0' || next == '.')
        {
            s->found = info->dlpi_name;
            return 1;
        }
    }
    return 0;
}

void* load_blas_lib(const char* so_prefix, const char* const* fallbacks)
{
    // Prefer the exact libcublas / libcublasLt already loaded by PyTorch in this process
    PhdrSearch search{so_prefix, std::strlen(so_prefix), {}};
    dl_iterate_phdr(phdr_cb, &search);
    if (!search.found.empty())
    {
        void* h = dlopen(search.found.c_str(), RTLD_NOW | RTLD_NOLOAD);
        if (h) return h;
    }
    for (int i = 0; fallbacks[i]; ++i)
    {
        void* h = dlopen(fallbacks[i], RTLD_NOW | RTLD_NOLOAD);
        if (h) return h;
    }
    for (int i = 0; fallbacks[i]; ++i)
    {
        void* h = dlopen(fallbacks[i], RTLD_NOW | RTLD_GLOBAL);
        if (h) return h;
    }
    return nullptr;
}
#endif

} // namespace
#endif // !defined(USE_ROCM)

const CublasDrv& CublasDrv::instance()
{
    static CublasDrv d = []
    {
        CublasDrv d{};
#if defined(USE_ROCM)
        d.set_stream                = &cublasSetStream;
        d.set_pointer_mode          = &cublasSetPointerMode;
        d.set_workspace             = &cublasSetWorkspace;
        d.gemm_ex                   = &cublasGemmEx;
        d.gemm_strided_batched_ex   = &cublasGemmStridedBatchedEx;
#else
    #ifdef _WIN32
        static const char* const cublas_names[] = {
            "cublas64_14.dll", "cublas64_13.dll", "cublas64_12.dll", "cublas64_11.dll", nullptr
        };
        static const char* const cublaslt_names[] = {
            "cublasLt64_14.dll", "cublasLt64_13.dll", "cublasLt64_12.dll", "cublasLt64_11.dll", nullptr
        };
        void* lib_blas = find_torch_blas_lib("cublas64_");
        if (!lib_blas) lib_blas = load_blas_lib(cublas_names);
        void* lib_lt   = find_torch_blas_lib("cublasLt64_");
        if (!lib_lt)   lib_lt   = load_blas_lib(cublaslt_names);
    #else
        static const char* const cublas_fallbacks[] = {
            "libcublas.so.14", "libcublas.so.13", "libcublas.so.12", "libcublas.so.11", "libcublas.so", nullptr
        };
        static const char* const cublaslt_fallbacks[] = {
            "libcublasLt.so.14", "libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so.11", "libcublasLt.so", nullptr
        };
        void* lib_blas = find_torch_blas_lib(CUBLAS_STR(cublasSetMathMode));
        if (!lib_blas) lib_blas = load_blas_lib("libcublas.so", cublas_fallbacks);
        void* lib_lt   = find_torch_blas_lib(CUBLAS_STR(cublasLtMatmul));
        if (!lib_lt)   lib_lt   = load_blas_lib("libcublasLt.so", cublaslt_fallbacks);
    #endif
        TORCH_CHECK(lib_blas, "Could not load cuBLAS library (libcublas)");
        TORCH_CHECK(lib_lt,   "Could not load cuBLASLt library (libcublasLt)");

        d.set_math_mode             = (decltype(&cublasSetMathMode))                blas_sym(lib_blas, CUBLAS_STR(cublasSetMathMode));
        d.set_stream                = (decltype(&cublasSetStream))                  blas_sym(lib_blas, CUBLAS_STR(cublasSetStream));
        d.set_pointer_mode          = (decltype(&cublasSetPointerMode))             blas_sym(lib_blas, CUBLAS_STR(cublasSetPointerMode));
        d.set_workspace             = (decltype(&cublasSetWorkspace))               blas_sym(lib_blas, CUBLAS_STR(cublasSetWorkspace));
        d.gemm_ex                   = (CublasDrv::FnGemmEx)                         blas_sym(lib_blas, CUBLAS_STR(cublasGemmEx));
        d.gemm_strided_batched_ex   = (CublasDrv::FnGemmStridedBatchedEx)           blas_sym(lib_blas, CUBLAS_STR(cublasGemmStridedBatchedEx));

        d.lt_matmul_desc_create             = (decltype(&cublasLtMatmulDescCreate))         blas_sym(lib_lt, CUBLAS_STR(cublasLtMatmulDescCreate));
        d.lt_matmul_desc_destroy            = (decltype(&cublasLtMatmulDescDestroy))        blas_sym(lib_lt, CUBLAS_STR(cublasLtMatmulDescDestroy));
        d.lt_matmul_desc_set_attribute      = (decltype(&cublasLtMatmulDescSetAttribute))   blas_sym(lib_lt, CUBLAS_STR(cublasLtMatmulDescSetAttribute));
        d.lt_matrix_layout_create           = (decltype(&cublasLtMatrixLayoutCreate))       blas_sym(lib_lt, CUBLAS_STR(cublasLtMatrixLayoutCreate));
        d.lt_matrix_layout_destroy          = (decltype(&cublasLtMatrixLayoutDestroy))      blas_sym(lib_lt, CUBLAS_STR(cublasLtMatrixLayoutDestroy));
        d.lt_matmul_preference_create       = (decltype(&cublasLtMatmulPreferenceCreate))   blas_sym(lib_lt, CUBLAS_STR(cublasLtMatmulPreferenceCreate));
        d.lt_matmul_preference_destroy      = (decltype(&cublasLtMatmulPreferenceDestroy))  blas_sym(lib_lt, CUBLAS_STR(cublasLtMatmulPreferenceDestroy));
        d.lt_matmul_preference_set_attribute = (decltype(&cublasLtMatmulPreferenceSetAttribute)) blas_sym(lib_lt, CUBLAS_STR(cublasLtMatmulPreferenceSetAttribute));
        d.lt_matmul_algo_get_heuristic      = (decltype(&cublasLtMatmulAlgoGetHeuristic))   blas_sym(lib_lt, CUBLAS_STR(cublasLtMatmulAlgoGetHeuristic));
        d.lt_matmul                         = (decltype(&cublasLtMatmul))                   blas_sym(lib_lt, CUBLAS_STR(cublasLtMatmul));
#endif
        return d;
    }
    ();
    return d;
}
