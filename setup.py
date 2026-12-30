import importlib.util
import os

from setuptools import setup

if torch := importlib.util.find_spec("torch") is not None:
    from torch.utils import cpp_extension
    from torch import version as torch_version

extension_name = "exllamav3_ext"
precompile = "EXLLAMA_NOCOMPILE" not in os.environ
verbose = "EXLLAMA_VERBOSE" in os.environ
ext_debug = "EXLLAMA_EXT_DEBUG" in os.environ

if precompile and not torch:
    print("Cannot precompile unless torch is installed.")
    print("To explicitly JIT install run EXLLAMA_NOCOMPILE= pip install <xyz>")

windows = os.name == "nt"

# Shared with the JIT build; loaded by path because the package is not importable yet
_spec = importlib.util.spec_from_file_location(
    "cuda_flags", os.path.join(os.path.dirname(os.path.abspath(__file__)), "exllamav3", "util", "cuda_flags.py")
)
cuda_flags = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cuda_flags)

hip = bool(torch and torch_version.hip)

extra_cflags = []
if windows:
    # NOMINMAX: windows.h otherwise defines min/max function-like macros that break every
    # std::min/std::max call site parsed after it (WIN32_LEAN_AND_MEAN does not suppress them).
    # Defined globally so it holds regardless of include order in any TU.
    extra_cflags += ["/Ox", "/Zc:preprocessor", "/DWIN32_LEAN_AND_MEAN", "/DNOMINMAX"]
    if ext_debug:
        extra_cflags += ["/Zi"]
elif hip:
    # torch hands the C++ flags to hipcc as well, and -Ofast implies fast-math (see hip_cflags)
    extra_cflags += ["-O3"]
else:
    extra_cflags += ["-Ofast"]
    if ext_debug:
        extra_cflags += ["-ftime-report", "-DTORCH_USE_CUDA_DSA"]

library_dir = "exllamav3"
sources_dir = os.path.join(library_dir, extension_name)
sources = [
    os.path.relpath(path, start=os.path.dirname(os.path.abspath(__file__)))
    for path in cuda_flags.extension_sources(sources_dir, hip = hip)
]

# Windows, opt-in: CPU MoE kernel units through clang-cl (EXL3_MOE_CLANG_CL, see cuda_flags.clang_cl_for_cpu_units)
if precompile and torch and windows and (clang_cl := cuda_flags.clang_cl_for_cpu_units()):
    cuda_flags.patch_clang_cl_ninja_file_writer(cpp_extension, clang_cl)
    print(f" -- CPU MoE kernel units compiled with clang-cl: {clang_cl}")

if precompile and torch:
    if hip:
        cuda_flags.use_rocm_sdk_devel(cpp_extension)
        extra_cuda_cflags = cuda_flags.cuda_cflags(
            cuda_home = cpp_extension.CUDA_HOME,
            debug = ext_debug,
            hip = True,
        )
        extra_cflags += cuda_flags.hip_include_flags(sources_dir)
        extra_cuda_cflags += cuda_flags.hip_include_flags(sources_dir)
        ext_module = cpp_extension.CUDAExtension(
            extension_name,
            sources,
            extra_compile_args = {"cxx": extra_cflags, "nvcc": extra_cuda_cflags},
            libraries = ["hipblas"],
        )
    else:
        # Pure-C++ CUDA extension: all device kernels compile at runtime via NVRTC, and all CUDA
        # driver + cuBLAS/cuBLASLt entry points are resolved dynamically at runtime. No nvcc, no
        # TORCH_CUDA_ARCH_LIST, and no static linkage to libcudart / libcublas / libcublasLt.
        ext_module = cpp_extension.CppExtension(
            extension_name,
            sources,
            include_dirs = cuda_flags.cuda_include_dirs(cpp_extension),
            extra_compile_args = {"cxx": extra_cflags},
            libraries = ["c10_cuda", "torch_cuda"],
        )

    setup_kwargs = {
        "ext_modules": [ext_module],
        "cmdclass": {"build_ext": cpp_extension.BuildExtension},
    }
else:
    setup_kwargs = {}

setup(
    verbose=verbose,
    **setup_kwargs,
)
