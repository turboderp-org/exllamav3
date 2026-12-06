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

extra_cflags = []
extra_cuda_cflags = cuda_flags.cuda_cflags(
    cuda_home = cpp_extension.CUDA_HOME,
    debug = ext_debug,
    hip = bool(torch_version.hip),
) if precompile and torch else []

if windows:
    # NOMINMAX: windows.h otherwise defines min/max function-like macros that break every
    # std::min/std::max call site parsed after it (WIN32_LEAN_AND_MEAN does not suppress them).
    # Defined globally so it holds regardless of include order in any TU.
    # No -std flags here: torch's cpp_extension appends its own (unconditionally on the Windows
    # nvcc path), and a second -std argument is a fatal nvcc error, not an override.
    extra_cflags += ["/Ox", "/Zc:preprocessor", "/DWIN32_LEAN_AND_MEAN", "/DNOMINMAX"]
    extra_cuda_cflags += ["-DWIN32_LEAN_AND_MEAN", "-DNOMINMAX", "-Xcompiler=/Zc:preprocessor"]
    if ext_debug:
        extra_cflags += ["/Zi"]
        extra_cuda_cflags += []
elif torch and torch_version.hip:
    # torch hands the C++ flags to hipcc as well, and -Ofast implies fast-math (see hip_cflags)
    extra_cflags += ["-O3"]
else:
    extra_cflags += ["-Ofast"]
    extra_cuda_cflags += []
    if ext_debug:
        extra_cflags += ["-ftime-report", "-DTORCH_USE_CUDA_DSA"]
        extra_cuda_cflags += []

hip = bool(torch and torch_version.hip)

# nvcc's host compiler; hipcc takes no -ccbin
if not hip and (cuda_host_cxx := os.environ.get("CUDAHOSTCXX")):
    extra_cuda_cflags += ["-ccbin", cuda_host_cxx]

extra_compile_args = {
    "cxx": extra_cflags,
    "nvcc": extra_cuda_cflags,
}

library_dir = "exllamav3"
sources_dir = os.path.join(library_dir, extension_name)
sources = [
    os.path.relpath(path, start=os.path.dirname(os.path.abspath(__file__)))
    for path in cuda_flags.extension_sources(sources_dir, hip = hip)
]

if hip:
    cuda_flags.use_rocm_sdk_devel(cpp_extension)
    extra_cflags += cuda_flags.hip_include_flags(sources_dir)
    extra_cuda_cflags += cuda_flags.hip_include_flags(sources_dir)

# The ROCm extension calls hipBLAS directly (hgemm.cu, graph.cu). On Windows the linker needs the import library
# of every DLL the extension calls into: cuBLAS and cuBLASLt (igemm_had.cu)
libraries = ["cublas", "cublasLt"] if windows else ["hipblas"] if hip else []

if precompile and torch and windows:
    _clang_cl = os.environ.get("EXL3_MOE_CLANG_CL", "").strip()
    if _clang_cl and os.path.isfile(_clang_cl):
        _orig_write_ninja = cpp_extension._write_ninja_file

        def _patched_write_ninja(path, *args, **kwargs):
            _orig_write_ninja(path, *args, **kwargs)
            with open(path, "r", encoding="utf-8") as f:
                txt = f.read()
            if "moe_mul1.obj: compile " in txt and "rule clang_moe_compile" not in txt:
                cflags_m = next((l for l in txt.splitlines() if l.startswith("cflags = ")), "")
                import re
                raw_cf = cflags_m[len("cflags = "):]
                clean_cf = re.sub(r"(?:^|\s)/(?:GL|W3|O2)(?=\s|$)", " ", raw_cf).strip()
                clang_rule = (
                    f'clang_moe = "{_clang_cl}"\n'
                    f"clang_moe_cflags = {clean_cf} /O2 /clang:-O3 /clang:-ffp-contract=off /arch:AVX2 "
                    f"/DWIN32_LEAN_AND_MEAN /DNOMINMAX "
                    f"/clang:-Wno-unused-function /clang:-Wno-ignored-attributes /clang:-Wno-deprecated-declarations "
                    f"-DTORCH_API_INCLUDE_EXTENSION_H -DTORCH_EXTENSION_NAME=exllamav3_ext /std:c++17\n"
                    f"rule clang_moe_compile\n"
                    f"  command = $clang_moe $clang_moe_cflags /c $in /Fo$out\n"
                )
                txt = txt.replace("rule compile\n", clang_rule + "\nrule compile\n", 1)
                txt = txt.replace("moe_mul1.obj: compile ", "moe_mul1.obj: clang_moe_compile ")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(txt)
                print(f" -- [setup.py] Compiling moe_mul1.cpp with clang-cl: {_clang_cl}", flush=True)

        cpp_extension._write_ninja_file = _patched_write_ninja

setup_kwargs = (
    {
        "ext_modules": [
            cpp_extension.CUDAExtension(
                extension_name,
                sources,
                extra_compile_args=extra_compile_args,
                libraries=libraries,
            )
        ],
        "cmdclass": {"build_ext": cpp_extension.BuildExtension},
    }
    if precompile and torch
    else {}
)

setup(
    verbose=verbose,
    **setup_kwargs,
)
