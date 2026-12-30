from __future__ import annotations
import importlib.machinery
import importlib.util
import torch
from torch.utils.cpp_extension import load
import os
import sys
from .util.arch_list import maybe_set_arch_list_env
from .util.cuda_flags import (
    cuda_cflags,
    cuda_include_dirs,
    extension_sources,
    hip_include_flags,
    patch_hip_ninja_file_writer,
    use_rocm_sdk_devel,
    clang_cl_for_cpu_units,
    patch_clang_cl_ninja_file_writer,
)

extension_name = "exllamav3_ext"
verbose = False  # Print wall of text when compiling
ext_debug = False  # Compile with debug options

# Determine if we're on Windows

windows = (os.name == "nt")

# Determine if extension is already installed or needs to be built

def is_precompiled_extension_available():
    spec = importlib.util.find_spec(extension_name)
    if not spec or not spec.origin or not spec.loader:
        return False
    return any(
        spec.origin.endswith(suffix)
        for suffix in importlib.machinery.EXTENSION_SUFFIXES
    )

if is_precompiled_extension_available():
    import exllamav3_ext
else:

    # Kludge to get compilation working on Windows

    if windows:

        def find_msvc():

            # Possible locations for MSVC, in order of preference

            program_files_x64 = os.environ.get("ProgramW6432", os.environ.get("ProgramFiles", r"C:\Program Files"))
            program_files_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")

            msvc_dirs = \
            [
                a + "\\Microsoft Visual Studio\\" + b + "\\" + c + "\\VC\\Tools\\MSVC\\"
                for b in ["2022", "2019", "2017"]
                for a in [program_files_x64, program_files_x86]
                for c in ["BuildTools", "Community", "Professional", "Enterprise", "Preview"]
            ]

            for msvc_dir in msvc_dirs:
                if not os.path.exists(msvc_dir): continue

                # Prefer the latest version

                versions = sorted(os.listdir(msvc_dir), reverse = True)
                for version in versions:

                    compiler_dir = msvc_dir + version + "\\bin\\Hostx64\\x64"
                    if os.path.exists(compiler_dir) and os.path.exists(compiler_dir + "\\cl.exe"):
                        return compiler_dir

            # No path found

            return None

        import subprocess

        # Check if cl.exe is already in the path

        try:

            subprocess.check_output(["where", "/Q", "cl"])

        # If not, try to find an installation of Visual Studio and append the compiler dir to the path

        except subprocess.CalledProcessError:

            cl_path = find_msvc()
            if cl_path:
                if verbose:
                    print(" -- Injected compiler path:", cl_path)
                os.environ["path"] += ";" + cl_path
            else:
                print(" !! Unable to find cl.exe; compilation will probably fail", file = sys.stderr)

    hip = bool(torch.version.hip)

    # compiler flags

    extra_cflags = []
    extra_cuda_cflags = cuda_cflags(
        cuda_home = torch.utils.cpp_extension.CUDA_HOME,
        debug = ext_debug,
        hip = True,
    ) if hip else []

    if windows:
        # NOMINMAX: windows.h otherwise defines min/max function-like macros that break every
        # std::min/std::max call site parsed after it (WIN32_LEAN_AND_MEAN does not suppress them).
        # Defined globally so it holds regardless of include order in any TU (mirrors setup.py).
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

    # linker flags

    extra_ldflags = []

    if windows:
        if not hip:
            extra_ldflags += ["c10_cuda.lib", "torch_cuda.lib"]
        if sys.base_prefix != sys.prefix:
            extra_ldflags += [f"/LIBPATH:{os.path.join(sys.base_prefix, 'libs')}"]
    elif hip:
        # The ROCm extension calls hipBLAS directly (hgemm.cpp, graph.cpp)
        extra_ldflags += ["-lhipblas"]
    else:
        extra_ldflags += ["-lc10_cuda", "-ltorch_cuda"]

    # sources and include paths

    library_dir = os.path.dirname(os.path.abspath(__file__))
    sources_dir = os.path.join(library_dir, extension_name)
    sources = extension_sources(sources_dir, hip = hip)
    extra_include_paths = [sources_dir]

    if hip:
        maybe_set_arch_list_env()
        if not os.environ.get("PYTORCH_ROCM_ARCH"):
            raise RuntimeError(
                "No ROCm device is visible to build the extension for. Check CUDA_VISIBLE_DEVICES and "
                "HIP_VISIBLE_DEVICES (HIP honors both), or set PYTORCH_ROCM_ARCH (e.g. gfx1100) explicitly."
            )
        use_rocm_sdk_devel(torch.utils.cpp_extension)
        extra_cflags += hip_include_flags(sources_dir)
        extra_cuda_cflags += hip_include_flags(sources_dir)
        extra_cuda_cflags += os.environ.get("HIPCC_COMPILE_FLAGS_APPEND", "").split()
        # Dependency files for the HIP compile rule (header edits rebuild their includers) and the
        # ccache/sccache wrapper torch applies to CUDA builds only
        patch_hip_ninja_file_writer(torch.utils.cpp_extension)
    else:
        extra_include_paths += cuda_include_dirs(torch.utils.cpp_extension)

    if windows and (clang_cl := clang_cl_for_cpu_units()):
        # Opt-in: CPU MoE kernel units through clang-cl (EXL3_MOE_CLANG_CL)
        patch_clang_cl_ninja_file_writer(torch.utils.cpp_extension, clang_cl)

    # Load extension:
    # - CUDA: with_cuda=False builds pure C++ (no nvcc, no cudart/cublas linkage)
    # - ROCm: with_cuda=True triggers PyTorch hipify and links amdhip64/c10_hip/torch_hip
    exllamav3_ext = load(
        name = extension_name,
        sources = sources,
        extra_include_paths = extra_include_paths,
        verbose = verbose,
        extra_ldflags = extra_ldflags,
        extra_cuda_cflags = extra_cuda_cflags,
        extra_cflags = extra_cflags,
        with_cuda = hip,
    )
