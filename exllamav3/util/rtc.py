"""
Runtime CUDA (NVRTC) and ROCm (hipRTC) kernel compiler, in-memory header resolver,
process-safe persistent disk cache, and Driver-API kernel launcher.

Design goals:
- Zero external toolchain required: discovers NVRTC/hipRTC and driver libraries shipped with
  PyTorch (official CUDA 12/13 wheels, AMD TheRock rocm-sdk wheels, classic PyTorch ROCm wheels,
  and system installs) on both Linux and Windows.
- Self-contained header VFS: resolves local `#include "..."` directives into the in-memory
  headers[] array of nvrtcCreateProgram/hiprtcCreateProgram so kernels never depend on system
  CUDA/C++ headers.
- Process-safe disk cache (atomic temp-file + os.replace) keyed on backend, arch, compiler
  version, source, resolved headers, defines, and flags. Safe under multi-process TP startup.
- Parallel batch precompilation via ThreadPoolExecutor (ctypes releases the GIL during compile).
- Supports both direct Python launch (RTCKernel.launch) and raw CUBIN/HSACO bytes export for
  C++ Driver-API / CUDA-Graph execution (ext.TritonKernel / future ext.RTCKernel).
"""

from __future__ import annotations

import ctypes
import glob
import hashlib
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch

CACHE_FORMAT_VERSION = 1

_EXT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "exllamav3_ext")
_DEFAULT_INCLUDE_DIRS = (
    os.path.join(_EXT_DIR, "rtc_headers"),
    _EXT_DIR,
)

_INCLUDE_RE = re.compile(rb'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)

# CUDA Driver API constants
_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8


# ---------------------------------------------------------------------------
# Environment & backend helpers
# ---------------------------------------------------------------------------

def is_rocm() -> bool:
    return bool(torch.version.hip)


def backend_name() -> str:
    return "rocm" if is_rocm() else "cuda"


def _cache_enabled() -> bool:
    return os.environ.get("EXL3_RTC_CACHE", "1") != "0"


def _debug_enabled() -> bool:
    return os.environ.get("EXL3_RTC_DEBUG", "0") not in ("", "0")


def default_cache_dir() -> str:
    if env := os.environ.get("EXL3_RTC_CACHE_DIR"):
        return env
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return os.path.join(base, "exllamav3", "rtc")
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "exllamav3", "rtc")


def device_arch(device: int | torch.device | None = None) -> str:
    """Target architecture string for the given GPU (e.g. 'sm_120' on CUDA, 'gfx1100' on ROCm)."""
    dev = torch.device("cuda" if device is None else device)
    if is_rocm():
        props = torch.cuda.get_device_properties(dev)
        return props.gcnArchName.split(":")[0]
    major, minor = torch.cuda.get_device_capability(dev)
    return f"sm_{major}{minor}"


# ---------------------------------------------------------------------------
# Dynamic library discovery (CUDA NVRTC/Driver + ROCm hipRTC/HIP)
# ---------------------------------------------------------------------------

_lib_lock = threading.Lock()
_rtc_lib = None
_rtc_lib_path: str | None = None
_drv_lib = None
_drv_lib_path: str | None = None
_compiler_ver: tuple[int, int] | None = None


def _torch_site_dirs() -> list[str]:
    torch_dir = os.path.dirname(os.path.abspath(torch.__file__))
    site_dir = os.path.dirname(torch_dir)
    dirs = [os.path.join(torch_dir, "lib")]
    if sys.platform == "win32":
        dirs.append(os.path.join(torch_dir, "bin"))
    dirs.append(site_dir)
    return dirs


def _try_cdll(candidates: Sequence[str], required_sym: str) -> tuple[ctypes.CDLL, str]:
    errors = []
    seen = set()
    for cand in candidates:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        try:
            lib = ctypes.CDLL(cand)
            if hasattr(lib, required_sym):
                return lib, cand
        except OSError as e:
            errors.append(f"{cand}: {e}")
    raise OSError(f"Could not load library providing '{required_sym}'. Tried: {'; '.join(errors[:6])}")


def _find_nvrtc_candidates() -> list[str]:
    major = (torch.version.cuda or "").split(".")[0]
    cands: list[str] = []
    if sys.platform == "win32":
        if major:
            cands.append(f"nvrtc64_{major}0_0.dll")
        cands.extend(["nvrtc64_130_0.dll", "nvrtc64_120_0.dll"])
        patterns = ["nvrtc64_*.dll"]
    else:
        if major:
            cands.append(f"libnvrtc.so.{major}")
        cands.extend(["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"])
        patterns = [f"libnvrtc.so.{major}*", "libnvrtc.so*"] if major else ["libnvrtc.so*"]

    # Search PyTorch's lib dir, pip nvidia packages, and CUDA_HOME
    search_roots = []
    torch_dir = os.path.dirname(os.path.abspath(torch.__file__))
    site_dir = os.path.dirname(torch_dir)
    search_roots.append(os.path.join(torch_dir, "lib"))
    nvidia_dir = os.path.join(site_dir, "nvidia")
    if os.path.isdir(nvidia_dir):
        for sub in ("cu13", "cu12", "cuda_nvrtc"):
            for leaf in ("lib", "bin"):
                p = os.path.join(nvidia_dir, sub, leaf)
                if os.path.isdir(p):
                    search_roots.append(p)
    for env_var in ("CUDA_HOME", "CUDA_PATH"):
        root = os.environ.get(env_var)
        if root:
            for leaf in ("lib64", "lib", "bin"):
                p = os.path.join(root, leaf)
                if os.path.isdir(p):
                    search_roots.append(p)

    for root in search_roots:
        for pat in patterns:
            for hit in sorted(glob.glob(os.path.join(root, pat))):
                if "builtins" not in os.path.basename(hit):
                    cands.append(hit)
    return cands


def _find_rocm_candidates(shortname: str, so_names: Sequence[str], dll_names: Sequence[str]) -> list[str]:
    cands: list[str] = []
    # 1. Official AMD TheRock rocm_sdk Python discovery API (Linux & Windows)
    try:
        import rocm_sdk
        for p in rocm_sdk.find_libraries(shortname):
            cands.append(str(p))
    except Exception:
        pass

    # 2. Search _rocm_sdk_core, torch/lib, ROCM_HOME/ROCM_PATH, /opt/rocm
    torch_dir = os.path.dirname(os.path.abspath(torch.__file__))
    site_dir = os.path.dirname(torch_dir)
    roots = [
        os.path.join(site_dir, "_rocm_sdk_core", "lib"),
        os.path.join(site_dir, "_rocm_sdk_core", "bin"),
        os.path.join(torch_dir, "lib"),
    ]
    for env_var in ("ROCM_HOME", "ROCM_PATH", "HIP_PATH"):
        if root := os.environ.get(env_var):
            roots.extend([os.path.join(root, "lib"), os.path.join(root, "bin")])
    if sys.platform != "win32":
        roots.append("/opt/rocm/lib")

    pats = dll_names if sys.platform == "win32" else so_names
    for root in roots:
        if not os.path.isdir(root):
            continue
        for pat in pats:
            for hit in sorted(glob.glob(os.path.join(root, pat))):
                if "builtins" not in os.path.basename(hit):
                    cands.append(hit)

    # 3. Bare library names (default loader search path)
    for name in (dll_names if sys.platform == "win32" else so_names):
        if "*" not in name:
            cands.append(name)
    return cands


def _bind_rtc_prototypes(lib: ctypes.CDLL, rocm: bool) -> None:
    p = "hiprtc" if rocm else "nvrtc"
    c_vp = ctypes.c_void_p
    c_vp_p = ctypes.POINTER(ctypes.c_void_p)
    c_sz_p = ctypes.POINTER(ctypes.c_size_t)
    c_int_p = ctypes.POINTER(ctypes.c_int)
    c_char_pp = ctypes.POINTER(ctypes.c_char_p)

    getattr(lib, p + "Version").argtypes = [c_int_p, c_int_p]
    getattr(lib, p + "Version").restype = ctypes.c_int

    getattr(lib, p + "CreateProgram").argtypes = [
        c_vp_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, c_char_pp, c_char_pp
    ]
    getattr(lib, p + "CreateProgram").restype = ctypes.c_int

    getattr(lib, p + "CompileProgram").argtypes = [c_vp, ctypes.c_int, c_char_pp]
    getattr(lib, p + "CompileProgram").restype = ctypes.c_int

    getattr(lib, p + "GetProgramLogSize").argtypes = [c_vp, c_sz_p]
    getattr(lib, p + "GetProgramLogSize").restype = ctypes.c_int

    getattr(lib, p + "GetProgramLog").argtypes = [c_vp, ctypes.c_char_p]
    getattr(lib, p + "GetProgramLog").restype = ctypes.c_int

    getattr(lib, p + "DestroyProgram").argtypes = [c_vp_p]
    getattr(lib, p + "DestroyProgram").restype = ctypes.c_int

    if rocm:
        getattr(lib, "hiprtcGetCodeSize").argtypes = [c_vp, c_sz_p]
        getattr(lib, "hiprtcGetCodeSize").restype = ctypes.c_int
        getattr(lib, "hiprtcGetCode").argtypes = [c_vp, ctypes.c_char_p]
        getattr(lib, "hiprtcGetCode").restype = ctypes.c_int
    else:
        for kind in ("CUBIN", "PTX"):
            if hasattr(lib, f"nvrtcGet{kind}Size"):
                getattr(lib, f"nvrtcGet{kind}Size").argtypes = [c_vp, c_sz_p]
                getattr(lib, f"nvrtcGet{kind}Size").restype = ctypes.c_int
                getattr(lib, f"nvrtcGet{kind}").argtypes = [c_vp, ctypes.c_char_p]
                getattr(lib, f"nvrtcGet{kind}").restype = ctypes.c_int


def _bind_drv_prototypes(lib: ctypes.CDLL, rocm: bool) -> None:
    p = "hip" if rocm else "cu"
    c_vp = ctypes.c_void_p
    c_vp_p = ctypes.POINTER(ctypes.c_void_p)
    c_u = ctypes.c_uint

    getattr(lib, p + "ModuleLoadData").argtypes = [c_vp_p, ctypes.c_char_p]
    getattr(lib, p + "ModuleLoadData").restype = ctypes.c_int

    getattr(lib, p + "ModuleUnload").argtypes = [c_vp]
    getattr(lib, p + "ModuleUnload").restype = ctypes.c_int

    getattr(lib, p + "ModuleGetFunction").argtypes = [c_vp_p, c_vp, ctypes.c_char_p]
    getattr(lib, p + "ModuleGetFunction").restype = ctypes.c_int

    launch_name = "hipModuleLaunchKernel" if rocm else "cuLaunchKernel"
    getattr(lib, launch_name).argtypes = [
        c_vp,
        c_u, c_u, c_u,      # gridDim
        c_u, c_u, c_u,      # blockDim
        c_u,                # sharedMemBytes
        c_vp,               # stream
        c_vp_p,             # kernelParams
        c_vp_p,             # extra
    ]
    getattr(lib, launch_name).restype = ctypes.c_int

    if not rocm:
        lib.cuFuncSetAttribute.argtypes = [c_vp, ctypes.c_int, ctypes.c_int]
        lib.cuFuncSetAttribute.restype = ctypes.c_int
        lib.cuOccupancyMaxActiveBlocksPerMultiprocessor.argtypes = [
            ctypes.POINTER(ctypes.c_int), c_vp, ctypes.c_int, ctypes.c_size_t
        ]
        lib.cuOccupancyMaxActiveBlocksPerMultiprocessor.restype = ctypes.c_int
    else:
        if hasattr(lib, "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor"):
            lib.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor.argtypes = [
                ctypes.POINTER(ctypes.c_int), c_vp, ctypes.c_int, ctypes.c_size_t
            ]
            lib.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor.restype = ctypes.c_int


def get_rtc_lib() -> ctypes.CDLL:
    global _rtc_lib, _rtc_lib_path, _compiler_ver
    if _rtc_lib is not None:
        return _rtc_lib
    with _lib_lock:
        if _rtc_lib is not None:
            return _rtc_lib
        rocm = is_rocm()
        if rocm:
            cands = _find_rocm_candidates("hiprtc", ["libhiprtc.so*", "libhiprtc.so"], ["hiprtc0*.dll", "hiprtc.dll"])
            lib, path = _try_cdll(cands, "hiprtcCreateProgram")
        else:
            cands = _find_nvrtc_candidates()
            lib, path = _try_cdll(cands, "nvrtcCreateProgram")
        _bind_rtc_prototypes(lib, rocm)
        maj, min_ = ctypes.c_int(0), ctypes.c_int(0)
        ver_fn = lib.hiprtcVersion if rocm else lib.nvrtcVersion
        if ver_fn(ctypes.byref(maj), ctypes.byref(min_)) == 0:
            _compiler_ver = (maj.value, min_.value)
        else:
            _compiler_ver = (0, 0)
        _rtc_lib, _rtc_lib_path = lib, path
        return _rtc_lib


def get_driver_lib() -> ctypes.CDLL:
    global _drv_lib, _drv_lib_path
    if _drv_lib is not None:
        return _drv_lib
    with _lib_lock:
        if _drv_lib is not None:
            return _drv_lib
        rocm = is_rocm()
        if rocm:
            cands = _find_rocm_candidates("amdhip64", ["libamdhip64.so*", "libamdhip64.so"], ["amdhip64*.dll", "amdhip64.dll"])
            lib, path = _try_cdll(cands, "hipModuleLoadData")
        else:
            cands = ["nvcuda.dll"] if sys.platform == "win32" else ["libcuda.so.1", "libcuda.so"]
            lib, path = _try_cdll(cands, "cuModuleLoadData")
        _bind_drv_prototypes(lib, rocm)
        _drv_lib, _drv_lib_path = lib, path
        return _drv_lib


def compiler_version() -> tuple[int, int]:
    get_rtc_lib()
    return _compiler_ver or (0, 0)


def library_info() -> dict[str, Any]:
    """Diagnostic summary of discovered RTC & driver libraries (useful in tests and bug reports)."""
    get_rtc_lib()
    return {
        "backend": backend_name(),
        "compiler_version": _compiler_ver,
        "rtc_lib": _rtc_lib_path,
        "driver_lib": _drv_lib_path,
        "cache_dir": default_cache_dir(),
        "cache_enabled": _cache_enabled(),
    }


# ---------------------------------------------------------------------------
# In-memory header VFS resolution
# ---------------------------------------------------------------------------

def _to_bytes(data: str | bytes) -> bytes:
    return data if isinstance(data, bytes) else data.encode("utf-8")


def resolve_headers(
    source: bytes,
    headers: Mapping[str, str | bytes] | None = None,
    include_dirs: Sequence[str] = _DEFAULT_INCLUDE_DIRS,
) -> dict[str, bytes]:
    """
    Recursively resolve local `#include "..."` directives into an in-memory {name: bytes} table
    for nvrtcCreateProgram / hiprtcCreateProgram. Explicit `headers` take precedence over files
    found on `include_dirs`. System `<...>` includes are ignored (RTC kernels should be header-free).
    """
    provided = {k.replace("\\", "/"): _to_bytes(v) for k, v in (headers or {}).items()}
    resolved: dict[str, bytes] = dict(provided)
    queue: list[tuple[bytes, str | None]] = [(source, None)]
    for name, content in provided.items():
        queue.append((content, os.path.dirname(name) or None))

    while queue:
        text, cur_rel_dir = queue.pop()
        for m in _INCLUDE_RE.finditer(text):
            inc_raw = m.group(1).decode("utf-8").replace("\\", "/")
            if inc_raw in resolved:
                continue
            # Also try relative to the including header's directory
            search_names = [inc_raw]
            if cur_rel_dir:
                norm_rel = os.path.normpath(os.path.join(cur_rel_dir, inc_raw)).replace("\\", "/")
                if norm_rel not in search_names:
                    search_names.insert(0, norm_rel)
            found_bytes = None
            found_dir = None
            for base in include_dirs:
                for rel in search_names:
                    cand = os.path.join(base, rel)
                    if os.path.isfile(cand):
                        with open(cand, "rb") as f:
                            found_bytes = f.read()
                        found_dir = os.path.dirname(rel) or None
                        break
                if found_bytes is not None:
                    break
            if found_bytes is not None:
                resolved[inc_raw] = found_bytes
                queue.append((found_bytes, found_dir))
    return resolved


# ---------------------------------------------------------------------------
# Compilation + process-safe persistent disk cache
# ---------------------------------------------------------------------------

@dataclass(frozen = True)
class RTCSpec:
    """Immutable compilation specification for one runtime-compiled kernel image."""
    source: str | bytes
    name: str = "kernel.cu"
    defines: Mapping[str, Any] = field(default_factory = dict)
    options: tuple[str, ...] = ()
    headers: Mapping[str, str | bytes] = field(default_factory = dict)
    include_dirs: tuple[str, ...] = _DEFAULT_INCLUDE_DIRS
    arch: str | None = None
    output_ptx: bool = False  # CUDA only: emit PTX instead of CUBIN (cross-arch inspection)


_mem_cache: dict[str, bytes] = {}
_mem_lock = threading.Lock()
_stats = {"mem_hits": 0, "disk_hits": 0, "compiles": 0, "compile_ms": 0.0}


def cache_stats() -> dict[str, Any]:
    with _mem_lock:
        return dict(_stats)


def clear_memory_cache() -> None:
    with _mem_lock:
        _mem_cache.clear()


def _format_define(k: str, v: Any) -> str:
    if isinstance(v, bool):
        return f"-D{k}={1 if v else 0}"
    if v is None:
        return f"-D{k}"
    return f"-D{k}={v!r}" if isinstance(v, float) else f"-D{k}={v}"


def _build_options(
    rocm: bool,
    arch: str,
    defines: Mapping[str, Any],
    extra_options: Sequence[str],
    output_ptx: bool,
) -> list[str]:
    opts = list(extra_options)
    if rocm:
        if not any(o.startswith("--offload-arch=") for o in opts):
            opts.insert(0, f"--offload-arch={arch}")
        if not any(o.startswith("-O") for o in opts):
            opts.append("-O3")
        if "-fgpu-flush-denormals-to-zero" not in opts:
            opts.append("-fgpu-flush-denormals-to-zero")
        if _debug_enabled() and "-g" not in opts:
            opts.append("-g")
    else:
        if not any(o.startswith("-arch=") or o.startswith("--gpu-architecture=") for o in opts):
            target = arch.replace("sm_", "compute_") if output_ptx else arch
            opts.insert(0, f"-arch={target}")
        if not any(o.startswith("-std=") or o.startswith("--std=") for o in opts):
            opts.append("-std=c++17")
        if _debug_enabled() and "-lineinfo" not in opts:
            opts.append("-lineinfo")
    for k in sorted(defines):
        opts.append(_format_define(k, defines[k]))
    return opts


def _compute_cache_key(
    rocm: bool,
    arch: str,
    ver: tuple[int, int],
    source_bytes: bytes,
    resolved_headers: dict[str, bytes],
    options: Sequence[str],
    output_ptx: bool,
) -> str:
    h = hashlib.sha256()
    h.update(f"v{CACHE_FORMAT_VERSION}|{'rocm' if rocm else 'cuda'}|{arch}|{ver[0]}.{ver[1]}|ptx={int(output_ptx)}\0".encode())
    for opt in options:
        h.update(opt.encode("utf-8"))
        h.update(b"\0")
    h.update(b"--SRC--\0")
    h.update(source_bytes)
    for name in sorted(resolved_headers):
        h.update(b"\0--HDR--\0")
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update(resolved_headers[name])
    return h.hexdigest()


def _disk_cache_path(cache_dir: str, arch: str, key: str, rocm: bool, output_ptx: bool) -> str:
    ext = "hsaco" if rocm else ("ptx" if output_ptx else "cubin")
    return os.path.join(cache_dir, arch, key[:2], f"{key}.{ext}")


def _read_disk_cache(path: str) -> bytes | None:
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return None


def _write_disk_cache_atomic(path: str, data: bytes) -> None:
    parent = os.path.dirname(path)
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        os.makedirs(parent, exist_ok = True)
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except OSError:
        try:
            if os.path.exists(tmp):
                os.unlink(tmp)
        except OSError:
            pass


def _compile_raw(
    source_bytes: bytes,
    program_name: str,
    resolved_headers: dict[str, bytes],
    options: Sequence[str],
    output_ptx: bool,
) -> bytes:
    rocm = is_rocm()
    lib = get_rtc_lib()
    p = "hiprtc" if rocm else "nvrtc"
    call = lambda fn, *args: getattr(lib, p + fn)(*args)

    # Always pass a plain basename: Windows hipRTC/comgr fails with empty log on drive-letter paths
    safe_name = os.path.basename(program_name).encode("utf-8") or b"kernel.cu"

    num_headers = len(resolved_headers)
    if num_headers:
        hdr_names = sorted(resolved_headers)
        hdr_srcs_arr = (ctypes.c_char_p * num_headers)(*(resolved_headers[k] for k in hdr_names))
        hdr_names_arr = (ctypes.c_char_p * num_headers)(*(k.encode("utf-8") for k in hdr_names))
    else:
        hdr_srcs_arr = None
        hdr_names_arr = None

    prog = ctypes.c_void_p()
    rc = call("CreateProgram", ctypes.byref(prog), source_bytes, safe_name, num_headers, hdr_srcs_arr, hdr_names_arr)
    if rc != 0:
        raise RuntimeError(f"{p}CreateProgram failed with code {rc}")

    try:
        argv = (ctypes.c_char_p * len(options))(*(o.encode("utf-8") for o in options))
        rc = call("CompileProgram", prog, len(options), argv)
        if rc != 0:
            log_sz = ctypes.c_size_t(0)
            call("GetProgramLogSize", prog, ctypes.byref(log_sz))
            log_txt = ""
            if log_sz.value > 0:
                buf = ctypes.create_string_buffer(log_sz.value)
                call("GetProgramLog", prog, buf)
                log_txt = buf.value.decode("utf-8", errors = "replace")
            raise RuntimeError(f"{p}CompileProgram failed (code {rc}) for {safe_name.decode()}:\n{log_txt[:4000]}")

        size = ctypes.c_size_t(0)
        if rocm:
            size_fn, get_fn = "GetCodeSize", "GetCode"
        elif output_ptx:
            size_fn, get_fn = "GetPTXSize", "GetPTX"
        else:
            size_fn, get_fn = "GetCUBINSize", "GetCUBIN"
        rc = call(size_fn, prog, ctypes.byref(size))
        if rc != 0 or size.value == 0:
            raise RuntimeError(f"{p}{size_fn} failed (code {rc}, size={size.value})")
        buf = ctypes.create_string_buffer(size.value)
        rc = call(get_fn, prog, buf)
        if rc != 0:
            raise RuntimeError(f"{p}{get_fn} failed (code {rc})")
        return buf.raw
    finally:
        call("DestroyProgram", ctypes.byref(prog))


def compile_image(
    source: str | bytes,
    *,
    name: str = "kernel.cu",
    defines: Mapping[str, Any] | None = None,
    options: Sequence[str] = (),
    headers: Mapping[str, str | bytes] | None = None,
    include_dirs: Sequence[str] = _DEFAULT_INCLUDE_DIRS,
    arch: str | None = None,
    device: int | torch.device | None = None,
    output_ptx: bool = False,
    cache_dir: str | None = None,
    use_cache: bool | None = None,
) -> bytes:
    """
    Compile CUDA/HIP device source into CUBIN (or PTX) / HSACO bytes with in-memory + atomic
    disk caching. Safe to call concurrently from multiple threads or TP processes.
    """
    rocm = is_rocm()
    target_arch = arch or device_arch(device)
    ver = compiler_version()
    src_bytes = _to_bytes(source)
    resolved_hdrs = resolve_headers(src_bytes, headers, include_dirs)
    opts = _build_options(rocm, target_arch, defines or {}, options, output_ptx)
    key = _compute_cache_key(rocm, target_arch, ver, src_bytes, resolved_hdrs, opts, output_ptx)

    caching = _cache_enabled() if use_cache is None else use_cache
    with _mem_lock:
        if caching and key in _mem_cache:
            _stats["mem_hits"] += 1
            return _mem_cache[key]

    disk_path = _disk_cache_path(cache_dir or default_cache_dir(), target_arch, key, rocm, output_ptx) if caching else None
    if disk_path is not None:
        cached = _read_disk_cache(disk_path)
        if cached is not None:
            with _mem_lock:
                _mem_cache[key] = cached
                _stats["disk_hits"] += 1
            if _debug_enabled():
                print(f" -- RTC disk hit: {name} ({target_arch}, {len(cached)} B)")
            return cached

    t0 = time.perf_counter()
    image = _compile_raw(src_bytes, name, resolved_hdrs, opts, output_ptx)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    if disk_path is not None:
        _write_disk_cache_atomic(disk_path, image)
    with _mem_lock:
        if caching:
            _mem_cache[key] = image
        _stats["compiles"] += 1
        _stats["compile_ms"] += dt_ms
    if _debug_enabled():
        print(f" -- RTC compiled: {name} ({target_arch}, {dt_ms:.1f} ms, {len(image)} B)")
    return image


def compile_files(
    paths: Sequence[str],
    *,
    base_dir: str = _EXT_DIR,
    defines: Mapping[str, Any] | None = None,
    options: Sequence[str] = (),
    headers: Mapping[str, str | bytes] | None = None,
    include_dirs: Sequence[str] = _DEFAULT_INCLUDE_DIRS,
    arch: str | None = None,
    device: int | torch.device | None = None,
    output_ptx: bool = False,
    cache_dir: str | None = None,
    use_cache: bool | None = None,
) -> bytes:
    """Concatenate one or more source files under `base_dir` (with `#line` markers) and compile."""
    chunks = []
    for rel in paths:
        full = rel if os.path.isabs(rel) else os.path.join(base_dir, rel)
        with open(full, "rb") as f:
            chunks.append(b'#line 1 "%s"\n' % os.path.basename(rel).encode("utf-8") + f.read() + b"\n")
    return compile_image(
        b"".join(chunks),
        name = os.path.basename(paths[-1]),
        defines = defines,
        options = options,
        headers = headers,
        include_dirs = include_dirs,
        arch = arch,
        device = device,
        output_ptx = output_ptx,
        cache_dir = cache_dir,
        use_cache = use_cache,
    )


def precompile_batch(
    specs: Sequence[RTCSpec],
    *,
    device: int | torch.device | None = None,
    max_workers: int | None = None,
    cache_dir: str | None = None,
    use_cache: bool | None = None,
) -> list[bytes]:
    """
    Compile a batch of kernel specs in parallel (deduplicating identical specs). Intended for
    Model.load() so cold misses across bitrates/codebooks/activations build concurrently.
    """
    if not specs:
        return []
    # Warm library discovery once on the main thread before spawning workers
    get_rtc_lib()
    default_arch = device_arch(device) if any(s.arch is None for s in specs) else None

    def _run(spec: RTCSpec) -> bytes:
        return compile_image(
            spec.source,
            name = spec.name,
            defines = spec.defines,
            options = spec.options,
            headers = spec.headers,
            include_dirs = spec.include_dirs,
            arch = spec.arch or default_arch,
            output_ptx = spec.output_ptx,
            cache_dir = cache_dir,
            use_cache = use_cache,
        )

    # Deduplicate specs that share identical content/defines/arch
    unique_specs: list[RTCSpec] = []
    index_map: list[int] = []
    key_to_uidx: dict[tuple, int] = {}
    for s in specs:
        sk = (
            _to_bytes(s.source),
            tuple(sorted(s.defines.items())), s.options,
            tuple(sorted((k, _to_bytes(v)) for k, v in s.headers.items())),
            s.include_dirs, s.arch or default_arch, s.output_ptx,
        )
        if sk not in key_to_uidx:
            key_to_uidx[sk] = len(unique_specs)
            unique_specs.append(s)
        index_map.append(key_to_uidx[sk])

    workers = max_workers or min(len(unique_specs), os.cpu_count() or 4, 8)
    if workers <= 1:
        unique_results = [_run(s) for s in unique_specs]
    else:
        with ThreadPoolExecutor(max_workers = workers) as pool:
            unique_results = list(pool.map(_run, unique_specs))
    return [unique_results[i] for i in index_map]


# ---------------------------------------------------------------------------
# Driver-API Module & Kernel launcher
# ---------------------------------------------------------------------------

def _marshal_arg(arg: Any) -> Any:
    if isinstance(arg, torch.Tensor):
        return ctypes.c_void_p(arg.data_ptr())
    if isinstance(arg, bool):
        return ctypes.c_int32(int(arg))
    if isinstance(arg, int):
        return ctypes.c_int32(arg)
    if isinstance(arg, float):
        return ctypes.c_float(arg)
    if isinstance(arg, ctypes._SimpleCData):
        return arg
    raise TypeError(f"Unsupported RTC kernel argument type: {type(arg).__name__}")


def _norm_dim3(dim: int | Sequence[int]) -> tuple[int, int, int]:
    if isinstance(dim, int):
        return (dim, 1, 1)
    if len(dim) == 1:
        return (int(dim[0]), 1, 1)
    if len(dim) == 2:
        return (int(dim[0]), int(dim[1]), 1)
    if len(dim) == 3:
        return (int(dim[0]), int(dim[1]), int(dim[2]))
    raise ValueError(f"Expected 1..3 grid/block dimensions, got {dim!r}")


class RTCModule:
    """A loaded CUBIN/HSACO module bound to a specific GPU device context."""

    def __init__(self, image: bytes, device: int | torch.device | None = None):
        self.device = torch.device("cuda" if device is None else device)
        self.rocm = is_rocm()
        self.lib = get_driver_lib()
        self._prefix = "hip" if self.rocm else "cu"
        self.handle = ctypes.c_void_p()

        with torch.cuda.device(self.device):
            # Ensure the device's primary CUDA/HIP context is initialized and active
            torch.cuda.current_stream(self.device)
            rc = getattr(self.lib, self._prefix + "ModuleLoadData")(ctypes.byref(self.handle), image)
            if rc != 0:
                raise RuntimeError(f"{self._prefix}ModuleLoadData failed with error {rc}")

    def get_kernel(
        self,
        name: str,
        block_dim: int | tuple[int, int, int],
        shared_bytes: int = 0,
    ) -> RTCKernel:
        if not self.handle.value:
            raise RuntimeError("RTCModule has been unloaded")
        fn = ctypes.c_void_p()
        rc = getattr(self.lib, self._prefix + "ModuleGetFunction")(
            ctypes.byref(fn), self.handle, name.encode("utf-8")
        )
        if rc != 0:
            raise RuntimeError(f"{self._prefix}ModuleGetFunction('{name}') failed with error {rc}")
        if not self.rocm and shared_bytes > 48 * 1024:
            rc = self.lib.cuFuncSetAttribute(fn, _CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared_bytes)
            if rc != 0:
                raise RuntimeError(f"cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE={shared_bytes}) failed with error {rc}")
        return RTCKernel(self, fn, name, _norm_dim3(block_dim), shared_bytes)

    def close(self) -> None:
        if self.handle and self.handle.value:
            try:
                getattr(self.lib, self._prefix + "ModuleUnload")(self.handle)
            except Exception:
                pass
            self.handle = ctypes.c_void_p()

    def __del__(self) -> None:
        self.close()


class RTCKernel:
    """A resolved CUfunction / hipFunction_t owned by an RTCModule."""

    def __init__(
        self,
        module: RTCModule,
        fn: ctypes.c_void_p,
        name: str,
        block_dim: tuple[int, int, int],
        shared_bytes: int = 0,
    ):
        self.module = module  # keeps CUmodule alive
        self.fn = fn
        self.name = name
        self.block_dim = block_dim
        self.shared_bytes = shared_bytes
        self._launch_fn = (
            module.lib.hipModuleLaunchKernel if module.rocm else module.lib.cuLaunchKernel
        )

    def max_active_blocks_per_sm(self, shared_bytes: int | None = None) -> int:
        sb = self.shared_bytes if shared_bytes is None else shared_bytes
        threads = self.block_dim[0] * self.block_dim[1] * self.block_dim[2]
        out = ctypes.c_int(0)
        with torch.cuda.device(self.module.device):
            if self.module.rocm:
                occ = getattr(self.module.lib, "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor", None)
                if occ is None:
                    return 0
                rc = occ(ctypes.byref(out), self.fn, threads, sb)
            else:
                rc = self.module.lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                    ctypes.byref(out), self.fn, threads, sb
                )
        if rc != 0:
            raise RuntimeError(f"Occupancy query for '{self.name}' failed with error {rc}")
        return out.value

    def launch(
        self,
        grid: int | Sequence[int],
        args: Sequence[Any],
        *,
        stream: int | torch.cuda.Stream | None = None,
        shared_bytes: int | None = None,
    ) -> None:
        gx, gy, gz = _norm_dim3(grid)
        bx, by, bz = self.block_dim
        sb = self.shared_bytes if shared_bytes is None else shared_bytes
        if stream is None:
            stream_ptr = torch.cuda.current_stream(self.module.device).cuda_stream
        elif isinstance(stream, int):
            stream_ptr = stream
        else:
            stream_ptr = stream.cuda_stream

        marshaled = [_marshal_arg(a) for a in args]
        if marshaled:
            ptrs = (ctypes.c_void_p * len(marshaled))(*(ctypes.addressof(v) for v in marshaled))
        else:
            ptrs = None

        rc = self._launch_fn(
            self.fn,
            gx, gy, gz,
            bx, by, bz,
            sb,
            ctypes.c_void_p(stream_ptr),
            ptrs,
            None,
        )
        if rc != 0:
            raise RuntimeError(f"Kernel launch '{self.name}' failed with error {rc}")


_loaded_modules: dict[tuple[int, str], RTCModule] = {}
_loaded_lock = threading.Lock()


def compile_kernel(
    source: str | bytes,
    entry_name: str,
    block_dim: int | tuple[int, int, int],
    *,
    shared_bytes: int = 0,
    name: str | None = None,
    defines: Mapping[str, Any] | None = None,
    options: Sequence[str] = (),
    headers: Mapping[str, str | bytes] | None = None,
    include_dirs: Sequence[str] = _DEFAULT_INCLUDE_DIRS,
    device: int | torch.device | None = None,
    cache_dir: str | None = None,
    use_cache: bool | None = None,
) -> RTCKernel:
    """Compile (or fetch from cache), load onto `device`, and return a ready-to-launch RTCKernel."""
    dev = torch.device("cuda" if device is None else device)
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    image = compile_image(
        source,
        name = name or f"{entry_name}.cu",
        defines = defines,
        options = options,
        headers = headers,
        include_dirs = include_dirs,
        device = dev,
        cache_dir = cache_dir,
        use_cache = use_cache,
    )
    img_key = (dev_idx, hashlib.sha256(image).hexdigest())
    with _loaded_lock:
        mod = _loaded_modules.get(img_key)
        if mod is None:
            mod = RTCModule(image, device = dev)
            _loaded_modules[img_key] = mod
    return mod.get_kernel(entry_name, block_dim, shared_bytes = shared_bytes)


def compile_for_cpp(
    source_paths: Sequence[str],
    defines: Sequence[tuple[str, str]],
    options: Sequence[str],
    device_id: int,
) -> bytes:
    """Entry point invoked by C++ rtc_get_or_compile() on a cold in-process cache miss."""
    return compile_files(
        source_paths,
        defines = dict(defines),
        options = options,
        device = device_id,
    )

