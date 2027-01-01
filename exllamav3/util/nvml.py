"""Dedicated-memory queries for Windows CUDA devices using WDDM."""
import atexit
import ctypes
import os
from pathlib import Path
import threading


class _Memory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


_lock = threading.Lock()
_nvml = None
_nvml_failed = False
_device_cache: dict[str, tuple[ctypes.c_void_p, bool] | None] = {}
_warned: set[str] = set()


def _warn_once(key: str, message: str):
    if key not in _warned:
        _warned.add(key)
        print(f" !! {message}", flush = True)


def _reset_cache():
    """Clear cached NVML state (for tests)."""
    global _nvml, _nvml_failed
    with _lock:
        _nvml = None
        _nvml_failed = False
        _device_cache.clear()
        _warned.clear()


def _nvml_dll_candidates() -> list[str]:
    candidates = []
    # DCH drivers install NVML in System32; standard drivers use the NVSMI directory.
    sysroot = os.environ.get("SystemRoot")
    if sysroot:
        p = Path(sysroot) / "System32" / "nvml.dll"
        if p.is_file():
            candidates.append(str(p))
    prog64 = os.environ.get("ProgramW6432")
    if prog64:
        p = Path(prog64) / "NVIDIA Corporation" / "NVSMI" / "nvml.dll"
        if p.is_file():
            candidates.append(str(p))
    candidates.append("nvml.dll")
    return candidates


def _init_nvml():
    global _nvml, _nvml_failed
    with _lock:
        if _nvml is not None:
            return _nvml
        if _nvml_failed:
            return None

        nvml = None
        last_error = None
        for path in _nvml_dll_candidates():
            try:
                nvml = ctypes.CDLL(path)
                break
            except OSError as error:
                last_error = error
        if nvml is None:
            _nvml_failed = True
            _warn_once(
                "init",
                f"EXL3_WDDM_NVML_FREE: cannot load nvml.dll ({last_error}); "
                "falling back to CUDA memory queries",
            )
            return None

        try:
            for name, args in (
                ("nvmlInit_v2", []),
                ("nvmlShutdown", []),
                ("nvmlDeviceGetHandleByUUID", [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]),
                ("nvmlDeviceGetDriverModel", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint),
                                              ctypes.POINTER(ctypes.c_uint)]),
                ("nvmlDeviceGetMemoryInfo", [ctypes.c_void_p, ctypes.POINTER(_Memory)]),
            ):
                function = getattr(nvml, name)
                function.argtypes = args
                function.restype = ctypes.c_int
        except AttributeError as error:
            _nvml_failed = True
            _warn_once(
                "init",
                f"EXL3_WDDM_NVML_FREE: incomplete nvml.dll ({error}); "
                "falling back to CUDA memory queries",
            )
            return None

        rc = nvml.nvmlInit_v2()
        if rc != 0:
            _nvml_failed = True
            _warn_once(
                "init",
                f"EXL3_WDDM_NVML_FREE: nvmlInit_v2 failed with NVML error {rc}; "
                "falling back to CUDA memory queries",
            )
            return None

        atexit.register(nvml.nvmlShutdown)
        _nvml = nvml
        return _nvml


def _get_device(uuid: str):
    nvml = _init_nvml()
    if nvml is None:
        return None
    # CUDA ordinals can differ from NVML ordinals, especially with CUDA_VISIBLE_DEVICES
    # or CUDA_DEVICE_ORDER, so always resolve the handle by hardware UUID.
    key = uuid if uuid.startswith("GPU-") else "GPU-" + uuid
    with _lock:
        if key in _device_cache:
            return _device_cache[key]
        handle = ctypes.c_void_p()
        rc = nvml.nvmlDeviceGetHandleByUUID(key.encode("ascii"), ctypes.byref(handle))
        if rc != 0:
            _warn_once(
                f"dev:{key}",
                f"EXL3_WDDM_NVML_FREE: nvmlDeviceGetHandleByUUID({key}) failed with NVML error {rc}; "
                "falling back to CUDA memory queries",
            )
            _device_cache[key] = None
            return None
        current, pending = ctypes.c_uint(), ctypes.c_uint()
        rc = nvml.nvmlDeviceGetDriverModel(handle, ctypes.byref(current), ctypes.byref(pending))
        if rc != 0:
            _warn_once(
                f"dev:{key}",
                f"EXL3_WDDM_NVML_FREE: nvmlDeviceGetDriverModel({key}) failed with NVML error {rc}; "
                "falling back to CUDA memory queries",
            )
            _device_cache[key] = None
            return None
        entry = (handle, current.value == 0)  # NVML_DRIVER_WDDM
        _device_cache[key] = entry
        return entry


def get_wddm_free_memory(uuid: str) -> int | None:
    entry = _get_device(uuid)
    if entry is None:
        return None
    handle, wddm = entry
    if not wddm:
        return None
    nvml = _init_nvml()
    if nvml is None:
        return None
    value = _Memory()
    rc = nvml.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(value))
    if rc != 0:
        _warn_once(
            f"mem:{uuid}",
            f"EXL3_WDDM_NVML_FREE: nvmlDeviceGetMemoryInfo failed with NVML error {rc}; "
            "falling back to CUDA memory queries",
        )
        return None
    if value.total == 0 or value.free > value.total:
        _warn_once(
            f"mem:{uuid}",
            f"EXL3_WDDM_NVML_FREE: invalid NVML memory info (free={value.free}, total={value.total}); "
            "falling back to CUDA memory queries",
        )
        return None
    return int(value.free)
