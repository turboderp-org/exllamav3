"""
Kernels compiled at run time by NVRTC (hipRTC on ROCm) from sources under exllamav3_ext, one image per shape, the way the
Triton kernels are. torch ships and links the compiler, so nothing else has to be installed.
"""

import ctypes
import os
import sys

import torch

from ...ext import exllamav3_ext as ext
from ...util.backend import ROCM

_EXT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "exllamav3_ext")
_libs = {}


def _lib(windows: str, linux: str):
    if linux not in _libs:
        # The extension links the whole HIP runtime; on CUDA both libraries are already loaded by torch
        _libs[linux] = ctypes.CDLL(ext.__file__ if ROCM else windows if sys.platform == "win32" else linux)
    return _libs[linux]


def compile_image(paths: list[str], defines: dict, options: list[str]) -> bytes:
    """The device code of the sources exllamav3_ext/<path>, one after the other, with the given macros"""
    major = (torch.version.cuda or "0").split(".")[0]
    lib, prefix = _lib(f"nvrtc64_{major}0_0.dll", f"libnvrtc.so.{major}"), "hiprtc" if ROCM else "nvrtc"
    call = lambda name, *args: getattr(lib, prefix + name)(*args)
    program, size = ctypes.c_void_p(), ctypes.c_size_t()

    def read(size_fn: str, fn: str) -> bytes:
        call(size_fn, program, ctypes.byref(size))
        data = ctypes.create_string_buffer(size.value)
        call(fn, program, data)
        return data.raw

    source = b""
    for path in paths:
        with open(os.path.join(_EXT_DIR, path), "rb") as f:
            source += b'#line 1 "%s"\n' % path.encode() + f.read()
    call("CreateProgram", ctypes.byref(program), source, os.path.basename(paths[-1]).encode(), 0, None, None)
    try:
        argv = [o.encode() for o in (*options, *(f"-D{k}={v!r}" for k, v in defines.items()))]
        if call("CompileProgram", program, len(argv), (ctypes.c_char_p * len(argv))(*argv)):
            raise RuntimeError(read("GetProgramLogSize", "GetProgramLog").decode(errors = "replace")[:2000])
        return read("GetCodeSize", "GetCode") if ROCM else read("GetCUBINSize", "GetCUBIN")
    finally:
        call("DestroyProgram", ctypes.byref(program))
