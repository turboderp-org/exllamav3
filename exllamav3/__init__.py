import os

# ROCm: the profiler tool registration torch loads for torch.profiler leaves the HSA runtime's event
# thread spinning on a core for the life of the process, from the first device operation on. Off unless
# the variable is already set (ROCPROFILER_REGISTER_ENABLED=1 restores it, and with it the device events
# in torch.profiler traces). Has no effect on CUDA builds. Set before torch is imported so it is in place
# however early the host touches the device
os.environ.setdefault("ROCPROFILER_REGISTER_ENABLED", "0")

# Triton 3.9 warns when TRITON_DEFAULT_FP_FUSION is unset and will flip the default to disabled
# in Triton 3.10 (disabling FP contraction / passing --fmad=false to ptxas). Keep FMA fusion
# enabled unless explicitly overridden; deterministic TP paths use C++/CUDA/HIP kernels, not Triton
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

try:
    import torch
except ImportError as e:
    raise RuntimeError(
        "PyTorch is required but not installed. exllamav3 deliberately does not install "
        "a default torch because it must match your CUDA setup; install a matching build "
        "first (for example `uv pip install torch --torch-backend=auto`, or select a CUDA "
        "flavor extra such as `uv sync --extra cu130`). "
        "See the README (\"Building from source\") for all install variants. "
        "https://github.com/turboderp-org/exllamav3"
    ) from e


def _default_allocator_settings():
    """
    Expandable segments for the CUDA caching allocator, unless the user configured the
    allocator themselves.

    The runtime setter works before CUDA is initialized and also applies to every segment
    created after it, so hosts that already touched CUDA before importing the library still
    get it for the model.

    Skipped on Windows (virtual-memory API support is uneven there) and on torch builds that reject
    the option. On ROCm only EXL3_EXPANDABLE_SEGMENTS=1 turns it on here: where the driver cannot
    reserve virtual address ranges every later allocation fails, so by default it is tried on each
    device before a load (util/memory.py: check_expandable_segments). Respect PYTORCH_ALLOC_CONF on both
    backends, as well as their backend-specific allocator variables.
    """
    import os, sys
    if sys.platform == "win32":
        return
    if "PYTORCH_ALLOC_CONF" in os.environ or "PYTORCH_CUDA_ALLOC_CONF" in os.environ:
        return
    if torch.version.hip:
        if os.environ.get("EXL3_EXPANDABLE_SEGMENTS") != "1":
            return
        if "PYTORCH_HIP_ALLOC_CONF" in os.environ:
            return
    elif os.environ.get("EXL3_EXPANDABLE_SEGMENTS", "1") == "0":
        return
    try:
        # torch >= 2.13 exposes the setter on the accelerator API and deprecates the cuda one
        setter = getattr(torch._C, "_accelerator_setAllocatorSettings", None) \
            or torch.cuda.memory._set_allocator_settings
        setter("expandable_segments:True")
    except Exception:
        pass

_default_allocator_settings()


def _default_triton_backend():
    """
    On a ROCm torch, point Triton at its AMD backend. With an NVIDIA driver also installed, both
    Triton backends report themselves active and Triton refuses to choose between them.
    """
    import os
    if torch.version.hip:
        os.environ.setdefault("TRITON_DEFAULT_BACKEND", "amd")

_default_triton_backend()

from .model.config import Config
from .model.model import Model
from .tokenizer import Tokenizer, MMEmbedding
from .cache import Cache, CacheLayer_fp16, CacheLayer_quant
from .generator import Generator, Job, AsyncGenerator, AsyncJob, Filter, FormatronFilter, LLGuidanceFilter
from .generator.sampler import *