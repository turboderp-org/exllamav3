from __future__ import annotations
import numpy as np
import torch
from .device_copy import host_to_device, to_device

def copy_tokens(dst: torch.Tensor, src: torch.Tensor):
    """
    dst.copy_(src), on one thread for token ids in system memory: from 32k elements torch wakes all of its threads, which
    can take milliseconds if other processes keep some cores busy
    """
    if src.numel() >= 32768 and src.dtype == dst.dtype == torch.int64 and src.device.type == dst.device.type == "cpu":
        np.copyto(dst.numpy(), src.numpy())
    else:
        dst.copy_(src)


class SeqTensor:

    PAGE_SIZE = 256

    tensor: torch.Tensor | None
    seq_dim: int
    seq_len: int
    seq_cap: int

    def __init__(
        self,
        shape: tuple,
        dtype: torch.dtype,
        seq_dim: int,
        device: torch.device = "cpu",
        init_cap: int = -1
    ):
        if seq_dim < 0: seq_dim = len(shape) + seq_dim
        self.seq_dim = seq_dim
        self.seq_len = 0
        if init_cap == -1:
            init_cap = self.PAGE_SIZE
        else:
            init_cap = (init_cap // self.PAGE_SIZE + 1) * self.PAGE_SIZE
        shape = list(shape)
        shape[seq_dim] = self.seq_cap = init_cap
        shape = tuple(shape)
        # Lazily allocate inner Tensor object to avoid committing too much virtual memory, which can crash the
        # process on Windows
        # self.tensor = torch.empty(shape, dtype = dtype, device = device)
        self.init_shape = shape
        self.dtype = dtype
        self.device = device
        self.tensor = None

    def __len__(self):
        return self.seq_len

    def __bool__(self):
        return self.seq_len > 0

    def _ensure_init(self):
        if self.tensor is None:
            self.tensor = torch.empty(self.init_shape, dtype = self.dtype, device = self.device)

    @staticmethod
    def from_tensor(tensor: torch.Tensor, seq_dim: int):
        s = SeqTensor(tensor.shape, tensor.dtype, seq_dim, tensor.device, init_cap = tensor.shape[seq_dim])
        s.append(tensor)
        return s

    def clone(self, drop: int | None = None):
        if drop and drop <= self.seq_len:
            return SeqTensor.from_tensor(self.torch_slice(None, self.seq_len - drop), self.seq_dim)
        else:
            return SeqTensor.from_tensor(self.torch(), self.seq_dim)

    def clear(self):
        self.seq_len = 0

    def set(self, new_data: SeqTensor | torch.tensor | None = None):
        self.clear()
        self.append(new_data)

    def append(self, new_data: SeqTensor | torch.tensor | None):
        self._ensure_init()
        if new_data is None: return
        if isinstance(new_data, SeqTensor):
            new_data = new_data.torch()
        new_len = new_data.shape[self.seq_dim]
        end_pos = self.seq_len + new_len
        if end_pos >= self.seq_cap:
            # In proportion to the length, so that a long list is rarely copied
            new_cap = ((end_pos + end_pos // 8) // self.PAGE_SIZE + 1) * self.PAGE_SIZE
            grow_shape = list(new_data.shape)
            grow_shape[self.seq_dim] = new_cap
            grown = torch.empty(tuple(grow_shape), dtype = self.tensor.dtype, device = self.tensor.device)
            copy_tokens(grown.narrow(self.seq_dim, 0, self.seq_len), self.torch())
            self.tensor = grown
            self.seq_cap = new_cap
        s = self.tensor.narrow(self.seq_dim, self.seq_len, end_pos - self.seq_len)
        copy_tokens(s, new_data)
        self.seq_len += new_len

    def truncate(self, new_len: int):
        assert new_len <= self.seq_len
        self.seq_len = new_len

    def torch(self):
        self._ensure_init()
        s = self.tensor.narrow(self.seq_dim, 0, self.seq_len)
        return s

    def slice(self, a: int | None, b: int | None):
        return SeqTensor.from_tensor(self.torch_slice(a, b), self.seq_dim)

    def torch_slice(self, a: int | None, b: int | None):
        self._ensure_init()
        if a is None and b is None:
            return self.torch()
        elif b is None:
            s = self.tensor.narrow(self.seq_dim, a, self.seq_len - a)
        elif a is None:
            s = self.tensor.narrow(self.seq_dim, 0, b)
        else:
            s = self.tensor.narrow(self.seq_dim, a, b - a)
        return s


no_default = object()

def get_for_device(
    input_dict: dict,
    key: str | int,
    device: torch.device,
    default = no_default,
) -> torch.Tensor | None:
    """
    Read a tensor from a dict and ensure it is available on the specified device. Caches access per device and may
    break if the tensor is updated after being accessed in this way. Intended for tensors that are read-only for the
    lifetime of the dict, such as RoPE coefficients during a single forward pass.
    """
    if key not in input_dict and default is not no_default:
        return default

    v = input_dict[key]
    if v is None:
        return None

    cache = input_dict.get("dev_cache")
    if cache is None:
        cache = {}
        input_dict["dev_cache"] = cache

    # Key by tensor identity so the same tensor under two params keys (e.g. positions aliasing
    # cache_seqlens) uploads only once per device. The cache entry keeps the source tensor
    # alive so its id cannot be recycled within the lifetime of the dict
    cache_key = (id(v), device)
    hit = cache.get(cache_key)
    if hit is not None:
        return hit[1]

    # Tensors marked _static_dev_cache = True are never mutated in place and keep persistent
    # per-device copies (stored on the tensor itself) across forward passes
    if getattr(v, "_static_dev_cache", False):
        scache = v.__dict__.get("_static_dev_copies")
        if scache is None:
            scache = {}
            v._static_dev_copies = scache
        dv = scache.get(device)
        if dv is None:
            dv = to_device(v, device)
            scache[device] = dv
    else:
        # Host sources upload asynchronously: the copy is stream-ordered ahead of the kernels that
        # consume it, so the host never stalls, and a blocking copy here would wait out everything
        # queued on the device, a chunk still on its way from the device before it included.
        # Callers that reuse pinned staging buffers must not refill them until a sync point (the
        # generator syncs every iteration when collecting sampled tokens)
        if v.device.type == "cpu" and torch.device(device).type != "cpu":
            dv = host_to_device(v, device)
        else:
            dv = to_device(v, device)
    cache[cache_key] = (v, dv)
    return dv


buffered_aranges = {}
def buffered_arange(r: int, device: torch.device):
    if r not in buffered_aranges:
        buffered_aranges[r] = torch.arange(r)
    return get_for_device(buffered_aranges, r, device)

def buffered_interleaved_arange(r: int, k: int, device: torch.device):
    if (r, k) not in buffered_aranges:
        buffered_aranges[(r, k)] = torch.arange(r).repeat_interleave(k)
    return get_for_device(buffered_aranges, (r, k), device)


def to2(
    x: torch.Tensor,
    dtype1: torch.dtype | None,
    dtype2: torch.dtype | None = None
):
    if dtype1 is not None:
        x = x.to(dtype1)
    elif dtype2 is not None:
        x = x.to(dtype2)
    return x


def save_tensor_image(
    t: torch.Tensor,
    path: str,
):
    import matplotlib
    from PIL import Image

    t = t.detach().to("cpu", copy = True).float()

    k = 3
    _, sigma = t.mean(), t.std()
    lo, hi = -k * sigma, k * sigma
    t.clamp_(lo, hi)
    t -= lo
    t /= (hi - lo + 1e-8)

    rgba = matplotlib.colormaps["berlin"](t.numpy())
    rgb8 = (rgba[..., :3] * 255).astype("uint8")
    im = Image.fromarray(rgb8)
    im.save(path)


class GTensorCache:
    """
    Kept per-device tensors shared between modules, for SMALL decode-class buffers: a decode step is often CPU-bound,
    and reusing a buffer skips torch.empty. Anything sized by a prefill chunk or the context belongs to torch's
    caching allocator instead (which shares memory between modules just as well, and gives it back): a kept entry
    pins its VRAM for the life of the process. get_scratch() applies that rule for workspaces whose size follows a
    runtime row count.
    """

    # Row count up to which get_scratch() keeps a workspace (decode, MTP verify, small batches)
    SCRATCH_STATIC_ROWS = 32

    def __init__(self):
        self.cache = {}
        self.gen = 0

    def get(self, device, shape, dtype, x = ""):
        if type(device) is not torch.device:
            device = torch.device(device)
        tshape = shape if type(shape) is tuple else tuple(shape)
        key = (device, tshape, dtype, x)
        entry = self.cache.get(key)
        if entry is None:
            v = torch.empty(tshape, dtype = dtype, device = device)
            self.cache[key] = (1, v)
            return v
        refc, v = entry
        self.cache[key] = (refc + 1, v)
        return v

    def get_scratch(self, device, numel, dtype, x, rows: int, static_rows: int | None = None):
        """Flat workspace of numel elements for one call processing `rows` rows. Decode-class calls (rows up to
        static_rows, default SCRATCH_STATIC_ROWS) reuse a single kept backing per (device, dtype, tag), growing
        it in place if a larger decode call arrives; larger calls allocate transiently through the caching
        allocator (rounded up to a power of two so freed blocks reuse across chunk sizes). Must not be used for
        buffers a CUDA graph captures (those allocate at fixed max capacity via get())."""
        if type(device) is not torch.device:
            device = torch.device(device)
        if rows <= (self.SCRATCH_STATIC_ROWS if static_rows is None else static_rows):
            key = (device, None, dtype, x)
            entry = self.cache.get(key)
            if entry is not None:
                refc, v = entry
                if v.numel() >= numel:
                    self.cache[key] = (refc + 1, v)
                    return v[:numel]
            v = torch.empty((numel,), dtype = dtype, device = device)
            self.cache[key] = (1, v)
            return v
        nb = 1 << (numel - 1).bit_length() if numel > 1 else 1
        return torch.empty((nb,), dtype = dtype, device = device)[:numel]

    def drop_all(self):
        self.cache.clear()
        self.gen += 1

g_tensor_cache = GTensorCache()
