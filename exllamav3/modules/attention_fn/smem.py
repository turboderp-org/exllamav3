"""
Shared-memory budget for the Triton attention kernels.

The tile configs in this package are sized for the ~100 KB of dynamic shared memory that Ampere
and later grant a block. Older parts grant less (Turing: 64 KB), and Triton does not shrink a
tile on its own: a kernel whose compiled footprint exceeds the limit fails at launch with
OutOfResources. Guessing per-architecture tiles is unreliable because the footprint of the same
config differs between architectures (no cp.async pipelining below sm_80, for one), so each
launch site lists a ladder of configs instead -- the stock config first, then progressively
smaller tiles -- and pick_config() walks it with compile-only warmups, taking the first whose
measured footprint fits the device. Picks are cached per launch key, so the walk is paid once
per kernel family, and on a full-budget device the first candidate always fits, which is exactly
the compile the launch would have done anyway.
"""

import os
import torch

_limit = {}
_cap = {}
# Test override: pretend the device grants at most this many bytes, to exercise the ladders on
# any GPU (the picks then reflect this device's footprints, not the smaller device's)
_env_limit = int(os.environ.get("EXL3_TRITON_SMEM_LIMIT", "0") or "0")
# EXL3_TRITON_SMEM_DEBUG=1 prints every pick with its measured footprint
_debug = bool(os.environ.get("EXL3_TRITON_SMEM_DEBUG"))
_picks = {}


class NoFittingConfig(RuntimeError):
    """No candidate in a ladder fits the device's shared memory. Callers with an alternative
    formulation of the same computation catch this and take it; the miss is cached, so the
    probe cost is paid once per launch key."""


def _dev_index(device) -> int:
    idx = device.index if hasattr(device, "index") else device
    return torch.cuda.current_device() if idx is None else idx


def device_capability(device) -> tuple[int, int]:
    """Cached compute capability (major, minor) for a CUDA/ROCm device."""
    idx = _dev_index(device)
    cap = _cap.get(idx)
    if cap is None:
        cap = _cap[idx] = torch.cuda.get_device_capability(idx)
    return cap


def smem_limit(device) -> int:
    """Dynamic shared memory per block the device grants (the opt-in maximum), in bytes."""
    idx = _dev_index(device)
    lim = _limit.get(idx)
    if lim is None:
        props = torch.cuda.get_device_properties(idx)
        lim = getattr(props, "shared_memory_per_block_optin", 0)
        if not lim and torch.version.hip:
            # ROCm has no opt-in tier (the property is absent): the per-block LDS is the limit
            lim = props.shared_memory_per_block
        if not lim:
            lim = 64 * 1024 if props.major < 8 else 96 * 1024
        if _env_limit:
            lim = min(lim, _env_limit)
        _limit[idx] = lim
    return lim


def cached_config(device, name: str, key):
    """Return the cached config for (device, name, key), or None if not yet picked (or failed)."""
    idx = _dev_index(device)
    full_key = (device_capability(idx), smem_limit(idx), name, key)
    cfg = _picks.get(full_key)
    return cfg


def pick_config(device, name: str, key, candidates, probe):
    """First config in `candidates` whose compiled kernel fits the device's shared memory.

    probe(cfg) compiles the kernel for that config without launching it and returns the
    footprint in bytes (see shared_bytes). `key` must cover every launch constant the footprint
    depends on; the pick is cached per (device architecture, limit, name, key). Raises
    NoFittingConfig when no candidate fits (also cached).
    """
    idx = _dev_index(device)
    limit = smem_limit(idx)
    full_key = (device_capability(idx), limit, name, key)
    cfg = _picks.get(full_key, ...)
    if cfg is None:
        raise NoFittingConfig(f"{name}: no tile configuration fits the device's {limit} B of dynamic shared memory")
    if cfg is not ...:
        return cfg
    need = None
    for cand in candidates:
        need = probe(cand)
        if _debug:
            print(f" -- smem: {name} {key} config {cand}: {need} B ({'fits' if need <= limit else 'over'} {limit} B)", flush = True)
        if need <= limit:
            _picks[full_key] = cand
            return cand
    _picks[full_key] = None
    raise NoFittingConfig(
        f"{name}: no tile configuration fits the device's {limit} B of dynamic shared memory "
        f"(the smallest candidate needs {need} B)"
    )


def pick_fastest_config(device, name: str, key, candidates, probe, bench):
    """Fastest shared-memory-fitting config in `candidates`, measured once per (arch, limit, name, key).

    probe(cfg) compiles the kernel without launching it and returns shared memory in bytes.
    bench(cfg) launches the kernel once on the caller's live (read-only input, idempotent output)
    arguments. All fitting candidates are timed on CUDA events (1 warmup + 2 timed launches) and
    the winner is cached in `_picks`, eliminating hand-tuned per-architecture tile guess tables.
    Falls back to the first fitting candidate if called during CUDA graph capture.
    """
    idx = _dev_index(device)
    limit = smem_limit(idx)
    full_key = (device_capability(idx), limit, name, key)
    cfg = _picks.get(full_key, ...)
    if cfg is None:
        raise NoFittingConfig(f"{name}: no tile configuration fits the device's {limit} B of dynamic shared memory")
    if cfg is not ...:
        return cfg

    fitting = []
    last_need = None
    for cand in candidates:
        need = probe(cand)
        last_need = need
        if need <= limit:
            fitting.append((cand, need))
        elif _debug:
            print(f" -- smem: {name} {key} config {cand}: {need} B (over {limit} B)", flush = True)

    if not fitting:
        _picks[full_key] = None
        raise NoFittingConfig(
            f"{name}: no tile configuration fits the device's {limit} B of dynamic shared memory "
            f"(the smallest candidate needs {last_need} B)"
        )

    if len(fitting) == 1 or torch.cuda.is_current_stream_capturing():
        best = fitting[0][0]
        if _debug:
            print(f" -- smem: {name} {key} config {best}: {fitting[0][1]} B (only fit / capture)", flush = True)
        _picks[full_key] = best
        return best

    best_cfg = fitting[0][0]
    best_ms = float("inf")
    s_ev = torch.cuda.Event(enable_timing = True)
    e_ev = torch.cuda.Event(enable_timing = True)
    for cand, need in fitting:
        bench(cand)
        s_ev.record()
        bench(cand)
        bench(cand)
        e_ev.record()
        e_ev.synchronize()
        ms = s_ev.elapsed_time(e_ev) * 0.5
        if _debug:
            print(f" -- smem: {name} {key} config {cand}: {need} B, {ms:.3f} ms", flush = True)
        if ms < best_ms:
            best_ms = ms
            best_cfg = cand
    if _debug:
        print(f" -- smem: {name} {key} -> picked {best_cfg} ({best_ms:.3f} ms)", flush = True)
    _picks[full_key] = best_cfg
    return best_cfg


def shared_bytes(kernel, args, **kwargs) -> int:
    """Compile-only warmup of a JIT kernel with the launch's real arguments; the launch grid does
    not affect the footprint. The compile is cached by Triton, so the eventual launch reuses it."""
    return kernel.run(*args, grid = (1,), warmup = True, **kwargs).metadata.shared


def tile_ladder(block_m: int, block_n: int, num_warps: int, num_stages: int,
                min_m: int = 16, min_n: int = 16):
    """Stock (block_m, block_n, num_warps, num_stages) first, then halving q tiles at the same
    kv tile, then the same at a halved kv tile. Warps follow the q tile so each warp keeps whole
    16-row MMA tiles."""
    cands = [(block_m, block_n, num_warps, num_stages)]
    bn = block_n
    while bn >= min_n:
        bm = block_m
        while bm >= min_m:
            c = (bm, bn, max(1, min(num_warps, bm // 16)), num_stages)
            if c not in cands:
                cands.append(c)
            bm //= 2
        bn //= 2
    return cands


def halving_ladder(value: int, minimum: int = 16):
    """value, value / 2, ... down to `minimum` (single-parameter ladders such as a kv tile). The
    stock value always leads, even when it is already below the minimum."""
    cands = [value]
    while value // 2 >= minimum:
        value //= 2
        cands.append(value)
    return cands
