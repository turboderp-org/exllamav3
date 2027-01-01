"""
Multi-NUMA tensor-parallel (N-split) support for CPU-offloaded MoE experts, including a faux-NUMA
mode for testing multi-worker execution on single-node machines.

Kept isolated from the single-worker path: when `moe_cpu_numa_nodes` is unset (or resolves to a
single worker), none of this module's planning, binding, or slicing runs.
"""
from __future__ import annotations

import ctypes
import glob
import os
import sys
from dataclasses import dataclass, field

from .moe_cpu_affinity import default_worker_threads, plan_host_cpus, process_cpus

MOE_MAX_WORKERS = 8

# Linux set_mempolicy(MPOL_BIND, nodemask, maxnode) syscall numbers by arch
_MPOL_BIND = 2
_SYS_SET_MEMPOLICY = {
    "x86_64": 238,
    "aarch64": 235,
    "riscv64": 235,
    "ppc64le": 261,
    "s390x": 270,
    "i686": 276,
}


def parse_cpulist(text: str) -> list[int]:
    """Parse a Linux sysfs cpulist string (e.g. '0-7,16-23') into sorted logical CPU IDs."""
    cpus: list[int] = []
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo < 0 or hi < lo:
                raise ValueError(f"invalid cpulist range {part!r}")
            cpus.extend(range(lo, hi + 1))
        else:
            c = int(part)
            if c < 0:
                raise ValueError(f"negative CPU in cpulist {part!r}")
            cpus.append(c)
    return sorted(set(cpus))


def parse_numa_nodes(spec) -> str | tuple[str, int] | list[int] | None:
    """
    Parse `moe_cpu_numa_nodes` (`-mcn` / `--moe_cpu_numa_nodes`):
      - None / empty string -> None (disabled; single-worker path)
      - 'all'               -> 'all'
      - 'faux:N'            -> ('faux', N), simulates N (2..8) virtual NUMA nodes on one CPU
      - '0,1' / [0, 2]      -> list[int] of unique non-negative node IDs (2..8)
    """
    if spec is None:
        return None
    if isinstance(spec, str):
        s = spec.strip()
        if not s:
            return None
        low = s.lower()
        if low == "all":
            return "all"
        if low.startswith("faux:"):
            raw_n = low.split(":", 1)[1].strip()
            try:
                n = int(raw_n)
            except ValueError as e:
                raise ValueError(f"moe_cpu_numa_nodes: invalid faux count in {spec!r}") from e
            if not (2 <= n <= MOE_MAX_WORKERS):
                raise ValueError(f"moe_cpu_numa_nodes: faux node count must be 2..{MOE_MAX_WORKERS}, got {n}")
            return ("faux", n)
        parts = [p.strip() for p in s.split(",") if p.strip()]
        try:
            nodes = [int(p) for p in parts]
        except ValueError as e:
            raise ValueError(
                f"moe_cpu_numa_nodes: expected 'all', 'faux:N', or comma-separated node IDs, got {spec!r}"
            ) from e
    elif isinstance(spec, (list, tuple)):
        nodes = []
        for x in spec:
            if isinstance(x, bool) or not isinstance(x, int):
                raise ValueError(f"moe_cpu_numa_nodes: node IDs must be ints, got {x!r}")
            nodes.append(x)
        if not nodes:
            return None
    else:
        raise ValueError(f"moe_cpu_numa_nodes: unsupported value {spec!r}")

    if any(n < 0 for n in nodes):
        raise ValueError(f"moe_cpu_numa_nodes: negative node ID in {nodes}")
    if len(set(nodes)) != len(nodes):
        raise ValueError(f"moe_cpu_numa_nodes: duplicate node ID in {nodes}")
    if len(nodes) < 2:
        raise ValueError(f"moe_cpu_numa_nodes: explicit node list must name at least 2 nodes, got {nodes}")
    if len(nodes) > MOE_MAX_WORKERS:
        raise ValueError(f"moe_cpu_numa_nodes: at most {MOE_MAX_WORKERS} workers supported, got {len(nodes)}")
    return nodes


def numa_topology(allowed_cpus: set[int] | None = None, sysfs_root: str = "/sys/devices/system/node") -> dict[int, list[int]]:
    """
    Discover available Linux NUMA nodes as {node_id: sorted_lps}, intersected with the process's
    allowed CPU mask (honoring taskset / numactl / cgroups). Memory-only or masked-out nodes
    with no allowed CPUs are omitted.
    """
    if not sys.platform.startswith("linux"):
        return {}
    if allowed_cpus is None:
        try:
            allowed_cpus = set(process_cpus())
        except OSError:
            allowed_cpus = None
    topo: dict[int, list[int]] = {}
    for path in sorted(glob.glob(os.path.join(sysfs_root, "node[0-9]*"))):
        base = os.path.basename(path)
        try:
            nid = int(base[4:])
        except ValueError:
            continue
        cpulist_path = os.path.join(path, "cpulist")
        try:
            with open(cpulist_path, "r", encoding = "utf-8") as f:
                lps = parse_cpulist(f.read())
        except (OSError, ValueError):
            continue
        if allowed_cpus is not None:
            lps = [c for c in lps if c in allowed_cpus]
        if lps:
            topo[nid] = lps
    return dict(sorted(topo.items()))


def faux_numa_topology(num_nodes: int, raw_order: list[int], n_phys: int) -> dict[int, list[int]]:
    """
    Partition a single CPU's physical cores (and their matching SMT siblings) into `num_nodes`
    contiguous virtual NUMA nodes so the full multi-worker TP stack can be exercised on a
    single-node machine.
    """
    if n_phys < num_nodes:
        raise ValueError(
            f"faux-NUMA with {num_nodes} nodes requires at least {num_nodes} physical cores (found {n_phys})"
        )
    primaries = raw_order[:n_phys]
    siblings = raw_order[n_phys:]
    topo: dict[int, list[int]] = {}
    base = n_phys // num_nodes
    rem = n_phys % num_nodes
    cur = 0
    for nid in range(num_nodes):
        cnt = base + (1 if nid < rem else 0)
        p_slice = primaries[cur : cur + cnt]
        s_slice = [siblings[k] for k in range(cur, cur + cnt) if k < len(siblings)]
        topo[nid] = p_slice + s_slice
        cur += cnt
    return topo


def pci_device_numa_node(cuda_device_idx: int) -> int | None:
    """NUMA node of CUDA device `cuda_device_idx` from sysfs, or None if unknown / -1."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        import torch
        props = torch.cuda.get_device_properties(cuda_device_idx)
        domain = getattr(props, "pci_domain_id", None)
        bus = getattr(props, "pci_bus_id", None)
        dev = getattr(props, "pci_device_id", None)
        if domain is None or bus is None or dev is None:
            return None
        path = f"/sys/bus/pci/devices/{domain:04x}:{bus:02x}:{dev:02x}.0/numa_node"
        with open(path, "r", encoding = "utf-8") as f:
            nid = int(f.read().strip())
        return nid if nid >= 0 else None
    except Exception:
        return None


def bind_memory_to_node(node: int) -> bool:
    """
    Bind this process's future anonymous and memfd allocations to Linux NUMA `node` via
    set_mempolicy(MPOL_BIND). Returns True on success, False if unsupported or refused.
    """
    if not sys.platform.startswith("linux") or node < 0:
        return False
    nr = _SYS_SET_MEMPOLICY.get(os.uname().machine)
    if nr is None:
        return False
    libc = ctypes.CDLL(None, use_errno = True)
    libc.syscall.restype = ctypes.c_long
    bits_per_word = ctypes.sizeof(ctypes.c_ulong) * 8
    nwords = (node // bits_per_word) + 1
    mask = (ctypes.c_ulong * nwords)()
    mask[node // bits_per_word] = 1 << (node % bits_per_word)
    # Linux set_mempolicy maxnode is 1 + number of valid bits in nodemask
    maxnode = nwords * bits_per_word + 1
    rc = libc.syscall(
        ctypes.c_long(nr),
        ctypes.c_int(_MPOL_BIND),
        ctypes.byref(mask),
        ctypes.c_ulong(maxnode),
    )
    return rc == 0


def node_available_memory_kb(node: int, sysfs_root: str = "/sys/devices/system/node") -> int | None:
    """Approximate available (free + reclaimable file/slab) memory on NUMA `node` in KiB."""
    if not sys.platform.startswith("linux") or node < 0:
        return None
    path = os.path.join(sysfs_root, f"node{node}", "meminfo")
    vals: dict[str, int] = {}
    try:
        with open(path, "r", encoding = "utf-8") as f:
            for line in f:
                parts = line.split()
                # Format: "Node <id> <Key>: <value> kB"
                if len(parts) >= 4 and parts[0] == "Node":
                    key = parts[2].rstrip(":")
                    try:
                        vals[key] = int(parts[3])
                    except ValueError:
                        pass
    except OSError:
        return None
    if "MemFree" not in vals:
        return None
    reclaim = vals.get("Active(file)", 0) + vals.get("Inactive(file)", 0) + vals.get(
        "SReclaimable", vals.get("KReclaimable", 0)
    )
    return vals["MemFree"] + reclaim


def check_node_memory(need_bytes: int, node: int | None, context: str):
    """Fail fast if a bound NUMA node does not have enough free+reclaimable memory."""
    if node is None:
        return
    avail_kb = node_available_memory_kb(node)
    if avail_kb is None:
        return
    reserve_mb = int(os.environ.get("EXL3_HOST_MEM_RESERVE_MB", "1024"))
    avail_bytes = max(0, avail_kb * 1024 - reserve_mb * (1 << 20))
    if need_bytes > avail_bytes:
        raise RuntimeError(
            f"{context}: needs {need_bytes >> 20} MiB on NUMA node {node}, but only "
            f"{avail_bytes >> 20} MiB is available (keeping {reserve_mb} MiB reserve; "
            f"EXL3_HOST_MEM_RESERVE_MB overrides)"
        )


@dataclass
class NumaPlan:
    nodes: list[int]                    # logical/physical node IDs per worker (len == W >= 2)
    bind_nodes: list[int | None]        # node passed to bind_memory_to_node (None in faux mode)
    core_orders: list[list[int]]        # per-worker physical-first LP order
    threads: list[int]                  # per-worker compute pool thread count
    host_cpus: list[int] | None         # host-reserved LPs on the GPU's node (or None)
    is_faux: bool = False


def plan_numa_workers(
    spec,
    cuda_device_idx: int,
    host_cores: int,
    explicit_threads: int | None,
    raw_order: list[int],
    n_phys: int,
    topo_override: dict[int, list[int]] | None = None,
    gpu_node_override: int | None = None,
) -> NumaPlan | None:
    """
    Build a multi-worker NUMA placement plan from `moe_cpu_numa_nodes`, or return None when
    single-worker execution should be kept (unset spec, or 'all' on a 1-node machine).
    """
    parsed = parse_numa_nodes(spec)
    if parsed is None:
        return None

    is_faux = False
    if parsed == "all":
        env_faux = os.environ.get("EXL3_MOE_FAUX_NUMA", "").strip()
        if env_faux:
            parsed = parse_numa_nodes(f"faux:{env_faux}")

    if isinstance(parsed, tuple) and parsed[0] == "faux":
        is_faux = True
        w_count = parsed[1]
        topo = topo_override if topo_override is not None else faux_numa_topology(w_count, raw_order, n_phys)
        chosen = list(topo.keys())[:w_count]
    else:
        if not sys.platform.startswith("linux") and topo_override is None:
            raise RuntimeError("moe_cpu_numa_nodes is Linux-only (use 'faux:N' only for single-node testing)")
        topo = topo_override if topo_override is not None else numa_topology()
        if parsed == "all":
            if len(topo) < 2:
                print(" -- CPU MoE NUMA: fewer than 2 available NUMA nodes; using single worker", flush = True)
                return None
            if len(topo) > MOE_MAX_WORKERS:
                chosen = list(topo.keys())[:MOE_MAX_WORKERS]
            else:
                chosen = list(topo.keys())
        else:
            missing = [n for n in parsed if n not in topo]
            if missing:
                raise RuntimeError(
                    f"moe_cpu_numa_nodes: requested node(s) {missing} not available "
                    f"(available: {sorted(topo.keys())})"
                )
            chosen = list(parsed)

    primaries = raw_order[:n_phys]
    siblings = raw_order[n_phys:]
    gpu_node = gpu_node_override if gpu_node_override is not None else (
        None if is_faux else pci_device_numa_node(cuda_device_idx)
    )
    host_node = gpu_node if gpu_node in chosen else chosen[0]

    core_orders: list[list[int]] = []
    threads_list: list[int] = []
    host_cpus: list[int] | None = None

    for nid in chosen:
        allowed = set(topo[nid])
        n_prim = [c for c in primaries if c in allowed]
        n_sib = [c for c in siblings if c in allowed]
        # Fallback if raw_order had no topology info (e.g. EXL3_MOE_CPU_PIN=0 or synthetic)
        if not n_prim:
            n_prim = sorted(allowed)
            n_sib = []
        order = n_prim + n_sib
        core_orders.append(order)

        if explicit_threads is not None:
            t = max(1, int(explicit_threads))
        elif nid == host_node and host_cores > 0:
            t = default_worker_threads(len(n_prim), host_cores)
        else:
            t = max(1, len(n_prim))
        threads_list.append(t)

        if nid == host_node and host_cores > 0:
            host_cpus = plan_host_cpus(order, len(n_prim), t, host_cores)

    bind_nodes = [None if is_faux else nid for nid in chosen]
    return NumaPlan(
        nodes = chosen,
        bind_nodes = bind_nodes,
        core_orders = core_orders,
        threads = threads_list,
        host_cpus = host_cpus,
        is_faux = is_faux,
    )


def nsplit_slices(interm: int, num_workers: int) -> list[tuple[int, int]]:
    """
    Partition `interm` into `num_workers` contiguous slices on 128-column (Hadamard-128 / 8-tile)
    boundaries. Returns [(col0, col1), ...].
    """
    assert 1 <= num_workers <= MOE_MAX_WORKERS
    if interm % 128 != 0 or interm < 128 * num_workers:
        raise ValueError(
            f"Multi-NUMA N-split requires intermediate_size ({interm}) to be a multiple of 128 "
            f"and >= 128 * num_workers ({128 * num_workers})"
        )
    blocks = interm // 128
    base, rem = divmod(blocks, num_workers)
    slices: list[tuple[int, int]] = []
    col = 0
    for w in range(num_workers):
        width = (base + (1 if w < rem else 0)) * 128
        slices.append((col, col + width))
        col += width
    return slices


def nsplit_proj_layout(proj_dims: dict, slices: list[tuple[int, int]]) -> dict:
    """
    Compute per-worker projection byte sizes and offsets for a layer split along intermediate_size
    according to `slices` = [(col0, col1), ...].
    """
    gated = proj_dims.get("g") is not None
    w_proj_bytes: list[tuple[int, int, int]] = []
    w_expert_bytes: list[int] = []
    tile_starts = [c0 // 16 for c0, _ in slices]
    tile_counts = [(c1 - c0) // 16 for c0, c1 in slices]

    def tb(k, n, K):
        return (k // 16) * (n // 16) * int(16 * K) * 2

    for c0, c1 in slices:
        iw = c1 - c0
        gb = tb(proj_dims["g"][0], iw, proj_dims["g"][2]) if gated else 0
        ub = tb(proj_dims["u"][0], iw, proj_dims["u"][2])
        db = tb(iw, proj_dims["d"][1], proj_dims["d"][2])
        w_proj_bytes.append((gb, ub, db))
        w_expert_bytes.append(gb + ub + db)

    return dict(
        slices = slices,
        tile_starts = tile_starts,
        tile_counts = tile_counts,
        w_proj_bytes = w_proj_bytes,
        w_expert_bytes = w_expert_bytes,
    )


@dataclass
class ExtraWorker:
    """Parent-side state for NUMA workers 1..W-1 (worker 0 keeps MoeCpuHost's original fields)."""
    idx: int
    node: int
    bind_node: int | None
    core_order: list[int]
    threads: int
    proc: object = None
    conn: object = None
    _send_queue: object = None
    _sender: object = None
    acked: int = 0
    arena_maps: list = field(default_factory = list)
    arena_views: list = field(default_factory = list)
    arena_registered: int | None = None
    _arena_pending: tuple | None = None
    layer_blocks: list = field(default_factory = list)
    layer_auxloc: list = field(default_factory = list)
    # Populated in ensure_started()
    wviews: list = field(default_factory = list)
    stage_done_addr: list = field(default_factory = list)
    pinned_free_addr: list = field(default_factory = list)
    v_ready: object = None
    v_jobs_tail: object = None
    v_jobs_head: object = None
    v_jobs: object = None
    v_stage_tail: object = None
    v_stage_head: object = None
    v_stage_jobs: object = None
    wstage_off: int = 0
