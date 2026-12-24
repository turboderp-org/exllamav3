"""
Unit and kernel tests for multi-NUMA tensor-parallel (N-split) CPU MoE offload
(moe_cpu_numa.py, safetensors.read_tensor_slice, moe_unswizzle_trellis_nsplit,
moe_split_collect_add multi-worker reduction, and N-split CPU kernel parity).
"""
import os
import subprocess
import sys
import textwrap

import pytest
import torch
from safetensors.torch import save_file

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.loader.safetensors import SafetensorsCollection
from exllamav3.model import moe_cpu_numa as numa
from exllamav3.model.moe_cpu_host import _copy_repacked


# ---------------------------------------------------------------------------
# Topology, option parsing, faux-NUMA, and memory binding (CPU-only)
# ---------------------------------------------------------------------------

@pytest.mark.nogpu
def test_parse_numa_nodes():
    assert numa.parse_numa_nodes(None) is None
    assert numa.parse_numa_nodes("  ") is None
    assert numa.parse_numa_nodes("ALL") == "all"
    assert numa.parse_numa_nodes("faux:2") == ("faux", 2)
    assert numa.parse_numa_nodes(" FAUX:4 ") == ("faux", 4)
    assert numa.parse_numa_nodes("2, 0") == [2, 0]
    assert numa.parse_numa_nodes([1, 3]) == [1, 3]
    for bad in ("0", "0,0", "0,x", "auto", "faux:1", "faux:9", "faux:abc", [-1, 0], [0, 1, 2, 3, 4, 5, 6, 7, 8]):
        with pytest.raises(ValueError):
            numa.parse_numa_nodes(bad)


@pytest.mark.nogpu
def test_parse_cpulist():
    assert numa.parse_cpulist("0-3,8,10-11\n") == [0, 1, 2, 3, 8, 10, 11]
    assert numa.parse_cpulist("") == []


@pytest.mark.nogpu
def test_plan_numa_workers_synthetic_and_faux():
    # Synthetic 2-socket, 8 phys cores per socket + 8 SMT siblings per socket
    raw_order = list(range(16)) + list(range(16, 32))
    topo2 = {
        0: list(range(0, 8)) + list(range(16, 24)),
        1: list(range(8, 16)) + list(range(24, 32)),
    }
    plan = numa.plan_numa_workers(
        "all", cuda_device_idx = 0, host_cores = 1, explicit_threads = None,
        raw_order = raw_order, n_phys = 16, topo_override = topo2, gpu_node_override = 1,
    )
    assert plan is not None
    assert plan.nodes == [0, 1]
    assert plan.bind_nodes == [0, 1]
    assert plan.is_faux is False
    # Node 1 hosts the GPU, so it reserves 1 core for the host (7 worker threads), node 0 gets all 8
    assert plan.threads == [8, 7]
    assert plan.host_cpus == [15, 31]
    # Workers have completely disjoint physical core sets and never overlap host_cpus
    w0_used = set(plan.core_orders[0][:plan.threads[0]])
    w1_used = set(plan.core_orders[1][:plan.threads[1]])
    assert w0_used.isdisjoint(w1_used)
    assert set(plan.host_cpus).isdisjoint(w0_used | w1_used)

    # Single-node machine with "all" falls back to None (single worker)
    topo1 = {0: raw_order}
    assert numa.plan_numa_workers(
        "all", 0, 1, None, raw_order, 16, topo_override = topo1, gpu_node_override = 0
    ) is None

    # Faux-NUMA on a single-node machine partitions cores cleanly into 4 disjoint virtual nodes
    fplan = numa.plan_numa_workers("faux:4", 0, 1, None, raw_order, 16)
    assert fplan is not None
    assert fplan.is_faux is True
    assert fplan.nodes == [0, 1, 2, 3]
    assert fplan.bind_nodes == [None, None, None, None]
    assert fplan.threads == [3, 4, 4, 4]
    assert fplan.host_cpus == [3, 19]
    used = [set(fplan.core_orders[w][:fplan.threads[w]]) for w in range(4)]
    for i in range(4):
        assert used[i].isdisjoint(set(fplan.host_cpus))
        for j in range(i + 1, 4):
            assert used[i].isdisjoint(used[j])


@pytest.mark.nogpu
def test_nsplit_slices_and_layout():
    assert numa.nsplit_slices(1024, 2) == [(0, 512), (512, 1024)]
    assert numa.nsplit_slices(896, 3) == [(0, 384), (384, 640), (640, 896)]
    for bad_i, bad_w in ((192, 2), (256, 3), (384, 4)):
        with pytest.raises(ValueError):
            numa.nsplit_slices(bad_i, bad_w)
    pd = {"g": (256, 896, 4.0), "u": (256, 896, 4.0), "d": (896, 256, 4.0)}
    lay = numa.nsplit_proj_layout(pd, numa.nsplit_slices(896, 3))
    full_eb = sum((k // 16) * (n // 16) * int(16 * K) * 2 for k, n, K in pd.values())
    assert sum(lay["w_expert_bytes"]) == full_eb
    assert lay["tile_starts"] == [0, 24, 40]
    assert lay["tile_counts"] == [24, 16, 16]


@pytest.mark.nogpu
def test_check_node_memory_and_bind_node0(monkeypatch):
    monkeypatch.setenv("EXL3_HOST_MEM_RESERVE_MB", "1")
    monkeypatch.setattr(numa, "node_available_memory_kb", lambda n: 4096)
    numa.check_node_memory(2 << 20, 0, "test")
    with pytest.raises(RuntimeError, match = "NUMA node 0"):
        numa.check_node_memory(4 << 20, 0, "test")
    numa.check_node_memory(1 << 40, None, "test")

    if not sys.platform.startswith("linux") or not numa.numa_topology():
        return
    node = next(iter(numa.numa_topology()))
    child = textwrap.dedent("""
        import ctypes, mmap, os, re, sys
        import exllamav3.model.moe_cpu_numa as m_numa
        node = int(sys.argv[1])
        assert m_numa.bind_memory_to_node(node)
        def nodes_of(buf):
            addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
            with open("/proc/self/numa_maps") as f:
                line = next(l for l in f if l.startswith(f"{addr:x} "))
            return {int(x) for x in re.findall(r" N(\\d+)=", line)}
        priv = mmap.mmap(-1, 4 << 20, mmap.MAP_PRIVATE, mmap.PROT_READ | mmap.PROT_WRITE)
        priv.madvise(mmap.MADV_DONTFORK)
        priv[:] = b"\\x01" * len(priv)
        assert nodes_of(priv) == {node}
        fd = os.memfd_create("exl3_numa_test")
        os.posix_fallocate(fd, 0, 4 << 20)
        sh = mmap.mmap(fd, 4 << 20, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        os.close(fd)
        sh[:] = b"\\x02" * len(sh)
        assert nodes_of(sh) == {node}
    """)
    subprocess.run([sys.executable, "-c", child, str(node)], check = True)


@pytest.mark.nogpu
def test_safetensors_read_tensor_slice(tmp_path):
    t3 = torch.randint(-32768, 32767, (16, 24, 64), dtype = torch.int16)
    v1 = torch.randn(384, dtype = torch.float32)
    vb = torch.randn(384, dtype = torch.bfloat16)
    save_file({"w.trellis": t3, "w.svh": v1, "w.bias": vb}, str(tmp_path / "model.safetensors"))

    stc = SafetensorsCollection(str(tmp_path))
    try:
        assert torch.equal(stc.read_tensor_slice("w.trellis", 0, 4, 12), t3[4:12])
        assert torch.equal(stc.read_tensor_slice("w.trellis", 1, 8, 24), t3[:, 8:24, :])
        assert torch.equal(stc.read_tensor_slice("w.svh", 0, 128, 256, float2half = True), v1[128:256].half())
        assert torch.equal(stc.read_tensor_slice("w.bias", 0, 0, 128, float2half = True), vb[:128].half())
        assert stc.read_tensor_slice("w.missing", 0, 0, 16, optional = True) is None
    finally:
        stc.close()


# ---------------------------------------------------------------------------
# N-split CPU kernel math parity (CPU-only)
# ---------------------------------------------------------------------------

def _rand_expert(H, I, K, gated, with_bias, gen):
    ps = int(16 * K)
    def mk_proj(k, n, has_b):
        tr = torch.randint(-32768, 32767, (k // 16, n // 16, ps), dtype = torch.int16, generator = gen)
        suh = torch.where(torch.rand(k, generator = gen) > 0.5, 1.0, -1.0).half()
        svh = torch.where(torch.rand(n, generator = gen) > 0.5, 1.0, -1.0).half()
        bias = (torch.randn(n, generator = gen) * 0.1).half() if has_b else None
        return tr, suh, svh, bias
    g = mk_proj(H, I, with_bias) if gated else None
    u = mk_proj(H, I, with_bias)
    d = mk_proj(I, H, with_bias)
    return g, u, d


def _pack(t, K):
    grp = int(ext.exl3_moe_cpu_swizzle_group(K))
    pln = int(ext.exl3_moe_cpu_planar_layout(K)) if grp else 0
    if not grp:
        return t.contiguous()
    out = torch.empty_like(t)
    _copy_repacked(out, t, grp, pln)
    return out


@pytest.mark.nogpu
@pytest.mark.parametrize("act, gated, lim1, lim2", [
    (0, True, 0.0, 0.0),     # silu
    (1, True, 0.0, 0.0),     # gelu
    (2, False, 0.0, 0.0),    # gateless relu2
    (3, True, 7.0, 0.0),     # swiglu_oai
    (5, True, 5.0, 6.0),     # swiglu_softcap
])
@pytest.mark.parametrize("W, I, K, with_bias", [
    (2, 512, 4.0, True),
    (3, 640, 2.5, False),    # uneven 128-col split + fractional bitrate
    (4, 512, 8.0, True),
])
def test_nsplit_cpu_kernel_parity(act, gated, lim1, lim2, W, I, K, with_bias):
    H = 256
    E = 4
    gen = torch.Generator().manual_seed(1234 + act * 17 + W)
    experts = [_rand_expert(H, I, K, gated, with_bias, gen) for _ in range(E)]

    def make_layer(exps):
        gs = [e[0] for e in exps] if gated else []
        us = [e[1] for e in exps]
        ds = [e[2] for e in exps]
        return ext.exl3_moe_cpu_make_layer(
            [_pack(t[0], K) for t in gs], [t[1] for t in gs], [t[2] for t in gs],
            [_pack(t[0], K) for t in us], [t[1] for t in us], [t[2] for t in us],
            [_pack(t[0], K) for t in ds], [t[1] for t in ds], [t[2] for t in ds],
            [t[3] for t in gs] if (gated and with_bias) else [],
            [t[3] for t in us] if with_bias else [],
            [t[3] for t in ds] if (with_bias and ds[0][3] is not None) else [],
            act, lim1, lim2, 1,
        )

    slices = numa.nsplit_slices(I, W)
    h_full = make_layer(experts)
    h_workers = []
    for wi, (c0, c1) in enumerate(slices):
        t0, t1 = c0 // 16, c1 // 16
        w_exps = []
        for g, u, d in experts:
            gw = (g[0][:, t0:t1, :].contiguous(), g[1], g[2][c0:c1].contiguous(),
                  g[3][c0:c1].contiguous() if g[3] is not None else None) if gated else None
            uw = (u[0][:, t0:t1, :].contiguous(), u[1], u[2][c0:c1].contiguous(),
                  u[3][c0:c1].contiguous() if u[3] is not None else None)
            dw = (d[0][t0:t1, :, :].contiguous(), d[1][c0:c1].contiguous(), d[2],
                  d[3] if (wi == 0 and d[3] is not None) else None)
            w_exps.append((gw, uw, dw))
        h_workers.append(make_layer(w_exps))

    try:
        for rows in (1, 5):
            x = (torch.randn(rows, H, generator = gen) * 0.5).half()
            sel = torch.randint(0, E, (rows, 2), dtype = torch.int64, generator = gen)
            wts = torch.softmax(torch.randn(rows, 2, generator = gen), dim = -1).half()
            ref = torch.zeros(rows, H, dtype = torch.float32)
            ext.exl3_moe_cpu_forward(h_full, x, sel, wts, ref, 2)
            got = torch.zeros(rows, H, dtype = torch.float32)
            for hw in h_workers:
                part = torch.zeros(rows, H, dtype = torch.float32)
                ext.exl3_moe_cpu_forward(hw, x, sel, wts, part, 2)
                got += part
            # Each worker quantizes its own I_w slice of the intermediate activations to int8
            # independently (tighter dynamic range per slice), so N-split agrees with the full
            # int8-GEMV within ~1% relative RMS (exact on scalar/fp32).
            rel_rms = float((got - ref).norm() / ref.norm().clamp_min(1e-6))
            assert rel_rms < 0.015, f"N-split rel_rms={rel_rms:.4f} (act={act}, W={W}, K={K})"
    finally:
        ext.exl3_moe_cpu_free_layer(h_full)
        for hw in h_workers:
            ext.exl3_moe_cpu_free_layer(hw)


# ---------------------------------------------------------------------------
# GPU kernels: moe_unswizzle_trellis_nsplit and multi-worker moe_split_collect_add
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("K, group, planar", [
    (4.0, 0, 0),
    (4.0, 8, 0),
    (4.0, 2, 1),
    (2.5, 2, 1),
    (8.0, 0, 0),
])
@pytest.mark.parametrize("W, I", [(2, 512), (3, 640), (4, 512)])
def test_moe_unswizzle_trellis_nsplit(device, K, group, planar, W, I):
    H = 256
    B = 3
    ps = int(16 * K)
    gen = torch.Generator().manual_seed(777)
    slices = numa.nsplit_slices(I, W)
    pd = {"g": (H, I, K), "u": (H, I, K), "d": (I, H, K)}
    ns = numa.nsplit_proj_layout(pd, slices)
    gb = (H // 16) * (I // 16) * ps * 2
    ub = gb
    db = (I // 16) * (H // 16) * ps * 2
    eb = gb + ub + db

    # Ground-truth native batch: [B, eb // 2] int16
    ref_dst = torch.empty(B * (eb // 2), dtype = torch.int16)
    w_chunks = [torch.empty(B * (ns["w_expert_bytes"][w] // 2), dtype = torch.int16) for w in range(W)]
    for bi in range(B):
        tg = torch.randint(-32768, 32767, (H // 16, I // 16, ps), dtype = torch.int16, generator = gen)
        tu = torch.randint(-32768, 32767, (H // 16, I // 16, ps), dtype = torch.int16, generator = gen)
        td = torch.randint(-32768, 32767, (I // 16, H // 16, ps), dtype = torch.int16, generator = gen)
        base = bi * (eb // 2)
        ref_dst[base : base + gb // 2].copy_(tg.view(-1))
        ref_dst[base + gb // 2 : base + (gb + ub) // 2].copy_(tu.view(-1))
        ref_dst[base + (gb + ub) // 2 : base + eb // 2].copy_(td.view(-1))
        for wi, (c0, c1) in enumerate(slices):
            t0, t1 = c0 // 16, c1 // 16
            eb_w = ns["w_expert_bytes"][wi]
            gb_w, ub_w, db_w = ns["w_proj_bytes"][wi]
            wb = bi * (eb_w // 2)
            for src_t, po, nb in (
                (tg[:, t0:t1, :].contiguous(), 0, gb_w),
                (tu[:, t0:t1, :].contiguous(), gb_w, ub_w),
                (td[t0:t1, :, :].contiguous(), gb_w + ub_w, db_w),
            ):
                dst_piece = w_chunks[wi][wb + po // 2 : wb + (po + nb) // 2].view(src_t.shape)
                _copy_repacked(dst_piece, src_t, group, planar)

    src_gpu = torch.cat(w_chunks).to(device)
    dst_gpu = torch.zeros_like(src_gpu)
    w_bases, cur = [], 0
    for wi in range(W):
        w_bases.append(cur)
        cur += B * ns["w_expert_bytes"][wi]
    for name, off, tk, tn in (("g", 0, H // 16, I // 16), ("u", gb, H // 16, I // 16), ("d", gb + ub, I // 16, H // 16)):
        w_proj_offs = [0 if name == "g" else (pb[0] if name == "u" else pb[0] + pb[1]) for pb in ns["w_proj_bytes"]]
        ext.moe_unswizzle_trellis_nsplit(
            src_gpu, dst_gpu, B, eb, off, tk, tn, K, group, planar, name == "d",
            w_bases, ns["w_expert_bytes"], w_proj_offs, ns["tile_starts"], ns["tile_counts"])
    torch.cuda.synchronize(device)
    assert torch.equal(dst_gpu.cpu(), ref_dst)


@pytest.mark.parametrize("W", [1, 2, 4])
@pytest.mark.parametrize("accumulate", [True, False])
@pytest.mark.parametrize("h, ho", [(256, 256), (250, 256)])
def test_moe_split_collect_add_multi_worker(device, W, accumulate, h, ho):
    rows = 5
    cap_rows = 8
    worker_stride_b = ((cap_rows * ho * 4 + 63) & ~63)
    worker_stride_f = worker_stride_b // 4
    # Allocate pinned host buffer registered/mapped for zero-copy reads
    host_buf = torch.zeros(W * worker_stride_f, dtype = torch.float32, pin_memory = True)
    gen = torch.Generator().manual_seed(99 + W)
    partials = []
    for w in range(W):
        p = torch.randn(rows, ho, dtype = torch.float32, generator = gen)
        host_buf[w * worker_stride_f : w * worker_stride_f + rows * ho].copy_(p.view(-1))
        partials.append(p[:, :h])
    h_dev_ptr = ext.cuda_host_get_device_pointer(host_buf.data_ptr())

    base_out = torch.randn(rows, h, dtype = torch.float32, device = device)
    out = base_out.clone()
    dc = torch.tensor([1, 0], dtype = torch.int32, device = device)
    ext.moe_split_collect_add(out, h_dev_ptr, dc, 0, ho, W, worker_stride_b, accumulate)
    expected = sum(partials) + (base_out.cpu() if accumulate else 0.0)
    torch.testing.assert_close(out.cpu(), expected, rtol = 1e-5, atol = 1e-5)

    # Gated inactive slot (dev_count[1] == 0) must not touch output
    out2 = base_out.clone()
    ext.moe_split_collect_add(out2, h_dev_ptr, dc, 1, ho, W, worker_stride_b, accumulate)
    assert torch.equal(out2, base_out)

    # Non-gated (dev_count = None) always writes
    out3 = base_out.clone()
    ext.moe_split_collect_add(out3, h_dev_ptr, None, 0, ho, W, worker_stride_b, accumulate)
    torch.testing.assert_close(out3.cpu(), expected, rtol = 1e-5, atol = 1e-5)
