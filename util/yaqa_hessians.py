"""
Kronecker-factored Hessians for two-sided LDLQ, after YAQA (Tseng, Sun, De Sa 2025, arXiv 2505.22988), sketch A.

Runs the unquantized model in Transformers over a packed calibration file and writes, for each linear layer, the two
factors of H ~ Hout (x) Hin, an approximation to the Hessian of the full-model KL divergence w.r.t. that layer's weight.
convert.py ingests the result with -hess/--hessians.

The Hessian of the KL at the unquantized weights is the Fisher information, estimated here from gradients of the
cross-entropy against targets sampled from the model's own output distribution. With tokens treated as independent,
each token t contributes (d_t d_t^T) (x) (x_t x_t^T) for the layer y = x W^T, where x_t is the layer's input and
d_t = dL/dy_t. The best Kronecker fit to that sum is found by power iteration, one side per pass over the data:

    forward pass:  Hin  = sum_t x_t x_t^T                                 (the usual GPTQ/LDLQ Hessian)
    then:          Hout = sum_t (x_t^T Hin x_t)  d_t d_t^T / |Hin|_F^2
    then:          Hin  = sum_t (d_t^T Hout d_t) x_t x_t^T / |Hout|_F^2   and so on, alternating

What to collect is set by -s/--sides:

    out (default)  Hout only, from one forward and one backward pass. On Qwen3.5-2B the whole benefit came from the
                   output side: the online (quantized-stream) Hin of a regular conversion together with this Hout beat
                   the fully iterated pair, and convert.py keeps its calibration pass when the files have no hin.
    both           Both factors, alternating for -p/--passes passes (default 6, ending on Hout). Conversion then runs
                   without calibration data.

With --unweighted the sample weights are dropped (Hout = sum_t d_t d_t^T), which needs no Hin at all and only the one
backward pass. -n/--samples draws several targets per row and runs a backward pass for each off the same forward
pass; Hout is a noisy estimate (see below) and an extra sample costs about a third of an extra row.

Output is one safetensors file per tensor, named by its key in the model checkpoint:

    {out_dir}/{key}.safetensors:  "hin": in x in,  "hout": out x out,  "hout_diag": out,  fp32

Both matrices are symmetric and stored as the packed upper triangle, row-major: a 1-D tensor of n (n + 1) / 2 values
(convert.py also accepts full square matrices). The output head gets hin only, in "both" mode, since its full hout
would be vocab x vocab; in "out" mode it gets its hout_diag in lm_head.safetensors, which is all that
convert.py --out_scales yaqa reads for it. Only nn.Linear modules are covered; fused expert tensors (MoE) are not.

hout_diag is the diagonal of Hout, the sum of squared output gradients per channel, which is all that
convert.py --out_scales yaqa reads. With --diag nothing else of Hout is collected: one value per output channel in
place of a matrix, in memory and on disk, so a model that needs layer ranges for the full factors fits in one run.
Such files can't drive two-sided LDLQ.

A --diag --unweighted run checkpoints its state to {out_dir}/.yaqa_checkpoint.safetensors every 5 rows (the factors
total a few MB), so a crash or a kill costs at most a few rows; rerunning the same command resumes where it stopped,
and the file is removed on a clean finish. A checkpoint is only honored when every run argument matches the one that
wrote it, so a changed command starts over instead of mixing factors.

--stream (util/yaqa_stream.py) runs the same pass for a model that fits neither in VRAM nor in VRAM+RAM: the
decoder layers are streamed through the GPU one at a time (weights: shards -> RAM tier -> GPU, prefetched ahead),
the forward runs under per-layer activation checkpointing so the graph keeps only the layer-boundary hidden
states, and the backward recomputes each layer, reloading its weights on demand. The run is NVMe-bandwidth-bound
(~2 x the model weight size per row).

Memory: the factors are accumulated on the GPU, in_features^2 + out_features^2 fp32 values per tensor (half that
on disk). For large models that is far more than fits alongside the weights, so collect a range of layers at a time
with -l/--layers; ranges write disjoint files into the same output directory. No gradients are computed below the
first layer in the range, and the forward-only pass stops after the last, so later ranges run somewhat faster. With several devices
the model is placed on them in the order given, leaving -rv/--reserve_vram GB free on each, which has to cover the
activations kept for the backward pass (roughly as much as the weights of the layers on that device, at 2048 tokens),
the factors (on the devices given by -hd, otherwise with each layer) and ~10 GB for logits on the last device.
--tf32 speeds up the accumulation (about 40% off the whole run on a 2B model, 20% on a 27B); the inputs are BF16 and
the running sums stay FP32. A separate -hd device lets the accumulation overlap with the backward pass, but without P2P
the copies cost more than that gains back (measured on a 27B), so it's mainly a way to make room.

Sampling noise: Hout depends on the sampled targets and is dominated by relatively few high-gradient tokens. On
Qwen3.5-2B two seeds differ by ~20% (Frobenius) at 250 rows, ~40% at 64, falling as 1/sqrt(rows), and the same applies
between GPU models, since the sampling kernel isn't reproducible across them. At 250 rows the quantized model doesn't
seem to care: weighted, unweighted and 4-sample variants all land within run-to-run variation of each other.

    python util/yaqa_hessians.py -m /models/hf/model -c cal_trace.safetensors -o /scratch/hess
    python util/yaqa_hessians.py -m /models/hf/model -c cal_trace.safetensors -o /scratch/hess -d 0,1,2,3 -hd 0 -rv 73,16,12,14 -l 0:16 --tf32 --unweighted
    python util/yaqa_hessians.py -m /models/hf/model -c cal_trace.safetensors -o /scratch/hess --offload_folder /scratch/spill --diag --unweighted --tf32
    python util/yaqa_hessians.py -m /models/hf/model -c cal_trace.safetensors -o /scratch/hess --stream --diag --unweighted --tf32
"""

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import json
import re
import threading
import time
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import load_file, save_file

# Quantized linear layers inside a decoder block, by the last component of the module name. Small projections that
# EXL3 leaves unquantized (GDN a/b, routers etc.) are not matched
default_pattern = (
    r"(q_proj|k_proj|v_proj|o_proj|qkv_proj|gate_proj|up_proj|down_proj|gate_up_proj|"
    r"in_proj_qkv|in_proj_z|in_proj_qkvz|out_proj|"
    r"q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj)$"
)
skip_names = ("visual", "vision", "mtp", "audio")


class StopForward(Exception):
    pass


def load_rows(args):
    """
    Read calibration rows from a packed token file: "input_ids" (rows, cols) and optionally "lengths" (rows,), as
    written by sc_trace.py, in which case each row is one example from position 0, right-padded. Rows are cropped to
    their own length (same convention as convert.py) so the model never sees the padding.
    """
    data = load_file(args.cal_data)
    packed = data["input_ids"]
    lengths = data.get("lengths")
    if args.skip_rows:
        packed = packed[args.skip_rows:]
        lengths = lengths[args.skip_rows:] if lengths is not None else None
    rows = packed.shape[0] if args.rows is None else args.rows
    if packed.shape[0] < rows:
        print(f" !! Calibration file contains {packed.shape[0]} rows, less than requested ({rows})")
        rows = packed.shape[0]
    cols = packed.shape[1] if args.cols is None else min(args.cols, packed.shape[1])
    out = []
    for i in range(rows):
        n = cols if lengths is None else min(cols, int(lengths[i]))
        if n < 1:
            raise ValueError(f"Calibration file {args.cal_data}: row {i} is empty")
        out.append(packed[i : i + 1, :n].to(torch.long).contiguous())
    num_tokens = sum(r.shape[-1] for r in out)
    print(
        f" -- Calibration: {len(out)} rows, {num_tokens} tokens" +
        (f", mixed length {min(r.shape[-1] for r in out)}-{max(r.shape[-1] for r in out)}" if lengths is not None else "")
    )
    return out


def default_cpu_budget_gb(path = "/proc/meminfo", margin_gb = 1.5):
    """
    System RAM budget for offloaded weights: MemAvailable minus a margin for the OS, this process and the
    activations the CPU-resident layers keep during the backward pass. Zero when the file is unreadable or the
    margin eats everything. The margin is a free-RAM floor: offloaded pages are not reclaimable, so a run that
    starts over that line is the one the OOM killer picks. MemAvailable still overstates what reclaim can
    deliver under a fault storm, so RamWatch's PSI warning is the real early signal.
    """
    try:
        with open(path) as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return max(int(line.split()[1]) * 1024 - int(margin_gb * 1024**3), 0) / 1024**3
    except (OSError, ValueError):
        pass
    return 0.0


def mem_available_gb(path = "/proc/meminfo"):
    """
    MemAvailable in GB, or None when the file is unreadable
    """
    try:
        with open(path) as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024**2
    except (OSError, ValueError):
        pass
    return None


def psi_some_avg10(path = "/proc/pressure/memory"):
    """
    PSI memory "some" pressure averaged over 10 s (%, 0-100: the share of the time some process was stalled
    on memory), or None when the file is unreadable
    """
    try:
        with open(path) as f:
            for line in f:
                if line.startswith("some "):
                    return float(line.split("avg10=")[1].split()[0])
    except (OSError, ValueError):
        pass
    return None


class RamWatch:
    """
    Background reader of /proc/meminfo and /proc/pressure/memory for the long runs: it logs how much system
    RAM is left and how hard the kernel works to keep it there, and slams a warning as either limit is
    approached. MemAvailable alone is NOT a reliable early warning for a streaming run: it counts
    reclaimable page cache as available even when reclaim cannot keep up with the fault rate (the run dies
    with "13 GB available"). The PSI memory pressure (the time processes are stalled on memory) is the
    honest signal. The OOM killer's SIGKILL cannot be caught, so if it takes the process the log is the
    only post-mortem; the rolling checkpoint (every 5 rows) is where the rerun resumes from
    """
    def __init__(self, interval = 120.0, warn_gb = 1.0, warn_psi = 15.0, meminfo = "/proc/meminfo",
                 psi = "/proc/pressure/memory", log = None):
        self.interval = interval
        self.warn_gb = warn_gb
        self.warn_psi = warn_psi
        self.meminfo = meminfo
        self.psi = psi
        self.log = log if log is not None else (lambda s: print(s, flush = True))
        self.min_avail_gb = float("inf")
        self._last_warn = float("-inf")
        self._stop = threading.Event()
        self._thread = None

    def _avail(self):
        gb = mem_available_gb(self.meminfo)
        if gb is not None:
            self.min_avail_gb = min(self.min_avail_gb, gb)
        return gb

    def _tick(self, force):
        avail = self._avail()
        pressure = psi_some_avg10(self.psi)
        if avail is None and pressure is None:
            return
        hot = (avail is not None and avail < self.warn_gb) or (pressure is not None and pressure >= self.warn_psi)
        if hot:
            now = time.monotonic()
            if force or now - self._last_warn >= 60:
                self._last_warn = now
                self.log(
                    f" !! RAM: available {avail if avail is None else f'{avail:.1f}'} GB, pressure avg10 "
                    f"{pressure if pressure is None else f'{pressure:.1f}%'} "
                    f"(limits {self.warn_gb:.1f} GB / {self.warn_psi:.0f}%) - the OOM killer may take this process; "
                    f"it checkpoints every 5 rows, so rerun the same command to resume")
        elif force:
            self.log(
                f" -- RAM: available {avail if avail is None else f'{avail:.1f}'} GB "
                f"(min so far {self.min_avail_gb:.1f} GB), pressure avg10 "
                f"{pressure if pressure is None else f'{pressure:.1f}%'}")

    def _loop(self):
        self._tick(force = True)
        while not self._stop.wait(self.interval):
            self._tick(force = False)

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target = self._loop, daemon = True)
            self._thread.start()

    def stop(self):
        """
        Stop the thread and return the lowest MemAvailable seen (GB; inf when it never read)
        """
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            self._thread = None
            self._tick(force = True)
        return self.min_avail_gb


def offload_kwargs(device, vram_bytes, cpu_bytes, offload_folder):
    """
    from_pretrained kwargs for a single-device run that spills to disk. Layers fill the GPU, then CPU, then the
    spill folder: accelerate orders the max_memory devices GPU -> cpu -> disk and fills them in that order, and the
    disk budget is only a placeholder (disk is unlimited). The GPU and CPU budgets keep the rest of each tier free
    for the logits, the retained activations and the Hessian factors.
    """
    return {
        "device_map": "sequential",
        "max_memory": {device: int(vram_bytes), "cpu": int(cpu_bytes), "disk": int(1 << 62)},
        "offload_folder": offload_folder,
        "low_cpu_mem_usage": True,
    }


def load_model(args, devices):
    """
    Load the unquantized model in BF16. With more than one device the layers are distributed by accelerate, leaving
    reserve_vram GB per device for activations and the Hessian factors. Devices are filled in the order given. With
    --offload_folder (single device only) the layers fill the GPU, then CPU, then the spill folder instead; the
    --vram_budget and --cpu_budget caps leave the rest of each tier for the activations, the logits and the factors.
    """
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
    kwargs = {"dtype": torch.bfloat16}
    if args.offload_folder:
        if len(devices) != 1:
            raise ValueError("--offload_folder only supports a single device (use --reserve_vram to split across several)")
        free, _ = torch.cuda.mem_get_info(devices[0])
        vram_gb = args.vram_budget if args.vram_budget is not None else max(free / 1024**3 - 10.0, 0.0)
        cpu_gb = args.cpu_budget if args.cpu_budget is not None else default_cpu_budget_gb()
        vram = min(int(max(vram_gb, 0.0) * 1024**3), int(free))  # never budget more than what is free
        cpu = int(max(cpu_gb, 0.0) * 1024**3)
        kwargs.update(offload_kwargs(devices[0], vram, cpu, args.offload_folder))
        print(f" -- Offload: {vram / 1024**3:.1f} GB of weights on cuda:{devices[0]}, {cpu_gb:.1f} GB in RAM, the rest spills to {args.offload_folder}")
    elif len(devices) == 1:
        kwargs["device_map"] = {"": devices[0]}
    else:
        reserve = args.reserve_vram or [8.0]
        reserve += [reserve[-1]] * (len(devices) - len(reserve))
        kwargs["device_map"] = "sequential"  # fill devices in order; "auto" balances and ignores most of a large device
        kwargs["max_memory"] = {
            d: max(int(torch.cuda.mem_get_info(d)[0] - r * 1024**3), 0)
            for d, r in zip(devices, reserve)
        }
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model_dir, **kwargs)
    except ValueError:
        model = AutoModelForImageTextToText.from_pretrained(args.model_dir, **kwargs)
    offloaded = sorted(set(str(v) for v in getattr(model, "hf_device_map", {}).values() if v in ("cpu", "disk")))
    if offloaded:
        if args.offload_folder:
            placed = {}
            for v in model.hf_device_map.values():
                placed[v] = placed.get(v, 0) + 1
            print(" -- Offload placement: " + ", ".join(f"{d}: {placed[d]} modules" for d in sorted(placed)))
        else:
            print(f" !! Model doesn't fit with the given --reserve_vram, part of it is offloaded to {'/'.join(offloaded)} (slow)")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def checkpoint_keys(model_dir):
    """
    Weight keys in the source checkpoint. Module names in the loaded model don't necessarily match (a multimodal
    checkpoint loaded as a causal LM drops a prefix), and the output files must be named like the checkpoint.
    """
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            return list(json.load(f)["weight_map"].keys())
    single = os.path.join(model_dir, "model.safetensors")
    if os.path.exists(single):
        with safe_open(single, "pt") as f:
            return list(f.keys())
    return []


def find_targets(args, model):
    """
    Collect the modules to compute Hessians for.

    returns:
        targets: dict of module name -> (output key, module), in model order
        first, last: decoder layer modules bounding the selected range (None when no layers are selected)
    """
    pattern = re.compile(args.pattern)
    layer_re = re.compile(r"(^|\.)layers\.(\d+)(\.|$)")

    def layer_idx(name):
        m = layer_re.search(name)
        return int(m.group(2)) if m and not any(s in name for s in skip_names) else None

    blocks = {}
    for name, mod in model.named_modules():
        if re.search(r"(^|\.)layers\.\d+$", name) and layer_idx(name) is not None:
            blocks[layer_idx(name)] = mod
    num_layers = max(blocks) + 1
    begin, end = args.layers if args.layers else (0, num_layers)
    end = min(end, num_layers)
    head = args.head if args.head is not None else (end == num_layers)

    # Map the tail of each module name (from "layers." on) to its checkpoint key
    ckpt = {}
    for k in checkpoint_keys(args.model_dir):
        if k.endswith(".weight") and layer_idx(k) is not None:
            ckpt[k[k.index("layers."):-len(".weight")]] = k[:-len(".weight")]

    targets = {}
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        idx = layer_idx(name)
        if idx is not None and begin <= idx < end and pattern.search(name):
            tail = name[name.index("layers."):]
            # The streaming wrapper names a layer "layers.N.core"; the checkpoint key has no ".core", so strip it
            # or the hess file is saved under the model name and convert.py (which looks up the checkpoint key) misses it
            tail = re.sub(r"layers\.(\d+)\.core\.", r"layers.\1.", tail, count = 1)
            key = args.key_prefix + tail if args.key_prefix is not None else ckpt.get(tail, name)
            targets[name] = (key, mod)
        elif head and name.split(".")[-1] == "lm_head":
            targets[name] = ("lm_head", mod)

    in_range = [i for i in sorted(blocks) if begin <= i < end]
    first = blocks[in_range[0]] if in_range else None
    last = blocks[in_range[-1]] if in_range else None
    print(f" -- Layers {begin}:{end} of {num_layers}" + (", head" if head else "") + f", {len(targets)} tensors")
    return targets, first, last, head


def pack_sym(h):
    """
    Upper triangle of a symmetric matrix as a 1-D tensor, row-major
    """
    n = h.shape[0]
    mask = torch.ones((n, n), dtype = torch.bool, device = h.device).triu_()
    return h[mask].contiguous()


def checkpoint_signature(args):
    """
    Everything that determines what the checkpoint state means; a checkpoint from a different run is ignored
    """
    return {
        "model": os.path.abspath(args.model_dir),
        "cal": os.path.abspath(args.cal_data),
        "layers": args.layers,
        "rows": args.rows,
        "skip_rows": args.skip_rows,
        "cols": args.cols,
        "sides": args.sides,
        "diag": args.diag,
        "unweighted": args.unweighted,
        "samples": args.samples,
        "temperature": args.temperature,
        "seed": args.seed,
        "tf32": args.tf32,
        "pattern": args.pattern,
        "key_prefix": args.key_prefix,
    }


def checkpoint_path(out_dir):
    return os.path.join(out_dir, ".yaqa_checkpoint.safetensors")


def accumulate_head_diag(head_diag, grad, chunk = 256):
    """
    Per-channel sum of squared logit gradients, added chunkwise so the fp32 square never holds
    the whole [tokens, vocab] at once
    """
    for c0 in range(0, grad.shape[0], chunk):
        head_diag.add_(grad[c0:c0 + chunk].float().square().sum(0))


def save_checkpoint(out_dir, signature, row, collectors, head_diag, head_tokens):
    """
    Rolling checkpoint of the accumulating state (the diag factors, a few MB total). Written every few rows so a
    crash costs at most a few rows; rerunning the same command resumes
    """
    tensors = {}
    meta = {"signature": json.dumps(signature, sort_keys = True), "row": str(row)}
    for name, c in collectors.items():
        if c.hout is not None:
            tensors[f"hout:{name}"] = c.hout.detach().cpu().clone()
            meta[f"count:{name}"] = str(int(c.count))
    if head_diag is not None:
        tensors["hout:lm_head"] = head_diag.detach().cpu().clone()
        meta["head_tokens"] = str(int(head_tokens))
    save_file(tensors, checkpoint_path(out_dir), metadata = meta)


def load_checkpoint(out_dir, signature):
    """
    (row, tensors, counts, head_tokens) if out_dir holds a checkpoint from the same run, else None
    """
    path = checkpoint_path(out_dir)
    if not os.path.exists(path):
        return None
    with safe_open(path, framework = "pt", device = "cpu") as f:
        meta = f.metadata() or {}
        if meta.get("signature") != json.dumps(signature, sort_keys = True):
            print(" -- Checkpoint is from a different run, ignoring it")
            return None
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    return {
        "row": int(meta["row"]),
        "tensors": tensors,
        "counts": {k.split(":", 1)[1]: int(v) for k, v in meta.items() if k.startswith("count:")},
        "head_tokens": int(meta["head_tokens"]) if "head_tokens" in meta else None,
    }


class Collector:
    """
    Accumulates the factors for one linear layer.

    Each pass is one of:
        "fwd":  Hin = sum x x^T, forward only
        "out":  Hout = sum w d d^T, w = x^T Hin x / |Hin|^2 (or 1)
        "in":   Hin = sum w x x^T, w = d^T Hout d / |Hout|^2

    Modules fed the same tensor (q/k/v, gate/up etc.) have the same Hin after the forward pass. Only the first of them
    accumulates it, as the leader, and the rest end up referring to the same tensor. That holds until a sibling does
    its own weighted "in" update, which gets its own storage. Hin is allocated when first needed for that reason.
    """

    def __init__(self, name, key, module, device, want_in, want_out, diag = False):
        self.name = name
        self.key = key
        self.device = device or module.weight.device
        self.in_features = module.in_features
        self.hin = None
        self.hin_shared = False
        self.leader = None
        # With diag, Hout is its diagonal only
        shape = (module.out_features,) if diag else (module.out_features, module.out_features)
        self.hout = torch.zeros(shape, device = self.device) if want_out else None
        self.weigh_by = None
        self.weigh_scale = 1.0
        self.count = 0
        self.x = None
        self.keep_state = False

    def new_hin(self):
        self.hin = torch.zeros(self.in_features, self.in_features, device = self.device)
        self.hin_shared = False

    def begin_pass(self, kind):
        """
        Reset the side being updated in this pass. The other side weights the samples, normalized by a scalar
        rather than in a copy, which would be another 50% on top of the factors for the large side
        """
        keep = self.keep_state  # State restored from a checkpoint must survive the first begin_pass
        self.keep_state = False
        if not keep:
            self.count = 0
        self.weigh_by = None
        self.weigh_scale = 1.0
        if kind == "out" and self.hout is not None:
            if not keep:
                self.hout.zero_()
            self.weigh_by = self.hin
        elif kind == "in" and self.hout is not None:
            if self.hin_shared:
                self.new_hin()
            else:
                self.hin.zero_()
            self.weigh_by = self.hout
        if self.weigh_by is not None:
            self.weigh_scale = 1.0 / self.weigh_by.norm().item() ** 2

    def end_pass(self, kind):
        self.weigh_by = None
        if kind == "out" and self.hout is not None:
            self.hout /= max(self.count, 1)
        elif kind == "fwd" and self.leader is not None:
            self.hin = self.leader.hin
            self.hin_shared = True
        elif kind == "fwd" or (kind == "in" and self.hout is not None):
            self.hin /= max(self.count, 1)

    def end_row(self):
        self.x = None

    def forward(self, kind, x, leader):
        """
        Module input. leader is the collector that already received this same tensor, if any
        """
        x = x.detach().reshape(-1, x.shape[-1])
        if kind == "fwd":
            self.leader = leader
            if leader is None:
                if self.hin is None:
                    self.new_hin()
                x = x.to(self.device, non_blocking = True).float()
                self.hin.addmm_(x.T, x)
                self.count += x.shape[0]
        elif self.hout is not None and (kind == "in" or self.weigh_by is not None):
            # Kept until the gradient arrives, and moved right away so the copy overlaps with the rest of the forward
            # pass. A shared Hin may be on another device, and the weights are computed where it is
            self.x = x.to(self.device if kind == "in" else self.weigh_by.device, non_blocking = True)

    def backward(self, kind, d):
        """
        Gradient w.r.t. the module output
        """
        if kind == "fwd" or self.hout is None:
            return
        d = d.detach().reshape(-1, d.shape[-1]).to(self.device, non_blocking = True).float()
        x = self.x.float() if self.x is not None else None
        if kind == "out":
            dw = d
            if self.weigh_by is not None:
                w = ((x @ self.weigh_by) * x).sum(-1, keepdim = True) * self.weigh_scale  # x_t^T Hin x_t / |Hin|^2
                dw = d * w.to(self.device, non_blocking = True)
            if self.hout.dim() == 1:
                self.hout.add_((d * dw).sum(0))
            else:
                self.hout.addmm_(d.T, dw)
        else:
            w = ((d @ self.weigh_by) * d).sum(-1, keepdim = True) * self.weigh_scale  # d_t^T Hout d_t / |Hout|^2
            self.hin.addmm_(x.T, x * w)
        self.count += d.shape[0]

    def save(self, out_dir, sides, extra = None):
        tensors = {}
        if self.hin is not None and (sides == "both"):
            tensors["hin"] = pack_sym(self.hin).cpu()
        if self.hout is not None and self.hout.dim() == 1:
            tensors["hout_diag"] = self.hout.cpu()
        elif self.hout is not None:
            tensors["hout"] = pack_sym(self.hout).cpu()
            tensors["hout_diag"] = self.hout.diagonal().contiguous().cpu()
        if extra:
            tensors.update(extra)
        save_file(tensors, os.path.join(out_dir, self.key + ".safetensors"))


def main(args):
    devices = [int(d) for d in args.device.split(",")]
    hess_devices = [torch.device(f"cuda:{d}") for d in args.hessian_device.split(",")] if args.hessian_device else None
    torch.backends.cuda.matmul.allow_tf32 = args.tf32

    # Pass schedule
    assert not (args.diag and args.sides == "both"), "--diag only applies to --sides out"
    assert not args.diag or args.unweighted or (args.passes or 2) == 2, "--diag can't weight a later Hin pass"
    if args.sides == "both":
        assert not args.unweighted, "--unweighted only applies to --sides out"
        num_passes = args.passes or 6
        schedule = (["fwd"] + ["out", "in"] * num_passes)[:num_passes]
    elif args.unweighted:
        schedule = ["out"]
    else:
        num_passes = args.passes or 2
        assert num_passes % 2 == 0, "--sides out needs an even number of passes to end on Hout"
        schedule = (["fwd"] + ["out", "in"] * num_passes)[:num_passes]
    want_in = schedule[0] == "fwd"

    rows = load_rows(args)
    model = load_model(args, devices)
    targets, first, last, head = find_targets(args, model)
    if args.sides == "out":
        targets = {k: v for k, v in targets.items() if v[0] != "lm_head"}
        head = False
    if not targets:
        print(" !! Nothing to do")
        return
    if max(r.max().item() for r in rows) >= model.get_input_embeddings().num_embeddings:
        raise ValueError(f"Calibration file {args.cal_data} contains token ids outside the model's vocab")
    in_device = model.get_input_embeddings().weight.device

    # Factors go with their layers, or on the given devices, largest first onto the least loaded
    collectors = {}
    load = {d: 0 for d in hess_devices or []}
    for name, (key, mod) in sorted(targets.items(), key = lambda t: -(t[1][1].in_features ** 2 + t[1][1].out_features ** 2)):
        dev = min(load, key = load.get) if load else None
        c = Collector(name, key, mod, dev, want_in, key != "lm_head", args.diag)
        collectors[name] = c
        if load:
            load[dev] += mod.in_features ** 2 * want_in + mod.out_features ** (1 if args.diag else 2)
    print(f" -- Passes: {', '.join(schedule)}" + (f", {args.samples} targets per row" if args.samples > 1 else ""))

    # Checkpointing (diag runs only: the factors are a few MB, so a crash costs minutes, not hours)
    checkpointable = args.diag and args.unweighted and not args.dry_run
    signature = checkpoint_signature(args) if checkpointable else None
    resume_row = 0
    head_diag = None
    head_tokens = 0
    if checkpointable:
        os.makedirs(args.out_dir, exist_ok = True)
        ckpt = load_checkpoint(args.out_dir, signature)
        if ckpt is not None:
            resume_row = min(ckpt["row"], len(rows))
            for name, c in collectors.items():
                t = ckpt["tensors"].get(f"hout:{name}")
                if t is not None:
                    c.hout = t.to(c.device)
                    c.count = ckpt["counts"][name]
                    c.keep_state = True
            if "hout:lm_head" in ckpt["tensors"]:
                head_diag = ckpt["tensors"]["hout:lm_head"]
                head_tokens = ckpt["head_tokens"]
            print(f" -- Resuming: row {resume_row}/{len(rows)}")

    # Hooks: inputs on the way forward, output gradients on the way back (a tensor hook on the output, which is
    # lighter than a module backward hook and does the same job here). Siblings are recognized by arriving right after
    # one another with the same input; holding on to that input in the meantime keeps its address from being reused
    kind = [schedule[0]]
    last_input = [None, None]

    def forward_hook(c, inp, out):
        x = inp[0]
        lx, leader = last_input
        same = lx is not None and (x is lx or (
            x.data_ptr() == lx.data_ptr() and x.shape == lx.shape and x.stride() == lx.stride() and
            x.dtype == lx.dtype and x.device == lx.device
        ))
        if not same:
            last_input[:] = x, c
            leader = None
        c.forward(kind[0], x, leader)
        if kind[0] != "fwd" and out.requires_grad:
            out.register_hook(lambda d, c = c: c.backward(kind[0], d))
        # register_hook returns a RemovableHandle; a forward hook's non-None return substitutes it for the
        # module output, so this must end in None or the layer output is replaced by the handle on the out pass
        return None

    for name, (key, mod) in targets.items():
        mod.register_forward_hook(lambda m, inp, out, c = collectors[name]: forward_hook(c, inp, out))

    # All parameters are frozen, so the graph starts where the hidden state first requires a gradient. Doing that at
    # the first collected layer rather than at the embeddings skips the backward pass through everything below it
    def start_graph(mod, a, kw):
        if kind[0] == "fwd":
            return None
        if len(a):
            return (a[0].detach().requires_grad_(True),) + tuple(a[1:]), kw
        kw = dict(kw)
        kw["hidden_states"] = kw["hidden_states"].detach().requires_grad_(True)
        return a, kw

    # The forward-only pass needs nothing past the last collected layer, unless the head is included
    def stop_forward(mod, a, out):
        if kind[0] == "fwd" and not head:
            raise StopForward()

    if first is not None:
        first.register_forward_pre_hook(start_graph, with_kwargs = True)
        last.register_forward_hook(stop_forward)
    else:
        schedule = schedule[:1]  # head only

    for p, kind[0] in enumerate(schedule):
        t0 = time.time()
        for c in collectors.values():
            c.begin_pass(kind[0])

        for r, ids in enumerate(rows):
            if r < resume_row:
                continue
            ids = ids.to(in_device)
            if kind[0] == "fwd":
                try:
                    with torch.no_grad():
                        model(input_ids = ids, use_cache = False)
                except StopForward:
                    pass
            else:
                with torch.enable_grad():
                    logits = model(input_ids = ids, use_cache = False).logits[0]
                # Only for --sides out: in "both" mode the head gets hin instead, and its hout diag would
                # otherwise be accumulated once per non-forward pass
                if args.sides == "out" and head_diag is None:
                    head_diag = torch.zeros(logits.shape[-1], device = logits.device, dtype = torch.float32)
                elif head_diag is not None and head_diag.device != logits.device:
                    head_diag = head_diag.to(logits.device)
                # Fisher, not empirical Fisher: targets are samples from the model's own distribution. The gradient
                # of the summed cross-entropy w.r.t. the logits is softmax - onehot, applied directly. Summed, not
                # averaged, or the tokens of short rows would count for more
                probs = torch.softmax(logits.detach().float() / args.temperature, dim = -1)
                g = torch.Generator(device = probs.device).manual_seed(args.seed + r)
                samples = torch.multinomial(probs, args.samples, replacement = True, generator = g)
                pos = torch.arange(probs.shape[0], device = probs.device)
                for k in range(args.samples):
                    grad = probs.to(logits.dtype, copy = True)
                    grad[pos, samples[:, k]] -= 1.0
                    logits.backward(grad, retain_graph = k < args.samples - 1)
                    # The head's output channels are the vocab, so its per-channel Fisher diagonal is the lm_head
                    # Hout diagonal that convert.py --out_scales yaqa consumes (the head is the top KLD contributor)
                    if head_diag is not None:
                        accumulate_head_diag(head_diag, grad)
                        head_tokens += ids.shape[-1]
                del logits, probs, grad
            for c in collectors.values():
                c.end_row()
            last_input[:] = None, None
            if checkpointable and ((r + 1) % 5 == 0 or r + 1 == len(rows)):
                save_checkpoint(args.out_dir, signature, r + 1, collectors, head_diag, head_tokens)
            if p == 0 and r == 0:
                unique = {h.data_ptr(): h.numel() * 4 for c in collectors.values() for h in (c.hin, c.hout) if h is not None}
                shared = sum(c.leader is not None for c in collectors.values())
                print(f" -- Hessian factors: {sum(unique.values()) / 1024**3:.2f} GB" + (f", {shared} tensors share Hin with a sibling" if shared else ""))

            if (r + 1) % args.log_interval == 0 or r + 1 == len(rows):
                el = time.time() - t0
                eta = el / (r + 1) * (len(rows) - r - 1)
                print(f" -- Pass {p + 1}/{len(schedule)} ({kind[0]}): row {r + 1}/{len(rows)}, {el:.0f} s, ETA {eta:.0f} s", flush = True)

        for c in collectors.values():
            c.end_pass(kind[0])
        torch.cuda.synchronize()
        print(f" -- Pass {p + 1}/{len(schedule)} ({kind[0]}): {time.time() - t0:.0f} s")

    used = sorted(set(devices) | set(d.index for d in hess_devices or []))
    print(f" -- Peak VRAM: " + ", ".join(f"cuda:{d} {torch.cuda.max_memory_allocated(d) / 1024**3:.1f} GB" for d in used))
    if args.dry_run:
        return
    os.makedirs(args.out_dir, exist_ok = True)
    if head_diag is not None and head_tokens > 0:
        head_diag = (head_diag / head_tokens).cpu()
    for c in collectors.values():
        extra = {"hout_diag": head_diag} if head_diag is not None and c.key == "lm_head" else None
        c.save(args.out_dir, args.sides, extra)
    if head_diag is not None and not any(c.key == "lm_head" for c in collectors.values()):
        save_file({"hout_diag": head_diag}, os.path.join(args.out_dir, "lm_head.safetensors"))
    if checkpointable and os.path.exists(checkpoint_path(args.out_dir)):
        os.remove(checkpoint_path(args.out_dir))
    print(f" -- Wrote {len(collectors)} tensors to {args.out_dir}" + (" (plus lm_head)" if head_diag is not None else ""))


def parse_layers(s):
    m = re.fullmatch(r"(\d*):(\d*)", s)
    if not m:
        raise argparse.ArgumentTypeError("expected begin:end")
    return int(m.group(1) or 0), int(m.group(2) or 1 << 30)


OFFLOAD_GUIDE = """
Offloading a model that doesn't fit in the GPU
----------------------------------------------
  --offload_folder DIR (single device) the weights fill the GPU, then RAM, then DIR
                         (accelerate sequential offload, at module granularity);
                         --vram_budget / --cpu_budget cap the GPU and RAM tiers
                         (defaults: free VRAM minus 10 GB / free RAM minus 1.5 GB).
                         Slow: a layer runs its matmuls with its weights wherever the
                         device map put them.
  --stream             (single device, with --diag --unweighted) the decoder layers
                         stream through the GPU one at a time: a bounded RAM tier
                         (LRU, --cpu_budget) holds the recently streamed layers, the rest
                         re-read from disk; the run is disk-bandwidth bound.
                         --pinned_layers N keeps the first N layers resident in VRAM
                         (the VRAM cost, N times the layer size, is checked before the run).
  -d 0,1 --reserve_vram GB (multi-device) split the layers across GPUs in order, keeping
                         --reserve_vram GB of each free for activations and the factors.
"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description = "Collect Kronecker-factored (YAQA) Hessians with Transformers, for convert.py -hess",
        epilog = OFFLOAD_GUIDE, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-m", "--model_dir", type = str, required = True, help = "Unquantized (HF) model directory")
    parser.add_argument("-c", "--cal_data", type = str, required = True, help = "Packed calibration rows (safetensors with input_ids and optionally lengths, e.g. from sc_trace.py)")
    parser.add_argument("-o", "--out_dir", type = str, required = True, help = "Output directory, one file per tensor")
    parser.add_argument("-d", "--device", type = str, default = "0", help = "Device index, or comma-separated list to split the model across, default: 0")
    parser.add_argument("-hd", "--hessian_device", type = str, default = None, help = "Device index (or list) to accumulate Hessians on, default: same device as each layer")
    parser.add_argument("-rv", "--reserve_vram", type = lambda s: [float(x) for x in s.split(",")], default = None, help = "With multiple devices: GB to keep free of weights per device (list, last value repeats), default: 8")
    parser.add_argument("--offload_folder", type = str, default = None, help = "Single device only: spill the weights that don't fit in VRAM and RAM to this folder (accelerate disk offload; layers fill GPU, then RAM, then disk, slow)")
    parser.add_argument("--vram_budget", type = float, default = None, help = "With --offload_folder: GB of the GPU for weights, default: free VRAM minus 10 GB for the logits, activations and factors")
    parser.add_argument("--cpu_budget", type = float, default = None, help = "With --offload_folder: GB of RAM for weights, default: MemAvailable minus 1.5 GB")
    parser.add_argument("-l", "--layers", type = parse_layers, default = None, help = "Range of decoder layers to collect, begin:end (end exclusive), default: all")
    parser.add_argument("--head", action = argparse.BooleanOptionalAction, default = None, help = "With --sides both: collect the output head (input side only), default: when the range includes the last layer")
    parser.add_argument("-r", "--rows", type = int, default = None, help = "Calibration rows to use, default: all rows in file")
    parser.add_argument("--skip_rows", type = int, default = 0, help = "Skip this many rows at the start of the file (e.g. to collect from disjoint halves)")
    parser.add_argument("-cc", "--cols", type = int, default = None, help = "Max tokens per row, default: width of file")
    parser.add_argument("-s", "--sides", choices = ["out", "both"], default = "out", help = "Factors to collect: out (Hout only, conversion keeps its own calibrated Hin) or both, default: out")
    parser.add_argument("-p", "--passes", type = int, default = None, help = "Passes over the data, the first forward-only, then alternating Hout/Hin updates, default: 2 for out, 6 for both")
    parser.add_argument("--unweighted", action = "store_true", help = "With --sides out: plain sum of gradient outer products, a single backward pass and no Hin")
    parser.add_argument("--diag", action = "store_true", help = "With --sides out: collect the diagonal of Hout only (hout_diag), enough for convert.py --out_scales yaqa")
    parser.add_argument("-n", "--samples", type = int, default = 1, help = "Sampled targets (backward passes) per row, default: 1")
    parser.add_argument("-t", "--temperature", type = float, default = 1.0, help = "Temperature of the output distribution the Fisher is taken at. Above 1 gives weight to tokens the model is confident about, default: 1")
    parser.add_argument("--seed", type = int, default = 0, help = "Base RNG seed for target sampling")
    parser.add_argument("--tf32", action = "store_true", help = "Allow TF32 in the accumulation matmuls (faster on GeForce, inputs are BF16 anyway)")
    parser.add_argument("--pattern", type = str, default = default_pattern, help = "Regex selecting linear modules within the decoder layers")
    parser.add_argument("--key_prefix", type = str, default = None, help = "Name outputs as prefix + 'layers.N...' instead of matching module names to the checkpoint index")
    parser.add_argument("--dry_run", action = "store_true", help = "Don't write anything, for timing and memory tests")
    parser.add_argument("--log_interval", type = int, default = 25, help = "Rows between progress lines, default: 25")
    parser.add_argument("--stream", action = "store_true", help = "Stream the layers through the GPU one at a time (with --diag --unweighted), for a model that fits neither in VRAM nor in VRAM+RAM; see util/yaqa_stream.py")
    parser.add_argument("--pinned_layers", type = int, default = 0, help = "With --stream: keep the first N layers resident in VRAM for the whole run (each is read once at start instead of twice per row, saving disk traffic; the VRAM cost, N times the model's layer size, is checked against free VRAM before the run; not in the checkpoint signature, so changing it never resets the resume)")
    _args = parser.parse_args()
    if _args.stream:
        import util.yaqa_stream as ys
        ys.main_stream(_args)
    else:
        main(_args)
