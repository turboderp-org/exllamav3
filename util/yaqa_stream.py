"""
Streaming variant of the yaqa --diag --unweighted run, for models that don't fit in GPU + RAM:
the decoder layers are streamed through the GPU one at a time.

The forward runs under per-layer activation checkpointing, so the autograd graph keeps only the
hidden state at each layer boundary (a few hundred MB for 64 layers), not the weights. The
backward recomputes each layer on demand: the layer's weights are loaded (checkpoint shards ->
RAM tier -> GPU) right before the recompute, and released after the layer-local backward
finishes (the graph holds the tensors until then, so nothing is freed too early). The layers
stay in place in the model, so the backbone's forward is called unchanged.

Per-row weight traffic is ~2 x the model (forward + backward recompute), minus the RAM-tier
hits (the tier holds the most recently streamed layers, so a backward mostly re-hits what the
forward evicted from the top). The run is disk-bandwidth-bound, not compute-bound: at 1.5 GB/s a
27B-class model takes ~1 min per 2048-token row, of which the GPU is active for only a few seconds.

Only the diag/unweighted single-"out" pass is supported (the case convert.py --out_scales yaqa
consumes); the checkpoint/resume machinery of util/yaqa_hessians is reused as-is.
"""

import json
import math
import os
import re
import signal
import threading
import time
from collections import OrderedDict, deque

import torch
import torch.nn as nn
import torch.nn.functional as F

import util.yaqa_hessians as yh


def checkpoint_backbone_prefix(model_dir):
    """
    The prefix of the language-model weights in the checkpoint (the part before the first "layers."). It may
    differ from the loaded model's backbone name: a multimodal checkpoint keeps "model.language_model", while a
    text-only causal-LM load names the same backbone "model". mtp and visual keys are skipped
    """
    for k in yh.checkpoint_keys(model_dir):
        if ".layers." in k and not k.startswith("mtp.") and "visual" not in k:
            return k[:k.index("layers.")]
    return "model."


def map_ckpt_key(module_name, backbone_name, ckpt_prefix):
    """
    A loaded model's parameter name -> the checkpoint's key for it (the checkpoint may keep a longer backbone
    prefix). Top-level params (lm_head) match by name
    """
    if module_name.startswith(backbone_name + "."):
        # ckpt_prefix ends with a dot; skip the module's "backbone_name." to avoid a double dot
        return ckpt_prefix + module_name[len(backbone_name) + 1:]
    return module_name


_DTYPE_BYTES = {
    "F8_E4M3": 1, "F16": 2, "BF16": 2, "F32": 4, "F64": 8,
    "I8": 1, "U8": 1, "I16": 2, "U16": 2, "I32": 4, "U32": 4, "I64": 8, "U64": 8,
}


def checkpoint_tensor_meta(model_dir):
    """
    {checkpoint key: (bytes, shape)} for every tensor, read from the safetensors file headers only (no tensor
    data is read). The on-disk size is what the stream materializes: the tensors move as-is
    """
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            weight_map = {k: os.path.join(model_dir, v) for k, v in json.load(f)["weight_map"].items()}
    else:
        single = os.path.join(model_dir, "model.safetensors")
        weight_map = {k: single for k in yh.checkpoint_keys(model_dir)}
    by_file = {}
    for key, file in weight_map.items():
        by_file.setdefault(file, []).append(key)
    meta = {}
    for file, keys in by_file.items():
        with open(file, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(n))
        for key in keys:
            h = header.get(key)
            if h is not None:
                meta[key] = (int(math.prod(h["shape"]) * _DTYPE_BYTES.get(h["dtype"], 2)), h["shape"])
    return meta


def stream_peak_bytes(model_dir, cols, pinned_layers):
    """
    A conservative estimate of the stream's VRAM peak, scaled to the model (the weight bytes come from the
    checkpoint headers):

      the resident modules (embed_tokens, the final norm, lm_head) + the pinned layers + one streamed layer
        (at most one streamed layer's weights are resident at any point)
    + the per-layer boundary hidden states the activation checkpointing holds across the whole backward
        (n_layers * cols * hidden * 2 bytes, bf16)
    + the logits (fp16) + softmax (f32) + gradient (fp16) held for the whole Fisher backward
        (cols * vocab * 8 bytes)
    + a fixed allowance for the CUDA context, the triton cache, one layer's recompute activations and the
        allocator slack

    The run prints the real peak after the first checkpoint; this estimate only catches obvious OOMs early
    """
    meta = checkpoint_tensor_meta(model_dir)
    prefix = checkpoint_backbone_prefix(model_dir)
    layer_bytes = {}
    resident = 0
    hidden = vocab = 0
    for key, (n, shape) in meta.items():
        # the tensor key is the module path plus .weight / .bias; compare by module path
        mod_path = key.rsplit(".", 1)[0] if key.rsplit(".", 1)[-1] in ("weight", "bias") else key
        if mod_path.startswith(prefix + "layers."):
            i = mod_path[len(prefix + "layers."):].split(".")[0]
            layer_bytes[i] = layer_bytes.get(i, 0) + n
        elif mod_path == prefix + "embed_tokens":
            resident += n
            vocab, hidden = shape[0], shape[1]
        elif mod_path in (prefix + "norm", "lm_head"):
            resident += n
    pinned = sum(layer_bytes[i] for i in sorted(layer_bytes, key = int)[:max(int(pinned_layers), 0)])
    boundary = len(layer_bytes) * cols * hidden * 2
    logits = cols * vocab * 8
    overhead = 3.5 * 1024 ** 3
    return resident + pinned + max(layer_bytes.values(), default = 0) + boundary + logits + overhead


class ShardStore:
    """
    Random-access reader over the checkpoint's safetensors shards (one open handle per file)
    """
    def __init__(self, model_dir):
        self.model_dir = model_dir
        index = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(index):
            with open(index) as f:
                self.weight_map = {k: os.path.join(model_dir, v) for k, v in json.load(f)["weight_map"].items()}
        else:
            single = os.path.join(model_dir, "model.safetensors")
            if not os.path.exists(single):
                raise FileNotFoundError(f"No model.safetensors or index in {model_dir}")
            self.weight_map = {k: single for k in yh.checkpoint_keys(model_dir)}
        self._handles = {}

    def handle(self, file):
        h = self._handles.get(file)
        if h is None:
            from safetensors import safe_open
            h = safe_open(file, framework = "pt", device = "cpu")
            self._handles[file] = h
        return h

    def get(self, key, device = "cpu"):
        return self.handle(self.weight_map[key]).get_tensor(key).to(device, non_blocking = True)

    def close(self):
        # safe_open handles are mmap wrappers with no explicit close; dropping the references releases them
        self._handles.clear()


class RamTier:
    """
    Bounded CPU cache of checkpoint tensors (LRU, anonymous RAM). The prefetch thread fills it ahead of
    the stream so the GPU rarely waits on NVMe; evicted tensors are simply re-read from the shards. The
    tensors are CLONED into anonymous memory, never kept as mmap views over the shards: a file-backed "tier"
    is just pinned page cache, which the kernel reclaims under the streaming's fault storm and re-faults
    from NVMe (reclaim thrash -> global OOM), whereas anonymous tier RAM is honest budget that the kernel
    swaps to zram under pressure instead of killing the process
    """
    def __init__(self, store, cap_bytes):
        self.store = store
        self.cap = max(int(cap_bytes), 0)
        self.cache = OrderedDict()
        self.used = 0
        self.lock = threading.Lock()

    def _load(self, key):
        # .clone(), not .contiguous(): the store's tensors are mmap views over the shards (already
        # contiguous), so .contiguous() would keep the tier in page cache and .clone() copies it to RAM
        t = self.store.get(key, "cpu").clone()
        self.cache[key] = t
        self.used += t.numel() * t.element_size()
        while self.used > self.cap and self.cache:
            k, v = self.cache.popitem(last = False)
            self.used -= v.numel() * v.element_size()
        # The cap may be smaller than a single tensor (a zero cap keeps nothing); the tensor is still
        # returned so the caller gets it even when it was evicted on load
        return t

    def ensure(self, keys):
        with self.lock:
            out = {}
            for k in keys:
                if k in self.cache:
                    self.cache.move_to_end(k)
                    out[k] = self.cache[k]
                else:
                    out[k] = self._load(k)
            return out


class Prefetcher:
    """
    Background thread that keeps the next layers of the stream resident in the RAM tier.
    The order is reset before the forward (ascending) and before the backward (descending)
    """
    def __init__(self, streamer):
        self.streamer = streamer
        self.q = deque()
        self.lock = threading.Lock()
        self.thread = threading.Thread(target = self._loop, daemon = True)
        self.thread.start()

    def _loop(self):
        while True:
            with self.lock:
                i = self.q.popleft() if self.q else None
            if i is None:
                time.sleep(0.05)
            else:
                self.streamer.ram.ensure(self.streamer.layer_keys(i))

    def set_order(self, indices):
        with self.lock:
            # Pinned layers are already in VRAM: preloading them into the RAM tier would only waste NVMe
            # traffic and tier space
            self.q = deque(i for i in indices if i not in self.streamer.pinned)


class StreamCheckpointLayer(nn.Module):
    """
    Wraps a decoder layer: the layer's own forward runs under activation checkpointing with the weight
    attach inside, so (a) the checkpointed recompute reloads the weights, and (b) the autograd graph only
    pins the wrapper (whose core shell has empty parameters), never the weights. The detach happens OUTSIDE
    the checkpointed fn (streamer.attach frees the previously attached layer, stream_out_pass frees the last):
    a saved tensor that IS the layer's Parameter (e.g. the GDN norm's x * weight) resolves its .data at
    backward time, so detaching inside the recompute would empty it before the layer-local backward reads it
    """
    def __init__(self, core, streamer, idx):
        super().__init__()
        self.core = core
        self.streamer = streamer
        self.idx = idx

    def forward(self, *args, **kwargs):
        def fn(*a, **kw):
            if self.idx not in self.streamer.pinned:
                self.streamer.attach(self.idx)
            return self.core(*a, **kw)
        # early_stop=False: the recompute must run fn in full (attach + the whole layer forward) so the
        # recomputed saved tensors are regenerated with the weights attached. The detach is deferred to
        # streamer.attach (previous layer) / stream_out_pass (last layer), i.e. after this layer's backward
        return torch.utils.checkpoint.checkpoint(fn, *args, **kwargs, use_reentrant = False, early_stop = False)


class LayerStreamer:
    """
    Streams decoder-layer weights through the GPU. The layer modules stay in place in the model
    (the backbone's forward calls them normally); their parameters are emptied at start and
    re-attached around each checkpointed call
    """
    def __init__(self, model_dir, device, backbone_name, layers, ram_cap_bytes, store = None):
        self.device = device
        self.layers = list(layers)
        self.backbone_name = backbone_name
        self.prefix = f"{backbone_name}.layers"
        self.ckpt_prefix = checkpoint_backbone_prefix(model_dir)
        self.store = store if store is not None else ShardStore(model_dir)
        self.ram = RamTier(self.store, ram_cap_bytes)
        self.prefetch = Prefetcher(self)
        self.attaches = 0
        self._attached = None
        self.pinned = set()  # layers whose weights stay resident in VRAM for the whole run (pin_first)
        for i in range(len(self.layers)):
            self.init_shell(i)

    def layer_keys(self, i):
        # The layer's parameter names in checkpoint-key form (the checkpoint may keep a longer backbone prefix)
        return [map_ckpt_key(f"{self.prefix}.{i}.{name}", self.backbone_name, self.ckpt_prefix)
                for name, _ in self.layers[i].named_parameters()]

    def init_shell(self, i):
        # A meta-init'd layer (accelerate init_empty_weights) holds no storage, but set_data cannot cross from
        # meta to a real device ("incompatible tensor type"). Replace each meta param with a real empty param on
        # the compute device so the attach/detach set_data swaps below stay within one device kind. Real params
        # (a non-meta builder) are left alone; attach overwrites them from the checkpoint on first use
        # A meta-init'd layer's persistent buffers (a per-layer rotary inv_freq, a fused mask) would fail deep
        # in the forward: persistent buffers are part of the state dict, so materialize them from the
        # checkpoint where they are stored, and fail up front where they are not
        for name, buf in self.layers[i].named_buffers():
            if not buf.is_meta:
                continue
            key = map_ckpt_key(f"{self.prefix}.{i}.{name}", self.backbone_name, self.ckpt_prefix)
            if key not in self.store.weight_map:
                raise ValueError(f"stream layer {i} keeps a persistent buffer with no checkpoint entry: "
                                 f"{key} (the stream can only materialize buffers the checkpoint stores)")
            parent = self.layers[i]
            for part in name.split(".")[:-1]:
                parent = getattr(parent, part)
            parent.register_buffer(name.split(".")[-1], self.store.get(key, self.device), persistent = True)
        for name, param in list(self.layers[i].named_parameters()):
            if not param.is_meta:
                continue
            parent = self.layers[i]
            for part in name.split(".")[:-1]:
                parent = getattr(parent, part)
            parent.register_parameter(
                name.split(".")[-1],
                torch.nn.Parameter(torch.empty(0, device = self.device, dtype = param.dtype), requires_grad = False))

    def pin_first(self, n):
        # Load the first n layers' weights into VRAM and mark them resident: they are never attached or detached,
        # so the forward and the backward recompute use them directly instead of streaming them. A streamed layer
        # is read from the shards twice per row (the forward's full-model stream + the backward's re-read of the
        # layers the RAM tier evicted); a pinned layer is read once at start, saving both reads for every row. The
        # first layers are pinned because the backward (which runs last-to-first) always re-reads them: they are
        # the first evicted from the tier, so pinning them saves the most traffic. The cost is n x layer-size of
        # VRAM held for the whole run
        self.pinned = set(range(min(max(int(n), 0), len(self.layers))))
        for i in self.pinned:
            layer = self.layers[i]
            for (name, param), key in zip(layer.named_parameters(), self.layer_keys(i)):
                param.data = self.store.get(key, self.device)

    def attach(self, i):
        # Only one layer is resident at a time: free the previously attached layer before loading this one.
        # This is also the deferred detach for the backward: each layer's recompute re-attaches it, and the
        # next layer's attach (triggered by the gradient that this layer's backward just produced) frees it.
        # stream_out_pass detaches the last layer when the backward has finished (there is no next layer).
        if self._attached is not None and self._attached != i:
            self.detach(self._attached)
        self._attached = i
        # Swap each parameter's data in place (a .data swap, not load_state_dict: the shell's shape is
        # empty after a detach, so the shape check would reject the real weights). The recompute's autograd
        # graph pins the attached storage, so the layer-local backward sees the weights until the next
        # attach frees them. The RAM tier is keyed by checkpoint keys (a multimodal checkpoint keeps
        # "model.language_model", the model names it "model"), so index by the mapped key, not the name
        layer = self.layers[i]
        keys = self.layer_keys(i)
        tensors = self.ram.ensure(keys)
        for (name, param), key in zip(layer.named_parameters(), keys):
            param.data = tensors[key].to(self.device, non_blocking = True)
        self.attaches += 1

    def detach(self, i):
        # Empty the shell (frees the parameter's reference to the weights). Called only after the layer's
        # backward is done (the next layer's attach, or detach_all at the end of the backward), never inside
        # the checkpointed fn. The shell stays on the param's own device (set_data cannot change device kind);
        # init_shell makes a meta param real first
        for name, param in self.layers[i].named_parameters():
            param.data = torch.empty(0, device = param.device, dtype = param.dtype)

    def detach_all(self):
        # Free the last attached layer once the backward has finished (no next layer's attach will do it)
        if self._attached is not None:
            self.detach(self._attached)
            self._attached = None


def transformers_build(model_dir):
    """
    Meta-init the HF model so nothing (weights included) touches RAM or VRAM until it is streamed. A multimodal
    checkpoint is loaded as its text-only causal LM (the vision tower and the MTP head are not needed for the
    language-model Hessians)
    """
    import transformers
    from transformers import AutoConfig
    from accelerate import init_empty_weights
    cfg = AutoConfig.from_pretrained(model_dir)
    if hasattr(cfg, "text_config"):
        cls_name = cfg.architectures[0].replace("ForConditionalGeneration", "ForCausalLM")
        cls = getattr(transformers, cls_name, None)
        if cls is None:
            raise ValueError(f"Cannot find a text-only class for {cfg.architectures[0]}")
        with init_empty_weights():
            return cls(cfg.text_config)
    with init_empty_weights():
        return getattr(transformers, cfg.architectures[0])(cfg)


def build_stream_model(model_dir, device, ram_cap_bytes, builder = None, pinned_layers = 0):
    """
    Build the model (meta-init by default), then materialize everything the stream doesn't touch
    (embedding, final norm, lm_head - whatever the architecture calls them) on the device, pin the
    first pinned_layers layers resident in VRAM, and wrap each decoder layer in a StreamCheckpointLayer
    """
    model = builder(model_dir) if builder is not None else transformers_build(model_dir)
    model.eval()
    backbone = model.model
    mods = dict(model.named_modules())
    backbone_name = [n for n, m in mods.items() if m is backbone][0]
    ckpt_prefix = checkpoint_backbone_prefix(model_dir)
    store = ShardStore(model_dir)
    streamer = LayerStreamer(model_dir, device, backbone_name, backbone.layers, ram_cap_bytes, store = store)
    streamer.pin_first(pinned_layers)
    # Resident: every parameter outside the streamed layers, identified by what the stream doesn't cover
    # rather than a hardcoded name list - not every architecture names the parts "embed_tokens"/"norm"
    # (GPT-2 keeps no final norm, Falcon calls it word_norm_l), and a parameter with no checkpoint entry
    # (a tied lm_head weight) keeps the tensor it already shares
    streamed = set()
    for i, layer in enumerate(streamer.layers):
        for pname, _ in layer.named_parameters():
            streamed.add(f"{backbone_name}.layers.{i}.{pname}")
    # Record ties (shared Parameter objects, a tied lm_head weight) so they survive the load: a
    # load_state_dict(assign) replaces the loaded tensor in place and would leave the tied copy
    # pointing at the stale one (named_parameters dedupes, so the checkpoint stores the tie once)
    canonical = {}
    ties = {}
    for name, p in model.named_parameters(remove_duplicate = False):
        if id(p) in canonical:
            ties[name] = canonical[id(p)]
        else:
            canonical[id(p)] = name

    for name, mod in mods.items():
        sd = {}
        for pname, _ in mod.named_parameters(recurse = False):
            full = f"{name}.{pname}" if name else pname
            if full in streamed:
                continue
            key = map_ckpt_key(full, backbone_name, ckpt_prefix)
            if key not in store.weight_map:
                continue
            sd[pname] = store.get(key, device)
        if sd:
            mod.load_state_dict(sd, assign = True, strict = False)
    def _get_tensor(dotted):
        obj = model
        for part in dotted.split("."):
            obj = getattr(obj, part)
        return obj

    for name, src in ties.items():
        # Point the tied copy at the (possibly loaded) tensor of the canonical side of the tie
        _get_tensor(name).data = _get_tensor(src).data
    for i in range(len(backbone.layers)):
        backbone.layers[i] = StreamCheckpointLayer(backbone.layers[i], streamer, i)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, streamer


def stream_out_pass(model, streamer, rows, collectors, args, in_device, head_diag, head_tokens, resume_row,
                   checkpointable, signature):
    """
    The single "out" pass of the diag run: forward + Fisher backward per row, with the stream
    prefetched forward then backward. Returns (head_diag, head_tokens, rows_done)
    """
    n_layers = len(streamer.layers)
    t0 = time.time()
    for c in collectors.values():
        c.begin_pass("out")

    streamer.prefetch.set_order(range(n_layers))
    for r, ids in enumerate(rows):
        if r < resume_row:
            continue
        ids = ids.to(in_device)
        with torch.enable_grad():
            logits = model(input_ids = ids, use_cache = False).logits[0]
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
        streamer.prefetch.set_order(reversed(range(n_layers)))
        for k in range(args.samples):
            grad = probs.to(logits.dtype, copy = True)
            grad[pos, samples[:, k]] -= 1.0
            logits.backward(grad, retain_graph = k < args.samples - 1)
            # The head's output channels are the vocab, so its per-channel Fisher diagonal is the lm_head
            # Hout diagonal that convert.py --out_scales yaqa consumes (the head is the top KLD contributor)
            if head_diag is not None:
                yh.accumulate_head_diag(head_diag, grad)
                head_tokens += ids.shape[-1]
        streamer.detach_all()  # free the last layer: its backward is done and no next layer will attach it
        del logits, probs, grad
        for c in collectors.values():
            c.end_row()
        if checkpointable and ((r + 1) % 5 == 0 or r + 1 == len(rows)):
            yh.save_checkpoint(args.out_dir, signature, r + 1, collectors, head_diag, head_tokens)
            # Early margin check for the pinning budget: the high-water peak is final after row 1, so by the
            # first checkpoint (~10 min in) the VRAM margin the gate only estimated is already in the log
            if torch.cuda.is_available() and torch.cuda.memory.is_initialized():
                print(f" -- Checkpoint row {r + 1}/{len(rows)}; peak VRAM {torch.cuda.max_memory_allocated(0) / 1024**3:.1f} GB", flush = True)
        if (r + 1) % args.log_interval == 0 or r + 1 == len(rows):
            done = r + 1 - resume_row  # rows actually processed this process (skipped ones cost nothing)
            el = time.time() - t0
            eta = el / done * (len(rows) - r - 1)
            line = f" -- Stream pass: row {r + 1}/{len(rows)}, {el:.0f} s, ETA {eta:.0f} s"
            # Live VRAM peak: shows the real margin (the gate only checks the estimate before the run), but
            # only when the pass actually runs on CUDA - the CPU tests must keep the old line format
            if torch.cuda.is_available() and torch.cuda.memory.is_initialized():
                line += f", peak VRAM {torch.cuda.max_memory_allocated(0) / 1024**3:.1f} GB"
            print(line, flush = True)

    for c in collectors.values():
        c.end_pass("out")
    return head_diag, head_tokens, len(rows)


def main_stream(args):
    if not (args.diag and args.unweighted and args.sides == "out"):
        raise ValueError("--stream only supports --diag --unweighted with --sides out")
    if args.device != "0":
        raise ValueError("--stream uses device 0 only")
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    device = "cuda:0"

    # An OOM kill (SIGKILL) is uncatchable and leaves no traceback, so the log is the post-mortem: the PID ties
    # the log to the process, the RAM watch lines show how the memory went, and a manual stop (SIGTERM/SIGINT)
    # prints a line instead of a bare prompt return
    def _on_term(s, f):
        print(f" -- Got signal {s}, stopping (checkpoints every 5 rows; rerun the same command to resume)", flush = True)
        raise SystemExit(128 + s)

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)

    rows = yh.load_rows(args)
    cols = max(r.shape[-1] for r in rows)
    free, _ = torch.cuda.mem_get_info(0)
    # Preflight: a model-aware estimate of the stream's VRAM peak (stream_peak_bytes, weight bytes from the
    # checkpoint headers); the run prints the real peak after the first checkpoint, so this only catches
    # obvious OOMs early
    required = stream_peak_bytes(args.model_dir, cols, args.pinned_layers)
    if free < required:
        raise RuntimeError(
            f"Need ~{required / 1024**3:.1f} GB free VRAM to stream this model at {cols} tokens/row with "
            f"{args.pinned_layers} pinned layer(s), found {free / 1024**3:.1f} GB "
            f"(free up the GPU, or pass fewer --pinned_layers / a smaller --cc)")

    cpu_gb = args.cpu_budget if args.cpu_budget is not None else yh.default_cpu_budget_gb()
    avail = yh.mem_available_gb()
    print(f" -- PID {os.getpid()}; Stream: layers through cuda:0, {args.pinned_layers} pinned in VRAM, RAM tier {cpu_gb:.1f} GB, the rest on disk")
    if avail is not None and avail - cpu_gb < 1.5:
        print(
            f" !! RAM tier {cpu_gb:.1f} GB (anonymous RAM, zram-swappable) leaves only {avail - cpu_gb:.1f} GB for "
            f"the page cache, the OS and everything else - the OOM killer may end this run "
            f"(it checkpoints every 5 rows; rerun the same command to resume). Pass a smaller --cpu_budget")

    watch = yh.RamWatch()
    watch.start()
    try:
        model, streamer = build_stream_model(args.model_dir, device, int(max(cpu_gb, 0.0) * 1024**3), pinned_layers = args.pinned_layers)

        targets, first, last, head = yh.find_targets(args, model)
        if args.sides == "out":
            targets = {k: v for k, v in targets.items() if v[0] != "lm_head"}
            head = False
        if not targets:
            print(" !! Nothing to do")
            return
        if max(r.max().item() for r in rows) >= model.get_input_embeddings().num_embeddings:
            raise ValueError(f"Calibration file {args.cal_data} contains token ids outside the model's vocab")
        in_device = model.get_input_embeddings().weight.device

        collectors = {}
        for name, (key, mod) in targets.items():
            collectors[name] = yh.Collector(name, key, mod, device, False, True, True)

        # Checkpointing (the factors are a few MB, so a crash costs minutes, not hours)
        checkpointable = not args.dry_run
        signature = yh.checkpoint_signature(args) if checkpointable else None
        resume_row = 0
        head_diag = None
        head_tokens = 0
        if checkpointable:
            os.makedirs(args.out_dir, exist_ok = True)
            ckpt = yh.load_checkpoint(args.out_dir, signature)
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

        # Hooks: output gradients on the way back, per collected linear
        kind = ["out"]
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
            # A forward hook that returns a non-None value substitutes it for the module output; register_hook
            # returns a RemovableHandle, so this must end in None or the layer's output is replaced by the handle
            return None

        for name, (key, mod) in targets.items():
            mod.register_forward_hook(lambda m, inp, out, c = collectors[name]: forward_hook(c, inp, out))

        # All parameters are frozen, so the graph starts where the hidden state first requires a gradient
        def start_graph(mod, a, kw):
            if len(a):
                return (a[0].detach().requires_grad_(True),) + tuple(a[1:]), kw
            kw = dict(kw)
            kw["hidden_states"] = kw["hidden_states"].detach().requires_grad_(True)
            return a, kw

        if first is not None:
            first.register_forward_pre_hook(start_graph, with_kwargs = True)

        head_diag, head_tokens, rows_done = stream_out_pass(
            model, streamer, rows, collectors, args, in_device, head_diag, head_tokens, resume_row,
            checkpointable, signature)
        torch.cuda.synchronize()
        print(f" -- Peak VRAM: cuda:0 {torch.cuda.max_memory_allocated(0) / 1024**3:.1f} GB")

        if args.dry_run:
            return
        os.makedirs(args.out_dir, exist_ok = True)
        if head_diag is not None and head_tokens > 0:
            head_diag = (head_diag / head_tokens).cpu()
        for c in collectors.values():
            extra = {"hout_diag": head_diag} if head_diag is not None and c.key == "lm_head" else None
            c.save(args.out_dir, args.sides, extra)
        if head_diag is not None and not any(c.key == "lm_head" for c in collectors.values()):
            from safetensors.torch import save_file
            save_file({"hout_diag": head_diag}, os.path.join(args.out_dir, "lm_head.safetensors"))
        if checkpointable and os.path.exists(yh.checkpoint_path(args.out_dir)):
            os.remove(yh.checkpoint_path(args.out_dir))
        streamer.store.close()
        print(f" -- Wrote {len(collectors)} tensors to {args.out_dir}" + (" (plus lm_head)" if head_diag is not None else ""))
    finally:
        min_avail = watch.stop()
        if min_avail != float("inf"):
            print(f" -- RAM: min available during the run {min_avail:.1f} GB")


if __name__ == "__main__":
    raise SystemExit("Run via util/yaqa_hessians.py --stream")