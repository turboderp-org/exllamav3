import argparse
import torch
import time
import sys
from .. import Config, Model, Tokenizer
from ..modules import Linear, Embedding
from ..modules.linear import convert_exl3_group
from ..modules.mlp import merge_out_sensitivity, finalize_out_sensitivity
from ..modules.quant.exl3_lib.quantize import auto_split, clear_temp_buffers
from ..modules.quant.exl3_lib import quantize as exl3_quantize
from ..util.memory import is_integrated_device
from ..modules.quant.exl3_lib.hessian_packed import packed_numel
from ..modules.quant import LinearFP16, LinearEXL3
from ..util.progress import ProgressBar
from ..util.memory import free_mem, malloc_trim
from ..util import Timer, human_time
from ..util.tensor import save_tensor_image
from ..util.measures import cosine_error, sqnr
from .calibration_data import get_default_calibration, get_file_calibration
from .compile import compile_model, dsize
from .ngram import quantize_embedding
from .moe_affinity import make_store as make_affinity_store, merge_stores as merge_affinity_stores, \
    combine_down as combine_affinity_down, combine_down_parallel as combine_affinity_down_parallel, \
    quantize_gate_up as quantize_affinity_gate_up
from .allocation import create_q_strategy, create_q_strategy_from_recipe, print_strategy, HALF_RATES
from ..loader.safetensors_alt import save_file, safe_open
import contextlib, os, shutil, signal
import json
import threading
from pathlib import Path
from collections import deque
import re

col_default = "\u001b[0m"
col_red = "\u001b[31;1m"

torch.set_printoptions(precision = 5, sci_mode = False, linewidth = 200)


def monkeypatch_triton_autotuner_thread_safety():
    """
    Triton's Autotuner.run() stores the call's arguments as `self.nargs` on the shared
    kernel object and nulls the attribute on exit.

    capture_module_parallel / advance_state_parallel run one worker thread per device
    through the same JIT kernels, so a thread finishing run() while another is still inside
    the seconds-long benchmark loop poisons {**self.nargs, ...}

    Every use of nargs is confined to the calling thread's run() frame, so rebinding the
    attribute to thread-local storage removes the race with no behavioral change
    single-threaded. A data descriptor on the class also overrides pre-existing instance
    attributes, so the patch is safe to apply at any point.
    """
    try:
        from triton.runtime.autotuner import Autotuner
    except ImportError:
        return
    if getattr(Autotuner, "_exl3_tls_nargs", False):
        return

    def _get_nargs(self):
        tls = self.__dict__.get("_exl3_nargs_tls")
        return getattr(tls, "value", None) if tls is not None else None

    def _set_nargs(self, value):
        tls = self.__dict__.get("_exl3_nargs_tls")
        if tls is None:
            tls = self.__dict__.setdefault("_exl3_nargs_tls", threading.local())
        tls.value = value

    Autotuner.nargs = property(_get_nargs, _set_nargs)
    Autotuner._exl3_tls_nargs = True

monkeypatch_triton_autotuner_thread_safety()


parser = argparse.ArgumentParser(allow_abbrev = False)
parser.add_argument("-i", "--in_dir", type = str, default = None, help = "Input (model) directory")
parser.add_argument("-w", "--work_dir", type = str, default = None, help = "Working directory")
parser.add_argument("-o", "--out_dir", type = str, default = None, help = "Output directory")
parser.add_argument("-ss", "--shard_size", type = int, help = "Max shard size in MB, default: 8192")
parser.add_argument("-b", "--bits", type = float, help = "Bits per weight")
parser.add_argument("-rcp", "--recipe", type = str, default = None, help = "Per-tensor bitrate recipe (YAML from sc_optimize.py, or hand-written), used in place of the budgeted allocation from --bits / --head_bits. Tensor keys may be wildcard patterns, resolved top to bottom (later entries override).")
parser.add_argument("-hb", "--head_bits", type = float, default = None, help = "Bits per weight, output (head) layer: 1-8, 1.5/2.5/3.5 (mul1 codebook), or 16 to store unquantized, default: 6")
parser.add_argument("-mb", "--mtp_bits", type = float, default = None, help = "Bits per weight, MTP layers: 1-8, 1.5/2.5/3.5 (mul1 codebook), or 16 to store unquantized, default: 4")
parser.add_argument("-vb", "--vision_bits", type = int, default = None, help = "Bits per weight, vision model layers, 1-8, or 16 to store unquantized, default: architecture's default (6 for validated towers, else 16)")
parser.add_argument("-hq", "--hq", type = int, nargs = "?", const = 1, default = 0, help = "Increase bitrate of select layers for supported models (MoE mostly): each promoted module's floor rises by its select_hq_bits above the base rate; -hq 2 doubles the promotion (-hq N: N times)")
parser.add_argument("-ngb", "--ngram_bits", type = int, default = None, help = "Bits per weight for hashed n-gram embedding tables, 1-8, default: --bits rounded")
parser.add_argument("-eb", "--embed_bits", type = int, default = None, help = "Bits per weight, token embedding table: 1-8, or 16 to store unquantized, default: 16")
parser.add_argument("-ngf", "--ngram_file", type = str, default = None, help = "Pre-quantized n-gram table file (from util/convert_ngram.py) to use instead of quantizing the table")
parser.add_argument("-r", "--resume", action = "store_true", help = "Resume interrupted job from working directory")
parser.add_argument("-cd", "--cal_data", type = str, default = None, help = "Calibration data file (safetensors with packed token rows, e.g. from sc_trace.py) used instead of the bundled corpus mix")
parser.add_argument("-cr", "--cal_rows", type = int, help = "Calibration data size, rows, default: 250")
parser.add_argument("-cc", "--cal_cols", type = int, help = "Calibration data size, columns, default: 2048")
parser.add_argument("-cpi", "--checkpoint_interval", type = int, default = 120, help = "Minimum checkpoint interval, in seconds")
parser.add_argument("-lcpi", "--last_checkpoint_index", type = int, default = None, help = "Last module index to checkpoint (for debug purposes)")
parser.add_argument("-v", "--verbose", action = "store_true", help = "Verbose mode")
parser.add_argument("-d", "--devices", type = str, default = "0", help = "List of devices to use for quantization, e.g. --devices 0,1,2")
parser.add_argument("-dr", "--device_ratios", type = str, default = "", help = "Split ratio for devices, e.g. --device_ratio 2,2,4")
parser.add_argument("-img", "--image_dump", action = "store_true", help = "Save model tensors as images (saved to working directory)")
parser.add_argument("-cb", "--codebook", type = str, default = "mul1", help = "Codebook: mul1 (default), mcg or 3inst")
parser.add_argument("-hess", "--hessians", type = str, default = None, help = "Directory of precomputed per-tensor Hessians (<key>.safetensors with hin (in, in) and/or hout (out, out), square or packed upper triangle, and/or hout_diag, e.g. YAQA-style Kronecker factors from a separate gradient pass, see util/yaqa_hessians.py). Tensors with hin skip the calibration forward passes; tensors with hout use two-sided LDLQ")
parser.add_argument("-h1", "--hessians_one_sided", action = "store_true", help = "With --hessians: keep the regular one-sided LDLQ for tensors that have hout, leaving the output side to --out_scales yaqa")
parser.add_argument("-mae", "--moe_affinity_eps", type = float, default = None, help = "Quantize each block-sparse expert against its own Hessian, with calibration tokens weighted by eps + the expert's routing weight relative to its mean (zero for tokens not routed to it, see conversion/moe_affinity.py). Default: 0.05 for MoE models calibrated with all experts active (ignored for dense and repeated-layer models); pass 0 to disable and use one shared unweighted gate/up Hessian per layer")
parser.add_argument("-sh", "--scaled_hessian", action = argparse.BooleanOptionalAction, default = None, help = "Factor the calibration Hessian per tensor with the tensor's input channel scales folded in, so LDLQ's error feedback weights each row by what its error costs at the output (one more Cholesky per tensor). On by default, so -sh and --scaled_hessian are no-ops; --no-scaled_hessian shares one factorization per input instead")
parser.add_argument("-hreg", "--hessians_reg", type = float, default = None, help = "Diagonal regularization of the output-side Hessian, relative to its mean diagonal (default: same as input side, 0.025). Larger values blend toward plain one-sided LDLQ")
parser.add_argument("-pm", "--parallel_mode", action = "store_true", help = "Deprecated (no-op): parallel mode is now the default; layers with fewer tensors than devices fall back to tile splitting")
parser.add_argument("--no_swap", action = "store_true", help = "Keep weights, Hessians and factors on the device between uses instead of swapping them to system memory (unified-memory systems, where a swap is a second copy in the same pool). Default on integrated GPUs")
parser.add_argument("--max_module", type = int, help = "End quantization after this many modules, includes embedding and norm layers (for debug purposes)", default = None)

group = parser.add_mutually_exclusive_group()
group.add_argument("--out_scales", type = str, default = "auto", choices = ["auto", "always", "never", "yaqa"], help = "Output channel scales: always, never, auto (default): always, except for gate and up projections of gated MLPs whose calibration statistics predict a lower error without, or yaqa: per-channel scales that account for how much each output channel matters, from the diagonal of the output-side Hessians in --hessians (tensors without one are treated as in auto)")

parser.add_argument("--override_anyway", action = "store_true", help = "Allow resuming even when overriding settings that will break the existing job.")

num_ref_states = 5

progress_lock = threading.Lock()
curr_progress = 0
max_progress = 0

def check_system():
    if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") is not None:
        print(
            "\n"
            f" !! {col_red}IMPORTANT: The environment variable TORCH_ALLOW_TF32_CUBLAS_OVERRIDE is set!{col_default}\n"
            f" !! {col_red}This causes Torch to run in reduced precision mode, which is likely to cause this "
            f"script to fail or result in broken models.{col_default}\n"
            "\n"
        )


def save_dict(filename, dict_, args):
    path = os.path.join(args["work_dir"], filename)
    with open(path, "w", encoding = "utf8") as f:
        f.write(json.dumps(dict_, indent = 4))


def load_dict(filename, args):
    path = os.path.join(args["work_dir"], filename)
    with open(path, "r", encoding = "utf8") as f:
        return json.load(f)


def _preserve_to_cpu(o):
    if torch.is_tensor(o):
        return o.detach().to("cpu")
    if isinstance(o, dict):
        return {k: _preserve_to_cpu(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return type(o)(_preserve_to_cpu(v) for v in o)
    return o


def save_preserves(quant_preserves, idx, filename: str, args):
    """
    What the last completed module preserved for the modules after it (params["quant_preserve"]: shared
    K/V pools and index selections, carried mHC pre-weights, ...), per calibration row, so a resumed job can
    start at a module that reads them. Nothing is written for models that preserve nothing
    """
    rows = [_preserve_to_cpu(qp.get(idx, {})) for qp in quant_preserves]
    if any(rows):
        torch.save({"idx": idx, "rows": rows}, os.path.join(args["work_dir"], filename))


def load_preserves(args, job_state, num_rows):
    """Preserved tensors of the checkpoint being resumed, as save_preserves wrote them, else empty"""
    path = os.path.join(args["work_dir"], "ckpt", "preserve.pt")
    if not job_state.get("next_module_idx") or not os.path.exists(path):
        return [{} for _ in range(num_rows)]
    saved = torch.load(path, map_location = "cpu")
    assert saved["idx"] == job_state["next_module_idx"] - 1 and len(saved["rows"]) == num_rows, \
        "ckpt/preserve.pt does not match the checkpoint"
    return [{saved["idx"]: row} for row in saved["rows"]]


def save_pending_captures(pending_H: dict, filename: str, args):
    """Hessians of modules that are visited again before they quantize (see the conversion schedule in main)"""
    if pending_H:
        torch.save(pending_H, os.path.join(args["work_dir"], filename))


def load_pending_captures(args, job_state) -> dict:
    path = os.path.join(args["work_dir"], "ckpt/pending_h.pt")
    if not job_state.get("next_module_idx") or not os.path.exists(path):
        return {}
    return torch.load(path, weights_only = False)


def load_tensor(filename, args):
    path = os.path.join(args["work_dir"], filename)
    with safe_open(path, framework = "pt", device = "cpu") as f:
        if "tensor" in f.keys():
            return f.get_tensor("tensor")
        else:
            tensors = []
            i = 0
            while f"tensor.{i}" in f.keys():
                tensors.append(f.get_tensor(f"tensor.{i}"))
                i += 1
            return tensors


def save_tensor(tensor, filename: str, args):
    path = os.path.join(args["work_dir"], filename)
    if isinstance(tensor, dict):
        save_file({
            k: v for k, v in tensor.items()
        }, path)
    elif isinstance(tensor, list):
        save_file({
            f"tensor.{i}": t for i, t in enumerate(tensor)
        }, path)
    else:
        save_file({
            "tensor": tensor
        }, path)


def recover_checkpoint(work_dir):
    """
    Checkpoint saving swaps ckpt_new/ in with two renames (ckpt/ to ckpt_old/, then ckpt_new/ to ckpt/). An interrupt
    or crash between them leaves no ckpt/. The first rename only runs once ckpt_new/ is complete, so restore that,
    else the previous checkpoint in ckpt_old/. Runs before prepare_env, which would recreate ckpt/ empty; an empty
    ckpt/ left by an earlier failed resume is removed first
    """
    ckpt_dir = os.path.join(work_dir, "ckpt")
    if os.path.exists(os.path.join(ckpt_dir, "job.json")):
        return
    if os.path.isdir(ckpt_dir):
        try:
            os.rmdir(ckpt_dir)
        except OSError:
            return  # not empty: leave it for the user to inspect
    for name in ("ckpt_new", "ckpt_old"):
        candidate = os.path.join(work_dir, name)
        if os.path.exists(os.path.join(candidate, "job.json")):
            print(f" -- Restoring checkpoint from {name}")
            os.rename(candidate, ckpt_dir)
            return


def prepare_env(args):
    qtensors_dir = os.path.join(args["work_dir"], "qtensors")
    ckpt_dir = os.path.join(args["work_dir"], "ckpt")
    images_dir = os.path.join(args["work_dir"], "images")
    os.makedirs(args["work_dir"], exist_ok = True)
    os.makedirs(qtensors_dir, exist_ok = True)
    os.makedirs(ckpt_dir, exist_ok = True)
    os.makedirs(images_dir, exist_ok = True)


def prepare(args) -> (dict, dict, bool, str):
    check_system()

    if not args.work_dir:
        return None, None, False, "Must specify --work_dir"
    if not args.in_dir and not args.resume:
        return None, None, False, "Specify either --in_dir to start a new job or --resume to resume an interrupted job"
    if not args.out_dir and not args.resume:
        return None, None, False, "Must specify --out_dir or --resume"
    if args.codebook not in ["mcg", "mul1", "3inst"]:
        return None, None, False, "Codebook must be 'mcg', 'mul1' or '3inst'"
    if args.bits is not None and (args.bits > 8 or args.bits < 1):
        return None, None, False, "--bits must be between 1 and 8"
    if args.head_bits is not None and (args.head_bits > 8 or args.head_bits < 1) and args.head_bits != 16:
        return None, None, False, "--head_bits must be between 1 and 8, or 16"
    if args.mtp_bits is not None and (args.mtp_bits > 8 or args.mtp_bits < 1) and args.mtp_bits != 16:
        return None, None, False, "--mtp_bits must be between 1 and 8, or 16"
    if not args.resume and args.bits is None and not args.recipe:
        return None, None, False, "Specify either --bits or --recipe"

    # Per-tensor recipe: parsed up front so its bitrates can stand in for --bits/--head_bits.
    # The tensor map is stored in the job args below, so a resumed job keeps quantizing to the
    # strategy it started with even if the recipe file changes on disk
    recipe_tensors = None
    recipe_bits = None
    recipe_head_bits = None
    if args.recipe:
        if not os.path.isfile(args.recipe):
            return None, None, False, f"Recipe file not found: {args.recipe}"
        import yaml
        try:
            with open(args.recipe, "r", encoding = "utf8") as f:
                recipe = yaml.safe_load(f)
        except yaml.YAMLError as e:
            return None, None, False, f"Recipe is not valid YAML (keys starting with '*' must be quoted):\n{e}"
        recipe_tensors = recipe.get("tensors") if isinstance(recipe, dict) else None
        if not isinstance(recipe_tensors, dict) or not recipe_tensors:
            return None, None, False, "Recipe must contain a non-empty 'tensors' mapping"
        # Integer bitrates 1-8 (or 16 = unquantized), plus the half-integer trellis rates (mul1 codebook)
        def ok(v):
            if isinstance(v, bool) or not isinstance(v, (int, float)): return False
            return (float(v).is_integer() and (1 <= v <= 8 or v == 16)) or float(v) in HALF_RATES
        bad = [k for k, v in recipe_tensors.items() if not ok(v)]
        if bad:
            return None, None, False, f"Recipe bitrates must be integers 1-8, 16, or one of {HALF_RATES}; bad keys e.g.: {bad[:5]}"
        recipe_bits = recipe.get("achieved_bpw") or recipe.get("target_bpw")
        if args.bits is None and recipe_bits is None:
            return None, None, False, "Recipe has no target_bpw/achieved_bpw; pass --bits for reporting"
        recipe_head_bits = recipe.get("head_bits")
        if args.bits is not None:
            print(" !! Warning: --recipe given, --bits is used for reporting only")
        if args.hq:
            print(" !! Warning: with --recipe, --hq only applies to MTP layers")

    in_args = { "work_dir": args.work_dir }
    if args.resume:
        recover_checkpoint(args.work_dir)
        in_args = load_dict("args.json", in_args)
        in_args["work_dir"] = args.work_dir

    prepare_env(in_args)

    def override(arg, can_override, default):
        if (arg not in args or vars(args)[arg] is None) and arg not in in_args:
            if default is not None:
                in_args[arg] = default
            else:
                raise ValueError(f" ## Missing required argument: {arg}")
        if arg in args and vars(args)[arg] is not None:
            new = vars(args)[arg]
            if arg in in_args and in_args[arg] != new:
                if not new and parser.get_default(arg) is not None:
                    # An unset store_true flag (or a zero/empty default) can't be told from "unspecified":
                    # the resumed job's saved value stands (e.g. --hq stays on when resuming without it).
                    # Arguments with a None default on the parser are only False/0 when explicitly passed
                    return
                if can_override:
                    print(
                        f" !! Warning: Overriding {arg} from existing job, was: {in_args[arg]}, "
                        f"new value: {new}"
                    )
                else:
                    raise ValueError(
                        f" ## Error: Resuming job with {arg} = {in_args[arg]}, "
                        f"cannot override with new value of {new}. "
                        f"Please start a new job to change this value."
                    )
            in_args[arg] = new

    for arg_, can_override, default in [
        ("in_dir", True, None),
        ("out_dir", True, None),
        ("shard_size", True, 8192),
        ("bits", False, recipe_bits),
        ("recipe", False, ""),
        ("head_bits", False, recipe_head_bits or 6),
        ("mtp_bits", True, 4),
        ("vision_bits", True, 0),  # 0 = auto: architecture's default_vision_bits cap, or 16
        ("hq", False, 0),
        ("ngram_bits", False, 0),  # 0 = auto: --bits rounded
        ("ngram_file", False, ""),
        ("embed_bits", False, 16),
        ("cal_data", False, ""),
        ("cal_rows", False, 250),
        ("cal_cols", False, 2048),
        ("checkpoint_interval", True, None),
        ("last_checkpoint_index", True, -1),
        ("devices", True, None),
        ("device_ratios", True, None),
        ("codebook", True, "mul1"),
        ("hessians", False, ""),
        ("hessians_reg", False, 0.025),
        ("hessians_one_sided", False, False),
        ("scaled_hessian", False, True),
        ("moe_affinity_eps", False, 0.05),  # 0 = off; auto-skipped for dense / repeated-layer models
        ("no_swap", True, False),
    ]:
        override(arg_, can_override if not args.override_anyway else True, default)

    # Bitrates outside the main budget must be supported rates; the half-integer ones need the mul1 codebook
    half_ok = in_args["codebook"] == "mul1"
    for arg_ in ("head_bits", "mtp_bits"):
        v = in_args[arg_]
        if v == 16 or (float(v).is_integer() and 1 <= v <= 8):
            in_args[arg_] = int(v)
        elif not (half_ok and v in HALF_RATES):
            return None, None, False, f"--{arg_} must be an integer 1-8, 16, or one of {HALF_RATES} with the mul1 codebook, got {v}"
    in_args["hq"] = int(in_args["hq"] or 0)   # jobs saved by older versions hold a bool
    if in_args["hq"] < 0:
        return None, None, False, f"--hq must be a positive promotion multiplier, got {in_args['hq']}"
    if in_args["embed_bits"] != 16 and not 1 <= in_args["embed_bits"] <= 8:
        return None, None, False, f"--embed_bits must be an integer 1-8, or 16, got {in_args['embed_bits']}"
    if in_args["moe_affinity_eps"] < 0:
        return None, None, False, f"--moe_affinity_eps must be non-negative (0 to disable), got {in_args['moe_affinity_eps']}"
    if recipe_tensors is not None and not half_ok and any(v in HALF_RATES for v in recipe_tensors.values()):
        return None, None, False, "Recipe uses half-integer bitrates, which need the mul1 codebook"

    # Recipe strategy travels with the job; a stored map from a resumed job wins over the file
    if recipe_tensors is not None and "recipe_strategy" not in in_args:
        in_args["recipe_strategy"] = recipe_tensors

    # Momentary args
    in_args["image_dump"] = args.image_dump
    in_args["verbose"] = args.verbose
    in_args["apply_out_scales"] = {"always": True, "never": False, "auto": None, "yaqa": None}[args.out_scales]
    in_args["out_scales_hessian"] = args.out_scales == "yaqa"
    if in_args["out_scales_hessian"] and not in_args["hessians"]:
        return None, None, False, "--out_scales yaqa takes its output-side Hessians from --hessians"
    if in_args["hessians_one_sided"] and not in_args["hessians"]:
        return None, None, False, "--hessians_one_sided needs --hessians"
    in_args["max_module"] = args.max_module

    if args.resume:
        job_state = load_dict("ckpt/job.json", in_args)
        print(" -- Resuming existing job")
    else:
        print(" -- Creating new job")
        job_state = {
            "next_module_idx": 0,
            "q_strategy": None,
        }
        save_dict("args.json", in_args, in_args)
        save_dict("ckpt/job.json", job_state, in_args)

    warn_experimental = False
    print(f"    Input directory: {in_args['in_dir']}")
    print(f"    Output directory: {in_args['out_dir']}")
    print(f"    Working directory: {in_args['work_dir']}")
    print(f"    Calibration size: {in_args['cal_rows']} rows, {in_args['cal_cols']} columns")
    if in_args.get("cal_data"):
        print(f"    Calibration data: {in_args['cal_data']}")
    print(f"    Target bitrate: {in_args['bits']} (decoder), {in_args['head_bits']} (head)")
    if in_args.get("recipe_strategy"):
        print(f"    Recipe: {in_args.get('recipe')} ({len(in_args['recipe_strategy'])} tensors)")
    print("    Output scales: " + (
        "yaqa" if in_args["out_scales_hessian"] else
        {True: "always", False: "never", None: "auto"}[in_args["apply_out_scales"]]
    ))
    print(f"    Codebook: {in_args['codebook']}")

    if warn_experimental:
        print(
            f" !! {col_red}WARNING, experimental options are selected. The quantized model may not work in future "
            f"versions of ExLlamaV3 {col_default}"
        )

    if not args.resume:
        qt_dir = os.path.join(in_args["work_dir"], "qtensors")
        clear = [p for p in Path(qt_dir).glob("*.safetensors") if p.is_file()]
        if len(clear):
            print(f" !! Deleting {len(clear)} safetensors file(s) from {qt_dir}")
        in_args["clear_files"] = clear

    return in_args, job_state, True, None


def get_base_model(args):
    config = Config.from_directory(args["in_dir"])
    # Block-scaled fp4/fp8 checkpoint tensors stay packed in VRAM and dequantize per use (the capture and
    # advance forwards run one projection at a time anyway); lossless, see LinearFP16Packed
    config.infer_params.packed_fp16_source = True
    print(" -- Loaded model config")
    print(f"    Architecture: {config.architecture}")
    model = Model.from_config(config)
    use_reference_state = not model.caps.get("uncalibrated_quantize", False)
    assert model.caps.get("can_quantize", True), "Cannot quantize this model type."
    print(" -- Created model instance:")
    print(model.get_layout_tree(4))
    mtp_model = model.from_config(config, component = "mtp") if "mtp" in config.model_classes else None
    if mtp_model:
        print(" -- Created MTP model instance:")
        print(mtp_model.get_layout_tree(4))
    vision_bits = args.get("vision_bits", 0)
    assert vision_bits in (0, 16) or 1 <= vision_bits <= 8, \
        " ## --vision_bits must be 1-8, or 16 to store the vision model unquantized"
    if vision_bits not in (0, 16) and "vision" not in config.model_classes:
        print(" !! Warning, --vision_bits given but model has no vision component, ignoring")
        vision_bits = 16
    vision_model = model.from_config(config, component = "vision") \
        if vision_bits != 16 and "vision" in config.model_classes else None
    if vision_bits == 0:
        # Auto: architectures whose towers are validated for (effectively lossless) low-bpw
        # quantization declare a default in the vision model's caps; anything else stays fp16.
        # --vision_bits 16 remains the explicit override to copy the tower unquantized
        vision_bits = vision_model.caps.get("default_vision_bits", 16) if vision_model else 16
        if vision_bits == 16:
            vision_model = None
    args["vision_bits"] = vision_bits
    if vision_model:
        print(f" -- Created vision model instance (quantizing to {vision_bits} bpw):")
        print(vision_model.get_layout_tree(4))
    if use_reference_state:
        tokenizer = Tokenizer.from_config(config)
        print(" -- Loaded tokenizer")
        print(f"    Vocab size: {tokenizer.actual_vocab_size}")
    else:
        tokenizer = None
    if hasattr(config, "rope_settings"):
        if config.rope_settings:
            config.rope_settings.print()
        else:
            print(" -- No RoPE settings")
    return config, model, mtp_model, vision_model, tokenizer, use_reference_state


def prepare_state(args, job_state, config, model, tokenizer):
    idx = job_state["next_module_idx"]
    if idx == 0:
        print(" -- Preparing input state")
        if args.get("cal_data"):
            print(f"    Calibration data: {args['cal_data']}")
            state = get_file_calibration(args, tokenizer)
        else:
            state = get_default_calibration(args, tokenizer)
        original_input_ids = None
    else:
        schedule = model.conversion_schedule()
        if idx < len(schedule):
            print(f" -- Resuming at: {model.modules[schedule[idx][0]].key}" +
                  (f" (pass {schedule[idx][1] + 1})" if schedule[idx][1] else ""))
        else:
            print(f" -- Resuming after: {model.modules[schedule[idx - 1][0]].key}")
        state = load_tensor("ckpt/state.safetensors", args)
        original_input_ids = load_tensor("ckpt/original_input_ids.safetensors", args)
    return state, original_input_ids


# Set from the model's caps in main(). calibration_state_dtype: storage dtype of the calibration states between
# modules, for models whose state is a wide stack (several hidden states per position). calibration_state_slot:
# the slot of such a stack that the per-module error is measured on (the others pass through a module unchanged
# and would dilute it)
state_dtype = None
state_slot = None

def store_state(rs: torch.Tensor, dst: torch.Tensor | None = None) -> torch.Tensor:
    if state_dtype is not None and rs.is_floating_point() and rs.dim() == 4 and rs.dtype != state_dtype:
        rs = rs.to(state_dtype)
    if (
        dst is not None and dst.device.type == "cpu" and
        dst.shape == rs.shape and dst.dtype == rs.dtype and dst.is_contiguous()
    ):
        dst.copy_(rs)
        return dst
    return rs.cpu()


def get_state_error(x, ref):
     if state_slot is not None and x.dim() == 4:
         x, ref = x[:, :, state_slot], ref[:, :, state_slot]
     x = x.reshape(-1, x.shape[-1]).float()
     ref = ref.reshape(-1, ref.shape[-1]).float()
     err = torch.linalg.norm(x - ref, 'fro') / torch.linalg.norm(ref, 'fro')
     sq = sqnr(x, ref)
     cos = cosine_error(x, ref)
     return err.item(), cos, sq


def unpack_sym(t, n):
    """
    Symmetric (n, n) matrix from its packed upper triangle (row-major, as written by util/yaqa_hessians.py). Full
    matrices pass through
    """
    if t.dim() == 2:
        return t.float()
    assert t.dim() == 1 and t.numel() == n * (n + 1) // 2, "packed Hessian size"
    out = torch.zeros((n, n), dtype = torch.float)
    out[torch.ones((n, n), dtype = torch.bool).triu_()] = t.float()
    out += out.triu(1).T
    return out


def get_H_data(args, linear, capture_H, state):
    """
    Hessians for one Linear, as (H_data, H_out). H_data: captured online (calibrated conversion), or built from the
    hin (in, in) of the tensor's --hessians file, or the uncalibrated placeholder. H_out: the file's hout (out, out)
    if present, enabling two-sided LDLQ; a --hessians export with hout only keeps the online input-side capture
    """
    hin = hout = None
    path = os.path.join(args["hessians"], linear.key + ".safetensors") if args.get("hessians") else None
    if path and os.path.exists(path):
        two_sided = not args.get("hessians_one_sided")
        with safe_open(path, framework = "pt", device = "cpu") as f:
            hin = unpack_sym(f.get_tensor("hin"), linear.in_features) if "hin" in f.keys() and not state else None
            hout = unpack_sym(f.get_tensor("hout"), linear.out_features) if "hout" in f.keys() and two_sided else None
        assert hin is None or hin.shape == (linear.in_features, linear.in_features), f"{linear.key}: hin shape"
        assert hout is None or hout.shape == (linear.out_features, linear.out_features), f"{linear.key}: hout shape"
    if state:
        return capture_H[linear.qmap], hout
    hd = linear.init_H_data(False)
    if hin is not None:
        hd.update({"H": hin, "H_swap_device": linear.device, "count": 1})
    elif path:
        print(f" !! No precomputed Hessian for {linear.key}, quantizing uncalibrated")
    return hd, hout


def get_out_hessian_diags(args, linears):
    """
    Diagonals of the output-side Hessians of the given Linears for --out_scales yaqa, by key: the hout_diag of each
    tensor's --hessians file, or the diagonal of its hout. Tensors without a file are left out
    """
    diags = {}
    if not args.get("out_scales_hessian"):
        return diags
    for linear in linears:
        path = os.path.join(args["hessians"], linear.key + ".safetensors")
        if not os.path.exists(path):
            continue
        n = linear.out_features
        with safe_open(path, framework = "pt", device = "cpu") as f:
            if "hout_diag" in f.keys():
                diag = f.get_tensor("hout_diag").float()
            elif "hout" in f.keys():
                h = f.get_tensor("hout")
                # Row i of a packed upper triangle starts with its diagonal element
                i = torch.arange(n, dtype = torch.long)
                diag = (h.diagonal() if h.dim() == 2 else h[i * n - i * (i - 1) // 2]).float()
            else:
                continue
        assert diag.shape == (n,), f"{linear.key}: hout diagonal shape"
        diags[linear.key] = diag
    return diags


def make_quant_args(args, idx, K, devices, device_ratios = None, out_sensitivity = None, out_hessian_diag = None,
                    key = None):
    quant_args = {
        "seed": idx,
        "K": K,
        "devices": devices,
        "device_ratios": device_ratios,
        "apply_out_scales": args["apply_out_scales"],
        "debug_dir": os.path.join(args["work_dir"], "debug"),
        "key": key,
    }
    if out_sensitivity is not None:
        quant_args["out_sensitivity"] = out_sensitivity
    if out_hessian_diag is not None:
        quant_args["out_hessian_diag"] = out_hessian_diag
    if args.get("hessians_reg") is not None:
        quant_args["sigma_reg_out"] = args["hessians_reg"]
    if args.get("scaled_hessian"):
        quant_args["scaled_hessian"] = True
    if args["codebook"] == "mcg":
        quant_args.update({"mcg": True})
    elif args["codebook"] == "mul1":
        quant_args.update({"mul1": True})
    return quant_args


def print_quantized_linear(config, linear, quant_args, proxy_err, time_str = ""):
    flags = "y" if quant_args.get("out_scales_hessian") else "o" if quant_args["apply_out_scales"] else "."
    flags += "f" if quant_args["q_fallback"] else "."
    proxy_err_str = (
        "(zero)  " if quant_args["zeros"] else
        "(big)   " if proxy_err >= 9.9 else
        f"{proxy_err:8.6f}" if proxy_err >= 0.0 else
        "(OoM)   "
    )
    proxy_err_label = "proxy_err" if not quant_args["q_fallback"] else "rmse     "
    print(
        f" -- Quantized: {linear.key:{config.stc.max_key_len() + 8}}"
        f"  bpw: {quant_args['K']:5.2f}"
        f"  {proxy_err_label}: {proxy_err_str}"
        f"  {flags}"
        f"  g_sc: {quant_args['g_scale']:.6f}"
        f"{time_str}",
        flush = True
    )


def _dynamic_stack_limits(devices) -> tuple[int, int]:
    """Stack count and L-factor float budget for group_quant_linears: keeps conservative
    (16, 2.5e8) on <= 20 GiB free VRAM and scales up on higher-VRAM GPUs so stacked LDLQ
    steps fill full GPU waves without tail waste."""
    min_free = None
    for d in devices or ():
        try:
            dev = torch.device(d)
            if dev.type == "cuda":
                free_b, _ = torch.cuda.mem_get_info(dev)
                min_free = free_b if min_free is None else min(min_free, free_b)
        except Exception:
            pass
    if min_free is None or min_free < (20 << 30):
        return 16, int(2.5e8)
    if min_free < (36 << 30):
        return 32, int(6.0e8)
    return 64, int(1.1e9)


def _dynamic_max_stack(devices) -> int:
    return _dynamic_stack_limits(devices)[0]


def group_quant_linears(linears, strategy, capture_H, max_cat_cols = 32768, max_stack = 16,
                        scaled_hessian = False, max_l_floats = int(2.5e8)):
    """
    Partition linears into groups for batched quantization. Tensors sharing a Hessian (same qmap) at the same
    bitrate concatenate along out_features; leftover same-shape, same-bitrate tensors with individual Hessians
    (block-sparse down projections, or small per-expert gate/up pairs under scaled_hessian) stack with per-tensor L.
    Group sizes are capped so the LDLQ work buffers stay modest. Returns a list of groups; singleton groups take
    the plain per-tensor path.
    """
    if capture_H is None:
        return [[linear] for linear in linears]

    groups = []
    shared = {}
    for linear in linears:
        K = strategy[linear.key]
        if K == 16 or linear.qmap not in capture_H:
            groups.append([linear])
        else:
            shared.setdefault((linear.qmap, K, linear.in_features), []).append(linear)

    loners = {}
    for (qmap, K, k), ls in shared.items():
        if len(ls) == 1 or (
            scaled_hessian and len(ls) <= 4 and
            all(l.in_features == ls[0].in_features and l.out_features == ls[0].out_features for l in ls)
        ):
            loners.setdefault((ls[0].in_features, ls[0].out_features, K), []).extend(ls)
            continue
        # Shared-Hessian group: chunk by total column count
        cap = max(ls[0].out_features, min(max_cat_cols, int(3.5e8) // k))
        chunk, cols = [], 0
        for linear in ls:
            if chunk and cols + linear.out_features > cap:
                groups.append(chunk)
                chunk, cols = [], 0
            chunk.append(linear)
            cols += linear.out_features
        if chunk:
            groups.append(chunk)

    for (k, n, K), ls in loners.items():
        # Same-shape stacking group: chunk by batch size (keep even so gate/up pairs stay together)
        cap = max(1, min(max_stack, int(3.5e8) // (k * n), max(2, max_l_floats // (k * k))))
        if cap >= 2 and (cap % 2) == 1:
            cap -= 1
        for i in range(0, len(ls), cap):
            groups.append(ls[i : i + cap])

    return groups


def group_label(group):
    prefix = os.path.commonprefix([linear.key for linear in group])
    return f"{prefix}* ({len(group)} tensors)"


def _tile_split_devices(numel, devices, device_ratios):
    """Cap the device count for tile-splitting one tensor: shredding a small tensor
    across many GPUs leaves shards too thin for a meaningful global-scale search
    (observed as g_sc collapsing to the search floor and proxy_err blowing up). Require
    ~1M weights per participating device, preferring the fastest devices."""
    max_dev = max(1, min(len(devices), numel // (1 << 20)))
    if max_dev >= len(devices):
        return devices, device_ratios
    if device_ratios is not None:
        order = sorted(range(len(devices)), key = lambda i: -device_ratios[i])[:max_dev]
        order.sort()
        return [devices[i] for i in order], [device_ratios[i] for i in order]
    return devices[:max_dev], None


def _qmap_refcounts(linears, capture_H):
    """Count how many linears in this pass reference each entry of capture_H."""
    if capture_H is None:
        return {}
    counts = {}
    for l in linears:
        if l.qmap and l.qmap in capture_H:
            counts[l.qmap] = counts.get(l.qmap, 0) + 1
    return counts


def _release_qmaps(group, qmap_remaining, capture_H, lock = None):
    """Drop capture_H entries once their last consumer finishes quantizing.

    Each block-sparse down projection unpacks its packed upper triangle into a full
    square fp32 Hessian in finalize_capture_H; holding hundreds of dead unpacked
    Hessians until the end of the module doubles host memory across the layer.
    """
    if capture_H is None or not qmap_remaining:
        return
    def _drop():
        for l in group:
            qmap = l.qmap
            if qmap and qmap in qmap_remaining:
                qmap_remaining[qmap] -= 1
                if qmap_remaining[qmap] == 0:
                    del qmap_remaining[qmap]
                    capture_H.pop(qmap, None)
    if lock is not None:
        with lock:
            _drop()
    else:
        _drop()


def quantize_linears_single(args, linears, config, strategy, idx, devices, device_ratios, capture_H, state,
                            out_sens = None):
    out_sens = out_sens or {}
    out_hess = get_out_hessian_diags(args, linears)
    qmap_remaining = _qmap_refcounts(linears, capture_H)

    # Batched group quantization has no two-sided LDLQ: per-tensor path when precomputed Hessians are in play
    allow_grouping = state is not None and not args["image_dump"] and not args["verbose"] and not args.get("hessians_two_sided")
    max_stack, max_l_floats = _dynamic_stack_limits(devices)
    groups = group_quant_linears(
        linears, strategy, capture_H if allow_grouping else None,
        max_stack = max_stack,
        scaled_hessian = args.get("scaled_hessian", False),
        max_l_floats = max_l_floats,
    )

    for group in groups:
        if len(group) > 1:
            quant_args_list = [
                make_quant_args(
                    args,
                    idx,
                    strategy[l.key],
                    *_tile_split_devices(l.weights_numel(), devices, device_ratios),
                    out_sensitivity = out_sens.get(l.key),
                    out_hessian_diag = out_hess.get(l.key),
                    key = l.key,
                ) for l in group]
            with Timer() as t:
                proxy_errs = convert_exl3_group(
                    group,
                    [capture_H[l.qmap] for l in group],
                    quant_args_list,
                    progress_str = f" -- <step>: {group_label(group)}",
                )
                for linear in group:
                    assert isinstance(linear.inner, LinearEXL3)
                    if not exl3_quantize.NO_SWAP: linear.inner.swap_cpu()
            time_str = f"  [{t.interval / len(group):4.2f} s]"
            for linear, quant_args, proxy_err in zip(group, quant_args_list, proxy_errs):
                print_quantized_linear(config, linear, quant_args, proxy_err, time_str)
            _release_qmaps(group, qmap_remaining, capture_H)
            malloc_trim()
            continue

        linear = group[0]
        if strategy[linear.key] == 16:
            print(
                f" -- Unquantized: {linear.key:{config.stc.max_key_len() + 6}}"
                f"  bpw: {16:5.2f}",
                flush = True
            )
            _release_qmaps(group, qmap_remaining, capture_H)
        else:
            quant_args = make_quant_args(
                args,
                idx,
                strategy[linear.key],
                *_tile_split_devices(linear.weights_numel(), devices, device_ratios),
                out_sensitivity = out_sens.get(linear.key),
                out_hessian_diag = out_hess.get(linear.key),
                key = linear.key,
            )

            with Timer() as t:
                sr = os.path.join(args["work_dir"], f"images/{linear.key}.reg.jpg") \
                    if args["image_dump"] else None
                H_data_, quant_args["H_out"] = get_H_data(args, linear, capture_H, state)
                proxy_err = linear.convert_exl3(
                    H_data_,
                    quant_args = quant_args,
                    progress_str = f" -- <step>: {linear.key}",
                    verbose = args["verbose"],
                    save_reg = sr,
                )
                H_data_ = None
                assert isinstance(linear.inner, LinearEXL3)
                if not exl3_quantize.NO_SWAP: linear.inner.swap_cpu()
            print_quantized_linear(config, linear, quant_args, proxy_err, f"  [{t.interval:4.2f} s]")
            _release_qmaps(group, qmap_remaining, capture_H)
            malloc_trim()


def abort_workers():
    """
    Ctrl-C while daemon worker threads may be inside long kernel launches: end the process without waiting for them.
    A signal sent to one thread acts on the whole process (SIGTSTP suspends it). Dying by SIGINT, not exiting
    normally, lets a calling shell loop stop too. A second Ctrl-C or a closed stdout cannot interrupt the exit.
    """
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    with contextlib.suppress(OSError):
        print("Aborted.", flush = True)
    os.kill(os.getpid(), signal.SIGINT)
    os._exit(130)


def quantize_linears_parallel(args, linears, config, strategy, idx, devices, device_ratios, capture_H, state,
                              out_sens = None):
    assert not args["image_dump"], "Parallel mode is incompatible with --image_dump"
    out_sens = out_sens or {}
    out_hess = get_out_hessian_diags(args, linears)
    global curr_progress, max_progress

    allow_grouping = state is not None and not args["verbose"] and not args.get("hessians_two_sided")
    max_stack, max_l_floats = _dynamic_stack_limits(devices)
    groups = group_quant_linears(
        linears, strategy, capture_H if allow_grouping else None,
        max_stack = max_stack,
        scaled_hessian = args.get("scaled_hessian", False),
        max_l_floats = max_l_floats,
    )

    # Dynamic work-stealing queue (largest groups first): avoids tail idle gaps when group counts
    # don't divide evenly across GPUs or device speeds vary between gate/up and down groups
    work_groups = sorted(groups, key = lambda g: -sum(l.weights_numel() for l in g))
    work_idx = [0]
    work_lock = threading.Lock()
    qmap_remaining = _qmap_refcounts(linears, capture_H)

    with progress_lock:
        curr_progress = 0
        max_progress = len(linears)

    # Worker thread. An uncaught exception in a worker must abort the whole job: a thread that
    # dies mid-module would otherwise leave its linears unquantized while the job carries on,
    # compiling a broken model at the end with only a warning in the scrollback
    errors = []

    def work_thread(device_idx):
        try:
            work_thread_(device_idx)
        except BaseException as e:
            errors.append(e)

    def work_thread_(device_idx):
        global curr_progress

        with torch.inference_mode():
            t0 = time.time()
            work_numel = 0

            while True:
                if errors:
                    return
                with work_lock:
                    gi = work_idx[0]
                    if gi >= len(work_groups):
                        break
                    work_idx[0] = gi + 1
                    group = work_groups[gi]

                work_numel += sum(l.weights_numel() for l in group)
                if len(group) > 1:
                    quant_args_list = [
                        make_quant_args(
                            args, idx, strategy[l.key], [device_idx],
                            out_sensitivity = out_sens.get(l.key), out_hessian_diag = out_hess.get(l.key), key = l.key)
                        for l in group
                    ]
                    with work_lock:
                        g_qcounts = {}
                        for l in group:
                            if l.qmap:
                                g_qcounts[l.qmap] = g_qcounts.get(l.qmap, 0) + 1
                        for qm, cnt in g_qcounts.items():
                            if qmap_remaining.get(qm) == cnt and qm in capture_H:
                                capture_H[qm]["_release_after_group"] = True
                    proxy_errs = convert_exl3_group(
                        group,
                        [capture_H[l.qmap] for l in group],
                        quant_args_list,
                    )
                    for linear, quant_args_local, proxy_err in zip(group, quant_args_list, proxy_errs):
                        assert isinstance(linear.inner, LinearEXL3)
                        if not exl3_quantize.NO_SWAP: linear.inner.swap_cpu()
                        print_quantized_linear(config, linear, quant_args_local, proxy_err)
                        with progress_lock:
                            curr_progress += 1
                    _release_qmaps(group, qmap_remaining, capture_H, work_lock)
                    # The originals the group consumed are freed, but the host heap only hands them back
                    # from its top: return what can be returned now rather than at the end of the module
                    malloc_trim()
                    continue

                linear = group[0]
                quant_args_local = make_quant_args(
                    args, idx, strategy[linear.key], [device_idx],
                    out_sensitivity = out_sens.get(linear.key), out_hessian_diag = out_hess.get(linear.key),
                    key = linear.key)

                H_data_, quant_args_local["H_out"] = get_H_data(args, linear, capture_H, state)
                proxy_err = linear.convert_exl3(
                    H_data_,
                    quant_args = quant_args_local,
                    verbose = args["verbose"],
                    save_reg = False,
                    override_swap_device = device_idx
                )
                H_data_ = None
                assert isinstance(linear.inner, LinearEXL3)
                if not exl3_quantize.NO_SWAP: linear.inner.swap_cpu()

                print_quantized_linear(config, linear, quant_args_local, proxy_err)
                with progress_lock:
                    curr_progress += 1
                _release_qmaps(group, qmap_remaining, capture_H, work_lock)
                malloc_trim()

            if work_numel:
                torch.cuda.synchronize(torch.device(device_idx))
                auto_split.report("quant_thread", device_idx, work_numel, time.time() - t0)

    # Launch up to min(len(devices), len(work_groups)) workers
    threads = []
    for device_idx in devices[:len(work_groups)]:
        t = threading.Thread(target = work_thread, args = (device_idx,))
        t.daemon = True
        threads.append(t)
    try:
        for t in threads:
            t.start()
        with ProgressBar(" -- Quantizing (parallel)", max_progress, transient = True) as progress:
            while any(t.is_alive() for t in threads) and not errors:
                progress.update(curr_progress)
                time.sleep(0.1)
    except KeyboardInterrupt:
        abort_workers()

    if errors:
        # Abort immediately (the other workers' remaining groups are wasted work); the traceback
        # of the failing worker is what the user needs to see
        print(" !! Quantization worker failed, aborting job")
        raise errors[0]

    for t in threads:
        t.join(timeout = 0.1)


def check_bad_rows(bad_rows, num_rows, max_fraction = 0.10):
    """Abort the job when too much of the calibration set has been excluded as non-finite: past
    this point the remaining rows no longer represent the calibration distribution, and the
    breakage itself indicates something structurally wrong worth investigating (see the Hessian
    debug dumps in <work_dir>/debug/)."""
    if len(bad_rows) > max_fraction * num_rows:
        raise RuntimeError(
            f"{len(bad_rows)} of {num_rows} calibration rows have produced non-finite states "
            f"(> {max_fraction:.0%}), aborting job. Rows: {sorted(bad_rows)}"
        )


def calibration_row_shards(num_rows, devices, device_ratios):
    """
    Split calibration row indices into one contiguous shard per device, proportional to device_ratios if given.
    Row 0..num_ref_states-1 land in the first device's shard whenever it is non-empty, which keeps the reference
    states on the primary device.
    """
    w = device_ratios if device_ratios else [1] * len(devices)
    tot = sum(w)
    counts = [int(num_rows * r / tot) for r in w]   # ratios may be learned floats
    counts[0] += num_rows - sum(counts)
    shards, start = [], 0
    for c in counts:
        shards.append(range(start, start + c))
        start += c
    return shards


def load_parallel_calib_modules(replica_models, idx, devices, load_slice, source = None, need_bytes = 0):
    """
    Load replicas of module idx onto secondary devices for parallel calibration passes. A device without room
    for the module's weights (need_bytes, plus headroom for the pass) is left out, as is one whose load fails;
    the rows are then split over the devices that hold a replica. Returns (replica modules or None when no
    device took one, the devices holding the module with the primary first).
    """
    used = [devices[0]]
    if not replica_models:
        return None, used
    replicas = []
    for rm, dev in zip(replica_models, devices[1:]):
        rep = rm.modules[idx]
        d = torch.device(dev)
        if need_bytes and d.type == "cuda":
            free, _ = torch.cuda.mem_get_info(d)
            if free < need_bytes + (1 << 30):
                print(f" !! No calibration replica of module {idx} on {dev}: {need_bytes >> 20} MiB of weights, "
                      f"{free >> 20} MiB free")
                continue
        try:
            if source is None and rep.can_defer_load():
                rm.config.stc.begin_deferred_load()
                try:
                    rep.load(d, load_slice = load_slice)
                finally:
                    rm.config.stc.end_deferred_load()
            else:
                rep.load(d, load_slice = load_slice, **({"source": source} if source is not None else {}))
            replicas.append(rep)
            used.append(dev)
        except Exception as e:
            print(f" !! No calibration replica of module {idx} on {dev}: {str(e).splitlines()[0][:160]}")
            rm.config.stc.abort_deferred_load()
            rep.unload()
            free_mem()
    return (replicas or None), used


def _weight_bytes(module, tensors = None) -> int:
    """Bytes a replica of the module will hold: the quantized tensors it loads from, else the linears' storage"""
    if tensors:
        vals = tensors.values() if isinstance(tensors, dict) else tensors
        return sum(t.numel() * t.element_size() for t in vals if hasattr(t, "numel"))
    return sum(m.storage_size() for m in module if isinstance(m, Linear))


def run_row_workers(title, num_rows, workers, progress_count):
    """
    Run one worker thread per device with a shared progress bar, mirroring the interrupt handling of
    quantize_linears_parallel. Worker exceptions are collected and re-raised.
    """
    errors = []
    def guard(fn):
        def inner():
            try:
                with torch.inference_mode():
                    fn()
            except Exception as e:
                errors.append(e)
        return inner
    threads = [threading.Thread(target = guard(w), daemon = True) for w in workers]
    try:
        for t in threads:
            t.start()
        with ProgressBar(title, num_rows) as progress:
            while any(t.is_alive() for t in threads):
                progress.update(progress_count[0])
                time.sleep(0.05)
            progress.update(progress_count[0])
    except KeyboardInterrupt:
        abort_workers()
    for t in threads:
        t.join(timeout = 0.1)
    if errors:
        raise errors[0]


def capture_passes(module, devices, headroom_min = 2560 << 20, headroom_frac = 0.08, moe_affinity = False):
    """
    Split a module's Hessian capture into passes whose block-packed fp32 Hessians fit beside the loaded weights on
    every device: a block-sparse layer captures one Hessian per expert down projection, which for hundreds of wide
    experts is several times the weights (and twice that with moe_affinity, which keeps a weighted Hessian beside
    the plain one until combine_down runs at the end of the pass). Returns one qmap set per pass, or [None] for a
    single unrestricted pass. Measured after the module (and its replicas) are loaded; the headroom covers the
    activations of the forward pass and the allocator's rounding of the Hessians.
    """
    aff_down_qmaps = set()
    if moe_affinity:
        from ..modules import BlockSparseMLP
        for m in module:
            if isinstance(m, BlockSparseMLP):
                for d in m.downs:
                    if d.qmap:
                        aff_down_qmaps.add(d.qmap)
    sizes = {}
    for m in module:
        if isinstance(m, Linear) and m.qmap and m.qmap not in sizes:
            mult = 2 if m.qmap in aff_down_qmaps else 1
            sizes[m.qmap] = packed_numel(m.in_features) * 4 * mult
    total = sum(sizes.values())
    budget = None
    for dev in devices:
        d = torch.device(dev)
        if d.type != "cuda":
            continue
        free, capacity = torch.cuda.mem_get_info(d)
        b = free - max(headroom_min, int(capacity * headroom_frac))
        budget = b if budget is None else min(budget, b)
    if budget is None or total <= budget:
        return [None]
    budget = max(budget, max(sizes.values()))
    passes, current, current_bytes = [], set(), 0
    for qmap, nbytes in sizes.items():
        if current and current_bytes + nbytes > budget:
            passes.append(current)
            current, current_bytes = set(), 0
        current.add(qmap)
        current_bytes += nbytes
    if current:
        passes.append(current)
    if len(passes) > 1:
        # Rebalance across the same number of passes so earlier passes don't crowd the VRAM
        # ceiling while the final pass is lightly loaded (e.g. [230, 226, 63] -> [175, 172, 172])
        n_passes = len(passes)
        bal, cur, cur_b, rem_b = [], set(), 0, total
        for qmap, nbytes in sizes.items():
            rem_p = n_passes - len(bal)
            if cur and (cur_b + nbytes > budget or (rem_p > 1 and cur_b >= (cur_b + rem_b) / rem_p)):
                bal.append(cur)
                cur, cur_b = set(), 0
            cur.add(qmap)
            cur_b += nbytes
            rem_b -= nbytes
        if cur:
            bal.append(cur)
        if len(bal) == n_passes and all(sum(sizes[q] for q in p) <= budget for p in bal):
            passes = bal
    print(f" -- Capturing in {len(passes)} passes: {total / 2**30:.1f} GB of Hessians, {budget / 2**30:.1f} GB free")
    return passes


def capture_module_serial(
    model,
    module,
    state,
    original_input_ids,
    get_preserve,
    put_preserve,
    slicing,
    current_slice,
    title,
    bad_rows,
    capture_qmaps = None,
    ref_pass = True,
    aff_store = None,
):
    """Single-device Hessian capture over all calibration rows; see capture_module_parallel"""
    capture_H = {}
    capture_sens = {}
    ref_states = {}
    with ProgressBar(title, len(state)) as progress:
        for i in range(len(state)):
            progress.update(i)
            if i in bad_rows:
                continue
            params = {
                "attn_mode": "flash_attn_nc",
                "capture": capture_H,
                "capture_sens": capture_sens,
                "activate_all_experts": model.calibration_all_experts,
                # with every expert active the output is discarded (references are rerun with
                # normal routing below), so block-sparse layers may skip computing it
                "capture_only": model.calibration_all_experts,
                "input_ids": original_input_ids[i],
            }
            if capture_qmaps is not None:
                params["capture_qmaps"] = capture_qmaps
            if aff_store is not None:
                params["moe_affinity"] = aff_store
            if slicing:
                 params["q_mlp_slice"] = current_slice
            get_preserve(i, params)
            rs = module.prepare_for_device(state[i], params)
            rs = module.forward(rs, params)
            put_preserve(i, params)
            if ref_pass and i < num_ref_states:
                if model.calibration_all_experts:
                    # Do not activate all experts for reference state, for error measurement
                    params = {
                        "attn_mode": "flash_attn_nc",
                        "input_ids": original_input_ids[i],
                    }
                    if slicing:
                        params["q_mlp_slice"] = current_slice
                    get_preserve(i, params)
                    rs = module.prepare_for_device(state[i], params)
                    rs = module.forward(rs, params)
                    put_preserve(i, params)
                if torch.isfinite(rs).all().item():
                    ref_states[i] = rs.cpu()
                else:
                    bad_rows.add(i)
                    print(f" !! Non-finite reference state in calibration row {i}, excluding row")
            rs = None
    return capture_H, capture_sens, ref_states


def capture_module_parallel(
    model,
    modules,
    devices,
    device_ratios,
    state,
    original_input_ids,
    get_preserve,
    put_preserve,
    slicing,
    current_slice,
    title,
    bad_rows,
    capture_qmaps = None,
    ref_pass = True,
    aff_stores = None,
    moe_aff_eps = None,
    swap_to_cpu = False,
):
    """
    Run the Hessian-capture forward pass with calibration rows split across devices, each device forwarding its
    shard through its own replica of the module. Per-device capture dicts are merged by summing H (the proxy is
    a plain sum over token batches), counts and inf/nan counters onto the primary device. The output sensitivity
    accumulators of the gated MLPs merge the same way. capture_qmaps limits the pass to a subset of the module's
    Hessians (see capture_passes); the reference states are collected on the first pass only.
    """
    shards = calibration_row_shards(len(state), devices, device_ratios)
    captures = [{} for _ in modules]
    captures_sens = [{} for _ in modules]
    ref_map = {}
    lock = threading.Lock()
    progress_count = [0]

    def make_worker(t_idx):
        def worker():
            module = modules[t_idx]
            t0 = time.time()
            done_rows = 0
            for i in shards[t_idx]:
                if i in bad_rows:
                    with lock:
                        progress_count[0] += 1
                    continue
                params = {
                    "attn_mode": "flash_attn_nc",
                    "capture": captures[t_idx],
                    "capture_sens": captures_sens[t_idx],
                    "activate_all_experts": model.calibration_all_experts,
                    # with every expert active the output is discarded (references are rerun with
                    # normal routing below), so block-sparse layers may skip computing it
                    "capture_only": model.calibration_all_experts,
                    "input_ids": original_input_ids[i],
                }
                if capture_qmaps is not None:
                    params["capture_qmaps"] = capture_qmaps
                if aff_stores is not None:
                    params["moe_affinity"] = aff_stores[t_idx]
                if slicing:
                    params["q_mlp_slice"] = current_slice
                get_preserve(i, params)
                rs = module.prepare_for_device(state[i], params)
                rs = module.forward(rs, params)
                put_preserve(i, params)
                if ref_pass and i < num_ref_states:
                    if model.calibration_all_experts:
                        # Do not activate all experts for reference state, for error measurement
                        params = {
                            "attn_mode": "flash_attn_nc",
                            "input_ids": original_input_ids[i],
                        }
                        if slicing:
                            params["q_mlp_slice"] = current_slice
                        get_preserve(i, params)
                        rs = module.prepare_for_device(state[i], params)
                        rs = module.forward(rs, params)
                        put_preserve(i, params)
                    if torch.isfinite(rs).all().item():
                        with lock:
                            ref_map[i] = rs.cpu()
                    else:
                        with lock:
                            bad_rows.add(i)
                        print(f" !! Non-finite reference state in calibration row {i}, excluding row")
                rs = None
                done_rows += 1
                with lock:
                    progress_count[0] += 1
            torch.cuda.synchronize(torch.device(devices[t_idx]))
            auto_split.report("calib", devices[t_idx], done_rows, time.time() - t0)
        return worker

    run_row_workers(title, len(state), [make_worker(i) for i in range(len(modules))], progress_count)

    # Fold affinity-weighted down Hessians locally on each GPU before any cross-device transfers
    # (halves GPU->GPU and D2H traffic and releases H_aff buffers immediately)
    combined_counts = combine_affinity_down_parallel(captures, moe_aff_eps) if moe_aff_eps is not None else {}
    if combined_counts:
        print(f" -- Affinity-weighted down Hessians: {len(combined_counts)}")

    # Merge secondary capture dicts into the primary one
    device = torch.device(devices[0])
    n_devs = len(captures)
    all_qmaps = list(dict.fromkeys(q for cap in captures for q in cap))

    if swap_to_cpu and n_devs > 1 and all_qmaps:
        # Pipeline parallel D2H copies from all GPUs through tiny double-buffered pinned staging
        # buffers while overlapping CPU reduction of the previous tensor: avoids bouncing all
        # secondary GPUs through gpu0's PCIe link only to swap the sum back to CPU immediately.
        f32_qmaps = []
        other_qmaps = []
        max_numel = 0
        for q in all_qmaps:
            hds = [(g, captures[g][q]) for g in range(n_devs) if q in captures[g]]
            if all(hd["H"].is_cuda and hd["H"].dtype == torch.float32 for _, hd in hds):
                n_el = hds[0][1]["H"].numel()
                if all(hd["H"].numel() == n_el for _, hd in hds):
                    f32_qmaps.append((q, hds))
                    if n_el > max_numel:
                        max_numel = n_el
                    continue
            other_qmaps.append((q, hds))

        capture_H = {}
        if f32_qmaps and max_numel > 0:
            copy_streams = [torch.cuda.Stream(device = torch.device(d)) for d in devices]
            for g, cs in enumerate(copy_streams):
                cs.wait_stream(torch.cuda.current_stream(torch.device(devices[g])))
            pins = [[torch.empty(max_numel, dtype = torch.float32, pin_memory = True) for _ in range(2)] for _ in range(n_devs)]
            evs = [[torch.cuda.Event() for _ in range(2)] for _ in range(n_devs)]

            def _finish_item(item_q, item_hds, buf_slot):
                for g, _ in item_hds:
                    evs[g][buf_slot].synchronize()
                g0, hd0 = item_hds[0]
                shape = hd0["H"].shape
                n_el = hd0["H"].numel()
                if len(item_hds) == 1:
                    out_h = pins[g0][buf_slot][:n_el].view(shape).clone()
                else:
                    g1, _ = item_hds[1]
                    out_h = torch.add(pins[g0][buf_slot][:n_el], pins[g1][buf_slot][:n_el])
                    for g, _ in item_hds[2:]:
                        out_h.add_(pins[g][buf_slot][:n_el])
                    out_h = out_h.view(shape)
                merged = dict(hd0)
                merged.pop("_h_aff_group", None)
                merged["H"] = out_h
                merged["H_swap_device"] = device
                merged["device"] = device
                merged["inf_nan"] = hd0["inf_nan"].to(device)
                merged["count"] = hd0["count"]
                merged["num_total"] = hd0["num_total"]
                for _, hd in item_hds[1:]:
                    merged["count"] += hd["count"]
                    merged["num_total"] += hd["num_total"]
                    merged["inf_nan"] += hd["inf_nan"].to(device)
                if item_q in combined_counts:
                    merged["count"] = combined_counts[item_q]
                capture_H[item_q] = merged

            for idx_q, (q, hds) in enumerate(f32_qmaps):
                b = idx_q & 1
                n_el = hds[0][1]["H"].numel()
                for g, hd in hds:
                    src = hd["H"].contiguous().view(-1)
                    with torch.cuda.stream(copy_streams[g]):
                        pins[g][b][:n_el].copy_(src, non_blocking = True)
                        evs[g][b].record(copy_streams[g])
                if idx_q > 0:
                    prev_q, prev_hds = f32_qmaps[idx_q - 1]
                    _finish_item(prev_q, prev_hds, (idx_q - 1) & 1)
            prev_q, prev_hds = f32_qmaps[-1]
            _finish_item(prev_q, prev_hds, (len(f32_qmaps) - 1) & 1)
            del pins, evs, copy_streams

        for q, hds in other_qmaps:
            _, hd0 = hds[0]
            merged = dict(hd0)
            merged.pop("_h_aff_group", None)
            merged["H"] = hd0["H"].cpu() if not hd0["H"].is_meta else hd0["H"]
            if not hd0["H"].is_meta:
                merged["H_swap_device"] = device
            merged["device"] = device
            merged["inf_nan"] = hd0["inf_nan"].to(device)
            for _, hd in hds[1:]:
                if not hd["H"].is_meta:
                    merged["H"] += hd["H"].cpu()
                merged["count"] += hd["count"]
                merged["num_total"] += hd["num_total"]
                merged["inf_nan"] += hd["inf_nan"].to(device)
            if q in combined_counts:
                merged["count"] = combined_counts[q]
            capture_H[q] = merged

        for cap in captures:
            cap.clear()
    else:
        capture_H = captures[0]
        for cap in captures[1:]:
            for qmap, hd in cap.items():
                hd.pop("_h_aff_group", None)
                if qmap not in capture_H:
                    hd["H"] = hd["H"].to(device)
                    if "H_aff" in hd:
                        hd["H_aff"] = hd["H_aff"].to(device)
                        hd["aff_sum"] = hd["aff_sum"].to(device)
                    hd["inf_nan"] = hd["inf_nan"].to(device)
                    hd["device"] = device
                    capture_H[qmap] = hd
                else:
                    m = capture_H[qmap]
                    m["H"] += hd["H"].to(device)
                    if "H_aff" in hd:
                        if "H_aff" in m:
                            m["H_aff"] += hd["H_aff"].to(device)
                            m["aff_sum"] += hd["aff_sum"].to(device)
                        else:
                            m["H_aff"] = hd["H_aff"].to(device)
                            m["aff_sum"] = hd["aff_sum"].to(device)
                    m["count"] += hd["count"]
                    m["num_total"] += hd["num_total"]
                    m["inf_nan"] += hd["inf_nan"].to(device)
            cap.clear()
        for qmap, c_val in combined_counts.items():
            if qmap in capture_H:
                capture_H[qmap]["count"] = c_val

    capture_sens = captures_sens[0]
    for cap in captures_sens[1:]:
        merge_out_sensitivity(capture_sens, cap)
        cap.clear()

    # Keyed by row index: rows excluded as non-finite leave gaps, so a list would misalign
    return capture_H, capture_sens, ref_map


def merge_capture(capture_H: dict, earlier: dict):
    """Add the Hessians an earlier pass over the same module captured (a model that runs a range of layers more
    than once, see Model.conversion_schedule) into this pass's capture dict; the proxy is a plain sum over
    token batches, so passes merge exactly as device shards do"""
    for qmap, hd in earlier.items():
        m = capture_H.get(qmap)
        if m is None:
            capture_H[qmap] = hd
            continue
        m["H"] += hd["H"].to(m["H"].device)
        if "H_aff" in hd:
            if "H_aff" in m:
                m["H_aff"] += hd["H_aff"].to(m["H_aff"].device)
                m["aff_sum"] += hd["aff_sum"].to(m["aff_sum"].device)
            else:
                m["H_aff"], m["aff_sum"] = hd["H_aff"], hd["aff_sum"]
        m["count"] += hd["count"]
        m["num_total"] += hd["num_total"]
        m["inf_nan"] += hd["inf_nan"].to(m["inf_nan"].device)
    earlier.clear()


def advance_state_parallel(
    model,
    modules,
    devices,
    device_ratios,
    state,
    original_input_ids,
    get_preserve,
    put_preserve,
    ref_states,
    have_linears,
    is_last_module,
    title,
    bad_rows,
):
    """
    Advance the calibration state through the (re-quantized) module with rows split across devices. Returns
    summed rfn/cos/sqnr over the reference rows and the number of rows measured. Rows in bad_rows are
    skipped; rows whose advanced state comes out non-finite are added to it.
    """
    # Dynamic row work queue: advance_state_parallel is often PCIe-bound on wide multi-stream
    # states, so pulling rows dynamically balances heterogeneous PCIe links without tail idle
    next_row = [0]
    num_rows = len(state)
    lock = threading.Lock()
    progress_count = [0]
    sums = [0.0, 0.0, 0.0, 0]

    def make_worker(t_idx):
        def worker():
            module = modules[t_idx]
            while True:
                with lock:
                    i = next_row[0]
                    if i >= num_rows:
                        break
                    next_row[0] = i + 1
                if i in bad_rows:
                    with lock:
                        progress_count[0] += 1
                    continue
                params = {
                    "attn_mode": "flash_attn_nc",
                    "input_ids": original_input_ids[i],
                }
                row_bad = False
                if i < num_ref_states or not is_last_module:
                    cpu_state = state[i]
                    x_dev = module.prepare_for_device(cpu_state, params)
                    get_preserve(i, params)
                    rs = module.forward(x_dev, params)
                    finite_t = torch.isfinite(rs).all()
                    state[i] = store_state(rs, cpu_state)
                    if not finite_t.item():
                        row_bad = True
                        with lock:
                            bad_rows.add(i)
                        print(f" !! Non-finite hidden state in calibration row {i}, excluding row")
                    put_preserve(i, params)
                    rs = None
                    x_dev = None
                ref = ref_states.get(i) if i < num_ref_states else None
                if ref is not None and have_linears and not row_bad:
                    ref = ref.to(state[i].device)
                    rfn, cos, sq = get_state_error(state[i], ref)
                    ref_states[i] = None
                    with lock:
                        sums[0] += rfn
                        sums[1] += cos
                        sums[2] += sq
                        sums[3] += 1
                with lock:
                    progress_count[0] += 1
            torch.cuda.synchronize(torch.device(devices[t_idx]))
        return worker

    run_row_workers(title, len(state), [make_worker(i) for i in range(len(modules))], progress_count)
    return sums[0], sums[1], sums[2], sums[3]


def image_dump(args, linears):
    if args["image_dump"]:
        for linear in linears:
            filename = f"images/{linear.key}.jpg"
            print(f" -- Saving image: {filename}")
            w = linear.inner.get_weight_tensor()
            assert w.dim() == 2
            save_tensor_image(w, os.path.join(args["work_dir"], filename))


def host_rss_str():
    """Resident set size of this process, for the per-module feedback line (empty string where
    /proc is unavailable)."""
    try:
        with open("/proc/self/statm") as f:
            rss_pages = int(f.read().split()[1])
        return f"  rss: {rss_pages * os.sysconf('SC_PAGE_SIZE') / 1024**3:.2f} GB"
    except Exception:
        return ""


def feedback_module(state, module, config, final_bpw, error, cos_error, sqnr_, module_time):
    if state:
        print(
            f" -- Quantized: {module.key:{config.stc.max_key_len() + 8}}" +
            (f"  bpw: {final_bpw:5.2f}" if final_bpw else "  no_weights") +
            (f"  rfn: {error:.6f}" if module.num_slices == 1 else "        rfn: N/A     ") +
            f"  cos: {cos_error:.6f}"
            f"  sqnr: {sqnr_:.6f}"
            f"  [{module_time:.2f} s]" +
            host_rss_str(),
            flush = True
        )
    else:
        print(
            f" -- Quantized: {module.key:{config.stc.max_key_len() + 8}}" +
            (f"  bpw: {final_bpw:5.2f}" if final_bpw else "  no_weights") +
            f"  [{module_time:.2f} s]" +
            host_rss_str(),
            flush = True
        )

timed_blocks = 0
eta_window = deque(maxlen = 8)

def feedback_eta(idx, model, module_time):
    global timed_blocks, eta_window
    if idx >= model.first_block_idx:
        timed_blocks += 1
        eta_window.append(module_time)
        remaining_blocks = max(0, len(model.modules) - idx - 1)
        if timed_blocks < 3:
            print(
                " -- Estimated remaining time: warming up "
                f"({timed_blocks}/3 timed blocks)"
            )
        else:
            avg_block_time = sum(eta_window) / len(eta_window)
            est_remaining = avg_block_time * remaining_blocks
            print(
                f" -- Estimated remaining time: {human_time(est_remaining)} "
                f"(avg over last {len(eta_window)} blocks)"
            )


def clear_temp_files(args):
    clear_files = args.get("clear_files")
    if clear_files:
        for p in clear_files:
            p.unlink()
        del args["clear_files"]


@torch.inference_mode()
def main(args, job_state):
    global max_progress, curr_progress, timed_blocks

    torch.set_printoptions(precision = 5, sci_mode = False, linewidth = 200)

    torch.set_grad_enabled(False)

    devices = [int(d) for d in args["devices"].split(",")]
    device = torch.device(devices[0])

    # Unified memory: the host-memory parking below would copy within one pool
    no_swap = bool(args.get("no_swap")) or all(is_integrated_device(d) for d in devices)
    exl3_quantize.NO_SWAP = no_swap
    if no_swap:
        print(" -- Swapping to system memory disabled (" + ("--no_swap" if args.get("no_swap") else "integrated GPU") + ")")
    if args.get("device_ratios"):
        device_ratios = [int(d) for d in args["device_ratios"].split(",")]
        assert len(devices) == len(device_ratios), "--devices and --device_ratios must be same length"
    else:
        device_ratios = None

    # Without explicit --device_ratios, split workloads start even and adapt: each split
    # workload reports per-device busy times, and subsequent modules divide work in proportion
    # to the measured speeds (see AutoSplit). Workload kinds are tracked separately since
    # per-unit costs differ between quantization and calibration forwards
    def eff_ratios(kind, devs = None):
        devs = devices if devs is None else devs
        if device_ratios is not None:
            return [device_ratios[devices.index(d)] for d in devs] if devs is not devices else device_ratios
        if len(devs) == 1:
            return None
        return auto_split.ratios(kind, devs)

    last_auto_split = [None]
    def report_auto_split():
        if device_ratios is not None or len(devices) == 1:
            return
        parts = []
        for kind, label in (("quant_thread", "quant"), ("quant_tiles", "tiles"), ("calib", "calib")):
            if not auto_split.has_measured(kind, devices):
                continue
            r = auto_split.ratios(kind, devices)
            if r:
                tot = sum(r)
                parts.append(label + " " + ":".join(f"{100 * x / tot:.0f}" for x in r))
        if parts:
            line = ", ".join(parts)
            if line != last_auto_split[0]:
                last_auto_split[0] = line
                print(f" -- Auto device split: {line}")

    last_checkpoint_time = time.time()

    # Get model
    config, model, mtp_model, vision_model, tokenizer, use_reference_state = get_base_model(args)
    if args.get("hessians"):
        # Precomputed Hessians with an input-side factor replace the online capture: no calibration state, no forward
        # passes. An export with output-side factors only adds two-sided LDLQ to the normal calibrated conversion
        probe = next((f for f in sorted(os.listdir(args["hessians"])) if f.endswith(".safetensors") and "layers." in f), None)
        assert probe, f"No per-tensor Hessian files in {args['hessians']}"
        with safe_open(os.path.join(args["hessians"], probe), framework = "pt", device = "cpu") as f:
            ext_hin = "hin" in f.keys()
            ext_hout = "hout" in f.keys()
        args["hessians_two_sided"] = ext_hout and not args.get("hessians_one_sided")
        print(
            f" -- Using precomputed Hessians: {args['hessians']}" +
            ("" if ext_hin else " (output side only, input side captured online)") +
            ("" if args["hessians_two_sided"] else ", one-sided LDLQ")
        )
        if ext_hin:
            use_reference_state = False

    # Get quantization strategy for model @bitrate. Decided before any calibration work so a recipe that
    # doesn't cover the model fails up front
    print(" -- Deciding quantization strategy")
    hq = args["hq"]
    if args.get("recipe_strategy"):
        print(f"    Applying recipe: {args.get('recipe')}")
        strategy, final_bpw = create_q_strategy_from_recipe(
            model, mtp_model, config, args["recipe_strategy"], args["head_bits"], args["mtp_bits"],
            vision_model = vision_model, vision_bpw = args.get("vision_bits", 16),
            hq = hq, half_steps = args["codebook"] == "mul1",
        )
    else:
        strategy, final_bpw = create_q_strategy(
            model, mtp_model, config, args["bits"], args["head_bits"], args["mtp_bits"], hq,
            vision_model = vision_model, vision_bpw = args.get("vision_bits", 16),
            half_steps = args["codebook"] == "mul1",   # 1.5 / 2.5 / 3.5 bpw exist for the mul1 codebook only
        )
    args["final_bits"] = round(final_bpw, 2)
    print(" -- Quantization strategy, summary:")
    print(print_strategy(strategy))
    print(f" -- Final bitrate (excluding head): {final_bpw:4.2f}" + (f" (--hq {hq} enabled)" if hq > 1 else " (--hq enabled)" if hq else ""))

    # Models with a hashed n-gram embedding table get it quantized (or copied from --ngram_file)
    # into the output directory up front, so the calibration forward pass runs on the quantized
    # table; resumable and skipped when already complete
    from .ngram import prepare_ngram_table_for_conversion
    prepare_ngram_table_for_conversion(args, config, model)

    # Check caps
    can_resume_quant = model.caps.get("can_resume_quant", use_reference_state)
    if not can_resume_quant:
        print(" !! Warning, resuming an interrupted quant is not possible for this architecture.")
        print(" !! Checkpoints will not be saved because they are redundant.")
        assert job_state["next_module_idx"] == 0, \
            "Current implementation of this architecture does not support resuming an interrupted quant job."

    # Get initial state or resume state
    if use_reference_state:
        state, original_input_ids = prepare_state(args, job_state, config, model, tokenizer)
        if original_input_ids is None:
            original_input_ids = (
                state.copy()
                if job_state["next_module_idx"] == 0 else
                [{} for _ in range(len(state))]
            )
        quant_preserves = load_preserves(args, job_state, len(state))
        # Rows whose hidden state (or unquantized reference) has gone non-finite are excluded
        # from all further capture, state advancement and error measurement. Persisted through
        # checkpoints; the job aborts if more than 10% of all rows break
        bad_rows = set(job_state.get("bad_rows") or [])
        if bad_rows:
            print(f" -- Resuming with {len(bad_rows)} excluded calibration rows")
    else:
        print(" -- Performing uncalibrated quantization")
        state = None
        bad_rows = set()

    # Every pass over a module starts from what the last pass over the previous step's module preserved. A step
    # is one entry of the conversion schedule below; the layer instance of the step rides along here, since
    # every calibration forward fetches its preserve first
    def get_preserve(si, params_):
        preserve = quant_preserves[si].get(step - 1, {})
        params_.update(preserve)
        params_["quant_preserve"] = dict(preserve)
        if instance:
            params_["layer_instance"] = instance

    def put_preserve(si, params_):
        quant_preserves[si] = {step - 1: quant_preserves[si].get(step - 1, {}), step: params_["quant_preserve"]}

    # With multiple devices, run the capture and state-advance forward passes with calibration rows split
    # across replicas of the current module, one per device. Calibration rows are independent and the H proxy
    # is a plain sum over token batches, so shards merge exactly.
    parallel_calib = (
        state is not None and
        len(devices) > 1
    )
    replica_models = [Model.from_config(config) for _ in devices[1:]] if parallel_calib else []

    # Conversion schedule: one (module index, layer instance, mode) per step, normally every module once in
    # "full" mode (capture, quantize, advance on the quantized weights). A model that runs a range of layers
    # several times (Model.conversion_schedule) visits those modules once per pass: the earlier visits are
    # "capture" steps, which accumulate the Hessians and advance the state on the unquantized weights, and the
    # last visit quantizes against the Hessians of all passes
    global state_dtype, state_slot
    state_dtype = model.caps.get("calibration_state_dtype")
    state_slot = model.caps.get("calibration_state_slot")
    schedule = model.conversion_schedule()
    pending_H = load_pending_captures(args, job_state)
    has_repeated_layers = any(mode == "capture" for _, _, mode in schedule)

    # Affinity-weighted expert Hessians: per-layer store filled by the capture forward (see moe_affinity.py).
    # Enabled by default (0.05) for MoE models calibrated with all experts active and no repeated layers;
    # silently skipped otherwise (dense or repeated-layer models), or disabled with --moe_affinity_eps 0.
    moe_aff_eps = args.get("moe_affinity_eps") or None
    if moe_aff_eps is not None and state is not None and model.calibration_all_experts and not has_repeated_layers:
        cal_tokens = sum(t.shape[-1] for t in original_input_ids if torch.is_tensor(t))
        print(f" -- Affinity-weighted expert Hessians: eps {moe_aff_eps}, "
              f"{cal_tokens:,} calibration tokens per layer")
    else:
        moe_aff_eps = None

    # Iterate over modules
    for step, (idx, instance, mode) in enumerate(schedule):
        module = model.modules[idx]
        capture_step = mode == "capture"

        clear_temp_buffers()
        free_mem()

        start_module_time = time.time()
        if idx == model.first_block_idx:
            timed_blocks = 0

        # If resuming, skip along to checkpoint index
        if step < job_state["next_module_idx"]:
            continue

        if args["max_module"] is not None and idx > args["max_module"]:
            print(" !! --max_module reached, stopping job")
            sys.exit()

        # Collect output tensors
        q_tensors = {}
        capture_H = None
        capture_sens = None
        ref_states = {}

        # Slice module if necessary
        slicing = module.num_slices > 1
        for current_slice in range(module.num_slices):

            # Load current module
            slice_str = f" (slice {current_slice + 1}/{module.num_slices})" if slicing else ""
            pass_note = f" (pass {instance + 1})" if instance or capture_step else ""
            print(f" -- Loading unquantized module: {module.key}" + slice_str + pass_note)
            # Deferred mode batches every tensor of the module into coalesced, multithreaded
            # engine reads; big sparse layers otherwise pay one synchronous round trip per
            # expert tensor, which is latency-bound on slow/network storage. can_defer_load()
            # excludes modules whose load derives copies from unfilled tensors (e.g. sliced
            # Linears, whose LinearFP16 copies each slice out of its source at construction)
            defer = module.can_defer_load()
            if defer:
                module.config.stc.begin_deferred_load()
            try:
                module.load(
                    torch.device("cpu") if module.caps.get("prefer_cpu") else device,
                    load_slice = current_slice if slicing else None,
                    keep_source_weights = True
                )
            finally:
                if defer:
                    module.config.stc.end_deferred_load()
            for m in module:
                if m.used_alt_key and not slicing:
                    print(f"     - Cloned {m.key} from {m.alt_key}")
            module.config.stc.close()

            aff_store = None

            # Skip modules without quant targets
            qmaps = module.get_qmaps()
            if len(qmaps) > 0:

                # Capture calibration input states during forward pass. For block-sparse models, all expert layers
                # are activated to ensure all down projections capture at least some calibration data. When the
                # state is advanced later, only selected experts will be used.
                if state is not None:
                    capture_replicas, calib_devices = None, [module.device]
                    if parallel_calib and not module.caps.get("prefer_cpu"):
                        capture_replicas, calib_devices = load_parallel_calib_modules(
                            replica_models, idx, devices, current_slice if slicing else None,
                            need_bytes = _weight_bytes(module))
                    # Hessians that will not fit beside the weights are captured in passes, each
                    # swapped to system RAM before the next (see capture_passes)
                    free_mem()
                    passes = capture_passes(
                        module,
                        calib_devices if capture_replicas is not None else [module.device],
                        moe_affinity = moe_aff_eps is not None,
                    )
                    capture_H = {}
                    capture_sens = {}
                    ref_states = {}
                    # Affinity-weighted expert Hessians: one store per calibration device, merged after the capture
                    # (see moe_affinity.py)
                    aff_stores = None
                    if moe_aff_eps is not None:
                        aff_stores = [
                            make_affinity_store(moe_aff_eps)
                            for _ in range(len(calib_devices))
                        ]
                    for pass_idx, pass_qmaps in enumerate(passes):
                        pass_str = f" (pass {pass_idx + 1}/{len(passes)})" if len(passes) > 1 else ""
                        title = f" -- Capturing: {module.key}" + slice_str + pass_str
                        if capture_replicas is not None:
                            pass_H, pass_sens, pass_ref = capture_module_parallel(
                                model,
                                [module] + capture_replicas,
                                calib_devices,
                                eff_ratios("calib", calib_devices),
                                state,
                                original_input_ids,
                                get_preserve,
                                put_preserve,
                                slicing,
                                current_slice,
                                title,
                                bad_rows,
                                pass_qmaps,
                                pass_idx == 0,
                                aff_stores,
                                moe_aff_eps = moe_aff_eps if aff_stores else None,
                                swap_to_cpu = not no_swap,
                            )
                        else:
                            pass_H, pass_sens, pass_ref = capture_module_serial(
                                model,
                                module,
                                state,
                                original_input_ids,
                                get_preserve,
                                put_preserve,
                                slicing,
                                current_slice,
                                title,
                                bad_rows,
                                pass_qmaps,
                                pass_idx == 0,
                                aff_stores[0] if aff_stores else None,
                            )
                        if aff_stores:
                            n_aff = combine_affinity_down(pass_H, moe_aff_eps)
                            if n_aff:
                                print(f" -- Affinity-weighted down Hessians: {n_aff}")
                        # Swap captured H to system RAM (parallel capture with swap_to_cpu already did)
                        for k, v in pass_H.items():
                            if "H_swap_device" not in v:
                                v["H_swap_device"] = v["H"].device
                            if not no_swap and v["H"].is_cuda:
                                v["H"] = v["H"].cpu()
                        capture_H.update(pass_H)
                        merge_out_sensitivity(capture_sens, pass_sens)
                        ref_states.update(pass_ref)
                        pass_H = pass_sens = pass_ref = None
                        if len(passes) > 1:
                            free_mem()
                    if capture_replicas is not None:
                        for rep in capture_replicas:
                            rep.unload()
                        free_mem()
                    if aff_stores:
                        aff_store = merge_affinity_stores(aff_stores)
                        aff_stores = None
                    if idx in pending_H:
                        earlier_H, earlier_sens = pending_H.pop(idx)
                        merge_capture(capture_H, earlier_H)
                        merge_out_sensitivity(capture_sens, earlier_sens)
                    print(f" -- Captured: {module.key}" + slice_str + pass_note, flush = True)

                    # More feedback
                    if len(capture_H):
                        hfb_keys = [re.sub(r'\d+', '*', k) for k in capture_H.keys()]
                        hfb_keys = sorted(list(set(hfb_keys)))
                        print(" -- Hessians: " + ", ".join(hfb_keys))
                    else:
                        print(" !! Hessians: None")

                    # Check for infs or NaNs in H
                    for k, v in capture_H.items():
                        infs, nans = v["inf_nan"][0].item(), v["inf_nan"][1].item()
                        if infs or nans:
                            numel = v["num_total"]
                            print(f" !! Warning: {k} state has {infs:,} inf values and {nans:,} NaN values (out of {numel:,})")

            if capture_step:
                # Keep the Hessians for the pass that quantizes; the module stays loaded, unquantized, for
                # the state advance below
                assert state is not None and not slicing, "repeated layers need a calibrated, unsliced conversion"
                pending_H[idx] = (capture_H, capture_sens)
                capture_H = capture_sens = None
                ref_states = {}
                linears = []
                continue

            # Get submodules to quantize
            linears = [m for m in module if isinstance(m, Linear) and m.qmap and m.device is not None]
            for linear in linears:
                assert linear.key in strategy, \
                    f" ## Logic error, no quantization strategy for module {linear.key}"
            assert all(isinstance(linear.inner, LinearFP16) for linear in linears)

            # Write images
            image_dump(args, linears)

            # Move original tensors to system RAM (load to GPU one by one when quantizing)
            for linear in linears:
                if not exl3_quantize.NO_SWAP: linear.inner.swap_cpu()

            # Output sensitivity of the gate and up projections (auto output scales)
            out_sens = finalize_out_sensitivity(capture_sens) if capture_sens else None
            capture_sens = None

            # Quantize: one linear per device in parallel when the layer has enough
            # tensors to occupy every device, else tile-split each tensor across devices
            # (single large tensors, e.g. lm_head)
            def quantize_list(linears_, capture_H_):
                unquant = [l for l in linears_ if strategy[l.key] == 16]
                quant = [l for l in linears_ if strategy[l.key] != 16]
                quant_qmaps = {l.qmap for l in quant if l.qmap}
                for linear in unquant:
                    print(
                        f" -- Unquantized: {linear.key:{config.stc.max_key_len() + 6}}"
                        f"  bpw: {16:5.2f}",
                        flush = True
                    )
                    if capture_H_ is not None and linear.qmap and linear.qmap not in quant_qmaps:
                        capture_H_.pop(linear.qmap, None)
                if not quant:
                    return
                if (
                    len(quant) >= len(devices) and
                    all(strategy[l.key] <= 8 for l in quant)
                ):
                    quantize_linears_parallel(
                        args, quant, config, strategy, idx, devices, eff_ratios("quant_thread"), capture_H_, state, out_sens)
                else:
                    quantize_linears_single(
                        args, quant, config, strategy, idx, devices, eff_ratios("quant_tiles"), capture_H_, state, out_sens)

            # Gate/up projections of experts with affinity-weighted Hessians: per expert, batched across GPUs
            if aff_store is not None and aff_store["layers"]:
                linears = quantize_affinity_gate_up(module, linears, capture_H, aff_store, quantize_list, device, devices = devices)
                aff_store = None
            if linears:
                quantize_list(linears, capture_H)

            # Collect converted module tensors
            for m in module:
                if m is module and isinstance(m, Embedding) and m.allow_table and args["embed_bits"] < 16:
                    tensors, rfn = quantize_embedding(m.key, m.embedding.weight.data, args["embed_bits"], device)
                    print(f" -- Quantized: {m.key}  bpw: {args['embed_bits']}  rfn: {rfn:.6f}")
                    q_tensors.update(tensors)
                else:
                    q_tensors.update(m.get_tensors())

            # Unload module
            if not module.caps.get("retain_during_quant"):
                module.unload()
            capture_H = None
            config.stc.close()

        if capture_step:
            # Nothing quantized on this visit: the state advances through the loaded, unquantized module
            final_bpw = None
            free_mem()
            advance_replicas, calib_devices = None, [module.device]
            if parallel_calib and not module.caps.get("prefer_cpu"):
                advance_replicas, calib_devices = load_parallel_calib_modules(
                    replica_models, idx, devices, None, need_bytes = _weight_bytes(module))
            config.stc.close()
        else:
            # Save layer tensors to working directory
            clear_temp_files(args)
            save_tensor(q_tensors, f"qtensors/{module.key}.safetensors", args)

            # Output final bpw for layer
            num_bytes = dsize(q_tensors)
            num_bits = num_bytes * 8
            final_bpw = num_bits / module.weights_numel() if module.weights_numel() else None

            # Reload module from memory. The quantizer's per-device workspaces are done with: release them so the
            # state-advance replicas find the room (they are rebuilt when the next module quantizes)
            clear_temp_buffers()
            free_mem()
            config.stc.set_new_tensors(q_tensors)
            module.load(
                torch.device("cpu") if module.caps.get("prefer_cpu") else device,
                source = q_tensors,
                keep_source_weights = True
            )
            advance_replicas, calib_devices = None, [module.device]
            if state is not None and parallel_calib and not module.caps.get("prefer_cpu"):
                advance_replicas, calib_devices = load_parallel_calib_modules(
                    replica_models, idx, devices, None, source = q_tensors, need_bytes = _weight_bytes(module, q_tensors))
            config.stc.set_new_tensors(None)
            del q_tensors

        # Advance state
        error = 0
        cos_error = 0
        sqnr_ = 0
        if state is not None:
            if advance_replicas is not None:
                error, cos_error, sqnr_, num_measured = advance_state_parallel(
                    model,
                    [module] + advance_replicas,
                    calib_devices,
                    eff_ratios("calib", calib_devices),
                    state,
                    original_input_ids,
                    get_preserve,
                    put_preserve,
                    ref_states,
                    len(linears) > 0,
                    idx >= len(model.modules) - 1,
                    f" -- Forward pass: {module.key}" + pass_note,
                    bad_rows,
                )
                for rep in advance_replicas:
                    rep.unload()
                free_mem()
                n = max(num_measured, 1)
                error /= n
                cos_error /= n
                sqnr_ /= n
                check_bad_rows(bad_rows, len(state))
            else:
                num_measured = 0
                with ProgressBar(f" -- Forward pass: {module.key}" + pass_note, len(state)) as progress:
                    for i in range(len(state)):
                        progress.update(i)
                        if i in bad_rows:
                            continue
                        params = {
                            "attn_mode": "flash_attn_nc",
                            "input_ids": original_input_ids[i],
                        }
                        if i < num_ref_states or idx < len(model.modules) - 1:
                            cpu_state = state[i]
                            x_dev = module.prepare_for_device(cpu_state, params)
                            get_preserve(i, params)
                            rs = module.forward(x_dev, params)
                            finite_t = torch.isfinite(rs).all()
                            state[i] = store_state(rs, cpu_state)
                            if not finite_t.item():
                                bad_rows.add(i)
                                print(f" !! Non-finite hidden state in calibration row {i}, excluding row")
                            put_preserve(i, params)
                            rs = None
                            x_dev = None
                        ref = ref_states.get(i) if i < num_ref_states else None
                        if ref is not None and len(linears) and i not in bad_rows:
                            ref = ref.to(state[i].device)
                            rfn, cos, sq = get_state_error(state[i], ref)
                            error += rfn
                            cos_error += cos
                            sqnr_ += sq
                            num_measured += 1
                            ref_states[i] = None
                n = max(num_measured, 1)
                error /= n
                cos_error /= n
                sqnr_ /= n
                check_bad_rows(bad_rows, len(state))

        # Feedback after module. Trim first so the reported RSS reflects what the job actually
        # retains, not what the allocator happens to be holding
        malloc_trim()
        module_time = time.time() - start_module_time
        if capture_step:
            print(f" -- Advanced:  {module.key:{config.stc.max_key_len() + 8}}{pass_note}, Hessians kept"
                  f"  [{module_time:.2f} s]" + host_rss_str(), flush = True)
        else:
            feedback_module(state, module, config, final_bpw, error, cos_error, sqnr_, module_time)
        report_auto_split()
        feedback_eta(idx, model, module_time)

        # Unload current module
        if not module.caps.get("retain_during_quant"):
            module.unload()

        # Checkpoint (next_module_idx counts schedule steps)
        job_state["next_module_idx"] = step + 1
        if can_resume_quant and \
            time.time() > last_checkpoint_time + args["checkpoint_interval"] and \
            (args.get("last_checkpoint_index", -1) < 0 or idx <= args["last_checkpoint_index"]):
            print(" -- Saving checkpoint")
            ckpt_dir = os.path.join(args["work_dir"], "ckpt")
            ckpt_dir_old = os.path.join(args["work_dir"], "ckpt_old")
            ckpt_dir_new = os.path.join(args["work_dir"], "ckpt_new")
            if os.path.exists(ckpt_dir_old):
                shutil.rmtree(ckpt_dir_old)
            if os.path.exists(ckpt_dir_new):
                shutil.rmtree(ckpt_dir_new)
            os.makedirs(ckpt_dir_new)
            job_state["bad_rows"] = sorted(bad_rows)
            save_tensor(state, "ckpt_new/state.safetensors", args)
            save_tensor(original_input_ids, "ckpt_new/original_input_ids.safetensors", args)
            save_preserves(quant_preserves, step, "ckpt_new/preserve.pt", args)
            save_pending_captures(pending_H, "ckpt_new/pending_h.pt", args)
            # Written last so recover_checkpoint() can treat job.json as the completion marker
            save_dict("ckpt_new/job.json", job_state, args)
            os.rename(ckpt_dir, ckpt_dir_old)
            os.rename(ckpt_dir_new, ckpt_dir)
            if os.path.exists(ckpt_dir_old):
                shutil.rmtree(ckpt_dir_old)
            last_checkpoint_time = time.time()

    # Quantize additional modules (uncalibrated side models: MTP head, vision tower)
    def quantize_side_model(side_model, title):
        print(f" -- Quantizing {title} tensors")

        for idx, module in enumerate(side_model.modules):
            assert module.num_slices <= 1
            clear_temp_buffers()   # see main loop
            free_mem()
            start_module_time = time.time()

            q_tensors = {}
            print(f" -- Loading unquantized module: {module.key}")
            defer = module.can_defer_load()
            if defer:
                module.config.stc.begin_deferred_load()
            try:
                module.load(torch.device("cpu") if module.caps.get("prefer_cpu") else device,
                            keep_source_weights = True)
            finally:
                if defer:
                    module.config.stc.end_deferred_load()
            for m in module:
                if m.used_alt_key:
                    print(f"     - Cloned {m.key} from {m.alt_key}")
            module.config.stc.close()

            linears = [m for m in module if isinstance(m, Linear) and m.qmap and m.device is not None]
            for linear in linears:
                assert linear.key in strategy, \
                    f" ## Logic error, no quantization strategy for module {linear.key}"
            assert all(isinstance(linear.inner, LinearFP16) for linear in linears)

            # Write images
            image_dump(args, linears)

            # Move original tensors to system RAM (load to GPU one by one when quantizing)
            for linear in linears:
                if not exl3_quantize.NO_SWAP: linear.inner.swap_cpu()

            # Quantize (same dispatch as the main loop)
            if (
                len(linears) >= len(devices) and
                all(strategy[l.key] <= 8 for l in linears)
            ):
                quantize_linears_parallel(args, linears, config, strategy, idx, devices, eff_ratios("quant_thread"), None, None)
            else:
                quantize_linears_single(args, linears, config, strategy, idx, devices, eff_ratios("quant_tiles"), None, None)

            # Collect converted module tensors
            for m in module:
                q_tensors.update(m.get_tensors())

            # Unload module
            module.unload()
            config.stc.close()

            # Save layer tensors to working directory
            clear_temp_files(args)
            save_tensor(q_tensors, f"qtensors/{module.key}.safetensors", args)

            # Output final bpw for layer
            num_bytes = dsize(q_tensors)
            num_bits = num_bytes * 8
            final_bpw = num_bits / module.weights_numel() if module.weights_numel() else None

            # Feedback after module
            malloc_trim()
            module_time = time.time() - start_module_time
            feedback_module(state, module, config, final_bpw, 0, 0, 0, module_time)

            # Unload current module
            module.unload()
            del q_tensors

    if mtp_model:
        quantize_side_model(mtp_model, "MTP")
    if vision_model:
        quantize_side_model(vision_model, "vision model")

    # Clean any stale rotation temp dirs before compiling; keep ckpt/ intact so -r can still resume
    # if compile_model is interrupted or fails
    for ckpt_name in ("ckpt_new", "ckpt_old"):
        ckpt_path = os.path.join(args["work_dir"], ckpt_name)
        if os.path.exists(ckpt_path):
            shutil.rmtree(ckpt_path)

    # Compile model
    compile_model(args, model, config, tokenizer, mtp_model, vision_model)

    # All done
    print(" -- All done")


if __name__ == "__main__":
    _args = parser.parse_args()
    _in_args, _job_state, _ok, _err = prepare(_args)
    if not _ok:
        print(f" !! Error: {_err}")
    else:
        main(_in_args, _job_state)
