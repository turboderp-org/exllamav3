import os
import shutil
import json
from ..loader.safetensors import SafetensorsCollection
from ..version import __version__
from ..loader.safetensors_alt import save_file
from ..util.file import resolve_tokenizer_dir
from ..util.memory import free_mem
from ..modules import Module, Linear
from .quant_config import update_config, create_quantization_config_json

def tsize(t):
    return t.nelement() * t.element_size()

def dsize(d):
    size = 0
    for _, v in d.items(): size += tsize(v)
    return size

def compile_model(args, model, config, tokenizer, mtp_model = None, vision_model = None):

    in_dir = args["in_dir"]
    out_dir = args["out_dir"]
    if args.get("model_stc"):
        qtensors_stc = config.stc
    else:
        work_dir = args["work_dir"]
        qtensors_dir = os.path.join(work_dir, "qtensors")
        qtensors_stc = SafetensorsCollection(qtensors_dir, tensor_name_fixes = config.get_tensor_name_fixes())

    # Prepare output directory
    if not os.path.exists(out_dir):
        print(f" -- Creating directory {out_dir}")
        os.makedirs(out_dir)
    else:
        print(f" -- Writing into {out_dir}")
        if len(os.listdir(out_dir)) != 0:
            print(f" !! Warning, output directory is not empty")

    # Allocate shards
    max_shard_bytes = args["shard_size"] * 1024**2
    out_map = []
    out_map.append([])
    current_shard_size = 0
    modules = model.modules
    if mtp_model:
        modules = modules + mtp_model.modules
    if vision_model:
        modules = modules + vision_model.modules
    walked_modules = modules
    for module in modules:
        sizes = module.get_compile_sizes(qtensors_stc)
        if len(sizes) == 0:
            continue
        size = sum(sizes)
        if size > max_shard_bytes:
            print(f" !! Warning, unable to fit module {module.key} in single shard of {args['shard_size']} MB")
        if current_shard_size + size > max_shard_bytes and current_shard_size > 0:
            current_shard_size = 0
            out_map.append([])
        current_shard_size += size
        out_map[-1].append(module)

    # Additional tensors. Skip any that the walked modules already emit: a tensor under a walked
    # module's key prefix and present in the compiled qtensors is copied through by that module,
    # and .weight/.bias belonging to a walked Linear are superseded by its EXL3 tensors. Presence
    # in a qtensors file alone is NOT enough: modules collect output tensors by key prefix, so a
    # tensor saved outside its module's prefix (e.g. the DFlash fc norm) still relies on the
    # extras fallback
    covered_linears = set()
    module_prefixes = []
    for module in walked_modules:
        module_prefixes.append(module.key + ".")
        for m in module:
            if isinstance(m, Linear):
                covered_linears.add(m.key + ".weight")
                covered_linears.add(m.key + ".bias")

    def under_module_prefix(key):
        return any(key.startswith(p) for p in module_prefixes)

    extra_tensors = {}
    for _, cls in config.model_classes.items():
        extra_tensors.update(cls.get_additional_compiled_tensors(config))
    skipped = 0
    for key in list(extra_tensors.keys()):
        produced = (
            not args.get("model_stc")
            and under_module_prefix(key)
            and qtensors_stc.has_tensor(key)
        )
        if produced or key in covered_linears:
            del extra_tensors[key]
            skipped += 1
    if skipped:
        print(f" -- Skipping {skipped} source tensor(s) already covered by compiled modules")
    for key, data in extra_tensors.items():
        size = data["n_bytes"]
        if size > max_shard_bytes:
            print(f" !! Warning, unable to fit tensor {key} in single shard of {args['shard_size']} MB")
        if current_shard_size + size > max_shard_bytes and current_shard_size > 0:
            current_shard_size = 0
            out_map.append([])
        current_shard_size += size
        out_map[-1].append(key)

    # Write model tensors. A tensor can be emitted by two walked modules when one module's key prefix covers
    # another's tensors (e.g. an MTP head's input projection and final norm named as sublayers of its first
    # block), so tensors already written to an earlier shard are skipped and the total is taken from what was
    # actually written
    map_dict = {}
    total_size = 0
    num_files = len(out_map)
    for file_idx, modules in enumerate(out_map):
        filename = (
            "model.safetensors" if num_files == 1 else
            f"model-{file_idx+1:05}-of-{num_files:05}.safetensors"
        )
        print(f" -- Writing {filename}")
        file_dict = {}
        for m in modules:
            if isinstance(m, Module):
                tensors = m.get_compile_tensors(qtensors_stc)
                tensors = {k: v.contiguous() for k, v in tensors.items()}
                qtensors_stc.close()
            elif isinstance(m, str):
                tensor = config.stc.get_tensor(m, allow_bf16 = True)
                tensors = {m: tensor.contiguous()}
            file_dict.update({k: v for k, v in tensors.items() if k not in map_dict})
        for name in file_dict.keys():
            map_dict[name] = filename
        total_size += dsize(file_dict)
        save_file(file_dict, os.path.join(out_dir, filename))
        del file_dict
        free_mem()

    # Every tensor the quantizer produced must have reached the shards: a module whose compile
    # collection misses its own outputs (e.g. a submodule-owned tensor outside the parent's key
    # prefix) would otherwise ship a silently incomplete model
    if not args.get("model_stc"):
        dropped = sorted(k for k in qtensors_stc.tensor_file_map
                         if k != "__metadata__" and k not in map_dict)
        if dropped:
            print(f" !! {len(dropped)} quantized tensor(s) were not collected by any module:")
            for k in dropped[:10]:
                print(f"     - {k}")
            if len(dropped) > 10:
                print(f"     - (+ {len(dropped) - 10} more)")
            raise RuntimeError("Compile dropped quantized tensors, output model is incomplete (see above)")

    # Copy non-tensor files
    print(f" -- Copying non-tensor files from {in_dir}")
    filtered_files = []
    ignored_files = []
    for f in os.listdir(in_dir):
        if not os.path.isfile(os.path.join(in_dir, f)):
            continue
        if f.endswith(".safetensors"):
            continue
        if f == "config.json":
            continue
        if f == "model.safetensors.index.json":
            continue
        if any(f.endswith(x) for x in [".bin", ".ckpt", ".pth", ".pt"]):
            ignored_files.append(f)
            continue
        filtered_files.append(f)
    for f in filtered_files:
        print(f"     - {f}")
        source_file_path = os.path.join(in_dir, f)
        target_file_path = os.path.join(out_dir, f)
        shutil.copy(source_file_path, target_file_path)
    tok_dir = resolve_tokenizer_dir(in_dir)
    if tok_dir != in_dir:
        rel_dir = os.path.relpath(tok_dir, in_dir)
        print(f"     - {rel_dir}/")
        shutil.copytree(tok_dir, os.path.join(out_dir, rel_dir), dirs_exist_ok = True)
    if ignored_files:
        print(f" !! Warning, the following file(s) will not be included in output model:")
        for f in ignored_files[:10]:
            print(f"     - {f}")
        if len(ignored_files) > 10:
            print(f"     - (+ {len(ignored_files) - 10} more)")

    # Write new model.safetensors.index.json maybe
    if num_files > 1:
        print(f" -- Writing model.safetensors.index.json")
        safetensors_index = {
            "metadata": {
                "total_size": total_size,
            },
            "weight_map": map_dict
        }
        with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
            f.write(json.dumps(safetensors_index, indent = 4))

    # Update and write config.json
    print(f" -- Writing config.json")
    with open(os.path.join(in_dir, "config.json"), "r") as f:
        config_dict = json.load(f)

    qcfg = {
        "quant_method": "exl3",
        "version": __version__,
        "bits": args["final_bits"],
        "head_bits": args["head_bits"],
    }
    if "cal_rows" in args:
        qcfg.update({
            "calibration": {
                "rows": args["cal_rows"],
                "cols": args["cal_cols"],
            }
        })
    if "apply_out_scales" in args:
        qcfg.update({
            "out_scales": {True: "always", False: "never", None: "auto"}[args["apply_out_scales"]]
        })
    if "codebook" in args:
        qcfg.update({
            "codebook": args["codebook"]
        })

    if "quantization_config" in config_dict:
        orig_qcfg = config_dict["quantization_config"].copy()
        if orig_qcfg.get("quant_method") == "exl3":
            qcfg = orig_qcfg
            qcfg.update({
                "bits": args["final_bits"],
                "head_bits": args["head_bits"],
            })
            if "codebook" in args:
                qcfg.update({
                    "codebook": args["codebook"]
                })
        else:
            qcfg.update({
                "original_quantization_config": orig_qcfg
            })

    if vision_model and args.get("vision_bits", 16) != 16:
        qcfg["vision_bits"] = args["vision_bits"]

    if mtp_model:
        qcfg["mtp_bits"] = args["mtp_bits"]

    update_config(config_dict)
    config_dict["quantization_config"] = qcfg
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        f.write(json.dumps(config_dict, indent = 4))

    # Add extra metadata to quant_config
    print(f" -- Creating quantization_config.json")
    create_quantization_config_json(out_dir)

    print(f" -- Finished compiling model to {out_dir}")
