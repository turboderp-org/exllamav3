import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import argparse
import json

import torch
import yaml

"""
qbench: quantization comparison harness driven by a YAML project file.

    python eval/qbench.py project.yml

A project defines a test set, a tokenizer, a logit cache and a list of models. Exactly one model
belongs to the "reference" group; its logits are computed once and cached to disk, then every
other model is streamed through the same test data and compared against the cached logits, so
models never need to be resident at the same time and (for the exllamav3 engine) never need to
be fully resident at all. The reference is also rerun with BF16-rounding-scale noise injected
into the hidden state after every layer, giving the model's self-noise floor: the KLD any lossy
scheme would show even if it introduced no more error than a different-but-equivalent kernel
selection.

KLD is reported as mean/median/p90 over tokens plus buckets by reference confidence. The mean is
dominated by tokens where the reference itself is undecided (near-tie states amplify any
perturbation up to a model-dependent decorrelation floor); the median and the high-confidence
buckets isolate quantization damage from that floor. All results are cached per
(test data, tokenizer, reference, model), so adding one model to a project only runs one model.

Engines: "exllamav3" (module-streamed), "transformers" (full load with accelerate device_map),
"llamacpp" (llama-cpp-python, full logits). A model entry may carry an "options" dict passed to
the engine (e.g. device_map, trust_remote_code or time_step_limit for transformers, n_gpu_layers
for llamacpp; see the engine docstrings).

Relative paths in the project file resolve against the project file's directory.
"""

from qbench.data import (
    QCache,
    dataset_subtitle,
    get_test_groups,
    get_test_rows,
    resolve_project_paths,
    save_tensors,
    sha_key,
    source_stamp,
)
from qbench.engines import open_backend
from qbench.measure import (
    BF16_ROUNDING_EPS,
    METRICS_VERSION,
    DiffStats,
    print_stats,
    save_reference_row,
)
from qbench.plot import plot_kld_hist, plot_kld_hist_combined, plot_kld_spread, plot_scatter

torch.set_printoptions(precision = 5, sci_mode = False, linewidth = 200)


@torch.inference_mode()
def main(args):
    with open(args.project, "r", encoding = "utf8") as f:
        project = yaml.safe_load(f)
    resolve_project_paths(project, args.project)

    device = torch.device("cuda", args.device)
    cache = QCache(project["logit_cache"])

    ids, ranges, trace_vocab = get_test_rows(project, cache)
    groups = get_test_groups(project)
    lengths = [b for _, b in ranges]
    max_len = ids.shape[-1] + 64
    if project.get("test_trace"):
        data_key = sha_key({"v": 1, "test_trace": os.path.basename(project["test_trace"]),
                            "stamp": source_stamp(project["test_trace"]),
                            "shape": list(ids.shape)})
        vocab_size = trace_vocab
        assert vocab_size, "test_trace file is missing vocab_size"
    else:
        data_key = sha_key({"v": 1, "test_data": project["test_data"], "tokenizer": project["tokenizer"]})
        from exllamav3 import Config as Exl3Config, Tokenizer as Exl3Tokenizer
        vocab_size = Exl3Tokenizer.from_config(Exl3Config.from_directory(project["tokenizer"]["source"])).actual_vocab_size

    models = project["models"]
    refs = [m for m in models if m.get("group") == "reference"]
    assert len(refs) == 1, f"Project must define exactly one model in the 'reference' group (found {len(refs)})"
    ref = refs[0]

    def model_key(mspec, noise = False):
        # "streaming" is an execution strategy, not a model property; keep it out of the key so
        # toggling it preserves cached logits. Streamed and non-streamed passes are bitwise
        # identical at matching batch shapes; the streamed pass batches all rows, so vs the
        # per-row non-streamed pass the difference is batch-size kernel numerics - the same
        # class of variation as a driver update, well below any model's self-noise floor
        options = {k: v for k, v in mspec.get("options", {}).items() if k not in ("streaming", "verbose")}
        return sha_key({
            "v": 1,
            "engine": mspec["engine"],
            "source": mspec["source"],
            "options": options,
            "stamp": source_stamp(mspec["source"]),
            "noise": BF16_ROUNDING_EPS if noise else 0,
        })

    ref_key = model_key(ref)
    ref_store = cache.logits_dir(f"{data_key}_{ref_key}")
    ref_meta = os.path.join(ref_store, "meta.json")

    all_results = []

    # ------ Reference pass: cache logits + confidence, measure ppl
    ref_results_key = f"{data_key}_{ref_key}_self_m{METRICS_VERSION}"
    ref_results = cache.load_results(ref_results_key)
    if ref_results is None or not os.path.exists(ref_meta):
        os.makedirs(ref_store, exist_ok = True)
        backend = open_backend(ref, max_len, device)
        stats = DiffStats(ids, ranges, vocab_size, None)
        conf_rows = []
        def ref_callback(r, logits):
            stats(r, logits)
            save_reference_row(ref_store, r, logits, ranges[r], conf_rows)
        backend.run(ids, ref_callback, lengths = lengths)
        save_tensors(os.path.join(ref_store, "conf.safetensors"), {"conf": torch.cat(conf_rows).half()})
        with open(ref_meta, "w") as f:
            json.dump({"rows": ids.shape[0], "ranges": [list(r) for r in ranges]}, f)
        ref_results = stats.results()
        ref_results.update(backend.info)
        cache.save_results(ref_results_key, ref_results)
        backend.close()
    print_stats(ref["label"], ref_results)
    all_results.append({"label": ref["label"], "group": ref["group"], **ref_results})

    # ------ Noise floor: reference engine + bf16-rounding noise per layer, vs cached logits
    if project.get("noise_floor", True) and ref["engine"] != "llamacpp":
        floor_results_key = f"{data_key}_{ref_key}_{model_key(ref, noise = True)}_m{METRICS_VERSION}"
        floor_results = cache.load_results(floor_results_key)
        if floor_results is None:
            backend = open_backend(ref, max_len, device)
            stats = DiffStats(ids, ranges, vocab_size, ref_store, groups = groups)
            backend.run(ids, stats, noise_eps = BF16_ROUNDING_EPS, lengths = lengths)
            floor_results = stats.results()
            floor_results.update(backend.info)
            cache.save_results(floor_results_key, floor_results)
            cache.save_kl(floor_results_key, stats.kl_vector())
            backend.close()
        print_stats("Noise floor", floor_results)
        all_results.append({"label": "Noise floor", "group": "noise_floor", **floor_results})
        floor_kl = cache.load_kl(floor_results_key)
    else:
        floor_kl = None

    # ------ Quantized models
    model_kl_keys = []  # (label, group, results_key) in project order, for the histogram plot
    for mspec in models:
        if mspec is ref:
            continue
        results_key = f"{data_key}_{ref_key}_{model_key(mspec)}_m{METRICS_VERSION}"
        res = cache.load_results(results_key)
        if res is None:
            backend = open_backend(mspec, max_len, device)
            stats = DiffStats(ids, ranges, vocab_size, ref_store, groups = groups)
            backend.run(ids, stats, lengths = lengths)
            res = stats.results()
            res.update(backend.info)
            cache.save_results(results_key, res)
            cache.save_kl(results_key, stats.kl_vector())
            backend.close()
        print_stats(mspec["label"], res)
        all_results.append({"label": mspec["label"], "group": mspec["group"], **res})
        if "kld" in res:
            model_kl_keys.append((mspec["label"], mspec["group"], results_key))

    cache.trim(protect = {ref_store})

    # ------ Output
    output = project.get("output", {})

    # reference_quant: names the reference's own native quantization (e.g. "mxfp4" for
    # gpt-oss) so chart captions say "bf16/mxfp4 reference" instead of implying an
    # unquantized bf16 baseline
    ref_quant = project.get("reference_quant")
    ref_desc = f"bf16/{ref_quant}" if ref_quant else "bf16"
    if output.get("results"):
        with open(output["results"], "w") as f:
            json.dump(all_results, f, indent = 2)
        print(f" -- Saved results: {output['results']}")

    class PlotArgs:
        title = project.get("title", "qbench")
        subtitle = dataset_subtitle(project)
        vram = False
        max_x = 999999
        max_y = 999999
        dark = output.get("dark", True)
        kld = False
        plot_file = None
        y_log = False

    def plot_entries(with_kld, include_ref = True):
        entries = []
        for r in all_results:
            if r["group"] == "noise_floor":
                continue
            if not include_ref and r["group"] == "reference":
                continue
            if "ppl" not in r:  # invalid model (all logits non-finite)
                continue
            if with_kld and "kld" not in r:
                continue
            entries.append({
                "label": f"{r['group']} {r['label']}",
                "layer_bpw": r["bpw_layer"],
                "head_bpw": r["bpw_head"],
                "vram_gb": r["vram_gb"],
                "ppl": r["ppl"],
                **({"kld": r["kld"]} if "kld" in r else {}),
            })
        return entries

    # The reference is a dotted line on ppl charts, not a point: its bpw/vram sits far right of
    # the quants and would compress the interesting region. KLD charts get the noise floor's
    # mean the same way (the scatter's y is the mean KLD, so the mean floor is the comparable
    # line)
    ref_line = {"label": ref["label"], "value": all_results[0]["ppl"]} if "ppl" in all_results[0] else None
    floor_res = next((r for r in all_results if r["group"] == "noise_floor" and "kld" in r), None)
    floor_line = {"label": "noise floor, mean", "value": floor_res["kld"]} if floor_res else None

    def scatter(key, kld, vram):
        # Spec is either a filename or a dict: {file: ..., y_log: true}
        spec = output.get(key)
        plot_file, opts = (spec.get("file"), spec) if isinstance(spec, dict) else (spec, {})
        if not plot_file:
            return
        pa = PlotArgs()
        pa.kld = kld
        pa.vram = vram
        pa.plot_file = plot_file
        pa.y_log = bool(opts.get("y_log", False))
        plot_scatter(
            plot_entries(with_kld = kld, include_ref = kld),
            pa,
            ref_line = floor_line if kld else ref_line,
        )
        print(f" -- Saved plot: {plot_file}")

    scatter("plot_ppl", kld = False, vram = False)
    scatter("plot_kld", kld = True, vram = False)
    scatter("plot_ppl_vram", kld = False, vram = True)
    scatter("plot_kld_vram", kld = True, vram = True)

    for spread_key, spread_vram in (("plot_kld_spread", False), ("plot_kld_spread_vram", True)):
        if output.get(spread_key):
            plot_kld_spread(
                all_results,
                project.get("title", "qbench"),
                dataset_subtitle(project),
                output.get("dark", True),
                output[spread_key],
                caption = output.get("caption", True),
                vram = spread_vram,
                ref_desc = ref_desc,
            )
            print(f" -- Saved plot: {output[spread_key]}")

    # Histogram plot outputs accept a plain path or {file, ...options}
    def hist_spec(key):
        v = output.get(key)
        if isinstance(v, dict):
            return v.get("file"), v
        return v, {}

    hist_specs = {k: hist_spec(k) for k in ("plot_kld_hist", "plot_kld_hist_combined")}
    if any(path for path, _ in hist_specs.values()):
        if floor_kl is None:
            print(" -- histogram plots require the noise floor pass (noise_floor: true, non-llamacpp reference)")
        else:
            # A label reused across groups (e.g. two checkpoints both labeled "NVFP4") is
            # displayed by its group name instead, which is unique per entry in practice
            label_groups = {}
            for label, group, _ in model_kl_keys:
                label_groups.setdefault(label, set()).add(group)
            hist_entries = []
            for label, group, results_key in model_kl_keys:
                kl = cache.load_kl(results_key)
                if kl is None:
                    print(f" -- histogram plots: no per-token KLD cached for {label}, skipping")
                    continue
                display = group if len(label_groups[label]) > 1 else label
                hist_entries.append({"label": display, "group": group, "kl": kl, "floor_kl": floor_kl})

            path, _ = hist_specs["plot_kld_hist"]
            if path and hist_entries:
                plot_kld_hist(
                    hist_entries,
                    project.get("title", "qbench"),
                    dataset_subtitle(project),
                    output.get("dark", True),
                    path,
                    caption = output.get("caption", True),
                    ref_desc = ref_desc,
                )
                print(f" -- Saved plot: {path}")

            path, opts = hist_specs["plot_kld_hist_combined"]
            if path and hist_entries:
                entries = hist_entries
                if opts.get("labels"):
                    # Match on display label or group, so entries disambiguated by group can be
                    # selected by either name
                    want = [str(w) for w in opts["labels"]]
                    entries = [e for e in hist_entries if e["label"] in want or e["group"] in want]
                    for w in want:
                        if not any(w in (e["label"], e["group"]) for e in hist_entries):
                            print(f" -- plot_kld_hist_combined: no model labeled {w!r}, skipping it")
                if entries:
                    plot_kld_hist_combined(
                        entries,
                        project.get("title", "qbench"),
                        dataset_subtitle(project),
                        output.get("dark", True),
                        path,
                        caption = output.get("caption", True),
                        x_log = opts.get("x_log", True),
                        y_log = opts.get("y_log", False),
                        ref_desc = ref_desc,
                    )
                    print(f" -- Saved plot: {path}")

    if output.get("interactive"):
        print(" -- output.interactive is not implemented yet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev = False)
    parser.add_argument("project", type = str, help = "Project file (YAML)")
    parser.add_argument("-d", "--device", type = int, default = 0, help = "Primary CUDA device index")
    main(parser.parse_args())
