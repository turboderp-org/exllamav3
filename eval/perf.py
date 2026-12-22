import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from exllamav3.util.progress import ProgressBar
from exllamav3.util.misc import Timer, cuda_sync_active
from exllamav3.util.file import disk_lru_cache
from exllamav3 import model_init
from exllamav3.model.prefill_pipeline import PrefillPipeline
import torch
import argparse

# ANSI codes
ESC = "\u001b"
col_default = "\u001b[0m"
col_yellow = "\u001b[33;1m"
col_blue = "\u001b[34;1m"
col_green = "\u001b[32;1m"
col_red = "\u001b[31;1m"
col_gray = "\u001b[37;1m"

torch.set_printoptions(precision = 5, sci_mode = False, linewidth = 200)

@disk_lru_cache("_load_wikitext2_raw")
def _load_wikitext2_raw() -> str:
    """
    Get raw wikitext2 test split exactly as used by perplexity.c (datasets version differs slightly on whitespace)
    """

    import tempfile, zipfile, pathlib, urllib.request

    _WIKITEXT2_URL = "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"

    cache_dir = pathlib.Path(tempfile.gettempdir()) / "llama_cpp_ppl_wikitext2"
    cache_dir.mkdir(parents = True, exist_ok = True)

    raw_path = cache_dir / "wikitext-2-raw" / "wiki.test.raw"
    if not raw_path.exists():

        zip_path = cache_dir / "wikitext-2-raw-v1.zip"
        if not zip_path.exists():
            print(f"Downloading WikiText-2 raw to {zip_path} ...")
            urllib.request.urlretrieve(_WIKITEXT2_URL, str(zip_path))

        with zipfile.ZipFile(str(zip_path), "r") as zf:
            zf.extractall(str(cache_dir))

        zip_path.unlink(missing_ok = True)
        if not raw_path.exists():
            raise FileNotFoundError(f"Failed to extract to {raw_path}.")

    with open(raw_path, "r", encoding = "utf-8") as f:
        return f.read()


# Measurement token stream: raw tokenized wikitext2 (same cached text as ppl.py) rather than
# a synthetic pattern, so data-dependent work sees realistic activations (MoE expert routing
# especially)
_workload_ids = None

def load_workload_ids(tokenizer, needed):
    global _workload_ids
    ids = tokenizer.encode(_load_wikitext2_raw())
    if ids.shape[-1] < needed:
        ids = ids.repeat(1, -(-needed // ids.shape[-1]))
    _workload_ids = ids


def workload_ids(pos, length):
    a = pos % max(_workload_ids.shape[-1] - length, 1)
    return _workload_ids[:, a : a + length]


# -batched: rows of a batch read the token stream this far apart, so no two rows decode the same text
BATCH_SIZES = [1, 2, 3, 4, 8, 16, 32]
ROW_STRIDE = 1024

def row_ids(pos, length, bsz = 1):
    return torch.cat([workload_ids(pos + b * ROW_STRIDE, length) for b in range(bsz)], dim = 0)


def prev_ids(model, pos, start, bsz = 1):
    # Models that hash each token with the ids before it (caps "prev_ids") take those from the caller
    n = model.caps.get("prev_ids", 0)
    if not n:
        return None
    out = torch.full((bsz, n), -1, dtype = torch.long)
    m = min(n, start)
    if m:
        out[:, n - m:] = row_ids(pos - m, m, bsz)
    return out


def shared_context_table(args, length, bsz):
    # Block table for bsz rows that share the pages of one context, the way the generator
    # deduplicates a common prefix. Each row decodes into a page of its own past max_length
    shared = torch.arange(length // 256, dtype = torch.int32).repeat(bsz, 1)
    own = args.max_length // 256 + torch.arange(bsz, dtype = torch.int32).unsqueeze(1)
    table = torch.cat([shared, own], dim = 1)
    table._static_dev_cache = True
    return table


def get_lengths(max_length):
    length = 256
    lengths = [length]
    while length < max_length:
        length = min(length * 2, max_length)
        lengths.append(length)
    return lengths


def measure_prefill(args, model, cache, warmup = False):
    chunk_size = args.chunk_size
    lengths = get_lengths(chunk_size if warmup else args.max_length)
    if args.short_prefill:
        lengths = list(range(lengths[0])) + lengths

    ids_offset = 0 if warmup else args.max_length
    is_recurrent = model.caps.get("recurrent_states", False)
    progress = 0
    results = {}
    max_progress = sum(lengths)
    with (ProgressBar("Warmup" if warmup else "Prefill", max_progress) as pb):
        for index, length in enumerate(lengths):
            cuda_sync_active()
            with Timer() as t:
                start, end = 0, length
                pre_time = 0
                # A small chunk can reach the reuse threshold on the first measurement.
                if index > 0 and length >= chunk_size * 2:
                    half = length // 2
                    # The final length may be capped before the next doubling.
                    start = half if half in results else lengths[index - 1]
                    pre_time = start / results[start]
                chunks = [(i, min(i + chunk_size, end)) for i in range(start, end, chunk_size)]
                recurrent = [cache.get_test_state(start)] if is_recurrent else None
                for start, end in chunks:
                    params = {
                        "attn_mode": "flash_attn",
                        "cache": cache,
                        "past_len": start,
                        "batch_shape": (1, max(length, 256)),
                        "recurrent_states": recurrent,
                        "prev_ids": prev_ids(model, start + ids_offset, start),
                    }
                    ids = workload_ids(start + ids_offset, end - start)
                    if model.pipeline is not None:
                        model.pipeline.prefill(ids, params, "perf")
                    else:
                        model.prefill(ids, params)
                if model.pipeline is not None:
                    model.pipeline.flush()
                    for _, error in model.pipeline.take_failures():
                        raise error
                cuda_sync_active()
                if is_recurrent:
                    recurrent[0].free()

            results[length] = length / (pre_time + t.interval)
            if not warmup:
                print(f"Length  {length: 6}: {col_green}{results[length]:10.2f}{col_default} tokens/s")
            progress += length
            pb.update(progress)

    return results


def measure_generate(args, model, cache, warmup = False):
    chunk_size = args.chunk_size
    lengths = [0] + get_lengths(chunk_size if warmup else args.max_length - 256)

    ids_offset = args.max_length * 2 if warmup else args.max_length * 3
    is_recurrent = model.caps.get("recurrent_states", False)
    progress = 0
    results = {}
    spread = {}
    # One column per variant: -sd sweeps the tokens per step, -batched the rows per step
    if args.batched:
        variants = BATCH_SIZES
        label, unit, sep, width = "B", "", "  ", 9
    else:
        variants = [1, 2, 4, 8, 16] if args.spec_dec else [1]
        label, unit, sep, width = "S", " it/s" if args.spec_dec else " tokens/s", ",   ", 10
    label_width = len(str(variants[-1]))
    max_progress = len(lengths)
    with (ProgressBar("Warmup" if warmup else "Generate", max_progress) as pb):
        for length in lengths:
            for variant in variants:
                seqlen, bsz = (1, variant) if args.batched else (variant, 1)
                steps = 100 // seqlen
                block_table = shared_context_table(args, length, bsz) if args.batched else None
                rates = []
                for rep in range(1 if warmup else args.decode_reps):
                    recurrent = [cache.get_test_state(length) for _ in range(bsz)] if is_recurrent else None
                    torch.cuda.synchronize()
                    with Timer() as t:
                        for i in range(steps):
                            params = {
                                "attn_mode": "flash_attn",
                                "cache": cache,
                                "recurrent_states": recurrent,
                                "prev_ids": prev_ids(model, ids_offset + length + i, length + i * seqlen, bsz),
                            }
                            if args.batched:
                                params["block_table"] = block_table
                                params["cache_seqlens"] = torch.tensor([length + i], dtype = torch.int32).repeat(bsz)
                            else:
                                params["past_len"] = length + i * seqlen
                                params["batch_shape"] = (1, max(length + 256, 256))
                            logits = model.forward(row_ids(ids_offset + length + i, seqlen, bsz), params)
                            sample = torch.argmax(logits)
                            sample = sample.cpu()  # force sync
                            del logits
                    if is_recurrent:
                        for state in recurrent:
                            state.free()
                    rates.append(steps * bsz / t.interval)
                results[variant, length] = sum(rates) / len(rates)
                spread[variant, length] = (min(rates), max(rates))

            if not warmup:
                print(
                    f"Context {length: 6}: " +
                    sep.join([
                        f"{label}={col_gray}{variant:<{label_width}} "
                        f"{col_green}{results[variant, length]:{width}.2f}{col_default}{unit}" +
                        (f" {col_gray}[{spread[variant, length][0]:.2f} - {spread[variant, length][1]:.2f}]{col_default}"
                         if args.decode_reps > 1 else "")
                        for variant in variants
                    ])
                )

            progress += 1
            pb.update(progress)

    return results


@torch.inference_mode()
def main(args):

    if args.max_length % 256 != 0:
        args.max_length = args.max_length // 256 * 256

    if args.max_length > args.cache_size:
        args.max_length = args.cache_size
        print(f" !! max_length cannot exceed cache size, limiting to {args.max_length}")

    if args.batched:
        # The rows share the pages of the context and each own one more page and one recurrent state
        rows = BATCH_SIZES[-1]
        cache_size = args.max_length + 256 * rows
        if args.cache_size < cache_size:
            print(f" -- Batched test: raising cache size from {args.cache_size} to {cache_size}")
            args.cache_size = cache_size
        args.autosplit_max_batch_size = max(args.autosplit_max_batch_size, rows)

    model, config, cache, tokenizer = model_init.init(args)
    load_workload_ids(tokenizer, args.max_length + 512)
    bpw_layer, bpw_head, vram_bits = model.get_storage_info()

    print(f" -- Bitrate: {bpw_layer:.2f} bpw / {bpw_head:.2f} bpw (head)")
    print(f" -- Chunk size: {args.chunk_size}")
    # A direct model.prefill runs serially: the generator is what normally sets up the pipeline
    plan = None if args.no_pipeline else PrefillPipeline.plan(model, cache)
    if plan is not None:
        model.pipeline = PrefillPipeline(model, *plan)
        print(f" -- Prefill pipeline: {' -> '.join(str(d) for d in model.pipeline.route)}")
    print()

    if not args.skip_prefill:
        # Test prefill
        if not args.skip_warmup:
            for _ in range(1):
                measure_prefill(args, model, cache, warmup = True)
        print(f"{col_yellow}Prefill:{col_default}")
        prefill_results = measure_prefill(args, model, cache)
        print()

    if not args.skip_gen:
        # Test generation
        if not args.skip_warmup:
            for _ in range(1):
                measure_generate(args, model, cache, warmup = True)
        print(f"{col_yellow}Generation{', tokens/s over all rows of the batch' if args.batched else ''}{col_default}")
        generate_results = measure_generate(args, model, cache)
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev = False)
    model_init.add_args(
        parser,
        default_cache_size = 32768,
        default_autosplit_max_batch_size = 1,
        default_chunk_size = 4096,
    )
    parser.add_argument("-max_length", "--max_length", type = int, help = "Max context length to measure (default: 32768)", default = 32768)
    parser.add_argument("-npp", "--no_pipeline", action = "store_true", help = "Prefill serially across a layer split")
    parser.add_argument("-spf", "--skip_prefill", action = "store_true", help = "Skip measuring prefill speed")
    parser.add_argument("-dr", "--decode_reps", type = int, default = 1, help = "Repeat each 100-token decode measurement this many times from the same context and report the mean (and min-max), default: 1")
    parser.add_argument("-sg", "--skip_gen", action = "store_true", help = "Skip measuring generaition speed")
    parser.add_argument("-swu", "--skip_warmup", action = "store_true", help = "Skip warmup passes")
    parser.add_argument("-short", "--short_prefill", action = "store_true", help = "Test short-prefill/batch throughput")
    gen_mode = parser.add_mutually_exclusive_group()
    gen_mode.add_argument("-sd", "--spec_dec", action = "store_true", help = "Test spec-decode seqlens 1, 2, 4, 8 and 16")
    gen_mode.add_argument("-batched", "--batched", action = "store_true", help = f"Test generation at batch sizes {', '.join(str(b) for b in BATCH_SIZES)}, with all rows sharing one context")
    _args = parser.parse_args()
    main(_args)
