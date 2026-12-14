import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import math
import torch

from exllamav3.conversion.ngram import (
    ngram_sources_from_dir,
    quantize_ngram_tables,
    NgramTableReader,
    words_per_row,
)

"""
Standalone quantizer for hashed n-gram embedding tables (Qwen3.8-Flash-Next, Qwen4, Hy4, etc.).

Quantizes every row of the model's n-gram embedding table(s) as a tail-biting trellis ring (mul1
codebook, per-row fp16 scale, per-hash-head bias vector) into a single ngram_embedding.safetensors
file that the model's embedding module(s) can either preload or stream rows from at runtime.
Storage is row_dim*K + 16 bits per row. Matches the n-gram conversion step in convert.py, and the
resulting file can be passed to convert.py via --ngram_file.

Example:
    python util/convert_ngram.py \
        -i /path/to/model \
        -o /path/to/ngram_embedding_k3.safetensors \
        -ngb 3 \
        -d 0,1,2
"""

def main():
    parser = argparse.ArgumentParser(description = "Quantize n-gram embedding table(s) to trellis format")
    parser.add_argument("-i", "--in_dir", type = str, required = True, help = "Input HF model directory")
    parser.add_argument("-o", "--out_file", type = str, required = True, help = "Output .safetensors file")
    parser.add_argument("-ngb", "--ngram_bits", type = int, required = True, help = "Bits per weight (K), 1..8")
    parser.add_argument("-d", "--devices", type = str, default = "0", help = "CUDA devices, e.g. 0,1,2 (default: 0)")
    parser.add_argument("-cs", "--codebook_scale", type = float, default = None,
                        help = "Fixed codebook scale multiplier (default: per-row heuristic, "
                               "cs = clamp(gamma / (absmax/rms)))")
    parser.add_argument("--cs_search", type = int, default = 1,
                        help = "Encodes per row: sweep cs in 0.06 steps around the heuristic/fixed value "
                               "and keep the lowest-error encode per row (default: 1, no search)")
    parser.add_argument("--chunk_rows", type = int, default = 131072, help = "Rows per work chunk")
    parser.add_argument("--bias_sample_rows", type = int, default = 131072,
                        help = "Sampled rows per hash head for the bias vectors")
    parser.add_argument("--limit_rows", type = int, default = None,
                        help = "Quantize only the first N rows per table (for testing)")
    parser.add_argument("-r", "--resume", action = "store_true",
                        help = "Continue an interrupted run: reuse the partial output file's bias vectors "
                               "and restart from the last complete chunk (parameters must match)")
    parser.add_argument("--verify_rows", type = int, default = 16384,
                        help = "Random rows per table to re-read from the output file and verify (0 = skip)")
    args = parser.parse_args()

    if not 1 <= args.ngram_bits <= 8:
        parser.error("ngram_bits must be in range 1..8")
    devices = [int(d) for d in args.devices.split(",")]
    for d in devices:
        name = torch.cuda.get_device_name(d)
        print(f" -- cuda:{d}: {name}")

    out_dir = os.path.dirname(os.path.abspath(args.out_file))
    os.makedirs(out_dir, exist_ok = True)

    if args.cs_search < 1:
        parser.error("cs_search must be >= 1")

    sources = ngram_sources_from_dir(args.in_dir)
    stats = quantize_ngram_tables(
        sources = sources,
        out_path = args.out_file,
        K = args.ngram_bits,
        devices = devices,
        cs = args.codebook_scale,
        cs_search = args.cs_search,
        chunk_rows = args.chunk_rows,
        limit_rows = args.limit_rows,
        bias_sample_rows = args.bias_sample_rows,
        resume = args.resume,
    )
    row_dim = sources[0].row_dim
    bpw = (16 + row_dim * args.ngram_bits) / row_dim
    print(f" -- effective bpw: {bpw:.3f} ({words_per_row(args.ngram_bits, row_dim)} words/row, {row_dim}-D)")

    if args.verify_rows:
        print(f" -- verifying {args.verify_rows} random rows{' per table' if len(sources) > 1 else ''} against source")
        dev = f"cuda:{devices[0]}"
        torch.manual_seed(0)
        total_err_sq = 0.0
        total_src_sq = 0.0
        for source in sources:
            reader = NgramTableReader(args.out_file, prefix = source.prefix)
            try:
                idx = torch.randint(0, reader.num_rows, (args.verify_rows,)).unique().sort().values
                deq = reader.dequant(idx, dev, out_dtype = torch.float)
            finally:
                reader.close()
            src = torch.cat([source.read_rows(i, i + 1) for i in idx.tolist()]).to(dev)
            if source.row_filter is not None:
                src = source.row_filter(src)
            src = src.float()
            err_sq = (deq - src).square().sum().item()
            src_sq = src.square().sum().item()
            total_err_sq += err_sq
            total_src_sq += src_sq
            if len(sources) > 1:
                t_rfn = math.sqrt(err_sq / src_sq) if src_sq > 0 else 0.0
                print(f"      {source.prefix}: read-back rfn {t_rfn:.5f}")
        rfn = math.sqrt(total_err_sq / total_src_sq) if total_src_sq > 0 else 0.0
        print(f" -- read-back rfn: {rfn:.5f} (in-line measurement was {stats['rfn']:.5f})")


if __name__ == "__main__":
    main()
