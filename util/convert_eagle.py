import argparse, glob, json, os, re
import torch
from safetensors.torch import load_file, save_file

"""
Convert an EAGLE-1 draft head to a directory exllamav3 loads as EagleLlamaForCausalLM: config.json plus one
model.safetensors with HF Llama tensor names (fc, layers.N.self_attn.q_proj, ..., norm). Takes either an HF
checkpoint (config.json + pytorch_model.bin or .safetensors) or a Mistral-format one (params.json +
consolidated.safetensors, optionally FP8 with qscale_weight). fp16 and bf16 tensors keep their dtype, others become
bf16. The token embedding and LM head are dropped: the draft borrows the target's.
"""

MISTRAL_KEYS = [
    ("eagle_linear", "fc"),
    (".attention.wq", ".self_attn.q_proj"),
    (".attention.wk", ".self_attn.k_proj"),
    (".attention.wv", ".self_attn.v_proj"),
    (".attention.wo", ".self_attn.o_proj"),
    (".attention_norm", ".input_layernorm"),
    (".ffn_norm", ".post_attention_layernorm"),
    (".feed_forward.w1", ".mlp.gate_proj"),
    (".feed_forward.w2", ".mlp.down_proj"),
    (".feed_forward.w3", ".mlp.up_proj"),
]


def to_16bit(w):
    return w if w.dtype in (torch.float16, torch.bfloat16) else w.to(torch.bfloat16)


def load_tensors(in_dir):
    files = sorted(glob.glob(os.path.join(in_dir, "*.safetensors")))
    if files:
        return {k: v for f in files for k, v in load_file(f).items()}
    files = sorted(glob.glob(os.path.join(in_dir, "pytorch_model*.bin")))
    assert files, f"No .safetensors or pytorch_model*.bin files in {in_dir}"
    return {k: v for f in files for k, v in torch.load(f, map_location = "cpu", weights_only = True).items()}


def mistral_config(p):
    unsupported = [k for k in ("llama_4_scaling", "q_lora_rank", "kv_lora_rank", "moe") if p.get(k)]
    assert not unsupported, f"Not supported in params.json: {unsupported}"
    cfg = {
        "hidden_size": p["dim"],
        "num_hidden_layers": p["n_layers"],
        "head_dim": p.get("head_dim", p["dim"] // p["n_heads"]),
        "intermediate_size": p["hidden_dim"],
        "num_attention_heads": p["n_heads"],
        "num_key_value_heads": p.get("n_kv_heads", p["n_heads"]),
        "rms_norm_eps": p["norm_eps"],
        "rope_theta": p.get("rope_theta", 10000.0),
        "hidden_act": "silu",
    }
    if "vocab_size" in p:
        cfg["vocab_size"] = p["vocab_size"]
    if "max_position_embeddings" in p or "max_seq_len" in p:
        cfg["max_position_embeddings"] = p.get("max_position_embeddings", p.get("max_seq_len"))
    # Same remap as vLLM's Mistral config parser
    yarn = p.get("yarn")
    if yarn:
        unknown = set(yarn) - {"factor", "original_max_position_embeddings", "beta", "alpha", "apply_scale"}
        assert not unknown, f"Unknown yarn keys in params.json: {sorted(unknown)}"
        cfg["rope_scaling"] = {
            "rope_type": "yarn",
            "mscale_all_dim": 1,
            "factor": float(yarn["factor"]),
            "original_max_position_embeddings": int(yarn["original_max_position_embeddings"]),
            "beta_fast": float(yarn.get("beta", 32)),
            "beta_slow": float(yarn.get("alpha", 1)),
        }
        if not yarn.get("apply_scale", True):
            cfg["rope_scaling"]["attention_factor"] = 1.0
    return cfg


def convert_mistral(tensors, cfg):
    # Mistral-format wq/wk interleave the rotary halves; permute to HF (NEOX) order, as vLLM's loader does
    def permute(w, n_heads):
        return w.view(n_heads, w.shape[0] // n_heads // 2, 2, w.shape[1]).transpose(1, 2).reshape(w.shape)

    out = {}
    for k, w in tensors.items():
        if not k.endswith(".weight") or "fake_quantizer" in k:
            continue
        if k.startswith(("tok_embeddings.", "output.")):
            continue
        scale = tensors.get(k[:-len("weight")] + "qscale_weight")
        assert scale is not None or w.dtype in (torch.float16, torch.bfloat16, torch.float32), \
            f"{k}: {w.dtype} weight without a qscale_weight"
        if scale is not None:
            assert scale.numel() == 1, \
                f"{k}: only per-tensor FP8 scales are supported, got {tuple(scale.shape)}"
            w = w.float() * scale.float()
        if ".attention.wq." in k:
            w = permute(w, cfg["num_attention_heads"])
        elif ".attention.wk." in k:
            w = permute(w, cfg["num_key_value_heads"])
        for a, b in MISTRAL_KEYS:
            k = k.replace(a, b)
        out[k] = to_16bit(w)
    return out


def convert_hf(tensors):
    # EAGLE-1 (HF Llama) heads skip layer 0's input norm
    out = {}
    for k, w in tensors.items():
        k = re.sub(r"^model\.", "", k)
        if k.startswith(("embed_tokens.", "lm_head.", "layers.0.input_layernorm.")):
            continue
        out[k] = to_16bit(w)
    return out


def main(args):
    # Also rules out writing over in_dir
    assert not os.path.exists(args.out_dir) or not os.listdir(args.out_dir), \
        f"Output directory is not empty: {args.out_dir}"
    params_file = os.path.join(args.in_dir, "params.json")
    tensors = load_tensors(args.in_dir)
    if os.path.exists(params_file):
        with open(params_file, encoding = "utf8") as f:
            cfg = mistral_config(json.load(f))
        out = convert_mistral(tensors, cfg)
        cfg["eagle_first_input_norm"] = True
    else:
        with open(os.path.join(args.in_dir, "config.json"), encoding = "utf8") as f:
            cfg = json.load(f)
        cfg.pop("quantization_config", None)
        out = convert_hf(tensors)
        cfg["eagle_first_input_norm"] = False
    cfg["architectures"] = ["EagleLlamaForCausalLM"]
    cfg["torch_dtype"] = str(out["fc.weight"].dtype).removeprefix("torch.")
    out = {k: v.contiguous() for k, v in out.items()}

    os.makedirs(args.out_dir, exist_ok = True)
    save_file(out, os.path.join(args.out_dir, "model.safetensors"))
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding = "utf8") as f:
        json.dump(cfg, f, indent = 2)
    for k in sorted(out):
        print(f" -- {k:60} {tuple(out[k].shape)}")
    print(f" -- Wrote {len(out)} tensors to {args.out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = "Convert an EAGLE-1 draft head for exllamav3")
    parser.add_argument("-i", "--in_dir", type = str, required = True, help = "Input checkpoint directory")
    parser.add_argument("-o", "--out_dir", type = str, required = True, help = "Output directory")
    main(parser.parse_args())
