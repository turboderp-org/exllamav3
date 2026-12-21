import pytest
import torch

from exllamav3.modules import NGramEmbedding
from testlib.checkpoint import module_config

KEY = "layers.1.engram.embed"
ROWS = 128
HEAD_DIM = 256
SCALE_DIM = 8
NUM_HEADS = 24
HEAD_SIZES = [5] * 23 + [13]
MULTIPLIERS = [76632096046245, 4839876093313, 35959672319349, 73987337458391]
SEQ_LEN = 8


def _fixture_tensors():
    generator = torch.Generator().manual_seed(0)
    weight = (torch.randn((ROWS, HEAD_DIM), generator = generator) * 3).clamp(-448, 448)
    weight = weight.to(torch.float8_e4m3fn).contiguous()
    # every row carries all eight distinct E8M0 exponents, rotated to catch row/group mixups
    scale = (torch.arange(SCALE_DIM).unsqueeze(0) + torch.arange(ROWS).unsqueeze(1)) % 8 + 124
    scale = scale.to(torch.uint8).contiguous()
    return weight, scale


def _oracle(weight: torch.Tensor, scale: torch.Tensor, row_ids: torch.Tensor) -> torch.Tensor:
    rows = weight.index_select(0, row_ids).float().view(row_ids.numel(), SCALE_DIM, -1)
    factors = torch.exp2(scale.index_select(0, row_ids).float() - 127.0).unsqueeze(-1)
    return (rows * factors).view(row_ids.numel(), HEAD_DIM)


@pytest.mark.parametrize("stream", [True, False], ids = ["disk", "ram"])
def test_scaled_fp8_decode_matches_group_oracle(tmp_path, device, stream):
    weight, scale = _fixture_tensors()
    tensors = {
        f"{KEY}.weight": weight,
        f"{KEY}.scale": scale,
    }
    config = module_config(tensors, str(tmp_path))
    module = NGramEmbedding(
        config = config,
        key = KEY,
        ngram_size = 4,
        heads_per_ngram = 8,
        ple_embed_dim = NUM_HEADS * HEAD_DIM,
        eos_token_id = 2,
        stream_from_disk = stream,
        out_dtype = torch.float32,
        head_vocab_sizes = HEAD_SIZES,
        layer_multipliers = MULTIPLIERS,
        segment = False,
    )
    try:
        module.load(device)
        assert module.mode == ("fp16_disk" if stream else "fp16_ram")
        history = torch.tensor([
            [44, 39, 33, 60, 63, 79, 27, 3, 97, 83, 1],
            [66, 56, 99, 78, 76, 56, 68, 94, 33, 26, 19],
        ], dtype = torch.int64)
        ngram_ids = module.compute_ngram_ids(history, SEQ_LEN)
        flat = ngram_ids.reshape(-1)
        unique = torch.unique(flat)
        assert unique.numel() < flat.numel()
        assert not torch.equal(flat, flat.sort().values)
        assert (unique == 0).any()
        assert (unique == ROWS - 1).any()

        out = module.forward(history, {}, out_dtype = torch.float32).cpu()
        expected = _oracle(weight, scale, flat).view(2, SEQ_LEN, NUM_HEADS * HEAD_DIM)
        torch.testing.assert_close(out, expected, rtol = 1e-5, atol = 1e-6)
    finally:
        module.unload()
