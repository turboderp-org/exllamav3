from types import SimpleNamespace

import pytest
import torch
from torch import nn

from exllamav3.modules.embedding import Embedding
from exllamav3.tokenizer.mm_embedding import MMEmbedding

pytestmark = pytest.mark.nogpu


def _make_embedding(
    weight: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = torch.float,
    normalize: bool = False,
    multiplier: float = 1.0,
) -> Embedding:
    vocab_size, hidden_size = weight.shape
    emb = Embedding(
        config = None,
        key = "model.embed_tokens",
        vocab_size = vocab_size,
        hidden_size = hidden_size,
        out_dtype = out_dtype,
        normalize = normalize,
        multiplier = multiplier,
    )
    emb.device = torch.device("cpu")
    emb.embedding = nn.Embedding(vocab_size, hidden_size, _weight = weight.clone(), _freeze = True)
    return emb


def test_mixed_bf16_multiplier_matches_standard_path_bit_for_bit():
    torch.manual_seed(0)
    hidden_size = 160
    weight = (torch.randn((16, hidden_size)) * 0.5).to(torch.bfloat16)
    multiplier = float(torch.tensor(hidden_size ** 0.5, dtype = torch.bfloat16).float().item())

    emb = _make_embedding(weight, out_dtype = torch.float32, normalize = False, multiplier = multiplier)

    std_ids = torch.tensor([[1, 2, 3, 4]], dtype = torch.long)
    ref = emb.forward(std_ids, {})

    mm = MMEmbedding(
        embeddings = torch.full((2, hidden_size), 3.25, dtype = torch.bfloat16),
        token_string = torch.tensor([[-1, -1]], dtype = torch.long),
    )
    mixed_ids = torch.tensor([[1, mm.first_index, 2, mm.first_index + 1, 3, 4]], dtype = torch.long)
    out = emb.forward(mixed_ids, {"indexed_embeddings": [mm]})

    std_positions = [0, 2, 4, 5]
    mm_positions = [1, 3]
    assert torch.equal(out[0, std_positions], ref[0])
    expected_mm = mm.embeddings.to(torch.float32)
    assert torch.equal(out[0, mm_positions], expected_mm)


@pytest.mark.parametrize("weight_dtype,out_dtype", [
    (torch.float32, torch.float16),
    (torch.float16, torch.float16),
    (torch.float16, torch.float32),
])
def test_mixed_normalize_and_multiplier_matches_standard_path_bit_for_bit(weight_dtype, out_dtype):
    torch.manual_seed(1)
    hidden_size = 64
    weight = (torch.randn((16, hidden_size)) * 3.0).to(weight_dtype)

    emb = _make_embedding(
        weight,
        out_dtype = out_dtype,
        normalize = True,
        multiplier = 0.37,
    )

    std_ids = torch.tensor([[5, 6, 7, 8]], dtype = torch.long)
    ref = emb.forward(std_ids, {})

    mm = MMEmbedding(
        embeddings = torch.full((3, hidden_size), -1.5, dtype = torch.float16),
        token_string = torch.tensor([[-1, -1, -1]], dtype = torch.long),
    )
    mixed_ids = torch.tensor([[5, mm.first_index, 6, mm.first_index + 1, 7, mm.first_index + 2, 8]], dtype = torch.long)
    out = emb.forward(mixed_ids, {"indexed_embeddings": [mm]})

    std_positions = [0, 2, 4, 6]
    mm_positions = [1, 3, 5]
    assert torch.equal(out[0, std_positions], ref[0])
    assert torch.equal(out[0, mm_positions], mm.embeddings.to(out_dtype))


def test_mixed_deepstack_embeddings_validated_and_populated():
    torch.manual_seed(2)
    hidden_size = 16
    weight = torch.randn((8, hidden_size), dtype = torch.float16)
    emb = _make_embedding(weight, out_dtype = torch.float16)

    ds0 = torch.full((2, hidden_size), 2.0, dtype = torch.float16)
    ds1 = torch.full((2, hidden_size), 4.0, dtype = torch.float16)
    mm = MMEmbedding(
        embeddings = torch.full((2, hidden_size), 1.0, dtype = torch.float16),
        token_string = torch.tensor([[-1, -1]], dtype = torch.long),
        deepstack_embeddings = [ds0, ds1],
    )

    params = {"indexed_embeddings": [mm]}
    mixed_ids = torch.tensor([[0, mm.first_index, 1, mm.first_index + 1]], dtype = torch.long)
    out = emb.forward(mixed_ids, params)

    assert out.shape == (1, 4, hidden_size)
    assert "deepstack_emb" in params and len(params["deepstack_emb"]) == 2
    assert torch.equal(params["deepstack_emb"][0][0, [1, 3]], ds0)
    assert torch.equal(params["deepstack_emb"][1][0, [1, 3]], ds1)
    assert torch.equal(params["deepstack_emb"][0][0, [0, 2]], torch.zeros((2, hidden_size), dtype = torch.float16))

    # Mismatched deepstack layer counts across embeddings must fail validation
    mm_bad = SimpleNamespace(
        first_index = mm.last_index,
        mm_length = 2,
        embeddings = torch.zeros((2, hidden_size), dtype = torch.float16),
        deepstack_embeddings = [ds0],
    )
    with pytest.raises(AssertionError):
        emb.forward(
            torch.tensor([[0, mm.first_index, mm_bad.first_index]], dtype = torch.long),
            {"indexed_embeddings": [mm, mm_bad]},
        )


def test_mixed_batch_with_all_mm_row_and_text_row():
    torch.manual_seed(3)
    hidden_size = 32
    weight = torch.randn((8, hidden_size), dtype = torch.bfloat16)
    emb = _make_embedding(weight, out_dtype = torch.float32, normalize = True, multiplier = 2.5)

    mm = MMEmbedding(
        embeddings = torch.full((2, hidden_size), 1.25, dtype = torch.bfloat16),
        token_string = torch.tensor([[-1, -1]], dtype = torch.long),
    )
    batch_ids = torch.tensor([
        [mm.first_index, mm.first_index + 1],
        [1, mm.first_index],
    ], dtype = torch.long)
    out = emb.forward(batch_ids, {"indexed_embeddings": [mm]})
    ref_row1_tok0 = emb.forward(torch.tensor([[1]], dtype = torch.long), {})[0, 0]

    assert torch.equal(out[0], mm.embeddings.to(torch.float32))
    assert torch.equal(out[1, 0], ref_row1_tok0)
    assert torch.equal(out[1, 1], mm.embeddings[0].to(torch.float32))
