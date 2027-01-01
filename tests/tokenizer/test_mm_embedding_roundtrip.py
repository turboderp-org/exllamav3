import json
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer as HFTokenizer, decoders, models, pre_tokenizers

from exllamav3 import Tokenizer
from exllamav3.tokenizer.mm_embedding import MMEmbedding, recv_embeddings, send_embeddings

pytestmark = pytest.mark.nogpu


class _MemProducer:
    def __init__(self):
        self._store = {}

    def send(self, tensor, cache_id = None):
        key = (id(tensor), cache_id)
        self._store[key] = tensor.clone()
        return key


class _MemConsumer:
    def __init__(self, store):
        self._store = store

    def recv(self, key):
        return self._store[key].clone()


def _roundtrip(ies: list[MMEmbedding]) -> list[MMEmbedding]:
    producer = _MemProducer()
    consumer = _MemConsumer(producer._store)
    return recv_embeddings(consumer, send_embeddings(producer, ies))


@pytest.fixture
def tokenizer(tmp_path):
    backend = HFTokenizer(models.BPE(vocab = {"t": 0, "Ġ": 1, "Ċ": 2}, merges = []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space = False)
    backend.decoder = decoders.ByteLevel()
    backend.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "added_tokens_decoder": {
            "12": {"content": "<pad>", "special": True},
        },
    }))
    return Tokenizer(SimpleNamespace(
        directory = tmp_path, bos_token_id = None, eos_token_id = None, pad_token_id = 12,
        eos_token_id_list = [],
    ))


def test_send_recv_roundtrip_non_aligned_token_list_and_encode(tokenizer):
    emb = MMEmbedding(
        embeddings = torch.ones((3, 4), dtype = torch.float16),
        token_string = torch.tensor([[10, -1, -1, -1, 11]], dtype = torch.long),
        text_alias = "<IMG>",
    )

    [rebuilt] = _roundtrip([emb])
    assert rebuilt.token_list == emb.token_list
    assert rebuilt.token_list_at(0) == emb.token_list_at(0)

    orig_ids = tokenizer.encode("t <IMG> t", embeddings = [emb])
    rebuilt_ids = tokenizer.encode("t <IMG> t", embeddings = [rebuilt])
    assert rebuilt_ids.tolist() == orig_ids.tolist()


def test_send_recv_roundtrip_aligned_token_list_at():
    emb = MMEmbedding(
        embeddings = torch.ones((8, 4), dtype = torch.float16),
        token_string = torch.tensor([[99, 99, 99, 10, -1, -1, -1, -1, -1, -1, -1, 11]], dtype = torch.long),
        text_alias = "<ALIGNED_IMG>",
        align = 4,
        align_phase = 3,
        align_lead = 3,
    )

    [rebuilt] = _roundtrip([emb])
    assert rebuilt.token_list == emb.token_list
    for pos in range(4):
        assert rebuilt.token_list_at(pos) == emb.token_list_at(pos)


@pytest.mark.parametrize("align,align_phase,align_lead", [(0, 0, 0), (4, 3, 3)])
def test_imp_without_token_list_raises_clear_error_on_token_list_at(align, align_phase, align_lead):
    imp = {
        "metadata": {},
        "full_length": 8,
        "mm_length": 8,
        "first_index": 1000,
        "last_index": 1008,
        "text_alias": "<NO_TOK_LIST>",
        "grid_thw": None,
        "mrope_merge_size": None,
        "align": align,
        "align_phase": align_phase,
        "align_lead": align_lead,
        "embeddings": torch.zeros((8, 4)),
        "deepstack_embeddings": None,
    }
    emb = MMEmbedding(imp = imp)
    assert emb.token_list is None
    with pytest.raises(ValueError, match = "token_list"):
        emb.token_list_at(0)
