# Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

import pytest
import torch

from exllamav3.generator.pagetable import Sequence
from exllamav3.tokenizer.mm_embedding import FIRST_MM_EMBEDDING_INDEX
from exllamav3.util.tensor import SeqTensor

pytestmark = pytest.mark.nogpu

"""
Token buffers of a job (SeqTensor, Sequence) at prompt lengths from which torch would use all of its threads.
"""


@pytest.mark.parametrize("dtype", [torch.int64, torch.float32])
def test_append_and_grow(dtype):
    ref = torch.randint(0, 1000, (1, 50000)).to(dtype)
    s = SeqTensor.from_tensor(ref[:, :49000], seq_dim = -1)
    for i in range(49000, 50000, 7):
        s.append(ref[:, i : i + 7])
    assert torch.equal(s.torch(), ref)
    assert s.seq_cap > len(s)


def test_append_converts_dtype():
    s = SeqTensor((1, 0), torch.int64, seq_dim = -1)
    s.append(torch.arange(600, dtype = torch.int32)[None])
    assert s.torch().dtype == torch.int64 and torch.equal(s.torch()[0], torch.arange(600))


def test_multimodal_spans():
    ids = torch.randint(0, 1000, (1, 50000))
    assert Sequence(ids, ids).mm_first_page is None
    ids[0, 700:900] = FIRST_MM_EMBEDDING_INDEX
    seq = Sequence(ids, ids)
    assert seq.mm_first_page == 2
    assert torch.equal(seq.multimodal_mask, ids[0] >= FIRST_MM_EMBEDDING_INDEX)
