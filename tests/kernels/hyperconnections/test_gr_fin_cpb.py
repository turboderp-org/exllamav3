"""
EXL3_ROCM_GR_FIN_CPB: the gated-residual decode finalize kernel with 2 or 4 column quads per block (and the
row-count-dependent default) against one quad per block. Each output column is computed by the same arithmetic
in the same order, so the mixed output, post and the folded stream update must be bit-identical for every decode
row count (1-8), with and without post, with and without a folded hc_apply (half / float y), and for half and
float output. The switch is read once per process, so every setting runs in its own subprocess.
"""

import os
import subprocess
import sys

import pytest
import torch

pytestmark = pytest.mark.rocm_only

_CHILD = r"""
import sys, torch
from exllamav3.ext import exllamav3_ext as ext
dev = sys.argv[2]
H, D, LR = 4, 2560, 320
res = {}
for R in range(1, 9):
    for post_on in (True, False):
        for fold in (None, "half", "float"):
            for hout in (True, False):
                seed = R * 100 + post_on * 10 + (0 if fold is None else (1 if fold == "half" else 2)) + hout * 5
                g = torch.Generator(device = dev).manual_seed(seed)
                M = LR + (H if post_on else 0)
                streams = torch.randn((R, H, D), generator = g, device = dev)
                fn = (torch.randn((M, H * D), generator = g, device = dev) * 0.02).half()
                upt = (torch.randn((H, D // 4, LR, 4), generator = g, device = dev) * 0.05).half()
                w = (1 + 0.1 * torch.randn((H * D,), generator = g, device = dev)).half()
                dots = torch.zeros((R, M + 1, H), device = dev)
                post = torch.zeros((R, H), device = dev) if post_on else None
                mixed = torch.zeros((R, D), device = dev, dtype = torch.half if hout else torch.float)
                y_prev = post_prev = None
                if fold:
                    y_prev = torch.randn((R, D), generator = g, device = dev)
                    y_prev = y_prev.half() if fold == "half" else y_prev
                    post_prev = torch.rand((R, H), generator = g, device = dev) * 2
                ext.gr_mix(streams, None, fn, upt, w, 1e-6, dots, post, mixed, y_prev, post_prev)
                res[f"R{R}_p{int(post_on)}_f{fold}_h{int(hout)}"] = \
                    [t.cpu() for t in (streams, mixed) + ((post,) if post is not None else ())]
torch.cuda.synchronize(dev)
torch.save(res, sys.argv[1])
"""


def _run(tmp_path, device, cpb):
    out = tmp_path / f"cpb_{cpb or 'auto'}.pt"
    env = dict(os.environ)
    env.pop("EXL3_ROCM_GR_FIN_CPB", None)
    if cpb:
        env["EXL3_ROCM_GR_FIN_CPB"] = cpb
    subprocess.run([sys.executable, "-c", _CHILD, str(out), str(device)], env = env, check = True, timeout = 600)
    return torch.load(out)


def test_gr_fin_cpb_bit_identical(tmp_path, device):
    ref = _run(tmp_path, device, "1")
    assert len(ref) == 96
    for cpb in ("2", "4", None):
        res = _run(tmp_path, device, cpb)
        for key, tensors in ref.items():
            for a, b in zip(res[key], tensors):
                assert torch.equal(a, b), f"EXL3_ROCM_GR_FIN_CPB={cpb or 'auto'}: {key} differs"
