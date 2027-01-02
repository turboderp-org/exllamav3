import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from exllamav3.modules.sparse_head import SparseHead, _MIN_SAVE_TOKENS

pytestmark = pytest.mark.nogpu


def _make_sparse_head(vocab_size: int = 64, profile_path: str | None = None) -> SparseHead:
    sh = object.__new__(SparseHead)
    sh.linear = SimpleNamespace(config = SimpleNamespace(directory = None))
    sh.vocab_size = vocab_size
    sh.counts = torch.arange(vocab_size, dtype = torch.float32)
    sh.evidence = float(vocab_size * 2)
    sh.since_save = _MIN_SAVE_TOKENS
    sh.profile_path = profile_path
    sh._flush = lambda: None
    sh.rebuilt = 0
    sh.rebuild = lambda: setattr(sh, "rebuilt", sh.rebuilt + 1)
    return sh


def test_save_and_load_profile_bare_filename(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sh = _make_sparse_head(profile_path = "profile.pt")

    sh.save_profile()

    target = tmp_path / "profile.pt"
    assert target.is_file()
    assert sh.since_save == 0
    assert [p.name for p in tmp_path.iterdir()] == ["profile.pt"]

    restored = _make_sparse_head(profile_path = "profile.pt")
    restored.counts.zero_()
    assert restored.load_profile() is True
    assert restored.rebuilt == 1
    assert torch.equal(restored.counts, sh.counts)
    assert restored.evidence == sh.evidence


def test_save_and_load_profile_bare_path_argument(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sh = _make_sparse_head()

    sh.save_profile(Path("bare_arg.pt"))

    target = tmp_path / "bare_arg.pt"
    assert target.is_file()
    assert sh.since_save == 0
    assert [p.name for p in tmp_path.iterdir()] == ["bare_arg.pt"]


def test_save_profile_creates_nested_parent_dirs(tmp_path):
    target = tmp_path / "nested" / "dir" / "profile.pt"
    sh = _make_sparse_head(profile_path = str(target))

    sh.save_profile()

    assert target.is_file()
    assert sh.since_save == 0
    assert [p.name for p in target.parent.iterdir()] == ["profile.pt"]


@pytest.mark.parametrize("exc", [OSError("disk full"), RuntimeError("serialize error")])
def test_save_profile_cleans_up_temp_file_on_torch_save_error(tmp_path, monkeypatch, exc):
    target = tmp_path / "profile.pt"
    target.write_bytes(b"existing-profile")
    sh = _make_sparse_head(profile_path = str(target))

    def _fail_save(obj, f):
        Path(f).write_bytes(b"partial")
        raise exc

    monkeypatch.setattr(torch, "save", _fail_save)

    if isinstance(exc, OSError):
        sh.save_profile()
    else:
        with pytest.raises(RuntimeError, match = "serialize error"):
            sh.save_profile()

    assert target.read_bytes() == b"existing-profile"
    assert sh.since_save == _MIN_SAVE_TOKENS
    assert [p.name for p in tmp_path.iterdir()] == ["profile.pt"]


def test_save_profile_cleans_up_temp_file_on_replace_error(tmp_path):
    target_dir = tmp_path / "profile_dir"
    target_dir.mkdir()
    sh = _make_sparse_head(profile_path = str(target_dir))

    sh.save_profile()

    assert sh.since_save == _MIN_SAVE_TOKENS
    assert [p.name for p in tmp_path.iterdir()] == ["profile_dir"]
