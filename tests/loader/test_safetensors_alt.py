"""
Regression tests for exllamav3/loader/safetensors_alt.py:
- SafeOpen.__enter__ must close its file handle when header parsing or validation raises;
- SafeOpen.__enter__ must enforce MAX_HEADER_SIZE, reject non-object JSON headers, reject bool
  and negative dimensions in shape/data_offsets, and support FP8 dtypes (F8_E4M3, F8_E5M2,
  F8_E8M0) matching loader/safetensors.py;
- save_file must handle short writes from unbuffered FileIO when writing header length and JSON
  bytes, and round-trip FP8 tensors cleanly.
"""

import json
import struct

import pytest
import torch

from exllamav3.loader import safetensors_alt

pytestmark = pytest.mark.nogpu


def _write_raw_safetensors(path, header_obj, payload: bytes = b""):
    header_bytes = json.dumps(header_obj).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        f.write(payload)


def test_safe_open_closes_file_handle_on_validation_error(tmp_path):
    """SafeOpen.__enter__ must close its file handle when validation fails (Python does not call
    __exit__ if __enter__ raises)."""
    bad = tmp_path / "bad_dtype.safetensors"
    _write_raw_safetensors(bad, {"w": {"dtype": "UNKNOWN", "shape": [1], "data_offsets": [0, 4]}})

    ctx = safetensors_alt.SafeOpen(str(bad))
    with pytest.raises(ValueError):
        with ctx:
            pass
    assert ctx._f is None or ctx._f.closed


def test_safe_open_rejects_oversized_header_without_allocating(tmp_path):
    """SafeOpen.__enter__ must reject header_len > MAX_HEADER_SIZE before reading the header."""
    huge = tmp_path / "huge_header.safetensors"
    with open(huge, "wb") as f:
        f.write(struct.pack("<Q", (1 << 40)))

    with pytest.raises(ValueError, match = "header"):
        with safetensors_alt.SafeOpen(str(huge)):
            pass


def test_safe_open_rejects_non_dict_header(tmp_path):
    """A valid JSON array/scalar header must raise ValueError rather than AttributeError."""
    arr = tmp_path / "array_header.safetensors"
    _write_raw_safetensors(arr, [1, 2, 3])

    with pytest.raises(ValueError):
        with safetensors_alt.SafeOpen(str(arr)):
            pass


@pytest.mark.parametrize("bad_entry", [
    {"dtype": "F32", "shape": [True], "data_offsets": [0, 4]},
    {"dtype": "F32", "shape": [-2, -2], "data_offsets": [0, 16]},
    {"dtype": "F32", "shape": [1], "data_offsets": [False, 4]},
])
def test_safe_open_rejects_bool_and_negative_shape_or_offsets(tmp_path, bad_entry):
    """Header validation must reject booleans and negative dimensions."""
    p = tmp_path / "bad_ints.safetensors"
    _write_raw_safetensors(p, {"x": bad_entry}, b"\x00" * 32)

    with pytest.raises(ValueError):
        with safetensors_alt.SafeOpen(str(p)):
            pass


@pytest.mark.parametrize("tag,dt,raw_bytes", [
    ("F8_E4M3", torch.float8_e4m3fn, bytes([0x00, 0x38, 0x40, 0xBC])),
    ("F8_E5M2", torch.float8_e5m2, bytes([0x00, 0x3C, 0x40, 0xBD])),
    ("F8_E8M0", torch.uint8, bytes([126, 127, 128, 129])),
])
def test_safe_open_and_save_file_support_fp8_dtypes(tmp_path, tag, dt, raw_bytes):
    """SafeOpen and save_file must handle F8_E4M3, F8_E5M2, and F8_E8M0 tensors."""
    src = tmp_path / f"{tag}.safetensors"
    _write_raw_safetensors(
        src,
        {"t": {"dtype": tag, "shape": [2, 2], "data_offsets": [0, 4]}},
        raw_bytes,
    )

    with safetensors_alt.SafeOpen(str(src)) as f:
        t = f.get_tensor("t")
        assert t.dtype == dt
        assert t.shape == (2, 2)

    dst = tmp_path / f"{tag}_saved.safetensors"
    if tag != "F8_E8M0":
        # torch.uint8 must continue to serialize as U8, never F8_E8M0
        safetensors_alt.save_file({"t": t}, str(dst))
        with safetensors_alt.SafeOpen(str(dst)) as f2:
            t2 = f2.get_tensor("t")
            assert t2.dtype == dt
            assert torch.equal(t2.view(torch.uint8), t.view(torch.uint8))
    else:
        u8 = torch.tensor([10, 20, 30], dtype = torch.uint8)
        safetensors_alt.save_file({"u": u8}, str(dst))
        raw_hdr = dst.read_bytes()
        hlen = struct.unpack("<Q", raw_hdr[:8])[0]
        hdr = json.loads(raw_hdr[8:8 + hlen].decode("utf-8"))
        assert hdr["u"]["dtype"] == "U8"


def test_save_file_handles_short_writes_on_header(tmp_path, monkeypatch):
    """save_file opens with buffering=0 (raw FileIO) and must loop over short writes for the
    header length and header JSON, not only the tensor payload."""
    out = tmp_path / "short_write.safetensors"
    real_open = open

    class _ShortWriteFile:
        def __init__(self, inner):
            self._inner = inner

        def write(self, data):
            # Simulate a 2-byte short write on every call
            chunk = bytes(data[:2]) if len(data) > 2 else bytes(data)
            return self._inner.write(chunk)

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

    orig = torch.arange(12, dtype = torch.float32)
    with monkeypatch.context() as mp:
        mp.setattr("builtins.open", lambda *a, **kw: _ShortWriteFile(real_open(*a, **kw)))
        safetensors_alt.save_file({"w": orig}, str(out))

    with safetensors_alt.SafeOpen(str(out)) as f:
        got = f.get_tensor("w")
    assert torch.equal(got, orig)


def test_safe_open_handles_short_reads_on_header(tmp_path, monkeypatch):
    """SafeOpen opens with buffering=0 (raw FileIO) and must loop over short reads for the
    header length and header JSON."""
    src = tmp_path / "short_read.safetensors"
    orig = torch.arange(12, dtype = torch.float32)
    safetensors_alt.save_file({"w": orig}, str(src))
    real_open = open

    class _ShortReadFile:
        def __init__(self, inner):
            self._inner = inner

        def read(self, n = -1):
            step = 2 if (n < 0 or n > 2) else n
            return self._inner.read(step)

        def readinto(self, mv):
            return self._inner.readinto(mv)

        def seek(self, *args, **kwargs):
            return self._inner.seek(*args, **kwargs)

        def close(self):
            return self._inner.close()

    with monkeypatch.context() as mp:
        mp.setattr("builtins.open", lambda *a, **kw: _ShortReadFile(real_open(*a, **kw)))
        with safetensors_alt.SafeOpen(str(src)) as f:
            got = f.get_tensor("w")
    assert torch.equal(got, orig)
