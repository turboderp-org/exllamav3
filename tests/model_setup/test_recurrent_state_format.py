from argparse import ArgumentParser

import pytest

from exllamav3 import model_init
from exllamav3.cache.cache import DEFAULT_STATE_FORMAT_NAME, FP32_STATE_FORMAT, RECURRENT_STATE_FORMATS
from exllamav3.ext import exllamav3_ext as ext

pytestmark = pytest.mark.nogpu


def parse_args(*args):
    parser = ArgumentParser()
    model_init.add_args(parser)
    return parser.parse_args(["-m", "dummy", *args])


def test_recurrent_state_format_cli():
    assert DEFAULT_STATE_FORMAT_NAME == "int12"
    assert parse_args().recurrent_state_format == "int12"
    assert set(RECURRENT_STATE_FORMATS) == {"fp16", "fp32"} | {f"int{n}" for n in ext.GDN_SUPPORTED_STATE_BITS}
    for name in RECURRENT_STATE_FORMATS:
        assert parse_args("-rsf", name).recurrent_state_format == name
    for bits in (ext.GDN_SUPPORTED_STATE_BITS[0] - 1, max(ext.GDN_SUPPORTED_STATE_BITS) + 1):
        with pytest.raises(SystemExit):
            parse_args("-rsf", f"int{bits}")
    assert parse_args("-rs32").recurrent_state_format == "fp32"
    assert RECURRENT_STATE_FORMATS["fp32"] == FP32_STATE_FORMAT
