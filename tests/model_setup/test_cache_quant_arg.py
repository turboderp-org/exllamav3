"""
`-cq` parsing: one helper maps the CLI spec to Cache(...) kwargs for both the target and the draft cache.
"""

import pytest

from exllamav3.cache import CacheLayer_quant
from exllamav3.model_init import cache_quant_kwargs

pytestmark = pytest.mark.nogpu


def test_cache_quant_one_bitrate():
    assert cache_quant_kwargs("4") == {"layer_type": CacheLayer_quant, "k_bits": 4, "v_bits": 4}


def test_cache_quant_two_bitrates():
    assert cache_quant_kwargs("4,6") == {"layer_type": CacheLayer_quant, "k_bits": 4, "v_bits": 6}


@pytest.mark.skip(reason = "CacheLayer_nvfp4 lands in Task 3")
def test_cache_quant_nvfp4():
    from exllamav3.cache import CacheLayer_nvfp4
    assert cache_quant_kwargs("nvfp4") == {"layer_type": CacheLayer_nvfp4}


def test_cache_quant_too_many_bitrates():
    with pytest.raises(ValueError, match = "one or two bitrates"):
        cache_quant_kwargs("4,5,6")
