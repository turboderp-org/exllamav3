"""
Config.assert_cfg: optional list values, default no_value sentinel enforcing absence, identity checks against
no_value, and bool/int distinction (CPU, no model weights).
"""

from types import SimpleNamespace

import pytest

from exllamav3.model.config import Config
from exllamav3.util.file import no_value

pytestmark = pytest.mark.nogpu


def _make_cfg(cfg_dict: dict) -> Config:
    cfg = Config.__new__(Config)
    cfg.config_dict = cfg_dict
    return cfg


def test_assert_cfg_list_optional_allows_missing():
    cfg = _make_cfg({})
    cfg.assert_cfg(str, "hidden_act", ["silu", "gelu"], optional = True)


def test_assert_cfg_list_required_rejects_missing():
    cfg = _make_cfg({})
    with pytest.raises(ValueError, match = "expected but not present"):
        cfg.assert_cfg(str, "hidden_act", ["silu", "gelu"], optional = False)


def test_assert_cfg_list_matches_and_rejects_values():
    cfg_ok = _make_cfg({"hidden_act": "gelu"})
    cfg_ok.assert_cfg(str, "hidden_act", ["silu", "gelu"], optional = True)

    cfg_bad = _make_cfg({"hidden_act": "relu"})
    with pytest.raises(ValueError, match = "expected to be one of"):
        cfg_bad.assert_cfg(str, "hidden_act", ["silu", "gelu"], optional = True)


@pytest.mark.parametrize("optional", [False, True])
def test_assert_cfg_default_no_value_passes_when_absent_and_rejects_when_present(optional):
    cfg_absent = _make_cfg({})
    cfg_absent.assert_cfg(str, "deprecated_key", optional = optional)

    cfg_present = _make_cfg({"deprecated_key": "unexpected"})
    with pytest.raises(ValueError, match = "expected not to be present") as exc_info:
        cfg_present.assert_cfg(str, "deprecated_key", optional = optional)
    assert "object object" not in str(exc_info.value)


def test_assert_cfg_explicit_no_value_sentinel_enforces_absence():
    cfg_absent = _make_cfg({})
    cfg_absent.assert_cfg(int, "legacy_flag", no_value)

    cfg_present = _make_cfg({"legacy_flag": 1})
    with pytest.raises(ValueError):
        cfg_present.assert_cfg(int, "legacy_flag", no_value)


def test_assert_cfg_scalar_optional_and_required():
    cfg_absent = _make_cfg({})
    cfg_absent.assert_cfg(str, "hidden_act", "silu", optional = True)
    with pytest.raises(ValueError, match = "expected but not present"):
        cfg_absent.assert_cfg(str, "hidden_act", "silu", optional = False)

    cfg_ok = _make_cfg({"hidden_act": "silu"})
    cfg_ok.assert_cfg(str, "hidden_act", "silu", optional = False)

    cfg_bad = _make_cfg({"hidden_act": "relu"})
    with pytest.raises(ValueError, match = "expected to have value silu"):
        cfg_bad.assert_cfg(str, "hidden_act", "silu", optional = True)


def test_assert_cfg_uses_identity_not_equality_for_no_value():
    seen = []

    class _TrackingEq:
        def __eq__(self, other):
            seen.append(other)
            if other is no_value:
                raise AssertionError("should not compare value against no_value with ==")
            return False

        def __ne__(self, other):
            seen.append(other)
            if other is no_value:
                raise AssertionError("should not compare value against no_value with !=")
            return True

    tracked = _TrackingEq()
    cfg = _make_cfg({"obj": tracked})

    with pytest.raises(ValueError, match = "expected not to be present"):
        cfg.assert_cfg(object, "obj", no_value)
    assert seen == []

    with pytest.raises(ValueError, match = "expected to be one of"):
        cfg.assert_cfg(object, "obj", ["a", "b"], optional = True)
    assert seen == ["a", "b"]
    assert all(other is not no_value for other in seen)

    seen.clear()
    with pytest.raises(ValueError, match = "expected to have value a"):
        cfg.assert_cfg(object, "obj", "a", optional = True)
    assert seen == ["a"]


def test_assert_cfg_distinguishes_bool_from_int():
    cfg_bool = _make_cfg({"mode": True})
    with pytest.raises(ValueError):
        cfg_bool.assert_cfg(int, "mode", [0, 1])
    with pytest.raises(ValueError):
        cfg_bool.assert_cfg(int, "mode", 1)

    # read_dict already rejects int when bool is expected
    cfg_int = _make_cfg({"flag": 1})
    with pytest.raises(TypeError):
        cfg_int.assert_cfg(bool, "flag", [False, True])

    # Numeric int/float equivalence remains allowed (read_dict promotes int -> float)
    cfg_float = _make_cfg({"scale": 1.0})
    cfg_float.assert_cfg(float, "scale", [0, 1])
    cfg_float.assert_cfg(float, "scale", 1)
