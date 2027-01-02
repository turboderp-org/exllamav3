import numpy as np
import pytest
import torch

from exllamav3.util.file import no_default, read_dict

pytestmark = pytest.mark.nogpu


def test_read_dict_non_dict_intermediate_returns_default_or_falls_back():
    assert read_dict({"a": 123}, int, "a->b", default = 7) == 7
    assert read_dict({"a": {"b": [1, 2]}}, int, "a->b->c", default = 9) == 9
    assert read_dict({"a": "str", "x": 42}, int, ["a->b", "x"]) == 42
    with pytest.raises(ValueError, match = r"a->b"):
        read_dict({"a": 123}, int, "a->b")


def test_read_dict_missing_nested_keys_preserve_full_paths_in_errors():
    with pytest.raises(ValueError) as exc_missing_leaf:
        read_dict({"text_model": {}}, int, "text_model->hidden_size")
    assert "text_model->hidden_size" in str(exc_missing_leaf.value)

    with pytest.raises(ValueError) as exc_missing_inter:
        read_dict({}, int, ["a->b", "c->d"])
    assert "a->b" in str(exc_missing_inter.value)
    assert "c->d" in str(exc_missing_inter.value)

    with pytest.raises(TypeError) as exc_wrong_type:
        read_dict({"text_model": {"hidden_size": "bad"}}, int, "text_model->hidden_size")
    assert "text_model->hidden_size" in str(exc_wrong_type.value)


@pytest.mark.parametrize("expected", [int, float, [int, float]])
@pytest.mark.parametrize("val", [True, False])
def test_read_dict_rejects_bool_for_int_and_float(expected, val):
    with pytest.raises(TypeError):
        read_dict({"k": val}, expected, "k")
    assert read_dict({"k": val}, expected, "k", default = 99, wrong_type_as_missing = True) == 99


def test_read_dict_bool_still_accepted_when_expected():
    assert read_dict({"k": True}, [int, bool], "k") is True
    assert read_dict({"k": False}, [float, bool], "k") is False
    assert read_dict({"k": True}, bool, "k") is True
    assert read_dict({"k": True}, object, "k") is True
    assert read_dict({"k": True}, None, "k") is True


def test_read_dict_numeric_coercions_and_non_finite_floats():
    res_float = read_dict({"k": 3}, float, "k")
    assert type(res_float) is float and res_float == 3.0

    res_int = read_dict({"k": 3.0}, int, "k")
    assert type(res_int) is int and res_int == 3

    with pytest.raises(TypeError):
        read_dict({"k": 3.5}, int, "k")

    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(TypeError):
            read_dict({"k": bad}, int, "k")
        assert read_dict({"k": bad}, int, "k", default = -1, wrong_type_as_missing = True) == -1


def test_read_dict_accepts_multi_element_array_and_tensor_defaults():
    arr = np.array([1.0, 2.0, 3.0])
    assert read_dict({}, np.ndarray, "missing", default = arr) is arr

    ten = torch.tensor([1.0, 2.0, 3.0])
    assert read_dict({}, torch.Tensor, "missing", default = ten) is ten

    with pytest.raises(ValueError):
        read_dict({}, int, "missing", default = no_default)
