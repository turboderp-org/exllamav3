import pytest

from util.convert_tiktoken import extract_pattern

pytestmark = pytest.mark.nogpu


@pytest.mark.parametrize("assignment", [
    'PAT_STR = "ab|cd"',
    'pat_str: str = "ab|cd"',
    'SPLIT_PATTERN = "|".join(["ab", "cd"])',
    'class Tokenizer:\n    def __init__(self):\n        self.pat_str = "ab|cd"',
])
def test_extract_pattern_skips_unrelated_names(tmp_path, assignment):
    path = tmp_path / "tokenization_example.py"
    path.write_text('MODEL_PATH = "checkpoint"\n' + assignment + '\nraise RuntimeError()\n')
    assert extract_pattern(tmp_path) == ("ab|cd", str(path))


def test_extract_pattern_missing(tmp_path):
    path = tmp_path / "tokenization_example.py"
    path.write_text('MODEL_PATH = "checkpoint"\npatch = "image"\npat_str: str\n')
    assert extract_pattern(tmp_path) == (None, None)
