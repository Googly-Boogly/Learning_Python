import pytest

from services.chunking import split_text


def test_overlap_and_last_chunk():
    assert split_text("abcdefghijkl", 6, 2) == ["abcdef", "efghij", "ijkl"]


def test_whitespace_and_boundaries():
    assert split_text(" \n ") == []
    assert split_text("  hello  ") == ["hello"]
    assert all(0 < len(s) <= 15 for s in split_text("hello world " * 50, 15, 3))


def test_invalid_overlap():
    with pytest.raises(ValueError):
        split_text("text", 5, 5)
