"""Tests for Jast tokenizer."""

from jast.tokenizer import WhitespaceTokenizer


def test_encode_decode_roundtrip() -> None:
    tokenizer = WhitespaceTokenizer()
    text = "hello world test"
    ids = tokenizer.encode(text)
    assert isinstance(ids, list)
    assert len(ids) == 3
    decoded = tokenizer.decode(ids)
    assert decoded == text


def test_encode_empty() -> None:
    tokenizer = WhitespaceTokenizer()
    ids = tokenizer.encode("")
    assert ids == []


def test_decode_unknown_id() -> None:
    tokenizer = WhitespaceTokenizer()
    decoded = tokenizer.decode([999])
    assert "999" in decoded
