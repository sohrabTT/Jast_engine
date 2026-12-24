"""Tokenizer implementations for Jast."""

from __future__ import annotations

from typing import Protocol


class Tokenizer(Protocol):
    """Protocol for tokenizers."""

    def encode(self, text: str) -> list[int]:
        """Convert text to token IDs."""
        ...

    def decode(self, ids: list[int]) -> str:
        """Convert token IDs to text."""
        ...


class WhitespaceTokenizer:
    """Placeholder whitespace tokenizer for development and testing.

    This is NOT a real tokenizer. It splits on whitespace and maps each
    unique word to a deterministic integer ID. Use only for pipeline tests.
    """

    def __init__(self) -> None:
        self._word_to_id: dict[str, int] = {}
        self._id_to_word: dict[int, str] = {}
        self._next_id = 0

    def _get_id(self, word: str) -> int:
        if word not in self._word_to_id:
            self._word_to_id[word] = self._next_id
            self._id_to_word[self._next_id] = word
            self._next_id += 1
        return self._word_to_id[word]

    def encode(self, text: str) -> list[int]:
        words = text.split()
        return [self._get_id(w) for w in words]

    def decode(self, ids: list[int]) -> str:
        words = [self._id_to_word.get(i, f"<{i}>") for i in ids]
        return " ".join(words)
