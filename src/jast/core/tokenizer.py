"""Tokenizer for Jast Engine.

This module provides:
- SentencePiece tokenizer integration
- Fallback character-based tokenizer
- Clean interface for encoding/decoding
"""

from __future__ import annotations

from typing import List, Optional
from pathlib import Path

from ..logging import get_logger

logger = get_logger(__name__)


class Tokenizer:
    """Tokenizer with SentencePiece support."""

    def __init__(self, tokenizer_path: str) -> None:
        """Initialize tokenizer.

        Args:
            tokenizer_path: Path to tokenizer model file
        """
        self.tokenizer_path = tokenizer_path
        self._sentencepiece = None
        self._load_tokenizer()

    def _load_tokenizer(self) -> None:
        """Load SentencePiece tokenizer."""
        try:
            import sentencepiece as spm
            self._sentencepiece = spm.SentencePieceProcessor()
            self._sentencepiece.load(self.tokenizer_path)
            logger.info(f"Loaded SentencePiece tokenizer from {self.tokenizer_path}")
        except ImportError:
            logger.warning("sentencepiece not available, using fallback tokenizer")
        except Exception as e:
            logger.warning(f"Failed to load tokenizer: {e}, using fallback")

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = False) -> List[int]:
        """Encode text to token IDs.

        Args:
            text: Input text
            add_bos: Add beginning-of-sequence token
            add_eos: Add end-of-sequence token

        Returns:
            List of token IDs
        """
        if self._sentencepiece:
            tokens = self._sentencepiece.encode(text)
            if add_bos:
                tokens = [self._sentencepiece.bos_id()] + tokens
            if add_eos:
                tokens.append(self._sentencepiece.eos_id())
            return tokens
        else:
            # Fallback: character-based
            return [ord(c) for c in text]

    def decode(self, ids: List[int]) -> str:
        """Decode token IDs to text.

        Args:
            ids: Token IDs

        Returns:
            Decoded text
        """
        if self._sentencepiece:
            return self._sentencepiece.decode(ids)
        else:
            # Fallback: character-based
            return "".join([chr(id % 128) for id in ids])

    @property
    def vocab_size(self) -> int:
        """Get vocabulary size."""
        if self._sentencepiece:
            return self._sentencepiece.vocab_size()
        return 128000
