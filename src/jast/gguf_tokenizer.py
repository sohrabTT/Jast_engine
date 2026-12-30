"""Tokenizer for LFM3 (GGUF metadata + HuggingFace tokenizer.json BPE)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

import gguf

from .logging import get_logger

logger = get_logger(__name__)


class GGUFTokenizer:
    """LFM3 BPE tokenizer.

    Vocabulary/merges come from the model's `tokenizer.json` (byte-level BPE
    with the Llama-3 style split regex), while BOS/EOS IDs are taken from the
    GGUF metadata. If no `tokenizer.json` is found next to the GGUF, the
    project's `models/ref/tokenizer.json` is used.
    """

    def __init__(self, gguf_path: str | Path) -> None:
        from tokenizers import Tokenizer

        self.gguf_path = Path(gguf_path)
        self.reader = gguf.GGUFReader(str(self.gguf_path))
        self._extract_tokenizer_info()

        tokenizer_path = self._find_tokenizer_json()
        if tokenizer_path is None:
            raise FileNotFoundError(
                "tokenizer.json not found. Place the LFM3 tokenizer.json next to "
                "the GGUF file or in models/ref/tokenizer.json."
            )
        self._tok = Tokenizer.from_file(str(tokenizer_path))
        self.vocab_size = int(self._tok.get_vocab_size(with_added_tokens=True))
        self._id_to_token: Dict[int, str] = {
            i: tok for tok, i in self._tok.get_vocab(with_added_tokens=True).items()
        }
        self.hidden_ids = self._collect_hidden_ids()
        logger.info(
            f"GGUF Tokenizer initialized: vocab_size={self.vocab_size} "
            f"bos={self.bos_id} eos={self.eos_id} ({tokenizer_path})"
        )

    def _collect_hidden_ids(self) -> set:
        hidden = set()
        try:
            for i, token in self._tok.get_added_tokens_decoder().items():
                content = str(token.content)
                if token.special or (content.startswith("<") and content.endswith(">")):
                    hidden.add(int(i))
        except Exception:
            hidden.update({self.bos_id, self.eos_id, self.pad_id})
        return hidden

    def _extract_tokenizer_info(self) -> None:
        self.bos_id = self._meta_int("tokenizer.ggml.bos_token_id", 124894)
        self.eos_id = self._meta_int("tokenizer.ggml.eos_token_id", 124900)
        self.pad_id = self._meta_int("tokenizer.ggml.padding_token_id", 124893)

    def _meta_int(self, key: str, default: int) -> int:
        field = self.reader.fields.get(key)
        if field is None:
            return default
        try:
            val = field.contents()
            return int(val)
        except Exception:
            try:
                return int(field.parts[-1].item())
            except Exception:
                return default

    def _find_tokenizer_json(self) -> Optional[Path]:
        candidates: List[Path] = []
        env = os.environ.get("JAST_TOKENIZER_JSON")
        if env:
            candidates.append(Path(env))
        base = self.gguf_path.resolve().parent
        candidates += [
            base / "tokenizer.json",
            base / "ref" / "tokenizer.json",
            base.parent / "tokenizer.json",
        ]
        here = Path(__file__).resolve()
        for parent in here.parents:
            candidates.append(parent / "models" / "ref" / "tokenizer.json")
        for c in candidates:
            if c.is_file() and c.stat().st_size > 1000:
                return c
        return None

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = False) -> List[int]:
        ids = self._tok.encode(text, add_special_tokens=False).ids
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        if skip_special_tokens:
            ids = [i for i in ids if i not in self.hidden_ids]
            return self._tok.decode(list(ids), skip_special_tokens=False)
        return self._tok.decode(list(ids), skip_special_tokens=False)

    def apply_chat_template(
        self,
        messages: List[Dict[str, str]],
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
        system_prompt: Optional[str] = None,
    ) -> str:
        parts: List[str] = ["<|startoftext|>"]
        if system_prompt:
            parts.append(f"<|im_start|>system\n{system_prompt}<|im_end|>\n")
        for m in messages:
            role = m["role"]
            content = str(m.get("content", ""))
            if role == "assistant":
                if not enable_thinking:
                    if "</think>" in content:
                        content = content.split("</think>")[-1].strip()
                    content = "<think></think>" + content
                elif "</think>" not in content:
                    content = "<think></think>" + content
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
            parts.append("<think>" if enable_thinking else "<think></think>")
        return "".join(parts)

    def get_vocab_size(self) -> int:
        return self.vocab_size
