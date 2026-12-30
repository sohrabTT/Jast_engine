"""Tokenizer for LFM3 (GGUF metadata + HuggingFace tokenizer.json BPE)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .gguf_fast import FastGGUFReader
from .logging import get_logger

logger = get_logger(__name__)


class IncrementalDecoder:
    """Incremental text decoder that avoids re-decoding the full response per token.

    Byte-level BPE tokens can end in an incomplete UTF-8 sequence; such tokens
    stay pending until following tokens complete the character.
    """

    def __init__(self, tokenizer: "GGUFTokenizer", preserve_tool_tokens: bool = False):
        self.tokenizer = tokenizer
        self.preserve_tool_tokens = bool(preserve_tool_tokens)
        self._pending: List[int] = []
        self.text = ""

    def _decode(self, ids: List[int]) -> str:
        try:
            return self.tokenizer.decode(
                ids, skip_special_tokens=True, preserve_tool_tokens=self.preserve_tool_tokens
            )
        except TypeError:
            return self.tokenizer.decode(ids, skip_special_tokens=True)

    def add(self, token_id: int) -> str:
        self._pending.append(int(token_id))
        text = self._decode(self._pending)
        if text.endswith("\ufffd"):
            return ""
        self._pending.clear()
        self.text += text
        return text

    def finish(self) -> str:
        if not self._pending:
            return ""
        text = self._decode(self._pending)
        self._pending.clear()
        self.text += text
        return text


class GGUFTokenizer:
    """LFM3 BPE tokenizer.

    Vocabulary/merges come from the model's `tokenizer.json` (byte-level BPE
    with the Llama-3 style split regex), while BOS/EOS IDs and special token
    conventions are taken from the GGUF metadata. If no `tokenizer.json` is
    found next to the GGUF, the project's `models/ref/tokenizer.json` is used.
    """

    def __init__(self, gguf_path: str | Path, metadata: Optional[Dict[str, Any]] = None) -> None:
        from tokenizers import Tokenizer

        self.gguf_path = Path(gguf_path)
        if metadata is None:
            reader = FastGGUFReader(str(self.gguf_path))
            self._metadata = reader.metadata()
            self.reader = None
        else:
            self.reader = None
            self._metadata = metadata
        self.chat_template = self._meta_str("tokenizer.chat_template")
        self.meta_add_bos = self._meta_bool("tokenizer.ggml.add_bos_token", False)
        self.meta_add_eos = self._meta_bool("tokenizer.ggml.add_eos_token", False)
        self.meta_bos_id = self._meta_int("tokenizer.ggml.bos_token_id")
        self.meta_eos_id = self._meta_int("tokenizer.ggml.eos_token_id")
        self.meta_pad_id = self._meta_int("tokenizer.ggml.padding_token_id")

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
        self.bos_id = self._resolve_special_id(self.meta_bos_id, ("<|startoftext|>", "<s>"), "bos")
        self.eos_id = self._resolve_special_id(self.meta_eos_id, ("<|im_end|>", "<|endoftext|>", "</s>"), "eos")
        self.pad_id = self._resolve_special_id(self.meta_pad_id, ("<|pad|>", "<pad>"), "pad", required=False)
        if self.pad_id is None:
            self.pad_id = self.eos_id
        self.bos_token = self._token_text(self.bos_id, "<|startoftext|>")
        self.eos_token = self._token_text(self.eos_id, "<|im_end|>")
        self.im_start_token = self._token_text(
            self._tok.token_to_id("<|im_start|>"), "<|im_start|>"
        )
        self.im_end_token = self._token_text(
            self._tok.token_to_id("<|im_end|>"), "<|im_end|>"
        )
        self.think_open = self._token_text(
            self._tok.token_to_id(" thinking"), " thinking"
        )
        self.think_close = self._token_text(
            self._tok.token_to_id("</think>"), "</think>"
        )
        if self.chat_template and "<|im_start|>" not in self.chat_template:
            logger.warning("GGUF chat_template does not contain the expected <|im_start|> marker")
        self.hidden_ids = self._collect_hidden_ids()
        self.tool_token_ids = self._collect_tool_ids()
        logger.info(
            "GGUF Tokenizer initialized: vocab_size=%d bos=%d eos=%d add_bos=%s add_eos=%s template=%s (%s)",
            self.vocab_size, self.bos_id, self.eos_id,
            self.meta_add_bos, self.meta_add_eos, bool(self.chat_template), tokenizer_path,
        )

    def _collect_hidden_ids(self) -> set:
        hidden = set()
        try:
            for i, token in self._tok.get_added_tokens_decoder().items():
                content = str(token.content)
                if token.special or (content.startswith("<") and content.endswith(">")):
                    hidden.add(int(i))
        except Exception:
            hidden.update(x for x in (self.bos_id, self.eos_id, self.pad_id) if x is not None)
        return hidden

    def _token_text(self, token_id: Optional[int], fallback: str) -> str:
        if token_id is None:
            return fallback
        try:
            text = self._tok.decode([int(token_id)], skip_special_tokens=False)
            return text if text else fallback
        except Exception:
            return fallback

    def _resolve_special_id(
        self,
        id_value: Optional[int],
        fallback_tokens: tuple,
        name: str,
        required: bool = True,
    ) -> Optional[int]:
        if id_value is not None:
            if id_value < 0 or id_value >= self.vocab_size:
                raise ValueError(f"GGUF {name} token id {id_value} outside vocabulary size {self.vocab_size}")
            return int(id_value)
        for token in fallback_tokens:
            found = self._tok.token_to_id(token)
            if found is not None:
                return int(found)
        if required:
            raise ValueError(
                f"Could not resolve {name} token id from GGUF metadata or tokenizer.json"
            )
        return None

    def _meta_value(self, key: str) -> Any:
        return self._metadata.get(key)

    def _meta_int(self, key: str) -> Optional[int]:
        val = self._meta_value(key)
        if val is None:
            return None
        try:
            arr = np.asarray(val).ravel()
            return int(arr[0]) if arr.size else None
        except (TypeError, ValueError):
            return None

    def _meta_str(self, key: str) -> Optional[str]:
        val = self._meta_value(key)
        if val is None:
            return None
        return str(val)

    def _meta_bool(self, key: str, default: bool) -> bool:
        val = self._meta_value(key)
        if val is None:
            return default
        try:
            arr = np.asarray(val).ravel()
            return bool(arr[0]) if arr.size else default
        except (TypeError, ValueError):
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

    def encode(
        self,
        text: str,
        add_bos: Optional[bool] = None,
        add_eos: Optional[bool] = None,
    ) -> List[int]:
        if add_bos is None:
            add_bos = self.meta_add_bos
        if add_eos is None:
            add_eos = self.meta_add_eos
        ids = self._tok.encode(text, add_special_tokens=False).ids
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def _collect_tool_ids(self) -> set:
        ids = set()
        try:
            for i, tok in self._id_to_token.items():
                if not tok.startswith("<"):
                    continue
                lower = tok.lower()
                if any(word in lower for word in ("tool_call", "tool_response", "function", "parameter", "tools")):
                    ids.add(int(i))
        except Exception:
            pass
        return ids

    def decode(
        self,
        ids: List[int],
        skip_special_tokens: bool = False,
        preserve_tool_tokens: bool = False,
    ) -> str:
        ids = [int(i) for i in ids]
        if any(i < 0 or i >= self.vocab_size for i in ids):
            raise ValueError(f"token id out of range [0, {self.vocab_size - 1}]")
        if skip_special_tokens:
            keep_tool = self.tool_token_ids if preserve_tool_tokens else set()
            ids = [i for i in ids if i not in self.hidden_ids or i in keep_tool]
        return self._tok.decode(list(ids), skip_special_tokens=False)

    def apply_chat_template(
        self,
        messages: List[Dict[str, str]],
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
        system_prompt: Optional[str] = None,
    ) -> str:
        parts: List[str] = [self.bos_token]
        if system_prompt:
            parts.append(f"{self.im_start_token}system\n{system_prompt}{self.im_end_token}\n")
        for m in messages:
            role = m["role"]
            content = str(m.get("content", ""))
            if role == "assistant":
                if not enable_thinking:
                    if self.think_close in content:
                        content = content.split(self.think_close)[-1].strip()
                    content = self.think_open + self.think_close + content
                elif self.think_close not in content:
                    content = self.think_open + self.think_close + content
            parts.append(f"{self.im_start_token}{role}\n{content}{self.im_end_token}\n")
        if add_generation_prompt:
            parts.append(f"{self.im_start_token}assistant\n")
            parts.append(self.think_open if enable_thinking else self.think_open + self.think_close)
        return "".join(parts)

    def get_vocab_size(self) -> int:
        return self.vocab_size

    def new_incremental_decoder(self, preserve_tool_tokens: bool = False) -> IncrementalDecoder:
        return IncrementalDecoder(self, preserve_tool_tokens=preserve_tool_tokens)
