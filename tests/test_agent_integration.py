"""Real-model integration checks (skipped when local model is unavailable)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from jast.gguf_tokenizer import GGUFTokenizer
from jast.model_lfm3 import LFM3Cache, LFM3Model

_ROOT = Path(__file__).resolve().parents[1]
_MODEL = _ROOT / "models" / "LFM3-1.7B-Q4_K_M.gguf"

pytestmark = pytest.mark.skipif(not _MODEL.is_file(), reason="local LFM3 model not present")


@pytest.fixture(scope="module")
def runtime():
    model = LFM3Model()
    model.load(str(_MODEL))
    tok = GGUFTokenizer(_MODEL, metadata=model.metadata)
    return model, tok


def test_cloned_cache_matches_and_preserves_conv_state(runtime):
    model, tok = runtime
    messages = [
        {"role": "system", "content": "You are a concise assistant."},
        {"role": "user", "content": "What is 2+2?"},
    ]
    prefix_text = tok.apply_chat_template(
        [messages[0]], add_generation_prompt=False, enable_thinking=False
    )
    prefix_ids = tok.encode(prefix_text, add_bos=False)
    full_text = tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
    full_ids = tok.encode(full_text, add_bos=False)
    assert full_ids[: len(prefix_ids)] == prefix_ids
    remainder = full_ids[len(prefix_ids):]

    prefix_cache = LFM3Cache()
    model.forward(prefix_ids, cache=prefix_cache, last_token_only=True)
    cloned = prefix_cache.clone()
    assert cloned.pos == prefix_cache.pos
    assert cloned.kv_len == prefix_cache.kv_len
    assert set(cloned.conv) == set(prefix_cache.conv)
    # Verify the clone owns its arrays; mutating the source must not affect it.
    first_conv = next(iter(cloned.conv))
    before = cloned.conv[first_conv].copy()
    prefix_cache.conv[first_conv][:] = 12345.0
    np.testing.assert_array_equal(cloned.conv[first_conv], before)

    fresh_prefix = LFM3Cache()
    model.forward(prefix_ids, cache=fresh_prefix, last_token_only=True)
    logits_clone = model.forward(remainder, cache=cloned, last_token_only=True)
    logits_replay = model.forward(remainder, cache=fresh_prefix, last_token_only=True)
    np.testing.assert_array_equal(logits_clone, logits_replay)

    full_cache = LFM3Cache()
    logits_full = model.forward(full_ids, cache=full_cache, last_token_only=True)
    assert int(logits_clone[0].argmax()) == int(logits_full[0].argmax())
    max_diff = float(np.max(np.abs(logits_clone - logits_full)))
    assert max_diff < 5e-3
