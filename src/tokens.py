"""Token counting.

Every token figure reported in the thesis comes from here, using the tokenizer
of the model that actually consumes the context. Counting with anything else
(characters/4, a different tokenizer) would make the headline metric wrong.
"""
from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=4)
def get_tokenizer(name: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name, trust_remote_code=True)


class TokenCounter:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._tok = get_tokenizer(model_name)

    def count(self, text: str) -> int:
        return len(self._tok.encode(text, add_special_tokens=False))

    def truncate(self, text: str, max_tokens: int) -> str:
        ids = self._tok.encode(text, add_special_tokens=False)
        if len(ids) <= max_tokens:
            return text
        return self._tok.decode(ids[:max_tokens])
