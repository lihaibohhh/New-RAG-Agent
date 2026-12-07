"""供统一处理层注入的惰性Token计数器；可由Windows worker序列化。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any


@lru_cache(maxsize=2)
def _load_tokenizer(name: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)


@dataclass(frozen=True)
class TokenizerTokenCounter:
    model_name: str
    max_tokens: int

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise ValueError("分块Tokenizer不能为空")

    def __call__(self, text: str) -> int:
        tokenizer = _load_tokenizer(self.model_name)
        limit = getattr(tokenizer, "model_max_length", None)
        if (
            isinstance(limit, int) and not isinstance(limit, bool)
            and 0 < limit < 1_000_000 and self.max_tokens > limit
        ):
            raise ValueError(
                f"检索单元Token预算{self.max_tokens}超过Tokenizer窗口{limit}"
            )
        # 特殊Token也计入预算；绝不依赖Tokenizer的截断得到合规长度。
        return len(tokenizer.encode(
            text, add_special_tokens=True, truncation=False, verbose=False
        ))
