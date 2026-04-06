"""
Split narrative sentences into word lists at punctuation boundaries.

Prevents citation spans from crossing comma/semicolon boundaries (e.g. attaching
``Ken`` to ``fractures`` when the narrative has ``fractures, Ken received``).
"""

from __future__ import annotations

import re
from typing import List

_WORD_TOKENS = re.compile(r"[A-Za-z0-9']+")
_SEGMENT_SPLIT = re.compile(r"(?:[,;]|—)\s+")


def segment_sentence_to_word_lists(sentence_text: str) -> List[List[str]]:
    """
    Return one token list per comma/semicolon/em-dash segment.

    Empty segments are dropped. A sentence with no such punctuation yields a
    single segment.
    """
    raw = " ".join((sentence_text or "").split())
    if not raw:
        return []
    parts = _SEGMENT_SPLIT.split(raw)
    return [_WORD_TOKENS.findall(p) for p in parts if p.strip()]
