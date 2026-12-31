"""Shared matching rules for active facts, text, SQLite queries and photo captions."""

from __future__ import annotations

import re
from functools import lru_cache

_TERM_RE = re.compile(r"[a-z0-9_]{2,}|[\u3400-\u9fff]{2,}", re.IGNORECASE)
_FACT_REFERENCE_RE = re.compile(
    r"(?:\bfact[_ ]?id|(?<![a-z])id|编号|[#＃])\s*[=:：#]?\s*([0-9０-９]+)"
    r"|第\s*([0-9０-９]+)\s*(?:条|项)",
    re.IGNORECASE,
)
_PROFILE_FACT_KEYS = {
    "用户称呼": "用户称呼",
    "用户名字": "用户称呼",
    "user_name": "用户称呼",
    "用户身份说明": "用户身份说明",
    "用户身份": "用户身份说明",
    "user_identity": "用户身份说明",
}


def fact_reference_ids(text: str) -> set[int]:
    return {
        int(match.group(1) or match.group(2))
        for match in _FACT_REFERENCE_RE.finditer(text)
        if len(match.group(1) or match.group(2)) <= 19
    }


def profile_fact_slot(key: str) -> str:
    base = re.split(r"[（(]", key, maxsplit=1)[0].strip().casefold()
    return _PROFILE_FACT_KEYS.get(base, "")


_COMMON_TERMS = {
    "你好",
    "什么",
    "怎么",
    "我们",
    "你是",
    "我是",
    "这个",
    "那个",
    "今天",
    "现在",
    "可以",
    "知道",
    "记得",
    "的吗",
    "了吗",
}


def search_terms(text: str, *, width: int | None = None) -> set[str]:
    """Use whole Latin tokens and sliding Chinese phrases for direct mentions.

    Explicit searches keep short Chinese queries intact and accept numbers.
    """
    terms: set[str] = set()
    for value in _TERM_RE.findall(text.lower()):
        if value.isascii():
            if width is None or not value.isdigit():
                terms.add(value)
            continue
        size = width or (len(value) if len(value) <= 3 else 2)
        terms.update(value[i:i + size] for i in range(len(value) - size + 1))
    return terms - _COMMON_TERMS


def related_facts(
    query: str,
    facts: list[dict[str, object]],
    *,
    ignore: tuple[str, ...] = (),
) -> list[dict[str, object]]:
    """Rank direct mentions in the active snapshot, without searching old dialogue."""
    references = fact_reference_ids(query)
    if references:
        return [fact for fact in facts if fact["id"] in references]

    # Short names matter in titles. In free text require more overlap and
    # skip incidental mentions of the platform itself.
    names = " ".join(ignore)
    keys = search_terms(query, width=2) - search_terms(names, width=2)
    values = search_terms(query, width=4) - search_terms(names, width=4) - {"vrchat"}
    if not keys and not values:
        return []
    matches = []
    for fact in facts:
        key_hits = keys & search_terms(str(fact["key"]), width=2)
        value_hits = values & search_terms(str(fact["value"]), width=4)
        if key_hits or value_hits:
            rank = (len(key_hits), len(value_hits), fact["updated_at"])
            matches.append((rank, fact))
    matches.sort(key=lambda item: item[0], reverse=True)
    return [fact for _, fact in matches]


@lru_cache(maxsize=8)
def recall_terms(query: str) -> tuple[str, ...]:
    return tuple(search_terms(query))


def recall_score(text: str, query: str) -> int:
    text = text.lower()
    tokens = None
    score = 0
    for term in recall_terms(query):
        if term not in text:
            continue
        if term.isascii():
            # A handle can touch Chinese punctuation or text, but must not
            # match part of a longer handle. Tokenize only on candidate hits.
            if tokens is None:
                tokens = _TERM_RE.findall(text)
            count = tokens.count(term)
        else:
            count = text.count(term)
        score += min(count, 2) * len(term)
    return score
