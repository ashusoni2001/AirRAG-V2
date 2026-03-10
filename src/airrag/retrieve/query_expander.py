"""Query expansion: keyword stemming (zero-cost). Ported from OpenRAG."""

from __future__ import annotations

import re


class KeywordQueryExpander:
    """Lightweight query expansion using morphological stemming. Zero LLM cost."""

    _STOP_WORDS = frozenset(
        "a an the is was were be been being am are has had have do does did "
        "will would shall should may might can could of in on at to for with "
        "by from as into through during about between after before above below "
        "and or but not no nor so yet both either neither each every all any "
        "this that these those it its he she they them his her their what which "
        "who whom how when where why if then than too also very much more most "
        "i me my we our you your".split()
    )

    _SUFFIX_RULES = [
        (r"ying$", "y"), (r"ies$", "y"), (r"ied$", "y"),
        (r"ness$", ""), (r"ment$", ""), (r"tion$", "t"),
        (r"sion$", "d"), (r"ous$", ""),
        (r"ing$", ""), (r"ed$", ""), (r"er$", ""), (r"est$", ""),
        (r"ly$", ""), (r"s$", ""),
    ]

    def expand(self, query: str) -> list[str]:
        words = re.findall(r"[a-zA-Z]+", query.lower())
        content_words = [w for w in words if w not in self._STOP_WORDS and len(w) > 2]

        if not content_words:
            return [query]

        expanded_terms = set(content_words)
        for word in content_words:
            stem = self._stem(word)
            if stem and len(stem) > 2 and stem != word:
                expanded_terms.add(stem)

        keyword_query = " ".join(sorted(expanded_terms))
        if keyword_query.lower().strip() == query.lower().strip():
            return [query]

        return [query, keyword_query]

    def _stem(self, word: str) -> str:
        for pattern, replacement in self._SUFFIX_RULES:
            stemmed = re.sub(pattern, replacement, word)
            if stemmed != word and len(stemmed) > 2:
                return stemmed
        return word
