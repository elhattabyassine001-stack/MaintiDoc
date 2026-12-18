"""Okapi BM25 over accent-folded tokens (no external dependency)."""

from __future__ import annotations

import math
from collections import Counter

from .text import tokens


class BM25:
    def __init__(self, documents: dict[str, str], *, k1: float = 1.4, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.ids = list(documents)
        self.term_freqs = [Counter(tokens(documents[i])) for i in self.ids]
        self.lengths = [sum(tf.values()) for tf in self.term_freqs]
        self.avg_length = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        df: Counter[str] = Counter()
        for tf in self.term_freqs:
            df.update(tf.keys())
        n = len(self.ids)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, limit: int = 20) -> list[tuple[str, float]]:
        terms = [t for t in tokens(query) if t in self.idf]
        if not terms:
            return []
        scores = []
        for index, tf in enumerate(self.term_freqs):
            score = 0.0
            norm = self.k1 * (1 - self.b + self.b * self.lengths[index] / (self.avg_length or 1))
            for term in terms:
                freq = tf.get(term, 0)
                if freq:
                    score += self.idf[term] * freq * (self.k1 + 1) / (freq + norm)
            if score > 0:
                scores.append((self.ids[index], score))
        scores.sort(key=lambda item: -item[1])
        return scores[:limit]
