"""Three small retrievers. No dependencies.

BM25Retriever   - classic keyword ranking.
NgramRetriever  - TF-IDF over character trigrams. It is a TOY stand-in for an
                  embedding model: it survives typos and word endings, but it
                  knows nothing about meaning. A real embedding model would
                  behave differently.
rrf_fuse        - Reciprocal Rank Fusion of ranked lists.
"""
import math
from collections import Counter

from .text import char_ngrams, tokens


class BM25Retriever:
    def __init__(self, docs: dict[str, str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.ids = list(docs)
        self.tf = {i: Counter(tokens(t)) for i, t in docs.items()}
        self.len = {i: sum(c.values()) for i, c in self.tf.items()}
        self.avg = sum(self.len.values()) / max(len(self.len), 1)
        df = Counter(w for c in self.tf.values() for w in c)
        n = len(self.ids)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def search(self, query: str, k: int = 10) -> list[str]:
        q = tokens(query)
        scores = {}
        for i in self.ids:
            s = 0.0
            for w in q:
                f = self.tf[i].get(w, 0)
                if f:
                    norm = f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
                    s += self.idf[w] * f * (self.k1 + 1) / norm
            scores[i] = s
        return _top(scores, k)


class NgramRetriever:
    def __init__(self, docs: dict[str, str]):
        self.ids = list(docs)
        grams = {i: Counter(char_ngrams(t)) for i, t in docs.items()}
        df = Counter(g for c in grams.values() for g in c)
        n = len(self.ids)
        self.idf = {g: math.log(1 + n / d) for g, d in df.items()}
        self.vec = {i: self._weigh(c) for i, c in grams.items()}

    def _weigh(self, counts: Counter) -> dict[str, float]:
        v = {g: (1 + math.log(c)) * self.idf.get(g, 0.0) for g, c in counts.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {g: x / norm for g, x in v.items()}

    def search(self, query: str, k: int = 10) -> list[str]:
        q = self._weigh(Counter(char_ngrams(query)))
        scores = {i: sum(w * v.get(g, 0.0) for g, w in q.items()) for i, v in self.vec.items()}
        return _top(scores, k)


def rrf_fuse(rankings: list[list[str]], k: int = 10, c: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for pos, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (c + pos)
    return _top(scores, k)


def _top(scores: dict[str, float], k: int) -> list[str]:
    # Ties break by id so results are deterministic. Zero-score docs are dropped.
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [i for i, s in ranked if s > 0][:k]
