"""BM25: score chunks against a query."""
import math
from collections import Counter


class BM25:
    """Simple BM25 index kept in plain dictionaries."""

    def __init__(self, docs: list[list[str]],
                 k1: float = 1.5, b: float = 0.75) -> None:
        """Count the words of every document."""
        self.k1 = k1
        self.b = b
        self.counts = [Counter(doc) for doc in docs]
        self.lengths = [len(doc) for doc in docs]
        self.avg_len = sum(self.lengths) / max(len(docs), 1)
        self.df: Counter[str] = Counter()
        for count in self.counts:
            self.df.update(count.keys())

    def idf(self, word: str) -> float:
        """Rarity of a word: rare words weigh more."""
        n = self.df[word]
        total = len(self.counts)
        return math.log((total - n + 0.5) / (n + 0.5) + 1)

    def score(self, query: list[str]) -> list[float]:
        """Return the BM25 score of every document for the query."""
        scores = [0.0] * len(self.counts)
        for word in set(query):
            idf = self.idf(word)
            for i, count in enumerate(self.counts):
                tf = count[word]
                if tf == 0:
                    continue
                norm = 1 - self.b + self.b * self.lengths[i] / self.avg_len
                scores[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return scores
