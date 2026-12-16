"""Character n-gram Naive Bayes language model.

Why character n-grams? Most words in real Hinglish text will not be in any
word list (spelling varies: "nahi", "nahin", "nhi", "nai"...). But the *shape*
of a word still carries a strong language signal: Hindi romanization has
clusters like "kh", "bh", "aa", "ii", endings like "-iye", "-enge", "-wala",
while English has "-tion", "-ing", "th", "wh", silent "e" and so on.

We pad each word with boundary markers (so "^ka$" differs from "ka" inside
"kaam"), extract all n-grams for n in 1..max_n, and train a multinomial Naive
Bayes classifier with add-k smoothing:

    log P(lang | word) ∝ log P(lang) + Σ_g count(g, word) · log P(g | lang)

This is the same classic idea as Cavnar & Trenkle (1994) n-gram language ID,
and it's a strong, explainable baseline for the trained model that comes later.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable


def char_ngrams(word: str, max_n: int = 4, min_n: int = 1) -> list[str]:
    padded = f"^{word.lower()}$"
    grams: list[str] = []
    for n in range(min_n, max_n + 1):
        grams.extend(padded[i : i + n] for i in range(len(padded) - n + 1))
    return grams


class CharNgramNB:
    def __init__(self, max_n: int = 4, k: float = 0.5, uniform_prior: bool = True):
        self.max_n = max_n
        self.k = k
        self.uniform_prior = uniform_prior
        self.counts: dict[str, Counter[str]] = {}
        self.totals: dict[str, int] = {}
        self.class_counts: Counter[str] = Counter()
        self.vocab: set[str] = set()

    def fit(self, words: Iterable[str], labels: Iterable[str]) -> CharNgramNB:
        for word, label in zip(words, labels, strict=True):
            grams = char_ngrams(word, self.max_n)
            self.counts.setdefault(label, Counter()).update(grams)
            self.class_counts[label] += 1
            self.vocab.update(grams)
        self.totals = {lab: sum(c.values()) for lab, c in self.counts.items()}
        return self

    @property
    def classes(self) -> list[str]:
        return sorted(self.counts)

    def log_scores(self, word: str) -> dict[str, float]:
        grams = char_ngrams(word, self.max_n)
        v = len(self.vocab) + 1
        n_docs = sum(self.class_counts.values())
        scores: dict[str, float] = {}
        for lab in self.classes:
            prior = 1 / len(self.classes) if self.uniform_prior else self.class_counts[lab] / n_docs
            denom = self.totals[lab] + self.k * v
            c = self.counts[lab]
            scores[lab] = math.log(prior) + sum(math.log((c[g] + self.k) / denom) for g in grams)
        return scores

    def predict_proba(self, word: str, temperature: float = 1.0) -> dict[str, float]:
        """Posterior P(lang | word). temperature > 1 softens over-confident NB outputs.

        Naive Bayes multiplies many correlated n-gram probabilities, so its raw
        posteriors are almost always ~0 or ~1. Dividing log scores by a
        temperature makes them usable as soft evidence in the sequence model.
        """
        scores = {lab: s / temperature for lab, s in self.log_scores(word).items()}
        m = max(scores.values())
        exps = {lab: math.exp(s - m) for lab, s in scores.items()}
        z = sum(exps.values())
        return {lab: e / z for lab, e in exps.items()}

    def predict(self, word: str) -> str:
        scores = self.log_scores(word)
        return max(scores, key=scores.get)
