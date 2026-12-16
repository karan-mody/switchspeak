"""A structured (linear-chain) averaged perceptron, written from scratch.

This is the trained model. It is the same family as a CRF: a linear score for
every (feature, label) pair plus a score for every label transition, decoded
with Viterbi. The difference is the learning rule, which is very simple:

    for each training sentence:
        predict the best label sequence with the current weights
        if it is wrong:
            add 1 to the weights of the gold features/transitions
            subtract 1 from the weights of the predicted ones

**Averaging** (returning the average of the weights over all updates rather
than the final weights) makes this much more stable and is what makes the
perceptron competitive with CRFs (Collins, 2002).

Pure Python, no numpy: training on ~100k tokens takes a minute or two, and
the model runs anywhere, including in a browser via Pyodide.
"""

from __future__ import annotations

import gzip
import json
import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from .sequence import marginals, viterbi


class StructuredPerceptron:
    def __init__(self, labels: Sequence[str]):
        self.labels = list(labels)
        self.weights: dict[str, dict[str, float]] = {}
        self.transitions: dict[tuple[str, str], float] = {}
        # Bookkeeping for lazy weight averaging.
        self._totals: dict[tuple, float] = defaultdict(float)
        self._stamps: dict[tuple, int] = defaultdict(int)
        self._step = 0

    # ---------------------------------------------------------------- scoring
    def emissions(self, sentence_feats: list[list[str]]) -> list[dict[str, float]]:
        out = []
        w = self.weights
        for feats in sentence_feats:
            scores = dict.fromkeys(self.labels, 0.0)
            for f in feats:
                fw = w.get(f)
                if fw:
                    for lab, v in fw.items():
                        scores[lab] += v
            out.append(scores)
        return out

    def predict(self, sentence_feats: list[list[str]]) -> list[str]:
        return viterbi(self.emissions(sentence_feats), self.transitions, self.labels)

    def predict_with_confidence(self, sentence_feats: list[list[str]]) -> tuple[list[str], list[float]]:
        em = self.emissions(sentence_feats)
        path = viterbi(em, self.transitions, self.labels)
        post = marginals(em, self.transitions, self.labels)
        return path, [p[y] for p, y in zip(post, path)]

    # --------------------------------------------------------------- training
    def _bump(self, key: tuple, delta: float) -> None:
        """Update one weight, keeping a running total for averaging."""
        kind, a, b = key
        if kind == "f":
            cur = self.weights.setdefault(a, {}).get(b, 0.0)
        else:
            cur = self.transitions.get((a, b), 0.0)
        self._totals[key] += (self._step - self._stamps[key]) * cur
        self._stamps[key] = self._step
        if kind == "f":
            self.weights[a][b] = cur + delta
        else:
            self.transitions[(a, b)] = cur + delta

    def update(self, feats: list[list[str]], gold: list[str], pred: list[str]) -> None:
        self._step += 1
        for t, (g, p) in enumerate(zip(gold, pred)):
            if g != p:
                for f in feats[t]:
                    self._bump(("f", f, g), 1.0)
                    self._bump(("f", f, p), -1.0)
            g_prev = gold[t - 1] if t else "<s>"
            p_prev = pred[t - 1] if t else "<s>"
            if (g_prev, g) != (p_prev, p):
                self._bump(("t", g_prev, g), 1.0)
                self._bump(("t", p_prev, p), -1.0)

    def fit(
        self,
        data: list[tuple[list[list[str]], list[str]]],
        epochs: int = 8,
        seed: int = 0,
        verbose: bool = False,
        on_epoch=None,
    ):
        """Train, then average. ``on_epoch(epoch, averaged_copy)`` is called after each epoch."""
        rng = random.Random(seed)
        data = list(data)
        for epoch in range(epochs):
            rng.shuffle(data)
            errors = total = 0
            for feats, gold in data:
                pred = self.predict(feats)
                if pred != gold:
                    self.update(feats, gold, pred)
                else:
                    self._step += 1
                errors += sum(g != p for g, p in zip(gold, pred))
                total += len(gold)
            if verbose:
                print(f"  epoch {epoch + 1}/{epochs}: train token error {errors / total:.4f}")
            if on_epoch is not None:
                on_epoch(epoch + 1, self.averaged_copy())
        self.average()
        return self

    def averaged_copy(self) -> StructuredPerceptron:
        """A new model holding the current averaged weights (training state untouched)."""
        step = max(self._step, 1)
        out = StructuredPerceptron(self.labels)
        out.weights = {f: dict(fw) for f, fw in self.weights.items()}
        out.transitions = dict(self.transitions)
        for key, total in self._totals.items():
            kind, a, b = key
            cur = self.weights[a][b] if kind == "f" else self.transitions[(a, b)]
            avg = (total + (self._step - self._stamps[key]) * cur) / step
            if kind == "f":
                out.weights[a][b] = avg
            else:
                out.transitions[(a, b)] = avg
        return out

    def average(self) -> None:
        """Replace each weight by its average over all training steps."""
        avg = self.averaged_copy()
        self.weights, self.transitions = avg.weights, avg.transitions
        self._totals.clear()
        self._stamps.clear()

    # -------------------------------------------------------------- save/load
    def prune(self, threshold: float = 1e-3) -> None:
        """Drop near-zero weights to keep the saved model small."""
        for f in list(self.weights):
            kept = {lab: v for lab, v in self.weights[f].items() if abs(v) >= threshold}
            if kept:
                self.weights[f] = kept
            else:
                del self.weights[f]

    def save(self, path: str | Path, meta: dict | None = None) -> None:
        payload = {
            "labels": self.labels,
            "weights": {f: {lab: round(v, 4) for lab, v in fw.items()} for f, fw in self.weights.items()},
            "transitions": [[a, b, round(v, 4)] for (a, b), v in self.transitions.items()],
            "meta": meta or {},
        }
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def load(cls, path_or_file) -> tuple[StructuredPerceptron, dict]:
        with gzip.open(path_or_file, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        model = cls(payload["labels"])
        model.weights = payload["weights"]
        model.transitions = {(a, b): v for a, b, v in payload["transitions"]}
        return model, payload.get("meta", {})
