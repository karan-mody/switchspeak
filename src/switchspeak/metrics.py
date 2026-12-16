"""Evaluation metrics for token-level tagging.

* **Accuracy**: share of tokens with the right label.
* **Per-label precision / recall / F1**: important because the classes are
  imbalanced. A tagger that always says HI can still get decent accuracy.
* **Macro F1**: unweighted mean of per-label F1 (every label counts equally).
* **Weighted F1**: per-label F1 weighted by label frequency (LinCE's LID metric).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field


@dataclass
class Report:
    n_tokens: int
    accuracy: float
    per_label: dict[str, dict[str, float]]
    macro_f1: float
    weighted_f1: float
    confusion: dict[str, Counter] = field(repr=False)

    def to_dict(self) -> dict:
        return {
            "n_tokens": self.n_tokens,
            "accuracy": round(self.accuracy, 4),
            "macro_f1": round(self.macro_f1, 4),
            "weighted_f1": round(self.weighted_f1, 4),
            "per_label": {k: {m: round(v, 4) for m, v in d.items()} for k, d in self.per_label.items()},
            "confusion": {g: dict(c) for g, c in self.confusion.items()},
        }

    def format(self) -> str:
        lines = [
            f"tokens       {self.n_tokens}",
            f"accuracy     {self.accuracy:.4f}",
            f"macro F1     {self.macro_f1:.4f}",
            f"weighted F1  {self.weighted_f1:.4f}",
            "",
            f"{'label':<7}{'prec':>8}{'recall':>8}{'F1':>8}{'support':>9}",
        ]
        for lab, d in self.per_label.items():
            lines.append(f"{lab:<7}{d['precision']:>8.4f}{d['recall']:>8.4f}{d['f1']:>8.4f}{int(d['support']):>9}")
        labels = list(self.per_label)
        lines += ["", "confusion (rows = gold, cols = predicted)", " " * 7 + "".join(f"{p:>7}" for p in labels)]
        for g in labels:
            lines.append(f"{g:<7}" + "".join(f"{self.confusion.get(g, Counter())[p]:>7}" for p in labels))
        return "\n".join(lines)


def evaluate(gold: Iterable[Sequence[str]], pred: Iterable[Sequence[str]]) -> Report:
    confusion: dict[str, Counter] = {}
    n = correct = 0
    for gs, ps in zip(gold, pred, strict=True):
        if len(gs) != len(ps):
            raise ValueError("gold and predicted sentences differ in length")
        for g, p in zip(gs, ps):
            confusion.setdefault(g, Counter())[p] += 1
            n += 1
            correct += g == p
    labels = sorted(set(confusion) | {p for c in confusion.values() for p in c})
    per_label = {}
    for lab in labels:
        tp = confusion.get(lab, Counter())[lab]
        support = sum(confusion.get(lab, Counter()).values())
        predicted = sum(c[lab] for c in confusion.values())
        prec = tp / predicted if predicted else 0.0
        rec = tp / support if support else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_label[lab] = {"precision": prec, "recall": rec, "f1": f1, "support": support}
    gold_labels = [lab for lab in labels if per_label[lab]["support"]]
    macro = sum(per_label[lab]["f1"] for lab in gold_labels) / len(gold_labels) if gold_labels else 0.0
    weighted = sum(per_label[lab]["f1"] * per_label[lab]["support"] for lab in labels) / n if n else 0.0
    return Report(n, correct / n if n else 0.0, per_label, macro, weighted, confusion)
