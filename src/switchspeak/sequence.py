"""Sequence decoding shared by every tagger: Viterbi and forward-backward.

Code-switching happens in *spans*: speakers stay in one language for a few
words, then switch. A first-order sequence model captures that with
transition scores (e.g. HI -> HI is more likely than HI -> EN). Both the
rule-based baseline (an HMM) and the trained perceptron (a linear-chain
model) decode with the same two functions below.

Everything is in log space. ``emissions[t][label]`` is the score of
``label`` at position t; ``transitions[(a, b)]`` is the score of moving from
label a to label b. Missing transitions score 0.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

Emissions = Sequence[Mapping[str, float]]
Transitions = Mapping[tuple[str, str], float]


def _logsumexp(xs: Sequence[float]) -> float:
    m = max(xs)
    if m == -math.inf:
        return m
    return m + math.log(sum(math.exp(x - m) for x in xs))


def viterbi(emissions: Emissions, transitions: Transitions, labels: Sequence[str]) -> list[str]:
    """Highest-scoring label sequence. O(n * |labels|^2)."""
    if not emissions:
        return []
    best = [{y: emissions[0][y] + transitions.get(("<s>", y), 0.0) for y in labels}]
    back: list[dict[str, str]] = [{}]
    for t in range(1, len(emissions)):
        scores, ptr = {}, {}
        for y in labels:
            prev = max(labels, key=lambda p: best[-1][p] + transitions.get((p, y), 0.0))
            scores[y] = best[-1][prev] + transitions.get((prev, y), 0.0) + emissions[t][y]
            ptr[y] = prev
        best.append(scores)
        back.append(ptr)
    path = [max(labels, key=lambda y: best[-1][y])]
    for t in range(len(emissions) - 1, 0, -1):
        path.append(back[t][path[-1]])
    path.reverse()
    return path


def marginals(emissions: Emissions, transitions: Transitions, labels: Sequence[str]) -> list[dict[str, float]]:
    """P(label at t | whole sentence) via forward-backward.

    Used as the per-word confidence score: it says how sure the model is
    about a word *after* taking its neighbours into account.
    """
    n = len(emissions)
    if n == 0:
        return []
    tr = lambda a, b: transitions.get((a, b), 0.0)
    fwd = [{y: emissions[0][y] + tr("<s>", y) for y in labels}]
    for t in range(1, n):
        fwd.append({y: emissions[t][y] + _logsumexp([fwd[-1][p] + tr(p, y) for p in labels]) for y in labels})
    bwd = [{y: 0.0 for y in labels}]
    for t in range(n - 2, -1, -1):
        bwd.insert(0, {y: _logsumexp([tr(y, q) + emissions[t + 1][q] + bwd[0][q] for q in labels]) for y in labels})
    out = []
    for t in range(n):
        joint = {y: fwd[t][y] + bwd[t][y] for y in labels}
        z = _logsumexp(list(joint.values()))
        out.append({y: math.exp(v - z) for y, v in joint.items()})
    return out
