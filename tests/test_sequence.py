import itertools
import math

from switchspeak.sequence import marginals, viterbi

LABELS = ("A", "B")
EM = [{"A": -0.1, "B": -2.0}, {"A": -1.5, "B": -0.3}, {"A": -0.2, "B": -1.9}, {"A": -1.0, "B": -1.1}]
TR = {("A", "A"): -0.2, ("A", "B"): -1.8, ("B", "A"): -1.8, ("B", "B"): -0.2}


def score(path):
    s = EM[0][path[0]]
    for t in range(1, len(path)):
        s += TR[(path[t - 1], path[t])] + EM[t][path[t]]
    return s


def test_viterbi_matches_brute_force():
    best = max(itertools.product(LABELS, repeat=len(EM)), key=score)
    assert viterbi(EM, TR, LABELS) == list(best)


def test_marginals_match_brute_force():
    paths = list(itertools.product(LABELS, repeat=len(EM)))
    z = sum(math.exp(score(p)) for p in paths)
    m = marginals(EM, TR, LABELS)
    for t in range(len(EM)):
        expected = sum(math.exp(score(p)) for p in paths if p[t] == "A") / z
        assert abs(m[t]["A"] - expected) < 1e-9
        assert abs(sum(m[t].values()) - 1) < 1e-9


def test_empty():
    assert viterbi([], TR, LABELS) == []
    assert marginals([], TR, LABELS) == []
