import pytest

from switchspeak.backends import PairTagger
from switchspeak.labels import Label


class FakeScorer:
    """Pretends every word ending in 'o' is in the second language of the pair."""

    name = "fake"

    def probs(self, word, candidates):
        b = 0.9 if word.lower().endswith("o") else 0.1
        return {candidates[1]: b, candidates[0]: 1 - b}


def test_pair_tagger_uses_scorer_and_rules():
    out = [(t.text, t.label) for t in PairTagger(FakeScorer(), "en", "es").tag("Yo quiero the book , Maria")]
    d = dict(out)
    assert d["quiero"] == "es" and d["book"] == "en" and d[","] is Label.OTHER and d["Maria"] is Label.NE


def test_pair_tagger_maps_en_hi_to_labels():
    out = PairTagger(FakeScorer(), "en", "hi").tag("hello")
    assert out[0].label in (Label.EN, Label.HI)


def test_langid_backend_if_installed():
    pytest.importorskip("langid")
    from switchspeak.backends import get_scorer

    # Single words are hard for langid (that is the point of this project), so use a phrase.
    p = get_scorer("langid").probs("bonjour tout le monde", ("en", "fr"))
    assert p["fr"] > p["en"] and abs(sum(p.values()) - 1) < 1e-6


def test_unknown_backend():
    from switchspeak.backends import get_scorer

    with pytest.raises(ValueError):
        get_scorer("nope")
