"""A code-switch tagger for any language pair, built on a pretrained scorer."""

from __future__ import annotations

import math

from ..base import TaggedToken, Tagger
from ..baseline import SENTENCE_END
from ..labels import Label
from ..sequence import marginals, viterbi
from ..tokenize import is_word
from .base import WordScorer


class PairTagger(Tagger):
    """Label each word as language A, language B, NE or OTHER.

    Output labels are the language codes themselves (e.g. "en", "es"), mapped
    to the 4-label scheme by the caller if needed. ``Label.EN``/``Label.HI``
    are used when the pair is ("en", "hi") so results compare directly with
    the Hinglish taggers.
    """

    def __init__(self, scorer: WordScorer, lang_a: str = "en", lang_b: str = "hi", switch_prob: float = 0.15):
        self.scorer = scorer
        self.langs = (lang_a, lang_b)
        self.name = f"{scorer.name}:{lang_a}-{lang_b}"
        stay, switch = math.log(1 - switch_prob), math.log(switch_prob)
        self.transitions = {(a, b): (stay if a == b else switch) for a in self.langs for b in self.langs}

    def _label(self, lang: str) -> Label | str:
        if set(self.langs) == {"en", "hi"}:
            return Label.EN if lang == "en" else Label.HI
        return lang

    def tag_tokens(self, tokens: list[str]) -> list[TaggedToken]:
        out: list[TaggedToken | None] = [None] * len(tokens)
        chain: list[tuple[int, dict[str, float]]] = []
        sentence_initial = True
        for i, tok in enumerate(tokens):
            if not is_word(tok):
                out[i] = TaggedToken(tok, Label.OTHER, 1.0, "symbol")
                sentence_initial = sentence_initial or tok in SENTENCE_END
                continue
            # A pretrained LID model has no notion of names; use capitalization.
            if tok[:1].isupper() and not sentence_initial and not tok.isupper() and len(tok) > 1:
                out[i] = TaggedToken(tok, Label.NE, 0.6, "capitalized")
            else:
                p = self.scorer.probs(tok, self.langs)
                chain.append((i, {k: math.log(min(max(v, 1e-4), 1 - 1e-4)) for k, v in p.items()}))
            sentence_initial = False
        if chain:
            em = [e for _, e in chain]
            path = viterbi(em, self.transitions, self.langs)
            post = marginals(em, self.transitions, self.langs)
            for (i, _), lang, m in zip(chain, path, post):
                out[i] = TaggedToken(tokens[i], self._label(lang), m[lang], self.scorer.name)
        return [t for t in out if t is not None]
