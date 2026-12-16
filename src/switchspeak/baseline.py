"""The rule-based baseline tagger (no training data needed).

Pipeline for one sentence:

1. **Symbols**: punctuation, numbers, emoji, URLs, @mentions, #hashtags -> OTHER.
2. **Script**: any Devanagari word -> HI (near-certain evidence).
3. **Named entities**: gazetteer hits, or capitalized out-of-vocabulary words
   that are not sentence-initial -> NE.
4. **Emission scores** for the remaining Latin-script words: an estimate of
   P(HI | word) that blends the lexicon prior (if the word is in a word list)
   with the character n-gram model (always available, even for unseen words).
5. **Context smoothing**: a 2-state HMM (EN, HI) where staying in the same
   language is more likely than switching, decoded with Viterbi. Confident
   neighbours fix ambiguous words: "main" in "main ghar ja raha hoon" is
   Hindi ("I"), but in "the main problem is" it is English.

Tokens decided in steps 1 and 3 are language-neutral, so they are skipped by
the HMM chain rather than breaking it.
"""

from __future__ import annotations

import math

from .base import TaggedToken, Tagger
from .labels import Label
from .lexicon import Lexicon, default_lexicon
from .ngram import CharNgramNB
from .sequence import marginals, viterbi
from .tokenize import Script, detect_script, is_word

SENTENCE_END = {".", "!", "?", "।", "…"}
_LANGS = ("EN", "HI")


class BaselineTagger(Tagger):
    name = "baseline"

    def __init__(
        self,
        lexicon: Lexicon | None = None,
        # Defaults tuned by grid search on LinCE *train* (scripts/tune_baseline.py).
        switch_prob: float = 0.25,
        lexicon_weight: float = 0.9,
        ngram_temperature: float = 12.0,
        max_n: int = 4,
    ):
        self.lexicon = lexicon or default_lexicon()
        self.switch_prob = switch_prob
        self.lexicon_weight = lexicon_weight
        self.ngram_temperature = ngram_temperature
        self.ngram = self._train_ngram(max_n)
        stay, switch = math.log(1 - switch_prob), math.log(switch_prob)
        self.transitions = {(a, b): (stay if a == b else switch) for a in _LANGS for b in _LANGS}

    def _train_ngram(self, max_n: int) -> CharNgramNB:
        """Train the char n-gram model on the word lists themselves.

        Ambiguous words (in both lists) are left out so they don't blur the signal.
        """
        lex = self.lexicon
        amb = set(lex.ambiguous_priors) | (lex.english & lex.hindi)
        hi = sorted(lex.hindi - amb)
        en = sorted(lex.english - amb)
        return CharNgramNB(max_n=max_n).fit(hi + en, ["HI"] * len(hi) + ["EN"] * len(en))

    def hindi_probability(self, word: str) -> tuple[float, str]:
        """P(HI | word) from word-level evidence only, and which source produced it."""
        ng = self.ngram.predict_proba(word, temperature=self.ngram_temperature)["HI"]
        prior = self.lexicon.hindi_prior(word)
        if prior is None:
            p, source = ng, "ngram"
        else:
            p, source = self.lexicon_weight * prior + (1 - self.lexicon_weight) * ng, "lexicon"
        return min(max(p, 0.01), 0.99), source

    def named_entity_reason(self, token: str, sentence_initial: bool) -> str | None:
        low = token.lower()
        known = low in self.lexicon.english or low in self.lexicon.hindi
        if low in self.lexicon.named_entities and (token[:1].isupper() or not known):
            return "gazetteer"
        if token[:1].isupper() and not sentence_initial and not known and not token.isupper():
            return "capitalized"
        return None

    def tag_tokens(self, tokens: list[str]) -> list[TaggedToken]:
        out: list[TaggedToken | None] = [None] * len(tokens)
        chain: list[tuple[int, float, str]] = []  # (token index, P(HI), source)

        sentence_initial = True
        for i, tok in enumerate(tokens):
            if not is_word(tok):
                out[i] = TaggedToken(tok, Label.OTHER, 1.0, "symbol")
                sentence_initial = sentence_initial or tok in SENTENCE_END
                continue
            if detect_script(tok) is Script.DEVANAGARI:
                chain.append((i, 0.999, "devanagari"))
            elif ne_reason := self.named_entity_reason(tok, sentence_initial):
                out[i] = TaggedToken(tok, Label.NE, 0.7 if ne_reason == "capitalized" else 0.9, ne_reason)
            else:
                p, source = self.hindi_probability(tok)
                chain.append((i, p, source))
            sentence_initial = False

        if chain:
            # "Hybrid" HMM: plug word-level posteriors in as emission scores.
            emissions = [{"HI": math.log(p), "EN": math.log(1 - p)} for _, p, _ in chain]
            path = viterbi(emissions, self.transitions, _LANGS)
            post = marginals(emissions, self.transitions, _LANGS)
            for (i, p_hi, source), lab, m in zip(chain, path, post):
                word_choice = "HI" if p_hi >= 0.5 else "EN"
                reason = source if lab == word_choice else "context"
                out[i] = TaggedToken(tokens[i], Label(lab), m[lab], reason)
        return [t for t in out if t is not None]
