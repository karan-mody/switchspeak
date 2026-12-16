"""Feature extraction for the trained tagger.

Each token becomes a list of string features, e.g. ``"suf3=ega"`` or
``"next=hai"``. A linear model learns one weight per (feature, label) pair,
so every feature here is a hypothesis about what signals language:

* **The word itself** and its lowercase form (memorizes frequent words).
* **Character n-grams and affixes**: spelling patterns of romanized Hindi
  ("-enge", "kh", "aa") vs English ("-tion", "th", "-ly"). Handles spelling
  variants never seen in training.
* **Word shape and script**: capitalization (named entities), digits,
  punctuation, emoji, Devanagari.
* **Lexicon evidence**: membership in the bundled word lists, and the
  baseline's P(HI|word) bucketed into bins. This "stacks" the hand-built
  knowledge underneath the learned model.
* **Context**: the previous and next words. Many short words ("to", "me",
  "main", "do") are only decidable from their neighbours.
"""

from __future__ import annotations

import unicodedata

from .lexicon import Lexicon
from .ngram import CharNgramNB
from .tokenize import Script, detect_script


def word_shape(token: str) -> str:
    """Compress a token into a shape like 'Xxxx', 'dd', 'x'x', '#', '@', 'emoji'."""
    if token.startswith(("http", "www.")):
        return "url"
    if token.startswith("@") and len(token) > 1:
        return "@"
    if token.startswith("#") and len(token) > 1:
        return "#"
    out = []
    for ch in token:
        if ch.isupper():
            c = "X"
        elif ch.isalpha():
            c = "x"
        elif ch.isdigit():
            c = "d"
        elif unicodedata.category(ch).startswith("S"):
            c = "S"  # symbols, incl. most emoji
        elif unicodedata.category(ch).startswith("M"):
            continue
        else:
            c = ch
        if not out or out[-1] != c:
            out.append(c)
    return "".join(out)[:6]


class FeatureExtractor:
    def __init__(
        self,
        lexicon: Lexicon,
        ngram: CharNgramNB | None = None,
        ngram_temperature: float = 3.0,
        use_lexicon: bool = True,
        use_context: bool = True,
    ):
        """``use_lexicon`` / ``use_context`` switch feature groups off for ablation studies."""
        self.lexicon = lexicon
        self.ngram = ngram if use_lexicon else None
        self.ngram_temperature = ngram_temperature
        self.use_lexicon = use_lexicon
        self.use_context = use_context
        self._cache: dict[str, list[str]] = {}

    def token_features(self, token: str) -> list[str]:
        """Features that depend only on the token itself (cached)."""
        cached = self._cache.get(token)
        if cached is not None:
            return cached
        low = token.lower()
        script = detect_script(token)
        f = [
            "bias",
            f"w={low}",
            f"shape={word_shape(token)}",
            f"script={script.value}",
            f"len={min(len(low), 8)}",
        ]
        if token[:1].isupper():
            f.append("title")
        if script is Script.LATIN:
            padded = f"^{low}$"
            for n in (2, 3, 4):
                f.extend(f"g{n}={padded[i:i + n]}" for i in range(len(padded) - n + 1))
            for k in (1, 2, 3, 4):
                if len(low) > k:
                    f.append(f"pre{k}={low[:k]}")
                    f.append(f"suf{k}={low[-k:]}")
        if script is Script.LATIN and self.use_lexicon:
            lex = self.lexicon
            if low in lex.english:
                f.append("in_en")
            if low in lex.hindi:
                f.append("in_hi")
            if low in lex.named_entities:
                f.append("in_ne")
            prior = lex.hindi_prior(low)
            f.append(f"lexprior={'none' if prior is None else round(prior, 1)}")
            if self.ngram is not None:
                p = self.ngram.predict_proba(low, temperature=self.ngram_temperature)["HI"]
                f.append(f"ngram_hi={round(p, 1)}")
        if len(self._cache) < 200_000:
            self._cache[token] = f
        return f

    def _summary(self, token: str) -> list[str]:
        """Short description of a neighbouring token."""
        low = token.lower()
        tags = [f"w={low}", f"shape={word_shape(token)}"]
        if not self.use_lexicon:
            return tags
        prior = self.lexicon.hindi_prior(low)
        tags.append(f"lex={'none' if prior is None else ('hi' if prior > 0.6 else 'en' if prior < 0.4 else 'amb')}")
        return tags

    def sentence_features(self, tokens: list[str]) -> list[list[str]]:
        feats = []
        n = len(tokens)
        for i, tok in enumerate(tokens):
            f = list(self.token_features(tok))
            if not self.use_context:
                feats.append(f)
                continue
            if i == 0:
                f.append("BOS")
            else:
                f.extend(f"prev_{s}" for s in self._summary(tokens[i - 1]))
            if i == n - 1:
                f.append("EOS")
            else:
                f.extend(f"next_{s}" for s in self._summary(tokens[i + 1]))
            if i > 1:
                f.append(f"prev2_w={tokens[i - 2].lower()}")
            if i < n - 2:
                f.append(f"next2_w={tokens[i + 2].lower()}")
            feats.append(f)
        return feats
