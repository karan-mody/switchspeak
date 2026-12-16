"""Word lists bundled with the package, plus a small API to query them."""

from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources


def _read_words(name: str) -> list[str]:
    text = resources.files("switchspeak.resources").joinpath(name).read_text(encoding="utf-8")
    words: list[str] = []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            words.extend(w.lower() for w in line.split())
    return words


def _read_priors(name: str) -> dict[str, float]:
    text = resources.files("switchspeak.resources").joinpath(name).read_text(encoding="utf-8")
    priors: dict[str, float] = {}
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            word, p = line.split()
            priors[word.lower()] = float(p)
    return priors


@dataclass
class Lexicon:
    english: set[str] = field(default_factory=set)
    hindi: set[str] = field(default_factory=set)
    named_entities: set[str] = field(default_factory=set)
    # P(HI | word) for words that are valid in both languages.
    ambiguous_priors: dict[str, float] = field(default_factory=dict)

    def hindi_prior(self, word: str) -> float | None:
        """Lexicon-based estimate of P(HI | word), or None if the word is unknown.

        * Only in the Hindi list  -> high
        * Only in the English list -> low
        * In both -> the hand-set prior from ambiguous.txt (default 0.5)
        """
        w = word.lower()
        in_hi, in_en = w in self.hindi, w in self.english
        if w in self.ambiguous_priors:
            return self.ambiguous_priors[w]
        if in_hi and in_en:
            return 0.5
        if in_hi:
            return 0.95
        if in_en:
            return 0.05
        return None


@lru_cache(maxsize=1)
def default_lexicon() -> Lexicon:
    return Lexicon(
        english=set(_read_words("en_words.txt")),
        hindi=set(_read_words("hi_roman.txt")),
        named_entities=set(_read_words("named_entities.txt")),
        ambiguous_priors=_read_priors("ambiguous.txt"),
    )
