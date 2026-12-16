"""Shared types for all taggers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from .labels import Label
from .tokenize import tokenize


@dataclass
class TaggedToken:
    text: str
    label: Label | str  # str only for non-Hinglish language pairs, e.g. 'es'
    confidence: float
    # Which component decided: symbol | devanagari | gazetteer | capitalized |
    # lexicon | ngram | context | model | <backend name>
    reason: str

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "label": str(self.label),
            "confidence": round(self.confidence, 3),
            "reason": self.reason,
        }


class Tagger(ABC):
    """Anything that turns a sentence into labelled tokens."""

    name: str = "tagger"

    @abstractmethod
    def tag_tokens(self, tokens: list[str]) -> list[TaggedToken]:
        """Tag pre-tokenized text (used for evaluation on gold tokenization)."""

    def tag(self, text: str) -> list[TaggedToken]:
        """Tokenize raw text, then tag it."""
        return self.tag_tokens(tokenize(text))
