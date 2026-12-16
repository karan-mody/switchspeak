from __future__ import annotations

import os
from typing import Protocol, runtime_checkable


@runtime_checkable
class WordScorer(Protocol):
    """Scores a single word against a set of candidate languages (ISO 639-1 codes)."""

    name: str

    def probs(self, word: str, candidates: tuple[str, ...]) -> dict[str, float]:
        """Return P(lang | word) for each candidate, summing to 1."""
        ...


class LangidScorer:
    name = "langid"

    def __init__(self):
        try:
            from langid.langid import LanguageIdentifier, model
        except ImportError as e:  # pragma: no cover - depends on optional extra
            raise ImportError("Install the langid backend: pip install 'switchspeak[langid]'") from e
        self._ident = LanguageIdentifier.from_modelstring(model, norm_probs=True)
        self._restricted: tuple[str, ...] | None = None

    def probs(self, word: str, candidates: tuple[str, ...]) -> dict[str, float]:
        if self._restricted != candidates:
            self._ident.set_languages(list(candidates))
            self._restricted = candidates
        ranked = dict(self._ident.rank(word))
        z = sum(ranked.get(c, 0.0) for c in candidates) or 1.0
        return {c: ranked.get(c, 0.0) / z for c in candidates}


class FastTextScorer:
    name = "fasttext"

    def __init__(self, model_path: str | None = None):
        try:
            import fasttext
        except ImportError as e:  # pragma: no cover - depends on optional extra
            raise ImportError("Install the fastText backend: pip install 'switchspeak[fasttext]'") from e
        model_path = model_path or os.environ.get("SWITCHSPEAK_FASTTEXT_MODEL", "lid.176.ftz")
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"fastText model not found at {model_path!r}. Download lid.176.ftz from "
                "https://fasttext.cc/docs/en/language-identification.html and set "
                "SWITCHSPEAK_FASTTEXT_MODEL to its path."
            )
        self._model = fasttext.load_model(model_path)

    def probs(self, word: str, candidates: tuple[str, ...]) -> dict[str, float]:
        labels, scores = self._model.predict(word.replace("\n", " "), k=-1, threshold=0.0)
        found = {lab.removeprefix("__label__"): float(s) for lab, s in zip(labels, scores)}
        raw = {c: found.get(c, 0.0) + 1e-6 for c in candidates}
        z = sum(raw.values())
        return {c: v / z for c, v in raw.items()}


def get_scorer(name: str, **kwargs) -> WordScorer:
    if name == "langid":
        return LangidScorer()
    if name == "fasttext":
        return FastTextScorer(**kwargs)
    raise ValueError(f"Unknown backend {name!r}; choose 'langid' or 'fasttext'")
