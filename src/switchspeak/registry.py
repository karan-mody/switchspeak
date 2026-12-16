"""Build taggers by name: 'default', 'perceptron', 'baseline', 'langid', 'fasttext'."""

from __future__ import annotations

from functools import lru_cache

from .base import Tagger

MODELS = ("default", "perceptron", "baseline", "langid", "fasttext")


def load_tagger(name: str = "default", lang_a: str = "en", lang_b: str = "hi", **kwargs) -> Tagger:
    if name in ("default", "perceptron"):
        from .trained import PerceptronTagger

        try:
            return PerceptronTagger.load(kwargs.get("model_path"))
        except FileNotFoundError:
            if name == "perceptron":
                raise
            name = "baseline"  # no trained model bundled: fall back
    if name == "baseline":
        from .baseline import BaselineTagger

        return BaselineTagger()
    if name in ("langid", "fasttext"):
        from .backends import PairTagger, get_scorer

        scorer_kwargs = {"model_path": kwargs["model_path"]} if kwargs.get("model_path") else {}
        return PairTagger(get_scorer(name, **scorer_kwargs), lang_a, lang_b)
    raise ValueError(f"Unknown model {name!r}. Choose one of: {', '.join(MODELS)}")


@lru_cache(maxsize=8)
def cached_tagger(name: str = "default") -> Tagger:
    return load_tagger(name)
