"""The trained Hinglish tagger: features + structured perceptron.

Train it with ``python scripts/train.py`` (see README). The trained weights
ship inside the package at ``switchspeak/models/hineng_perceptron.json.gz``.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path

from .base import TaggedToken, Tagger
from .baseline import BaselineTagger
from .features import FeatureExtractor
from .labels import Label
from .lexicon import Lexicon, default_lexicon
from .perceptron import StructuredPerceptron
from .sequence import marginals, viterbi
from .tokenize import Script, detect_script, is_word

DEFAULT_MODEL = "hineng_perceptron.json.gz"
LABELS = [lab.value for lab in Label]


def make_feature_extractor(lexicon: Lexicon | None = None, **options) -> FeatureExtractor:
    lexicon = lexicon or default_lexicon()
    # Reuse the baseline's character n-gram model as one more feature.
    ngram = BaselineTagger(lexicon=lexicon).ngram
    return FeatureExtractor(lexicon, ngram, **options)


class PerceptronTagger(Tagger):
    name = "perceptron"

    def __init__(
        self,
        model: StructuredPerceptron,
        extractor: FeatureExtractor | None = None,
        meta: dict | None = None,
    ):
        self.model = model
        self.extractor = extractor or make_feature_extractor()
        self.meta = meta or {}

    @classmethod
    def load(cls, path: str | Path | None = None) -> PerceptronTagger:
        if path is None:
            ref = resources.files("switchspeak.models").joinpath(DEFAULT_MODEL)
            if not ref.is_file():
                raise FileNotFoundError(
                    "No trained model is bundled. Train one with `python scripts/train.py` "
                    "or use model='baseline'."
                )
            with ref.open("rb") as fh:
                model, meta = StructuredPerceptron.load(fh)
        else:
            model, meta = StructuredPerceptron.load(path)
        options = meta.get("feature_options", {})
        return cls(model, extractor=make_feature_extractor(**options), meta=meta)

    def tag_tokens(self, tokens: list[str]) -> list[TaggedToken]:
        if not tokens:
            return []
        feats = self.extractor.sentence_features(tokens)
        emissions = self.model.emissions(feats)
        # LinCE's training tweets are romanized: Devanagari appears once in
        # 95k tokens, so the model never learned it. Script is near-certain
        # evidence, so we add it as a hard constraint before decoding. The
        # neighbours still benefit through the transition scores.
        devanagari = [is_word(t) and detect_script(t) is Script.DEVANAGARI for t in tokens]
        for em, forced in zip(emissions, devanagari):
            if forced:
                for lab in em:
                    em[lab] = 0.0 if lab == Label.HI.value else -1e6
        labels = viterbi(emissions, self.model.transitions, self.model.labels)
        post = marginals(emissions, self.model.transitions, self.model.labels)
        return [
            TaggedToken(t, Label(y), p[y], "devanagari" if forced else "model")
            for t, y, p, forced in zip(tokens, labels, post, devanagari)
        ]
