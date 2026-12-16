"""Pluggable word-level language scorers for *any* language pair.

The Hinglish taggers are specialised. To support more pairs (Spanish-English,
French-Arabic, ...) without hand-building word lists for each, SwitchSpeak
can wrap a pretrained multilingual language-ID model. A backend only has to
answer one question: "how likely is this word to be in language X vs Y?".
``PairTagger`` then adds the same rules and context smoothing as the baseline.

Available backends:

* ``langid``   - langid.py (Lui & Baldwin, 2012), 97 languages, model bundled
                 with the pip package. ``pip install switchspeak[langid]``
* ``fasttext`` - fastText lid.176 (Joulin et al., 2016), 176 languages. Needs
                 ``pip install switchspeak[fasttext]`` and the model file.

Adding a backend means writing one class with a ``probs`` method.
"""

from .base import WordScorer, get_scorer
from .pair import PairTagger

__all__ = ["PairTagger", "WordScorer", "get_scorer"]
