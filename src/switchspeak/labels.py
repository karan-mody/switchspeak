"""The tag set.

We follow the spirit of the LinCE / EMNLP code-switching shared-task tag set,
simplified to four labels for the baseline:

* EN    - English word
* HI    - Hindi word (romanized or Devanagari)
* NE    - named entity (people, places, brands); language-neutral
* OTHER - punctuation, numbers, emoji, URLs, @mentions, #hashtags
"""

from enum import Enum


class Label(str, Enum):
    EN = "EN"
    HI = "HI"
    NE = "NE"
    OTHER = "OTHER"

    @property
    def is_language(self) -> bool:
        """True for labels that carry a language (EN/HI), used by CMI and switch counts."""
        return self in (Label.EN, Label.HI)

    def __str__(self) -> str:  # so f"{label}" prints "EN", not "Label.EN"
        return self.value
