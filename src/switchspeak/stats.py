"""Code-mixing statistics: how *much* and how *often* a text switches language.

Only language-bearing tokens count; NE and OTHER tokens are "language
independent" and are skipped (a name between two Hindi words is not a switch).

* **Switch points**: places where the language changes between consecutive
  language tokens. "mujhe kal office jaana hai" has 2 (kal|office, office|jaana).
* **CMI, Code-Mixing Index** (Das & Gambäck, 2014):
  ``100 * (1 - max_lang_count / (n - u))``, where n is all tokens and u the
  language-independent ones. 0 = monolingual, 50 = perfectly even 2-way mix.
* **M-index, Multilingual index** (Barnett et al., 2000): how evenly the
  languages are represented, ``(1 - Σp²) / ((k - 1) Σp²)``. 0 = one language,
  1 = perfectly balanced.
* **I-index, Integration index** (Guzmán et al., 2017): switch points divided
  by possible switch points (language tokens - 1). 0 = never switches,
  1 = switches at every word.

CMI and M-index measure *how mixed* the vocabulary is; I-index measures *how
fragmented* it is. "English sentence. Hindi sentence." and alternating every
word can have the same CMI but very different I-index.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from .base import TaggedToken
from .labels import Label

_NEUTRAL = {Label.NE.value, Label.OTHER.value}


@dataclass
class MixStats:
    n_tokens: int
    n_language_tokens: int
    language_counts: dict[str, int]
    switch_points: int
    cmi: float
    m_index: float
    i_index: float
    mean_span_length: float
    dominant_language: str | None  # most frequent language; None on a tie

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("cmi", "m_index", "i_index", "mean_span_length"):
            d[k] = round(d[k], 3)
        return d


def _labels(tokens: Sequence[TaggedToken | str]) -> list[str]:
    return [str(t.label) if isinstance(t, TaggedToken) else str(t) for t in tokens]


def switch_point_indices(tokens: Sequence[TaggedToken | str]) -> list[int]:
    """Indices i where token i starts a new language span (neutral tokens skipped)."""
    out, prev = [], None
    for i, lab in enumerate(_labels(tokens)):
        if lab in _NEUTRAL:
            continue
        if prev is not None and lab != prev:
            out.append(i)
        prev = lab
    return out


def compute_stats(tokens: Sequence[TaggedToken | str]) -> MixStats:
    labels = _labels(tokens)
    lang = [lab for lab in labels if lab not in _NEUTRAL]
    counts = Counter(lang)
    n, n_lang = len(labels), len(lang)
    switches = len(switch_point_indices(labels))

    cmi = 100 * (1 - max(counts.values()) / n_lang) if n_lang else 0.0
    if n_lang and len(counts) > 1:
        sum_sq = sum((c / n_lang) ** 2 for c in counts.values())
        k = max(len(counts), 2)
        m_index = (1 - sum_sq) / ((k - 1) * sum_sq)
    else:
        m_index = 0.0
    i_index = switches / (n_lang - 1) if n_lang > 1 else 0.0
    spans = switches + 1 if n_lang else 0
    dominant = None
    if counts:
        top = counts.most_common(2)
        if len(top) == 1 or top[0][1] > top[1][1]:
            dominant = top[0][0]
    return MixStats(
        n_tokens=n,
        n_language_tokens=n_lang,
        language_counts=dict(counts),
        switch_points=switches,
        cmi=cmi,
        m_index=m_index,
        i_index=i_index,
        mean_span_length=n_lang / spans if spans else 0.0,
        dominant_language=dominant,
    )
