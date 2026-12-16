"""Reading labelled code-switching data.

Two formats are supported, both "one token per line, blank line between
sentences":

* **LinCE CoNLL** (``lid_hineng``): ``token<TAB>label`` with optional
  ``# sent_enum = N`` comment lines. Labels: lang1 (English), lang2 (Hindi),
  ne, other, mixed, ambiguous, fw (foreign word), unk.
* **SwitchSpeak TSV**: ``token<TAB>label`` with our own labels (EN/HI/NE/OTHER).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from .labels import Label

# LinCE labels -> our 4-label scheme. The four rare LinCE labels (together
# well under 1% of tokens) have no counterpart here and are mapped to OTHER:
# they are neither clearly English nor clearly Hindi.
LINCE_HINENG_MAP = {
    "lang1": Label.EN,
    "lang2": Label.HI,
    "ne": Label.NE,
    "other": Label.OTHER,
    "mixed": Label.OTHER,
    "ambiguous": Label.OTHER,
    "fw": Label.OTHER,
    "unk": Label.OTHER,
}


@dataclass
class Sentence:
    tokens: list[str]
    labels: list[str]
    raw_labels: list[str]


def _normalize(label: str) -> str:
    if label in LINCE_HINENG_MAP:
        return LINCE_HINENG_MAP[label].value
    up = label.upper()
    if up in Label.__members__:
        return up
    raise ValueError(f"Unknown label {label!r}")


def read_conll(path: str | Path, map_labels: bool = True) -> Iterator[Sentence]:
    tokens: list[str] = []
    raw: list[str] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n").rstrip("\r")
            if line.startswith("# "):
                continue
            if not line.strip():
                if tokens:
                    yield Sentence(tokens, [_normalize(r) if map_labels else r for r in raw], raw)
                    tokens, raw = [], []
                continue
            parts = line.split("\t")
            if len(parts) < 2 or not parts[1]:
                raise ValueError(f"{path}: expected 'token<TAB>label', got {line!r}")
            tokens.append(parts[0])
            raw.append(parts[1])
    if tokens:
        yield Sentence(tokens, [_normalize(r) if map_labels else r for r in raw], raw)


def write_conll(sentences: list[Sentence], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for s in sentences:
            fh.writelines(f"{tok}\t{lab}\n" for tok, lab in zip(s.tokens, s.raw_labels))
            fh.write("\n")
