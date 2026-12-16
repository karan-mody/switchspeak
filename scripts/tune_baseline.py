"""Grid-search the baseline's three knobs on LinCE *train* (never dev).

    python scripts/tune_baseline.py
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from switchspeak.baseline import BaselineTagger
from switchspeak.data import read_conll
from switchspeak.metrics import evaluate


def main(path: str = "data/lince/lid_hineng/train.conll") -> None:
    sentences = list(read_conll(path))
    gold = [s.labels for s in sentences]
    grid = itertools.product([0.1, 0.15, 0.25, 0.35], [0.65, 0.8, 0.9], [3.0, 5.0, 8.0, 12.0, 20.0])
    best = None
    tagger = BaselineTagger()
    for switch, lex_w, temp in grid:
        t = BaselineTagger(switch_prob=switch, lexicon_weight=lex_w, ngram_temperature=temp)
        t.ngram = tagger.ngram  # same word lists -> reuse the trained n-gram model
        pred = [[str(x.label) for x in t.tag_tokens(s.tokens)] for s in sentences]
        acc = evaluate(gold, pred).accuracy
        if best is None or acc > best[0]:
            best = (acc, switch, lex_w, temp)
            print(f"acc={acc:.4f} switch_prob={switch} lexicon_weight={lex_w} ngram_temperature={temp}")
    print("best:", best)


if __name__ == "__main__":
    main(*sys.argv[1:])
