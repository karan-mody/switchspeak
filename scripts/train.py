"""Train the structured perceptron on LinCE lid_hineng.

    python scripts/train.py                      # train + save bundled model
    python scripts/train.py --no-context         # ablation: no neighbour features

Protocol (no peeking at dev):
1. Hold out 10% of the *train* split to pick the number of epochs.
2. Retrain on the full train split with that many epochs.
3. Save the model. Evaluate on dev separately with scripts/evaluate.py.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from switchspeak.data import read_conll
from switchspeak.perceptron import StructuredPerceptron
from switchspeak.trained import DEFAULT_MODEL, LABELS, make_feature_extractor


def featurize(extractor, sentences):
    return [(extractor.sentence_features(s.tokens), s.labels) for s in sentences]


def accuracy(model, data) -> float:
    correct = total = 0
    for feats, gold in data:
        pred = model.predict(feats)
        correct += sum(g == p for g, p in zip(gold, pred))
        total += len(gold)
    return correct / total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/lince/lid_hineng/train.conll")
    ap.add_argument("--out", default=f"src/switchspeak/models/{DEFAULT_MODEL}")
    ap.add_argument("--max-epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--no-context", action="store_true")
    ap.add_argument("--no-lexicon", action="store_true")
    args = ap.parse_args()

    options = {"use_context": not args.no_context, "use_lexicon": not args.no_lexicon}
    extractor = make_feature_extractor(**options)
    sentences = list(read_conll(args.train))
    print(f"train: {len(sentences)} sentences, {sum(len(s.tokens) for s in sentences)} tokens; options={options}")

    rng = random.Random(args.seed)
    order = list(range(len(sentences)))
    rng.shuffle(order)
    cut = len(order) // 10
    held = featurize(extractor, [sentences[i] for i in order[:cut]])
    fit = featurize(extractor, [sentences[i] for i in order[cut:]])

    # 1. Choose the epoch count on held-out train data, scoring the averaged
    #    weights after every epoch.
    best = {"epochs": 1, "acc": -1.0}

    def on_epoch(epoch, averaged):
        acc = accuracy(averaged, held)
        print(f"  epochs={epoch:2d}  held-out acc={acc:.4f}")
        if acc > best["acc"] + 1e-4:
            best.update(epochs=epoch, acc=acc)

    StructuredPerceptron(LABELS).fit(fit, epochs=args.max_epochs, seed=args.seed, on_epoch=on_epoch)
    best_epochs, best_acc = best["epochs"], best["acc"]

    # 2. Retrain on all training data.
    t0 = time.time()
    model = StructuredPerceptron(LABELS).fit(fit + held, epochs=best_epochs, seed=args.seed, verbose=True)
    model.prune()
    print(f"chose epochs={best_epochs} (held-out acc {best_acc:.4f}); final fit {time.time() - t0:.1f}s; "
          f"{len(model.weights)} features")
    meta = {
        "trained_on": args.train,
        "epochs": best_epochs,
        "heldout_accuracy": round(best_acc, 4),
        "feature_options": options,
        "seed": args.seed,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out, meta)
    print(f"saved {args.out} ({Path(args.out).stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
