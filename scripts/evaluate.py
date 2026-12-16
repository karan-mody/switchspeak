"""Evaluate every tagger on LinCE dev (and the hand-labelled sample) and
write the results table used in the README.

    python scripts/evaluate.py
    python scripts/evaluate.py --dev data/lince/lid_hineng/dev.conll --extra-model path/to/ablation.json.gz:name

Outputs results/results.json and results/results.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from switchspeak.data import read_conll
from switchspeak.metrics import evaluate
from switchspeak.registry import load_tagger
from switchspeak.trained import PerceptronTagger


def run(tagger, sentences):
    t0 = time.time()
    pred = [[str(t.label) for t in tagger.tag_tokens(s.tokens)] for s in sentences]
    secs = time.time() - t0
    report = evaluate([s.labels for s in sentences], pred)
    n_tok = sum(len(s.tokens) for s in sentences)
    return report, n_tok / secs if secs else float("inf")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="data/lince/lid_hineng/dev.conll")
    ap.add_argument("--sample", default="data/sample/hinglish_sample.tsv")
    ap.add_argument("--extra-model", action="append", default=[], help="path.json.gz:display-name")
    ap.add_argument("--skip-langid", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    taggers = {"baseline": load_tagger("baseline"), "perceptron": load_tagger("perceptron")}
    for spec in args.extra_model:
        path, name = spec.rsplit(":", 1)
        taggers[name] = PerceptronTagger.load(path)
    if not args.skip_langid:
        taggers["langid (pretrained, en-hi)"] = load_tagger("langid", lang_a="en", lang_b="hi")

    datasets = {"LinCE lid_hineng dev": args.dev, "hand-labelled sample": args.sample}
    results: dict = {}
    for dname, path in datasets.items():
        if not Path(path).exists():
            print(f"skipping {dname}: {path} not found")
            continue
        sentences = list(read_conll(path))
        results[dname] = {"file": path, "sentences": len(sentences), "models": {}}
        for mname, tagger in taggers.items():
            report, speed = run(tagger, sentences)
            results[dname]["models"][mname] = {**report.to_dict(), "tokens_per_second": round(speed)}
            print(f"[{dname}] {mname}: acc={report.accuracy:.4f} weighted-F1={report.weighted_f1:.4f} "
                  f"macro-F1={report.macro_f1:.4f} ({speed:,.0f} tok/s)")

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    lines = []
    for dname, d in results.items():
        lines += [f"### {dname} ({d['sentences']} sentences)", "",
                  "| Model | Accuracy | Weighted F1 | Macro F1 | F1 EN | F1 HI | F1 NE | F1 OTHER |",
                  "|---|---|---|---|---|---|---|---|"]
        for mname, r in d["models"].items():
            f1 = {k: v["f1"] for k, v in r["per_label"].items()}
            cells = [f"{r['accuracy']:.3f}", f"{r['weighted_f1']:.3f}", f"{r['macro_f1']:.3f}"]
            cells += [f"{f1.get(k, 0):.3f}" for k in ("EN", "HI", "NE", "OTHER")]
            lines.append(f"| {mname} | " + " | ".join(cells) + " |")
        lines.append("")
    (out / "results.md").write_text("\n".join(lines))
    print(f"\nwrote {out / 'results.json'} and {out / 'results.md'}")


if __name__ == "__main__":
    main()
