"""Command-line interface.

    switchspeak tag "Yaar mujhe kal office jaana hai"
    echo "bro ye meeting cancel karo" | switchspeak tag --json
    switchspeak tag --stats "main ghar ja raha hoon but I'm tired"
    switchspeak eval data/lince/dev.conll --model baseline
    switchspeak serve --port 8000
"""

from __future__ import annotations

import argparse
import json
import sys

from .registry import MODELS, load_tagger
from .stats import compute_stats

COLORS = {"EN": "\033[94m", "HI": "\033[38;5;208m", "NE": "\033[92m", "OTHER": "\033[90m"}
RESET = "\033[0m"


def _render(tokens, color: bool) -> str:
    parts = []
    for t in tokens:
        lab = str(t.label)
        if color:
            parts.append(f"{COLORS.get(lab, '')}{t.text}{RESET}\033[2m/{lab}{RESET}")
        else:
            parts.append(f"{t.text}/{lab}")
    return " ".join(parts)


def _cmd_tag(args) -> int:
    tagger = load_tagger(args.model, lang_a=args.langs[0], lang_b=args.langs[1])
    lines = [" ".join(args.text)] if args.text else [ln.rstrip("\n") for ln in sys.stdin]
    color = sys.stdout.isatty() and not args.no_color
    for line in lines:
        if not line.strip():
            continue
        tokens = tagger.tag(line)
        stats = compute_stats(tokens) if args.stats else None
        if args.json:
            out = {"text": line, "model": tagger.name, "tokens": [t.to_dict() for t in tokens]}
            if stats:
                out["stats"] = stats.to_dict()
            print(json.dumps(out, ensure_ascii=False))
        else:
            print(_render(tokens, color))
            if stats:
                print(
                    f"  switch points: {stats.switch_points}  CMI: {stats.cmi:.1f}  "
                    f"M-index: {stats.m_index:.2f}  I-index: {stats.i_index:.2f}  "
                    f"counts: {stats.language_counts}"
                )
    return 0


def _cmd_eval(args) -> int:
    from .data import read_conll
    from .metrics import evaluate

    tagger = load_tagger(args.model, lang_a=args.langs[0], lang_b=args.langs[1])
    sentences = list(read_conll(args.file))
    gold = [s.labels for s in sentences]
    pred = [[str(t.label) for t in tagger.tag_tokens(s.tokens)] for s in sentences]
    report = evaluate(gold, pred)
    if args.json:
        print(json.dumps({"model": tagger.name, "file": args.file, **report.to_dict()}, indent=2))
    else:
        print(f"model: {tagger.name}   file: {args.file}   sentences: {len(sentences)}\n")
        print(report.format())
    return 0


def _cmd_serve(args) -> int:
    from .web import serve

    serve(args.host, args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="switchspeak", description="Word-level language ID for code-switched text.")
    sub = p.add_subparsers(dest="command", required=True)

    def add_model_args(sp):
        sp.add_argument("--model", "-m", default="default", choices=MODELS, help="which tagger to use")
        sp.add_argument(
            "--langs", nargs=2, default=["en", "hi"], metavar=("A", "B"),
            help="language pair for the langid/fasttext backends (ISO codes)",
        )

    t = sub.add_parser("tag", help="tag text given as arguments or on stdin (one sentence per line)")
    t.add_argument("text", nargs="*")
    add_model_args(t)
    t.add_argument("--json", action="store_true", help="print JSON lines")
    t.add_argument("--stats", action="store_true", help="also print code-mixing statistics")
    t.add_argument("--no-color", action="store_true")
    t.set_defaults(func=_cmd_tag)

    e = sub.add_parser("eval", help="evaluate on a labelled CoNLL/TSV file")
    e.add_argument("file")
    add_model_args(e)
    e.add_argument("--json", action="store_true")
    e.set_defaults(func=_cmd_eval)

    s = sub.add_parser("serve", help="run the web demo")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=_cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
