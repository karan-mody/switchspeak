"""Download the LinCE Hindi-English language-ID data as CoNLL files.

LinCE (Aguilar et al., 2020) is the standard benchmark for code-switching.
Its Hindi-English LID data comes from Mave et al. (2018): tweets labelled per
token as lang1 (English), lang2 (Hindi), ne, other, mixed, ambiguous, fw, unk.

Sources, tried in order:
1. The official LinCE zip (ritual.uh.edu), the same URL the Hugging Face
   ``lince-benchmark/lince`` loading script uses.
2. A community Parquet copy on the Hugging Face Hub
   (``HuggMachas/Lince_benchmark_lid_hineng_train_valid``). Its split sizes
   (4,823 train / 744 dev sentences) match the LinCE paper; the script checks this.

LinCE keeps test labels hidden (scored on its leaderboard), so we report on dev.

    pip install pyarrow
    python scripts/download_lince.py

Please cite LinCE and Mave et al. (2018) if you use the data.
"""

from __future__ import annotations

import argparse
import io
import json
import urllib.request
import zipfile
from pathlib import Path

OFFICIAL = (
    "https://ritual.uh.edu/lince/libaccess/"
    "eyJ1c2VybmFtZSI6ICJodWdnaW5nZmFjZSBubHAiLCAidXNlcl9pZCI6IDExMSwgImVtYWlsIjogImR1bW15QGVtYWlsLmNvbSJ9"
    "/lid_hineng.zip"
)
MIRROR_API = "https://huggingface.co/api/datasets/HuggMachas/Lince_benchmark_lid_hineng_train_valid/parquet"
EXPECTED_SENTENCES = {"train": 4823, "dev": 744}


def _get(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "switchspeak-data-script"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def from_official(out: Path) -> None:
    with zipfile.ZipFile(io.BytesIO(_get(OFFICIAL, timeout=60))) as zf:
        for split in ("train", "dev", "test"):
            name = next(n for n in zf.namelist() if n.endswith(f"/{split}.conll") or n == f"{split}.conll")
            (out / f"{split}.conll").write_bytes(zf.read(name))


def from_mirror(out: Path) -> None:
    import pyarrow.parquet as pq

    for split, urls in json.loads(_get(MIRROR_API))["default"].items():
        with open(out / f"{split}.conll", "w", encoding="utf-8") as fh:
            for url in urls:
                for row in pq.read_table(io.BytesIO(_get(url))).to_pylist():
                    for w, lab in zip(row["sentence"], row["labels"], strict=True):
                        fh.write(f"{w}\t{lab}\n")
                    fh.write("\n")


def count_sentences(path: Path) -> tuple[int, int]:
    text = path.read_text(encoding="utf-8")
    blocks = [b for b in text.split("\n\n") if b.strip()]
    tokens = sum(1 for b in blocks for line in b.splitlines() if line and not line.startswith("# "))
    return len(blocks), tokens


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/lince/lid_hineng")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        from_official(out)
        source = "official LinCE zip"
    except (OSError, zipfile.BadZipFile, StopIteration) as e:
        print(f"official LinCE download failed ({e}); using the Hugging Face copy")
        from_mirror(out)
        source = "Hugging Face copy"
    print(f"source: {source}")
    for split, expected in EXPECTED_SENTENCES.items():
        n_sent, n_tok = count_sentences(out / f"{split}.conll")
        status = "ok" if n_sent == expected else f"MISMATCH (expected {expected})"
        print(f"{split:>6}: {n_sent:5d} sentences, {n_tok:6d} tokens  {status}")
        if n_sent != expected:
            raise SystemExit("split sizes do not match the LinCE paper; refusing to continue")


if __name__ == "__main__":
    main()
