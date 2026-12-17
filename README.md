# SwitchSpeak

**Word-level language identification for code-switched Hindi-English (Hinglish) text.**
Give it a sentence like *"Yaar mujhe kal office jaana hai but I am so tired"* and it labels every word
English, Hindi, named entity or other, then measures how the text switches between languages.

![Demo: each word colour-coded by language, with switch points and code-mixing statistics](docs/demo.png)

## Results

Measured on the **LinCE `lid_hineng` dev set** (744 tweets, 15,446 tokens; Aguilar et al., 2020).
LinCE keeps its test labels private, so dev is the held-out set here; nothing was tuned on it.

| Model | Accuracy | Weighted F1 | Macro F1 | F1 EN | F1 HI | F1 NE | Speed |
|---|---|---|---|---|---|---|---|
| Pretrained language ID (langid.py, restricted to en/hi) | 71.1% | 0.625 | 0.523 | 0.801 | 0.000 | 0.341 | 34k tok/s |
| Baseline: word lists + char n-grams + HMM smoothing | 91.4% | 0.909 | 0.825 | 0.945 | 0.885 | 0.523 | 54k tok/s |
| **Trained: structured perceptron (from scratch)** | **97.1%** | **0.971** | **0.945** | **0.984** | **0.961** | **0.853** | 20k tok/s |

* The trained model makes **66% fewer errors** than the baseline (error rate 8.6% → 2.9%).
* An off-the-shelf language-ID model gets **0.000 F1 on Hindi**: it was trained on Hindi in Devanagari
  script, so romanized Hindi ("mujhe", "nahi") looks like nothing it knows. This is why the task needs its own model.
* Corpus-level statistics from predicted labels track the gold labels closely: mean CMI 10.1 vs 9.9,
  share of tweets with at least one switch 43.7% vs 43.3%.

Full per-label numbers and confusion matrices: [`results/results.json`](results/results.json).
Reproduce everything with the commands in [Reproducing the results](#reproducing-the-results).

### What the ablations say

| Trained model variant | Accuracy | Macro F1 |
|---|---|---|
| All features | 97.1% | 0.945 |
| Without neighbouring-word features | 97.0% | 0.943 |
| Without word-list / baseline features | 97.0% | 0.944 |

Each feature group adds only about 0.1 points once the model has the word itself, its character n-grams
and its shape. Most of the signal is in spelling patterns, which the model learns from 95k labelled tokens.
The hand-built word lists matter a lot when there is *no* training data (the baseline), and very little once there is.

## How it works

```
text ─► tokenizer ─► per-word evidence ─► sequence model (Viterbi) ─► labels ─► CMI / switch stats
          │               │                        │
   keeps @user, #tag,   word lists, char       "languages come in spans":
   URLs, emoji, and     n-grams, word shape,   staying in a language scores
   Devanagari intact    capitalization         higher than switching
```

**1. Tokenizer** (`tokenize.py`). Social-media aware: keeps `@mentions`, `#hashtags`, URLs, emoji and
contractions in one piece, and handles Devanagari vowel signs, which a naive regex splits apart.

**2. Baseline** (`baseline.py`), needs no training data:
* Symbols, numbers, emoji, URLs → OTHER. Devanagari → HI.
* Named entities: a small gazetteer, plus capitalized unknown words that don't start a sentence.
* For other words, P(Hindi | word) blends a hand-built romanized-Hindi lexicon (with spelling variants like
  *nahi / nahin / nhi*), an English frequency list, hand-set priors for words valid in both languages
  (*main, to, do, me*), and a **character n-gram Naive Bayes** model for words in neither list.
* A 2-state **HMM decoded with Viterbi** smooths the labels, because code-switching happens in spans.
  This is how *main* becomes Hindi ("I") in *"main ghar ja raha hoon"* but English in *"the main problem"*.
* Three knobs (switch probability, lexicon weight, n-gram temperature) were grid-searched on LinCE **train**.

**3. Trained model** (`perceptron.py`, `features.py`, `trained.py`): a **linear-chain structured perceptron**
with weight averaging (Collins, 2002), written from scratch in pure Python. It is the same model family as a
CRF: one weight per (feature, label) pair plus label-transition weights, decoded with Viterbi.
* Features: the word, character 2–4-grams, prefixes/suffixes, word shape, script, word-list membership,
  the baseline's n-gram score, and the neighbouring words.
* Epoch count chosen on a 10% slice of the training set; final model trained on all of train (19 epochs, about 40 seconds on one CPU core).
* The 0.6 MB model ships inside the package, so `pip install` gives you a working tagger with no downloads.
* LinCE's training tweets are almost all romanized (1 Devanagari token in 95k), so Devanagari words are
  added as a hard constraint before decoding rather than left to the model.

**4. Plug-in backends for other language pairs** (`backends/`). A backend answers one question: "how likely is
this word to be language X vs Y?". `PairTagger` wraps any backend with the same rules and HMM smoothing.
Included: `langid` (97 languages, model bundled with the pip package) and `fastText` lid.176 (176 languages).
Adding a backend is one class with a `probs()` method.

**5. Code-mixing statistics** (`stats.py`), computed over language-bearing words only:
* **Switch points**: places where the language changes.
* **CMI**, Code-Mixing Index (Das & Gambäck, 2014): 0 = monolingual, 50 = an even two-way mix.
* **M-index** (Barnett et al., 2000): how evenly the languages are represented.
* **I-index** (Guzmán et al., 2017): what share of word boundaries are switches.
  CMI and I-index separate *how much* mixing from *how often* switching happens.

## Quick start

```bash
git clone https://github.com/karan-mody/switchspeak.git && cd switchspeak
pip install -e ".[dev]"

switchspeak tag --stats "Yaar mujhe kal office jaana hai but I am so tired"
#  Yaar/HI mujhe/HI kal/HI office/EN jaana/HI hai/HI but/EN I/EN am/EN so/EN tired/EN
#  switch points: 3  CMI: 45.5  M-index: 0.98  I-index: 0.30  counts: {'HI': 5, 'EN': 6}

echo "bro ye meeting cancel karo please" | switchspeak tag --json   # JSON lines
switchspeak tag --model baseline "main ghar ja raha hoon"           # rule-based model
switchspeak serve                                                   # web demo at http://127.0.0.1:8000

# Other language pairs with a pretrained backend
pip install -e ".[langid]"
switchspeak tag --model langid --langs en es "I told her que no puedo ir mañana"
```

From Python:

```python
import switchspeak

for tok in switchspeak.tag("Kal Priya ke saath Delhi gaye the, it was amazing!!"):
    print(tok.text, tok.label, round(tok.confidence, 2))

from switchspeak.stats import compute_stats
compute_stats(switchspeak.tag("mujhe nahi pata what to do")).cmi
```

## Web demo

`switchspeak serve` runs a small standard-library web server. The same page also runs **with no server**:
the optional GitHub Pages workflow (`.github/workflows/pages.yml`, run manually) publishes it, and it loads Python
into the browser with Pyodide and runs SwitchSpeak there. To use it: Settings → Pages → Source: GitHub Actions,
then run the workflow from the Actions tab.

## Reproducing the results

```bash
pip install -e ".[dev,langid,data]"
python scripts/download_lince.py      # LinCE lid_hineng → data/lince/ (checks split sizes)
python scripts/tune_baseline.py       # grid search on train (optional; defaults already set)
python scripts/train.py               # train + save the bundled model
python scripts/train.py --no-context --out /tmp/noctx.json.gz   # ablations
python scripts/train.py --no-lexicon --out /tmp/nolex.json.gz
python scripts/evaluate.py --extra-model "/tmp/noctx.json.gz:no context" --extra-model "/tmp/nolex.json.gz:no word lists"
```

Notes on the evaluation:
* LinCE uses 8 labels. `lang1` → EN, `lang2` → HI, `ne` → NE, `other` → OTHER. The four rare labels
  (`fw`, `mixed`, `ambiguous`, `unk`, 0.5% of tokens) map to OTHER. Scores are on this 4-label scheme,
  so they are not directly comparable with the LinCE leaderboard, which scores the test set on all labels.
* The data script tries the official LinCE download first. If that server is unreachable it uses a community
  copy on the Hugging Face Hub and refuses to continue unless the split sizes match the paper (4,823 / 744).
* `data/sample/hinglish_sample.tsv` is a 30-sentence set I labelled by hand while writing the word lists,
  so it flatters the baseline. It is a smoke test, not a benchmark; the LinCE numbers are the real ones.

## Project layout

```
src/switchspeak/
  tokenize.py      social-media tokenizer + script detection
  lexicon.py       word lists (resources/*.txt)
  ngram.py         character n-gram Naive Bayes
  sequence.py      Viterbi + forward-backward (shared by all taggers)
  baseline.py      rule-based tagger
  features.py      feature extraction for the trained model
  perceptron.py    structured averaged perceptron (training + inference)
  trained.py       trained tagger; models/hineng_perceptron.json.gz
  backends/        langid / fastText plug-ins + PairTagger for any language pair
  stats.py         switch points, CMI, M-index, I-index
  metrics.py       accuracy, per-label P/R/F1, confusion matrix
  cli.py, web/     command line and web demo
scripts/           download, tune, train, evaluate, build the static site
tests/             37 pytest tests; CI runs them on Python 3.10–3.13 with ruff
```

## Known limitations

* **Ambiguous function words.** *the* is Hindi in *"gaye the"* ("had gone") and English in *"the movie"*.
  Context helps but these remain the most common errors.
* **Named entities** are the weakest class (F1 0.85): Indian names are often also Hindi words (*Pooja*, *Raj*).
* **Domain.** LinCE is Twitter data from 2015-era tweets; WhatsApp, YouTube comments or speech transcripts will differ.
* **Confidence scores** from the perceptron are not calibrated (they are often close to 1.0).
* Hand-set priors in `resources/ambiguous.txt` reflect my own intuition, not corpus counts.

## Roadmap

1. **Neural model.** Fine-tune a multilingual transformer that knows romanized Indian languages (e.g. MuRIL
   or IndicBERT) as a token classifier, and compare against the perceptron on accuracy, speed and size.
2. **Calibrated confidence** via temperature scaling on held-out data, so "low confidence" in the demo means something.
3. **More language pairs.** Evaluate the backends on LinCE Spanish-English, and train pair-specific perceptrons
   where labelled data exists (e.g. Bengali-English, Tamil-English).
4. **Richer linguistics.** Distinguish *insertion* (one English noun inside a Hindi clause) from *alternation*
   (switching at clause boundaries), and estimate the matrix language (Myers-Scotton) of each clause.
5. **Leaderboard submission.** Map back to LinCE's 8 labels and submit test predictions.
6. **Error analysis notebook** with the most frequent confusions and examples.

## References

* Aguilar, Kar & Solorio (2020). *LinCE: A Centralized Benchmark for Linguistic Code-switching Evaluation.* LREC.
* Mave, Maharjan & Solorio (2018). *Language Identification and Analysis of Code-Switched Social Media Text.* CALCS workshop.
* Collins (2002). *Discriminative Training Methods for Hidden Markov Models.* EMNLP.
* Das & Gambäck (2014). *Identifying Languages at the Word Level in Code-Mixed Indian Social Media Text.* ICON.
* Barnett et al. (2000). *The LIDES Coding Manual.* International Journal of Bilingualism.
* Guzmán et al. (2017). *Metrics for Modeling Code-Switching Across Corpora.* Interspeech.
* Cavnar & Trenkle (1994). *N-Gram-Based Text Categorization.*
* Lui & Baldwin (2012). *langid.py: An Off-the-shelf Language Identification Tool.* ACL demos.
* English word list from [wordfreq](https://github.com/rspeer/wordfreq) (CC BY-SA 4.0).

## License

Code: MIT. The bundled English word list is derived from wordfreq (CC BY-SA 4.0). The LinCE data is not
redistributed here; download it with the script and follow its terms.
