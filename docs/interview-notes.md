# SwitchSpeak: interview notes

Notes to help you explain this project in your own words. Read the code alongside them:
every claim here points to a file you should be able to walk through.

## Resume bullets (all numbers measured, see results/results.json)

- Built **SwitchSpeak**, a Python package that labels each word of code-switched Hindi-English text by language
  and computes code-mixing metrics (CMI, M-index, I-index); CLI, web demo, 37 tests, CI on GitHub Actions.
- Implemented a **structured averaged perceptron with Viterbi decoding from scratch** (no ML libraries),
  reaching **97.1% token accuracy** on the LinCE Hinglish benchmark dev set and cutting errors by two-thirds
  versus a rule-based baseline (91.4%).
- Showed that an off-the-shelf language-ID model scores **0.00 F1 on romanized Hindi** (71.1% overall accuracy),
  and designed a plug-in backend interface so pretrained models (langid, fastText) extend the tool to other language pairs.

Pick two; keep each to one line on the real resume.

## The 30-second pitch

"Millions of people write Hindi in English letters and mix it with English mid-sentence.
Standard language detectors break on this: one I tested gets zero F1 on romanized Hindi. I built a tool
that labels every word's language. I started with a rule-based baseline using word lists and character
n-grams, then trained a sequence model, a structured perceptron I wrote from scratch, on the LinCE
benchmark. It gets 97% accuracy, two-thirds fewer errors than the baseline, and it runs in the browser."

## Questions you should be ready for

**Why is this hard?**
Romanized Hindi has no standard spelling (nahi, nahin, nhi, nai). Many short words exist in both languages:
*main* (I / main), *to* (then / to), *the* (was / the), *me* (in / me). And tweets are noisy.

**Why a sequence model instead of classifying each word on its own?**
Code-switching happens in spans. The label of *to* depends on its neighbours. Viterbi finds the best label
sequence for the whole sentence using transition scores (HI→HI is more likely than HI→EN). Be ready to
explain Viterbi as dynamic programming: for each position and label, keep the best-scoring path that ends there.

**What is a structured perceptron?**
A linear model that scores a whole label sequence: sum of feature weights plus transition weights.
Training: decode with the current weights; if the prediction is wrong, add the gold sequence's features
and subtract the predicted sequence's features. Averaging the weights over all steps makes it stable.
It is the same model family as a CRF, with a simpler training rule.
Why not a CRF or neural net? Pure Python, 0.6 MB, trains in under a minute, runs in a browser,
and I can explain every line. A transformer is the next step on the roadmap.

**Why character n-grams?**
They capture spelling patterns ("-enge", "kh", "aa" for Hindi; "-tion", "th", "-ly" for English),
so the model handles words and spellings it has never seen.

**How did you avoid fooling yourself?**
LinCE test labels are hidden, so I treated dev as the test set and never tuned on it. Baseline knobs
were grid-searched on train; the number of training epochs was chosen on a 10% slice of train.
I also flag that my own 30-sentence sample flatters the baseline because I wrote both.

**What did the ablation teach you?**
With 95k labelled tokens, removing context features or word-list features costs only ~0.1 points each.
The word itself and its character n-grams carry most of the signal. Hand-built knowledge matters most
when you have no data (the baseline), and much less once you do.

**What are the main errors?**
Ambiguous function words (*the* in "gaye the"), and named entities (F1 0.85) because Indian names are
often ordinary Hindi words. Also domain shift: the data is older Twitter text.

**What is CMI?**
Code-Mixing Index: 100 × (1 − share of the most frequent language), over language-bearing words.
0 means monolingual, 50 means an even two-way mix. It measures how much mixing, not how often the
language switches, which is why I also report switch points and the I-index.

**Where does linguistics come in?**
Choosing the tag set (names and punctuation are language-neutral), knowing which words are ambiguous
and why, spelling variation in romanization, metrics from the code-switching literature, and the roadmap
item on insertion vs alternation and the matrix language frame (Myers-Scotton).

## Things to do yourself before interviews

1. Run every command in the README once.
2. Change something and measure it, e.g. add a feature in `features.py`, retrain, and compare. Being able
   to say "I tried X, it did/didn't help, here's why" is the strongest interview material.
3. Read `sequence.py` and `perceptron.py` until you can write Viterbi on a whiteboard.
4. Look at 20 errors from the dev set and categorize them.
