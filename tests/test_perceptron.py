from switchspeak.data import read_conll
from switchspeak.perceptron import StructuredPerceptron
from switchspeak.trained import LABELS, PerceptronTagger, make_feature_extractor

SAMPLE = "data/sample/hinglish_sample.tsv"


def test_learns_a_toy_sequence_task():
    # Label depends on the previous token's label: needs transitions to solve.
    data = [([["w=x"], ["w=y"]], ["A", "B"]), ([["w=y"], ["w=y"]], ["B", "B"]), ([["w=x"], ["w=x"]], ["A", "A"])]
    model = StructuredPerceptron(["A", "B"]).fit(data, epochs=10)
    for feats, gold in data:
        assert model.predict(feats) == gold


def test_fits_the_sample_and_round_trips(tmp_path):
    extractor = make_feature_extractor()
    sents = list(read_conll(SAMPLE))
    data = [(extractor.sentence_features(s.tokens), s.labels) for s in sents]
    model = StructuredPerceptron(LABELS).fit(data, epochs=6)
    train_acc = sum(sum(g == p for g, p in zip(gold, model.predict(f))) for f, gold in data) / sum(
        len(g) for _, g in data
    )
    assert train_acc > 0.95

    path = tmp_path / "m.json.gz"
    model.save(path, {"feature_options": {"use_context": True, "use_lexicon": True}})
    tagger = PerceptronTagger.load(path)
    tokens = sents[0].tokens
    assert [str(t.label) for t in tagger.tag_tokens(tokens)] == model.predict(data[0][0])


def test_feature_ablation_switches():
    ex = make_feature_extractor(use_context=False, use_lexicon=False)
    feats = ex.sentence_features(["mujhe", "office"])
    assert not any(f.startswith(("prev_", "next_", "in_", "lexprior", "ngram_hi")) for f in feats[0])
