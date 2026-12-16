import switchspeak
from switchspeak.labels import Label
from switchspeak.registry import load_tagger


def test_default_is_the_trained_model():
    tagger = load_tagger("default")
    assert tagger.name == "perceptron"
    assert tagger.meta["feature_options"] == {"use_context": True, "use_lexicon": True}


def test_bundled_model_tags_hinglish():
    out = {t.text: t.label for t in switchspeak.tag("Yaar mujhe kal office jaana hai but I am so tired")}
    assert out["mujhe"] is Label.HI and out["jaana"] is Label.HI and out["hai"] is Label.HI
    assert out["office"] is Label.EN and out["tired"] is Label.EN


def test_bundled_model_beats_chance_on_sample():
    from switchspeak.data import read_conll
    from switchspeak.metrics import evaluate

    sents = list(read_conll("data/sample/hinglish_sample.tsv"))
    tagger = load_tagger("default")
    report = evaluate([s.labels for s in sents], [[str(t.label) for t in tagger.tag_tokens(s.tokens)] for s in sents])
    assert report.accuracy > 0.9


def test_devanagari_is_forced_to_hindi():
    out = {t.text: t.label for t in switchspeak.tag("मुझे यह movie बहुत पसंद आई")}
    assert out["मुझे"] is Label.HI and out["पसंद"] is Label.HI
    assert out["movie"] is Label.EN
