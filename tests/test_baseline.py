from switchspeak.labels import Label


def labels(tagger, text):
    return [(t.text, t.label) for t in tagger.tag(text)]


def test_clear_hindi_and_english(baseline):
    out = dict(labels(baseline, "mujhe nahi pata what to do"))
    assert out["mujhe"] is Label.HI and out["nahi"] is Label.HI and out["pata"] is Label.HI
    assert out["what"] is Label.EN and out["do"] is Label.EN


def test_context_disambiguates_main(baseline):
    """'main' is Hindi ('I') or English ('main') depending on its neighbours."""
    hi = dict(labels(baseline, "main ghar ja raha hoon"))
    en = dict(labels(baseline, "the main problem is the traffic"))
    assert hi["main"] is Label.HI
    assert en["main"] is Label.EN


def test_devanagari_is_hindi(baseline):
    out = dict(labels(baseline, "मुझे नहीं पता"))
    assert set(out.values()) == {Label.HI}


def test_symbols_and_named_entities(baseline):
    out = dict(labels(baseline, "Kal Priya ke saath Delhi gaye the!! 😍 #fun"))
    assert out["Priya"] is Label.NE and out["Delhi"] is Label.NE
    assert out["!"] is Label.OTHER and out["😍"] is Label.OTHER and out["#fun"] is Label.OTHER


def test_unknown_words_use_char_ngrams(baseline):
    # Spelling variants not in any word list.
    p_hi, source = baseline.hindi_probability("jayenge")
    assert source == "ngram" and p_hi > 0.5
    p_hi, source = baseline.hindi_probability("unbelievably")
    assert source == "ngram" and p_hi < 0.5


def test_confidence_is_a_probability(baseline):
    for t in baseline.tag("Yaar mujhe kal office jaana hai but I am so tired"):
        assert 0.0 <= t.confidence <= 1.0


def test_empty_input(baseline):
    assert baseline.tag("") == []
    assert baseline.tag("   ") == []
