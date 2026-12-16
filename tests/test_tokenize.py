from switchspeak.tokenize import Script, detect_script, is_word, tokenize


def test_splits_punctuation_and_keeps_emoji():
    assert tokenize("Kal milte hain!! 😍") == ["Kal", "milte", "hain", "!", "!", "😍"]


def test_keeps_social_media_tokens_whole():
    toks = tokenize("@rahul check #IPL at https://x.co/abc")
    assert toks == ["@rahul", "check", "#IPL", "at", "https://x.co/abc"]


def test_keeps_inner_apostrophes():
    assert tokenize("I don't know, let’s go") == ["I", "don't", "know", ",", "let’s", "go"]


def test_devanagari_words_are_not_split_by_vowel_signs():
    assert tokenize("मुझे नहीं पता।") == ["मुझे", "नहीं", "पता", "।"]


def test_script_detection():
    assert detect_script("नहीं") is Script.DEVANAGARI
    assert detect_script("nahi") is Script.LATIN
    assert detect_script("।") is Script.OTHER
    assert detect_script("42") is Script.OTHER


def test_is_word():
    assert is_word("yaar")
    assert is_word("बहुत")
    assert not is_word("!")
    assert not is_word("@rahul")
    assert not is_word("#IPL")
