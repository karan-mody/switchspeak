from switchspeak.data import read_conll
from switchspeak.metrics import evaluate
from switchspeak.stats import compute_stats, switch_point_indices


def test_metrics():
    r = evaluate([["EN", "HI", "HI", "NE"]], [["EN", "HI", "EN", "NE"]])
    assert r.accuracy == 0.75
    assert r.per_label["HI"]["precision"] == 1.0 and r.per_label["HI"]["recall"] == 0.5
    assert r.per_label["EN"]["precision"] == 0.5 and r.per_label["EN"]["recall"] == 1.0
    assert abs(r.macro_f1 - (2 / 3 + 2 / 3 + 1) / 3) < 1e-9
    assert "confusion" in r.format()


def test_cmi_and_switches():
    s = compute_stats(["HI", "HI", "EN", "HI", "HI"])
    assert s.switch_points == 2 and abs(s.cmi - 20.0) < 1e-9 and s.dominant_language == "HI"
    even = compute_stats(["HI", "EN", "HI", "EN"])
    assert even.cmi == 50.0 and even.m_index == 1.0 and even.i_index == 1.0
    mono = compute_stats(["EN", "EN", "OTHER"])
    assert mono.cmi == 0.0 and mono.switch_points == 0 and mono.m_index == 0.0


def test_neutral_tokens_do_not_break_or_create_switches():
    assert switch_point_indices(["HI", "NE", "HI", "OTHER", "EN"]) == [4]
    assert compute_stats(["OTHER", "NE"]).cmi == 0.0


def test_reads_lince_format_and_maps_labels(tmp_path):
    f = tmp_path / "dev.conll"
    f.write_text("# sent_enum = 0\nmain\tlang2\nhome\tlang1\n@x\tother\nDelhi\tne\nlol\tmixed\n\nok\tlang1\n")
    sents = list(read_conll(f))
    assert len(sents) == 2
    assert sents[0].labels == ["HI", "EN", "OTHER", "NE", "OTHER"]
    assert sents[0].raw_labels[-1] == "mixed"


def test_sample_file_is_valid():
    sents = list(read_conll("data/sample/hinglish_sample.tsv"))
    assert len(sents) == 30
    assert {lab for s in sents for lab in s.labels} == {"EN", "HI", "NE", "OTHER"}
