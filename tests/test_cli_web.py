import json
import threading
import urllib.request

from switchspeak.cli import main
from switchspeak.web import make_server, tag_payload


def test_cli_tag_json(capsys):
    assert main(["tag", "--json", "--stats", "--model", "baseline", "mujhe office jaana hai"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert [t["label"] for t in out["tokens"]] == ["HI", "EN", "HI", "HI"]
    assert out["stats"]["switch_points"] == 2


def test_cli_tag_plain(capsys):
    main(["tag", "--model", "baseline", "--no-color", "hello yaar"])
    assert capsys.readouterr().out.strip() == "hello/EN yaar/HI"


def test_cli_eval(capsys):
    main(["eval", "data/sample/hinglish_sample.tsv", "--model", "baseline", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert out["n_tokens"] == 245 and 0 < out["accuracy"] <= 1


def test_tag_payload():
    p = tag_payload("Kal Delhi jaana hai, it will be fun", "baseline")
    assert p["switch_points"] and p["stats"]["cmi"] > 0


def test_server_round_trip():
    httpd = make_server("127.0.0.1", 0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        assert b"SwitchSpeak" in urllib.request.urlopen(base + "/").read()
        req = urllib.request.Request(
            base + "/api/tag", data=json.dumps({"text": "yaar hello", "model": "baseline"}).encode(), method="POST"
        )
        body = json.loads(urllib.request.urlopen(req).read())
        assert [t["label"] for t in body["tokens"]] == ["HI", "EN"]
    finally:
        httpd.shutdown()
        httpd.server_close()
