"""Offline model pins and checks do not require PyTorch or a GPU."""
from hashlib import sha1, sha256
import json
import re

import pytest

from scripts import model_check as check


def test_profiles_match_launcher_and_workers(capsys):
    from scripts import eval as cli
    check.main(["--list"])
    rows = capsys.readouterr().out.splitlines()
    assert len(rows) == 4
    assert check.CATALOG["ranker"]["source"] == "Qwen/" + cli.RANKER
    assert check.CATALOG["vision"]["source"] == "Qwen/" + cli.VISION
    assert check.CATALOG["plus"]["files"][0]["name"] == cli.GGUF
    assert check.PROFILES["dojo"] == check.PROFILES["ranker"]
    for entry in check.CATALOG.values():
        assert re.fullmatch("[a-f0-9]{40}", entry["revision"])
        assert len({r["name"] for r in entry["files"]}) == len(entry["files"])
        for item in entry["files"]:
            assert item["size"] > 0 and "/" not in item["name"]
            if "sha256" in item:
                assert re.fullmatch("[a-f0-9]{64}", item["sha256"])
            else:
                assert re.fullmatch("[a-f0-9]{40}", item["git_blob"])


def test_verify_config_and_shards(tmp_path, monkeypatch, capsys):
    config = tmp_path / "config.json"
    weights = tmp_path / "model.safetensors"
    monkeypatch.setitem(check.CATALOG["ranker"], "files", [
        dict(name=config.name, size=2, git_blob=sha1(b"blob 2\0{}").hexdigest()),
        dict(name=weights.name, size=5, sha256=sha256(b"abcde").hexdigest()),
    ])
    with pytest.raises(ValueError, match="Missing"):
        check.check("ranker", tmp_path)
    config.write_bytes(b"{}")
    weights.write_bytes(b"abc")
    with pytest.raises(ValueError, match="Size mismatch"):
        check.check("ranker", tmp_path)
    weights.write_bytes(b"other")
    quick = check.check("dojo", tmp_path)
    assert quick["size_only"] == [weights.name] and not quick["full"]
    with pytest.raises(ValueError, match="Digest mismatch"):
        check.check("ranker", tmp_path, full=True)
    weights.write_bytes(b"abcde")
    check.main(["ranker", "--weights", str(tmp_path), "--full"])
    response = json.loads(capsys.readouterr().out)
    assert response["full"] and response["digests_verified"] == [config.name, weights.name]
    assert str(tmp_path) not in json.dumps(response)
    config.write_bytes(b"[]")
    with pytest.raises(ValueError, match="Digest mismatch"):
        check.check("ranker", tmp_path)


def test_gguf_stream_and_cli_errors(tmp_path, monkeypatch):
    weights = tmp_path / "local.gguf"
    payload = b"gguf" * (1024**2 + 1)
    monkeypatch.setitem(check.CATALOG["plus"], "files", [
        dict(name="pinned.gguf", size=len(payload), sha256=sha256(payload).hexdigest())
    ])
    weights.write_bytes(payload)
    assert not check.check("plus", weights)["full"]
    assert check.check("plus", weights, full=True)["full"]
    for args in ([], ["--list", "--full"], ["plus", "--weights", str(tmp_path)],
                 ["vision", "--weights", str(weights)]):
        with pytest.raises(SystemExit) as err:
            check.main(args)
        assert err.value.code == 2
