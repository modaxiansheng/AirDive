"""No real Hub requests or model weights are used in these tests."""
from hashlib import sha256
from io import BytesIO
import json
from urllib.request import Request

import pytest

from scripts import fetch_models as fetch


@pytest.fixture
def download(monkeypatch, tmp_path):
    data = b"fake-weights"
    entry = fetch.model_check.CATALOG["plus"]
    item = dict(name="example.gguf", size=len(data), sha256=sha256(data).hexdigest())
    monkeypatch.setitem(entry, "files", [item])
    calls = []

    class Opener:
        def open(self, request, timeout):
            calls.append(request)
            return self.response

    opener = Opener()
    monkeypatch.setattr(fetch, "build_opener", lambda *args: opener)
    return data, tmp_path / "plus" / item["name"], opener, calls


def test_plan_is_offline_and_deduplicates_profiles(tmp_path, monkeypatch, capsys):
    def unexpected(*args):
        pytest.fail("Network access during preview")
    monkeypatch.setattr(fetch, "build_opener", unexpected)
    root = tmp_path / "weights"
    fetch.main(["ranker", "dojo", "vision", "plus", "--output", str(root)])
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "plan" and not root.exists()
    assert len(report["models"]) == 3
    assert report["models"][0]["profiles"] == ["ranker", "dojo"]
    assert report["models"][0]["weights"] == str(root / "Qwen3.5-4B")
    assert sum(m["files"] for m in report["models"]) == 23


def response(data, status=200, **headers):
    body = BytesIO(data)
    body.status = status
    body.headers = headers
    return body


def test_download_pinned_and_skip_verified(tmp_path, download):
    data, target, opener, calls = download
    opener.response = response(data)
    result = fetch.run(["plus"], tmp_path, True)
    entry = fetch.model_check.CATALOG["plus"]
    assert calls[0].full_url == f"https://huggingface.co/{entry['source']}/resolve/{entry['revision']}/{target.name}"
    assert target.read_bytes() == data and result[0]["verification"]["full"]
    assert fetch.run(["plus"], tmp_path, True) == result
    assert len(calls) == 1
    target.write_bytes(b"X" * len(data))
    with pytest.raises(ValueError, match="left unchanged"):
        fetch.run(["plus"], tmp_path, True)
    assert target.read_bytes() == b"X" * len(data)


@pytest.mark.parametrize("supports_range", [True, False])
def test_interrupted_transfer(tmp_path, download, supports_range):
    data, target, opener, calls = download
    opener.response = response(data[:4])
    with pytest.raises(ValueError, match="interrupted"):
        fetch.run(["plus"], tmp_path, True)
    assert not target.exists()
    part = target.with_name(target.name + ".part")
    assert part.read_bytes() == data[:4]
    opener.response = (response(data[4:], 206, **{"Content-Range": f"bytes 4-{len(data)-1}/{len(data)}"})
                       if supports_range else response(data))
    fetch.run(["plus"], tmp_path, True)
    assert calls[1].get_header("Range") == "bytes=4-"
    assert target.read_bytes() == data and not part.exists()


def test_bad_range_and_digest_never_publish(tmp_path, download):
    data, target, opener, calls = download
    opener.response = response(data, 206, **{"Content-Range": "bytes 7-8/9"})
    with pytest.raises(ValueError, match="range"):
        fetch.run(["plus"], tmp_path, True)
    opener.response = response(b"Z" * len(data))
    with pytest.raises(ValueError, match="Digest"):
        fetch.run(["plus"], tmp_path, True)
    assert not target.exists()


def test_reject_symlink_and_non_hub_redirect(tmp_path, download):
    _, target, _, calls = download
    target.parent.mkdir()
    target.symlink_to(tmp_path / "other")
    with pytest.raises(ValueError, match="Unsafe"):
        fetch.run(["plus"], tmp_path, True)
    assert not calls
    req = Request("https://huggingface.co/")
    for address in ("http://huggingface.co/", "https://not-huggingface.co/", "https://huggingface.co.example/"):
        with pytest.raises(ValueError, match="redirect"):
            fetch.HubRedirect().redirect_request(req, None, 302, "", {}, address)
    assert fetch.HubRedirect().redirect_request(
        req, None, 302, "", {}, "https://cas-bridge.xethub.hf.co/test"
    ).full_url.endswith("/test")
