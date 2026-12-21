"""Offline provisioning checks using in-memory responses and temporary directories."""
from collections import Counter
from hashlib import sha1, sha256
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import re
import tarfile
from types import SimpleNamespace

import pytest

from scripts import prepare_libero as pro


def offline(*args, **kwargs):
    pytest.fail("Unexpected network access, process launch or environment creation")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(pro, "urlopen", offline)


def test_pinned_task_and_state_pairs():
    table = pro.tasks()
    assert len(table) == 320
    assert sum(size for size, _ in table.values()) == 1_085_336
    expected = {f"libero_{suite}_{axis}": 10
                for suite in ("10", "spatial", "object", "goal")
                for axis in ("lan", "swap", "object", "task")}
    tasks, states = set(), set()
    for name, (size, digest) in table.items():
        path = Path(name)
        group, cell, _ = path.parts
        assert cell in expected
        assert {"bddl_files": ".bddl", "init_files": ".pruned_init"}[group] == path.suffix
        assert size > 0 and re.fullmatch("[0-9a-f]{40}", digest)
        (tasks if group == "bddl_files" else states).add((cell, path.stem))
    assert tasks == states and Counter(cell for cell, _ in tasks) == expected
    assert pro.SRC.endswith("/" + pro.REV) and pro.HUB.endswith("/" + pro.DATA)
    assert re.fullmatch("[0-9a-f]{64}", pro.ARCHIVE)


def test_reject_invalid_manifest(monkeypatch, tmp_path):
    table = pro.tasks()
    monkeypatch.setattr(pro, "MANIFEST", tmp_path / "manifest.json")
    value = table.pop(next(iter(table)))
    pro.MANIFEST.write_text(json.dumps(table))
    with pytest.raises(ValueError):
        pro.tasks()
    table["bddl_files/../unexpected.bddl"] = value
    pro.MANIFEST.write_text(json.dumps(table))
    with pytest.raises(ValueError):
        pro.tasks()


def archive_bytes(files):
    out = BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as bundle:
        for rel, data in files.items():
            info = tarfile.TarInfo(f"LIBERO-PRO-{pro.REV}/{rel}")
            info.size = len(data)
            bundle.addfile(info, BytesIO(data))
    return out.getvalue()


@pytest.fixture
def cache(tmp_path, monkeypatch, capsys):
    # Exercise all 320 paths with synthetic blobs. Never open a simulator state.
    root = tmp_path / "local workspace"
    tar = archive_bytes({"libero/libero/assets/sample.xml": b"demo",
                         "libero/libero/__init__.py": b"",
                         "unused/example.txt": b"not needed"})
    data = {name: f"asset {idx}".encode() for idx, name in enumerate(pro.tasks())}
    manifest = {name: [len(value), sha1(b"blob %d\0" % len(value) + value,
                                       usedforsecurity=False).hexdigest()]
                for name, value in data.items()}
    mock_manifest = tmp_path / "fixture.json"
    mock_manifest.write_text(json.dumps(manifest))
    monkeypatch.setattr(pro, "MANIFEST", mock_manifest)
    monkeypatch.setattr(pro, "ARCHIVE", sha256(tar).hexdigest())
    calls = []

    def fake(url, timeout):
        calls.append(url)
        if url == pro.SRC:
            return BytesIO(tar)
        assert url.startswith(pro.HUB + "/")
        return BytesIO(data[url.removeprefix(pro.HUB + "/")])

    monkeypatch.setattr(pro, "urlopen", fake)
    pro.prepare(root, True, 2)
    monkeypatch.setattr(pro, "urlopen", offline)
    result = json.loads(capsys.readouterr().out)
    assert result["pro_files"] == 320 and len(calls) == 321
    assert len(set(calls)) == 321
    assert result["benchmark_commit"] == pro.REV and result["dataset_commit"] == pro.DATA
    source = root / "LIBERO-PRO"
    base = source / "libero/libero"
    assert Path(result["PYTHONPATH"]) == source
    assert Path(result["LIBERO_CONFIG_PATH"]) == root / "config"
    assert not (source / "unused").exists()
    assert all((base / name).read_bytes() == value for name, value in data.items())
    config = json.loads((root / "config/config.yaml").read_text())
    assert config == {"benchmark_root": str(base), "assets": str(base / "assets"),
                      "bddl_files": str(base / "bddl_files"), "init_states": str(base / "init_files"),
                      "datasets": str(root / "datasets")}
    return root


def test_cache_reuse_is_read_only(cache):
    def snapshot():
        return {p.relative_to(cache): (p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes())
                for p in cache.rglob("*") if p.is_file()}
    before = snapshot()
    pro.prepare(cache, False, 2)
    pro.prepare(cache, True, 2)
    assert snapshot() == before


def test_corruption_does_not_trigger_replacement(cache):
    base = cache / "LIBERO-PRO/libero/libero"
    for path in (cache / "LIBERO-PRO.tar.gz", base / "assets/sample.xml",
                 base / next(iter(pro.tasks())), cache / "config/config.yaml"):
        old = path.read_bytes()
        altered = bytes([old[0] ^ 1]) + old[1:]
        path.write_bytes(altered)
        for download in (True, False):
            with pytest.raises(ValueError):
                pro.prepare(cache, download, 2)
            assert path.read_bytes() == altered
        path.write_bytes(old)


def test_check_does_not_create_missing_cache(tmp_path):
    root = tmp_path / "missing"
    with pytest.raises(FileNotFoundError):
        pro.prepare(root, False, 1)
    assert not root.exists()


def test_bad_asset_response_never_published(tmp_path, monkeypatch):
    name = next(iter(pro.tasks()))
    item = name, pro.tasks()[name]
    monkeypatch.setattr(pro, "urlopen", lambda url, timeout: BytesIO(b"incorrect"))
    with pytest.raises(ValueError):
        pro.extra(tmp_path, item, True)
    assert not (tmp_path / name).exists()


def test_archive_rejects_unexpected_paths(tmp_path):
    path = tmp_path / "source.tar.gz"
    path.write_bytes(archive_bytes({"libero/libero/../../../other": b"bad"}))
    with pytest.raises(ValueError):
        pro.original_files(path, tmp_path / "source", True)
    assert not (tmp_path / "other").exists()


@pytest.fixture
def env():
    path = Path(pro.__file__).resolve().parents[1] / "env/create.py"
    spec = importlib.util.spec_from_file_location("airdive_env_create", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.venv = SimpleNamespace(EnvBuilder=offline)
    module.subprocess = SimpleNamespace(run=offline)
    module.platform = SimpleNamespace(machine=lambda: "x86_64", libc_ver=lambda: ("glibc", "2.28"))
    module.sys = SimpleNamespace(platform="linux", version_info=(3, 11),
                                 implementation=SimpleNamespace(name="cpython"))
    return module


def test_lock_inventory_and_preview(env, monkeypatch, capsys):
    counts = {"controller": 11, "ranker": 65, "vision": 48, "dojo": 63, "base-sim": 29}
    assert set(env.PROFILES) == set(counts)
    wheels = set()
    for profile, count in counts.items():
        monkeypatch.setattr("sys.argv", ["create.py", profile])
        env.main()
        lock = env.HERE / "locks" / (profile + ".txt")
        summary = capsys.readouterr().out
        assert f"{count} pinned wheels" in summary
        assert sha256(lock.read_bytes()).hexdigest() in summary
        wheels.update(row for row in lock.read_text().splitlines() if row and not row.startswith("#"))
    assert len(wheels) == 105


def test_lock_rejects_invalid_entries(env, tmp_path):
    first = next(s for s in env.inspect_lock("controller").read_text().splitlines()
                 if s and not s.startswith("#"))
    env.HERE = tmp_path
    lock = tmp_path / "locks/controller.txt"
    lock.parent.mkdir()
    for text in ("", first[:-1], first.replace("https:", "http:"),
                 first.replace("files.pythonhosted.org", "example.invalid"), first + "\n" + first):
        lock.write_text(text)
        with pytest.raises(ValueError):
            env.inspect_lock("controller")


def test_environment_never_replaces_a_directory(env, tmp_path, monkeypatch, capsys):
    marker = tmp_path / "user-data"
    marker.write_bytes(b"keep")
    monkeypatch.setattr("sys.argv", ["create.py", "controller", "--create", str(tmp_path)])
    with pytest.raises(SystemExit) as error:
        env.main()
    assert error.value.code == 2
    assert "new environment" in capsys.readouterr().err
    assert marker.read_bytes() == b"keep"
