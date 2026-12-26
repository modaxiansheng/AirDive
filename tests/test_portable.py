"""The distributed zip must match the reviewable sources and fail closed."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "docs/AirDive-start.zip"


def test_portable_release():
    digest = hashlib.sha256(ZIP.read_bytes()).hexdigest()
    for name in ("docs/study-guide.md", "docs/quickstart.html", "docs/quickstart.zh-CN.md"):
        assert digest in (ROOT / name).read_text(encoding="utf-8")
    with ZipFile(ZIP) as z:
        assert z.testzip() is None
        for src in ("start_entry.py", "quickstart.py", "region.py"):
            packed = "__main__.py" if src == "start_entry.py" else src
            assert z.read(packed) == (ROOT / "portable" / src).read_bytes()
        assert z.read("LICENSE") == (ROOT / "LICENSE").read_bytes()
        assert hashlib.sha256(z.read("assets/libero-pro-tasks.zip")).hexdigest() == (
            "6f08e95b1786734a0d942fd995f0803bfa85537beca0430ce1677eb6293d221b"
        )


def test_keep_local_changes(tmp_path):
    source = tmp_path / "AirDive"
    source.mkdir()
    sentinel = source / "reproduce.sh"
    sentinel.write_bytes(b"exit 123\n")
    result = subprocess.run(
        [sys.executable, "-IB", ZIP, "offline", "--root", tmp_path],
        capture_output=True, text=True, cwd=tmp_path, timeout=15,
    )
    assert result.returncode == 1 and "No files replaced" in result.stderr
    assert sentinel.read_bytes() == b"exit 123\n"
