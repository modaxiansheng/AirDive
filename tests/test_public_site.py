"""Verify that a fresh checkout includes the public study and its linked resources."""
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

DOCS = Path(__file__).resolve().parents[1] / "docs"
PAPER = DOCS / "paper"


class Page(HTMLParser):
    def __init__(self, name):
        super().__init__()
        self.targets, self.anchors = set(), set()
        self.feed((DOCS / name).read_text(encoding="utf8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if fields.get("id"):
            self.anchors.add(fields["id"])
        for key in ("href", "src"):
            if fields.get(key):
                self.targets.add(fields[key])


def test_project_links_and_archive():
    home = Page("index.html")
    assert "https://github.com/modaxiansheng/AirDive" in home.targets
    for target in home.targets:
        u = urlsplit(target)
        if u.scheme or u.netloc:
            continue
        if u.path:
            assert (DOCS / u.path).is_file(), target
        if u.fragment:
            assert u.fragment in (Page(u.path) if u.path else home).anchors, target
    archive = Page("archive.html")
    for name in ("motion", "stack", "dispatch", "paced-reuse", "replay"):
        links = Page(name + ".html").targets
        assert any("archive.html#" + key in links for key in archive.anchors), name


def test_publication_assets():
    downloads = {"AirDive.pdf", "AirDive-TR.pdf", "AirDive-study.zip",
                 "AirDive-sources.zip", "AirDive-TR-sources.zip", "AirDive-evidence.zip"}
    linked = {p[6:] for p in Page("index.html").targets
              if p.startswith("paper/") and p.endswith((".zip", ".pdf"))}
    assert downloads == linked
    for name in downloads:
        if name.endswith(".pdf"):
            with (PAPER / name).open("rb") as f:
                assert f.read(5) == b"%PDF-"
        else:
            with ZipFile(PAPER / name) as z:
                assert z.testzip() is None
    with ZipFile(PAPER / "AirDive-TR-sources.zip") as z:
        assert b"Public draft" in z.read("AirDive_TR.tex")
        for i in range(1, 13):
            frame = f"plus{i:02d}.png"
            assert (PAPER / frame).read_bytes() == z.read(frame)
    with ZipFile(PAPER / "AirDive-sources.zip") as z:
        assert b"[preprint]{icml2027}" in z.read("AirDive_ICML2027.tex")
    with ZipFile(PAPER / "AirDive-study.zip") as z:
        for name in ("AirDive.pdf", "AirDive-TR.pdf", "AirDive-evidence.zip"):
            assert z.read("AirDive/paper/" + name) == (PAPER / name).read_bytes()
