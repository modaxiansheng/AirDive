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


def test_current_evidence_matches_both_drafts():
    """Compare published copies without executing code from downloaded archives."""
    import csv
    import json
    from collections import Counter
    from hashlib import sha256
    from itertools import combinations
    from math import dist

    with ZipFile(PAPER / "AirDive-evidence.zip") as evidence, \
            ZipFile(PAPER / "AirDive-TR-sources.zip") as report, \
            ZipFile(PAPER / "AirDive-sources.zip") as paper:
        root = "AirDive-Evidence/"
        for line in evidence.read(root + "SHA256SUMS").decode().splitlines():
            digest, name = line.split("  ", 1)
            assert sha256(evidence.read(root + name)).hexdigest() == digest
        for name in report.namelist():
            assert evidence.read(root + "report/" + name) == report.read(name)
        assert paper.read("plus12.png") == report.read("plus12.png")
        for line in paper.read("SHA256SUMS").decode().splitlines():
            digest, name = line.split("  ", 1)
            assert sha256(paper.read(name)).hexdigest() == digest
        article = paper.read("AirDive_ICML2027.tex").decode()
        assert "AirDive: When Can a Robot Act?" in article
        for figure in ("decision", "reply", "sites"):
            assert rf"\input{{{figure}}}" in article
            assert b"tikzpicture" in paper.read(figure + ".tex")
        for name in ("repeats/runs.csv", "lid/laptop.csv", "lid/runs.csv", "lid/requests.csv"):
            assert paper.read("evidence/" + name) == report.read(name)
        for name in ("packing.png", "plus09.png", "releaseplot.tex", "pack2.png", "segment.tex"):
            assert report.read(name)

        def rows(name):
            return list(csv.DictReader(report.read(name).decode().splitlines()))

        points = {}
        for row in rows("data/frames.csv"):
            if row["trigger"] == "1":
                xy = tuple(float(row["approach_" + k + "_m"]) * 1000 for k in "xy")
                points.setdefault(row["object"], []).append(xy)
        butter = points.pop("butter")
        assert len(butter) == 3 and len(set(butter)) == 1
        cans, = points.values()
        assert len(cans) == 3
        a, b = max(combinations(cans, 2), key=lambda pair: dist(*pair))
        mid = tuple((x + y) / 2 for x, y in zip(a, b))
        assert round(dist(a, b) / 2, 3) == round(max(dist(mid, c) for c in cans), 3) == 42.576

        trials = rows("waiting/trials.csv")
        for arm, expected in (("A", (0, 0, 0, 10)), ("B", (12, 3, 10, 10))):
            runs = [r for r in trials if r["arm"] == arm]
            assert len(runs) == 12
            assert (sum(float(r["decision_ms"]) < float(r["ready_ms"]) for r in runs),
                    sum(float(r["task_command_ms"]) < float(r["ready_ms"]) for r in runs),
                    sum(float(r["task_progress_ms"]) <= 100 and r["native"] == "1" for r in runs),
                    sum(int(r["native"]) for r in runs)) == expected
        attempts = rows("packing/runs.csv")
        assert [int(r["success"]) for r in attempts] == [0] * 4
        requests = [r for r in rows("packing/agreement.csv") if r["event"] == "request"]
        assert [len({r["p" + str(i)] for i in range(1, 5)}) for r in requests] == [1] * 6 + [4]
        packing = rows("packing/blocks.csv")
        assert len(packing) == 8
        for layout, order in (("standard", "ABBA"), ("randomized", "BAAB")):
            group = [r for r in packing if r["layout"] == layout]
            assert "".join(r["arm"] for r in group) == order
            assert len({r["rgb_code"] for r in group}) == 4
            assert all(0 < int(r["motion_us"]) < 5_000_000 and r["native"] == "0" for r in group)

        openings = rows("transitions.csv")
        assert len(openings) == 27
        assert Counter((r["blocked"], r["reached"]) for r in openings) == {
            ("1", "0"): 8, ("1", "1"): 4, ("0", "1"): 15,
        }
        assert report.read("pack2.png") == report.read("frames/pack2.png")
        script = (DOCS / "project.js").read_text()
        trials, _ = json.JSONDecoder().raw_decode(script.split("const brushTrials = ", 1)[1])
        descents = [m for m in rows("release/moves.csv") if m["brush"] == "1"]
        grips = rows("release/grips.csv")
        runs = rows("release/runs.csv")
        assert len(trials) == len(descents) == len(grips) == len(runs) == 4
        for trial, m, g, run in zip(trials, descents, grips, runs):
            for key in ("target", "end"):
                assert trial[key] == [float(m[f"{key}_{k}_mm"]) for k in "xyz"]
            assert trial["version"] == run["version"]
            assert trial["score"] == int(run["partial_score"])
            assert trial["success"] == (run["success"] == "1")
            assert trial["blocked"] == (m["blocked"] == "1")
            assert trial["reached"] == (m["reached"] == "1")
            assert trial["openStep"] == int(g["open_end"])
            assert trial["recloseStep"] == int(g["reclose_end"])
            assert trial["holding"] == (g["reclose_hold"] == "1")
            assert trial["width"] == float(g["reclose_width_mm"])
        clock = rows("holds/timestamps.csv")
        assert len(clock) == 314
        for task, count, seconds in (("tile", 120, 29.177), ("conveyor", 192, 48.171)):
            holds = [r for r in clock if r["case"] == task and r["changed"] == "0"]
            assert len(holds) == count
            t = sum(float(r["feedback_ms"]) - float(r["command_ms"]) for r in holds)
            assert round(t / 1000, 3) == seconds

        repeats = rows("repeats/runs.csv")
        assert len(repeats) == 24
        assert all(0 < int(r["feedback_us"]) < 5_000_000 for r in repeats)
        assert [sum(int(r["success"]) for r in repeats if r["arm"] == a) for a in "AB"] == [4, 3]
        assert Counter(r["evidence"] for r in repeats) == {"receipt": 16, "audit": 8}
        for start in range(0, 24, 4):
            block = repeats[start:start+4]
            assert len({r["rgb"] for r in block}) == 4
            assert "".join(r["arm"] for r in block) == ("ABBA" if start % 8 == 0 else "BAAB")
        lid, _ = json.JSONDecoder().raw_decode(script.split("const lidTrials = ", 1)[1])
        geometry = rows("lid/laptop.csv")
        assert len(lid) == len(geometry) == 8
        for view, raw, run in zip(lid, geometry, repeats[8:16]):
            for key, value in raw.items():
                assert view[key] == (value if key in ("block", "arm") else float(value))
            for key in ("steps", "success", "feedback_us", "score"):
                assert view[key] == int(run[key])
            assert view["arm"] == run["arm"]
            assert dist((view["dx_mm"], view["dy_mm"]), (0, 0)) > 30 - view["dz_mm"] > 0
        assert [r["before_home_steps"] for r in lid] == [48, 5, 5, 48, 5, 47, 47, 5]
        assert [sum(r["steps"] for r in lid[4:] if r["arm"] == a)/2 for a in "AB"] == [746.5, 776]
        followup = rows("captures/runs.csv")
        assert [r["variant"] for r in followup] == list("CBWR")
        assert [int(r["score"]) for r in followup] == [50, 100, 50, 50]
        assert [int(r["success"]) for r in followup] == [0, 1, 0, 0]
