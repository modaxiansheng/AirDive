"""Verify that a fresh checkout includes the public study and its linked resources."""
import csv
import hashlib
import re
import zlib
import unicodedata
import shutil
import subprocess
from html.parser import HTMLParser
from itertools import combinations
from pathlib import Path
from statistics import quantiles
from urllib.parse import urlsplit
from zipfile import ZipFile

DOCS = Path(__file__).resolve().parents[1] / "docs"
PAPER = DOCS / "paper"
TITLE = "AirDive: Selective Corrections for Frozen Robot Policies"
ARCHIVE_TITLE = "AirDive: When Do Corrective Schedules Transfer Across Robot Policies?"
DRAFT = "AirDive-20261221.pdf"  # the earlier draft that the archives and page links describe
DRAFT_TITLE = "AirDive: When Should a Robot Look Again?"


class Page(HTMLParser):
    def __init__(self, name):
        super().__init__()
        self.targets, self.anchors = set(), set()
        self.destinations = []
        self.feed((DOCS / name).read_text(encoding="utf8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if fields.get("id"):
            self.anchors.add(fields["id"])
        if fields.get("data-dest"):
            assert tag == "a" and fields["href"] == "paper/" + DRAFT
            self.destinations.append(fields["data-dest"])
        for key in ("href", "src"):
            if fields.get(key):
                self.targets.add(fields[key])


def test_project_links_and_archive():
    for name in ("index.html", "replays.html"):
        _project_links_and_archive(Page(name))


def _project_links_and_archive(home):
    assert "https://github.com/modaxiansheng/AirDive" in home.targets
    for target in home.targets:
        u = urlsplit(target)
        if u.scheme or u.netloc:
            continue
        if u.path:
            assert (DOCS / u.path).is_file(), target
        if u.fragment and u.path.endswith(".pdf"):
            key, sep, value = u.fragment.partition("=")
            assert sep and key in {"page", "nameddest"} and value, target
            dest = f"page.{value}" if key == "page" else value
            assert dest in _pdf_destinations(DOCS / u.path), target
        elif u.fragment:
            assert u.fragment in (Page(u.path) if u.path else home).anchors, target
    archive = Page("archive.html")
    for name in ("motion", "stack", "dispatch", "paced-reuse", "replay"):
        links = Page(name + ".html").targets
        assert any("archive.html#" + key in links for key in archive.anchors), name


def _pdf_destinations(path):
    """Read pdfTeX name-tree entries, excluding GoTo links to undefined names."""
    pdf = path.read_bytes()
    entry = rb"\(((?:section|appendix|page)\.[A-Z0-9]+)\)\s*\d+\s+0\s+R"
    names = set(re.findall(entry, pdf))
    stream = rb"/Type\s*/ObjStm\b[^<>]*?/FlateDecode[^<>]*?>>\s*stream\r?\n"
    for match in re.finditer(stream, pdf):
        objects = zlib.decompress(memoryview(pdf)[match.end():])
        names.update(re.findall(entry, objects))
    return {name.decode("ascii") for name in names}


def test_full_paper_navigation():
    home = Page("replays.html")
    assert {"paper-guide", "brush", "descent", "follow-up"} <= home.anchors
    destinations = [f"section.{n}" for n in range(1, 10)]
    destinations += [f"appendix.{letter}" for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
    assert home.destinations[:len(destinations)] == destinations
    assert set(home.destinations) == set(destinations)
    readme = (DOCS / "study-guide.md").read_text(encoding="utf8")
    links = set(re.findall(r"AirDive-20261221\.pdf#nameddest=([\w.]+)", readme))
    assert {"appendix.Q", "appendix.R", "appendix.S", "appendix.T", "appendix.U", "appendix.V", "appendix.W", "appendix.X", "appendix.Y", "appendix.Z"} <= links <= set(destinations)
    assert "nameddest=" in (DOCS / "project.js").read_text(encoding="utf8")
    for filename in (DRAFT, "AirDive-TR.pdf"):
        names = _pdf_destinations(PAPER / filename)
        pages = {name for name in names if name.startswith("page.")}
        count = len(pages)
        # Check the PDF page tree independently of name-tree navigation, even
        # when a minimal CPU checkout lacks Poppler.
        if shutil.which("pdfinfo"):
            metadata = subprocess.check_output(["pdfinfo", PAPER / filename]).decode("utf8", "replace")
            assert int(re.search(r"(?m)^Pages:\s+(\d+)", metadata)[1]) == count
        else:
            pdf = (PAPER / filename).read_bytes()
            chunks = [pdf] + [zlib.decompress(pdf[m.end():]) for m in
                              re.finditer(rb"/Type\s*/ObjStm\b[^<>]*?/FlateDecode[^<>]*?>>\s*stream\r?\n", pdf)]
            counts = [int(n) for data in chunks for obj in re.findall(rb"<<([^<>]*?/Type\s*/Pages\b[^<>]*?)>>", data)
                      for n in re.findall(rb"/Count\s*(\d+)", obj)]
            assert counts and max(counts) == count
        assert count == (116 if filename == DRAFT else 119) and pages == {f"page.{n}" for n in range(1, count + 1)}, filename
        if filename == DRAFT:
            assert names - pages == set(destinations)


def test_current_paper():
    """Check both preprint titles and reproduce the earlier learned-policy experiment."""
    if shutil.which("pdftotext"):
        first = subprocess.check_output(["pdftotext", "-l", "1", PAPER / "AirDive.pdf", "-"]).decode()
        assert ARCHIVE_TITLE in " ".join(first.split())
        signed = subprocess.check_output(
            ["pdftotext", "-l", "1", "-raw", DOCS / "papers" / "AirDive-20261230.pdf", "-"]
        ).decode()
        assert TITLE in " ".join(signed.split())
        assert "Project page · GitHub · ModelScope" in signed
        assert "These authors contributed equally." in signed
        assert "Corresponding author Chen Lv" in signed
    import sys
    script = DOCS.parent / "experiments" / "learned_policies" / "recount.py"
    out = subprocess.check_output([sys.executable, "-IB", script]).decode()
    assert "7,440 episodes verified against the generated plan" in out
    assert "13.89 [6.8, 21.4]" in out
    assert "Verified the reported counts, estimates and intervals above." in out


def _source_dependencies(archive, main):
    """Walk local TeX inputs and figures without compiling downloaded sources."""
    pending, seen = [main], set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        text = archive.read(name).decode()
        for part in re.findall(r"\\input\{([^}]+)\}", text):
            pending.append(part if part.endswith(".tex") else part + ".tex")
        # Resolve camera filenames from the enclosing literal foreach lists.
        # The tests only read the sources and do not execute TeX.
        loops = list(re.finditer(r"\\foreach\s+([^\s{}]+)\s+in\s+\{([^{}]+)\}", text))
        for match in re.finditer(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", text):
            image = match[1]
            variables = re.findall(r"\\[a-zA-Z]+", image)
            if not variables:
                assert archive.read(image)
                continue
            var, = variables
            loop = next(m for m in reversed(loops)
                        if m.end() < match.start() and var in m[1].split("/"))
            index = loop[1].split("/").index(var)
            values = [item.strip().split("/")[index] for item in loop[2].split(",")]
            assert values
            for value in values:
                assert re.fullmatch(r"[a-zA-Z0-9_-]+", value)
                assert archive.read(image.replace(var, value))
    return seen


def test_publication_assets():
    downloads = {"AirDive.pdf", DRAFT, "AirDive-TR.pdf", "AirDive-study.zip",
                 "AirDive-sources.zip", "AirDive-TR-sources.zip", "AirDive-evidence.zip"}
    linked = {p[6:] for p in Page("replays.html").targets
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
        report_main = z.read("AirDive_TR.tex")
        assert b"Public draft" in report_main
        if rb"\newcommand{\draftstatus}" in report_main:
            assert report_main.count(rb"\newcommand{\draftstatus}{Public draft}") == 1
            assert b"Anonymous technical report" not in report_main
        assert {"followup.tex", "direction.tex", "releaseplot.tex", "segment.tex",
                "gripcurve.tex"} <= _source_dependencies(z, "AirDive_TR.tex")
        for i in range(1, 13):
            frame = f"plus{i:02d}.png"
            assert (PAPER / frame).read_bytes() == z.read(frame)
    with ZipFile(PAPER / "AirDive-sources.zip") as z:
        article = z.read("AirDive_ICML2027.tex").decode()
        assert r"\usepackage[preprint]{icml2027}" in article
        assert r"\bibliography{AirDive_ICML2027}" in article
        assert r"\bibliographystyle{icml2027}" in article
        for file in ("AirDive_ICML2027.bib", "icml2027.sty", "icml2027.bst",
                     "algorithm.sty", "algorithmic.sty", "fancyhdr.sty"):
            assert z.read(file)
        assert {"controls.tex", "releaseplot.tex", "segment.tex", "gripcurve.tex"} <= (
            _source_dependencies(z, "AirDive_ICML2027.tex"))
        main, appendix = article.split(r"\appendix")
        assert main.count(r"\section{") == 9 and appendix.count(r"\section{") == 23
        assert all(r"\label{app:" + k + "}" in appendix for k in ("rawchecks", "stopped", "information", "envelope", "randomized", "trays", "schedules", "landing",
                                                                 "five", "conflict", "predict", "arrival", "liftoutcomes"))
        controls = z.read("controls.tex").decode()
        assert re.findall(r"\\section\{[^}]+\}\s*\\label\{app:([^}]+)\}", controls) == [
            "direction", "followup", "scope"]
    with ZipFile(PAPER / "AirDive-study.zip") as z:
        for name in ("AirDive.pdf", "AirDive-TR.pdf", "AirDive-evidence.zip"):
            assert z.read("AirDive/paper/" + name) == (PAPER / (DRAFT if name == "AirDive.pdf" else name)).read_bytes()


def test_current_evidence_matches_both_drafts():
    """Compare published copies without executing code from downloaded archives."""
    import json
    from collections import Counter
    from hashlib import sha256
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
        for name in ("packing.png", "plus09.png", "plus12.png", "pack2.png", "scene0.png", "scene6.png",
                     "releaseplot.tex", "segment.tex", "gripcurve.tex"):
            assert paper.read(name) == report.read(name), name
        for line in paper.read("SHA256SUMS").decode().splitlines():
            digest, name = line.split("  ", 1)
            assert sha256(paper.read(name)).hexdigest() == digest
        article = paper.read("AirDive_ICML2027.tex").decode()
        assert DRAFT_TITLE in " ".join(article.replace(r"\\", " ").split())
        for path in ("README.md", "CITATION.cff", "docs/index.html"):
            assert TITLE in (DOCS.parent / path).read_text(encoding="utf8")
        # The short paper's three illustrations remain available as supplements.
        for figure in ("decision", "reply", "sites"):
            assert b"tikzpicture" in paper.read(figure + ".tex")
        for name in ("repeats/runs.csv", "lid/laptop.csv", "lid/runs.csv", "lid/requests.csv"):
            assert paper.read("evidence/" + name) == report.read(name)
        for folder, tables in (("followup", ("runs", "mugs", "opening")),
                               ("views", ("runs", "wrist", "handling", "pairs", "cameras"))):
            for file in ["README.md", "check.py"] + [t + ".csv" for t in tables]:
                name = folder + "/" + file
                assert paper.read("evidence/" + name) == report.read(name), name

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


def _rows(archive, name):
    return list(csv.DictReader(archive.read(name).decode().splitlines()))


def test_separate_followup():
    """Keep the three new blocks separate from the six earlier blocks."""
    with ZipFile(PAPER / "AirDive-TR-sources.zip") as report, \
            ZipFile(PAPER / "AirDive-sources.zip") as paper:
        runs = _rows(report, "followup/runs.csv")
        mugs = _rows(report, "followup/mugs.csv")
        opening = _rows(report, "followup/opening.csv")
        tables = [report.read("followup.tex").decode(), paper.read("controls.tex").decode()]
    assert len(runs) == 12 and sum(int(r["success"]) for r in runs) == 1
    assert all(0 < float(r["dispatch_ms"]) <= float(r["change_ms"]) <=
               float(r["feedback_ms"]) < 5000 and r["first_step"] == "1" for r in runs)
    times = [float(r["feedback_ms"]) for r in runs]
    assert round(quantiles(times, n=100, method="inclusive")[94]) == 3981
    home = (DOCS / "replays.html").read_text(encoding="utf8").split('id="follow-up"')[1]
    home = home.split("</section>", 1)[0]
    readme = (DOCS / "study-guide.md").read_text(encoding="utf8")
    for start, block, order, verdicts in ((0, "packing", "CBWR", "0100"),
                                          (4, "packing_random", "RWBC", "0000"),
                                          (8, "mugs", "ABBA", "0000")):
        group = runs[start:start+4]
        assert [r["block"] for r in group] == [block] * 4
        assert [r["period"] for r in group] == list("1234")
        assert "".join(r["arm"] for r in group) == order
        assert "".join(r["success"] for r in group) == verdicts
        # Four distinct reset frames rule out strict matching in every block.
        assert [len({r[k] for r in group}) for k in
                ("reset_rgb", "controller_rgb", "other_reset")] == [4, 4, 1]
        assert all(0 < int(r["changed_pixels"]) <= 640 * 480 for r in group)
        lo, hi = min(times[start:start+4]), max(times[start:start+4])
        span = f"{lo:.0f}–{hi:.0f}"
        assert f"<td>{order}</td><td>{verdicts}</td><td>{span}</td>" in home
        assert f"| {order} | {verdicts} | {span} |" in readme
        for source in tables:
            scores = ", ".join(r["score"] for r in group)
            line, = [s for s in source.splitlines() if f"& {order} & {scores} &" in s]
            assert f"{lo:,.0f}--{hi:,.0f}" in line and f"{verdicts.count('1')}/4" in line

    assert len(mugs) == 4 and [int(r["step"]) for r in opening] == list(range(78, 95))
    for mug, run, first_low in zip(mugs, runs[8:], (94, 94, 90, 94)):
        assert (mug["arm"], mug["period"]) == (run["arm"], run["period"])
        assert run["score"] == "15" and mug["loss_logged"] == "1"
        assert mug["planned"] == mug["issued"] == mug["consumed"] == "19"
        column = mug["arm"] + mug["period"]
        assert next(int(r["step"]) for r in opening if float(r[column]) < .008) == first_low


def test_packing_branches():
    """The eight view records and four standard captures are subsets of the follow-up."""
    with ZipFile(PAPER / "AirDive-TR-sources.zip") as report:
        runs = _rows(report, "followup/runs.csv")[:8]
        captures = _rows(report, "captures/runs.csv")
        views = _rows(report, "views/runs.csv")
        wrist = _rows(report, "views/wrist.csv")
        pairs = _rows(report, "views/pairs.csv")
        handling = _rows(report, "views/handling.csv")
    assert len(views) == len(wrist) == len(runs) == 8
    assert len(captures) == 4 and len(pairs) == 12
    assert [r["survey"] for r in views] == ["L"] * 4 + ["none"] + ["LR"] * 3
    assert [int(r["retreat_steps"]) for r in runs] == [0, 7, 7, 7, 0, 0, 0, 0]
    for i, (run, view, shoe) in enumerate(zip(runs, views, wrist)):
        task = "standard" if i < 4 else "random"
        assert view["task"] == shoe["task"] == task
        assert run["period"] == view["period"] == shoe["period"]
        assert run["arm"] == view["variant"]
        assert all(run[k] == view[k] for k in ("score", "success", "steps"))
        assert round(float(run["feedback_ms"]), 6) == float(view["motion_ms"])
        if i < 4:
            assert all(view[k] == captures[i][k] for k in
                       ("period", "variant", "score", "success", "steps", "shared_retreat"))
        # An empty field denotes a disabled branch. Zero means enabled but unused.
        assert run["wrist_shift"] == ("0" if run["arm"] in "WC" else "")
        assert run["rescan"] == ("0" if run["arm"] in "RC" else "")
        assert view["anchor_candidates"] == view["extra_scan_markers"] == "0"
        assert 0 < int(view["home_hits"]) <= int(view["home_queries"])
        assert bool(view["shared_retreat"]) == (run["retreat_steps"] == "7")
        assert view["brush_score"] == ("0.273" if i == 4 else "")
        source, call, step = {"L": ("left_wrist", "12", "40"), "none": ("head", "20", "10"),
                              "LR": ("right_wrist", "11", "70")}[view["survey"]]
        assert (view["brush_source"], view["first_moving_call"], shoe["shoe_step"]) == (
            source, call, step)
        assert shoe["wrist_log"].count("far") == (2 if task == "standard" else 1)
    for task, order in (("standard", "CBWR"), ("random", "RWBC")):
        group = [r for r in pairs if r["task"] == task]
        assert [r["variants"] for r in group] == ["".join(p) for p in combinations(order, 2)]
        for r in group:
            differs = task == "random" and "R" in r["variants"]
            assert r["same_target"] == r["same_feedback"] == ("0" if differs else "1")
            assert (r["first_call_diff"] == "11") == differs
    assert [float(r["transfer_mm"]) for r in handling] == [11.3, 11.3, 11.3, 11.2]
    assert all(r["transfer_reached"] == "0" and int(r["transfer_next"]) == int(r["transfer_call"]) + 1
               for r in handling)


def _roster_crosscheck(tables):
    """Join the public ledgers without exporting identifiers or executing downloaded code."""
    from collections import Counter
    from itertools import product

    def read(relative):
        with (DOCS.parent / "results" / relative).open(encoding="utf8", newline="") as f:
            return list(csv.DictReader(f))

    def number(value):
        return float(value) if value else None

    def timely(row, key):
        return row[key] == "1" and bool(row[key + "_ms"]) and float(row[key + "_ms"]) <= 100

    def scores(group, ref):
        pairs = [(int(row[ref]), int(row["joint"])) for row in group]
        return (sum(a for a, b in pairs), sum(b for a, b in pairs),
                pairs.count((0, 1)), pairs.count((1, 0)))

    def identity(row):
        return tuple(row[k] for k in ("suite", "task", "episode", "seed", "change"))

    q4 = {identity(r): r for r in read("checkpoint/plus-panels.csv") if r["group"] == "dev"}
    assert len(q4) == 280
    suites = {"libero_10": "Long", "libero_goal": "Goal", "libero_object": "Object",
              "libero_spatial": "Spatial"}
    spec = {
        "base": ("base-paired.csv", ["Base"], (1843, 1905, 65, 3), (1624, 1805), 1165),
        "pro": ("checkpoint/pro-joint.csv", "Language Object Swap Task".split(),
                (6082, 6483, 404, 3), (5069, 5592), 3372),
        "plus": ("plus-completion.csv", "Background Camera Language Layout Light Noise Robot".split(),
                 (227, 164, 2, 65), (95, 68), None),
    }

    for name, (source, axes, expected, fast, progress) in spec.items():
        rows = tables[name]
        ref = "q4" if name == "plus" else "original"
        slots = range(1, 2 if name == "plus" else 51)
        tasks = [f"T{i:02d}" for i in range(1, 11)]
        cells = set(product(suites.values(), tasks, axes, slots))
        for r in rows:
            cells.remove((r["suite"], r["task"], r["axis"], int(r["pair"])))
        assert not cells
        assert scores(rows, ref) == expected
        assert tuple(sum(timely(r, k) for r in rows) for k in (ref, "joint")) == fast
        if progress is not None:
            assert sum(r["joint"] == "1" and bool(r["joint_progress_ms"]) and
                       float(r["joint_progress_ms"]) <= 100 for r in rows) == progress

        # Task aliases are local. Compare the multiset of complete paired events
        # within each suite and perturbation, including null timing observations.
        ledger = []
        for r in read(source):
            suite = suites[r.get("family", r.get("suite"))]
            if name == "base":
                ledger.append((suite, "Base", r["original_success"], r["joint_success"],
                               number(r["joint_motion_ms"]), number(r["joint_progress_ms"])))
            elif name == "pro":
                axis = "Language" if r["axis"] == "lan" else r["axis"].title()
                ledger.append((suite, axis, r["old_success"], r["success"],
                               number(r["motion_ms"]), number(r["progress_ms"])))
            else:
                match = q4.pop(identity(r))
                assert match["success"] == r["reference_success"]
                ledger.append((suite, r["change"].title(), match["success"], r["success"],
                               number(r["motion_ms"]), number(match["motion_ms"]),
                               r["segment"], match["called"], r["called"]))
        exported = [(r["suite"], r["axis"], r[ref], r["joint"], number(r["joint_ms"])) +
                    ((number(r["joint_progress_ms"]),) if name != "plus" else
                     (number(r["q4_ms"]), r["joint_segment"], r["q4_called"], r["joint_called"]))
                    for r in rows]
        assert Counter(exported) == Counter(ledger), name
        if name in ("base", "pro"):
            net = Counter()
            for r in rows:
                net[r["suite"], r["task"]] += int(r["joint"]) - int(r[ref])
            assert len(net) == 40
            assert sum(n > 0 for n in net.values()) == (3 if name == "base" else 7)
            assert sum(n for _, n in net.most_common(3)) == (62 if name == "base" else 264)
    assert not q4
    pro = tables["pro"]
    by_axis = {k: scores([r for r in pro if r["axis"] == k], "original")
               for k in spec["pro"][1]}
    assert by_axis == {"Language": (1833, 1910, 78, 1), "Object": (1206, 1401, 195, 0),
                       "Swap": (1513, 1546, 35, 2), "Task": (1530, 1626, 96, 0)}
    replay = [r for r in read("base-replay.csv") if r["condition"] == "reuse-ready"]
    assert len(replay) == 2000 and sum(int(r["success"]) for r in replay) == 1906
    for source, key, p95 in ((replay, "motion_ms", 74.72), (tables["base"], "joint_ms", 101.83)):
        observed = [float(r[key]) for r in source if r[key]]
        assert round(quantiles(observed, n=100, method="inclusive")[94], 2) == p95

    home = (DOCS / "replays.html").read_text(encoding="utf8")
    table = home.split('id="proTable"', 1)[1].split("</table>", 1)[0]
    for axis, (a, b, gain, loss) in (*by_axis.items(), ("All PRO", spec["pro"][2])):
        row = table.split(">" + axis + "</th>", 1)[1].split("</tr>", 1)[0]
        assert re.findall('data-n="([0-9,]+)"', row) == [f"{a:,}", f"{b:,}"]
        n = 8000 if axis == "All PRO" else 2000
        assert f"+{100*(b-a)/n:.2f}" in row
        assert f"<td>{gain}</td><td>{loss}</td>" in row
    for doc in (home, (DOCS / "study-guide.md").read_text(encoding="utf8")):
        for value in ("92.15%", "95.25%", "+3.10 pp", "76.03%", "81.04%", "+5.01 pp",
                      "227/280", "164/280", "74.72 ms", "101.83"):
            assert value in doc, value



def _check_roster_tables(tables, paper_tex, report_tex):
    """Match the numeric cells in the two independently formatted LaTeX tables."""
    from decimal import Decimal, ROUND_HALF_UP

    def cells(text, width):
        out = set()
        for line in text.splitlines():
            if line.count("&") != width - 1:
                continue
            line = line.replace(r"\textcolor{accent}", "")
            line = re.sub(r"\\(?:textbf|mathbf|strong)\b|[{}$,\\]", "", line)
            out.add(tuple(v.strip() for v in line.split("&")))
        return out

    def percentage(a, n):
        return str((100 * Decimal(a) / n).quantize(Decimal(".01"), rounding=ROUND_HALF_UP))

    icml = cells(paper_tex, 9)
    technical = {row[1:] for row in cells(report_tex, 8)}
    labels = {"Light": "Lighting", "Noise": "Sensor noise", "Robot": "Robot pose"}
    for dataset, rows in tables.items():
        ref = "q4" if dataset == "plus" else "original"
        key = "suite" if dataset == "base" else "axis"
        for category in sorted({r[key] for r in rows}) + ["All"]:
            group = [r for r in rows if category == "All" or r[key] == category]
            n = len(group)
            a, b = [sum(int(r[c]) for r in group) for c in (ref, "joint")]
            g, l = [sum(r[ref] + r["joint"] == code for r in group) for code in ("01", "10")]
            delta = ("+" if b > a else "") + percentage(b-a, n)
            tr = (labels.get(category, category), n, a, b, g, l, delta)
            assert tuple(map(str, tr)) in technical, tr
            if dataset == "plus":
                continue
            name = category if category != "All" else ("Base" if dataset == "base" else "PRO")
            fast = [sum(r[c] == "1" and bool(r[c+"_ms"]) and float(r[c+"_ms"]) <= 100
                        for r in group) for c in (ref, "joint")]
            row = (name, n, percentage(a, n), percentage(b, n), delta, g, l, *fast)
            assert tuple(map(str, row)) in icml, row


def test_full_rosters():
    """All releases must carry the same three paired populations and checker."""
    with ZipFile(PAPER / "AirDive-TR-sources.zip") as tr, \
            ZipFile(PAPER / "AirDive-sources.zip") as icml, \
            ZipFile(PAPER / "AirDive-evidence.zip") as evidence:
        names = {"README.md", "check.py", "base.csv", "pro.csv", "plus.csv"}
        for archive, prefix in ((tr, "rosters/"), (icml, "evidence/rosters/"),
                                (evidence, "AirDive-Evidence/report/rosters/")):
            assert {n[len(prefix):] for n in archive.namelist() if n.startswith(prefix)} == names
            for name in names:
                assert archive.read(prefix + name) == tr.read("rosters/" + name)
        assert b"report/rosters/check.py" in evidence.read("AirDive-Evidence/check.py")
        tables = {k: _rows(tr, "rosters/" + k + ".csv") for k in ("base", "pro", "plus")}
        _check_roster_tables(tables, icml.read("AirDive_ICML2027.tex").decode(),
                             tr.read("benchmark.tex").decode())
        # The report gives PRO counts and the paper gives the rate.
        # Check the numerator in both packages, then each printed form.
        assert len(tables["pro"]) == 8000
        assert sum(int(row["joint"]) for row in tables["pro"]) == 6483
        for archive, pro_result in ((tr, "6483"), (icml, "81.04")):
            text = " ".join(archive.read(n).decode() for n in archive.namelist() if n.endswith(".tex"))
            compact = re.sub(r"[,~\s]|\\,", "", text)
            for number in ("1905", pro_result, "227", "164", "3.10", "5.01"):
                assert number in compact, number
    _roster_crosscheck(tables)


def test_long_models_and_camera_interface():
    """Check both table orientations using original task and reset indices."""
    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as report:
        rows = _rows(report, 'models/long.csv')
        images = _rows(report, 'models/images.csv')
    with (DOCS.parent / 'results/base-paired.csv').open(encoding='utf8') as f:
        starts = [r for r in csv.DictReader(f) if r['suite'] == 'libero_10' and int(r['episode']) < 10]
    assert len(starts) == 100
    assert {(int(r['task']), int(r['episode'])) for r in starts} == {
        (task, reset) for task in range(10) for reset in range(10)}
    assert {r['budget'] for r in starts} == {'520'}
    assert [r['joint_success'] for r in starts if int(r['joint_ranked'])] == ['0']
    joint = [sum(int(r['joint_success']) for r in starts if int(r['task']) == i) for i in range(10)]
    names = ['GPT-6 Astra', 'Gemini-4 Argon', 'GPT-6.1 Sol', 'Claude Opus 5.5', 'Claude Opus 5', 'GPT-6 Luna']
    data = {(r['model'], r['effort']): [int(r[f't{i}']) for i in range(10)] for r in rows}
    assert len(rows) == len(data) == 19 and data.pop(('AirDive', 'Joint')) == joint
    assert set(data) == {(name, effort) for name in names for effort in ['low', 'medium', 'high']}
    assert all(vals[4] == vals[6] == 0 for vals in data.values()) and joint[4] + joint[6] == 16
    matrix = [joint] + [data[name, 'high'] for name in names]
    totals = list(map(sum, matrix))
    assert totals == [85, 44, 43, 33, 33, 6, 0]
    gaps = [a - b for a, b in zip(joint, matrix[1])]
    assert gaps == [1, -1, 0, 8, 6, 10, 10, 0, -1, 8]

    html = (DOCS / 'replays.html').read_text(encoding='utf8')
    section = html.split('id="longModels"', 1)[1].split('</section>', 1)[0]
    readme = (DOCS / "study-guide.md").read_text(encoding='utf8').split('## Which long tasks', 1)[1].split('\n## ', 1)[0]
    assert re.findall(r'<th scope="col">([^<]+)</th>', section)[1:] == ['AirDive Joint'] + names
    table = section.split('<tbody>', 1)[1].split('</tbody>', 1)[0]
    assert re.findall(r'<th scope="row">(\d+) ·', table) == list('0123456789')
    assert list(map(int, re.findall(r'<td[^>]*>(\d+)</td>', table))) == [v for row in zip(*matrix) for v in row]
    assert re.findall(r'<td>(\d+)/100</td>', section) == list(map(str, totals))
    for name, vals in zip(['AirDive Joint'] + names, matrix):
        assert f"| {name} | {' | '.join(map(str, vals))} | {sum(vals)}/100 |" in readme
    solved = [int(r['n']) - int(r['quit']) - int(r['call_limit']) for r in images]
    assert solved == [166, 137, 188] and all(r['n'] == '200' for r in images)
    for doc in (section, readme):
        assert [int(n) for n in re.findall(r'(\d+)/200', doc)] == solved
        for term in ('2610.30051v1#S3', '2610.01939v2#A7', 'models/long.csv', '520', '900', '0/180', '16/20'):
            assert term in doc


def test_published_reference_comparisons():
    """Compute the six condition means from component rates, never rounded column means."""
    from itertools import product
    records = DOCS.parent / "results"
    with (records / "checkpoint/pro-joint.csv").open(encoding="utf8") as f:
        pro = list(csv.DictReader(f))
    with (records / "base-paired.csv").open(encoding="utf8") as f:
        base = list(csv.DictReader(f))

    # Each column pairs Position with Task within a suite. Long and the other
    # perturbations occur only in the 8,000-start comparison.
    counts = []
    for suite in ("libero_object", "libero_goal", "libero_spatial"):
        for axis in ("swap", "task"):
            group = [r for r in pro if r["family"] == suite and r["axis"] == axis]
            assert len(group) == 500
            assert {(int(r["task"]), int(r["episode"])) for r in group} == set(product(range(10), range(50)))
            counts.append(sum(int(r["success"]) for r in group))
    assert counts == [436, 489, 358, 393, 424, 483]
    rates = {
        "K9D-v2": [100, 100, 98.8, 93, 96.6, 97],  # Table 3, no Env
        "RoboFoundry": [96, 98, 88, 86, 92, 91.5],  # Table 4, no privileged poses
        "AirDive Joint": [n / 5 for n in counts],
        "EVA · Opus 5.5": [91.6, 98.2, 71.4, 80, 72.6, 85.4],  # Table II
        "EVA · Qwen3.5-4B": [70.4, 71.4, 32.4, 33.4, 54.4, 65.2],
    }
    opus = [round(x * 5) for x in rates["EVA · Opus 5.5"]]
    assert [sum(counts[i:i+2]) - sum(opus[i:i+2]) for i in (0, 2, 4)] == [-24, -6, 117]
    assert sum(counts) - sum(opus) == 87
    assert all(a > b for a, b in zip(rates["AirDive Joint"], rates["EVA · Qwen3.5-4B"]))

    # Cross-check the two published subsets from the project logs by start index.
    base_subset = [r for r in base if int(r["episode"]) < 2]
    pro_subset = [r for r in pro if int(r["episode"]) == 0]
    assert (sum(int(r["joint_success"]) for r in base_subset), len(base_subset)) == (73, 80)
    assert (sum(int(r["success"]) for r in pro_subset), len(pro_subset)) == (127, 160)
    assert sum(int(r["success"]) for r in pro) - 170 == 7511 - 1198 == 6313

    home = (DOCS / "replays.html").read_text(encoding="utf8")
    assert home.index('id="external"') < home.index('id="benchmarks"')
    chart = home.split('class="externalChart"', 1)[1].split("</figure>", 1)[0]
    table = home.split('id="externalCells"', 1)[1].split("</table>", 1)[0]
    readme = (DOCS / "study-guide.md").read_text(encoding="utf8")
    for method, values in rates.items():
        mean = f"{sum(values) / len(values):.2f}%"
        item, = [li for li in chart.split("<li") if method in li]
        assert f'--rate:{mean}"' in item and f"<b>{mean}</b>" in item
        row = table.split(">" + method + "</th>", 1)[1].split("</tr>", 1)[0]
        pairs = [f"{a:g} / {b:g}" for a, b in zip(values[::2], values[1::2])]
        assert re.findall(r"<td>([^<]+)</td>", row) == pairs
        line, = [line for line in readme.splitlines() if line.startswith("|") and method in line and mean in line]
        assert all(pair in line for pair in pairs)
    # The gallery cites the archived guide, which pins the original source revision.
    assert "https://github.com/modaxiansheng/AirDive/blob/main/docs/study-guide.md#how-does-airdive-compare-with-other-systems" in home
    assert "## How does AirDive compare with other systems?" in readme
    assert "f96f2e5fd1b59612189674348385152980548333" in readme
    for doc in (home.split('id="external"', 1)[1].split("</section>", 1)[0], readme):
        for value in ("2612.09399v1", "2609.32862", "2612.08663v1", "2610.12099v1",
                      "89.75%", "99.8%",
                      "73/80", "58/80", "127/160", "108/160", "116/160", "6,483", "7,511",
                      "170", "1,198", "FoundationStereo", "+2.90 pp", "+31.57 pp", "2,583", "2,496"):
            assert value in doc, value

    # A task can contribute at most 50 more successes than EVA per condition.
    # EVA supplies aggregate rates only, so these are bounds, not per-task scores.
    bounds = home.split('id="spatialBounds"', 1)[1].split("</table>", 1)[0]
    for label, indices in (("Position", [4]), ("Task", [5]), ("Both", [4, 5])):
        a = sum(counts[i] for i in indices)
        b = sum(opus[i] for i in indices)
        n = 500 * len(indices)
        floor = a - b - 50 * len(indices)
        assert floor > 0
        row = bounds.split(">" + label + "</th>", 1)[1].split("</tr>", 1)[0]
        assert re.findall(r"<td>(.*?)</td>", row) == [
            f"{a:,}/{n:,}", f"{b:,}/{n:,}", f"+{a-b}", f"≥ +{floor}"]
        assert f"+{floor} over {n - 50 * len(indices)} starts" in readme


def test_spatial_motion_and_dispatch():
    with (DOCS.parent / "results/checkpoint/pro-joint.csv").open(encoding="utf8") as f:
        pro = list(csv.DictReader(f))
    home = (DOCS / "replays.html").read_text(encoding="utf8")
    figure = home.split('class="earlyProgress"', 1)[1].split("</figure>", 1)[0]
    for suite in ("Object", "Spatial"):
        omitted = motion = progress = 0
        for axis, label in (("swap", "position"), ("task", "task")):
            group = [r for r in pro if r["family"] == "libero_" + suite.lower() and r["axis"] == axis]
            assert len(group) == 500 and all(float(r["request_ms"]) > 0 for r in group)
            solved = [r for r in group if r["success"] == "1"]
            omitted += sum(r["ranked"] == "0" for r in solved)
            m, p = [{r["uid"] for r in solved if r[key] and float(r[key]) <= 100}
                    for key in ("motion_ms", "progress_ms")]
            assert p == (m if suite == "Spatial" else set())
            motion += len(m)
            progress += len(p)
            line, = [li for li in figure.splitlines() if suite + " · " + label in li]
            assert f'--motion:{len(m)/5:g}%;--progress:{len(p)/5:g}%' in line
            assert f'<b>{len(m)} {"progress" if p else "motion"}</b>' in line
        if suite == "Spatial":
            assert (motion, progress, omitted) == (789, 789, 861)
        else:
            assert (motion, progress) == (925, 0)
    for doc in (home, (DOCS / "study-guide.md").read_text(encoding="utf8")):
        assert all(f"{n}/1,000" in doc for n in (925, 789, 861))


def test_k9d_task_sensitivity():
    with ZipFile(PAPER / "AirDive-TR-sources.zip") as tr:
        rows = _rows(tr, "cross/indices.csv")
    groups = {}
    for row in rows:
        groups.setdefault((row["suite"], row["axis"]), []).append(row)
    assert len(groups) == 16

    def margin(r):
        return int(r["airdive_only"]) - int(r["k9d_only"])

    def scores(group):
        return tuple(sum(int(r["both"]) + int(r[key]) for r in group)
                     for key in ("airdive_only", "k9d_only"))

    assert [key for key, g in groups.items() if sum(map(margin, g)) > 0] == [("Spatial", "Semantic")]
    semantic = groups[("Spatial", "Semantic")]
    assert len(semantic) == 10 and all(r["starts"] == "50" for r in semantic)
    assert scores(semantic) == (486, 469)
    assert tuple(sum(int(r[k]) for r in semantic) for k in ("airdive_only", "k9d_only")) == (25, 8)
    largest = max(semantic, key=margin)
    assert largest["task"] == "4" and scores([largest]) == (50, 29)
    assert scores([r for r in semantic if r != largest]) == (436, 440)
    for doc in ((DOCS / "replays.html").read_text(encoding="utf8"),
                (DOCS / "study-guide.md").read_text(encoding="utf8")):
        for pair in ("486/500 vs. 469/500", "50/50 vs. 29/50", "436/450 vs. 440/450"):
            assert pair in doc


def test_skill_selection_evidence(tmp_path):
    """The three source archives agree with the released controller records."""
    import sys
    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as tr, \
            ZipFile(PAPER / 'AirDive-sources.zip') as main, \
            ZipFile(PAPER / 'AirDive-evidence.zip') as report:
        for folder, data in [('selection', 'groups.csv'), ('order', 'arms.csv'),
                             ('feedback', 'trace.csv')]:
            dest = tmp_path / folder
            dest.mkdir()
            for name in (data, 'check.py', 'README.md'):
                rel = f'{folder}/{name}'
                contents = tr.read(rel)
                assert contents == main.read('evidence/' + rel)
                assert contents == report.read('AirDive-Evidence/report/' + rel)
                (dest / name).write_bytes(contents)
        results = DOCS.parent / 'results'
        (tmp_path / 'indices.csv').write_bytes(tr.read('cross/indices.csv'))
        for folder, flags in [('order', ['--source', results / 'paired-ranking.json']),
                              ('selection', ['--pro', results / 'checkpoint/pro-joint.csv',
                                             '--indices', tmp_path / 'indices.csv']),
                              ('feedback', [])]:
            subprocess.run([sys.executable, '-IBS', 'check.py', *flags],
                           cwd=tmp_path / folder, check=True)


def test_position_task_comparison():
    """Check all 30 signs, the two contributions to the mean and seven case rows."""
    # RoboFoundry Tables 10–12, ordinary Position columns, in native task order.
    # Keep the rates as reported, including values that 50 binary trials cannot yield.
    foundry = {
        'Object': [98, 98, 100, 97, 96, 88, 97, 98, 88, 100],
        'Goal': [71, 99, 95, 90, 100, 71, 98, 95, 90, 71],
        'Spatial': [98, 89, 89, 88, 88, 98, 97, 88, 97, 88],
    }
    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as tr:
        data = _rows(tr, 'cross/indices.csv')
    groups = {(r['suite'], int(r['task'])): r for r in data
              if r['axis'] == 'Position' and r['suite'] in foundry}
    assert len(groups) == 30
    home = (DOCS / 'replays.html').read_text(encoding='utf8')
    study = home.split('id="positionStudy"', 1)[1].split('class="comparisonGrid spatialStudy"', 1)[0]
    heat = study.split('id="positionMap"', 1)[1].split('</table>', 1)[0]
    cases = study.split('id="positionCases"', 1)[1].split('</table>', 1)[0]
    readme = (DOCS / "study-guide.md").read_text(encoding='utf8')
    margins, examples, zero = {}, {}, set()
    totals = [0, 0, 0]
    for suite, rates in foundry.items():
        row = heat.split('>' + suite + '</th>', 1)[1].split('</tr>', 1)[0]
        expected = []
        for task, rf in enumerate(rates):
            key = suite, task
            r = groups[key]
            assert r['starts'] == '50'
            joint, k9d = (int(r['both']) + int(r[k]) for k in ('airdive_only', 'k9d_only'))
            totals = [x + y for x, y in zip(totals, (joint * 2, rf, k9d * 2))]
            margin = margins[key] = joint * 2 - rf
            if not joint:
                zero.add(key)
            if not joint or (joint > k9d and margin > 0):
                examples[key] = (f'{joint}/50', f'{rf}%', f'{k9d}/50')
            kind = 'higher' if margin > 0 else 'zero' if not joint else 'lower' if margin else 'tie'
            signed = f'{margin:+}' if margin else '0'
            expected.append((kind, signed.replace('-', '−')))
        assert re.findall(r'<td class="(\w+)">([^<]+)</td>', row) == expected
    assert len(examples) == 7 and len(zero) == 4
    assert cases.count('<th scope="row">') == 7
    for (suite, task), values in examples.items():
        case = cases.split(f'>{suite} {task} · ', 1)[1].split('</tr>', 1)[0]
        assert tuple(re.findall(r'<td>([^<]+)</td>', case)) == values
        assert f'| {suite} {task} · ' + case.split('</th>')[0] + ' | ' + ' | '.join(values) + ' |' in readme
    assert sum(int(groups[k]['k9d_only']) for k in zero) == 195
    with (DOCS.parent / 'results/checkpoint/pro-joint.csv').open(encoding='utf8') as f:
        misses = [r for r in csv.DictReader(f) if r['axis'] == 'swap'
                  and (r['family'].split('_')[1].title(), int(r['task'])) in zero]
    assert len(misses) == 200 and all(r['progress_ms'] and r['success'] == '0' for r in misses)
    assert sum(r['n_steps'] == r['budget'] for r in misses) == 2
    assert (sum(d > 0 for d in margins.values()), sum(d == 0 for d in margins.values()),
            sum(d < 0 for d in margins.values())) == (19, 1, 10)
    loss = sum(margins[k] for k in zero)
    assert (loss, sum(margins.values()) - loss) == (-358, 34)
    for doc in (study, readme):
        assert all(f'{v/30:.2f}%' in doc for v in totals)
        assert all(v in doc for v in ('−11.93', '+1.13', '10.80', '196/200', '2/200', '195/200'))


def test_task_evidence_archives(tmp_path):
    """All downloads must reproduce the external comparisons and endpoint counts."""
    import sys
    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as tr, \
            ZipFile(PAPER / 'AirDive-sources.zip') as main, \
            ZipFile(PAPER / 'AirDive-evidence.zip') as report:
        for folder, datasets in [('k9tasks', ('groups.csv', 'tasks.csv')),
                                 ('foundry', ('tasks.csv',)),
                                 ('stops', ('events.csv', 'stalls.csv')),
                                 ('channels', ('channels.csv', 'conveyor.csv'))]:
            dest = tmp_path / folder
            dest.mkdir()
            for name in (*datasets, 'check.py', 'README.md'):
                rel = f'{folder}/{name}'
                payload = tr.read(rel)
                assert payload == main.read('evidence/' + rel)
                assert payload == report.read('AirDive-Evidence/report/' + rel)
                (dest / name).write_bytes(payload)
        indices = tmp_path / 'indices.csv'
        indices.write_bytes(tr.read('cross/indices.csv'))
        for folder, flags in [('k9tasks', ['--indices', indices]),
                              ('foundry', ['--indices', indices]),
                              ('stops', ['--groups', tmp_path / 'k9tasks/groups.csv']),
                              ('channels', [])]:
            subprocess.run([sys.executable, '-IBS', 'check.py', *flags],
                           cwd=tmp_path / folder, check=True)


def test_visual_evidence_archives(tmp_path):
    """All three downloads carry the same five datasets and offline checkers."""
    import sys
    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as tr, \
            ZipFile(PAPER / 'AirDive-sources.zip') as main, \
            ZipFile(PAPER / 'AirDive-evidence.zip') as report:
        for folder in ('can', 'development', 'tools', 'versions', 'atlas'):
            dest = tmp_path / folder
            dest.mkdir()
            copies = []
            for archive, root in ((tr, ''), (main, 'evidence/'),
                                  (report, 'AirDive-Evidence/report/')):
                prefix = root + folder + '/'
                names = [n[len(prefix):] for n in archive.namelist()
                         if n.startswith(prefix) and not n.endswith('/')]
                assert len(names) == len(set(names))
                assert 'check.py' in names and any(n.endswith('.csv') for n in names)
                if folder == 'atlas':
                    assert any(n.endswith('.png') for n in names)
                copies.append({n: archive.read(prefix + n) for n in names})
            assert copies[0] == copies[1] == copies[2], folder
            for name, data in copies[0].items():
                assert Path(name).name == name and name not in ('.', '..')
                (dest / name).write_bytes(data)
            subprocess.run([sys.executable, '-IBS', 'check.py'], cwd=dest, check=True)
        groups = tmp_path / 'k9.csv'
        groups.write_bytes(tr.read('k9tasks/groups.csv'))
        rates = tmp_path / 'rates.csv'
        rates.write_bytes(tr.read('foundry/tasks.csv'))
        subprocess.run([sys.executable, '-IBS', 'check.py', '--groups', groups,
                        '--foundry', rates, '--results', DOCS.parent / 'results'],
                       cwd=tmp_path / 'versions', check=True)


def test_figure_files_and_can_measurements():
    """The linked image and caption use the same evidence as the two papers."""
    from math import hypot
    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as tr, \
            ZipFile(PAPER / 'AirDive-sources.zip') as main:
        for name in ('overview.png', 'drawer.png', 'handover.png'):
            data = tr.read(name)
            assert data.startswith(b'\x89PNG\r\n\x1a\n') and main.read(name) == data
            if name == 'overview.png':
                assert (DOCS / 'figures' / name).read_bytes() == data
        pairs = _rows(tr, 'can/observations.csv')
        binding = _rows(tr, 'can/binding.csv')
    pair, = [r for r in pairs if int(r['pair']) == 12]
    shift = hypot(*(float(pair[f'soup_{axis}_mm']) - float(pair[f'approach_{axis}_mm'])
                    for axis in ('x', 'y')))
    assert round(shift, 3) == 0.521
    assert {int(r['pair']) for r in binding} == {9, 11, 12}
    samples = sum(int(r['wall_shared']) + int(r['lid_shared']) for r in binding)
    assert samples == 1007
    home = (DOCS / 'replays.html').read_text(encoding='utf8')
    overview = home.split('id="canOverview"', 1)[1].split('</figure>', 1)[0]
    assert 'href="figures/overview.png"' in overview and 'src="figures/overview.png"' in overview
    readme = (DOCS / "study-guide.md").read_text(encoding='utf8')
    assert 'docs/figures/overview.png' in readme
    for doc in (overview, readme):
        assert f'{shift:.3f} mm' in doc and f'{samples:,}' in doc


def test_drawer_gain_breakdown():
    """Recompute the nested bars, 200-start table and terminal outcome strips."""
    from collections import Counter
    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as tr:
        groups = _rows(tr, 'versions/groups.csv')
        ends = _rows(tr, 'versions/endpoints.csv')
    drawer = {r['axis']: r for r in groups if r['suite'] == 'Goal' and r['task'] == '3'}
    assert len(groups) == 160 and set(drawer) == {'Semantic', 'Object', 'Position', 'Task'}
    gains = sum(int(r['gained']) for r in groups)
    extra = sum(int(r['new_k9d_miss']) for r in groups)
    retained = sum(int(r['kept_k9d_miss']) for r in groups)
    upper = sum(int(r['new_k9d_miss']) for r in drawer.values())
    assert (gains, extra, retained, upper) == (404, 33, 137, 23)
    home = (DOCS / 'replays.html').read_text(encoding='utf8')
    assert home.count('id="drawerStudy"') == 1
    study = home.split('id="drawerStudy"', 1)[1].split('id="positionStudy"', 1)[0]
    assert all(str(v) in study for v in (gains, retained, retained + extra))
    labels = [int(v) for v in re.findall(r'<strong>(\d+)</strong>', study.split('class="note"', 1)[0])]
    assert labels == [gains - extra, extra, upper, extra - upper]
    bars = [int(v) for v in re.findall(r'style="flex:(\d+)"', study)]
    assert bars[:4] == labels
    counts = study.split('id="drawerCounts"', 1)[1].split('</table>', 1)[0]
    columns = ('original', 'joint', 'k9d')
    expected = {axis: [int(r[c]) for c in columns] for axis, r in drawer.items()}
    expected['Total / 200'] = [sum(col) for col in zip(*expected.values())]
    assert expected['Total / 200'] == [96, 176, 165]
    for label, values in expected.items():
        row = counts.split(f'>{label}</th>', 1)[1].split('</tr>', 1)[0]
        assert list(map(int, re.findall(r'<td>(\d+)</td>', re.sub(r'</?strong>', '', row)))) == values
    phases = Counter(r['joint_end'] for r in ends)
    order = ('place bowl', 'lift bowl', 'no applicable skill',
             'release packet', 'lower to packet', 'raise packet')
    assert bars[4:] == [phases[p] for p in order] == [34, 11, 5, 46, 3, 1]
    assert list(map(int, re.findall(r'<li><b>(\d+)</b>', study))) == bars[4:]
    for axis in ('Object', 'Task'):
        won = [r for r in ends if r['axis'] == axis and r['joint_success'] == '1']
        failed = sum(r['k9d_success'] == '0' for r in won)
        assert failed == int(drawer[axis]['new_k9d_miss'])
        assert f'{failed} of the {len(won)}' in study
        assert all(r['joint_drawer'] == '1' and r['joint_ranked'] == '0' for r in won)


def test_profile_embeds_measured_ranks():
    html = (DOCS / 'replays.html').read_text(encoding='utf8')
    assert {'actionChecks', 'spatialProfile', 'spatialK', 'developmentBlock'} <= Page('replays.html').anchors
    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as tr:
        data = [r for r in _rows(tr, 'frontier/rates.csv')
                if r['axis'] == 'Task' and r['suite'] == 'Spatial']
    assert len(data) == 10
    rates = [sorted(int(r[key]) * unit for r in data)
             for key, unit in [('joint', 2), ('foundry_pct', 1), ('k9d', 2)]]
    rows = html.split('id="spatialRates"', 1)[1].split('</table>', 1)[0]
    assert 'id="spatialK" type="range" min="1" max="10" step="1" value="4"' in html
    for key, sample in zip(('joint', 'foundry', 'k9d'), rates):
        row = rows.split(f'class="rank-{key}"', 1)[1].split('</tr>', 1)[0]
        assert [int(v) for v in re.findall(r'<td[^>]*>(\d+)</td>', row)] == sample
        assert row.count('class="inMean"') == 4
        assert f'>{sum(sample[:4])/4:.1f}%</output>' in row
    for k in range(1, 11):
        a, f, ref = (sum(s[:k]) for s in rates)
        assert a > f and (a > ref) == (k <= 4)


def test_spatial_and_development_endpoints():
    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as tr:
        spatial = _rows(tr, 'panels/spatial.csv')
        block = _rows(tr, 'panels/block.csv')
        thresholds = _rows(tr, 'panels/sensitivity.csv')
    assert len(spatial) == 500 and len(block) == 20 and len(thresholds) == 108
    assert all(r['original'] == r['joint'] for r in spatial)
    assert [sum(int(r[k]) for r in spatial) for k in ['joint', 'k9d']] == [483, 485]
    cabinet = [r for r in spatial if r['task'] in {'3', '4', '7'}]
    missed = [r for r in cabinet if int(r['joint']) == 0]
    assert len(cabinet) == 150 and len(missed) == 10
    assert all(int(r['steps']) == 220 and float(r['progress_ms']) < 81 for r in missed)
    assert sum(r['final_phase'] == 'release' for r in missed) == 9
    assert all(float(r['earlier_max']) < 0.5 and float(r['first_ratio']) > 5 for r in thresholds)
    for arm, early, both in [('A', 6, 0), ('B', 10, 4)]:
        data = [r for r in block if r['version'] == arm]
        timely = [r for r in data if float(r['feedback_ms']) < 5000]
        assert len(data) == 10 and len(timely) == early
        assert sum(int(r['success']) for r in data) == 4
        assert sum(int(r['success']) for r in timely) == both


def test_figure_sources_and_web_copies():
    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as tr, \
            ZipFile(PAPER / 'AirDive-sources.zip') as paper, \
            ZipFile(PAPER / 'AirDive-evidence.zip') as evidence:
        for sub in ('frontier', 'diagnose', 'traces', 'scenes', 'panels', 'probes', 's0', 'lift', 'outcomes', 'screen', 'ambiguity', 'pickup', 'review', 'relation', 'coverage', 'duplicate', 'robust', 'cost', 'refresh', 'retry', 'shift', 'natural', 'opening', 'positive'):
            for key in [n for n in tr.namelist() if n.startswith(sub + '/')]:
                assert tr.read(key) == paper.read('evidence/' + key) == evidence.read('AirDive-Evidence/report/' + key)
            assert tr.read(sub + '/README.md') and tr.read(sub + '/check.py')
        for key in ['method.png', 'frontier.png', 'spatial.png', 'block.png', 'readout.png', 'support.png', 'cost.png', 'alignment.png']:
            assert (DOCS / 'figures' / key).read_bytes() == tr.read(key) == paper.read(key)
            assert 'figures/' + key in Page('replays.html').targets
        assert evidence.read('AirDive-Evidence/report/readout.png') == tr.read('readout.png')


def _decision_section():
    home = (DOCS / 'replays.html').read_text(encoding='utf8')
    assert home.count('id="decisionEvidence"') == 1
    return home.split('id="decisionEvidence"', 1)[1].split('</section>', 1)[0]


def test_skill_order_replay_and_negated_bowl_pairs():
    from collections import Counter

    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as tr:
        starts = _rows(tr, 'probes/starts.csv')
        pairs = _rows(tr, 's0/pairs.csv')
    assert len({(r['split'], r['suite'], r['task'], r['index']) for r in starts}) == len(starts) == 452
    routed = [r for r in starts if r['routed'] == '1']
    assert Counter(r['candidates'] for r in routed) == {'0': 307, '1': 144}
    assert all(r['attempts_changed'] == r['choice_equal'] == r['trace_equal'] == '1'
               and r['fixed'] == r['scores'] for r in routed)
    wins = sum(int(r['fixed']) for r in routed)
    assert wins == 64 and sum(int(r['steps']) > 0 for r in routed) == 396

    # This contrast uses only inputs that took the ranked path and waited locally.
    waiting = [r for r in routed if int(r['holds']) > 0]
    assert len(waiting) == 238 and all(bool(r['no_wait']) == (int(r['holds']) > 0) for r in routed)
    assert Counter(r['fixed'] + r['no_wait'] for r in waiting) == {'00': 183, '01': 7, '10': 4, '11': 44}
    assert all(r['task'] == '5' and r['suite'] in {'goal', 'goal_lan'} and r['holds'] == '2'
               for r in waiting if r['fixed'] != r['no_wait'])

    s0 = {r['index']: r for r in routed if r['suite'] == 'spatial_task' and r['task'] == '0'}
    assert len(pairs) == len(s0) == 18 and set(s0) == {r['index'] for r in pairs}
    for r in pairs:
        src = s0[r['index']]
        assert (r['fixed_first'], r['rank_first']) == ('groceries', 'compound')
        assert r['fixed_second'] == r['rank_second'] == src['selected'] == 'bowls'
        assert r['fixed_win'] == r['rank_win'] == src['fixed']
        assert r['steps'] == src['steps'] and r['same_historical_state'] == '0'
        for field in ('commands', 'trace'):
            assert r['fixed_' + field] == r['rank_' + field] and len(r['fixed_' + field]) == 64
    steps = sum(int(r['steps']) for r in pairs)
    assert steps == 2448 and sum(int(r['rank_win']) for r in pairs) == 16
    html = _decision_section()
    assert f'{len(routed)}/{len(routed)}' in html and f'{wins}/{len(routed)}' in html
    assert f'{steps:,}' in html and '16/18' in html and '48/238 to 51/238' in html


def test_lift_cutoff_table_and_all_slider_values():
    import json
    from decimal import Decimal

    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as tr:
        records = _rows(tr, 'lift/lift.csv')
    lifts = [r for r in records if r['lift_q']]
    assert len(records) == 751 and len(lifts) == 735
    assert all(r['success'] == '0' for r in records if not r['lift_q'])
    cabinet = [r for r in lifts if r['axis'] == 'task' and r['task'] in {'3', '4', '7'}]
    assert len(cabinet) == 57 and max(float(r['lift_mm']) for r in cabinet) == 6.86
    failed = [r for r in cabinet if r['success'] == '0']
    won = [r for r in cabinet if r['success'] == '1']
    assert {220 - int(r['lift_end']) for r in failed} == {112, 113, 114}
    assert max(float(r['lift_q']) for r in failed) < min(float(r['lift_q']) for r in won)

    # The cabinet lifts are a subset of the full curve. Compare strict cutoffs
    # on the released decimal readings without floating-point rounding.
    samples = [[Decimal(r['lift_q']) for r in group if r['success'] == verdict]
               for group in (cabinet, lifts) for verdict in ('0', '1')]
    totals = [len(values) for values in samples]
    assert totals == [6, 51, 66, 669]
    script = (DOCS / 'project.js').read_text(encoding='utf8')
    curve, _ = json.JSONDecoder().raw_decode(script.split('const liftCounts = ', 1)[1])
    assert curve == [[sum(q * 100 < i for q in values) for values in samples] for i in range(1, 11)]
    html = _decision_section()
    assert 'id="liftGate" type="range" min="1" max="10" step="1" value="3"' in html
    assert 'id="liftCutoff" for="liftGate">0.03</output>' in html
    ids = ('cabCaught', 'cabFalse', 'allCaught', 'allFalse')
    for key, count, total in zip(ids, curve[2], totals):
        assert f'<b id="{key}">{count}</b> / {total}' in html
    assert f'id="liftMissed">{totals[2] - curve[2][2]}</strong>' in html
    assert '112–114 steps' in html and '6.86 mm' in html


def test_external_endpoints_on_selected_tasks():
    from collections import Counter

    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as tr:
        records = _rows(tr, 'outcomes/outcomes.csv')
        spatial = {(r['task'], r['index']): r for r in _rows(tr, 'panels/spatial.csv')}
        groups = _rows(tr, 'k9tasks/groups.csv')
    task_keys = {('Spatial', t, 'Task') for t in ('0', '3', '4', '7')}
    task_keys.update(('Goal', '3', axis) for axis in ('Semantic', 'Object', 'Position', 'Task'))

    def key(r):
        return r['suite'], r['task'], r['axis']

    assert len(records) == 400 and {key(r) for r in records} == task_keys
    totals = {key(r): r for r in groups}
    for task in task_keys:
        rows = [r for r in records if key(r) == task]
        assert {int(r['index']) for r in rows} == set(range(50))
        for field in ('airdive', 'k9d'):
            assert sum(int(r[field]) for r in rows) == int(totals[task][field])
    for r in records:
        if r['suite'] == 'Spatial':
            match = spatial[r['task'], r['index']]
            assert (r['airdive'], r['k9d']) == (match['joint'], match['k9d'])
        assert (r['air_endpoint'] == 'success') == (r['airdive'] == '1')
        assert (r['k9_endpoint'] == 'success') == (r['k9d'] == '1')

    s0 = [r for r in records if r['task'] == '0']
    assert Counter(r['k9_endpoint'] for r in s0 if r['airdive'] == '1') == {
        'success': 36, 'unmet': 6, 'limit': 3, 'grasp': 1}
    assert Counter(r['air_endpoint'] for r in s0 if r['k9d'] == '1') == {
        'success': 36, 'no_command': 1, 'below_limit': 1}
    drawer = [r for r in records if r['suite'] == 'Goal']
    failures = [r for r in drawer if r['k9d'] == '0']
    assert len(drawer) == 200 and len(failures) == 35
    assert all(r['k9_endpoint'] == 'limit' for r in failures)
    assert sum(int(r['airdive']) for r in failures) == 24
    assert sum(r['k9d'] == '1' and r['airdive'] == '0' for r in drawer) == 13
    html = _decision_section()
    assert all(token in html for token in ('35 failures', '200 starts', '24 of those', '13 others'))


def test_pickup_case_at_the_two_run_cutoff():
    """Check the first two recorded runs of the separate pickup diagnostic."""
    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as tr, ZipFile(PAPER / 'AirDive-sources.zip') as paper:
        revised, earlier = _rows(tr, 'probes/pickup.csv')
        texts = [tr.read('benchmark.tex').decode(), paper.read('AirDive_ICML2027.tex').decode()]
    runs = (revised, earlier)
    assert [(r['period'], r['arm'], r['steps'], r['success']) for r in runs] == [
        ('1', 'C', '101', '0'), ('2', 'B', '155', '0')]
    assert all(revised[k] != earlier[k] for k in ('reset_rgb', 'controller_rgb'))
    assert (revised['holding'], revised['lift_step']) == ('1', '83')
    assert (revised['wrist_queries'], revised['wrist_detections']) == ('3', '0')
    assert float(revised['grasp_opening']) > float(revised['lift_opening'])
    assert not any(earlier[k] for k in ('grasp_opening', 'lift_opening', 'lift_error_mm', 'wrist_queries'))
    values = [f"{float(r['feedback_ms']) / 1000:.3f}" for r in runs]
    values += [revised[k] for k in ('grasp_opening', 'lift_opening', 'lift_error_mm')]
    assert values == ['1.776', '1.747', '0.176', '0.016', '0.6']
    for text in texts:
        section = text.split('stainless steel nail clippers.', 1)[1][:1600]
        assert all(value in section for value in values)


def test_recorded_development_videos():
    """Every video, poster and synchronized pair must match its replay index."""
    import csv
    from hashlib import sha256
    from html.parser import HTMLParser

    class Gallery(HTMLParser):
        def __init__(self):
            super().__init__()
            self.movies = {}
            self.feed((DOCS / 'replays.html').read_text())

        def handle_starttag(self, tag, attrs):
            if tag == 'video':
                fields = dict(attrs)
                assert {'controls', 'muted', 'playsinline', 'aria-label'} <= fields.keys()
                assert fields['preload'] == 'none'
                assert fields['src'] not in self.movies
                self.movies[fields['src']] = fields

    videos = Gallery().movies
    folder = DOCS / 'videos'
    with (folder / 'records.csv').open() as f:
        records = list(csv.DictReader(f))
    assert len(videos) == len(records) == 22
    assert sum(int(r['steps']) for r in records) == 4350
    assert sum(int(r['success']) for r in records) == 16
    by_clip = {r['clip']: r for r in records}
    assert {p.stem for p in folder.glob('*.mp4')} == set(by_clip)
    for name, row in by_clip.items():
        tag = videos['videos/' + name + '.mp4']
        assert tag['poster'] == 'videos/' + name + '.jpg'
        assert (DOCS / tag['poster']).read_bytes().startswith(b'\xff\xd8')
        mp4 = (DOCS / tag['src']).read_bytes()
        assert sha256(mp4).hexdigest() == row['film_sha256']
        assert b'avc1' in mp4 and 0 < mp4.index(b'moov') < mp4.index(b'mdat')
        assert int(row['fps']) == 20 and int(row['frames']) == 1 + int(tag['data-steps'])
        assert 0 <= int(row['poster_step']) <= int(row['steps']) <= int(row['limit'])
        if row['arm'] == 'reference':
            other = by_clip[name.replace('-reference', '-combined')]
            assert all(row[key] == other[key] for key in
                       ('state_sha256', 'image_sha256', 'instruction', 'limit', 'index'))
            assert (row['success'], other['success']) == ('0', '1')
    assert sum(r['arm'] == 'reference' for r in records) == 4
    with ZipFile(PAPER / 'AirDive-sources.zip') as src:
        main = src.read('AirDive_ICML2027.tex').decode()
        assert all(pic in main and src.read(pic) for pic in ('bowlsteps.png', 'drawersteps.png'))


def test_benchmark_inventory_and_review_controls():
    import json
    from collections import Counter

    home = (DOCS / 'replays.html').read_text(encoding='utf8')
    readme = (DOCS / "study-guide.md").read_text(encoding='utf8')
    assert all(home.count('id="' + key + '"') == 1
               for key in ['allBenchmarks', 'queryResults', 'sourceReview'])
    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as tr:
        screens = _rows(tr, 'screen/groups.csv')
        lifts = [r for r in _rows(tr, 'lift/lift.csv') if r['lift_q']]
        review = _rows(tr, 'review/layouts.csv')
        planned = _rows(tr, 'ambiguity/design.csv')
        relation = _rows(tr, 'relation/relation.csv')
        cabinet = _rows(tr, 'relation/cabinet.csv')
        inventory = _rows(tr, 'coverage/groups.csv')
        reward = _rows(tr, 'coverage/reward.csv')
        tools = _rows(tr, 'pickup/tools.csv')
        pickup = _rows(tr, 'pickup/runs.csv')
        assert tr.read('support.png') == (DOCS / 'figures/support.png').read_bytes()
    assert len(planned) == 192 and len({r['block'] for r in planned}) == 36
    assert Counter(r['study'] for r in planned) == {'P01': 96, 'P02': 48, 'P03': 48}
    assert len(relation) == 96 and all(r['hit'] == r['success'] == '1' for r in relation)
    assert len({(r['group'],r['layout']) for r in relation}) == 8
    assert len(cabinet) == 48 and all(r['retry'] == '0' for r in cabinet)
    assert sum(int(r['success']) for r in cabinet) == 44
    assert len(pickup) == len(tools) == 4 and all(r['success'] == '0' for r in tools + pickup)
    assert len(review) == 48 and len({r['layout'] for r in review}) == 16
    controls = [json.loads(s) for s in re.findall(r'data-results="(\[\[.*?\]\])"',home)]
    assert len(controls) == 5
    for scope, values in zip(['all','negation','adjacency','cabinet','object'], controls):
        for i,mode in enumerate(['never','always','selective']):
            group = [r for r in review if r['mode']==mode and scope in ('all',r['group'])]
            assert values[i] == [len(group), sum(int(r['success']) for r in group),
                                 sum(int(r['queries']) for r in group),
                                 sum(r['source_review'] in ('overhead','reread') for r in group),
                                 sum(r['lift_review'] in ('overhead','reread') for r in group)]
    assert controls[0] == [[16,10,30,0,0],[16,11,62,16,15],[16,11,36,2,3]]
    assert len(screens) == 40 and len(lifts) == 735
    flags = [r for r in screens if r['cabinet']=='1']
    assert [sum(int(r[k]) for r in flags) for k in ('n','failures','checks','hits','rank_hits')] == [113,16,41,16,12]
    top = sorted(lifts, key=lambda r: -float(r['grasp_mm']))
    assert float(top[40]['grasp_mm']) > float(top[41]['grasp_mm'])
    assert sum(r['success']=='0' for r in top[:41]) == 17
    assert home.count('data-scope=') == 18
    for key in {(r['benchmark'],r['arm']) for r in inventory}:
        subset = [r for r in inventory if (r['benchmark'],r['arm']) == key]
        result = '{:,}/{:,}'.format(*(sum(int(r[k]) for r in subset) for k in ['successes','starts']))
        assert all(key[0] in doc and result in doc for doc in (home,readme))
    assert len(reward) == 3 and round(sum(float(r['mean_reward']) for r in reward)/3,2) == 0.28
    assert all('0.28 reward' in doc and '6,300 planned' in doc for doc in (home,readme))


def test_review_costs_and_gripper_interventions():
    from statistics import median
    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as tr:
        timing = _rows(tr, 'cost/cost.csv')
        faults = _rows(tr, 'refresh/trials.csv')
        retry = _rows(tr, 'retry/trials.csv')
    assert (len(timing), len(faults), len(retry)) == (48,120,12)
    records = {(r['layout'], r['mode']):r for r in timing}
    def savings(field):
        return [float(r[field])-float(records[k,'selective'][field])
                for (k,m),r in records.items() if m=='always' and r[field]]
    first = savings('first_mm_ms')
    assert len(first)==15 and min(first)>0 and round(median(first),2)==29.56
    assert sum(d>0 for d in savings('control_ms'))==9
    for stable, totals in [(False,[40,24,0,16,16]),(True,[35,21,0,14,14])]:
        rows=[r for r in faults if not stable or (int(r['contact']) and float(r['drift_mm'])<=5)]
        assert len(rows)==(105 if stable else 120)
        for arm,total in zip(['both','lift','none','trigger','random'],totals):
            runs=[r for r in rows if r['policy']==arm]
            assert sum(int(r['extra']) for r in runs)==total
            assert all(int(r['success'])==(r['case']=='clean') for r in runs)
    assert sorted(int(r['steps']) for r in retry if r['success']=='1') == [191,191,225]
    for token in ('29.56','735','225'):
        for path in (DOCS/'replays.html', DOCS / "study-guide.md"):
            assert token in path.read_text(encoding='utf8')
    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as tr:
        shift = _rows(tr,'natural/trials.csv')
        shallow = _rows(tr,'opening/trials.csv')
        high = _rows(tr,'positive/trials.csv')
    assert len(shift)==len(high)==192 and len(shallow)==96
    assert all(r['success']=='1' and r['trigger']=='0' for r in shallow)
    pair=[r for r in shift if r['case']=='offset' and r['cap']=='220' and r['policy']=='feedback']
    failure,=[r for r in pair if r['success']=='0']
    center=float(failure['review_shift_mm'])
    gap=float(failure['view_gap_mm'])
    assert round(center-gap/2,2)==18.56 and gap<10
    js = (DOCS/'project.js').read_text(encoding='utf8')
    assert str(center) in js and str(gap) in js
    for cap in ['220','300']:
        for case in ['clean','offset']:
            for arm,n in [('base',0),('stop',0),('direct',4),('review',0),('feedback',3),('random',3)]:
                group=[r for r in high if r['policy']==arm and r['cap']==cap and r['case']==case]
                assert len(group)==8 and sum(int(r['success']) for r in group)==(8 if case=='clean' else n)
    for key in ('100.043','99.884','18.872'):
        assert all(key in path.read_text(encoding='utf8') for path in (DOCS/'replays.html', DOCS / "study-guide.md"))


def test_postscore_withdrawal():
    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as tr:
        trials = _rows(tr, 'crossed/trials.csv')
        records = _rows(tr, 'crossed/withdrawal.csv')
        replay = _rows(tr, 'relocate/trials.csv')
    assert len(trials) == len(records) == 132 and len(replay) == 180
    def key(row):
        return tuple(row[k] for k in ('sample', 'layout', 'condition', 'arm'))
    by_key = {key(row): row for row in records}
    assert len(by_key) == len(trials) and set(by_key) == set(map(key, trials))
    page = (DOCS / 'replays.html').read_text(encoding='utf8')
    interrupted = []
    for row in trials:
        trace = by_key[key(row)]['predicate_01_32']
        assert len(trace) == 32 and trace[-1] == row['success']
        if row['success'] == '1' and '0' in trace:
            assert trace.count('0') == 1
            interrupted.append(row['layout'])
        if key(row)[:3] == ('new', '3', 'shallow'):
            assert trace == ('110' + '1'*29 if row['arm'].startswith('old') else '1'*32)
            assert f'data-predicate="{trace}"' in page
    assert len(interrupted) == 11 and len(set(interrupted)) == 5
    for center in ('old', 'new'):
        for rule in ('free', 'confirm'):
            group = [row for row in trials if row['sample'] == 'new' and
                     row['condition'] == 'shallow' and row['arm'] == center+'_'+rule]
            assert len(group) == 8 and sum(int(row['success']) for row in group) == 4
            assert sum(int(row['stable']) for row in group) == (3 if center == 'old' else 4)
            assert sum(int(row['retry']) for row in group) == (6 if rule == 'free' else 5)


def test_retry_reserve_and_archived_disagreements():
    from decimal import Decimal
    import json
    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as tr:
        rows = _rows(tr, 'lift/lift.csv')
        assert 'reserve/check.py' in tr.namelist()
    remaining = [[], []]
    for row in rows:
        if not row['lift_q']:
            continue
        q = Decimal(row['lift_q'])
        diff = abs(q - Decimal(row['grasp_q']))
        if (q > Decimal('0.18')) != (diff > Decimal('0.09')):
            remaining[int(row['success'])].append(220-int(row['lift_end']))
    html = (DOCS/'replays.html').read_text(encoding='utf8')
    saved = json.loads(html.split('data-remaining="', 1)[1].split('"', 1)[0])
    assert saved == list(map(sorted, remaining))
    assert len(saved[1]) == 29 and min(saved[1]) >= 120
    assert saved[0] == [112,112,113,113,114,114,114,114,114,141,158]

def test_natural_lift_policy_comparison():
    import json
    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as tr:
        layout = _rows(tr, 'replay/layouts.csv')
        trials = _rows(tr, 'replay/trials.csv')
        pairs = _rows(tr, 'replay/pairs.csv')
    assert (len(layout), len(trials), len(pairs)) == (83, 376, 690)
    arms = {(r['layout'],r['arm']): r for r in trials}
    cases = []
    for row in layout:
        if row['group'] != 'diff':
            continue
        runs = [arms[row['layout'],a] for a in ('original','proprio','sham','visual')]
        assert runs[0]['command_class'] == runs[3]['command_class']
        assert runs[1]['command_class'] == runs[2]['command_class']
        assert int(runs[3]['additional_images']) == 2
        cases.append([int(row['task'])] + [int(rec['native']) for rec in runs])
    html = (DOCS/'replays.html').read_text(encoding='utf8')
    page = json.loads(html.split('data-lifts="',1)[1].split('"',1)[0])
    assert sorted(page) == sorted(cases)
    assert list(map(sum,zip(*page)))[1:] == [29,9,9,29]
    assert [sum(r[4]-r[2] for r in page if r[0]==k) for k in (4,5,8,10)] == [3,2,4,11]


def test_target_choice_chart():
    """Compare every plotted layout, including missing lifts and the withdrawal check."""
    import json
    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as report:
        trials = _rows(report, 'targetchoice/trials.csv')
    script = (DOCS / 'project.js').read_text(encoding='utf8')
    chart, _ = json.JSONDecoder().raw_decode(script.split('const choiceTrials = ', 1)[1])
    html = (DOCS / 'replays.html').read_text(encoding='utf8')
    assert html.count('id="targetChoice"') == 1
    section = html.split('id="targetChoice"', 1)[1].split('</section>', 1)[0]
    modes = re.findall(r'<tr data-mode="(\w+)">', section)
    assert modes == ['original', 'frame', 'height', 'support', 'gated', 'wait']
    assert len(trials) == len({(r['layout'], r['mode']) for r in trials}) == 162
    assert list(chart) == ['object', 'lan', 'swap']
    fields = ('target_covered', 'selection', 'held', 'success', 'stable', 'final_predicate')
    for axis, data in chart.items():
        for mode in modes:
            rows = sorted((r for r in trials if r['axis'] == axis and r['mode'] == mode),
                          key=lambda r: int(r['layout']))
            tasks = [5, 8, 10] if axis == 'object' else [4, 5, 8]
            assert [int(r['task']) for r in rows] == [t for t in tasks for _ in range(3)]
            bits = [''.join('1' if r[k] in ('correct', '1') else '0' for r in rows)
                    for k in fields]
            assert data[mode] == bits + [sum(int(r['reads']) for r in rows)]
            if mode == 'gated':
                assert data['gate'] == [sum(int(r[k] or 0) for r in rows)
                                        for k in ('queried', 'linked', 'changed_with_view')]
    assert list(map(sum, zip(*(data['gate'] for data in chart.values())))) == [26, 20, 0]
    for mode in modes:
        rows = [r for r in trials if r['mode'] == mode]
        wins, reads = (sum(int(r[k]) for r in rows) for k in ('success', 'reads'))
        fallback = section.split(f'data-mode="{mode}"', 1)[1].split('</tr>', 1)[0]
        assert f'<td>{wins}/27</td><td>{reads}</td>' in fallback


def test_refit_choice_chart():
    """Recompute the five paired policies and nearest-rank latency within each group."""
    import json
    from math import ceil

    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as report:
        trials = _rows(report, 'refit/trials.csv')
    script = (DOCS / 'project.js').read_text(encoding='utf8')
    chart, _ = json.JSONDecoder().raw_decode(script.split('const refitTrials = ', 1)[1])
    html = (DOCS / 'replays.html').read_text(encoding='utf8')
    assert html.count('id="refitChoice"') == 1
    section = html.split('id="refitChoice"', 1)[1].split('</section>', 1)[0]
    modes = re.findall(r'<tr data-policy="(\w+)">', section)
    assert modes == ['height', 'wait', 'rank', 'add', 'refit']
    groups = {'natural': 24, 'support': 8, 'sensor': 9}
    assert re.findall(r'data-layer="(\w+)"', section) == list(chart) == list(groups)
    assert len(trials) == len({(r['layout'], r['mode']) for r in trials}) == 205
    assert len({r['layout'] for r in trials}) == 41
    for layer, size in groups.items():
        data = chart[layer]
        assert data['n'] == size
        layouts = {r['layout'] for r in trials if r['layer'] == layer}
        assert len(layouts) == size
        for mode in modes:
            rows = [r for r in trials if r['layer'] == layer and r['mode'] == mode]
            assert {r['layout'] for r in rows} == layouts
            p95 = sorted(float(r['return_ms']) for r in rows)[ceil(0.95 * size) - 1]
            native = sum(int(r['success']) for r in rows)
            stable = sum(int(r['stable']) for r in rows)
            assert data[mode] == [
                native, stable, sum(r['selection'] == 'correct' for r in rows),
                sum(r['first_diff_step'] == '1' for r in rows),
                sum(int(r['reads']) - 1 for r in rows), round(p95)
            ]
            if layer == 'natural':
                fallback = section.split(f'data-policy="{mode}"', 1)[1].split('</tr>', 1)[0]
                assert f'<td>{native}/24</td><td>{stable}/24</td>' in fallback


def test_stop_choice_chart():
    """Check both input strips against the same layouts and compare full command classes."""
    import json

    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as report:
        trials = _rows(report, 'stopping/trials.csv')
    script = (DOCS / 'project.js').read_text(encoding='utf8')
    chart, _ = json.JSONDecoder().raw_decode(script.split('const stopTrials = ', 1)[1])
    html = (DOCS / 'replays.html').read_text(encoding='utf8')
    assert html.count('id="stopChoice"') == 1 and 'href="#stopChoice"' in html
    section = html.split('id="stopChoice"', 1)[1].split('</section>', 1)[0]
    modes = re.findall(r'<tr data-policy="(\w+)">', section)
    assert modes == ['height', 'wait', 'refit', 'add', 'A', 'B']
    groups = {'natural': 22, 'support': 6, 'transfer': 8}
    assert re.findall(r'data-layer="(\w+)"', section) == list(chart) == list(groups)
    fields = re.findall(r'<option value="(\w+)"', section)
    assert fields == ['success', 'predicate_held', 'stable', 'extra_reads', 'refit_called']
    by_key = {(int(r['layout']), r['condition'], r['mode']): r for r in trials}
    assert len(trials) == len(by_key) == 432
    assert len({r['layout'] for r in trials}) == 36
    for layer, size in groups.items():
        layouts = sorted({int(r['layout']) for r in trials if r['layer'] == layer})
        assert len(layouts) == size
        for mode in modes:
            data = chart[layer][mode]
            for field in fields:
                assert data[field] == [
                    ''.join(by_key[i, condition, mode][field] for i in layouts)
                    for condition in ('clean', 'drop')
                ]
            if layer == 'natural':
                fallback = section.split(f'data-policy="{mode}"', 1)[1].split('</tr>', 1)[0]
                assert ''.join(f'<td>{bits.count("1")}/{size}</td>' for bits in data['success']) in fallback

    pairs = [(a, by_key[i, c, 'B'], by_key[i, c, 'add'])
             for (i, c, mode), a in by_key.items() if mode == 'A']
    assert len(pairs) == 72
    for a, b, _ in pairs:
        for field in ('command_class', 'route', 'extra_reads', 'success', 'predicate_held', 'stable'):
            assert a[field] == b[field]
    assert [sum(int(pair[k]['refit_called']) for pair in pairs) for k in (0, 1)] == [23, 1]
    assert sum(int(a['extra_reads']) for a, _, _ in pairs) == 22
    assert [(a['sequence'], b['sequence']) for a, b, _ in pairs
            if a['sequence'] != b['sequence']] == [('refit+add', 'add')] * 22
    empty = [(a, b, add) for a, b, add in pairs if a['n_feasible'] == '0']
    assert len(empty) == 7
    assert all(a['condition'] == 'drop' and a['no_action'] == b['no_action'] == '1'
               for a, b, _ in empty)
    assert sum(add['success'] == add['predicate_held'] == add['stable'] == '1'
               for _, _, add in empty) == 4


def test_paired_view_outcomes():
    """Match the 96 displayed runs to their shared detection and withdrawal traces."""
    import json

    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as report:
        trials = _rows(report, 'pairedview/trials.csv')
        traces = _rows(report, 'pairedview/withdrawal.csv')
    runs = {(int(r['layout']), r['condition'], r['mode']): r for r in trials}
    assert len(trials) == len(runs) == 368
    js = (DOCS / 'project.js').read_text(encoding='utf8')
    chart, _ = json.JSONDecoder().raw_decode(js.split('const pairedOutcomes = ', 1)[1])
    html = (DOCS / 'replays.html').read_text(encoding='utf8')
    assert html.count('id="pairedView"') == 1 and 'href="#pairedView"' in html
    section = html.split('id="pairedView"', 1)[1].split('</section>', 1)[0]
    assert len(chart) == 16
    assert [i for i, (err, _, _) in enumerate(chart, 1) if 15 < err <= 67.5] == [6, 10]
    modes = ('A', 'B', 'add')
    for i, (error, code, times) in enumerate(chart, 1):
        records = [runs[i, c, m] for c in ('full', 'local') for m in modes]
        for field in ('primary_image', 'primary_class', 'best_mm', 'n_feasible'):
            assert len({r[field] for r in records}) == 1
        assert error == round(float(records[0]['best_mm']), 6)
        assert times == [round(float(r['return_ms']), 3) for r in records]
        assert len(code) == 6
        for symbol, r in zip(code, records):
            assert symbol.isupper() == (r['extra_reads'] == '1')
            assert symbol.lower() == ('s' if r['stable'] == '1' else 'w' if r['success'] == '1' else 'x')
            assert (symbol.lower() == 'x') == (r['held'] == 'wrong')
    counts = [sum(code[k].lower() == 's' for _, code, _ in chart) for k in range(6)]
    assert re.findall(r'<span>(\d+)/16</span>', section) == list(map(str, counts))
    for mode, reads, secs in zip(modes, [16, 28, 32], [17.28, 16.19, 16.73]):
        rows = [runs[i, c, mode] for i in range(1, 17) for c in ('full', 'local')]
        assert sum(int(r['extra_reads']) for r in rows) == reads
        assert round(sum(float(r['return_ms']) for r in rows) / 1000, 2) == secs
        assert str(secs) in section
    loss = next(r for r in traces if (r['layout'], r['condition'], r['mode']) == ('9', 'full', 'A'))
    assert loss['open_mask'] + loss['rise_mask'] + loss['hold_mask'] == '0' + '1' * 31
    for c in ('full', 'local'):
        assert [i for i in range(17, 21) if runs[i, c, 'B0']['stable'] == '1'] == [17, 18]


def test_matching_holes_and_retained_rims():
    """Audit both depth masks and all seven policies without counting a stop as a wrong grasp."""
    import json

    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as report:
        trials = _rows(report, 'matcheddepth/trials.csv')
        rims = _rows(report, 'matcheddepth/rims.csv')
    runs = {(int(r['layout']), r['condition'], r['mode']): r for r in trials}
    assert len(trials) == len(runs) == 420
    js = (DOCS / 'project.js').read_text(encoding='utf8')
    chart, _ = json.JSONDecoder().raw_decode(js.split('const matchedMasks = ', 1)[1])
    samples, _ = json.JSONDecoder().raw_decode(js.split('const rimSamples = ', 1)[1])
    assert set(chart) == {'A', 'zero', 'edge', 'refit', 'add', 'height', 'wait'}
    html = (DOCS / 'replays.html').read_text(encoding='utf8')
    assert html.count('id="matchedDepth"') == 1 and 'href="#matchedDepth"' in html
    section = html.split('id="matchedDepth"', 1)[1].split('</section>', 1)[0]
    assert len(rims) == len(samples) == 20
    for i, r in enumerate(rims, 1):
        assert int(r['layout']) == i
        assert samples[i - 1] == [int(r[k]) for k in ('raw', 'band_kept', 'off_kept')]
        for mode, masks in chart.items():
            assert len(masks) == 2 and all(len(row) == 20 for row in masks)
            for c, row in zip(('band', 'off'), masks):
                run = runs[i, c, mode]
                s = row[i - 1]
                assert s.isupper() == (run['extra_reads'] == '1')
                assert (s.lower() == 's') == (run['stable'] == '1')
                assert (s.lower() == 'w') == (run['success'] == '1' and run['stable'] == '0')
                assert (s.lower() == 'n') == (run['no_action'] == '1')
                assert (s.lower() == 'x') == (run['held'] == 'wrong')
    for subset in (rims[:16], rims[16:]):
        inside, raw = (sum(int(r[k]) for r in subset) for k in ('inside', 'raw'))
        assert f'{inside:,} / {raw:,}' in section
    for mode, joint in [('A', 12), ('zero', 14)]:
        band, off = [r[:16].lower() for r in chart[mode]]
        assert (band + off).count('s') == 28 and '28/32' in section
        assert sum(x == y == 's' for x, y in zip(band, off)) == joint
        assert f'{joint}/16' in section
    assert all(r['extra_reads'] == '0' for r in trials if r['mode'] == 'A')


def test_rim_choice_and_quota_replay():
    """Check both masks, then replay the assignments given each recorded pair's view count."""
    import json

    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as report:
        trials = _rows(report, 'rim/trials.csv')
        inputs = _rows(report, 'rim/inputs.csv')
        assert 'rim/check.py' in report.namelist()
    runs = {(int(r['layout']), r['condition'], r['mode']): r for r in trials}
    masks = {(int(r['layout']), r['condition']): r for r in inputs}
    assert len(trials) == len(runs) == 336 and len(inputs) == len(masks) == 48
    html = (DOCS / 'replays.html').read_text(encoding='utf8')
    assert html.count('id="rimChoice"') == 1 and 'href="#rimChoice"' in html
    section = html.split('id="rimChoice"', 1)[1].split('</section>', 1)[0]
    js = (DOCS / 'project.js').read_text(encoding='utf8')
    chart, _ = json.JSONDecoder().raw_decode(js.split('const rimRuns = ', 1)[1])
    counts, _ = json.JSONDecoder().raw_decode(js.split('const rimCounts = ', 1)[1])
    assert set(chart) == {'A', 'area', 'edge', 'refit', 'add'}
    assert len(counts) == 16
    assert [sum(row[k] for row in counts[:12]) for k in range(3)] == [2779, 85, 2463]
    assert '85 of 2,779' in section and '2,463' in section
    choices = []
    for i, row in enumerate(counts, 1):
        band, off = (masks[i, c] for c in ('band', 'off'))
        for key in ('primary_zeros', 'recovered', 'edge_count', 'edge_valid', 'original_samples', 'gate'):
            assert band[key] == off[key]
        assert row == [int(band['original_samples']), int(band['remaining_samples']),
                       int(off['remaining_samples']), int(band['visible']), int(off['visible'])]
        quota = sum(int(runs[i, c, 'A']['extra_reads']) for c in ('band', 'off'))
        if quota:
            assert quota == 1 and row[3] < row[4]
            choices.append(i)
        for k, c in enumerate(('band', 'off')):
            for mode, rows in chart.items():
                r = runs[i, c, mode]
                symbol = rows[k][i - 1]
                assert symbol.isupper() == (r['extra_reads'] == '1')
                assert (symbol.lower() == 's') == (r['stable'] == '1')
                assert (symbol.lower() == 'w') == (r['success'] == '1' and r['stable'] == '0')
                assert (symbol.lower() == 'x') == (r['held'] == 'wrong')
                assert (symbol.lower() == 'n') == (r['no_action'] == '1')
            mode = 'height' if band['gate'] == '0' else 'add' if quota and k == 0 else 'refit'
            for field in ('command_class', 'success', 'stable'):
                assert runs[i, c, mode][field] == runs[i, c, 'A'][field]
    assert choices == [1, 2, 10] and '32/32' in section
    assert [i for i in choices if runs[i, 'band', 'A']['stable'] == '1'] == [1, 10]
    assert all(runs[i, 'band', m]['held'] == 'wrong' for i in choices for m in ('area', 'edge'))


def test_view_swap_heldout_choices():
    """Compare every displayed outcome and overhead request with the independent runs."""
    import json

    html = (DOCS / 'replays.html').read_text(encoding='utf8')
    assert html.count('id="viewSwap"') == 1 and 'href="#viewSwap"' in html
    section = html.split('id="viewSwap"', 1)[1].split('</section>', 1)[0]
    js = (DOCS / 'project.js').read_text(encoding='utf8')
    chart, _ = json.JSONDecoder().raw_decode(js.split('const swapRuns = ', 1)[1])
    counts, _ = json.JSONDecoder().raw_decode(js.split('const swapCounts = ', 1)[1])
    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as report:
        inputs = _rows(report, 'heldout/inputs.csv')
        trials = _rows(report, 'heldout/trials.csv')
        contents = report.namelist()
    runs = {(int(r['layout']), r['condition'], r['mode']): r for r in trials}
    assert len(trials) == len(runs) == 113 and len(inputs) == 48 and len(counts) == 16
    assert sum(r['A_command'] == r['V460_command'] for r in inputs) == 46 and '46/48' in section
    for r in inputs:
        if r['condition'] == 'band':
            assert counts[int(r['layout']) - 1] == [
                int(r[k]) for k in ('edge_valid', 'edge_count', 'visible', 'active')]
    for mode, views in [('A', [5, 10]), ('V460', [3, 5])]:
        band, off, original = chart[mode]
        assert [n for n, mark in enumerate(band, 1) if mark.isupper()] == views
        assert off.islower() and original.islower()
        for condition, row in zip(('band', 'off', 'natural'), chart[mode]):
            assert len(row) == 16
            for n, mark in enumerate(row, 1):
                run = runs[n, condition, mode]
                assert mark.isupper() == (run['views'] == '1')
                assert (mark.lower() in 'sw') == (run['success'] == '1')
                assert (mark.lower() == 's') == (run['stable'] == '1')
                assert (mark == 'x') == (run['wrong_lift'] == '1')
                assert (mark == 'n') == (run['commandless'] == '1')
                if mark == 'd':
                    assert run['steps'] == '72' and run['never_grasped'] == '1'
        assert original.count('s') == 13
        assert off == chart['A'][1] and original == chart['A'][2]
    for passed, totals in [('sw', [11, 10]), ('s', [10, 9])]:
        pairs = [[a.lower() in passed and b in passed for a, b in zip(*chart[m][:2])]
                 for m in ('A', 'V460')]
        assert [sum(row) for row in pairs] == totals
        assert [i for i, (a, b) in enumerate(zip(*pairs), 1) if a != b] == [10]
        assert f'{totals[0]}/16 vs. {totals[1]}/16' in section
    assert 'heldout/check.py' in contents and 'heldout/check.py' in section


def test_support_swap_refit_trigger():
    """Rebuild the four trigger groups and Count requests from the paired inputs."""
    html = (DOCS / 'replays.html').read_text(encoding='utf8')
    assert html.count('id="supportSwap"') == 1 and 'href="#supportSwap"' in html
    section = html.split('id="supportSwap"', 1)[1].split('</section>', 1)[0]
    readme = (DOCS / "study-guide.md").read_text(encoding='utf8').split('#supportSwap)', 1)[1].split('\n### ', 1)[0]
    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as report:
        rows = _rows(report, 'overlap/pairs.csv')
        assert {'overlap/check.py', 'overlap/remove.py'} <= set(report.namelist())

    def triggered(row, direction):
        feasible = row[direction + '_feasible']
        return bool(feasible) and '|' not in feasible and float(row[direction + '_mm']) > 12

    assert len(rows) == 288 and len({r['layout'] for r in rows}) == 108
    assert len({r['study'] for r in rows}) == 5
    assert sum(r['first_n'] == '0' for r in rows) == 39
    groups = {(True, False): 'Original only', (False, True): 'Reversed only',
              (False, False): 'Neither', (True, True): 'Both'}
    changes = 0
    for flags, label in groups.items():
        pairs = [r for r in rows if (triggered(r, 'original'), triggered(r, 'swap')) == flags]
        requests = sum(any(flags) and int(r['refit_n']) < 2 for r in pairs)
        assert sum(int(r['original_request']) for r in pairs) == (requests if flags[0] else 0)
        assert f'| {label} | {len(pairs)} | {requests} |' in readme
        if flags[0] != flags[1]:
            changes += requests
            direction = label.split()[0]
            assert f'{direction} instruction only</b><span>{len(pairs)} triggers → {requests} requests' in section
        else:
            assert f'{label} ' in section and f'{len(pairs)} pairs' in section
    assert changes == 50
    for text in (section, readme):
        for phrase in ('288 paired inputs', 'all 50 changes', '13 of 39', 'outside the trigger',
                       'no simulation runs', 'overlap/check.py'):
            assert phrase in text


def test_support_union_preserves_refit_choices():
    """Replay every point and winner using separate flags, one shared flag and no flag."""
    from collections import Counter, defaultdict

    html = (DOCS / 'replays.html').read_text(encoding='utf8')
    assert html.count('id="supportUnion"') == 1 and 'href="#supportUnion"' in html
    panel = html.split('id="supportUnion"', 1)[1].split('</section>', 1)[0]
    readme = (DOCS / "study-guide.md").read_text(encoding='utf8').split('#supportUnion)', 1)[1].split('\n### ', 1)[0]
    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as report:
        pairs = _rows(report, 'overlap/pairs.csv')
        candidates = _rows(report, 'overlap/candidates.csv')
        assert {'overlap/factor.py', 'overlap/union.py'} <= set(report.namelist())

    heights = dict(drawer=210, cabinet=270, stove=80, cookie=68, ramekin=85)
    sides = ('original', 'swap')
    assert [int(p['pair']) for p in pairs] == list(range(1, 289))
    points = defaultdict(list)
    for c in candidates:
        assert int(c['index']) == len(points[c['pair']])
        points[c['pair']].append(c)

    def replay(bank, side, target, flags):
        errors = [abs(float(c['height_mm']) - target) for c in bank]
        eligible = [e <= 12 and c[side + '_feasible'] == '1' and flag
                    for e, c, flag in zip(errors, bank, flags)]
        ranked = sorted((e, i) for i, e in enumerate(errors) if eligible[i])
        winner = None
        if ranked and (len(ranked) == 1 or ranked[1][0] - ranked[0][0] > 3):
            i = ranked[0][1]
            if bank[i]['new'] == '1':
                winner = i
        return eligible, winner

    overlap = Counter()
    checks = decisions = empty = flips = removed = 0
    for p in pairs:
        bank = points[p['pair']]
        assert len(bank) == int(p['refit_n'])
        targets = {s: heights[p[s + '_support']] for s in sides}
        shared = [any(c[s + '_support_ok'] == '1' for s in sides) for c in bank]
        for c in bank:
            if all(abs(float(c['height_mm']) - h) <= 12 for h in targets.values()):
                overlap[c['original_support_ok'], c['swap_support_ok']] += 1
        winners = []
        for side, target in targets.items():
            flags = [c[side + '_support_ok'] == '1' for c in bank]
            eligible, winner = replay(bank, side, target, flags)
            assert replay(bank, side, target, shared) == (eligible, winner), (p['pair'], side)
            checks += len(eligible)
            decisions += 1
            winners.append(winner)
            _, without = replay(bank, side, target, [True] * len(bank))
            if without != winner:
                assert p['first_n'] == '0'
                removed += 1
        if p['first_n'] == '0':
            empty += 1
            flips += (winners[0] is None) != (winners[1] is None)
        if p['pair'] == '121':
            assert winners == [None, 1] and shared == [False, True]
            for c, flag in zip(bank, shared):
                height = float(c['height_mm'])
                assert f'{height:.2f} mm' in panel
                assert f"{c['original_support_ok']} OR {c['swap_support_ok']} → {int(flag)}" in panel
                for target in targets.values():
                    assert f'{abs(height - target):.2f} mm<br>' in panel

    assert len(candidates) == 495 and overlap == {('0', '0'): 38, ('1', '1'): 19}
    assert (checks, decisions, empty, flips, removed) == (990, 576, 39, 13, 30)
    for text in (panel, readme):
        for phrase in ('57/495', '990/990', '576/576', '13 of 39', '30/78',
                       'overlap/factor.py', 'overlap/union.py'):
            assert phrase in text


def test_original_depth_and_incomplete_roster():
    """Compare all three paper bundles against each other and the frozen program audit."""
    import json

    audit = DOCS.parent / "results" / "robodojo-snapshot"
    with ZipFile(PAPER / "AirDive-TR-sources.zip") as report, \
            ZipFile(PAPER / "AirDive-sources.zip") as main, \
            ZipFile(PAPER / "AirDive-evidence.zip") as evidence:
        for item in ("unmodified/check.py", "incomplete/check.py", "incomplete/motion.csv",
                     "incomplete/outcomes.csv", "stopping/trials.csv", "pairedview/trials.csv",
                     "matcheddepth/trials.csv", "rim/trials.csv", "heldout/inputs.csv", "heldout/trials.csv"):
            assert report.read(item) == main.read("evidence/" + item)
            assert report.read(item) == evidence.read("AirDive-Evidence/report/" + item)
        outcomes = list(csv.DictReader(report.read("incomplete/outcomes.csv").decode().splitlines()))
        motion, = csv.DictReader(report.read("incomplete/motion.csv").decode().splitlines())
        changed = []
        for panel, condition in (("stopping", "clean"), ("pairedview", "natural"),
                                 ("matcheddepth", "natural"), ("rim", "natural")):
            rows = csv.DictReader(report.read(panel + "/trials.csv").decode().splitlines())
            data = {(r["layout"], r["mode"]): r for r in rows if r["condition"] == condition}
            for (layout, mode), active in data.items():
                if mode != "A":
                    continue
                height, refit, add = (data[layout, m] for m in ("height", "refit", "add"))
                assert active["command_class"] == refit["command_class"]
                assert active["extra_reads"] == "0" and add["extra_reads"] == "1"
                for key in ("success", "held", "stable"):
                    assert active[key] == refit[key] == add[key]
                if active["command_class"] != height["command_class"]:
                    assert height["held"] == "wrong" and active["held"] == "correct"
                    changed.append((panel, int(layout), int(active["stable"])))
        assert sorted(changed) == [("pairedview", 1, 1), ("pairedview", 4, 0), ("stopping", 11, 0)]

    summary = json.loads((audit / "summary.json").read_text())
    groups = {row["capability"]: row for row in csv.DictReader((audit / "capabilities.csv").read_text().splitlines())}
    assert set(groups) == {r["capability"] for r in outcomes} and len(outcomes) == 5
    for row in outcomes:
        assert all(groups[row["capability"]][key] == row[key] for key in ("scheduled", "wins", "unresolved"))
    bounds = [sum((int(r["wins"]) + x * int(r["unresolved"])) / int(r["scheduled"]) for r in outcomes) * 20
              for x in (0, 1)]
    assert [round(x, 6) for x in bounds] == summary["original_bounds_percent"]
    assert summary["completed"] is False and summary["original_macro_success_percent"] is None
    early = int(motion["under_5s"])
    assert early == summary["original_verified_motion_under_5s"]
    total = sum(int(r["scheduled"]) for r in outcomes)
    optimistic = early + total - int(motion["measured"])
    assert optimistic == 5839 < (95 * total + 99) // 100 == 5985
    for path in (DOCS / "study-guide.md", DOCS / "replays.html"):
        text = path.read_text(encoding="utf8")
        assert all(x in text for x in ("62.29%", "5,839", "5,985", "incomplete/check.py", "unmodified/check.py"))


def test_seven_evaluations_and_three_pilots():
    """Check the two inventories, the linked pages and the new aggregate tables."""
    with ZipFile(PAPER / "AirDive-TR-sources.zip") as report, \
            ZipFile(PAPER / "AirDive-sources.zip") as main, \
            ZipFile(PAPER / "AirDive-evidence.zip") as evidence:
        text, appendix = main.read("AirDive_ICML2027.tex").decode().split(r"\appendix")
        camera = appendix.split(r"\label{tab:models}")[1].split(r"\end{table}")[0]
        camera = re.sub(r"\\textbf\{([^{}]+)\}", r"\1", camera)
        for policy, views, wins, stable in (("Refit", 0, 85, 76), ("Direct", 105, 105, 91),
                                             ("AirDive", 20, 105, 92)):
            assert f"{policy} & {views} & {wins}/105 & {stable}/105" in camera
        overview = appendix.split(r"\label{alltests}")[1].split(r"\end{tabular*}")[0]
        section = report.read("benchmark.tex").decode().split(r"\label{alltests}")[1].split(r"\end{tabular*}")[0]
        for name in ("LIBERO Base", "LIBERO-PRO", "LIBERO-Plus", "LIBERO-90", "RoboTwin 2.0",
                     "RoboCasa365", "RoboDojo", "robosuite", "Gym ALOHA", r"dm\_control"):
            assert name in overview and name in section
        for item in ("roster/check.py", "roster/libero90.csv", "roster/twin_clean.csv",
                     "roster/twin_random.csv", "roster/plus.csv", "roster/target50.csv",
                     "dojogroups/groups.csv", "dojogroups/check.py"):
            assert report.read(item) == main.read("evidence/" + item)
            assert report.read(item) == evidence.read("AirDive-Evidence/report/" + item)
        plus = _rows(report, "roster/plus.csv")
        keys = ["loss_no_command", "loss_command_no_progress", "loss_progress"]
        assert [sum(int(r[k]) for r in plus) for k in keys] == [22, 16, 27]
        cases = _rows(report, "dojogroups/groups.csv")
        assert len({r["configuration"] for r in cases}) == len(cases) == 54
        for i, (wins, missing) in enumerate(((1288, 35), (1269, 33), (1287, 50))):
            assert sum(int(r[f"wins{i}"]) for r in cases) == wins
            assert sum(int(r[f"scored{i}"]) for r in cases) == 2100 - missing
    home = (DOCS / "replays.html").read_text(encoding="utf8")
    for filename, page, heading in ((DRAFT, 7, "Two views per four starts"),
                                    (DRAFT, 83, "Drawer policy"),
                                    ("AirDive-TR.pdf", 3, "AirDive tests the proposed action before and after contact"),
                                    ("AirDive-TR.pdf", 9, "Benchmark coverage and pilot studies"),
                                    ("AirDive-TR.pdf", 10, "Failures before and after the first task command"),
                                    ("AirDive-TR.pdf", 106, "Moving a fixed camera budget between tasks"),
                                    ("AirDive-TR.pdf", 107, "An intervention on the available action"),
                                    ("AirDive-TR.pdf", 108, "Which mistakes require a new camera image?"),
                                    (DRAFT, 114, "Allocating the next five views"),
                                    (DRAFT, 115, "Predicting camera requests across panels"),
                                    (DRAFT, 116, "Which outcomes does a second grasp change?"),
                                    ("AirDive-TR.pdf", 116, "Allocating the next five views"),
                                    ("AirDive-TR.pdf", 117, "What changes when requests stop in arrival order?"),
                                    ("AirDive-TR.pdf", 118, "Predicting camera requests across panels"),
                                    ("AirDive-TR.pdf", 119, "Which outcomes does a second grasp change?")):
        assert f'href="paper/{filename}" data-paper-page="{page}"' in home
        if shutil.which("pdftotext"):
            output = subprocess.check_output(["pdftotext", "-f", str(page), "-l", str(page),
                                              PAPER / filename, "-"]).decode()
            normalized = " ".join(unicodedata.normalize("NFKC", output).split())
            assert heading in normalized
            if filename == DRAFT and page in (7, 83):
                table = 6 if page == 7 else 16
                assert f"Table {table}." in normalized
                assert f'data-paper-page="{page}">Table {table} ' in home


def test_one_view_exchange_matches_recorded_branches():
    from collections import Counter
    import csv
    html = (DOCS / "replays.html").read_text(encoding="utf8")
    panel = html.split('id="viewTrade"', 1)[1].split("</section>", 1)[0]
    lists = re.findall(r"<ol>(.*?)</ol>", panel)
    assert len(lists) == 2
    with ZipFile(PAPER / "AirDive-TR-sources.zip") as report, \
            ZipFile(PAPER / "AirDive-sources.zip") as main, \
            ZipFile(PAPER / "AirDive-evidence.zip") as evidence:
        for name in ("information/check.py", "information/README.md", "information/plus.csv", "information/tray.csv", "information/allocate.py", "information/allocation.csv", "information/exchange.csv", "information/landing.py", "information/landing.csv", "information/visibility.py"):
            assert report.read(name) == main.read("evidence/" + name) == evidence.read("AirDive-Evidence/report/" + name)
        data = csv.DictReader(report.read("pairedview/trials.csv").decode().splitlines())
        runs = {(int(r["layout"]), r["condition"], r["mode"]): r for r in data}
        for moved, markup in enumerate(lists):
            kinds = []
            views = 0
            for layout in range(1, 17):
                choices = []
                for condition in ("local", "full"):
                    branch = {(4, "local"): "refit", (9, "full"): "add"}.get((layout, condition), "A") if moved else "A"
                    r = runs[layout, condition, branch]
                    choices.append(r)
                    views += int(r["extra_reads"])
                kinds.append("wrong" if any(r["held"] == "wrong" for r in choices)
                             else "stable" if all(int(r["stable"]) for r in choices) else "passing")
            assert views == 16
            assert re.findall(r'<li class="(\w+)"', markup) == kinds
            assert Counter(kinds)["stable"] == 13 + moved
            assert Counter(kinds)["wrong"] == moved


def test_panorama_task_changes_and_external_lists():
    from scripts.first_figure import basket_outcomes, drawer_outcomes, outcomes

    chart = (DOCS / 'figures/panorama.png').read_bytes()
    assert 'figures/panorama.png' in Page('replays.html').targets
    assert 'docs/figures/panorama.png' in (DOCS / "study-guide.md").read_text()
    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as tr, \
            ZipFile(PAPER / 'AirDive-sources.zip') as main:
        for figure in ('cans.png', 'pipeline.png'):
            assert tr.read(figure) == main.read(figure) == (DOCS / 'figures' / figure).read_bytes()
            assert 'figures/' + figure in Page('replays.html').targets
            assert 'docs/figures/' + figure in (DOCS / "study-guide.md").read_text()
        for dataset, count in [('natural', 64), ('transfer', 176), ('crossover', 144), ('coverage90', 90), ('other_support', 36), ('green', 48), ('rankgreen', 48), ('online90', 450), ('bowls90', 30), ('disjoint', 4050), ('ordered', 270), ('skydive', 10)]:
            values = _rows(tr, f'information/{dataset}.csv')
            assert len(values) == count
            assert tr.read(f'information/{dataset}.csv') == main.read(f'evidence/information/{dataset}.csv')
        for filename in ('initial.png', 'exchanged.png', 'look.png', 'basket.png', 'cloud0.csv', 'cloud1.csv', 'motion.csv'):
            assert tr.read('information/' + filename) == main.read('evidence/information/' + filename)
        green = _rows(tr, 'information/green.csv')
        assert [sum(r['source'] == key for r in green) for key in ('reuse_K', 'executed')] == [45, 3]
        assert sum(int(r['native']) for r in green) == 42
        ranked = _rows(tr, 'information/rankgreen.csv')
        assert [sum(r['source'] == key for r in ranked) for key in ('reuse_K', 'reuse_fixed', 'executed')] == [44, 2, 2]
        assert sum(int(r['native']) for r in ranked) == 44
        assert sum(int(r['success']) for r in _rows(tr, 'information/online90.csv')) == 266
        for name, expected in [('disjoint', 2564), ('ordered', 221)]:
            scored = _rows(tr, f'information/{name}.csv')
            assert sum(int(r['success']) for r in scored) == expected
            assert all(int(r['episode']) not in range(10, 15) for r in scored)
        common = [r for r in _rows(tr, 'information/skydive.csv') if r['airdive_original']]
        assert len(common) == 9
        assert [sum(int(r[k]) for r in common) for k in
                ('airdive_original', 'skydive_first', 'skydive_retest')] == [7, 2, 7]
        assert {r['task'] for r in common if r['airdive_original'] != r['skydive_retest']} == {
            'hang_mugs', 'stack_bowls'}
        crossover = _rows(tr, 'information/crossover.csv')
        assert [sum(int(r['end_native']) for r in crossover if r['arm'] == a) for a in 'NKD'] == [12, 40, 44]
        _, _, base, gains, budget, totals = basket_outcomes(tr.read)
        assert (base, sum(gains.values()), budget, totals) == (15, 13, 14, [22, 28, 28])
        assert tr.read('panorama.png') == main.read('panorama.png') == chart
        assert b'{panorama.png}' in tr.read('cover.tex')
        assert b'{panorama.png}' in main.read('AirDive_ICML2027.tex')
        assert drawer_outcomes(tr.read) == (105, 20, (91, 92))
        panel = (DOCS / 'replays.html').read_text(encoding='utf8').split('id="taskChanges"', 1)[1].split('</figure>', 1)[0]
        for metric in ('108.2 mm', '48 starts', '12 times', '40 times', '44 times', '29 failures',
                       'one original success', '32 successes to four'):
            assert metric in panel
        panel = (DOCS / 'replays.html').read_text(encoding='utf8').split('id="drawerViews"', 1)[1].split('</p>', 1)[0]
        for metric in ('20 overhead images', '105/105', '92 inputs with AirDive', '91 with direct switching'):
            assert metric in panel
        def from_rosters(path):
            assert path in {"rosters/base.csv", "rosters/pro.csv", "rosters/plus.csv",
                            "incomplete/outcomes.csv", "k9tasks/tasks.csv"}
            return tr.read(path)

        rows, caps, ext = outcomes(from_rosters)
        assert ext == [(176, 165, 200), (6483, 7511, 8000)]
        assert [sum(d > 0 for d in row[-1].values()) for row in rows] == [3, 7, 0]
        assert [sum(d for (suite, _), d in rows[1][-1].items() if suite == name)
                for name in ('Goal', 'Long', 'Object', 'Spatial')] == [229, 122, 50, 0]
        assert sum(n - a - b for n, a, b in caps) == 2338
        assert ext[-2][0] > ext[-2][1] and ext[-1][0] < ext[-1][1]


def test_libero90_skill_expansion():
    with (DOCS / "libero90-pairs.csv").open(encoding="utf8", newline="") as data:
        rows = list(csv.DictReader(data))
    assert sorted(int(r["task_index"]) for r in rows) == list(range(90))
    assert all(r["same_start"] == "1" and int(r["base_success"]) <= int(r["expanded_success"]) for r in rows)

    def result(group):
        return (len(group),) + tuple(sum(int(r[k]) for r in group) for k in (
            "base_success", "expanded_success", "base_reads", "expanded_reads", "same_commands"))

    assert result(rows) == (90, 28, 51, 20, 32, 66)
    assert result([r for r in rows if r["initial_block"] == "0"]) == (61, 26, 26, 19, 19, 61)
    assert result([r for r in rows if r["base_reads"] == r["expanded_reads"] == "0"])[:3] == (60, 11, 25)
    assert sum(int(r["expanded_closed_place"]) for r in rows) == 7
    for name, expected in (("tray", (10, 0, 9, 0, 12, 0)), ("drawer", (6, 0, 6, 0, 0, 0)),
                           ("book", (10, 1, 9, 0, 0, 2)), ("fallback", (64, 27, 27, 20, 20, 64))):
        assert result([r for r in rows if r["routine"] == name]) == expected


def test_can_figures_from_matched_executions():
    """Independently match every Figure 1 column and the execution in Figure 2."""
    import json
    import struct
    from collections import Counter, defaultdict
    from math import dist

    home = (DOCS / 'replays.html').read_text(encoding='utf8')
    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as report, \
            ZipFile(PAPER / 'AirDive-sources.zip') as paper, \
            ZipFile(PAPER / 'AirDive-evidence.zip') as evidence:
        for source, image, size in [('first.py', 'panorama.png', (3024, 887)),
                                    ('pipeline.py', 'pipeline.png', (3024, 780))]:
            path = 'information/' + source
            assert report.read(path) == paper.read('evidence/' + path) == evidence.read('AirDive-Evidence/report/' + path)
            assert report.read(path) == (DOCS.parent / 'scripts/figures' / source).read_bytes()
            blob = (DOCS / 'figures' / image).read_bytes()
            assert blob == report.read(image) == paper.read(image) == evidence.read('AirDive-Evidence/report/' + image)
            assert struct.unpack('>II', blob[16:24]) == size
            assert f'src="figures/{image}" width="{size[0]}" height="{size[1]}"' in home
        for source in (paper.read('AirDive_ICML2027.tex'), report.read('cover.tex') + report.read('AirDive_TR.tex')):
            assert source.index(b'{panorama.png}') < source.index(b'{pipeline.png}')
        assert b'Comparing both lids moves the grasp by 108.2' in report.read('cover.tex')
        assert b'Comparing the two lids shifts the grasp to soup by 108.2' in paper.read('AirDive_ICML2027.tex')
        assert '<details class="labFold" open><summary><strong>All benchmarks and pilots</strong>' in home
        matrix = home.split('id="benchMatrix"', 1)[1].split('</table>', 1)[0]
        for benchmark in ('LIBERO Base', 'LIBERO-PRO', 'LIBERO-Plus', 'LIBERO-90',
                          'RoboTwin 2.0', 'RoboCasa365', 'RoboDojo'):
            assert f'<th scope="row">{benchmark}</th>' in matrix
        manuscript = paper.read('AirDive_ICML2027.tex').decode().split(r'\appendix')[0]
        sections = re.findall(r'\\section\{([^{}]+)\}', manuscript)
        assert len(sections) == 9
        for i, title in enumerate(sections, 1):
            assert f'data-dest="section.{i}"><span>{i}</span>{title.capitalize()}</a>' in home
        records = _rows(report, 'information/crossover.csv')
        motion = _rows(report, 'information/motion.csv')
        calibrate = _rows(report, 'information/calibrate.csv')
    groups = defaultdict(dict)
    for row in records:
        key = tuple(int(row[k]) for k in ('scene', 'seed', 'swap', 'task'))
        assert row['arm'] not in groups[key]
        groups[key][row['arm']] = row
    assert len(groups) == 48 and len({k[1] for k in groups}) == 12
    cameras = Counter(r['camera_sha256'] for r in records)
    assert len(cameras) == 24 and set(cameras.values()) == {6}
    limits = (max(float(r['green']) for r in calibrate if r['label'] == 'soup'),
              min(float(r['green']) for r in calibrate if r['label'] == 'sauce'))
    assert limits == (42.524, 47.163)
    threshold = sum(limits) / 2
    outcomes, gains = Counter(), Counter()
    for group in groups.values():
        assert set(group) == set('NKD')
        for field in ('start_sha256', 'camera_sha256', 'prefix_sha256', 'cans'):
            assert len({r[field] for r in group.values()}) == 1
        assert [int(group[a]['extra']) for a in 'NKD'] == [0, 0, 1]
        n, k, d = (int(group[a]['end_native']) for a in 'NKD')
        outcomes[n, k, d] += 1
        lids = sorted((c['rgb'] for c in json.loads(group['K']['cans'])), key=lambda c: c[2] - c[0])
        conflict = len(lids) == 2 and not (lids[0][1] < threshold <= lids[1][1])
        assert conflict == (d > k)
        if d > k:
            gains[int(group['K']['task'])] += 1
    assert gains == {46: 1, 49: 1, 50: 1, 54: 1}
    assert outcomes == {(1, 1, 1): 11, (1, 0, 1): 1, (0, 1, 1): 29, (0, 0, 1): 3, (0, 0, 0): 4}
    sample = groups[1, 1, 0, 46]
    assert [json.loads(sample[a]['contacts']) for a in 'NK'] == [['tomato_sauce_1'], ['alphabet_soup_1']]
    grasps = [[float(sample[a][f'selected_{axis}_mm']) for axis in 'xy'] for a in 'NK']
    assert round(dist(*grasps), 1) == 108.2
    assert len(motion) == int(sample['K']['steps']) == 160
    assert [int(r['step']) for r in motion] == list(range(1, 161))
    assert motion[-1]['native'] == sample['K']['end_native'] == '1'
    grip = [r for r in motion if r['phase'] == 'grasp']
    assert dist([sum(float(r[axis + '_mm']) for r in grip) / len(grip) for axis in 'xy'], grasps[1]) < 1
    assert len([r for r in motion if r['phase'] == 'test lift']) == 6


def test_camera_switches_and_panel_transfer():
    """Recover the extra-view distribution from the complete pairs, skipping one missing branch."""
    from collections import Counter, defaultdict
    from math import comb

    pairs, missing = {}, []
    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as report, \
            ZipFile(PAPER / 'AirDive-sources.zip') as paper, \
            ZipFile(PAPER / 'AirDive-evidence.zip') as evidence:
        for name in ('budget.py', 'transferfit.py', 'liftflow.py', 'cellcost.py'):
            path = 'information/' + name
            assert report.read(path) == paper.read('evidence/' + path) == evidence.read('AirDive-Evidence/report/' + path)
            assert f"run('report/{path}')".encode() in evidence.read('AirDive-Evidence/check.py')
        from fractions import Fraction
        from itertools import product
        visible = {int(r['position']): (int(r['visible']), Fraction(int(r['edge_valid']), int(r['edge_count'])))
                   for r in _rows(report, 'heldout/inputs.csv')
                   if r['condition'] != 'natural' and r['active'] == '1'}
        assert len(visible) == 18
        assert sorted(i for i, (v, e) in visible.items() if v <= 486 and e >= Fraction(1657, 2248)) == [6, 19, 25, 29, 30, 31]
        # Enumerate all four orientations of the two visibility cues. For each
        # target, monotonicity also admits every point above it in this ordering.
        costs = [dict(), dict()]
        for a, b in product((-1, 1), repeat=2):
            for targets in ((), (31,), (6,), (31, 6)):
                hits = sorted(i for i, (v, e) in visible.items() if any(
                    a * (v - visible[t][0]) >= 0 and b * (e - visible[t][1]) >= 0 for t in targets))
                for mode, lengths in enumerate(([len(hits)], range(len(hits) + 1))):
                    for n in lengths:
                        served = (31 in hits[:n], 6 in hits[:n])
                        costs[mode][served] = min(n, costs[mode].get(served, len(visible)))
        patterns = [(False, False), (True, False), (False, True), (True, True)]
        assert [[rule[p] for p in patterns] for rule in costs] == [[0, 2, 3, 6], [0, 2, 1, 6]]
        for panel in ('pairedview', 'matcheddepth', 'rim', 'heldout'):
            groups = defaultdict(list)
            for row in _rows(report, panel + '/trials.csv'):
                groups[row['layout'], row['condition']].append(row)
            for stage in _rows(report, panel + '/stages.csv'):
                if stage['mode'] != 'A' or stage['operator'] != 'refit' or stage['condition'] == 'natural':
                    continue
                key = panel, stage['layout'], stage['condition']
                group = groups[key[1:]]
                def branch(action):
                    return {(int(r['success']), int(r['stable'])) for r in group if r['sequence'] == action}
                refit, = branch('refit')
                if not branch('add'):
                    missing.append(key)
                    continue
                direct, = branch('add')
                assert key not in pairs and direct[0] == 1
                pairs[key] = int(stage['candidates']), refit, direct
    assert missing == [('heldout', '10', 'band')] and len(pairs) == 105
    train = [v for k, v in pairs.items() if k[0] == 'pairedview']
    later = [v for k, v in pairs.items() if k[0] != 'pairedview']
    assert (len(train), len(later)) == (32, 73)
    assert {(count, d[0] - r[0]) for count, r, d in train} == {(1, 1), (2, 0)}
    assert sum(count == 1 for count, _, _ in later) == 4
    assert tuple(map(sum, zip(*(d if count == 1 else r for count, r, d in later)))) == (73, 65)
    changes = Counter(d[1] - r[1] for count, r, d in pairs.values() if count == 2)
    assert changes == {1: 5, -1: 6, 0: 74}
    law = Counter()
    for gain in range(6):
        for loss in range(6 - gain):
            law[92 + gain - loss] += comb(changes[1], gain) * comb(changes[-1], loss) * comb(changes[0], 5 - gain - loss)
    assert sum(law.values()) == comb(85, 5) == 32801517
    assert law[97] == 1 and law[92] == 18064584
    assert round(sum(n * w for n, w in law.items()) / sum(law.values()), 2) == 91.94
    for page in (DOCS / "study-guide.md", DOCS / 'replays.html'):
        text = page.read_text(encoding='utf8')
        assert all(metric in text for metric in ('32,801,517', '91.94', 'remaining 73', '34 starts'))


def test_distinct_lift_retries():
    """Count each distinct retry once, keeping the short retries and the final-frame endpoint."""
    from collections import Counter, defaultdict
    with ZipFile(PAPER / 'AirDive-TR-sources.zip') as report:
        ids = {r['layout'] for r in _rows(report, 'replay/layouts.csv') if r['group'] == 'diff'}
        trials = defaultdict(dict)
        for row in _rows(report, 'replay/trials.csv'):
            if row['layout'] in ids:
                assert row['arm'] not in trials[row['layout']]
                trials[row['layout']][row['arm']] = row
    assert len(trials) == 40
    keys = ('native', 'all_predicates', 'last_predicate')
    counts = {key: Counter() for key in keys}
    for group in trials.values():
        keep = group['original']
        assert keep['command_class'] == group['visual']['command_class']
        assert group['proprio']['command_class'] == group['sham']['command_class']
        alternatives = {r['command_class']: r for r in group.values() if r['command_class'] != keep['command_class']}
        if alternatives:
            retry, = alternatives.values()
            for key in keys:
                counts[key][keep[key] + retry[key]] += 1
    assert [tuple(counts[k][b] for b in ('11', '10', '01', '00')) for k in keys] == [
        (8, 20, 0, 6), (4, 19, 0, 11), (9, 19, 0, 6)]


def _release_data(name):
    import json
    page = (DOCS / "index.html").read_text(encoding="utf8")
    raw, = re.findall(r'<script type="application/json" id="' + re.escape(name) + r'">(.*?)</script>', page, re.S)
    return json.loads(raw)


def test_research_page_controls():
    """Keep all archives reachable and match each interactive total to its plotted records."""
    from itertools import combinations
    page = Page("index.html")
    assert {"exchange", "recordings", "benchmark-results", "reproduce"} <= page.anchors
    assert set(_release_data("legacy-links")) == Page("replays.html").anchors
    assert {"img/pipeline.png", "img/first.png", "img/steps.png", "img/five.png",
            "img/cans.png", "replays.html", "research.js", "research.css"} <= page.targets
    assert "prefers-reduced-motion" in (DOCS / "research.css").read_text(encoding="utf8")
    records = _release_data("can-results")
    assert all(len(records[k]) == 48 and set(records[k]) == {"0", "1"} for k in "NKD")
    assert [records[k].count("1") for k in "NKD"] == [12, 40, 44]
    assert [sum(a == "0" and b == "1" for a, b in zip(records[k], records["D"])) for k in "NK"] == [32, 4]
    assert sum(a == b == "0" and c == "1" for a, b, c in zip(*(records[k] for k in "NKD"))) == 3
    schedules = _release_data("alloc-data")
    assert list(schedules) == ["Local", "Green", "Joint", "Visual"]
    results = {}
    for pair in combinations("ABCD", 2):
        results["".join(pair)] = [sum(int(branches[int(q in pair)][i]) for i, q in enumerate("ABCD"))
                                  for branches in schedules.values()]
    assert results["AC"] == [4, 3, 3, 3] and results["BC"] == [4, 4, 3, 3]
    assert results["BC"] == list(map(max, zip(*results.values())))


def test_schedule_exchange_plot():
    from statistics import mean
    plots = _release_data("exchange-data")
    assert set(plots) == {"pro", "look", "restart"}
    for name, expected in [("pro", 13.9), ("look", 2.6), ("restart", 2.9)]:
        panel = plots[name]
        cells = panel["cell"]
        count = 3 if name == "pro" else 5
        assert len(cells) == len(panel["names"]) == len(panel["never"]) == count
        assert all(len(row) == count and all(0 <= score <= 100 for score in row) for row in cells)
        indices = range(1, count) if name == "pro" else range(count)
        loss = mean(cells[i][i] - cells[i][j] for i in indices for j in indices if i != j)
        assert round(loss, 1) == expected
        if name != "pro":
            pool_loss = mean(cells[i][i] - panel["pooled"][i] for i in indices)
            assert round(pool_loss, 1) == {"look": -0.7, "restart": 1.0}[name]


def test_new_page_table_and_papers():
    """Verify all published rows, including the capability average and the two Target50 groups."""
    html = (DOCS / "index.html").read_text(encoding="utf8")
    front = (DOCS.parent / "README.md").read_text(encoding="utf8")
    for document in (html, front):
        assert TITLE in document and "bash reproduce_paper.sh" in document
        for filename in ("AirDive-20261230.pdf", "AirDive-20261229.pdf", "AirDive_ICML2027.pdf", "AirDive_TR.pdf", "AirDive_Archive.pdf"):
            assert "papers/" + filename in document
            with (DOCS / "papers" / filename).open("rb") as handle:
                assert handle.read(5) == b"%PDF-"
        assert "papers/AirDive-20261226-sources.zip" in document
    with ZipFile(DOCS / "papers/AirDive-20261226-sources.zip") as archive:
        assert archive.testzip() is None
        assert len([name for name in archive.namelist() if name.endswith(".tex")]) >= 3
    with (DOCS.parent / "results/final/scores.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8
    for row in rows:
        name, score = row["benchmark"], row["score"]
        key = '<th scope="row">' + name + '</th>'
        assert html.count(key) == 1
        tr = html.split(key, 1)[1].split("</tr>", 1)[0]
        n, d = int(row["successes"]), int(row["starts"])
        assert f"<td>{n:,} / {d:,}</td>" in tr and f"<strong>{score}%</strong>" in tr
        assert f"| {name} | {n:,}/{d:,} | **{score}** |" in front
    assert "61.02%" in front and "61.02%" in html


def test_recorded_point_cloud_and_paired_videos():
    """Validate the plotted crop, first-contact steps and release identifiers of all four clip pairs."""
    import base64
    import json
    import math
    import struct
    home = Page("index.html")
    assert {"grasp.js", "grasp-data.js"} <= home.targets
    assert {"grasp-cloud", "local-cloud", "joint-cloud", "pair-time", "film-time"} <= home.anchors
    text = (DOCS / "grasp-data.js").read_text(encoding="utf8")
    recording = json.loads(text.split("window.AirDiveRecording = ", 1)[1].strip().removesuffix(";"))
    raw = base64.b64decode(recording["xyzrgb"], validate=True)
    plotted = list(struct.iter_unpack("<hhhBBB", raw))
    assert len(plotted) == recording["count"] == 5483
    fits = ((87.20823969815285, -219.19993434355789), (42.34937443280519, -120.78504448132759))
    gap = math.dist(*fits)
    assert round(gap, 3) == recording["span"]
    ux, uy = ((b-a)/gap for a, b in zip(*fits))
    cx, cy = ((a+b)/2 for a, b in zip(*fits))
    expected = []
    with ZipFile(PAPER / "AirDive-TR-sources.zip") as z:
        source = z.read("information/cloud0.csv").decode("utf8")
    for row in csv.DictReader(source.splitlines()):
        x, y, z = (float(row[key]) for key in ("x", "y", "height"))
        if z >= 115 or min(math.dist((x, y), c) for c in fits) >= 37:
            continue
        u = (x-cx)*ux + (y-cy)*uy
        v = (y-cy)*ux - (x-cx)*uy
        expected.append((round(u*50), round(v*50), round(z*50), *(int(row[k]) for k in "rgb")))
    assert plotted == expected
    hand = recording["hand"]
    assert [len(hand[k]) for k in "NKD"] == [85, 80, 80]
    assert hand["N"][:20] == hand["K"][:20] == hand["D"][:20]
    assert hand["N"][-1][0] < 0 < hand["K"][-1][0] and hand["D"][-1][0] > 0
    with (DOCS / "videos/records.csv").open(encoding="utf8") as f:
        records = {item["clip"]: item for item in csv.DictReader(f)}
    assert set(recording["clips"]) == {"outside", "packet", "close", "oven"}
    for name, clip in recording["clips"].items():
        pair = [records[name + "-" + suffix] for suffix in ("reference", "combined")]
        assert [int(item["steps"]) for item in pair] == clip["steps"]
        assert [item["success"] for item in pair] == ["0", "1"]
        assert all(pair[0][k] == pair[1][k] for k in ("state_sha256", "image_sha256", "task", "instruction"))
        assert all(int(item["fps"]) == clip["fps"] for item in pair)


def test_landing_images_and_downloads():
    """Protect the public cards and cross-check the paper, source archive and diagram."""
    import hashlib
    import struct

    page = (DOCS / "index.html").read_text(encoding="utf8")
    readme = (DOCS.parent / "README.md").read_text(encoding="utf8")
    assert 'src="docs/img/airdive-hero.png"' in readme
    assert 'property="og:image" content="https://modaxiansheng.github.io/AirDive/img/airdive-social.png"' in page
    for filename, size in (("airdive-hero.png", (2200, 683)),
                           ("airdive-social.png", (1200, 630)),
                           ("pipeline.png", (1944, 708))):
        img = (DOCS / "img" / filename).read_bytes()
        assert img[:8] == b"\x89PNG\r\n\x1a\n"
        assert struct.unpack(">II", img[16:24]) == size
    assert set(re.findall(r"https://modaxiansheng.github.io/AirDive/#([\w-]+)", readme)) <= Page("index.html").anchors
    folder = DOCS / "papers"
    paths = {}
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        expected, path = line.split("  ")
        assert path == Path(path).name and path not in paths
        paths[path] = expected
        assert hashlib.sha256((folder / path).read_bytes()).hexdigest() == expected
    assert {"AirDive-20261226-sources.zip", "AirDive_ICML2027.pdf", "AirDive_TR.pdf", "AirDive_Archive.pdf"} <= paths.keys()
    with ZipFile(folder / "AirDive-20261226-sources.zip") as files:
        for item in ("FigureCode/overview/banner.py", "FigureCode/overview/pipeline64.py", "AirDive64/pipeline64.pdf"):
            assert files.getinfo(item).file_size > 0


def test_signed_preprint_resources():
    """Keep the preprint, website metadata, citation and PDF links in sync."""
    papers = DOCS / "papers"
    home = (DOCS / "index.html").read_text(encoding="utf8")
    readme = (DOCS.parent / "README.md").read_text(encoding="utf8")
    cite = (DOCS.parent / "CITATION.cff").read_text(encoding="utf8")
    bib = (papers / "AirDive-20261230.bib").read_text(encoding="utf8").strip()
    assert bib in home and bib in readme
    arxiv = "2612.47757"
    url = f"https://arxiv.org/abs/{arxiv}"
    doi = f"10.48550/arXiv.{arxiv}"
    assert url in Page("index.html").targets and f"]({url})" in readme
    assert f'name="citation_arxiv_id" content="{arxiv}"' in home
    assert f'name="citation_doi" content="{doi}"' in home
    preferred = cite.split("preferred-citation:", 1)[1]
    assert f'  url: "{url}"' in preferred and f'  doi: "{doi}"' in preferred
    for key, value in (("eprint", arxiv), ("archivePrefix", "arXiv"),
                       ("primaryClass", "cs.RO"), ("doi", doi), ("url", url)):
        assert re.search(rf"^ +{key}\s*=\s*\{{{re.escape(value)}\}},?$", bib, re.M)
    byline = re.findall(r'<meta name="citation_author" content="([^"]+)">', home)
    assert len(byline) == 8
    assert re.findall(r'<meta name="citation_author_institution" content="([^"]+)">', home) == (
        re.findall(r'affiliation: "([^"]+)"', cite)
    )
    assert [last + ", " + given for given, last in (n.split() for n in byline)] == [
        n.strip() for n in re.split(r"\s+and\s+", re.search(r"author\s*=\s*\{([^}]*)\}", bib)[1])
    ]
    for filename in ("AirDive-20261230.pdf", "AirDive-20261230-numerical.zip", "AirDive-20261230.bib"):
        assert "papers/" + filename in Page("index.html").targets
        assert "papers/" + filename in readme
    if shutil.which("pdfinfo"):
        meta = subprocess.check_output(["pdfinfo", papers / "AirDive-20261230.pdf"]).decode("utf8")
        assert re.search(r"(?m)^Author:\s+(.+)$", meta)[1].strip() == ", ".join(byline)
        pages = re.search(r"(?m)^Pages:\s+(\d+)", meta)[1]
        assert home.count(pages + " pages") == 2
    with ZipFile(papers / "AirDive-20261230-numerical.zip") as numbers:
        assert numbers.testzip() is None
        root = "numerical-review/"
        for line in numbers.read(root + "SHA256SUMS").decode().splitlines():
            digest, name = line.split(maxsplit=1)
            assert hashlib.sha256(numbers.read(root + name.lstrip("*./"))).hexdigest() == digest, name
    for line in (papers / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        digest, name = line.split()
        assert hashlib.sha256((papers / name).read_bytes()).hexdigest() == digest, name
    chart = _release_data("exchange-data")["pro"]["cell"]
    result = home.split('id="paper-result"', 1)[1].split("</section>", 1)[0]
    for i in (1, 2):
        a, b = chart[1][i], chart[2][i]
        assert f"<td>{a:.1f}%</td><td>{b:.1f}%</td><td><strong>{a-b:.1f}</strong></td>" in result


def test_abstract_and_download_archive():
    """Make the article the source of truth for the public abstract and retain old links."""
    home = (DOCS / "index.html").read_text(encoding="utf8")
    readme = (DOCS.parent / "README.md").read_text(encoding="utf8")
    cite = (DOCS.parent / "CITATION.cff").read_text(encoding="utf8")
    abstract = re.search(r'<details id="paper-abstract">.*?<p>([^<]+)</p>', home, re.S)[1]
    assert abstract in readme and abstract in cite
    if shutil.which("pdftotext"):
        first = subprocess.check_output(
            ["pdftotext", "-l", "1", DOCS / "papers" / "AirDive-20261230.pdf", "-"]
        ).decode("utf8")
        letters = lambda text: re.sub(r"[^a-z]", "", text.lower().replace("ﬁ", "fi").replace("ﬂ", "fl"))
        # The abstract runs over two columns, so compare the text on each side of the break.
        assert letters(abstract)[:560] in letters(first)
        assert letters(abstract)[-200:] in letters(first)
    for day in ("20261228", "20261229"):
        for suffix in (".pdf", "-sources.zip", ".bib"):
            url = "papers/AirDive-" + day + suffix
            assert url in Page("index.html").targets and url in readme and (DOCS / url).is_file()
    assert 'name="citation_pdf_url" content="https://modaxiansheng.github.io/AirDive/papers/AirDive-20261230.pdf"' in home
    for rate in ("61.2%", "56.1%", "69.9%"):
        assert f'<b>{rate}</b>' in home and f'--rate:{rate}' in home
