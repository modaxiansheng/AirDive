"""Check the archived routes and paired endpoints. No simulator or network."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import policy373
import rules367
import score363
import sensor371
import stat371
import v460


def check(archive):
    if not __debug__:
        raise RuntimeError("Run without optimization")
    folder = Path(__file__).resolve().parent
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, filename = line.split()
        assert hashlib.sha256((folder / filename).read_bytes()).hexdigest() == digest
    score363._selftest()
    assert policy373.run and sensor371.pair
    assert v460.route(0, 0, 100) == "refit"
    assert v460.route(4, 3, 460) == "add"
    assert v460.route(4, 3, 461) == "refit"
    with ZipFile(archive) as data:
        def rows(name):
            with data.open(f"heldout/{name}.csv") as stream:
                return list(csv.DictReader(io.TextIOWrapper(stream, encoding="ascii")))
        inputs, stages, trials = map(rows, ("inputs", "stages", "trials"))
    assert len(inputs) == 48 and len(trials) == 113
    main = {(int(r["layout"]), r["condition"], r["mode"]): r
            for r in trials if r["mode"] in ("A", "V460")}
    assert len(main) == 96
    first = {(int(r["layout"]), r["condition"]): r for r in stages
             if r["mode"] == "A" and r["stage"] == "1"}
    groups = {(i, c) for i in range(1, 17) for c in ("natural", "band", "off")}
    assert {(int(r["layout"]), r["condition"]) for r in inputs} == groups
    for r in inputs:
        key = int(r["layout"]), r["condition"]
        error = float(r["error_mm"] or "0") / 1000
        start = rules367.start("A", int(r["feasible"]), error)
        a = v = start
        if start == "refit":
            inserted = first[key]["insertable"] == "1"
            if rules367.escalate("A", start, inserted):
                a = "add"
            v = v460.route(int(r["edge_count"]), int(r["edge_valid"]), int(r["visible"]))
        for mode, route in (("A", a), ("V460", v)):
            measured = main[key + (mode,)]
            assert route == measured["route"] == r[mode + "_route"]
            assert int(measured["views"]) == int(route == "add")
    for field, expected in [("success", (11, 10)), ("stable", (10, 9))]:
        def paired(mode):
            return [int(all(main[i, c, mode][field] == "1" for c in ("band", "off")))
                    for i in range(1, 17)]
        a, v = paired("A"), paired("V460")
        assert (sum(a), sum(v)) == expected
        test = stat371.stats([x-y for x, y in zip(a, v)])
        assert (test["gain"], test["loss"], test["tied"]) == (1, 0, 15)
        print(field, sum(a), sum(v), "of 16 layouts, exact p", test["exact_p"])
    print("48 inputs and 96 recorded policy routes verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    check(parser.parse_args().archive)
