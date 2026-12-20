"""Recompute the decision study using Python 3.9+ and its standard library."""
import argparse
import csv
import hashlib
import json
from decimal import Decimal as Dec
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = ["Arrange digits", "Complete an equation", "General pickup", "Insert key",
         "Toast, standard", "Toast, randomized"]
CONDITIONS = ["panel", "revised", "additional"]


def check(test, name):
    if not test:
        raise ValueError(name)


def rows(path, expected):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(raw).hexdigest() == expected, "Changed file " + path.name)
    return list(csv.DictReader(raw.decode("ascii").splitlines()))


def analyze():
    runs = rows(ROOT / "runs.csv", "4c246705d13de0e565aac869bd9243c18c87348f6c1d294db52b3e8f9f8697f8")
    opening = rows(ROOT / "opening.csv", "4299972d7564f681cabd8dd68ae8cd7fc1896f8c3fbaf2496bf1a6f4b3bfc2f5")
    panel = rows(ROOT.parent / "AirDive-reproduction" / "episodes.csv",
                 "0b02d403514b505c247145c3e963af7510ed09073118a5d32818ce0dd6c4e66e")
    order = [(t, c) for t in TASKS for c in CONDITIONS]
    check(len(panel) == 54, "Panel size")
    for data, keys in [(runs, order), (opening, order[:6])]:
        check([(r["task"], r["condition"]) for r in data] == keys, "Trial order")
    vectors = [tuple(Dec(r["joint_" + str(j)]) for j in range(1, 7)) for r in opening]
    check(len(set(vectors)) == 1 and max(vectors[0]) >= Dec("0.001"), "Right arm response")
    figure, table, matched, unknown = [], [], set(), []
    times = ["dispatch_s", "change_s", "feedback_s"]
    for i, r in enumerate(runs):
        t, c = order[i]
        d, change, f = (Dec(r[k]) for k in times)
        steps = int(r["steps"])
        check(0 < d <= change <= f and r["feedback_step"] == "1" and steps >= 1, "Response")
        check(r["success"] in ("0", "1"), "Native verdict")
        verdict = "Pass" if int(r["success"]) else "Fail"
        if c == "panel":
            keys = ["success", "feedback_step", "control_s"]
            hits = [k for k, p in enumerate(panel)
                    if p["signal"] == "arm" and all(p[j] == r[j] for j in keys)
                    and all(abs(Dec(p[j])-Dec(r[j])) <= Dec("0.000000501") for j in times)]
            check(len(hits) == 1 and hits[0] not in matched, "Panel reference")
            matched.add(hits[0])
        replaced = "---"
        if i < 6 and c != "panel":
            queries = list(map(int, r["reset_query_after_steps"].split()))
            attempts = int(r["attempts"])
            count = int(r["left_replaced"]) + int(r["right_replaced"])
            check(count <= attempts == len(queries) and queries == sorted(queries), "Wrist checks")
            check(queries[0] == 42 and queries[-1] <= steps, "Reset query timing")
            replaced = f"{count} / {attempts}"
        else:
            check(all(not r[k] for k in ("attempts", "left_replaced", "right_replaced",
                                        "reset_query_after_steps")), "Unexpected telemetry")
        if i < 6:
            check([opening[i][k] for k in ("first_right_steps", "next_left_steps")] == ["21", "21"],
                  "Observation moves")
            figure.append([t, c, str(d), str(f), f"{f:.3f}", replaced, r["reported"], verdict])
            if t == TASKS[1]:
                unknown.append(r["reported"].count("?"))
                check(steps == 54, "Equation stop")
        else:
            if c == "panel":
                table.append([t])
            table[-1].extend([f"{f:.3f}", r["native_score"], verdict])
    check(len(matched) == 6 and unknown == [4, 2, 2], "Study composition")
    gap = 1000 * (Dec(runs[0]["feedback_s"]) - Dec(runs[1]["feedback_s"]))
    check(round(gap, 1) == Dec("4.8"), "Matched digit feedback gap")
    check(all(r[2:4] == r[5:7] and r[6] == "Fail" for r in table), "Matched manipulation")
    return dict(figure=figure, table=table, matched_panel_rows=len(matched),
                digit_panel_minus_revised_ms=float(round(gap, 1)), unresolved_equation_positions=unknown,
                randomized_toast_control_seconds_panel_and_revised=[float(r["control_s"]) for r in runs[-3:-1]],
                equal_right_arm_displacements_at_released_precision=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", choices=("figure", "table"))
    option = parser.parse_args().csv
    result = analyze()
    if option:
        import sys
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["task", "condition", "dispatch_s", "feedback_s", "display_s",
                         "replaced_over_attempts", "reported", "verdict"] if option == "figure"
                        else ["task"] + [c + "_" + v for c in CONDITIONS
                                         for v in ("feedback_s", "score", "verdict")])
        writer.writerows(result[option])
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
