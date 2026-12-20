"""Recompute Figure 2 from the anonymous development panel in integer microseconds."""
import argparse
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import sys

PANEL = Path(__file__).resolve().parent / "AirDive-reproduction" / "episodes.csv"
DIGEST = "0b02d403514b505c247145c3e963af7510ed09073118a5d32818ce0dd6c4e66e"
U = 1000000
H = 5 * U
FIELDS = ("dispatch_s", "change_s", "feedback_s")
BINS = ("before", "late", "unobserved")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def us(t):
    if not t:
        return None
    x = Decimal(t) * U
    check(x.is_finite() and x >= 0 and int(x) == x, "Invalid timestamp")
    return int(x)


def read():
    raw = PANEL.read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(raw).hexdigest() == DIGEST, "Panel changed")
    rows = list(csv.DictReader(raw.decode("ascii").splitlines()))
    check(len(rows) == 54, "Development panel")
    return [(tuple(us(r[k]) for k in FIELDS), int(r["success"])) for r in rows]


def summarize(rows, h=H):
    """Use only times strictly before h. A missing time contributes h after clipping."""
    check(len(rows) > 0 and h > 0, "Empty sample or invalid deadline")
    cells = {name: [0, 0] for name in BINS}
    arrivals = [[], [], []]
    gaps = [0, 0]
    missed_gap = 0
    for (d,c,f), success in rows:
        check(success in [0,1], "Verdict")
        ordered = [v if v is not None else float("inf") for v in (d,c,f)]
        check(0 <= ordered[0] <= ordered[1] <= ordered[2], "Event order")
        key = "unobserved" if f is None else "before" if f < h else "late"
        cells[key][1-success] += 1
        for vals, v in zip(arrivals, ordered):
            if v < h:
                vals.append(v)
        a,b,e = [min(t,h) for t in ordered]
        gaps[0] += b-a
        gaps[1] += e-b
        if key != "before":
            missed_gap += b-a
    # Integrate the gaps between three count functions without using episode pairing.
    # At each boundary the strict count applies to the left endpoint of the jump.
    edges = sorted(set([0, h] + sum(arrivals, [])))
    areas = [0,0]
    for lo, hi in zip(edges, edges[1:]):
        counts = [sum(t < hi for t in vals) for vals in arrivals]
        for k in range(2):
            areas[k] += (hi-lo)*(counts[k]-counts[k+1])
    check(areas == gaps, "Area and paired time intervals disagree")
    def points(times):
        pts = [(0,0)]
        for i,t in enumerate(sorted(times)):
            pts.extend([(t,i),(t,i+1)])
        return pts+[(h,len(times))]
    curves = [points(v) for v in arrivals]
    summary = dict(n=len(rows), deadline_us=h, counts_D_C_F=[len(v) for v in arrivals],
                   outcome_columns=["success", "failure"], outcomes=cells,
                   ordered_gaps=["dispatch_to_change", "change_to_feedback"],
                   sum_of_gaps_us=gaps, integrated_count_gaps_us=areas,
                   mean_gaps_s=[v/(U*len(rows)) for v in gaps],
                   before_change_fraction=gaps[0]/sum(gaps) if sum(gaps) else None,
                   fraction_of_first_gap_from_misses=missed_gap/gaps[0] if gaps[0] else None)
    return summary, curves


def verify(path, summary, curves):
    """Compare every vertex, shaded polygon, group count and symbol with the TeX source."""
    tex = path.read_text(encoding="utf8")
    check(tex.count("% BEGIN RESPONSE WINDOW")==1 and tex.count("% END RESPONSE WINDOW")==1, "Figure block")
    fig = tex.split("% BEGIN RESPONSE WINDOW")[1].split("% END RESPONSE WINDOW")[0]
    paths = [line for line in fig.splitlines() if line.endswith("% data")]
    check(len(paths)==5, "Expected two bands and three curves")
    coords = [re.findall(r"\(([\d.]+),([\d.]+)\)", line) for line in paths]
    expected = [[(f"{18+41*t/U:.5f}", f"{1.5*i:.2f}") for t,i in curve] for curve in curves]
    top, middle, bottom = expected
    check(coords == [top+middle[::-1], middle+bottom[::-1], top, middle, bottom], "Curve or band")
    for tag, v in zip(["Before", "After"], summary["mean_gaps_s"]):
        check(f"{tag} target change  {v:.3f} s" in fig, "Mean interval")
    n = summary["n"]
    d,c,f = summary["counts_D_C_F"]
    check(c == f and f"at (226,81){{{d}}}" in fig and f"at (226,72){{{f}}}" in fig, "Endpoint")
    rows = list(summary["outcomes"].values())
    totals = [sum(col) for col in zip(*rows)]
    for name, pair in zip([*BINS, "total"], [*rows,totals]):
        block = fig.split("% matrix "+name+"\n",1)[1].split("% row end",1)[0]
        values = list(map(int,re.findall(r"\{(\d+)\};", block)))
        check(values == [*pair,sum(pair)], "Displayed counts")
        if name != "total":
            check(block.count(r"\fill[seagreen]") == pair[0], "Success symbols")
            check(block.count(r"\draw[rust,") == pair[1], "Failure symbols")
    check(sum(totals) == n and f"{100*summary['before_change_fraction']:.1f}"+r"\%" in fig, "Total or share")
    for area in summary["integrated_count_gaps_us"]:
        check(f"{area/U:.3f}~s" in tex, "Appendix A integrated area")
    return "All Figure 2 curve and band vertices, counts, symbol totals, intervals, share and Appendix A areas matched."


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tex",type=Path)
    ap.add_argument("--csv",choices=["steps","outcomes"])
    opt=ap.parse_args()
    rows=read()
    summary,curves=summarize(rows)
    summary["counts_at_two_seconds"]=summarize(rows,2*U)[0]["counts_D_C_F"]
    check(summary["counts_at_two_seconds"] == [50,41,38], "Two-second sensitivity")
    check(summary["counts_D_C_F"]==[54,48,48] and list(summary["outcomes"].values())==[[28,20],[3,2],[0,1]],"Counts")
    if opt.tex:
        summary["verification"]=verify(opt.tex,summary,curves)
    if not opt.csv:
        print(json.dumps(summary,indent=2,allow_nan=False))
        return
    out=csv.writer(sys.stdout,lineterminator="\n")
    if opt.csv=="steps":
        out.writerow(["event","time_us","episodes"])
        for name, pts in zip(FIELDS,curves):
            out.writerows((name[:-2],t,k) for t,k in pts)
    else:
        out.writerow(["feedback",*summary["outcome_columns"]])
        out.writerows((name,*counts) for name,counts in summary["outcomes"].items())


if __name__ == "__main__":
    main()
