"""Verify the development results and extract the revised figure and tables offline."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PANEL = ROOT / "AirDive-reproduction"
SCRIPTS = {
    "AirDive-reproduction/reproduce.py": "1e3a6ae1d28a6fcabda49b516c81787dab54f0b89d70b9f27d54e725f80d4cf2",
    "wrist/check.py": "6126149e2ce4ab09ed77dc771310847e1fd753abcac2d5484a067af25ae481a7",
    "decisions/check.py": "3d44656a967428f539ce4b0b93bb6067a086fb3bca03be3d72a8dd90ec2effab",
}
CONTEXT = "39591d5fb460253cf67af75f1a0539d9e4a9dc76e00075fa3359eb27e037fc22"
MANUSCRIPT = "2ff3996ae9e54686886729f240a021f609eff71f726090ab98acaa09ba0e202e"
FIELDS = ("dispatch_s", "change_s", "feedback_s")


def check(condition, what):
    if not condition:
        raise ValueError(what)


def verified(path, digest):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(raw).hexdigest() == digest, "Changed file " + path.name)
    return raw


def previous():
    for name, digest in SCRIPTS.items():
        verified(ROOT / name, digest)
    return [json.loads(subprocess.check_output([sys.executable, "-IBS", name], cwd=ROOT))
            for name in SCRIPTS]


def rows(label):
    with (PANEL / (label + ".csv")).open(newline="", encoding="ascii") as f:
        return list(csv.DictReader(f))


def first_figure(prior, context):
    readings = rows("aperture")
    program = prior["targeted_diagnostics"]["trials"]["Sort randomized"]
    common = [r for r in readings if r["original_target"] and r["revised_target"]]
    step = next(int(r["step"]) for r in common if float(r["original_target"]) != float(r["revised_target"]))
    check(step == prior["sorting"]["left_target_first_difference_step"] == 47, "First left target difference")
    check(program["additional"]["success"] is False, "Unpaired counterexample")
    points, labels, inspection = [], [], {}
    for name in ("original", "revised"):
        trial = program[name]
        trace = [r for r in readings if r[name + "_measured"]]
        check([int(r["step"]) for r in trace] == list(range(trial["steps"] + 1)), "Complete trace")
        data = [(name, int(r["step"]), r[name + "_target"], r[name + "_measured"]) for r in trace]
        points.extend(data)
        _, _, target, measured = data[step]
        labels.append([name.title(), f'{trial["feedback_s"]:.3f}', f"{float(target):.2f}",
                       f"{float(measured):.3f}", "Pass" if trial["success"] else "Fail"])
        queries = [r for r in rows("inspection") if r["program"] == name]
        after = {int(r["after_step"]) for r in queries}
        c = context["inspection"][name]
        check(after == {step - 1} and c["first_wrist_localization_after"] < step - 1, "Inspection order")
        inspection[name] = dict(c, segmentation_after=step - 1, queries=len(queries),
                                detections=sum(int(r["found"]) for r in queries),
                                first_confidence=float(queries[0]["confidence"]))
    difference = [round(math.hypot(*v), 6) for v in context["earlier_original_minus_revised_goal_mm"]]
    check(difference == [float(r["distance_mm"]) for r in rows("motion_difference")], "Goal distances")
    zoom = [r for r in points if 40 <= r[1] <= 60]
    check(len(zoom) == 42 and len(points) == 1627, "Plot population")
    return dict(first_left_target_difference=step, labels=labels, zoom_samples=len(zoom),
                full_samples=len(points), earlier_position_differences_mm=difference,
                inspection=inspection, additional_revised_success=program["additional"]["success"]), points, zoom


def timing(records, field):
    samples = [float(r[field]) for r in records if r[field]]
    percentile = statistics.quantiles(samples, n=20, method="inclusive")[-1]
    return [len(samples), f"{statistics.median(samples):.3f}", f"{percentile:.3f}",
            sum(x < 5 for x in samples)]


def panel(prior, context):
    r = rows("episodes")
    t1 = [[name] + timing(r, key)
          for name, key in zip(["First dispatch", "Changed target", "First feedback"], FIELDS)]
    t2 = []
    for dim in ("Generalization", "Precision", "Long-Horizon", "Memory", "Open", "Pooled"):
        group = [v for v in r if dim == "Pooled" or v["dimension"] == dim]
        fast = [v for v in group if v["feedback_s"] and float(v["feedback_s"]) < 5]
        n, s, f, b = len(group), sum(int(v["success"]) for v in group), len(fast), sum(int(v["success"]) for v in fast)
        check([n, f, s, b] == prior["panel"]["counts_N_early_success_both"][dim], "Capability")
        t2.append([{"Long-Horizon": "Long horizon", "Pooled": "Total"}.get(dim, dim), n, s, f, b])
    macro = round(100 * statistics.mean(row[2]/row[1] for row in t2[:-1]), 2)
    observed = [v for v in r if v["feedback_s"]]
    same = [timing(observed, k)[2] for k in ("dispatch_s", "feedback_s")]
    check(same == ["2.333", "5.893"] and t1[0][3] == "2.326", "Different denominators")
    dc = df = 0
    for v in r:
        d, c, f = [min(float(v[k] or "inf"), 5) for k in FIELDS]
        dc += c - d
        df += f - d
    check(round(100*dc/df, 1) == prior["panel"]["time_decomposition_5s"]["DC_percent_of_DF"], "Time partition")
    n, success, fast, joint = t2[-1][1:]
    t3, prefixes = [], {}
    for label, info in context["prefixes"].items():
        hit, = [v for v in r if v["dispatch_s"] == info["dispatch_s"]]
        grips = info["steps_per_grip_before_feedback"]
        bound = int(hit["feedback_step"]) - 1 if hit["feedback_step"] else info["terminal_step"]
        check(sum(grips) == bound and all(k == 2 for k in grips), "Gripper call accounting")
        counts = dict(gripper_calls=len(grips), steps_before_feedback=bound)
        if "localization_after_steps" in info:
            check(max(info["localization_after_steps"]) <= bound, "Localization steps")
            counts["localizations"] = len(info["localization_after_steps"])
        if "deferred_reset_prompts_by_view" in info:
            counts["deferred_queries"] = sum(info["deferred_reset_prompts_by_view"])
        if "repeated_basket_rejections" in info:
            counts["reported_repeated_rejections"] = info["repeated_basket_rejections"]
        prefixes[label] = counts
        if float(hit["feedback_s"] or "inf") >= 5:
            t3.append([label] + [f"{float(hit[k]):.3f}" if hit[k] else "missing" for k in FIELDS] +
                      [hit["feedback_step"] or "---", "success" if int(hit["success"]) else "failure"])
    check(len(t3) == n - fast == 6, "Missed-deadline rows")
    return dict(table1=t1, table2=t2, table3=t3, observed=len(observed), missing=n-len(observed),
                dispatch_and_feedback_p95_same_sample_s=same, before_target_share_percent=round(100*dc/df, 1),
                timely_failures=fast-joint, successes_outside_deadline=success-joint,
                pooled_success_percent=round(100*success/n, 2), macro_success_percent=macro,
                timely_and_successful_percent=round(100*joint/n, 2), prefixes=prefixes)


def verify_tex(path, output, traces, zoom):
    # Read the TeX as plain text. No typesetting, macro expansion or includes.
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    text = raw.decode("utf-8")
    fig = text.split("% BEGIN SORT", 1)[1].split("% END SORT", 1)[0]
    for i, color in enumerate(("rust", "seagreen")):
        name, first, target, measured, verdict = output["figure1"]["labels"][i]
        y = 94 - 13*i
        for x, value in [(0, name), (68, first+" s"), (114, target), (159, measured), (227, verdict)]:
            check(f"at ({x},{y}){{{value}}}" in fig, "Figure 1 label " + value)
        for data, width in [(traces, ".73"), (zoom, "1.15")]:
            lines = [line for line in fig.splitlines()
                     if line.startswith(r"\draw[" + color + ",line width=" + width + "pt,")]
            actual = []
            for line in lines:
                pts = re.findall(r"\(([\d.]+),([\d.]+)\)", line)
                if actual:
                    check(pts[0] == actual[-1], "Polyline join")
                    pts = pts[1:]
                actual.extend(pts)
            expected = []
            for phase, k, _, value in data:
                if phase != name.lower():
                    continue
                x, ordinate = ((130+.092*k, 32-28*i+25*(float(value)-.25)) if data is traces
                               else (17+4.1*(k-40), 4+240*(float(value)-.8)))
                expected.append((f"{x:.3f}", f"{ordinate:.3f}"))
                if data is zoom and k == output["figure1"]["first_left_target_difference"]:
                    check(f"({x:.1f},{ordinate:.3f}) circle(2.15pt)" in fig, "Step marker")
            check(expected == actual, "Measured opening plot")
    for key, label in [("table1", "panel-response"), ("table2", "dims"), ("table3", "exceptions")]:
        block = text.split(r"\label{tab:" + label + "}", 1)[1].split(r"\bottomrule", 1)[0]
        data_lines = [v.strip()[:-2] for v in block.splitlines() if "&" in v and v.strip().endswith(r"\\")]
        observed = [[cell.strip() for cell in row.split("&")] for row in data_lines]
        if key=="table2":
            # Independently check the left counts against the original panel.
            observed=[observed[0]]+[row[:2]+[x.strip("$").split(r"\to ")[0] for x in row[2:]]
                                      for row in observed[1:]]
        check(observed[1:] == [list(map(str, row)) for row in output[key]], key)
    prose = " ".join(text.split())
    n, success, early, both = output["table2"][-1][1:]
    d, f = map(float, output["dispatch_and_feedback_p95_same_sample_s"])
    belt = output["prefixes"]["Image-guided conveyor pick"]
    match = output["prefixes"]["Match a returning conveyor object"]
    loc = [output["prefixes"]["Hang mugs, " + mode]["localizations"] for mode in ("standard", "randomized")]
    gap = max(output["figure1"]["earlier_position_differences_mm"])
    mask = output["figure1"]["inspection"]["original"]
    checks = [
        f"{n} RoboDojo development inputs",
        f"Only {early} had timely feedback",
        f"Among observed responses, the 95th percentile fell from {f:.3f}~s to 4.228~s",
        f"Dispatch P95 rose from {output['table1'][0][3]}~s to 2.874~s",
        f"Successes rose from {success} to 32",
        f"In A the robot succeeded in {success} of {n} episodes ({output['pooled_success_percent']:.2f}"+r"\%)",
        rf'J(5)={both}/{n}\approx{output["timely_and_successful_percent"]:.2f}\%',
        rf'Dimension-averaged success was {output["macro_success_percent"]:.2f}\%',
        f'after step {mask["segmentation_after"]} had the same confidence ({mask["first_confidence"]:.3f})',
        f'differed by up to {gap:.2f}~mm',
        f'{belt["gripper_calls"]} gripper calls over {belt["steps_before_feedback"]} steps without a response',
        f'{match["gripper_calls"]} gripper calls precede the first qualifying action at step {match["steps_before_feedback"]+1}',
        f'involve {loc[0]} and {loc[1]} localization calls',
        f'deferred {output["prefixes"]["Imitation"]["deferred_queries"]} segmentation queries',
        "four runs on digit and equation tasks",
    ]
    for claim in checks:
        check(claim in prose, "Prose value " + claim)
    for i, line in enumerate(output["decision_rows"]):
        task, phase, dispatch, feedback, shown, count, reading, verdict = line
        y = (97, 78, 59, 22, 3, -16)[i]
        for x, value in [(223, shown), (268, count), (447, verdict)]:
            check(f"at ({x},{y}){{{value}}}" in text, "Decision figure value")
        if reading == "No digits":
            check(f"at (357,{y}){{{reading}}}" in text, "No digit reading")
        else:
            for k, symbol in enumerate(reading):
                x = 357 + (k-(len(reading)-1)/2)*15
                check(f"at ({x},{y}){{{symbol}}}" in text, "Reported placement or reading")
    audit = text.split(r"\label{tab:reset-audit}", 1)[1].split(r"\bottomrule", 1)[0]
    for name, (n,a,b,c,d) in output["reset_audit"]["counts"].items():
        line, = [x for x in audit.splitlines() if x.startswith(name + " & ")]
        check(line.endswith(f" & {n} & {a}/{b} & {c}/{d}" + r"\\"), "Reset count")
        if name != "Total":
            check(line.count(r"\filldraw[") == n, "Runs")
            check(line.count(r"\filldraw[draw=indigo,fill=indigo,") == 1, "Reference")
            check(line.count(r"\draw[") == c, "All mismatches")
            check(line.count(r"\draw[indigo,") == a, "Reference mismatches")
    check(hashlib.sha256(raw).hexdigest() == MANUSCRIPT, "Different manuscript revision")
    return "Matched Figures 1, 2, 3b, 3c, 4, 8 and 9, Tables 1 to 3, 11, 12 and 13, selected prose, Figure 7 readings, Table 7 reset counts, the input overlap counts and the reference manuscript digest"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tex", type=Path, help="optional source of the matching 17-page manuscript")
    parser.add_argument("--csv", choices=["labels", "zoom", "traces", "table1", "table2", "table3"])
    args = parser.parse_args()
    context = json.loads(verified(ROOT / "context.json", CONTEXT))
    prior, wrist, guard = previous()
    result = panel(prior, context)
    result["figure1"], traces, zoom = first_figure(prior, context)
    substitutions = [v[5] for v in guard["figure"] if v[5] != "---"]
    check(len(wrist) == 4 and len(substitutions) == 4, "Separate wrist studies")
    result["instrumented_mug_trials"] = len(wrist)
    result["digit_and_equation_checks"] = substitutions
    result["decision_rows"] = guard["figure"]
    verified(ROOT / "reset" / "check.py", "0ada749f6b95da5786120246201bf326003bcff0d757b0a155b88db589cd3210")
    result["reset_audit"] = json.loads(subprocess.check_output(
        [sys.executable, "-IBS", "reset/check.py"], cwd=ROOT))
    verified(ROOT / "response.py", "7b4e3222dce6434be90a379a344928513cbf021d557ac3af8aab7e6b562bcd74")
    cmd = [sys.executable, "-IBS", "response.py"]
    if args.tex:
        cmd.extend(["--tex", str(args.tex.resolve())])
    result["figure2"] = json.loads(subprocess.check_output(cmd, cwd=ROOT))
    verified(ROOT / "comparison" / "check.py", "e70efa8cf0b4860b347c42012c3bef8edf997eb6dd4ca98319b9365e887e5f3b")
    cmd[2] = "comparison/check.py"
    result["two_panels"] = json.loads(subprocess.check_output(cmd, cwd=ROOT))
    verified(ROOT / "clocks" / "check.py", "642649c5a4d76496d501bb3d7fbfa046be8acd8ac52b3713ddadcade638c0395")
    cmd[2] = "clocks/check.py"
    result["clock_audit"] = json.loads(subprocess.check_output(cmd, cwd=ROOT))
    verified(ROOT / "history" / "check.py", "37d73fc055e25f92c78201bbceaeda3319ccab330496d019d6a73913c3c0009d")
    cmd[2] = "history/check.py"
    result["input_overlap"] = json.loads(subprocess.check_output(cmd, cwd=ROOT))
    verified(ROOT / "allocation" / "check.py", "0224812f1bba173626c779aa977689533261fae310ae6252a54e640104fff01f")
    cmd[2] = "allocation/check.py"
    result["allocation"] = json.loads(subprocess.check_output(cmd, cwd=ROOT))
    verified(ROOT / "parallel" / "check.py", "99a39de0ef958a6070a53d461735dc86b1e2a5dcc953e48665d0715d37694d25")
    cmd[2] = "parallel/check.py"
    result["parallel"] = json.loads(subprocess.check_output(cmd, cwd=ROOT))
    verified(ROOT / "method" / "check.py", "69a82e74e1fdf386f242b9b3389c51e6f3a8c09c060d541ea824545127fdc4f0")
    cmd[2] = "method/check.py"
    result["method"] = json.loads(subprocess.check_output(cmd, cwd=ROOT))
    verified(ROOT / "protocol" / "check.py", "dd3dc3f2680eb4d59c0a310ea8fd4788b8876743933a78a9b98ffc6c137d5b49")
    cmd[2] = "protocol/check.py"
    result["protocol"] = json.loads(subprocess.check_output(cmd, cwd=ROOT))
    verified(ROOT / "deadline" / "check.py", "c8dcb28c22128f3b2f3f96592324011544963b94d93429bc6c3a795b4ea2fdde")
    cmd[2] = "deadline/check.py"
    result["deadline"] = json.loads(subprocess.check_output(cmd, cwd=ROOT))
    verified(ROOT / "timeline" / "check.py", "2b487697951f7a9906dd60c69f0383c54ab730f5fcc116b8676db7b46e2ce1b0")
    cmd[2] = "timeline/check.py"
    result["timeline"] = json.loads(subprocess.check_output(cmd, cwd=ROOT))
    old = result["table1"]
    new = result["deadline"]["table"]
    for a,b in zip(old,new[:3]):
        check(a[1:4]==b[1:4] and str(a[4])+"/54"==b[4],"Original Table 1")
    result["table1"] = new
    with (ROOT / "comparison" / "matched.csv").open(newline="") as f:
        matched = list(csv.DictReader(f))
    with (PANEL / "episodes.csv").open(newline="") as f:
        older = list(csv.DictReader(f))
    check(len(matched) == len(older) == 54, "Row count")
    for x,y in zip(matched,older):
        check((x["dimension"],x["original_success"]) == (y["dimension"],y["success"]), "Original entry")
        for k in ("dispatch","change","feedback"):
            t=y[k+"_s"]
            check(x["original_"+k+"_us"]==(str(round(float(t)*1e6)) if t else ""), "Crosswalk")
    if args.tex:
        result["source"] = verify_tex(args.tex, result, traces, zoom)
    if not args.csv:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    axes = ["program", "step", "target", "observed"]
    header, values = {
        "zoom": (axes, zoom), "traces": (axes, traces),
        "labels": (["program", "first_response_s", "target_47", "observed_47", "verdict"], result["figure1"]["labels"]),
        "table1": (["event", "seen", "median_s", "p95_s", "early_fraction", "early_pass", "early_fail"], result["table1"]),
        "table2": (["dimension", "episodes", "success", "fast", "both"], result["table2"]),
        "table3": (["family", "dispatch_s", "change_s", "feedback_s", "step", "outcome"], result["table3"])
    }[args.csv]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(values)


if __name__ == "__main__":
    main()
