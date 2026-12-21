"""Offline only. Call after control has finished and audit hashes are verified.

score_pair compares an arm to the unrevised main-frame arm on the same layout.
No I/O, environment or controller. All fields are scalar. Run as a script for
synthetic checks. Command steps are one-based, termination is a separate event.
"""
from score361 import score


def _consistent(name, *values):
    available = [x for x in values if x is not None]
    if available and any(x != available[0] for x in available[1:]):
        raise ValueError("different " + name + " in paired inputs")


def _flags(s):
    n = s["issued_steps"]
    s["no_action"] = None if n is None else n == 0
    s["no_grasp"] = None if n is None else s["first_grasp_step"] is None
    s["lift_correct"] = s["held"] == "correct" if n is not None else None
    s["lift_scorable"] = s["held"] != "missing" if n is not None else None
    s["grasped"] = not s["no_grasp"] if n is not None else None
    s["acted"] = not s["no_action"] if n is not None else None


def _stratum(s):
    if not s["acted"] or s["status"] not in (None, "finished"):
        return "unresolved"
    if s["selection"] == "correct":
        return "initial_correct"
    if s["selection"] == "wrong":
        if s["target_covered"] is True:
            return "wrong_in_list"
        if s["target_covered"] is False:
            return "wrong_missing"
    return "unresolved"


def _flip(out, key, before, after):
    # Unknown post endpoints never become negatives. Assignment-level
    # selection and held follow 361, counting confirmed correct outcomes.
    d = None if before is None or after is None else int(after) - int(before)
    out[key + "_delta"] = d
    out[key + "_gain"] = None if d is None else d == 1
    out[key + "_loss"] = None if d is None else d == -1


def score_pair(row, receipt, audit, base_receipt, base_audit):
    """Extend score361.score, leaving the raw current-arm fields unchanged.

    initial_error is a layout attribute, independent of this arm. For a
    completed run, wrong_missing means no candidate *matched* the target
    by the 361 distance and uniqueness rule. It does not establish occlusion.
    corrected/miscorrected require two known identities and commands on both
    arms. A stopped approach still has a source. no_grasp counts runs without
    any grasp command, including no_action. held='missing' is not an empty lift.
    """
    row = row or {}
    r, b = receipt or {}, base_receipt or {}
    a, z = audit or {}, base_audit or {}
    c, d = r.get("control") or {}, b.get("control") or {}
    uid = row.get("layout", b.get("uid", r.get("uid")))
    _consistent("layout", uid, r.get("uid"), b.get("uid"), a.get("uid"), z.get("uid"))
    for rec, trace in ((r, a), (b, z)):
        _consistent("arm", rec.get("mode"), trace.get("mode"))
    for k in ("state", "instruction_sha", "vision_sha", "target"):
        _consistent(k, r.get(k), b.get(k))
    _consistent("initial candidates", c.get("candidates"), d.get("candidates"))
    old, cur = score(b, z, z), score(r, a, z)
    for s in (old, cur):
        _flags(s)
    label = _stratum(old)
    valid = all(s["status"] in (None, "finished") and s["issued_steps"] is not None
                for s in (old, cur))
    known = (valid and label != "unresolved" and cur["acted"]
             and cur["selection"] in ("correct", "wrong"))
    cmds, ref = a.get("commands") or [], z.get("commands") or []
    first = (cmds[0]["bytes"] != ref[0]["bytes"]
             if cmds and ref and cmds[0].get("bytes") and ref[0].get("bytes") else None)
    wrong = label.startswith("wrong_")
    out = dict(layout=uid, axis=row.get("axis"), task=row.get("task_one_based", row.get("task")),
               code=row.get("code"), seed=row.get("seed"), mode=r.get("mode"), reference=b.get("mode"),
               initial_error=label, initial_wrong=wrong if label != "unresolved" else None,
               corrected=(wrong and cur["selection"] == "correct") if known else None,
               miscorrected=(not wrong and cur["selection"] == "wrong") if known else None,
               paired_execution=valid, identity_pair_known=known,
               first_command_changed=first, **cur)
    for k in ("status", "steps", "issued_steps", "selected_id", "target_covered", "candidate_count",
              "source_error_mm", "source_gap_mm", "candidates_unknown", "no_action", "no_grasp",
              "lift_correct", "lift_scorable"):
        out["base_" + k] = old[k]
    for k in ("selection", "held", "success", "predicate_held", "stable", "final_predicate",
              "verified_withdrawal", "acted", "grasped"):
        before, after = old[k], cur[k]
        out["base_" + k] = before
        if k in ("selection", "held"):
            before, after = before == "correct", after == "correct"
        _flip(out, k, before if valid else None, after if valid else None)
    return out


def _selftest():
    target, other = "akita_black_bowl_1", "black_bowl_2"
    x, y = [0., 0., 0.], [.2, 0., 0.]
    row = {"layout": "synthetic"}
    def run(src, steps=3, first="00", candidates=(x,y), success=False):
        f = {"eef": x, "objects": {target:x, other:y}}
        raised = [0., 0., .08]
        h = {"eef":raised, "objects":{target:raised if src == x else x,
                                        other:y if src == x else [.2,0.,.08]}}
        cmds = [dict(stage=phase, bytes=v) for phase,v in
                zip(("approach","grasp","lift"),(first,"01","02"))][:steps]
        r = dict(status="finished", target=target, steps=steps, success=success,
                 control=dict(source=src, candidates=candidates),
                 post=dict(predicate_held=success, final_predicate=True, stable=success))
        return r, dict(commands=cmds, frames=[f,f,f,h][:steps+1])
    base, fixed = run(y), run(x, first="ee", success=True)
    p = score_pair(row, *fixed, *base)
    assert p["initial_error"] == "wrong_in_list" and p["corrected"] and p["lift_correct"]
    assert p["first_command_changed"] and p["first_diff_step"] == 1 and p["before_grasp"]
    assert p["held_gain"] and p["success_gain"] and p["predicate_held_gain"]
    assert p["stable_delta"] == 1 and p["final_predicate_delta"] == 0
    assert all(not isinstance(v,(dict,list,tuple)) for v in p.values())
    q = score_pair(row,*base,*fixed)
    assert q["miscorrected"] and q["success_loss"] and q["held_delta"] == -1
    assert score_pair(row,*run(x,candidates=[y]),*run(y,candidates=[y]))["initial_error"] == "wrong_missing"
    q = score_pair(row,*base,*run(x,steps=1))
    assert q["initial_error"] == "initial_correct" and q["base_no_grasp"] and q["miscorrected"]
    assert not q["first_command_changed"] and q["first_diff_kind"] == "termination"
    q = score_pair(row,*run(y,steps=0),*run(x,steps=0))
    assert q["initial_error"] == "unresolved" and q["no_action"] and q["corrected"] is None
    assert q["first_command_changed"] is None and q["held"] == "missing"
    q = score_pair(row,None,None,*fixed)
    assert q["success_loss"] is None and q["held_delta"] is None and q["no_action"] is None
    assert score_pair(row,*fixed,*run([.1,0,0]))["initial_error"] == "unresolved"
    try:
        score_pair(row,*fixed,*run(y,candidates=[x]))
    except ValueError:
        pass
    else:
        raise AssertionError("mismatched candidates accepted")
    print("score363 synthetic checks passed")


if __name__ == "__main__":
    _selftest()
