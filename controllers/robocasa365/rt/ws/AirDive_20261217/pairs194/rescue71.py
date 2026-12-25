"""One optional check after the complete, unchanged column controller."""
import column66
import excluded
from airdive.planner import PlanningError
from primary import need
from scripts import fixture_routes as geom


def execute(servo, o, pending, detail, *, enabled):
    try:
        return column66.execute(servo, o, pending, detail, enabled=True)
    except PlanningError as original:
        if (not enabled or str(original) != column66.REFUSAL or servo.done or servo.log or
                servo.env.steps or (detail.get("rescue") or {}).get("declined") != "handle out of reach"):
            raise
        try:
            proposal = pending.result()
        except PlanningError:
            raise original
        offered = excluded.offer(o, proposal, str(original), detail, steps=servo.env.steps,
                                 commands=servo.log, done=servo.done, hand=servo.env.proprio()["right"])
        if offered is None:
            raise
        rail, facts = offered
        detail["rescue"] = dict(branch="exclusion", refusal=str(original), accepted=True,
                                 prior=detail["rescue"], **facts)
    geom.preapproach(servo, rail)
    if servo.done:
        return
    need(servo.env.proprio()["right"].opening >= .8, "hand not open after prealignment")
    geom.pull_drawer(servo, rail, approached=True)
