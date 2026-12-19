from types import SimpleNamespace as NS

import pytest
from airdive_lean.occlusion import schedule, transport
from airdive_lean.regions import Decline


def test_order_is_not_reused_across_layouts():
    blocks = [NS(block=NS(color=c)) for c in ("blue", "green", "red")]
    memory = NS(pairs=blocks, text="cover from left to right", uncover=("green", "red", "blue"))
    plan = {"cover": ["blue", "green", "red"], "uncover": list(memory.uncover)}
    assert schedule(memory, plan)[-1] == ("uncover", "blue")
    for invalid in (dict(plan, cover=plan["cover"][::-1]), dict(plan, uncover=plan["cover"]),
                    dict(plan, python="pass"), None):
        with pytest.raises(Decline):
            schedule(memory, invalid)


def operation(aperture):
    cup = NS(xy=(-.22, -.19), z=.071, body_width=.063)
    return transport(cup, (-.22, -.09), .765, lambda arm: next(aperture), lambda *a, **kw: None)


def test_empty_hand_retracts_without_transport():
    steps = operation(iter(()))
    next(steps)
    next(steps)
    assert next(steps)["op"] == "grip"
    assert steps.send(dict(holding=False, width_m=None))["gripper"] == -1
    assert next(steps)["xyz"][:2] == [-.22, -.19]
    assert next(steps)["op"] == "home"
    with pytest.raises(StopIteration) as stop:
        next(steps)
    assert stop.value.value is False


def test_stop_on_slip_before_horizontal_travel():
    steps = operation(iter((.65, 0.)))
    for _ in range(3):
        next(steps)
    assert steps.send(dict(holding=True, width_m=.061))["xyz"][:2] == [-.22, -.19]
    with pytest.raises(Decline, match="lost at lift"):
        next(steps)


def test_bypass_model_still_requires_geometry_and_reobservation(monkeypatch):
    from airdive_lean import occlusion as o
    from types import SimpleNamespace as Obj
    source = Obj(xy=(-.22, -.19), z=.071, body_width=.063)
    target = Obj(xy=(-.22, -.09), color="green")
    order = Obj(pairs=[Obj(cup=source, block=target), Obj(block=Obj(color="red"))],
                text="cover from left to right", uncover=("red", "green"))
    monkeypatch.setattr(o, "asdict", lambda _: {})
    monkeypatch.setattr(o, "cover_roles", lambda _: order)
    scene = Obj(instruction=order.text, table_z=.765)
    calls = []
    policy = o.OcclusionPolicy(lambda: scene, None, lambda event, **kw: calls.append(event))
    monkeypatch.setattr(o, "reobserve", lambda *_: {"green": {"position": "over_block"}})
    assert policy({"last": None}) == {"op": "stop"}
    assert "geometry_only" in calls
    assert policy.reason == "configuration changed"


def test_joint_ablation_only_alters_approach():
    cup = NS(xy=(-.22, -.19), z=.071, body_width=.063)
    steps = transport(cup, (-.22, -.09), .765, lambda _: .7, lambda *a, **kw: None,
                      approach="joint")
    assert next(steps)["path"] == "joint"
    assert next(steps)["path"] == "line"
