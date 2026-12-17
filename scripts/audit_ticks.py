"""Check one RoboTwin table32 trace against its measuring and control code.

The archive contains every tick time but only the first crossing pose and
the preceding peak displacement. Earlier poses cannot be replayed from it.
"""
from hashlib import sha256
import math
from pathlib import Path

import numpy as np


SOURCES = dict(tick_sha="tick_twin.py", measurement_sha="motion_eval.py",
               controller_sha="twin_table.py", base_controller_sha="twin_eval.py")
SOURCE = "SAPIEN scene.step return, commanded-arm measured pinch, >=1 mm"


def _check(test, reason):
    if not test:
        raise ValueError(reason)


def _integer(x):
    _check(type(x) is int and x >= 0, "Invalid step or tick index")
    return x


def _time(x):
    _check(type(x) in (float, int) and math.isfinite(x) and x >= 0, "Invalid timing or distance")
    return x


def _xyz(x):
    _check(isinstance(x, list) and len(x) == 3 and
           all(type(v) in (int, float) and math.isfinite(v) for v in x), "Invalid XYZ position")
    return x


def _close(x, expected):
    return math.isclose(_time(x), expected, rel_tol=1e-9, abs_tol=1e-12)


def _clock(raw, duration):
    stamps, commands = raw["tick_times_ms"], raw["tick_commands"]
    _check(isinstance(stamps, list) and len(stamps) == _integer(raw["tick_count"]),
           "Wrong physics tick count")
    _check(isinstance(commands, list) and len(commands) == _integer(raw["steps"])
           <= _integer(raw["budget"]) and raw["budget"] > 0, "Wrong native command count")
    if commands:
        _check(math.isclose(_time(raw["sim_timestep_s"]), 1/250, rel_tol=1e-6),
               "Unexpected simulation timestep")
    else:
        _check(raw["sim_timestep_s"] is None, "Timestep without a command")
    gaps = np.diff([_time(t) for t in stamps])
    if len(gaps):
        _check(gaps.min() > 0, "Non-monotone tick clock")
        rate = 1000*len(gaps)/(stamps[-1]-stamps[0])
        _check(_close(raw["control_hz"], rate), "Inconsistent wall-clock tick rate")
        _check(_close(raw["tick_period_p99_ms"], np.percentile(gaps, 99)),
               "Inconsistent P99 tick period")
    else:
        _check(raw["control_hz"] is raw["tick_period_p99_ms"] is None,
               "Period statistics without intervals")
    last, stop = 0, 0.
    for i, cmd in enumerate(commands, 1):
        first, end = _integer(cmd["first_tick"]), _integer(cmd["last_tick"])
        _check(_integer(cmd["step"]) == i and cmd["arm"] in ("left", "right")
               and first == last+1 <= end <= len(stamps), "Broken tick-to-command coverage")
        _check(stop <= _time(cmd["start_ms"]) <= stamps[first-1]
               <= stamps[end-1] <= _time(cmd["end_ms"]) <= duration,
               "Command timestamps do not enclose its ticks")
        last, stop = end, cmd["end_ms"]
    _check(last == len(stamps), "Unassigned physics ticks")


def _moves(raw, duration):
    commands, moves = raw["tick_commands"], raw["moves"]
    _check(isinstance(moves, list), "Missing action segments")
    _check(raw["first_move_ms"] == (moves[0]["start_ms"] if moves else None),
           "First command timestamp mismatch")
    if moves:
        _time(raw["first_move_ms"])
    offset, stop = 0, 0.
    for move in moves:
        end = offset + _integer(move["steps"])
        _check(_integer(move["at_step"]) == offset < end <= len(commands) and end-offset <= 7,
               "Broken command-to-move coverage")
        _check(all(c["arm"] == move["arm"] for c in commands[offset:end]),
               "Arm changed inside a move")
        _check(stop <= _time(move["start_ms"]) <= commands[offset]["start_ms"]
               < commands[end-1]["end_ms"] <= _time(move["end_ms"]) <= duration,
               "Move timestamps do not enclose its commands")
        error = math.dist(_xyz(move["xyz"]), _xyz(move["actual"]))
        _check(_close(move["error_m"], error), "Move position error mismatch")
        offset, stop = end, move["end_ms"]
    _check(offset == len(commands), "Unassigned native commands")


def _motion(raw, physical):
    key, stamp = ("motion", "first_motion_ms") if physical else ("command_motion", "command_motion_ms")
    event = raw[key]
    if event is None:
        _check(raw[stamp] is None, "Missing motion event")
        # Even without the initial pose, endpoints over 2 mm apart cannot
        # both be within 1 mm of a common origin.
        observed = {}
        crossing = raw["motion"]
        for move in raw["moves"]:
            arm, point = move["arm"], move["actual"]
            previous = observed.setdefault(arm, [])
            _check(all(math.dist(point, p) < .002 for p in previous),
                   "Different endpoints contradict missing motion")
            if crossing and crossing["arm"] == arm:
                _check(math.dist(point, crossing["origin"]) < .001,
                       "Endpoint contradicts missing command motion")
            previous.append(point)
        return
    step, ms = _integer(event["step"]), _time(event["ms"])
    _check(1 <= step <= raw["steps"] and ms == _time(raw[stamp]), "Motion index or time mismatch")
    cmd = raw["tick_commands"][step-1]
    _check(event["arm"] == cmd["arm"], "Motion on uncommanded arm")
    distance = math.dist(_xyz(event["origin"]), _xyz(event["xyz"]))
    _check(_close(event["displacement_m"], distance) and event["displacement_m"] >= .001
           and distance >= .001-1e-12, "Invalid first displacement")
    stamps = raw["tick_times_ms"]
    if physical:
        tick = _integer(event["tick"])
        _check(cmd["first_tick"] <= tick <= cmd["last_tick"] and stamps[tick-1] == ms,
               "Motion does not correspond to the reported physics tick")
        peak = _time(event["prior_max_m"])
        _check(peak < .001 and (tick > 1 or peak == 0), "Invalid pre-motion peak")
        for move in raw["moves"]:
            if move["arm"] == event["arm"] and move["at_step"]+move["steps"] < step:
                _check(math.dist(event["origin"], move["actual"]) <= peak+1e-10,
                       "Earlier move already exceeded the reported peak")
        if tick == cmd["last_tick"]:
            returned = raw["command_motion"]
            _check(returned and returned["step"] == step
                   and math.dist(event["xyz"], _xyz(returned["xyz"])) < 1e-8,
                   "Final physics pose disagrees with action return")
    else:
        _check(stamps[cmd["last_tick"]-1] <= ms <= cmd["end_ms"],
               "Motion timestamp outside command return")
        tick_event = raw["motion"]
        _check(tick_event and tick_event["step"] <= step and tick_event["ms"] <= ms,
               "Motion detected on command return before physics")
        if tick_event["arm"] == event["arm"]:
            _check(tick_event["origin"] == event["origin"], "Motion origins differ")
        for move in raw["moves"]:
            if move["at_step"] + move["steps"] == step:
                _check(math.dist(event["xyz"], move["actual"]) < 1e-8,
                       "Measured return pose differs from move endpoint")


def _plans(raw, duration):
    plans, commands = raw["plans"], raw["tick_commands"]
    _check(isinstance(plans, list) and 1 <= len(plans) <= 2 and plans[0]["at_step"] == 0,
           "Unexpected number or start of plans")
    previous, last = 0., 0
    for plan in plans:
        start, total = _time(plan["start_ms"]), _time(plan["total_ms"])
        index = _integer(plan["at_step"])
        _check(last <= index <= len(commands) and previous <= start and start+total <= duration+1e-6,
               "Invalid planner clock")
        if index:
            _check(commands[index-1]["end_ms"] <= start, "Plan precedes previous command")
        if index < len(commands):
            _check(start <= commands[index]["start_ms"], "Plan starts after its command")
        marks = [_time(plan[k]) for k in ("first_token_ms", "source_ms") if plan.get(k) is not None]
        _check(marks == sorted(marks) and all(v <= total for v in marks), "Invalid streaming timestamps")
        _check(plan["instruction"] == raw["job"]["instruction"]
               and plan["model"] == "Qwen2.5-VL-3B-Instruct", "Wrong language or model")
        previous, last = start+total, index


def validate(raw):
    """Raise ValueError on a malformed record, mismatched source or clock."""
    try:
        _check(isinstance(raw, dict) and "error" not in raw, "Incomplete RoboTwin episode")
        for key, filename in SOURCES.items():
            expected = sha256(Path(__file__).with_name(filename).read_bytes()).hexdigest()
            _check(raw[key] == expected, f"Unexpected {key}")
        _check(raw["measurement_source"] == SOURCE, "Unexpected measurement source")
        job, result = raw["job"], raw["result"]
        _check(job["suite"] == "robotwin" and raw["mode"] == "stream"
               and result["control"] == "ee" and result["depth"] is True
               and job["config"] == result["config"] and result["instruction_source"] == "custom"
               and job["expert_check"] is result["expert_check"] is False
               and type(result["success"]) is bool, "Unexpected RoboTwin configuration")
        duration = _time(raw["seconds"])
        _check(_close(raw["end_to_end_s"], duration + _time(raw["reset_s"])),
               "Inconsistent episode duration")
        _clock(raw, duration*1000)
        _moves(raw, duration*1000)
        _motion(raw, physical=True)
        _motion(raw, physical=False)
        _plans(raw, duration*1000)
    except (KeyError, TypeError, IndexError, OverflowError, OSError) as exc:
        raise ValueError(f"Malformed RoboTwin trace: {exc}") from exc
