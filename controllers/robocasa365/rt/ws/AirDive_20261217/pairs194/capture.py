"""Exact 106 recording methods. No model launcher."""
from hashlib import sha256
import json
from time import perf_counter
from unittest.mock import patch
import numpy as np
from airdive_casa import adapter

def signature(fields):
    result = {}
    for k, v in fields.items():
        a = np.ascontiguousarray(v)
        if a.dtype.hasobject:
            raise TypeError("object arrays not permitted")
        result[k] = sha256(a.dtype.str.encode() + str(a.shape).encode() + a.tobytes()).hexdigest()
    return result

def emit(file, **data):
    print(json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")), file=file, flush=True)

def camera(frame):
    return dict(rgb=frame.rgb, depth=frame.depth, K=frame.K, T=frame.T)

class Decoder:
    def __init__(self, source, out, start):
        self.source, self.out, self.start = source, out, start
        self.count = 0

    def __getattr__(self, k):
        return getattr(self.source, k)

    def predict(self, rgb, instruction, history, trace, source_ready=None):
        self.count += 1
        if self.count != 1:
            raise RuntimeError("one visual call per reset")
        emit(self.out, event="request", rgb=signature({"rgb":rgb})["rgb"],
             instruction=instruction, history=history)
        try:
            return self.source.predict(rgb, instruction, history, trace, source_ready)
        finally:
            emit(self.out, event="reply", text=trace.text, tokens=trace.tokens,
                 model=trace.model, end_ms=1000*(perf_counter()-self.start))

class Measured:
    def __init__(self, env, stream):
        self.env, self.stream, self.first = env, stream, None

    def __getattr__(self, k):
        return getattr(self.env, k)

    def step(self, target):
        # Wrap the currently selected actuator conversion, including a tilted wrist.
        convert = adapter.action
        motor = {}
        def record(*args, **kwargs):
            action = convert(*args, **kwargs)
            motor.update({k:np.asarray(v).tolist() for k,v in action.items()})
            return action
        t = 1000*(perf_counter() - self.env.start)
        if self.first is None:
            self.first = t
        with patch.object(adapter, "action", record):
            stopped = self.env.step(target)
        hand = self.env.proprio()["right"]
        emit(self.stream, step=self.env.steps, command_ms=t, returned_ms=1000*(perf_counter()-self.env.start),
             target=[target.arm, *map(float,target.xyz),float(target.opening),float(target.yaw)],
             motor=motor, measured=[*map(float,hand.xyz), float(hand.opening)], done=bool(stopped))
        return stopped
