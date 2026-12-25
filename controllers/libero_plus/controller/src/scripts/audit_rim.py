"""Counterfactual on the recorded first attempts, changing only delivery XY.

Do not mix this with live inference scores. No privileged state is used in this
script. The only new observation is the initial, software-rendered depth image.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path

import cv2
import numpy as np

from airdive.adapters.libero import make
from airdive.api import Target
from airdive.geometry import crop, destination
from airdive.qwen import boxes


def software_renderer():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("LIBGL_ALWAYS_SOFTWARE") != "1":
        raise RuntimeError("Run this audit with CUDA hidden and Mesa software rendering enabled")
    from mujoco.egl import egl_ext as egl
    query = ctypes.CFUNCTYPE(ctypes.c_char_p, egl.EGLDeviceEXT, egl.EGLint)(
        egl.eglGetProcAddress("eglQueryDeviceStringEXT"))
    ids = [i for i, dev in enumerate(egl.eglQueryDevicesEXT())
           if b"EGL_MESA_device_software" in (query(dev, egl.EGL_EXTENSIONS) or b"")]
    if len(ids) != 1:
        raise RuntimeError("No unique software device")
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(ids[0])
    cv2.setNumThreads(1)


def rim_xy(obs, box):
    """Estimate the horizontal center of a container from the upper rim in RGB-D."""
    z = destination(obs, box)[2]
    x0, y0, x1, y1 = box
    dx, dy = round(.15*(x1-x0)), round(.15*(y1-y0))
    cloud, valid = crop(obs.camera, (max(0, x0-dx), max(0, y0-dy),
                                     min(1000, x1+dx), min(1000, y1+dy)))
    mask = valid & (np.abs(cloud[:, :, 2] - z) < .018)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    if count < 2:
        raise ValueError("No visible rim")
    xy = cloud[labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax(), :2]
    if len(xy) < 20:
        raise ValueError("Too few depth returns")
    lo, hi = np.quantile(xy, [.02, .98], axis=0)
    return (lo + hi) / 2


def trial(row, size):
    env = make(**row["job"])
    try:
        obs = env.reset()
        from OpenGL import GL
        renderer = GL.glGetString(GL.GL_RENDERER) or b""
        if b"llvmpipe" not in renderer:
            raise RuntimeError(f"Unexpected renderer {renderer}")
        _, box = list(boxes(row["plans"][0]["text"], size, size))
        xy = rim_xy(obs, box)
        old = next(m["xyz"][:2] for m in row["moves"] if m["phase"] == "transport")
        stop = row["plans"][1]["at_step"] if len(row["plans"]) > 1 else row["steps"]
        finished = False
        for m in row["moves"]:
            if finished or m["at_step"] >= stop:
                break
            xyz = np.array(m["xyz"])
            if m["phase"] in ("transport", "place", "release", "retract"):
                xyz[:2] = xy
            command = Target(m["arm"], xyz, m["opening"], m["yaw"])
            for _ in range(m["steps"]):
                finished = env.step(command)
                if finished:
                    break
        return dict(task=row["job"]["task"], old_xy=old, new_xy=xy.tolist(),
                    success=env.result()["success"], steps=env.steps, original_steps=stop,
                    renderer=renderer.decode())
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    software_renderer()
    coverage = json.loads((args.results / "object-coverage.json").read_text())
    results = []
    for item in coverage["tasks"]:
        root = args.results / item["run"]
        size = json.loads((root / "schedule.json").read_text())["size"]
        row = json.loads((root / (item["uid"] + ".json")).read_text())
        data = trial(row, size)
        data.update(uid=item["uid"])
        print(data, flush=True)
        results.append(data)
    args.output.write_text(json.dumps(dict(protocol="first_attempt_xy_only_no_new_inference",
                                          code=coverage["code"], trials=results), indent=2)+"\n")


if __name__ == "__main__":
    main()
