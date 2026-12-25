"""Unpaced CPU-only transfer ablation on the fixed LIBERO-Plus smoke inventory.

Only the native perturbed agentview and robot feedback are observed. Skills
expecting a downward-facing image receive a projection of visible RGB-D points.
Unobserved areas remain invalid. No simulator state snapshot or model is used.
"""
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import argparse
import os
import time
import traceback

import numpy as np

from airdive.adapters import libero
from airdive.api import Camera, Observation
from airdive.geometry import crop
from airdive.planner import PlanningError
from airdive.run import digest, write
from airdive_transfer import evaluate as transfer
from airdive_v3 import compound, evaluate, groceries, view
from scripts import libero_inventory, libero_jobs, v2_results


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT/"configs/smoke/plus28.jsonl"
OUT = ROOT/"results/smoke/plus28"
CHANGES = ("background", "robot", "camera", "language", "noise", "layout", "light")


def config():
    jobs = libero_inventory.jsonl(MANIFEST)
    if jobs != list(libero_jobs.jobs("plus")) or len(jobs) != 28:
        raise ValueError("The fixed Plus inventory must contain all 28 jobs in order")
    code = sha256(bytes.fromhex(transfer.fingerprint()) +
                  b"scripts/plus_rules.py\0" + Path(__file__).read_bytes()).hexdigest()
    return dict(code=code, jobs=jobs, model=None, mesa=True, paced=False, device=None,
                source="perturbed_agentview_rgbd", projection="visible_points_only")


def project(obs, *, xy=(0., 0.), height=1.08, width=768, rows=512):
    """Z-buffer native RGB-D samples with a 3x3 pixel footprint for resampling."""
    cloud, valid = crop(obs.camera, (0, 0, 1000, 1000))
    origin = np.array([*xy, obs.table_z+height])
    basis = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = basis, origin
    f = .5*rows/np.tan(np.pi/8)
    intrinsics = np.array([[f, 0., (width-1)/2], [0., f, (rows-1)/2], [0., 0., 1.]])
    valid &= cloud[..., 2] < origin[2]-.01
    points = (cloud[valid]-origin) @ basis
    colors = obs.camera.rgb[valid]
    pixels = np.rint(points[:, :2]*f/points[:, 2:] + intrinsics[:2, 2]).astype(int)
    offsets = np.indices((3, 3)).reshape(2, -1).T-1
    u, v = (pixels[:, None, :]+offsets).transpose(2, 0, 1)
    sources, offsets = np.nonzero((u >= 0) & (u < width) & (v >= 0) & (v < rows))
    if not len(sources):
        raise PlanningError("No agentview samples within the requested projection")
    flat = v[sources, offsets]*width + u[sources, offsets]
    depth = np.full(rows*width, np.inf)
    np.minimum.at(depth, flat, points[sources, 2])
    visible = depth[flat] == points[sources, 2]
    rgb = np.zeros((rows*width, 3), np.uint8)
    rgb[flat[visible]] = colors[sources[visible]]
    depth[~np.isfinite(depth)] = np.nan
    camera = Camera(rgb.reshape(rows, width, 3), depth.reshape(rows, width), intrinsics, transform)
    return Observation(obs.instruction, camera, obs.arms, obs.table_z)


def agentview(env, obs, **kwargs):
    if env.variant != "plus" or not env._wrapped_images:
        raise PlanningError("Only native Plus observations are allowed")
    return project(env.observe(), **kwargs)


@contextmanager
def skills():
    with transfer.transfer_skills(), ExitStack() as stack:
        for module in (view, groceries, compound):
            stack.enter_context(patch.object(module, "overhead", agentview))
        yield


def episode(job):
    start = time.perf_counter()
    env = libero.make(**job)
    try:
        obs = env.reset()
        from OpenGL import GL
        renderer = (GL.glGetString(GL.GL_RENDERER) or b"").decode()
        if "llvmpipe" not in renderer or not env._wrapped_images or env.variant != "plus":
            raise RuntimeError("Expected the Mesa CPU renderer and wrapped Plus observations")
        text = " ".join(obs.instruction.strip(" .").lower().split())
        moves, attempted = [], []
        selected = failure = speculative = None
        clock = evaluate.Clock(env, False)
        env._env.step = clock.step
        servo = evaluate.Servo(env, clock.start, moves)
        try:
            if groceries.items(text):
                speculative = "uncover"
                y = obs.arms["right"].xyz[1]
                servo.move("right", np.array([-.315, y, obs.table_z+.29]), 1., 0.,
                           "uncover", limit=20, tolerance=.015)
            for name in evaluate.ranked(None):
                if servo.done:
                    break
                attempted.append(name)
                before = env.steps
                if evaluate.SKILLS[name].handle(obs, servo, text):
                    selected = name
                    break
                if env.steps > before:
                    failure = "incomplete skill"
                    break
            if not selected and not failure:
                failure = "no applicable skill"
        except PlanningError as exc:
            failure = str(exc)
            selected = attempted[-1] if attempted else None
        stop = time.perf_counter()
        return dict(job=job, model=None, instruction=obs.instruction, renderer=renderer,
                    instruction_sha=sha256(obs.instruction.encode()).hexdigest(),
                    initial_rgb_sha=sha256(obs.camera.rgb.tobytes()).hexdigest(),
                    attempted=attempted, selected=selected, speculative=speculative,
                    failure=failure, steps=env.steps, budget=env.max_steps, moves=moves, holds=0,
                    first_command_ms=moves[0]["start_ms"] if moves else None,
                    first_motion_ms=clock.first, policy_s=stop-clock.start, full_s=stop-start,
                    result=env.result())
    finally:
        env.close()


def audit(folder, cfg):
    archived, rows = v2_results.read_run(folder, cfg["jobs"], verify=True)
    if archived != cfg:
        raise ValueError("Changed policy or execution settings")
    for index, row in enumerate(rows):
        row["perturbation"] = CHANGES[index % len(CHANGES)]
        raw = v2_results.load(folder/(row["uid"]+".json"))
        if "error" in raw:
            continue
        if ("llvmpipe" not in raw["renderer"] or raw["model"] is not None
                or raw["result"]["resolution"] != 256 or raw["holds"] != 0
                or raw["first_command_ms"] != (raw["moves"][0]["start_ms"] if raw["moves"] else None)
                or (raw["first_motion_ms"] is not None and
                    not 0 <= raw["first_motion_ms"] <= raw["policy_s"]*1000)):
            raise ValueError("Inconsistent Plus execution trace")
    summary = v2_results.summarize(rows)
    summary.update(per_perturbation=v2_results.by_group(rows, lambda r: r["perturbation"]),
                   without_uncover_ms=v2_results.stats(
                       r["first_motion_ms"] for r in rows if not r["cleared_view"]),
                   policy="transfer_rules", code=cfg["code"], paced=False, mesa=True,
                   source=cfg["source"], projection=cfg["projection"],
                   first_motion="After reset until observed end-effector displacement reaches 1 mm",
                   errors=sum(r["failure"] == "execution error" for r in rows))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    folder, cfg = args.output, config()
    if not args.audit:
        if any(os.environ.get(k) != "1" for k in ("LP_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS")):
            parser.error("Use a single CPU thread for Mesa, BLAS and OpenMP")
        from scripts.audit_rim import software_renderer
        software_renderer()
        folder.mkdir(parents=True, exist_ok=True)
        path = folder/"config.json"
        if path.exists():
            if v2_results.load(path) != cfg:
                raise ValueError("Cannot mix schedules or code revisions")
        else:
            write(path, cfg)
        with skills():
            for i, job in enumerate(cfg["jobs"], 1):
                dest = folder/(digest(job)+".json")
                if dest.exists():
                    continue
                try:
                    record = episode(job)
                except Exception:
                    record = dict(job=job, error=traceback.format_exc())
                write(dest, record)
                print(i, job["suite"], job["task"], record.get("result", {}).get("success"),
                      record.get("failure"), record.get("error", "")[-200:], flush=True)
    summary = audit(folder, cfg)
    if not args.audit:
        write(folder/"summary.json", summary)
    elif v2_results.load(folder/"summary.json") != summary:
        raise ValueError("Archived summary differs from the traces")
    print(summary["successes"], summary["episodes"], summary["errors"], summary["per_perturbation"])


if __name__ == "__main__":
    main()
