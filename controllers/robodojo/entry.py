"""One immutable RoboDojo batch. One native verdict per UID, including failures."""
import argparse
import csv
import datetime
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
import traceback

B = Path(__file__).resolve().parent
D = B.parent.parent
MODEL = "rsi_client_sam3"
VARIANT = "complete-rgbd-ik-322"
RESERVE = "cf72d7eb110cec8024e019dc05ff924ca6387353aa679eea174171c2d8a2507f"
# Python -I omits the script directory, including in --verify for reserve batches.
if str(B) not in sys.path:
    sys.path.insert(0, str(B))
INDEX = "bed75c4232911b4eb24ab33bfa2a279c324db0d66b0994dd5e25bca238853cbd"
ADAPTER = "d4fa96a5db9ab233b1d4ba263cbc0d908d9edfc4bedee3f8deadcf3288e4c377"
PAUSE = 75
MIN_BYTES = 1536 * (1 << 20)  # Only compressed receipts and queue state on shared disk.


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(valid, why):
    if not valid:
        raise ValueError(why)


def digest(p):
    return sha(p.read_bytes())


def load_batch(root, batch):
    if batch >= 1260:
        import extras
        return extras.load_batch(root, batch)
    data = (root / "inputs/batch_index.csv").read_bytes()
    require(sha(data) == INDEX and 0 <= batch < 1260, "Unexpected roster or batch")
    row = list(csv.DictReader(io.StringIO(data.decode())))[batch]
    with (root / "inputs/batches.jsonl").open("rb") as f:
        f.seek(int(row["offset"]))
        payload = f.read(int(row["length"]))
    require(sha(payload) == row["sha256"], "Unexpected batch bytes")
    spec = json.loads(payload)
    require(int(row["batch"]) == batch == spec["batch"], "Wrong batch")
    require(len(spec["jobs"]) == 5, "Missing jobs")
    for item in spec["jobs"]:
        j = item["job"]
        require(sha(json.dumps(j, sort_keys=True).encode())[:16] == item["uid"], "Wrong UID")
        require(j["suite"] == "robodojo" and j["task"] == spec["task"] and j["seed"] == spec["seed"], "Mixed batch")
    spec["batch_sha256"] = row["sha256"]
    return spec


def unstable_message(completed):
    return ("Inconsistent native joint-action accounting: failed=True, "
            f"session={completed}, ledger={completed}")


def native_interruption(env, exc):
    """Recognize only the native unstable flag after a confirmed consumed action."""
    evidence = getattr(exc, "native_unstable", None)
    if not isinstance(evidence, dict):
        raise exc
    sim = env._env
    n = env.steps
    if not (sim.unstable_envs == {0} and type(n) is int and 0 < n <= env.max_steps
            and n == int(sim.take_action_cnt[0]) and str(exc) == unstable_message(n-1)):
        raise exc
    require(set(evidence) == {"ledger", "openings", "fixed", "session_steps", "elapsed_s"},
            "Unexpected native evidence")
    return dict(steps=n, success=None, session_error=str(exc),
                native=dict(protocol="robodojo_rgbd", layout_id=env.episode, unstable_envs=[0],
                            take_action_cnt=int(sim.take_action_cnt[0])), **evidence)


def check_scope(program,fixed):
    if program not in ('arrange_largest_number','solve_equation'):
        if 'wrist_guard'in fixed:raise ValueError('unexpected wrist audit for unrelated program')
        return
    x=fixed.get('wrist_guard')
    if (type(x)is not dict or set(x)!={'attempts','left','right'} or
            not all(type(i)is int and i>=0 for i in x.values()) or x['left']+x['right']>x['attempts']):
        raise ValueError('untrusted wrist counters')


def validate(r, spec, slot, lease, manifest):
    item = spec["jobs"][slot]
    j = item["job"]
    require(r["uid"] == item["uid"] and r["job"] == j and r["model"] == MODEL, "Receipt identity mismatch")
    require(r["phase"] == "main" and r["status"] in ("scored", "unstable") and r["batch"] == spec["batch"]
            and r["slot"] == slot and re.fullmatch("[0-9]{5}", r["worker"]), "Invalid receipt metadata")
    require(r["lease_sha256"] == lease and r["batch_sha256"] == spec["batch_sha256"]
            and re.fullmatch("[a-f0-9]{64}", r["head_rgb_sha256"]), "Unpinned receipt")
    v = r["native"]
    require(type(v["layout_id"]) is int and v["layout_id"] == j["episode"]
            and v["protocol"] == "robodojo_rgbd", "Native identity")
    n = r["steps"]
    require(r["max_steps"] == spec["max_steps"] and type(n) is int and 0 <= n <= r["max_steps"], "Action budget")
    completed = n
    if r["status"] == "unstable":
        # Native take_action consumed the final command, but returned no observation.
        # The ledger and openings only cover steps with valid observations.
        completed = n - 1
        require(set(v) == {"layout_id", "protocol", "unstable_envs", "take_action_cnt"}
                and v["unstable_envs"] == [0] and type(v["unstable_envs"][0]) is int
                and type(v["take_action_cnt"]) is int and v["take_action_cnt"] == n and n > 0
                and r["success"] is None and "score" not in r
                and type(r["session_steps"]) is int and r["session_steps"] == completed
                and r["session_error"] == unstable_message(completed), "Invalid unstable event")
        actions = [a for a in r["ledger"] if a["stateful"] is True or a["env_steps"] is not None]
        require(actions and actions[-1]["stateful"] is True and actions[-1]["ok"] is False
                and actions[-1]["env_steps"] is not None
                and actions[-1]["error"] == "RuntimeError: Unstable RoboDojo environment",
                "Missing native interruption evidence")
    else:
        require(type(v.get("success")) is bool and r["success"] is v["success"]
                and "unstable_envs" not in v and "session_error" not in r, "Native verdict")
        require(type(v["score"]) in (float, int) and 0 <= v["score"] <= 100
                and (not r["success"] or v["score"] == 100), "Native grade")
    values = [x["env_steps"] for x in r["ledger"]]
    require(all(v is None or (type(v) is int and v >= 0) for v in values)
            and sum(v or 0 for v in values) == completed, "Action ledger mismatch")
    op, fixed = r["openings"], r["fixed"]
    require(op["feedback"] == fixed["feedback"] == "client_ee_joint_state", "Wrong feedback")
    require(len(op["records"]) == completed + 1 and all(i == a["step"] for i,a in enumerate(op["records"])), "Aperture log")
    program = j["task"].removesuffix("_random")
    require(fixed["program"] == program and fixed["sha256"] == manifest["files"][program]["sha256"]
            and fixed["revision"] == manifest["revision"] and fixed["segmenter"] == "ExactMasks", "Wrong controller")
    stats = r["sam_stats"]
    require(0 <= stats["hits"] <= stats["calls"] and stats["worker"]["ready"] is True, "SAM3 receipt")
    require(not r["needs_sync"] or r["usd_sync"] is True, "Missing articulation synchronization")
    require(all(math.isfinite(r[k]) and r[k] >= 0 for k in ["reset_s", "elapsed_s"]), "Timing")


    require(all(type(v) is int for v in (r["batch"], r["slot"], j["episode"], j["seed"],
             r["job"]["episode"], r["job"]["seed"], r["max_steps"])) and not r.get("error"),
            "Invalid main receipt fields")
    require(r["variant"] == "complete-rgbd-ik-322"
            and r["adapter_sha256"] == (RESERVE if spec["batch"] >= 1260 else ADAPTER)
            and r["sam_backend"] == "Sam3Pipe", "RGB-D executable provenance")
    require(("delayed_labels" in fixed) == (program == "imitate_sorting_sequence"),
            "Unexpected deferred segmentation path")
    for k, keys in (("features", ("encoded", "reused")), ("geometry", ("calls", "hits")),
                    ("masks", ("requests", "found", "backend_calls", "cache_hits"))):
        require(all(type(r[k][key]) is int and r[k][key] >= 0 for key in keys), "Cache counters")
    require(fixed["source"] == manifest["source"], "Unexpected source")
    if r["status"] == "unstable":
        # A void has no success or response latency; the replacement, if any,
        # must carry its own independent measurements.
        require("motion_ms" not in r and "nonhold_ms" not in r, "Unexpected void timing")
        return
    require(r["program"] == program and r["program_sha"] == fixed["sha256"]
            and type(r["depth_cameras"]) is list and "cam_head" in r["depth_cameras"], "RGB-D session")
    def number(v):
        return type(v) in (int, float) and math.isfinite(v) and v >= 0
    for metric in ("first_joint_dispatch_ms", "nonhold_ms", "motion_ms"):
        value = r[metric]
        require(value is None or (number(value) and value <= r["elapsed_s"] * 1000),
                "Invalid first-action timing")
    cmd, measured = r["nonhold_ms"], r["motion_ms"]
    dispatch = r["first_joint_dispatch_ms"]
    require((r["first_target"] is None) == (cmd is None)
            and (cmd is None or dispatch is not None and dispatch <= cmd), "Missing command evidence")
    fb = r["first_feedback"]
    require((fb is None) == (measured is None), "Missing measured movement evidence")
    if fb is not None:
        require(cmd is not None and cmd <= measured and fb["side"] in ("left", "right")
                and type(fb["step"]) is int and 1 <= fb["step"] <= n,
                "Invalid measured movement order")
        require(len(fb["delta"]) == 6 and all(number(x) for x in fb["delta"])
                and number(fb["gripper"]) and (max(fb["delta"]) >= .001 or fb["gripper"] >= .01),
                "Movement below threshold")


    # Recompute first response from the raw encoder prefix on publication
    # and every subsequent verification. Do not accept a dispatch as motion.
    import audit309, prefix
    check_scope(program, fixed)
    audit309.movement(dict(r, row={"max_steps": spec["max_steps"]}))
    prefix.check_prefix(r)
    if n:
        require(r["first_joint_dispatch_ms"] <= r["motion_prefix"]["steps"][0]["command_ms"],
                "Dispatch is later than the first joint command")


def publish(path, data):
    # The scheduler and batch lock exclude concurrent writers. Never replace an existing verdict.
    path.parent.mkdir(exist_ok=True)
    wire = json.dumps(data, separators=(",", ":"), allow_nan=False, default=lambda x: x.tolist()).encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".staging-", delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(gzip.compress(wire, compresslevel=5, mtime=0))
            f.flush()
            os.fsync(f.fileno())
            require(not os.path.lexists(path), "A verdict already exists")
            os.link(temp, path, follow_symlinks=False)
        finally:
            temp.unlink(missing_ok=True)


def remaining(root, spec, lease, manifest):
    missing = []
    for slot, item in enumerate(spec["jobs"]):
        path = root / "results" / (item["uid"] + ".json.gz")
        if not os.path.lexists(path):
            missing.append((slot, path))
            continue
        require(path.is_file() and not path.is_symlink(), "Invalid receipt path")
        with gzip.open(path, "rb") as f:
            record = json.load(f)
        validate(record, spec, slot, lease, manifest)
    return missing


def paused(worker):
    return (any(os.path.lexists(root / marker)
                for root in (worker, B, B.parent, D, D / "dev-v3")
                for marker in ("stop", "pause", "abort", "drain"))
            or shutil.disk_usage(B).free < MIN_BYTES)


def run_episode(rb, seg, spec, slot, worker, lease, manifest, dest, scratch, diag):
    opened_at = time.time()
    item = spec["jobs"][slot]
    j = item["job"]
    print("resetting", item["uid"], j, flush=True)
    from sam254 import send, recv
    send(seg.sock, {"reset_features": True})
    ack, _ = recv(seg.sock)
    require(ack.get("reset") is True, "Could not reset SAM3 features")
    env = rb.make(**j)
    try:
        t0 = time.monotonic()
        import yaml
        scene = yaml.safe_load((env.root/"task"/"RoboDojo"/"config"/(j["task"]+".yml")).read_bytes())
        needs_sync = any(k in scene for k in ("Articulation", "Garment"))
        if needs_sync:
            with rb._working_dir(env.root):
                rb._app(env.root)
            import carb.settings
            carb.settings.get_settings().set_bool("/physics/updateToUsd", True)
        try:
            initial = env.reset()
        except Exception as exc:
            diag["_pending_reset_exception"] = exc
            raise
        import carb.settings
        value = carb.settings.get_settings().get("/physics/updateToUsd")
        require(not needs_sync or value is True, "USD synchronization disabled")
        reset_s = time.monotonic() - t0
        require(env.max_steps == spec["max_steps"], "Native episode limit differs from roster")
        from airdive_lean.client_fixed import run_fixed
        folder = scratch / "fixed"
        head_digest = sha(initial.camera.rgb.tobytes())
        diag.update(head_rgb_sha256=head_digest, reset_s=reset_s, max_steps=env.max_steps)
        print("reset", slot, j["task"], env.max_steps, flush=True)
        before = seg.calls, seg.hits, seg.elapsed

        from exact_masks import ExactMasks
        from stage_cache import repeat_geometry
        from fast_sight import accelerate
        from ik_fast import accelerate_x5
        from pyrualean.hosts import robodojo_kinematics as kin, robodojo_sight as sight
        with accelerate_x5(kin), accelerate(sight), repeat_geometry(sight) as geometry:
            loc = ExactMasks(seg)
            try:
                report = run_fixed(env, initial, folder, programs=B/"programs", segmenter=loc)
            except RuntimeError as exc:
                report = native_interruption(env, exc)
                report["variant"] = VARIANT
                status = "unstable"
            else:
                status = "scored"
                require(report["variant"] == VARIANT and report["steps"] == env.steps
                        and report["success"] is env.result()["success"], "Native mismatch")
                report["openings"] = json.loads((folder/"native/openings.json").read_bytes())
            masks = loc.stats()
        send(seg.sock, {"stats_features": True})
        features, _ = recv(seg.sock)
        require("encoded" in features and "reused" in features, "Missing SAM3 feature telemetry")
        stats = dict(calls=seg.calls-before[0], hits=seg.hits-before[1], wall_s=seg.elapsed-before[2], worker=seg.info)
        require(seg.proc is not None and seg.proc.poll() is None, "SAM3 worker unavailable")
        record = dict(at=opened_at, job=j, model=MODEL, sam_stats=stats, sam_backend=type(seg).__name__,
                      geometry=geometry, features=features, masks=masks, adapter_sha256=digest(Path(rb.__file__)),
                      needs_sync=needs_sync, usd_sync=value,
                      reset_s=reset_s, max_steps=env.max_steps, uid=item["uid"], worker=worker,
                      batch=spec["batch"], slot=slot, status=status, phase="main",
                      lease_sha256=lease, batch_sha256=spec["batch_sha256"],
                      head_rgb_sha256=head_digest, **report)
        # Feedback vectors and NumPy scalar values must also validate after serialization.
        if status == "scored":
            for key in ("first_target", "first_feedback"):
                record[key] = json.loads(json.dumps(record[key], allow_nan=False, default=lambda x:x.tolist()))
        record = json.loads(json.dumps(record, allow_nan=False, default=lambda x:x.tolist()))
        validate(record, spec, slot, lease, manifest)
        publish(dest, record)
        print(status, item["uid"], record["success"], record["steps"], dest.stat().st_size, flush=True)
    except BaseException:
        diag["steps_seen"] = getattr(env, "steps", None)
        raise
    finally:
        env.close()


def execute(worker, batch, verify=False, partner=None):
    require(re.fullmatch("[0-9]{5}", worker), "Worker id")
    spec = load_batch(B, batch)
    lease = digest(B/"lease.sha256")
    manifest = json.loads((B/"src/airdive_lean/fixed_manifest.json").read_bytes())
    missing = remaining(B, spec, lease, manifest)
    if not verify:
        from retry import order_retries
        missing = order_retries(B, spec, missing, lease)
    jobs=[(spec,slot,dest) for slot,dest in missing]
    specs=[spec]
    if partner is not None:
        require(not verify and batch<partner<1260, "Invalid pair")
        extra=load_batch(B,partner)
        require(all(spec[k]==extra[k] for k in ("seed","task","max_steps","dimension","weight")), "Mixed scene")
        jobs.extend((extra,slot,dest) for slot,dest in remaining(B,extra,lease,manifest))
        specs.append(extra)
    if not jobs:
        print("verified", batch, len(spec["jobs"]), flush=True)
        return 0
    if verify:
        return 3
    work = B/"workers"/worker
    if paused(work):
        return PAUSE
    root = Path(os.environ["TMPDIR"]).resolve()
    require(root.parent.parent==Path("/dev/shm") and root.name=="tmp"
            and root.parent.name.startswith("airdive-296-"+worker+"-")
            and root.parent.stat().st_uid==os.geteuid()
            and not (root.parent.stat().st_mode & 0o077)
            and not root.is_symlink(), "Bad private RAM workspace")
    require(Path(os.environ["ROBODOJO_ROOT"]).resolve().parent == root.parent
            and Path.cwd() == D/"dev-v3/src", "Bad simulator environment")
    capacity=5*len(specs)
    limit = int(os.environ.get("AIRDIVE_BATCH_LIMIT", str(capacity)))
    require(1 <= limit <= capacity, "Invalid batch limit")
    sys.path.insert(0, str(B/"src"))
    from airdive.adapters import robodojo as rb
    require(digest(Path(rb.__file__)) == ADAPTER, "Simulator adapter changed")
    if batch>=1260:
        import reserve_adapter as rb
        require(digest(Path(rb.__file__))=="cf72d7eb110cec8024e019dc05ff924ca6387353aa679eea174171c2d8a2507f", "Reserve adapter changed")
        import extras
        group=spec["task"],spec["seed"]
        permitted=sum((v["task"],v["seed"])==group for v in
                      (json.loads(f.read_bytes()) for f in (B/"voids").glob("*.json")))
        require(batch in extras.GROUPS[group][:permitted], "Missing native exclusion")
    from airdive_lean import bridge
    if batch >= 1260:
        bridge.rb = rb
    require(bridge.rb is rb, "Wrong native adapter for this batch")
    from sam254 import Sam3Pipe
    from ramsteps265 import enable
    enable()
    with Sam3Pipe(startup=300, timeout=90) as seg:
        print("sam ready", seg.info, flush=True)
        for count, (spec,slot,dest) in enumerate(jobs):
            batch=spec["batch"]
            if count:
                import gc
                gc.collect()
            if count >= limit or paused(work):
                return PAUSE
            item = spec["jobs"][slot]
            diag = dict(worker=worker, batch=batch, slot=slot, lease_sha256=lease, **item)
            with tempfile.TemporaryDirectory(dir=root, prefix="episode-") as tmp:
                try:
                    run_episode(rb, seg, spec, slot, worker, lease, manifest, dest, Path(tmp), diag)
                except BaseException as exc:
                    from retry import finalize
                    finalize(exc, diag)
                    diag["traceback"] = traceback.format_exc(limit=40)[-16384:]
                    diag["sam"] = dict(calls=seg.calls, hits=seg.hits, elapsed=seg.elapsed)
                    diagnostic = {}
                    for f in Path(tmp).rglob("*.json"):
                        if f.is_file() and not f.is_symlink() and f.stat().st_size < (4 << 20):
                            diagnostic[str(f.relative_to(tmp))] = f.read_text(errors="replace")[-65536:]
                    diag["artifacts"] = diagnostic
                    print("episode error", item["uid"], diag["traceback"], flush=True)
                    publish(B/"errors"/(item["uid"]+"-"+str(time.time_ns())+".json.gz"), diag)
                    raise
    require(all(not remaining(B,s,lease,manifest) for s in specs), "Incomplete batch")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("worker")
    parser.add_argument("batch")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--partner",type=int,default=None)
    args = parser.parse_args()
    require(re.fullmatch("[0-9]{4}", args.batch), "Batch id")
    sys.argv = sys.argv[:1]
    sys.exit(execute(args.worker, int(args.batch), args.verify,args.partner))
