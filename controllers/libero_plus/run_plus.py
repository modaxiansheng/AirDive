"""Run LIBERO-Plus episodes with the 545 controller and compare them with the recorded outcomes.

This runner was written for the release. It is not the cluster worker of the scored run. It keeps the worker's
order of imports, its four layers, its call to bench.evaluate and its per-episode checks. It leaves out the
job scheduling, the claims between machines and the image archives.

  python3 run_plus.py --out results --uid 73cee587f83770d7
  python3 run_plus.py --out results --first 20          first 20 episodes of the scored order
  python3 run_plus.py --out results                     all 10,030 episodes, finished ones are skipped

Needs AIRDIVE_RUNTIME and LIBERO_CONFIG_PATH, see README.md.
"""
import argparse, csv, hashlib, importlib, json, os, sys, time, traceback
from contextlib import ExitStack
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE/"controller"
LAYERS = json.loads((HERE/"seals/code.json").read_bytes())["wrappers"]
# CPU only, Mesa software rendering and the thread counts of the scored run.
FIXED = dict(CUDA_VISIBLE_DEVICES="", LIBGL_ALWAYS_SOFTWARE="1", GALLIUM_DRIVER="llvmpipe", EGL_PLATFORM="surfaceless",
             MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", LP_NUM_THREADS="2", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
             MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PYTHONHASHSEED="0", HF_HUB_OFFLINE="1")


def table(name):
    with open(HERE/"data"/name, newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def prepare():
    sys.path[:0] = [str(CODE), str(CODE/"src")]
    os.chdir(CODE)
    import probe, bench, metrics, offline, strategy, mujoco, robosuite
    for name in ["probe", "bench", "metrics", "strategy", "offline", "relations", "pots"] + [w[0] for w in LAYERS]:
        found = Path(importlib.import_module(name).__file__).resolve()
        assert found == CODE/(name+".py"), (name, found)
    if (robosuite.__version__, mujoco.__version__) != ("1.4.1", "3.3.0"):
        print("warning: the scored run used robosuite 1.4.1 and MuJoCo 3.3.0, found",
              robosuite.__version__, mujoco.__version__, file=sys.stderr)
    return bench, metrics, strategy


def layers(strategy, side):
    stack = ExitStack()
    for name, kind, key in LAYERS:
        side[key] = {} if kind == "dict" else []
        stack.enter_context(importlib.import_module(name).installed(side[key]))
    if strategy.dispatch.__module__ != LAYERS[-1][0]:
        stack.close()
        raise RuntimeError(f"layer {LAYERS[-1][0]} is not active")
    return stack


def episode(row, model, bench, metrics, strategy):
    job = dict(episode=int(row["episode"]), seed=int(row["seed"]), suite=row["suite"], task=int(row["task"]), variant="plus")
    assert bench.uid(job) == row["uid"] and bench.libero.HORIZONS[job["suite"]] == int(row["step_limit"])
    side = {}
    with layers(strategy, side):
        report, arrays = bench.evaluate(job, model)
    assert report["steps"] <= report["budget"] == int(row["step_limit"])
    assert report["result"]["resolution"] == 256 and report["result"]["settling_steps"] == 10
    report.update(uid=row["uid"], **side, **metrics.timing(report, arrays["ticks"]))
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--uid", nargs="+")
    ap.add_argument("--first", type=int)
    args = ap.parse_args()
    if any(os.environ.get(k) != v for k, v in FIXED.items()):
        os.execve(sys.executable, [sys.executable, "-B", *sys.argv], dict(os.environ, **FIXED))
    rows = table("episodes.csv")
    if args.uid:
        wanted = set(args.uid)
        assert wanted <= {r["uid"] for r in rows}, "unknown uid"
        rows = [r for r in rows if r["uid"] in wanted]
    rows = rows[:args.first]
    recorded = {r["uid"]: r for r in table("outcomes.csv")}
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    mods = prepare()
    bench = mods[0]
    done = won = faults = 0
    with bench.server() as (info, model), bench.ref.skills():
        expected = json.loads((CODE/"server.json").read_bytes())
        if info["weights_sha"] != expected["weights_sha"]:
            raise SystemExit("the language model file differs from the scored run")
        if info["binary_sha"] != expected["binary_sha"]:
            print("warning: llama-server is another build than in the scored run", file=sys.stderr)
        for row in rows:
            path = out/(row["uid"]+".json")
            if not path.exists():
                try:
                    report = episode(row, model, *mods)
                except Exception:
                    # Not saved, so the next run tries it again. The scored run ended without any fault.
                    faults += 1
                    traceback.print_exc()
                    continue
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(report, allow_nan=False, default=lambda v: v.tolist()))
                tmp.replace(path)
            report = json.loads(path.read_bytes())
            old = recorded[row["uid"]]
            done += 1
            won += bool(report["result"]["success"])
            print(json.dumps(dict(uid=row["uid"], success=bool(report["result"]["success"]), steps=report.get("steps"),
                                  recorded_success=old["success"] == "1", recorded_steps=int(old["steps"]),
                                  same_first_image=report.get("image") == old["first_image_sha256"])), flush=True)
    print(f"{won}/{done} successful, {faults} stopped with an error")
    if faults:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
