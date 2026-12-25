"""One seeded, previously unused LIBERO-Plus instance per family and perturbation.

Generate the roster using --generate, run under the same CPU-only Mesa setup
as scripts.plus_rules, and check the archive offline with --audit.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys
from unittest.mock import patch

from scripts import plus_rules as base, plus_visible as visible


OUT = base.ROOT/"results/smoke/unseen28"
MANIFEST = base.ROOT/"configs/smoke/unseen28.jsonl"
SEED = 2026
POLICY_SHA = "9a39434018ca750220a680d1723cb1e55e624f51365d36ecd350837eabc1eec2"
CLASSIFICATION_SHA = "faa87cce3e3ba434da01df7c77523a391b5f2912e4774330b0aa1be5f6a999e6"
CATEGORIES = ("Background Textures", "Robot Initial States", "Camera Viewpoints",
              "Language Instructions", "Sensor Noise", "Objects Layout", "Light Conditions")


def draw(classification=None):
    """Verify the published contiguous category ranges before any simulation."""
    excluded = {(j["suite"], j["task"]) for path in (base.MANIFEST, base.ROOT/"configs/plus.jsonl")
                for j in base.libero_inventory.jsonl(path)}
    rng = random.Random(SEED)
    result = []
    for suite, starts in base.libero_jobs.PLUS_SMOKE.items():
        count = base.libero_jobs.PLUS_COUNTS[suite]
        if classification is not None and len(classification[suite]) != count:
            raise ValueError("Unexpected suite size")
        for label, lo, hi in zip(CATEGORIES, starts, (*starts[1:], count), strict=True):
            if classification is not None:
                for i in range(lo, hi):
                    row = classification[suite][i]
                    if row["id"] != i+1 or row["category"] != label:
                        raise ValueError("Classification does not match the installed task order")
            candidates = [i for i in range(lo+1, hi) if (suite, i) not in excluded]
            result.append(dict(variant="plus", suite=suite, task=rng.choice(candidates),
                               episode=0, seed=0))
    return result


def verify_installed():
    cfg = base.v2_results.load(Path(os.environ["LIBERO_CONFIG_PATH"])/"config.yaml")
    path = Path(cfg["benchmark_root"])/"benchmark/task_classification.json"
    data = path.read_bytes()
    if sha256(data).hexdigest() != CLASSIFICATION_SHA:
        raise ValueError("Unexpected LIBERO-Plus inventory revision")
    return draw(json.loads(data))


def config():
    cfg = visible.config()
    if cfg["code"] != POLICY_SHA:
        raise ValueError("The frozen visible policy has changed")
    jobs = base.libero_inventory.jsonl(MANIFEST)
    if jobs != draw() or len(jobs) != 28:
        raise ValueError("Unexpected held-out inventory")
    return dict(cfg, jobs=jobs, sampling_seed=SEED, classification_sha=CLASSIFICATION_SHA,
                launcher_sha=sha256(Path(__file__).read_bytes()).hexdigest())


if __name__ == "__main__":
    if "--audit" not in sys.argv:
        jobs = verify_installed()
        if sys.argv[1:] == ["--generate"]:
            with MANIFEST.open("x") as output:
                for job in jobs:
                    print(json.dumps(job, separators=(",", ":")), file=output)
            raise SystemExit(0)
    with patch.multiple(base, OUT=OUT, config=config, skills=visible.skills, audit=visible.audit):
        base.main()
