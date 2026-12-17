import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from airdive.adapters import libero
from airdive_transfer import groceries
from airdive_v2.evaluate import Clock
from airdive_v2.planner import Planner
from airdive_v3 import evaluate
from scripts import extended_libero as ext, v2_results


ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / "configs/smoke/long90.jsonl"


def test_uniform_smoke_jobs_and_scoped_adapter():
    jobs = [json.loads(s) for s in JOBS.read_text().splitlines()]
    assert jobs == [dict(suite="libero_90", variant="base", task=i, episode=0, seed=2026)
                    for i in range(0, 90, 9)]
    saved = (libero.HORIZONS, libero._base_suite, libero._benchmark,
             evaluate.SKILLS, evaluate.fingerprint)
    digest = hashlib.sha256(bytes.fromhex(v2_results.code_hash(ROOT, "transfer-pro80")) +
                            b"scripts/extended_libero.py\0" + Path(ext.__file__).read_bytes())
    with pytest.raises(RuntimeError, match="controlled exit"):
        with ext.extended_libero():
            assert evaluate.fingerprint() == digest.hexdigest()
            assert evaluate.SKILLS["groceries"] is groceries
            assert evaluate.Planner is Planner
            assert all(libero.make(**job).max_steps == 520 for job in jobs)
            for variant in ("pro", "plus"):
                with pytest.raises(ValueError):
                    libero.make(**dict(jobs[0], variant=variant))
            with pytest.raises(ValueError):
                libero.make(**dict(jobs[0], suite="libero_10"))
            raise RuntimeError("controlled exit")
    restored = (libero.HORIZONS, libero._base_suite, libero._benchmark,
                evaluate.SKILLS, evaluate.fingerprint)
    assert all(a is b for a, b in zip(saved, restored))
    with pytest.raises(ValueError):
        libero.make(**jobs[0])


def test_native_task_count_and_index_bounds(monkeypatch):
    benchmark = NS(get_num_tasks=lambda: 90, get_task=lambda i: NS(language=f"text {i}"),
                   get_task_bddl_file_path=lambda i: f"{i}.bddl", get_task_init_states=lambda i: [i])
    modules = {"libero.libero.benchmark": NS(get_benchmark=lambda name: lambda: benchmark),
               "libero.libero.envs": NS(OffScreenRenderEnv=object)}
    monkeypatch.setattr(ext, "import_module", modules.__getitem__)
    with ext.extended_libero():
        assert libero._task("base", ext.SUITE, ext.SUITE, 89) == (object, "89.bddl", [89], "text 89")
        with pytest.raises(IndexError):
            libero._task("base", ext.SUITE, ext.SUITE, 90)
    benchmark.get_num_tasks = lambda: 10
    with ext.extended_libero(), pytest.raises(RuntimeError, match="Expected 90"):
        libero._benchmark("base", ext.SUITE)


def test_preserves_measured_millimetre_threshold():
    env = NS(proprio=lambda: {"right": NS(xyz=np.zeros(3))},
             _env=NS(step=lambda x: ({"robot0_eef_pos": np.array([x, 0., 0.])},)))
    with ext.extended_libero():
        assert evaluate.Clock is Clock
        clock = evaluate.Clock(env, False)
        clock.step(.00099)
        assert clock.first is None
        clock.step(.001)
        assert clock.first is not None


def test_cli_passes_options_and_rejects_invalid_index_before_launch(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(evaluate, "main", lambda: calls.append(evaluate.fingerprint()))
    argv = ["extended_libero", "--jobs", str(JOBS), "--output", str(tmp_path), "--paced",
            "--python", sys.executable, "--weights", "Qwen3.5-4B", "--retry-errors"]
    monkeypatch.setattr(sys, "argv", argv)
    ext.main()
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps(dict(suite="libero_90", variant="base", task=90)))
    argv[2] = str(bad)
    with pytest.raises(SystemExit):
        ext.main()
    assert calls == [ext.fingerprint()]
