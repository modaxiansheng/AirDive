"""Offline coverage and scheduling tests using a miniature native inventory."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import dojo_shards as dojo


class ShardTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "checkout"
        self.out = self.root.parent / "jobs"
        self.tasks = ("alpha", "beta", "beta_random")
        self.install({name: (3 if name == "alpha" else 2, 100 * (i + 1))
                      for i, name in enumerate(self.tasks)})
        mock = patch("scripts.robodojo_jobs.subprocess.check_output")
        self.read_inventory = mock.start()
        self.addCleanup(mock.stop)
        self.read_inventory.side_effect = lambda *a, **kw: json.dumps(self.inventory)

    def install(self, specs):
        base = self.root / "task/RoboDojo"
        for folder in ("config", "tasks"):
            (base / folder).mkdir(parents=True, exist_ok=True)
        config = {"common": {"eval_nums": 50}, "tasks": {}}
        self.inventory = {"tasks": [{"name": "helper", "runnable": False}]}
        for name, (count, limit) in specs.items():
            self.inventory["tasks"].append({"name": name, "runnable": True})
            config["tasks"][name] = {"eval_nums": count}
            (base / "tasks" / f"{name}.py").write_text(
                f"raise AssertionError('task imported')\nself.step_lim = {limit}\n")
        (base / "config/_task.yml").write_text(json.dumps(config))

    def check_files(self, expected):
        manifest = json.loads((self.out / "manifest.json").read_bytes())
        self.assertNotIn(str(self.root.parent), json.dumps(manifest))
        self.assertNotIn("instruction", json.dumps(manifest))
        self.assertEqual(manifest["total"], len(expected))
        self.assertEqual(manifest["shard_count"], len(manifest["shards"]))
        seen = set()
        counts = []
        for index, shard in enumerate(manifest["shards"]):
            self.assertEqual(shard["index"], index)
            self.assertEqual(shard["file"], f"shard-{index:03d}.jsonl")
            payload = (self.out / shard["file"]).read_bytes()
            self.assertEqual(sha256(payload).hexdigest(), shard["sha256"])
            rows = [json.loads(line) for line in payload.splitlines()]
            self.assertTrue(all(set(r) == {"suite", "task", "seed", "episode"} for r in rows))
            self.assertTrue(rows)
            ids = [dojo.uid(r) for r in rows]
            self.assertEqual(shard["uids"], ids)
            self.assertEqual(shard["count"], len(set(ids)))
            self.assertTrue(seen.isdisjoint(ids))
            seen.update(ids)
            counts.append(Counter((r["task"], r["seed"]) for r in rows))
            self.assertEqual(shard["step_budget"], sum(manifest["step_limits"][r["task"]] for r in rows))
        self.assertEqual(seen, expected)
        self.assertEqual(manifest["uid_set_sha256"], sha256("\n".join(sorted(seen)).encode()).hexdigest())
        sizes = [c.total() for c in counts]
        self.assertLessEqual(max(sizes) - min(sizes), 1)
        for key in set().union(*counts):
            self.assertLessEqual(max(c[key] for c in counts) - min(c[key] for c in counts), 1)
        return manifest

    def test_full_schedule_reads_once_and_is_lossless(self):
        specs = {f"cfg_{i}": (25 if i < 24 else 50, (i % 8 + 1) * 150) for i in range(54)}
        self.install(specs)
        expected = {dojo.uid(dict(suite="robodojo", task=name, seed=s, episode=e))
                    for name, (n, _) in specs.items() for s in range(3) for e in range(n)}
        self.assertEqual(len(expected), 6300)
        for n in (8, 16):
            self.out = self.out.parent / f"jobs-{n}"
            self.read_inventory.reset_mock()
            dojo.generate(self.root, self.out, n)
            self.read_inventory.assert_called_once()
            manifest = self.check_files(expected)
            budgets = [s["step_budget"] for s in manifest["shards"]]
            self.assertLessEqual(max(budgets) - min(budgets), max(manifest["step_limits"].values()))

    def test_subset_cli_is_deterministic_and_preserves_uids(self):
        args = ["dojo_shards", "--root", str(self.root), "--output", str(self.out),
                "--shards", "3", "--seed", "2", "--seed", "0", "--task", "beta_random",
                "--task", "alpha", "--per-task", "1"]
        with patch.object(sys, "argv", args), patch("builtins.print"):
            dojo.main()
        expected = {dojo.uid(dict(suite="robodojo", task=t, seed=s, episode=0))
                    for t in ("alpha", "beta_random") for s in (0, 2)}
        self.assertIn("c8c0c242c868b520", expected)
        self.check_files(expected)
        other = self.out.parent / "repeat"
        self.inventory["tasks"].reverse()
        dojo.generate(self.root, other, 3, tasks=["alpha", "beta_random"], seeds=[0, 2], per_task=1)
        self.assertEqual({p.name: p.read_bytes() for p in self.out.iterdir()},
                         {p.name: p.read_bytes() for p in other.iterdir()})

    def test_refuse_existing_directory(self):
        self.out.mkdir()
        existing = self.out / "shard-000.jsonl"
        existing.write_text("untouched")
        with self.assertRaises(FileExistsError):
            dojo.generate(self.root, self.out, 1, tasks=self.tasks)
        self.assertEqual(existing.read_text(), "untouched")
        self.assertFalse((self.out / "manifest.json").exists())

    def test_interleave_limits_and_rotate_seeds(self):
        dojo.generate(self.root, self.out, 1, tasks=self.tasks, per_task=1)
        jobs = [json.loads(line) for line in (self.out / "shard-000.jsonl").read_bytes().splitlines()]
        self.assertEqual([r["task"] for r in jobs], ["beta_random", "alpha", "beta"] * 3)
        self.assertEqual([r["seed"] for r in jobs], [0, 1, 2, 1, 2, 0, 2, 0, 1])

    def test_invalid_requests_never_publish(self):
        for options in ({"shards": 0}, {"shards": 22}, {"seeds": []}, {"seeds": [-1]},
                        {"seeds": [0, 0]}, {"per_task": 0}, {"tasks": ["helper"]},
                        {"tasks": ["alpha", "alpha"]}, {"tasks": []}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                dojo.generate(self.root, self.out, **({"shards": 1, "tasks": self.tasks} | options))
            self.assertFalse(self.out.exists())
        with patch.object(dojo, "uid", return_value="collision"), self.assertRaisesRegex(ValueError, "UID"):
            dojo.generate(self.root, self.out, 1, tasks=self.tasks)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
