"""Validate the local design and cache behavior with synthetic inputs only."""
from collections import defaultdict
import csv
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from exact_masks import ExactMasks
from stage_cache import install_images


def check():
    if not __debug__:
        raise RuntimeError("Run without optimization")
    folder = Path(__file__).resolve().parent
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, filename = line.split()
        assert hashlib.sha256((folder / filename).read_bytes()).hexdigest() == digest
    blocks = defaultdict(list)
    arms = dict(A=("1", "1"), B=("1", "0"), C=("0", "0"), D=("0", "1"))
    with (folder / "plan.csv").open(newline="", encoding="ascii") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len({r["slot"] for r in rows}) == 216
    for row in rows:
        assert (row["exact_masks"], row["extra_image"]) == arms[row["arm"]]
        assert row["geometry"] == row["fresh_process"] == "1"
        assert row["formal_credit"] == "0"
        blocks[row["block"]].append(row)
    assert len(blocks) == 54
    for block in blocks.values():
        assert sorted(r["arm"] for r in block) == sorted(arms)
        assert sorted(r["period"] for r in block) == list("1234")
        for col in ("task", "dimension", "seed", "episode", "max_steps", "index"):
            assert len({r[col] for r in block}) == 1

    def segment(rgb, **kwargs):
        return SimpleNamespace(found=True, mask=rgb[..., 0] > 0, score=1.0, box=None, reason="")
    cache = ExactMasks(SimpleNamespace(segment=segment))
    rgb = np.ones((3, 3, 3), dtype=np.uint8)
    found = cache.segment(rgb, "cup")
    found.mask[:] = False
    assert cache.segment(rgb.copy(), "cup").mask.all()
    rgb[0, 0, 0] = 0
    assert not cache.segment(rgb, "cup").mask.all()
    cache.segment(rgb, "bowl")
    assert (cache.calls, cache.cache_hits, cache.backend_calls) == (4, 1, 3)
    cache.clear()
    assert cache.byte_count == 0
    proc = SimpleNamespace(set_image=lambda _: {"prompts": []})
    clear, stats = install_images(SimpleNamespace(_processor=proc), SimpleNamespace(select_top=None))
    key = SimpleNamespace(mode="RGB", size=(3, 3), tobytes=rgb.tobytes)
    proc.set_image(key)["prompts"].append("cup")
    assert proc.set_image(key)["prompts"] == []
    assert stats == {"encoded": 1, "reused": 1}
    clear()
    assert stats == {"encoded": 0, "reused": 0}
    print("54 blocks, 216 planned development runs. Synthetic cache checks passed.")


if __name__ == "__main__":
    check()
