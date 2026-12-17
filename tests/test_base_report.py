"""Public numerical checks for the complete Base roster and matched controls."""
import csv
import pytest

from scripts import base_report as b


def test_full_result_and_explorer():
    main, wait = map(b.read, b.SHA256)
    pairs = b.matched(main, wait)
    s = b.stats(main)
    assert (s["trials"], s["successes"], s["fast_success"]) == (2000, 1843, 1624)
    assert (s["no_motion"], s["late"], s["model_selected"]) == (17, 285, 70)
    assert round(s["motion_p95_ms"], 2) == 408.07
    assert b.stats(wait)["successes"] == 186
    assert b.stats(pairs)["successes"] == 183
    assert b.javascript(main) == (b.ROOT / "docs/base-run.js").read_text()
    with pytest.raises(ValueError, match="Mismatched"):
        b.matched(main, [dict(wait[0], state_sha256="a"*64)] + wait[1:])
    with pytest.raises(ValueError, match="duplicated"):
        b.matched(main[1:] + [main[-1]], wait)


def test_missing_motion_excluded_only_from_percentiles():
    assert b.percentile([None, 10, 20], .95) == 19.5
    assert b.percentile([None], .95) is None
    with (b.ROOT / "results/base-2000.csv").open() as f:
        raw = next(csv.DictReader(f))
    for field, bad in (("first_motion_ms", "nan"), ("first_segment_ms", "-1"),
                       ("success", "2"), ("seed", "42"), ("id", "0"*16),
                       ("steps", "900"), ("holds", "-1"), ("episode_s", "0")):
        with pytest.raises(ValueError):
            b.parse({**raw, field: bad})
