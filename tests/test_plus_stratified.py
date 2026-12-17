from collections import Counter
from hashlib import sha256
from pathlib import Path

import pytest

from scripts import plus_stratified as stratified, plus_visible as visible


def test_fixed_inventory_is_balanced_and_disjoint():
    jobs = stratified.jobs()
    selected = {stratified.base.digest(j) for j in jobs}
    assert len(selected) == 56
    other = stratified.base.libero_inventory.jsonl(stratified.MANIFEST.parent/"unseen28.jsonl")
    for old in (visible.config()["jobs"], other):
        assert selected.isdisjoint(stratified.base.digest(j) for j in old)
    cells = Counter((j["suite"], stratified.perturbation(j)) for j in jobs)
    assert len(cells) == 28 and set(cells.values()) == {2}
    assert all(j["seed"] == j["episode"] == 0 for j in jobs)


def test_classification_uses_native_task_ranges_independent_of_order():
    for suite, ranges in stratified.base.libero_jobs.PLUS_SMOKE.items():
        ends = (*ranges[1:], stratified.base.libero_jobs.PLUS_COUNTS[suite])
        for label, start, end in zip(stratified.base.CHANGES, ranges, ends):
            for task in (end-1, start):
                assert stratified.perturbation(dict(suite=suite, task=task, variant="plus")) == label
    for task in (-1, 2402, False):
        with pytest.raises(ValueError):
            stratified.perturbation(dict(suite="libero_spatial", variant="plus", task=task))


def test_same_visible_policy_and_distinct_launcher():
    cfg = stratified.config()
    assert cfg["code"] == visible.config()["code"]
    assert cfg["launcher_sha"] == sha256(Path(stratified.__file__).read_bytes()).hexdigest()
    assert not cfg["paced"] and cfg["model"] is None and cfg["mesa"]


def test_plus280_is_independent_and_uses_a_single_simulator(monkeypatch):
    from scripts import plus_local
    old = stratified.jobs()
    monkeypatch.setenv("AIRDIVE_PLUS_ROSTER", "plus280")
    cfg = plus_local.config()
    rows = cfg["jobs"]
    assert cfg["workers"] == 1 and len(rows) == 280 and cfg["paced"]
    assert {stratified.base.digest(j) for j in old}.isdisjoint(map(stratified.base.digest, rows))
    assert set(Counter(stratified.perturbation(j) for j in rows).values()) == {40}
    monkeypatch.setenv("AIRDIVE_PLUS_ROSTER", "../something")
    with pytest.raises(ValueError):
        stratified.jobs()
