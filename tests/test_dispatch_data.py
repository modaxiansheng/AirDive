"""The timing explorer must use the checked per-run values without resampling."""
from scripts.build_dispatch import TARGET, render


def test_action_timing_explorer():
    assert TARGET.read_text(encoding='utf-8') == render()
