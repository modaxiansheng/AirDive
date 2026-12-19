"""Recompute the paired task-resampling sensitivity check with NumPy."""
import numpy as np

from check_motion_pairs import SUITES, read_pairs


def intervals(pairs, draws=10000, seed=20261219):
    index = {(p["suite"], p["task"], p["episode"]): p for p in pairs}
    rng = np.random.default_rng(seed)
    # Keep the suite counts, every paired start and the order within each task.
    offsets = (np.arange(4) * 10)[None, :, None]
    sample = (offsets + rng.integers(0, 10, (draws, 4, 10))).reshape(draws, 40)
    for event in ("first_motion_ms", "task_progress_ms"):
        values = np.array([
            [[index[suite, task, episode][arm][event] for episode in range(13, 18)]
             for suite in sorted(SUITES) for task in range(10)] for arm in "AB"
        ])
        estimates = np.quantile(values[:, sample, :], .95, axis=(2, 3))
        yield event, np.quantile(estimates[1] - estimates[0], [.025, .975])


if __name__ == "__main__":
    for name, (low, high) in intervals(read_pairs()):
        print(f"{name} B minus A P95 [{low:+.2f}, {high:+.2f}] ms")
