"""Read-only provenance check on installed LIBERO assets. Not imported by policy."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check():
    from libero.libero import get_libero_path
    from libero.libero.benchmark import get_benchmark
    hashes = {}
    for name in ["libero_object", "libero_spatial", "libero_goal", "libero_10"]:
        bench = get_benchmark(name)()
        for index in range(10):
            item = bench.get_task(index)
            init = Path(get_libero_path("init_states")) / item.problem_folder / item.init_states_file
            bddl = Path(bench.get_task_bddl_file_path(index))
            state = np.asarray(bench.get_task_init_states(index)[0])
            hashes[f"{name}-{index:02d}-i0"] = dict(
                source_state_sha=sha(state.tobytes()), bddl_sha=sha(bddl.read_bytes()),
                init_sha=sha(init.read_bytes()), instruction_sha=sha(item.language.encode()))
    return hashes


def check_pro():
    import torch
    from liberopro.liberopro import get_libero_path
    from liberopro.liberopro.benchmark import get_benchmark
    hashes = {}
    for name in ["libero_object", "libero_spatial", "libero_goal", "libero_10"]:
        bench = get_benchmark(name)()
        for change in ["lan", "object", "swap", "task"]:
            suite = f"{name}_{change}"
            for index in range(10):
                item = bench.get_task(index)
                init = Path(get_libero_path("init_states")) / suite / item.init_states_file
                bddl = Path(get_libero_path("bddl_files")) / suite / item.bddl_file
                # As in the simulator adapter, use the existing trusted LIBERO distribution.
                state = np.asarray(torch.load(init, map_location="cpu", weights_only=False)[0])
                hashes[f"{suite}-{index:02d}"] = dict(
                    source_state_sha=sha(state.tobytes()), bddl_sha=sha(bddl.read_bytes()),
                    init_sha=sha(init.read_bytes()))
    return hashes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pro", action="store_true")
    args = parser.parse_args()
    args.output.write_text(json.dumps(check_pro() if args.pro else check(), indent=2) + "\n")
