"""Fingerprint the installed Plus inputs without running any controller."""
from argparse import ArgumentParser
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import plus_stratified as grouped
from scripts.check_base import sha
from scripts.v2_results import digest, ROOT

OUT = ROOT/"results/diagnostics/plus-inputs.json"


def check():
    import torch
    from libero.libero.benchmark import get_benchmark

    suites = {}
    result = {}
    for job in grouped.jobs():
        name, index = job["suite"], job["task"]
        if name not in suites:
            suites[name] = get_benchmark(name)()
        suite = suites[name]
        with patch.object(torch, "load", wraps=torch.load) as read:
            vector = np.asarray(suite.get_task_init_states(index)[job["episode"]])
        if read.call_count != 1:
            raise RuntimeError("Expected a single initial state file")
        init = Path(read.call_args.args[0])
        task = Path(suite.get_task_bddl_file_path(index))
        # The wrapper encodes the view and initial-state parameters in the
        # virtual BDDL filename. The underlying file describes the base scene.
        if "_view_" in task.name and "_initstate_" in task.name:
            task = task.with_name(task.name.split("_view_")[0]+".bddl")
        result[digest(job)] = dict(bddl_sha=sha(task.read_bytes()), init_sha=sha(init.read_bytes()),
                                   source_state_sha=sha(vector.tobytes()),
                                   instruction_sha=sha(suite.get_task(index).language.encode()))
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    data = check()
    if args.record:
        with OUT.open("x") as dest:
            json.dump(data, dest, indent=2)
            dest.write("\n")
    elif data != json.loads(OUT.read_text()):
        raise ValueError("Plus input fingerprints changed")
    print("Validated", len(data), "Plus inputs")


if __name__ == "__main__":
    main()
