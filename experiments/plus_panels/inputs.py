"""Read installed asset fingerprints for provenance only, before creating any policy."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

from airdive.run import digest


def sha(data):
    return sha256(data).hexdigest()


def fingerprints(jobs):
    import torch
    from libero.libero.benchmark import get_benchmark

    suites = {}
    result = {}
    for job in jobs:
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
