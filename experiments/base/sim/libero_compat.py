"""Bridge the installed simulator's module name and legacy NumPy initial states."""
from functools import lru_cache
from importlib import import_module
import sys
import os
import types
import numpy as np

def install():
    """Call once per simulation process, before libero.make. No GPU imports."""
    from airdive.adapters import libero
    if getattr(libero, "_wan_compat", False):
        return
    import torch
    torch.serialization.add_safe_globals([
        np.core.multiarray._reconstruct, np.ndarray, np.dtype,
        type(np.dtype(np.float64)), type(np.dtype(np.float32)),
    ])
    # Bind robosuite to the only Mesa device. Keep the scheduler's GPU mask
    # unchanged for a separately spawned model worker.
    original = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        import_module("robosuite.utils.binding_utils")
    finally:
        if original is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = original
    package = import_module("libero.libero")
    namespace = types.ModuleType("liberopro")
    namespace.__path__ = []
    namespace.liberopro = package
    sys.modules["liberopro"] = namespace
    sys.modules["liberopro.liberopro"] = package
    for name in ("benchmark", "envs"):
        sys.modules["liberopro.liberopro."+name] = import_module("libero.libero."+name)
    previous = libero._benchmark
    libero.HORIZONS = {**libero.HORIZONS, "libero_90": 520}
    @lru_cache(maxsize=12)
    def benchmark(variant, name):
        if name != "libero_90":
            return previous(variant, name)
        if variant != "base":
            raise ValueError("LIBERO-90 is a Base suite")
        suite = import_module("libero.libero.benchmark").get_benchmark(name)()
        if suite.get_num_tasks() != 90:
            raise RuntimeError("Expected 90 tasks in libero_90")
        return suite, import_module("libero.libero.envs").OffScreenRenderEnv
    libero._benchmark = benchmark
    libero._wan_compat = True
