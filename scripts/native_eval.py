"""Run the frozen v3 policy with MuJoCo's in-place framebuffer resize.

This launcher leaves v3 importable exactly as it was evaluated. The allocation
is lazy, counted inside policy time and skipped when the camera is not used.
"""
from contextlib import contextmanager
import hashlib
from pathlib import Path

from airdive_v3 import compound, evaluate, groceries, view

_render = view.overhead
_base_fingerprint = evaluate.fingerprint


def fingerprint():
    return hashlib.sha256(bytes.fromhex(_base_fingerprint()) +
                          b"scripts/native_eval.py\0" + Path(__file__).read_bytes()).hexdigest()


def resize(ctx, width, height):
    import mujoco
    con = ctx.con
    if width > con.offWidth or height > con.offHeight:
        ctx.gl_ctx.make_current()
        mujoco.mjr_resizeOffscreen(max(width, con.offWidth), max(height, con.offHeight), con)
        if width > con.offWidth or height > con.offHeight:
            raise RuntimeError("Could not reserve RGB-D render buffer")


def overhead(env, obs, *, xy=(0., 0.), height=1.08, width=768, rows=512):
    if getattr(env, "variant", "") != "plus":
        resize(env._env.sim._render_context_offscreen, width, rows)
    return _render(env, obs, xy=xy, height=height, width=width, rows=rows)


@contextmanager
def native_camera():
    """Bind the alternative sensor only inside this single-run CLI process."""
    modules = (view, compound, groceries)
    previous = [m.overhead for m in modules]
    previous_hash = evaluate.fingerprint
    try:
        for m in modules:
            m.overhead = overhead
        evaluate.fingerprint = fingerprint
        yield
    finally:
        evaluate.fingerprint = previous_hash
        for m, f in zip(modules, previous):
            m.overhead = f


if __name__ == "__main__":
    with native_camera():
        evaluate.main()
