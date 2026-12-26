"""An extra calibrated overhead RGB-D sensor, with no segmentation or state labels."""
from __future__ import annotations

import numpy as np

from airdive.api import Camera, Observation


def overhead(env, obs, *, xy=(0., 0.), height=1.08, width=768, rows=512):
    # A new clean view would bypass the benchmark's camera corruptions.
    if getattr(env, "variant", "") == "plus":
        from airdive.planner import PlanningError
        raise PlanningError("Extra clean overhead view disabled for Plus")
    import mujoco
    sim = env._env.sim
    model = sim.model._model
    data = sim.data._data
    opt = mujoco.MjvOption()
    opt.geomgroup[0] = 0
    opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = False
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [*xy, obs.table_z]
    camera.distance = height
    camera.elevation = -90.
    camera.azimuth = 180.
    scene = model.vis.global_
    scene.offwidth = max(width, scene.offwidth)
    scene.offheight = max(rows, scene.offheight)
    renderer = mujoco.Renderer(model, height=rows, width=width)
    try:
        renderer.update_scene(data, camera=camera, scene_option=opt)
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        depth = renderer.render().copy()
    finally:
        renderer.close()
        # GLFW/EGL contexts are thread local. Restore the adapter's renderer.
        ctx = getattr(sim, "_render_context_offscreen", None)
        if ctx is not None:
            ctx.gl_ctx.make_current()
    f = .5 * rows / np.tan(np.deg2rad(scene.fovy) * .5)
    K = np.array([[f, 0., (width-1)/2], [0., f, (rows-1)/2], [0., 0., 1.]])
    T = np.eye(4)
    T[:3, :3] = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
    T[:3, 3] = [*xy, obs.table_z + height]
    return Observation(obs.instruction, Camera(rgb, depth, K, T), env.proprio(), obs.table_z)
