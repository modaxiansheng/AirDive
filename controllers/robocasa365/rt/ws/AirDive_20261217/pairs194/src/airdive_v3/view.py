"""Render RGB-D from the existing offscreen context without rebuilding meshes."""
import numpy as np
from airdive.api import Camera, Observation
from airdive.planner import PlanningError


def overhead(env, obs, *, xy=(0., 0.), height=1.08, width=768, rows=512):
    if getattr(env, "variant", "") == "plus":
        raise PlanningError("Extra clean overhead view disabled for Plus")
    import mujoco
    sim = env._env.sim
    model = sim.model._model
    ctx = sim._render_context_offscreen
    ctx.gl_ctx.make_current()
    if width > ctx.con.offWidth or rows > ctx.con.offHeight:
        ctx.update_offscreen_size(max(width, ctx.con.offWidth), max(rows, ctx.con.offHeight))
    opt = mujoco.MjvOption()
    opt.geomgroup[0] = 0
    opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = False
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [*xy, obs.table_z]
    camera.distance, camera.elevation, camera.azimuth = height, -90., 180.
    scene = mujoco.MjvScene(model, maxgeom=2000)
    mujoco.mjv_updateScene(model, sim.data._data, opt, None, camera,
                           mujoco.mjtCatBit.mjCAT_ALL, scene)
    rect = mujoco.MjrRect(0, 0, width, rows)
    mujoco.mjr_render(rect, scene, ctx.con)
    rgb, depth = ctx.read_pixels(width, rows, depth=True)
    near, far = model.vis.map.znear*model.stat.extent, model.vis.map.zfar*model.stat.extent
    depth = near/(1-depth[::-1].astype(float)*(1-near/far))
    f = .5 * rows / np.tan(np.deg2rad(model.vis.global_.fovy) * .5)
    K = np.array([[f, 0., (width-1)/2], [0., f, (rows-1)/2], [0., 0., 1.]])
    T = np.eye(4)
    T[:3, :3] = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
    T[:3, 3] = [*xy, obs.table_z + height]
    return Observation(obs.instruction, Camera(rgb[::-1].copy(), depth, K, T), env.proprio(), obs.table_z)
