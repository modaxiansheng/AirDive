"""One calibrated auxiliary RGB-D view, anchored on the robot, never on scene objects."""
import numpy as np
from airdive.api import Camera
from scripts.native_eval import resize


def viewpoint(env, obs):
    origin, basis = env.robot.composite_controller.get_controller_base_pose("right")
    base = np.array(origin)
    base[2] = obs.table_z
    basis = np.asarray(basis)
    side = -1. if "right" in obs.instruction.lower() else 1.
    drawer = "drawer" in obs.instruction.lower()
    if drawer:
        point = base + basis @ [.19, side*.4, -.12]
        direction = basis[:, 0]
        elevation, distance = -37., 1.
    else:
        point = base + basis @ [.42, 0., 0.]
        direction = -basis[:, 0]
        elevation, distance = -78., 1.22
    return base, basis, point, direction, elevation, distance


def observe(env, obs, width=448, rows=352):
    import mujoco
    base, basis, point, direction, elevation, distance = viewpoint(env, obs)
    sim = env.native.sim
    ctx = sim._render_context_offscreen
    ctx.gl_ctx.make_current()
    resize(ctx, width, rows)
    model = sim.model._model
    camera = mujoco.MjvCamera()
    camera.lookat[:] = point
    camera.distance = distance
    camera.elevation = elevation
    camera.azimuth = np.degrees(np.arctan2(direction[1], direction[0]))
    scene = mujoco.MjvScene(model, maxgeom=10000)
    opt = mujoco.MjvOption()
    opt.geomgroup[0] = 0
    mujoco.mjv_updateScene(model, sim.data._data, opt, None, camera,
                           mujoco.mjtCatBit.mjCAT_ALL, scene)
    mujoco.mjr_render(mujoco.MjrRect(0, 0, width, rows), scene, ctx.con)
    rgb, z = ctx.read_pixels(width, rows, depth=True)
    near, far = model.vis.map.znear*model.stat.extent, model.vis.map.zfar*model.stat.extent
    depth = near/(1-z[::-1].astype(float)*(1-near/far))
    # MuJoCo's monocular view is centered between the two eye positions.
    left, right = scene.camera
    transform = np.eye(4)
    forward = np.asarray(left.forward)
    up = np.asarray(left.up)
    transform[:3, :3] = np.column_stack([np.cross(forward, up), -up, forward])
    transform[:3, 3] = (left.pos + right.pos)/2
    focal = rows*left.frustum_near/(left.frustum_top-left.frustum_bottom)
    K = np.array([[focal, 0, (width-1)/2], [0, focal, (rows-1)/2], [0, 0, 1.]])
    return Camera(rgb[::-1].copy(), depth, K, transform), base, basis
