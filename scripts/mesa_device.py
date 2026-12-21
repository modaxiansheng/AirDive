"""Print the first EGL device that actually renders through Mesa llvmpipe."""
import os
from pathlib import Path
import subprocess
import sys

PROBE = """
import mujoco
from OpenGL import GL
context = mujoco.GLContext(384, 384)
try:
    context.make_current()
    if "llvmpipe" not in GL.glGetString(GL.GL_RENDERER).decode().lower():
        raise SystemExit(1)
finally:
    context.free()
"""


def choose():
    env = dict(os.environ, MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", EGL_PLATFORM="device",
               GALLIUM_DRIVER="llvmpipe", CUDA_VISIBLE_DEVICES="", LP_NUM_THREADS="2")
    mesa = Path("/usr/share/glvnd/egl_vendor.d/50_mesa.json")
    if mesa.is_file():
        env.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", str(mesa))
    ids = [env["AIRDIVE_MESA_DEVICE"]] if "AIRDIVE_MESA_DEVICE" in env else map(str, range(16))
    for index in ids:
        if not index.isdecimal():
            raise ValueError("Expected a numeric AIRDIVE_MESA_DEVICE")
        env["MUJOCO_EGL_DEVICE_ID"] = index
        check = subprocess.run([sys.executable, "-IB", "-c", PROBE], env=env,
                               capture_output=True, timeout=30)
        if check.returncode == 0:
            return index
        if b"ModuleNotFoundError" in check.stderr or b"out of range" in check.stderr:
            break
    raise RuntimeError("No Mesa llvmpipe EGL device. Check driver packages, MuJoCo and PyOpenGL.")


if __name__ == "__main__":
    print(choose())
