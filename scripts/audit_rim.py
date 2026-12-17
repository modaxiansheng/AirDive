"""Verify a Mesa software-rendered device for CPU evaluation."""
import ctypes
import os

import cv2


def software_renderer():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("LIBGL_ALWAYS_SOFTWARE") != "1":
        raise RuntimeError("Run this audit with CUDA hidden and Mesa software rendering enabled")
    from mujoco.egl import egl_ext as egl
    query = ctypes.CFUNCTYPE(ctypes.c_char_p, egl.EGLDeviceEXT, egl.EGLint)(
        egl.eglGetProcAddress("eglQueryDeviceStringEXT"))
    ids = [i for i, dev in enumerate(egl.eglQueryDevicesEXT())
           if b"EGL_MESA_device_software" in (query(dev, egl.EGL_EXTENSIONS) or b"")]
    if len(ids) != 1:
        raise RuntimeError("No unique software device")
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(ids[0])
    cv2.setNumThreads(1)
