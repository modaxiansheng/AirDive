"""Lossless, on-demand PNGs for RoboDojo's private per-episode tool history."""
from pathlib import Path
import numpy as np

# One 640x480 RGB triple is 2.64 MiB. The cap covers 582 complete triples.
# Reserve storage by raw size so an encoded frame never increases this budget.
MAX_HISTORY_BYTES = 1536 << 20
KEEP_DISK_STEPS = 3


class _Image:
    __slots__ = ("rgb", "png", "encoder")

    def __init__(self, rgb, encoder):
        self.rgb = rgb
        self.png = None
        self.encoder = encoder

    def is_file(self):
        return True

    def read_bytes(self):
        if self.png is not None:
            return self.png
        rgb = self.rgb
        data = self.encoder(rgb)
        if len(data) <= rgb.nbytes:
            self.png = data
            self.rgb = None
        return data


class _Absent:
    def __init__(self, name):
        self.name = name

    def is_file(self):
        return False

    def read_bytes(self):
        raise FileNotFoundError(self.name)


class _Folder:
    def __init__(self, images):
        self.images = images

    def mkdir(self, **kwargs):
        pass

    def __truediv__(self, name):
        key = str(name)
        return self.images[key] if key in self.images else _Absent(key)


class _Root:
    def __init__(self, root):
        self.root = Path(root)
        self.folders = {}

    def __truediv__(self, name):
        key = str(name)
        if key in self.folders:
            return self.folders[key]
        return self.root / name


def enable(*, max_bytes=MAX_HISTORY_BYTES):
    """Install before constructing toolkits. Repeated calls never stack wrappers."""
    from pyrualean.hosts import robodojo_native as rn
    if type(max_bytes) is not int or max_bytes < 0:
        raise ValueError("Invalid history byte budget")
    old = getattr(rn.Steps, "_original_steps265", rn.Steps)

    class LazyFrames(old):
        _original_steps265 = old

        def __init__(self, out_dir):
            super().__init__(out_dir)
            self.root = _Root(self.root)
            self.reserved_bytes = 0

        def record(self, obs, status):
            step = len(self.records)
            # Keep the initial paths, and fall back to original files when full.
            if step < KEEP_DISK_STEPS or self.reserved_bytes >= max_bytes:
                return super().record(obs, status)
            vision = obs.get("vision") or {}
            pixels = {}
            need = 0
            for name, cam in vision.items():
                color = (cam or {}).get("color")
                if color is None:
                    continue
                arr = np.asarray(color)
                if arr.ndim != 3 or arr.shape[2] not in (3, 4) or arr.dtype != np.uint8 or not arr.size:
                    return super().record(obs, status)
                pixels[name] = arr[..., :3]
                need += pixels[name].nbytes
            if need + self.reserved_bytes > max_bytes:
                return super().record(obs, status)
            # Isaac reuses camera buffers. Own each snapshot before returning.
            images = {}
            meta = dict(vision)
            for name, rgb in pixels.items():
                frozen = rgb.copy(order="C")
                frozen.setflags(write=False)
                images[f"{name}.png"] = _Image(frozen, rn._png)
                meta[name] = dict(vision[name], color=None)
            key = f"{step:04d}"
            self.root.folders[key] = _Folder(images)
            try:
                # The upstream code still owns state, calibration, depth,
                # truncation and step indices. Only image I/O is deferred.
                index = super().record(dict(obs, vision=meta), status)
            except BaseException:
                self.root.folders.pop(key)
                raise
            self.reserved_bytes += need
            return index

    rn.Steps = LazyFrames
    return old, LazyFrames
