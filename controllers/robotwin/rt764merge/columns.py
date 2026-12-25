from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
_TILT=math.cos(math.radians(9))
_SHAPE=(240,320)
@dataclass(frozen=True)
class Bottle:
    """Measured upright bottle, centre of body and dimensions in world metres."""
    xyz: tuple[float, float, float]
    radius: float
    height: float
    axis: tuple[float, float, float] | None = None  # RGB-D fit, either sign
def _fit_column(points, table_z):
    """Fit a standing object from observed slices. Do not assume it is on the table."""
    if len(points) < 36:
        return None
    z = points[:, 2]
    bottom, top = np.quantile(z, [.01, .99])
    height = top - bottom
    if not (.08 <= height <= .24 and bottom >= table_z-.005):
        return None
    # Two visible vertical bands make a proposed upright axis testable.
    centers, widths = [], []
    for lo, hi in ((.03, .35), (.48, .80)):
        slab = points[(z >= bottom+height*lo) & (z <= bottom+height*hi)]
        if len(slab) < 8:
            return None
        low, high = np.quantile(slab[:, :2], [.03, .97], axis=0)
        centers.append([*((low+high)*.5), np.median(slab[:, 2])])
        widths.append(np.linalg.norm(high-low))
    delta = np.subtract(centers[1], centers[0])
    if delta[2] < .025 or np.linalg.norm(delta[:2]) > .28*delta[2]:
        return None
    radius = float(np.median(widths)*.5)
    if not .012 <= radius <= .036:
        return None
    axis = tuple(map(float, delta/np.linalg.norm(delta)))
    x, y = np.mean(centers, axis=0)[:2]
    return Bottle((float(x), float(y), float((bottom+top)*.5)), radius,
                  float(height), axis=axis)

def visible_columns(world, depth, table_z):
    """Split touching projections across metric discontinuities.

    A fit estimates the visible span only. Never infer a safe hover from a
    truncated silhouette. The 12 mm bound is one minimum supported radius.
    """
    world, depth = np.asarray(world), np.asarray(depth)
    if (depth.ndim != 2 or not depth.size or world.shape != (*depth.shape, 3)
            or not .67 <= table_z <= .79):
        raise ValueError("unregistered frame or invalid table height")
    x, y, z = world.transpose(2, 0, 1)
    keep = (np.isfinite(world).all(axis=2) & np.isfinite(depth) & (depth > 0)
            & (z > table_z+.004) & (z < table_z+.50)
            & (np.abs(x) < .48) & (np.abs(y) < .42))
    ids = np.arange(keep.size, dtype=np.int32).reshape(keep.shape)
    sources, targets = [], []
    for a, b in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        valid = keep[a] & keep[b]
        with np.errstate(invalid="ignore"):
            valid &= np.linalg.norm(world[a] - world[b], axis=2) < .012
        sources.append(ids[a][valid])
        targets.append(ids[b][valid])
    src, dst = np.concatenate(sources), np.concatenate(targets)
    graph = coo_matrix((np.ones(src.size, np.int8), (src, dst)), shape=(keep.size,)*2)
    _, labels = connected_components(graph, directed=False)
    large = np.flatnonzero(np.bincount(labels) >= 36)
    labels = labels.reshape(keep.shape)
    for i in large:
        pixels = labels == i
        proposal = _fit_column(world[pixels], table_z)
        if proposal is not None:
            clipped = bool(pixels[[0, -1], :].any() or pixels[:, [0, -1]].any())
            yield proposal, pixels, clipped
@dataclass
class _Surface:
    row: dict
    side: np.ndarray
    center: np.ndarray | None = None
    radius: float | None = None
    profile: tuple = ()

def _arc(points):
    """Test and fit a measured, well-spread arc. Never extrapolate its height."""
    if len(points) < 12:
        return None
    xy = points[:, :2]
    mean = xy.mean(axis=0)
    x, y = (xy - mean).T
    a = np.column_stack((2*x, 2*y, np.ones_like(x)))
    fit, _, rank, _ = np.linalg.lstsq(a, x*x + y*y, rcond=None)
    if rank != 3:
        return None
    center = fit[:2] + mean
    delta = xy - center
    dist = np.linalg.norm(delta, axis=1)
    radius = float(np.median(dist))
    residual = np.abs(dist - radius)
    if not .012 <= radius <= .036 or np.quantile(residual, .9) > .003:
        return None
    dx, dy = delta[residual <= .003].T
    angles = np.sort(np.arctan2(dy, dx))
    span = 2*np.pi - np.diff(np.r_[angles, angles[0] + 2*np.pi]).max()
    if span < np.pi/2:
        return None
    return center, radius, float(np.median(points[:, 2]))

def _inspect(index, column, mask, clipped, xyz, support, table):
    points = xyz[mask]
    heights = points[:, 2] - table
    low = points[heights <= .012]
    apex = points[heights >= heights.max() - .002]
    top = (not clipped and len(apex) >= 12 and
           np.linalg.svd(apex[:, :2] - apex[:, :2].mean(0), compute_uv=False)[1]
           >= .002 * math.sqrt(len(apex)))
    axis_ok = abs(column.axis[2]) >= _TILT
    # Keep the existing quantile-based bottle/table test independent of actual
    # visible near-table samples. A disagreement must remain a blocker.
    old_gate = (axis_ok and abs(column.xyz[2] - column.height/2 - table) <= .012
                and .075 <= abs(column.xyz[0]) <= .37 and -.30 <= column.xyz[1] <= .27)
    row = dict(index=index, pixels=len(points), clipped=bool(clipped),
               span_mm=float(1000*np.ptp(heights)), near_foot_pixels=len(low),
               foot=False, side=False, top=bool(top), upright=bool(axis_ok),
               original_pose_limits=bool(old_gate), support_pixels=0,
               top_observed_mm=float(1000*heights.max()), profile=False,
               quantile_base_mm=float(1000*(column.xyz[2] - column.height/2 - table)))
    surface = _Surface(row, points[:0])
    # Fixed lower bands, referenced to the observed work surface. Both must
    # exist independently of the estimated height or top edge of the image.
    bands = [points[(heights >= lo) & (heights < hi)]
             for lo, hi in ((.015, .040), (.040, .060), (.060, .085))]
    arcs = tuple(map(_arc, bands))
    row["radii_mm"] = [None if a is None else 1000*a[1] for a in arcs]
    if arcs[0] is None or arcs[2] is None or not axis_ok:
        return surface
    a, ra, za = arcs[0]
    b, rb, zb = arcs[2]
    tilt = math.tan(math.radians(9))
    if zb-za < .025 or np.linalg.norm(a-b) > tilt*(zb-za):
        return surface
    surface.center, surface.radius = (a+b)/2, (ra+rb)/2
    surface.side = np.vstack((bands[0], bands[2]))
    radial = np.linalg.norm(support - a, axis=1)
    local = int(np.sum((radial > ra) & (radial < ra+.025)))
    edge = np.linalg.norm(low[:, :2] - a, axis=1)
    foot = local >= 12 and np.sum(np.abs(edge - ra) <= .008) >= 3
    row.update(side=bool(abs(ra-rb) <= .004), foot=bool(foot), support_pixels=local)
    # Secondary profile diagnostic only. A tapered neck need not be a cylinder.
    # Compare like levels across cameras and retain the independent cylinder flag.
    if arcs[1] is not None and all(
            abs(u[1]-v[1]) <= .004 and np.linalg.norm(u[0]-v[0]) <= tilt*(v[2]-u[2])
            for u, v in zip(arcs, arcs[1:])):
        surface.profile = tuple((a[0], a[1], p) for a, p in zip(arcs, bands))
        row["profile"] = True
    return surface
