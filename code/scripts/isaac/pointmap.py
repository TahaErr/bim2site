"""The point map and the obstacle sectors (M4 Task 11): ports of lidar.js PointMap and sensors.js sectorDistances, and
the page's nearest-obstacle read-out.

PointMap keeps one point per voxel (5 cm by default): a point in a known voxel replaces that voxel's point and id and
makes it the newest; a point in a new voxel takes a fresh slot while the map holds fewer than capacity voxels, and
otherwise evicts the least recently updated voxel. lidar.js keeps the voxels in an open-addressing hash table, which
only shapes its memory: size and to_arrays (oldest first) depend on the sequence of add calls alone, so the port keeps
an ordered dictionary. The page's worker uses a capacity of 800000.

Interface:
    PointMap(voxel=0.05, capacity=800000): add(points, ids, count) -> int (the points taken), size, to_arrays() ->
        {points (n, 3) float32, ids (n,) int32}, oldest first, and clear().
    sector_distances(points, count, pose, n=8, z_band=None) -> list[float]: per sector of the body frame the nearest
        return's distance from the vehicle's centre (inf when none); sector k holds atan2 / (2 pi / n) in
        [k - 0.5, k + 0.5), a half going to the higher sector by Math.round's rule; a point whose plan offset is not
        a number counts in no sector, as on the page (a point whose z is not a number passes the band test).
    nearest_obstacle(points, count, pose, floor_top, body_radius) -> (distance, sector): the page's read-out over the
        band floor_top + 0.05 to floor_top + 1.6, max(0, the smallest distance - body_radius) and its sector, a tie
        to the lower sector; (inf, -1) when every sector is empty.
    SECTOR_NAMES_TR: sensors.js SECTORS_TR.
pose is {x, y, yaw (radians)}; voxel and capacity are read as lidar.js num reads them (any finite real number, numpy
scalars included; anything else gives the default). It imports numpy and jsnum and reads and writes no file.
"""
from __future__ import annotations

import math
import numbers
from collections import OrderedDict

import numpy as np

import jsnum

VOXEL_LIMIT = 1073741823
SECTOR_NAMES_TR = ("önde", "sol önde", "solda", "sol arkada", "arkada", "sağ arkada", "sağda", "sağ önde")


def _to_int32(v) -> int:
    """JavaScript's v | 0 for a number."""
    v = float(v)
    if not math.isfinite(v):
        return 0
    i = int(math.trunc(v)) & 0xFFFFFFFF
    return i - (1 << 32) if i >= 1 << 31 else i


def _finite_real(x) -> bool:
    """x is a real number (bool and numpy scalars included, as Number() takes them) and finite."""
    return isinstance(x, numbers.Real) and math.isfinite(float(x))


class PointMap:
    """lidar.js PointMap (module docstring)."""

    def __init__(self, voxel=0.05, capacity=800000):
        v = float(voxel) if _finite_real(voxel) else 0.05
        self.voxel = v if v > 0 else 0.05
        cap = math.floor(float(capacity)) if _finite_real(capacity) else 800000
        self.capacity = int(min(max(cap, 1), 1 << 30))
        self._inv = 1 / self.voxel
        self._map: OrderedDict = OrderedDict()

    @property
    def size(self) -> int:
        """The voxels held."""
        return len(self._map)

    def add(self, points, ids=None, count=None) -> int:
        """Adds count points (3 numbers each) with their ids (None: -1); returns the points taken."""
        flat = np.asarray(points, dtype=np.float64).reshape(-1)
        avail = len(flat) // 3
        n = avail if count is None else min(avail, max(0, math.floor(float(count))))
        inv = self._inv
        taken = 0
        for i in range(n):
            x, y, z = float(flat[3 * i]), float(flat[3 * i + 1]), float(flat[3 * i + 2])
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                continue
            fx, fy, fz = math.floor(x * inv), math.floor(y * inv), math.floor(z * inv)
            if max(abs(fx), abs(fy), abs(fz)) > VOXEL_LIMIT:
                continue
            key = (fx, fy, fz)
            ident = _to_int32(ids[i]) if ids is not None and i < len(ids) else -1
            taken += 1
            point = np.array([x, y, z], np.float32)
            if key in self._map:
                self._map[key] = (point, ident)
                self._map.move_to_end(key)
                continue
            if len(self._map) >= self.capacity:
                self._map.popitem(last=False)
            self._map[key] = (point, ident)
        return taken

    def to_arrays(self) -> dict:
        """{points (n, 3) float32, ids (n,) int32}, oldest first."""
        if not self._map:
            return {"points": np.zeros((0, 3), np.float32), "ids": np.zeros(0, np.int32)}
        pts = np.array([p for p, _ in self._map.values()], np.float32).reshape(-1, 3)
        return {"points": pts, "ids": np.array([i for _, i in self._map.values()], np.int32)}

    def clear(self) -> None:
        """Empties the map (voxel and capacity stay)."""
        self._map.clear()


def sector_distances(points, count, pose: dict, n=8, z_band=None) -> list[float]:
    """sensors.js sectorDistances (module docstring)."""
    flat = np.asarray(points, dtype=np.float64).reshape(-1)
    out = [math.inf] * n
    yaw = float(pose["yaw"])
    c, s = jsnum.js_cos(-yaw), jsnum.js_sin(-yaw)
    w = (2 * math.pi) / n
    px, py = float(pose["x"]), float(pose["y"])
    for i in range(int(count)):
        z = float(flat[3 * i + 2])
        if z_band is not None and (z < z_band[0] or z > z_band[1]):
            continue
        dx, dy = float(flat[3 * i]) - px, float(flat[3 * i + 1]) - py
        bx, by = dx * c - dy * s, dx * s + dy * c
        q = jsnum.js_round(jsnum.js_atan2(by, bx) / w)
        if math.isnan(q):
            continue                                     # the page's out[NaN] is never read
        k = int(((q % n) + n) % n)
        d = jsnum.js_hypot(bx, by)
        if d < out[k]:
            out[k] = d
    return out


def nearest_obstacle(points, count, pose: dict, floor_top: float, body_radius: float) -> tuple[float, int]:
    """The page's nearest-obstacle read-out of the 2D LiDAR (module docstring)."""
    near = sector_distances(points, count, pose, 8, [floor_top + 0.05, floor_top + 1.6])
    dd, kk = math.inf, -1
    for k, d in enumerate(near):
        if d < dd:
            dd, kk = d, k
    if kk < 0:
        return math.inf, -1
    return max(0.0, dd - body_radius), kk
