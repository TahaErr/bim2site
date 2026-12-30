"""The 2.5-D copy's ray caster: one ray per pixel centre against a frame's labelled triangles (plan Task 3, spec 5.2).

cast(tris, R, C) casts the ray through the centre (i + 0.5, j + 0.5) of every pixel of the browser's camera
(camera.INTRINSICS: 1920 x 1080, fx = fy = 976.9, principal point (960, 540)): with R = croprule.cam_matrix(yaw,
pitch, roll), world to camera with rows right, down and forward, and C the camera centre, the ray is C + t d with
d = R^T ((i + 0.5 - cx) / fx, (j + 0.5 - cy) / fy, 1), so t is the hit's camera z, the depth along the optical axis.
A hit counts from the near plane camera.NEAR (0.05 m) to camera.FAR (4000 m), as the browser's clipping planes do;
both faces of a triangle count (Moller and Trumbore's test, edges included, in double precision about the camera).

The depth is always the nearest hit. The label (class, instance and normal) follows one of RULES, chosen by rule:
- "m4" (DEFAULT_RULE since the user's decision of 12 Dec 2026): the M4 tie rule as
  scripts/isaac/tie_rule.py applies it (tie_rule.TIE_TOL_M). The flat pass sees the true faces
  (the nearest hit). The tie pass sees every face moved away from the camera by its tier (Tris.tier_mm: slab 0,
  column and wall 0.2, stair and other 0.4, panel 0.5, beam 0.6, every other face 0), as Isaac's inset stage moves
  it, which adds tier_m / |n . d| to its depth (n the face's unit normal, d the pixel's ray with camera z 1). The tie
  pass's nearest face labels the pixel where its depth lies within TIE_M (1 cm) of the flat pass's, and the flat
  pass's face labels it elsewhere (near grazing); an exact tie goes to the lower index in both. The inset's
  shrinking of a face's outline (at most 0.6 mm) is not modelled.
- "window" (the rule as spec 5.2 restates it, kept for the record): among the hits within TIE_M of the nearest, the
  face with the smallest tie tier wins; within one tier the nearer hit, and on an exact tie the lower triangle index.
  The pixel keeps the nearest hit of each tier while it tests the triangles, which settles the rule whatever their
  order.

Triangles are binned into square screen tiles of `tile` pixels by the bounding box of their projected corners (half a
pixel wider on each side); a triangle that crosses the near plane goes to every tile (tested by every pixel), and one
wholly behind the near plane or beyond the far plane to none. The tiles run in parallel (numba prange) in a fixed
shuffled order that spreads the heavy tiles over the threads; the result does not depend on it or on the tile size.

Interface: cast(tris, R, C, w=1920, h=1080, *, fx, fy, cx=None, cy=None, tile=TILE, rule=DEFAULT_RULE) -> {"depth":
float32 (h, w) m,
inf where nothing is hit; "cls": uint8 (h, w), 255 where nothing is hit; "inst": uint16 (h, w), 0 there; "normal":
float32 (h, w, 3), the labelled face's unit normal in scene axes turned towards the camera, 0 where nothing is hit}.
cx and cy default to w / 2 and h / 2. tris needs v, cls, inst and tier_mm (scene25d.Tris). numba compiles the kernel
on its first call in each process and caches nothing on disk.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from numba import njit, prange

_SAMEDATA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SAMEDATA not in sys.path:
    sys.path.append(_SAMEDATA)

import plan  # noqa: E402,F401  (it puts scripts/isaac on sys.path)
import camera  # noqa: E402

W, H = camera.INTRINSICS["width"], camera.INTRINSICS["height"]
FX, FY = camera.INTRINSICS["fx"], camera.INTRINSICS["fy"]
NEAR, FAR = camera.NEAR, camera.FAR
TIE_M = 0.01                                   # tie_rule.TIE_TOL_M: 1 cm
RULES = ("window", "m4")                       # the label rules of the module docstring
DEFAULT_RULE = "m4"                            # the user's choice (12 Dec 2026)
TILE = 16                                      # pixels per tile side
BOX_MARGIN_PX = 0.5                            # a triangle's screen box grows by this on each side
_ORDER_SEED = 20261212                         # the fixed shuffle of the tiles


@njit(inline="always")
def _hit(p0, e1, e2, k, dx, dy, dz):
    """The t of the ray 0 + t d against triangle k (corners p0[k], p0[k] + e1[k], p0[k] + e2[k] about the camera),
    both faces and the edges included; inf for a miss."""
    e2x, e2y, e2z = e2[k, 0], e2[k, 1], e2[k, 2]
    px = dy * e2z - dz * e2y
    py = dz * e2x - dx * e2z
    pz = dx * e2y - dy * e2x
    e1x, e1y, e1z = e1[k, 0], e1[k, 1], e1[k, 2]
    det = e1x * px + e1y * py + e1z * pz
    if det == 0.0:
        return np.inf
    inv = 1.0 / det
    sx, sy, sz = -p0[k, 0], -p0[k, 1], -p0[k, 2]
    u = (sx * px + sy * py + sz * pz) * inv
    if not (u >= 0.0 and u <= 1.0):
        return np.inf
    qx = sy * e1z - sz * e1y
    qy = sz * e1x - sx * e1z
    qz = sx * e1y - sy * e1x
    v = (dx * qx + dy * qy + dz * qz) * inv
    if not (v >= 0.0 and u + v <= 1.0):
        return np.inf
    return (e2x * qx + e2y * qy + e2z * qz) * inv


@njit
def _bin(ids, tx0, tx1, ty0, ty1, n_tx, n_tiles):
    """CSR tile lists (offsets (n_tiles + 1,), items) of the triangles ids over their tile ranges, in id order."""
    counts = np.zeros(n_tiles + 1, np.int64)
    for q in range(len(ids)):
        for ty in range(ty0[q], ty1[q] + 1):
            for tx in range(tx0[q], tx1[q] + 1):
                counts[ty * n_tx + tx + 1] += 1
    offsets = np.cumsum(counts)
    fill = offsets[:-1].copy()
    items = np.empty(offsets[-1], np.int64)
    for q in range(len(ids)):
        for ty in range(ty0[q], ty1[q] + 1):
            for tx in range(tx0[q], tx1[q] + 1):
                t = ty * n_tx + tx
                items[fill[t]] = ids[q]
                fill[t] += 1
    return offsets, items


@njit(parallel=True)
def _kernel(p0, e1, e2, rank, n_rank, box, offsets, items, every, order, Rt, fx, fy, cx, cy, w, h, tile, n_tx,
            near, far, tie, depth, label):
    for k in prange(len(order)):
        tid = order[k]
        tx, ty = tid % n_tx, tid // n_tx
        best_t = np.empty(n_rank)
        best_i = np.empty(n_rank, np.int64)
        lo, hi = offsets[tid], offsets[tid + 1]
        for j in range(ty * tile, min(h, ty * tile + tile)):
            pv = j + 0.5
            b = (pv - cy) / fy
            for i in range(tx * tile, min(w, tx * tile + tile)):
                pu = i + 0.5
                a = (pu - cx) / fx
                dx = Rt[0, 0] * a + Rt[0, 1] * b + Rt[0, 2]
                dy = Rt[1, 0] * a + Rt[1, 1] * b + Rt[1, 2]
                dz = Rt[2, 0] * a + Rt[2, 1] * b + Rt[2, 2]
                for r in range(n_rank):
                    best_t[r] = np.inf
                    best_i[r] = -1
                for q in range(lo, hi + len(every)):
                    if q < hi:
                        n = items[q]
                        if pu < box[n, 0] or pu > box[n, 2] or pv < box[n, 1] or pv > box[n, 3]:
                            continue
                    else:
                        n = every[q - hi]
                    t = _hit(p0, e1, e2, n, dx, dy, dz)
                    if t >= near and t <= far:
                        r = rank[n]
                        if t < best_t[r] or (t == best_t[r] and n < best_i[r]):
                            best_t[r] = t
                            best_i[r] = n
                tmin = np.inf
                for r in range(n_rank):
                    if best_t[r] < tmin:
                        tmin = best_t[r]
                depth[j, i] = tmin
                label[j, i] = -1
                if tmin < np.inf:
                    for r in range(n_rank):
                        if best_t[r] <= tmin + tie:
                            label[j, i] = best_i[r]
                            break


@njit(parallel=True)
def _kernel_m4(p0, e1, e2, unit, tier_m, box, offsets, items, every, order, Rt, fx, fy, cx, cy, w, h, tile, n_tx,
               near, far, tie, depth, label):
    for k in prange(len(order)):
        tid = order[k]
        tx, ty = tid % n_tx, tid // n_tx
        lo, hi = offsets[tid], offsets[tid + 1]
        for j in range(ty * tile, min(h, ty * tile + tile)):
            pv = j + 0.5
            b = (pv - cy) / fy
            for i in range(tx * tile, min(w, tx * tile + tile)):
                pu = i + 0.5
                a = (pu - cx) / fx
                dx = Rt[0, 0] * a + Rt[0, 1] * b + Rt[0, 2]
                dy = Rt[1, 0] * a + Rt[1, 1] * b + Rt[1, 2]
                dz = Rt[2, 0] * a + Rt[2, 1] * b + Rt[2, 2]
                flat_t = np.inf
                flat_i = -1
                tie_t = np.inf
                tie_i = -1
                for q in range(lo, hi + len(every)):
                    if q < hi:
                        n = items[q]
                        if pu < box[n, 0] or pu > box[n, 2] or pv < box[n, 1] or pv > box[n, 3]:
                            continue
                    else:
                        n = every[q - hi]
                    t = _hit(p0, e1, e2, n, dx, dy, dz)
                    if t >= near and t <= far:
                        if t < flat_t or (t == flat_t and n < flat_i):
                            flat_t = t
                            flat_i = n
                        s = t
                        if tier_m[n] > 0.0:
                            nd = abs(unit[n, 0] * dx + unit[n, 1] * dy + unit[n, 2] * dz)
                            s = t + tier_m[n] / nd if nd > 0.0 else np.inf
                        if s < tie_t or (s == tie_t and n < tie_i):
                            tie_t = s
                            tie_i = n
                depth[j, i] = flat_t
                label[j, i] = -1
                if flat_i >= 0:
                    if tie_i >= 0 and tie_t - flat_t <= tie:
                        label[j, i] = tie_i
                    else:
                        label[j, i] = flat_i


def cast(tris, R, C, w: int = W, h: int = H, *, fx: float = FX, fy: float = FY, cx: float | None = None,
         cy: float | None = None, tile: int = TILE, rule: str = DEFAULT_RULE) -> dict:
    """The depth, class, instance and normal images of tris seen from the camera (R, C) under the label rule rule
    (module docstring). ValueError for a rule not in RULES, an instance value outside 0 to 65535 or a camera matrix
    that is not 3 x 3."""
    if rule not in RULES:
        raise ValueError(f"unknown label rule {rule!r}; the rules are {', '.join(RULES)}")
    R = np.asarray(R, np.float64)
    C = np.asarray(C, np.float64).reshape(3)
    if R.shape != (3, 3):
        raise ValueError(f"R must be 3 x 3, not {R.shape}")
    cx = w / 2 if cx is None else float(cx)
    cy = h / 2 if cy is None else float(cy)
    v = np.asarray(tris.v, np.float64)
    inst_of = np.asarray(tris.inst)
    if len(inst_of) and (inst_of.min() < 0 or inst_of.max() > 65535):
        raise ValueError("an instance value lies outside inst.png's 0 to 65535")
    p = v - C                                  # corners about the camera, scene axes
    p0 = np.ascontiguousarray(p[:, 0])
    e1 = np.ascontiguousarray(p[:, 1] - p[:, 0])
    e2 = np.ascontiguousarray(p[:, 2] - p[:, 0])
    cam = p @ R.T
    z = cam[..., 2]
    zmin, zmax = z.min(axis=1), z.max(axis=1)
    alive = (zmax >= NEAR) & (zmin <= FAR)
    every = np.flatnonzero(alive & (zmin < NEAR)).astype(np.int64)
    front = np.flatnonzero(alive & (zmin >= NEAR))
    box = np.zeros((len(v), 4))
    zf = z[front]
    uf = fx * cam[front, :, 0] / zf + cx
    vf = fy * cam[front, :, 1] / zf + cy
    box[front] = np.column_stack((uf.min(1) - BOX_MARGIN_PX, vf.min(1) - BOX_MARGIN_PX,
                                  uf.max(1) + BOX_MARGIN_PX, vf.max(1) + BOX_MARGIN_PX))
    n_tx, n_ty = -(-w // tile), -(-h // tile)
    fb = box[front]
    on = (fb[:, 2] >= 0) & (fb[:, 0] <= w) & (fb[:, 3] >= 0) & (fb[:, 1] <= h)
    fb, ids = fb[on], front[on].astype(np.int64)
    tx0, tx1 = (np.clip(np.floor(fb[:, c] / tile), 0, n_tx - 1).astype(np.int64) for c in (0, 2))
    ty0, ty1 = (np.clip(np.floor(fb[:, c] / tile), 0, n_ty - 1).astype(np.int64) for c in (1, 3))
    offsets, items = _bin(ids, tx0, tx1, ty0, ty1, n_tx, n_tx * n_ty)
    order = np.random.default_rng(_ORDER_SEED).permutation(n_tx * n_ty).astype(np.int64)
    face = np.cross(e1, e2)
    length = np.linalg.norm(face, axis=1)
    face = np.where(length[:, None] > 0, face / np.where(length > 0, length, 1.0)[:, None], 0.0)
    depth = np.empty((h, w))
    label = np.empty((h, w), np.int64)
    if rule == "window":
        tiers = np.unique(np.asarray(tris.tier_mm, np.float32))
        rank = np.searchsorted(tiers, np.asarray(tris.tier_mm, np.float32)).astype(np.int64)
        _kernel(p0, e1, e2, rank, max(len(tiers), 1), box, offsets, items, every, order, np.ascontiguousarray(R.T),
                float(fx), float(fy), cx, cy, int(w), int(h), int(tile), int(n_tx), NEAR, FAR, TIE_M, depth, label)
    else:
        tier_m = np.ascontiguousarray(np.asarray(tris.tier_mm, np.float64) * 1e-3)
        _kernel_m4(p0, e1, e2, np.ascontiguousarray(face), tier_m, box, offsets, items, every, order,
                   np.ascontiguousarray(R.T), float(fx), float(fy), cx, cy, int(w), int(h), int(tile), int(n_tx),
                   NEAR, FAR, TIE_M, depth, label)
    hit = label >= 0
    picked = label[hit]
    cls = np.full((h, w), 255, np.uint8)
    cls[hit] = np.asarray(tris.cls, np.uint8)[picked]
    inst = np.zeros((h, w), np.uint16)
    inst[hit] = inst_of[picked].astype(np.uint16)
    jj, ii = np.nonzero(hit)
    rays = np.column_stack(((ii + 0.5 - cx) / fx, (jj + 0.5 - cy) / fy, np.ones(len(ii)))) @ R
    n = face[picked]
    n = np.where((np.einsum("ij,ij->i", n, rays) > 0)[:, None], -n, n)
    normal = np.zeros((h, w, 3), np.float32)
    normal[hit] = n
    return {"depth": depth.astype(np.float32), "cls": cls, "inst": inst, "normal": normal}
