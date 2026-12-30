"""Plan Task 3: the ray-triangle kernel of the 2.5-D copy (scripts/samedata/sim25d/kernel25d.py).

One ray per pixel centre (i + 0.5, j + 0.5) with croprule's camera (rows right, down, forward); depth is the camera z
of the nearest hit. Labels follow rule "m4" (the default since the user's decision of 12 Dec 2026: the M4
tie rule of scripts/isaac/tie_rule.py) or rule "window" (spec 5.2's restatement: within 1 cm of the nearest hit the
face of the smaller tie tier takes the label); the window tests name their rule.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

_SAMEDATA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_SAMEDATA, os.path.join(_SAMEDATA, "sim25d")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import kernel25d as K  # noqa: E402
import scene25d as S  # noqa: E402
import croprule  # noqa: E402  (frozen CMP 728 code on sys.path through Isaac's paths)

SMALL = {"w": 160, "h": 120, "fx": 100.0, "fy": 100.0}          # a wide test camera, principal point (80, 60)
R0 = croprule.cam_matrix(0.0, 0.0, 0.0)                         # looks along +x: right -y, down -z
C0 = np.zeros(3)


def tris(*faces):
    """Tris of faces (corners (3, 3), class, inst value, tier mm)."""
    return S.Tris(v=np.array([f[0] for f in faces], float), cls=[f[1] for f in faces], inst=[f[2] for f in faces],
                  tier_mm=[f[3] for f in faces])


def wall(x, cls, inst, tier, size=50.0):
    """A big triangle in the plane x (perpendicular to R0's optical axis) covering the whole small view."""
    return (np.array([(x, size, -size), (x, -3 * size, -size), (x, size, 3 * size)]), cls, inst, tier)


def pixel_centres(w, h):
    j, i = np.mgrid[0:h, 0:w]
    return i + 0.5, j + 0.5


def test_single_triangle_depth_and_labels():
    corners = np.array([(5.0, 1.0, 0.5), (5.0, -1.5, 0.2), (5.0, 0.3, -1.2)])
    out = K.cast(tris((corners, 7, 42, 0.0)), R0, C0, **SMALL)
    assert out["depth"].dtype == np.float32 and out["cls"].dtype == np.uint8 and out["inst"].dtype == np.uint16
    assert out["normal"].dtype == np.float32 and out["normal"].shape == (120, 160, 3)
    cam = (corners - C0) @ R0.T
    uv = np.column_stack((100 * cam[:, 0] / cam[:, 2] + 80, 100 * cam[:, 1] / cam[:, 2] + 60))
    u, v = pixel_centres(160, 120)
    edge = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        (ua, va), (ub, vb) = uv[a], uv[b]
        edge.append((ub - ua) * (v - va) - (vb - va) * (u - ua))
    edge = np.array(edge)
    sign = np.sign(edge.sum(axis=0).mean())
    inside = np.all(sign * edge > 1e-6, axis=0)
    outside = np.any(sign * edge < -1e-6, axis=0)
    assert inside.sum() > 500 and outside.sum() > 10000
    assert np.all(out["cls"][inside] == 7) and np.all(out["inst"][inside] == 42)
    assert np.all(out["depth"][inside] == np.float32(5.0))
    assert np.allclose(out["normal"][inside], (-1.0, 0.0, 0.0))              # facing the camera
    assert np.all(out["cls"][outside] == 255) and np.all(out["inst"][outside] == 0)
    assert np.all(np.isinf(out["depth"][outside])) and np.all(out["normal"][outside] == 0)


def test_nearer_hit_wins():
    near, far = wall(5.0, 1, 10, 0.6), wall(6.0, 2, 20, 0.0)
    for scene in (tris(near, far), tris(far, near)):
        out = K.cast(scene, R0, C0, **SMALL)
        assert np.all(out["cls"] == 1) and np.all(out["inst"] == 10) and np.all(out["depth"] == np.float32(5.0))


def test_tie_within_1_cm_goes_to_the_smaller_tier():
    for gap in (0.0, 0.004, 0.009):
        beam, slab = wall(5.0, 2, 11, 0.6), wall(5.0 + gap, 1, 22, 0.0)
        for scene in (tris(beam, slab), tris(slab, beam)):
            out = K.cast(scene, R0, C0, rule="window", **SMALL)
            assert np.all(out["cls"] == 1) and np.all(out["inst"] == 22), gap
            assert np.all(out["depth"] == np.float32(5.0)), gap               # depth stays the nearest hit
    panel, column = wall(5.0, 6, 31, 0.5), wall(5.003, 3, 32, 0.2)
    out = K.cast(tris(panel, column), R0, C0, rule="window", **SMALL)
    assert np.all(out["cls"] == 3) and np.all(out["depth"] == np.float32(5.0))
    same_a, same_b = wall(5.0, 3, 41, 0.2), wall(5.005, 4, 42, 0.2)          # one tier: the nearer wins
    out = K.cast(tris(same_b, same_a), R0, C0, rule="window", **SMALL)
    assert np.all(out["inst"] == 41)


def test_beyond_1_cm_the_nearer_wins():
    for gap in (0.011, 0.02, 0.5):
        beam, slab = wall(5.0, 2, 11, 0.6), wall(5.0 + gap, 1, 22, 0.0)
        out = K.cast(tris(slab, beam), R0, C0, **SMALL)
        assert np.all(out["cls"] == 2) and np.all(out["inst"] == 11) and np.all(out["depth"] == np.float32(5.0))


def expected_plane_hits(corners, R, C, w, h, fx, fy, margin=1e-3):
    """(depth, inside, outside) of the ray through every pixel centre against the plane of one triangle: the hit's
    camera z (inf behind the camera or the near plane), and whether the hit lies inside the triangle by more than
    margin (m) or outside it by more than margin."""
    u, v = pixel_centres(w, h)
    d = np.stack(((u - w / 2) / fx, (v - h / 2) / fy, np.ones_like(u)), axis=-1) @ R      # world, camera z 1
    n = np.cross(corners[1] - corners[0], corners[2] - corners[0])
    n = n / np.linalg.norm(n)
    nd = d @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(np.abs(nd) > 1e-12, ((corners[0] - C) @ n) / nd, np.inf)
    t = np.where(t >= K.NEAR, t, np.inf)
    p = C + np.where(np.isfinite(t), t, 0)[..., None] * d
    dist = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        e = corners[b] - corners[a]
        inward = np.cross(n, e)
        inward = inward / np.linalg.norm(inward)
        if (corners[3 - a - b] - corners[a]) @ inward < 0:
            inward = -inward
        dist.append((p - corners[a]) @ inward)
    dist = np.array(dist)
    finite = np.isfinite(t)
    return t, finite & np.all(dist > margin, axis=0), ~finite | np.any(dist < -margin, axis=0)


def test_triangle_crossing_the_near_plane_is_hit():
    floor = np.array([(-20.0, -30.0, -1.4), (60.0, -30.0, -1.4), (20.0, 40.0, -1.4)])   # runs under the camera
    behind = (np.array([(-0.06, 5.0, 5.0), (-0.06, -5.0, 5.0), (-0.06, 0.0, -5.0)]), 3, 6, 0.0)   # all behind near
    R = croprule.cam_matrix(0.2, math.radians(12.0), 0.0)
    assert ((floor - C0) @ R.T)[:, 2].min() < K.NEAR < ((floor - C0) @ R.T)[:, 2].max()
    out = K.cast(tris((floor, 1, 5, 0.0), behind), R, C0, **SMALL)
    t, inside, outside = expected_plane_hits(floor, R, C0, 160, 120, 100.0, 100.0)
    assert inside.sum() > 5000 and outside.sum() > 1000
    assert np.all(out["inst"][inside] == 5) and np.all(out["cls"][outside] == 255)
    assert np.allclose(out["depth"][inside], t[inside], rtol=1e-6)
    assert not np.any(out["inst"] == 6)
    side = np.array([(-5.0, -0.5, -2.0), (5.0, -0.5, -2.0), (5.0, -0.5, 2.0)])          # beside the camera
    assert ((side - C0) @ R0.T)[:, 2].min() < K.NEAR
    out = K.cast(tris((side, 4, 7, 0.0)), R0, C0, **SMALL)
    t, inside, outside = expected_plane_hits(side, R0, C0, 160, 120, 100.0, 100.0)
    assert inside.sum() > 2000
    assert np.all(out["inst"][inside] == 7) and np.all(out["inst"][outside] == 0)
    assert np.allclose(out["depth"][inside], t[inside], rtol=1e-6)


def test_pixel_centres_match_croprule():
    yaw, pitch, roll = math.radians(37.0), math.radians(12.0), math.radians(-4.0)
    R = croprule.cam_matrix(yaw, pitch, roll)
    C = np.array([3.0, -2.0, 1.5])
    z = 10.0
    cam = np.array([((1000.25 - 960) / 976.9 * z, (100 - 540) / 976.9 * z, z),
                    ((1000.25 - 960) / 976.9 * z, (900 - 540) / 976.9 * z, z),
                    ((1500.0 - 960) / 976.9 * z, (300.75 - 540) / 976.9 * z, z)])
    world = C + cam @ R                                       # R is world to camera; its rows are the camera axes
    out = K.cast(tris((world, 3, 9, 0.0)), R, C)
    assert out["depth"].shape == (1080, 1920)
    assert np.all(out["inst"][400:600, 1000] == 9) and np.all(out["inst"][400:600, 999] == 0)  # edge at u = 1000.25
    uv = croprule.Camera().project(cam)
    assert np.allclose(uv, [(1000.25, 100.0), (1000.25, 900.0), (1500.0, 300.75)])
    rows = np.nonzero(out["inst"][:, 1001] == 9)[0]
    assert rows.min() >= 100 and rows.max() < 900
    n = np.cross(world[1] - world[0], world[2] - world[0])
    hit = np.argwhere(out["inst"] == 9)
    sample = hit[np.random.default_rng(3).choice(len(hit), 200, replace=False)]
    for j, i in sample:
        a = np.array([(i + 0.5 - 960) / 976.9, (j + 0.5 - 540) / 976.9, 1.0])
        d = a @ R
        t = n @ (world[0] - C) / (n @ d)
        assert math.isclose(out["depth"][j, i], t, rel_tol=1e-6)
        p = C + t * d                                          # the hit of the ray through the pixel centre
        assert np.allclose(croprule.Camera().project((R @ (p - C))[None]), [(i + 0.5, j + 0.5)], atol=1e-6)
    tilted = (np.array([(13.0, -30.0, -5.0), (12.0, 30.0, -5.0), (16.0, 0.0, 25.0)]), 1, 2, 0.0)
    out = K.cast(tris(tilted), R, C)
    n = np.cross(tilted[0][1] - tilted[0][0], tilted[0][2] - tilted[0][0])
    hit = np.argwhere(out["inst"] == 2)
    assert len(hit) > 100000
    for j, i in hit[np.random.default_rng(4).choice(len(hit), 300, replace=False)]:
        d = np.array([(i + 0.5 - 960) / 976.9, (j + 0.5 - 540) / 976.9, 1.0]) @ R
        assert math.isclose(out["depth"][j, i], n @ (tilted[0][0] - C) / (n @ d), rel_tol=1e-6)


def brute(t: S.Tris, R, C, w, h, fx, fy):
    """The window rule over every triangle, without tiles: (depth, triangle index or -1) per pixel."""
    u, v = pixel_centres(w, h)
    dirs = np.stack(((u - w / 2) / fx, (v - h / 2) / fy, np.ones_like(u)), axis=-1) @ R
    p0 = t.v[:, 0] - C
    e1, e2 = t.v[:, 1] - t.v[:, 0], t.v[:, 2] - t.v[:, 0]
    tiers = np.unique(t.tier_mm)
    depth = np.full((h, w), np.inf)
    label = np.full((h, w), -1)
    for j in range(h):
        for i in range(w):
            d = dirs[j, i]
            pv = np.cross(d, e2)
            det = np.einsum("ij,ij->i", e1, pv)
            ok = np.abs(det) > 1e-300
            inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
            s = -p0
            a = np.einsum("ij,ij->i", s, pv) * inv
            q = np.cross(s, e1)
            b = (q @ d) * inv
            tt = np.einsum("ij,ij->i", e2, q) * inv
            hit = ok & (a >= 0) & (b >= 0) & (a + b <= 1) & (tt >= K.NEAR) & (tt <= K.FAR)
            if not hit.any():
                continue
            tmin = tt[hit].min()
            depth[j, i] = tmin
            for tier in tiers:
                cand = hit & (t.tier_mm == tier) & (tt <= tmin + K.TIE_M)
                if cand.any():
                    k = np.flatnonzero(cand)
                    label[j, i] = k[np.lexsort((k, tt[k]))[0]]
                    break
    return depth, label


def brute_m4(t: S.Tris, R, C, w, h, fx, fy):
    """The M4 tie rule as scripts/isaac/tie_rule.py applies it, over every triangle without tiles: (depth, triangle
    index or -1) per pixel. The flat pass sees the true faces (nearest t); the tie pass sees each face moved away from
    the camera by its tier, which adds tier_m / |n . d| to its t (n the unit normal, d the ray with camera z 1); the
    tie pass's face labels the pixel where its distance lies within TIE_M of the flat pass's, the flat face elsewhere;
    an exact tie goes to the lower index in both passes."""
    u, v = pixel_centres(w, h)
    dirs = np.stack(((u - w / 2) / fx, (v - h / 2) / fy, np.ones_like(u)), axis=-1) @ R
    p0 = t.v[:, 0] - C
    e1, e2 = t.v[:, 1] - t.v[:, 0], t.v[:, 2] - t.v[:, 0]
    unit = np.cross(e1, e2)
    unit = unit / np.linalg.norm(unit, axis=1)[:, None]
    tier_m = np.asarray(t.tier_mm, float) * 1e-3
    depth = np.full((h, w), np.inf)
    label = np.full((h, w), -1)
    for j in range(h):
        for i in range(w):
            d = dirs[j, i]
            pv = np.cross(d, e2)
            det = np.einsum("ij,ij->i", e1, pv)
            ok = np.abs(det) > 1e-300
            inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
            s = -p0
            a = np.einsum("ij,ij->i", s, pv) * inv
            q = np.cross(s, e1)
            b = (q @ d) * inv
            tt = np.einsum("ij,ij->i", e2, q) * inv
            hit = ok & (a >= 0) & (b >= 0) & (a + b <= 1) & (tt >= K.NEAR) & (tt <= K.FAR)
            if not hit.any():
                continue
            k = np.flatnonzero(hit)
            flat = k[np.lexsort((k, tt[k]))[0]]
            moved = tt[k] + tier_m[k] / np.abs(unit[k] @ d)
            tie = k[np.lexsort((k, moved))[0]]
            depth[j, i] = tt[flat]
            label[j, i] = tie if moved.min() - tt[flat] <= K.TIE_M else flat
    return depth, label


def tilted_pair(sin_a, first, second):
    """Two coplanar faces (class, inst, tier) on the plane through (5, 0, 0) whose unit normal (sin_a, cos_a, 0)
    meets R0's optical axis at |n . d| = sin_a."""
    cos_a = math.sqrt(1 - sin_a * sin_a)
    along, up = np.array([cos_a, -sin_a, 0.0]), np.array([0.0, 0.0, 1.0])
    o = np.array([5.0, 0.0, 0.0])
    corners = np.array([o - 4 * along - 2 * up, o + 4 * along - 2 * up, o + 2 * up])
    return (corners, *first), (corners.copy(), *second)


NARROW = {"w": 8, "h": 8, "fx": 2000.0, "fy": 2000.0}               # |n . d| varies by at most 0.002 over the view


def test_m4_rule_moves_each_face_by_its_tier():
    for gap, cls, inst in ((0.0, 1, 22), (0.0001, 1, 22), (0.004, 2, 11), (0.009, 2, 11)):
        beam, slab = wall(5.0, 2, 11, 0.6), wall(5.0 + gap, 1, 22, 0.0)
        for scene in (tris(beam, slab), tris(slab, beam)):
            out = K.cast(scene, R0, C0, rule="m4", **SMALL)
            assert np.all(out["cls"] == cls) and np.all(out["inst"] == inst), gap
            assert np.all(out["depth"] == np.float32(5.0)), gap
    for gap, inst in ((0.003, 31), (0.0002, 32)):                    # panel 0.5 mm against column 0.2 mm
        panel, column = wall(5.0, 6, 31, 0.5), wall(5.0 + gap, 3, 32, 0.2)
        out = K.cast(tris(panel, column), R0, C0, rule="m4", **SMALL)
        assert np.all(out["inst"] == inst) and np.all(out["depth"] == np.float32(5.0)), gap
    same_a, same_b = wall(5.0, 3, 41, 0.2), wall(5.005, 4, 42, 0.2)  # one tier: the nearer wins
    assert np.all(K.cast(tris(same_b, same_a), R0, C0, rule="m4", **SMALL)["inst"] == 41)
    beam, slab = wall(5.0, 2, 11, 0.6), wall(5.011, 1, 22, 0.0)      # beyond 1 cm the nearer wins
    assert np.all(K.cast(tris(slab, beam), R0, C0, rule="m4", **SMALL)["inst"] == 11)


def test_m4_rule_keeps_the_flat_label_near_grazing():
    beam, column = (2, 11, 0.6), (3, 32, 0.2)
    for sin_a, m4_inst in ((0.04, 32), (0.015, 11)):     # column moved 5 mm (tie pass), 13.3 mm (flat pass, index)
        out = K.cast(tris(*tilted_pair(sin_a, beam, column)), R0, C0, rule="m4", **NARROW)
        assert np.all(out["inst"] == m4_inst), sin_a
        window = K.cast(tris(*tilted_pair(sin_a, beam, column)), R0, C0, rule="window", **NARROW)
        assert np.all(window["inst"] == 32), sin_a                    # the window rule gives the smaller tier
        assert np.array_equal(out["depth"], window["depth"])


def test_m4_rule_without_tiers_is_the_window_rule():
    rng = np.random.default_rng(5)
    corners = rng.uniform(-4, 4, (120, 1, 3)) + np.array([7.0, 0.0, 0.0]) + rng.normal(0, 1.5, (120, 3, 3))
    t = S.Tris(v=corners, cls=rng.integers(0, 13, 120), inst=np.arange(1, 121), tier_mm=np.zeros(120))
    R = croprule.cam_matrix(-0.2, 0.05, 0.02)
    a = K.cast(t, R, C0, tile=16, w=96, h=64, fx=40.0, fy=40.0, rule="window")
    b = K.cast(t, R, C0, tile=16, w=96, h=64, fx=40.0, fy=40.0, rule="m4")
    assert all(np.array_equal(a[k], b[k]) for k in ("depth", "cls", "inst", "normal"))


def test_unknown_rule_is_refused():
    with pytest.raises(ValueError, match="rule"):
        K.cast(tris(wall(5.0, 1, 1, 0.0)), R0, C0, rule="nearest", **SMALL)
    assert K.DEFAULT_RULE == "m4" and K.RULES == ("window", "m4")           # the user's choice of 12 Dec 2026


def test_m4_tiles_match_brute_force():
    rng = np.random.default_rng(23)
    centre = rng.uniform(-6, 6, (240, 1, 3)) + np.array([6.0, 0.0, 0.0])
    corners = centre + rng.normal(0, 1.5, (240, 3, 3))
    corners[:20] = rng.uniform(-8, 8, (20, 3, 3))
    pairs = corners[20:80].copy()                       # coplanar twins shifted by under a millimetre
    corners[80:140] = pairs + rng.uniform(0, 0.0008, (60, 1, 1)) * np.cross(
        pairs[:, 1] - pairs[:, 0], pairs[:, 2] - pairs[:, 0])[:, None, :] / np.linalg.norm(
        np.cross(pairs[:, 1] - pairs[:, 0], pairs[:, 2] - pairs[:, 0]), axis=1)[:, None, None]
    t = S.Tris(v=corners, cls=rng.integers(0, 13, 240), inst=np.arange(1, 241),
               tier_mm=rng.choice([0.0, 0.2, 0.4, 0.5, 0.6], 240))
    R = croprule.cam_matrix(0.3, 0.1, -0.05)
    C = np.array([0.2, -0.1, 0.3])
    cam = {"w": 96, "h": 64, "fx": 40.0, "fy": 40.0}
    out = K.cast(t, R, C, tile=16, rule="m4", **cam)
    depth, label = brute_m4(t, R, C, cam["w"], cam["h"], cam["fx"], cam["fy"])
    assert (label >= 0).sum() > 3000
    window = brute(t, R, C, cam["w"], cam["h"], cam["fx"], cam["fy"])[1]
    assert (window != label).sum() > 20                                 # the twins make the rules differ
    assert np.array_equal(out["inst"], np.where(label >= 0, t.inst[label], 0).astype(np.uint16))
    assert np.array_equal(out["cls"], np.where(label >= 0, t.cls[label], 255).astype(np.uint8))
    assert np.array_equal(np.isinf(out["depth"]), np.isinf(depth))
    assert np.allclose(out["depth"][np.isfinite(depth)], depth[np.isfinite(depth)], rtol=1e-6)
    out7 = K.cast(t, R, C, tile=7, rule="m4", **cam)
    assert all(np.array_equal(out7[k], out[k]) for k in ("depth", "cls", "inst", "normal"))


def test_tiles_match_brute_force():
    rng = np.random.default_rng(11)
    centre = rng.uniform(-6, 6, (240, 1, 3)) + np.array([6.0, 0.0, 0.0])
    corners = centre + rng.normal(0, 1.5, (240, 3, 3))
    corners[:20] = rng.uniform(-8, 8, (20, 3, 3))                  # some cross the near plane or lie behind
    t = S.Tris(v=corners, cls=rng.integers(0, 13, 240), inst=np.arange(1, 241),
               tier_mm=rng.choice([0.0, 0.2, 0.4, 0.5, 0.6], 240))
    R = croprule.cam_matrix(0.3, 0.1, -0.05)
    C = np.array([0.2, -0.1, 0.3])
    cam = {"w": 96, "h": 64, "fx": 40.0, "fy": 40.0}
    out = K.cast(t, R, C, tile=16, rule="window", **cam)
    depth, label = brute(t, R, C, cam["w"], cam["h"], cam["fx"], cam["fy"])
    assert (label >= 0).sum() > 3000
    assert np.array_equal(out["inst"], np.where(label >= 0, t.inst[label], 0).astype(np.uint16))
    assert np.array_equal(out["cls"], np.where(label >= 0, t.cls[label], 255).astype(np.uint8))
    assert np.array_equal(np.isinf(out["depth"]), np.isinf(depth))
    assert np.allclose(out["depth"][np.isfinite(depth)], depth[np.isfinite(depth)], rtol=1e-6)
    out7 = K.cast(t, R, C, tile=7, rule="window", **cam)            # the tile size changes nothing
    assert all(np.array_equal(out7[k], out[k]) for k in ("depth", "cls", "inst", "normal"))
