"""M4 Task 5: rays against the scene's drawn triangles and against prisms (raycast.py)."""
import math

import numpy as np
import pytest

import labels
import raycast as R
from conftest import NEEDS_SCENE
from test_collision import DEFAULT_DRAW, PACKAGE


def brute(meshes, o, d, t_max=math.inf):
    """The nearest hit over every triangle, without the boxes' cull."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    t = R._moller_trumbore(np.asarray(o, float), d, meshes.tri[:, 0], meshes._e1, meshes._e2)
    j = int(np.argmin(t))
    if not (t[j] <= t_max and math.isfinite(t[j])):
        return R.NO_HIT
    return float(t[j]), int(meshes.tri_id[j]), int(meshes.tri_cls[j])


@NEEDS_SCENE
def test_first_hit_matches_brute_force():
    m = R.SceneMeshes(PACKAGE, DEFAULT_DRAW)
    rng = np.random.default_rng(5)
    lo, hi = m.tri.reshape(-1, 3).min(0), m.tri.reshape(-1, 3).max(0)
    hits = 0
    for _ in range(300):
        o = rng.uniform(lo, hi)
        d = rng.normal(size=3)
        t_max = math.inf if rng.random() < 0.7 else float(rng.uniform(0.5, 20.0))
        got, want = R.first_hit(m, o, d, t_max), brute(m, o, d, t_max)
        assert got == want
        hits += math.isfinite(got[0])
    assert hits > 80
    assert len(m.ids) == len(set(m.ids.tolist())) and R.GROUND_ID in m.slices
    for ident, (a, b) in m.slices.items():
        assert (m.tri_id[a:b] == ident).all()


def square_scene():
    """A unit square in the plane z = 0 (two triangles, id 7, class 3) and a box of id 8 at x 2..3."""
    sq = np.array([[(0, 0, 0), (1, 0, 0), (1, 1, 0)], [(0, 0, 0), (1, 1, 0), (0, 1, 0)]], float)
    box = R._box_tris(2.5, 0.5, 0.5, 1.0, 1.0, 1.0, 0.0)
    return R.SceneMeshes.from_groups([(7, 3, sq), (8, 4, box)], [{"floor_top": 0.0}], [])


def test_ray_edges():
    m = square_scene()
    assert R.first_hit(m, (0.25, 0.25, 1.0), (0, 0, -1)) == (1.0, 7, 3)          # from above
    assert R.first_hit(m, (0.25, 0.25, -1.0), (0, 0, 1)) == (1.0, 7, 3)          # from below: both faces count
    assert R.first_hit(m, (0.5, 0.5, 1.0), (0, 0, -2))[1] == 7                  # on the shared diagonal
    assert R.first_hit(m, (1.0, 1.0, 1.0), (0, 0, -1))[1] == 7                  # on a corner
    assert R.first_hit(m, (0.25, 0.25, 1.0), (0, 0, -1), t_max=0.5) == R.NO_HIT
    assert R.first_hit(m, (0.25, 0.25, 0.0), (1, 0, 0))[1] == 8                 # along the square's plane
    assert R.first_hit(m, (-1.0, 0.5, 0.5), (1, 0, 0)) == (3.0, 8, 4)
    assert R.first_hit(m, (-1.0, 0.5, 0.5), (1, 0, 0), only=(7, 3)) == R.NO_HIT
    assert R.first_hit(m, (0.5, 0.5, 2.0), (0, 0, -1), only=(8, 4)) == R.NO_HIT
    assert R.first_hit(m, (5.0, 5.0, 5.0), (1, 1, 1)) == R.NO_HIT
    with pytest.raises(ValueError):
        R.first_hit(m, (0, 0, 0), (0, 0, 0))
    prism = ({"cx": 2.5, "cy": 0.5, "ux": 1.0, "uy": 0.0, "a": 0.5, "b": 0.5}, 0.0, 1.0)
    assert R.ray_prisms((-1.0, 0.5, 0.5), (1, 0, 0), [prism], 10.0) == (3.0, 0)
    assert R.ray_prisms((2.5, 0.5, 0.5), (1, 0, 0), [prism], 10.0) == (0.0, 0)  # from inside
    assert R.ray_prisms((-1.0, 0.5, 0.5), (1, 0, 0), [prism], 2.0) == (math.inf, -1)
    turned = ({"cx": 0.0, "cy": 0.0, "ux": math.cos(0.5), "uy": math.sin(0.5), "a": 1.0, "b": 0.2}, 0.0, 1.0)
    t, i = R.ray_prisms((0.0, -5.0, 0.5), (0, 1, 0), [prism, turned], 20.0)
    assert i == 1 and 4.0 < t < 5.0


@NEEDS_SCENE
def test_scene_meshes_classes():
    m = R.SceneMeshes(PACKAGE, DEFAULT_DRAW)
    present = set(m.tri_cls.tolist())
    for name in ("ground", "slab", "column", "wall", "beam", "material", "worker"):
        assert labels.CODE[name] in present, name
    assert m.ground_z == min(m.storeys[0]["floor_top"], 0.0)
