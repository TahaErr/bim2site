"""Task 4: the tie inset (inset)."""
import collections
import dataclasses
import os

import numpy as np
import pytest

import inset as I
import labels as L
import paths as P
import scene_pkg as S
from conftest import COL_OBB, NEEDS_SCENE, box_vertices, element_record, write_package


def slab_planes(pkg):
    """{normal rounded to 1e-3 as a tuple: np.array of plane offsets n . p} over every slab triangle: n is the
    triangle's stored normal and p its first vertex (float32 -> float, as the tests take them); the offsets of a key
    are sorted and distinct."""
    offsets = collections.defaultdict(list)
    for el in (e for e in pkg.elements if e.role == "slab" and e.count):
        for row in S.element_vertices(pkg, el)[::3].astype(float):       # the first vertex of each triangle
            n = row[3:6]
            offsets[tuple(np.round(n, 3))].append(n @ row[:3])
    return {key: np.unique(ds) for key, ds in offsets.items()}


ROLES = ("slab", "column", "wall", "stair", "other", "beam")

def test_tiers():
    assert L.TIE_STEP_M == 0.0002 and [L.TIE_TIER[r] for r in ROLES] == [0, 1, 1, 2, 2, 3]
    assert [L.inset_of_role(r) for r in ROLES] == [t * L.TIE_STEP_M for t in (0, 1, 1, 2, 2, 3)]

def test_box_faces_move_inward_by_eps():
    v = box_vertices(2, 3, 0.3, 0.2, 0.6, 3.6, 0.5).astype(float)
    pts, nrm = v[:, :3], v[:, 3:6]
    out = I.inset_vertices(pts, nrm, 0.0003)
    assert np.allclose(np.einsum("ij,ij->i", out - pts, nrm), -0.0003)
    assert np.allclose(out[nrm[:, 2] > 0.99, 2], 3.5997) and np.allclose(out[nrm[:, 2] < -0.99, 2], 0.6003)
    with pytest.raises(ValueError):
        I.inset_vertices(pts, nrm, -0.0001)

def test_element_eps(tmp_path):
    thin = {"cx": 0.0, "cy": 0.0, "ux": 1.0, "uy": 0.0, "a": 0.5, "b": 0.0001}
    folder = write_package(tmp_path / "s", [element_record(0, "column", 1, 0, 36, 0.6, 3.6, obb=COL_OBB),
                                            element_record(1, "wall", 1, 36, 36, 0.0, 3.0, obb=thin),
                                            element_record(2, "slab", 2, 72, 36, 3.45, 3.6)],
                           np.concatenate([box_vertices(1, 1, .25, .15, .6, 3.6), box_vertices(0, 0, .5, .0001, 0, 3),
                                           box_vertices(5, 5, 5, 5, 3.45, 3.6)]))
    pkg = S.load_scene(folder)
    assert [I.element_eps(e) for e in pkg.elements] == [L.inset_of_role("column"), 0.25 * 2 * 0.0001, 0.0]
    slab = pkg.elements[2]
    assert np.array_equal(I.inset_element(pkg, slab)[0], S.element_vertices(pkg, slab)[:, :3].astype(float))
    with pytest.raises(ValueError):
        I.element_eps(dataclasses.replace(pkg.elements[0], obb=None))

@NEEDS_SCENE
def test_stored_normals_are_outward():
    pkg = S.load_scene(os.path.join(P.SCENES_DIR, P.SCENE_ID))
    v = pkg.vertices.astype(float); n = v[:, 3:6].reshape(-1, 3, 3); p = v[:, :3].reshape(-1, 3, 3)
    assert np.allclose(np.linalg.norm(v[:, 3:6], axis=1), 1.0, atol=1e-5) and np.array_equal(n, np.repeat(n[:, :1], 3, axis=1))
    w = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    assert (np.einsum("ij,ij->i", w / np.linalg.norm(w, axis=1)[:, None], n[:, 0]) > 0.999).all()   # winding agrees
    for el in (e for e in pkg.elements if e.count):
        q = S.element_vertices(pkg, el)[:, :3].astype(float).reshape(-1, 3, 3); q = q - q.mean(axis=(0, 1))
        assert np.einsum("ij,ij->i", q[:, 0], np.cross(q[:, 1], q[:, 2])).sum() > 0, el.id         # outward

@NEEDS_SCENE
def test_no_face_stays_in_a_slab_plane():
    pkg = S.load_scene(os.path.join(P.SCENES_DIR, P.SCENE_ID))
    planes = slab_planes(pkg)       # helper: {normal rounded to 1e-3 as a tuple: np.array of plane offsets n . p}
    checked = 0
    for el in (e for e in pkg.elements if e.role != "slab" and e.count):
        v = S.element_vertices(pkg, el).astype(float); out, _ = I.inset_element(pkg, el)
        for t in range(0, el.count, 3):
            n = v[t, 3:6]; d0 = n @ v[t, :3]; ds = planes.get(tuple(np.round(n, 3)), np.empty(0))
            ds = ds[np.abs(ds - d0) < 1e-4]
            if ds.size:
                checked += 1
                assert (out[t:t + 3] @ n <= ds.min() - 0.8 * L.inset_of_role(el.role)).all(), (el.id, t)
    assert checked == 2400          # 1303 column, 960 beam, 73 stair and 64 wall triangles lie in a slab face plane

@NEEDS_SCENE
def test_no_face_stays_proud_of_a_slab_plane():
    pkg = S.load_scene(os.path.join(P.SCENES_DIR, P.SCENE_ID))
    planes = slab_planes(pkg); proud = 0
    for el in (e for e in pkg.elements if e.role != "slab" and e.count):
        v = S.element_vertices(pkg, el).astype(float); out, _ = I.inset_element(pkg, el)
        for t in range(0, el.count, 3):
            n = v[t, 3:6]; d0 = n @ v[t, :3]; ds = planes.get(tuple(np.round(n, 3)), np.empty(0))
            ds = ds[(d0 - ds > 1e-4) & (d0 - ds <= 1e-3)]     # 0.1 to 1 mm in front: inside Task 12's tie window
            if ds.size:
                proud += 1
                assert (out[t:t + 3] @ n < ds.min()).all(), (el.id, t)
    assert proud == 24              # beam triangles 0.26 to 0.40 mm in front of a slab face plane; 12 fail at 0.1 mm


# Beyond the brief's list: inset_element on a non-slab element without the real scene (Task 8 writes its points and
# eps), and two details of inset_vertices (a NaN eps is refused; the result is a new array).

def test_inset_element_moves_a_column_by_its_eps(tmp_path):
    folder = write_package(tmp_path / "s", [element_record(0, "column", 1, 0, 36, 0.6, 3.6, obb=COL_OBB)],
                           box_vertices(1, 1, .25, .15, .6, 3.6))
    pkg = S.load_scene(folder)
    col = pkg.elements[0]
    v = S.element_vertices(pkg, col).astype(float)
    out, eps = I.inset_element(pkg, col)
    assert eps == I.element_eps(col) == L.inset_of_role("column") and out.dtype == np.float64 and out.shape == (36, 3)
    assert np.allclose(out, v[:, :3] - eps * v[:, 3:6], rtol=0, atol=1e-12)          # against columns 3 to 5
    assert np.allclose(out[v[:, 3] < -0.99, 0], 0.75 + eps, rtol=0, atol=1e-9)     # the -x face moves to x 0.75 + eps

def test_inset_vertices_refuses_nan_and_returns_a_new_array():
    pts = np.zeros((3, 3)); nrm = np.tile([0.0, 0.0, 1.0], (3, 1))
    out = I.inset_vertices(pts, nrm, 0.0)
    assert np.array_equal(out, pts) and not np.shares_memory(out, pts)
    with pytest.raises(ValueError):
        I.inset_vertices(pts, nrm, float("nan"))
