"""M3 Task 7: shapes, the mesh primitives of the realistic models (item frame in float64, world in float32)."""
import collections
import math

import numpy as np
import pytest

import clutter
import jsnum
import shapes


def boundary_edges(mesh) -> int:
    """The undirected edges (by their rounded end points) that do not lie on exactly two triangles."""
    p = np.round(np.asarray(mesh.points, np.float64), 9).reshape(-1, 3, 3)
    count = collections.Counter()
    for tri in p:
        for a, b in ((0, 1), (1, 2), (2, 0)):
            count[tuple(sorted((tuple(tri[a]), tuple(tri[b]))))] += 1
    return sum(n != 2 for n in count.values())


def areas(mesh) -> np.ndarray:
    p = np.asarray(mesh.points, np.float64).reshape(-1, 3, 3)
    return 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)


def outward(mesh, centre) -> bool:
    """Whether every triangle's normals point away from centre (a convex solid round centre)."""
    p = np.asarray(mesh.points, np.float64).reshape(-1, 3, 3)
    n = np.asarray(mesh.normals, np.float64).reshape(-1, 3, 3).mean(axis=1)
    return bool(np.all(np.einsum("ij,ij->i", p.mean(axis=1) - centre, n) > 0))


def test_shapes():
    # box, cylinder, lathe, tube and ellipsoid: unit normals, closed surfaces where they should be (no boundary edge),
    # st in metres; moved and to_world keep normals unit and turn them with the points
    path = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.1], [0.8, 0.3, 0.1], [0.8, 0.6, 0.4]])
    made = {"box": shapes.box(0.4, 0.3, 0.2), "cylinder": shapes.cylinder(0.1, 0.5, 12),
            "lathe": shapes.lathe([(0.0, 0.0), (0.2, 0.0), (0.25, 0.3), (0.0, 0.32)], 16),
            "tube": shapes.tube(path, 0.02, 8), "ellipsoid": shapes.ellipsoid(0.3, 0.2, 0.1, 12)}
    for name, mesh in made.items():
        assert mesh.points.dtype == np.float64 and mesh.points.shape == mesh.normals.shape, name
        assert mesh.st.shape == (len(mesh.points), 2) and len(mesh.points) % 3 == 0, name
        assert np.allclose(np.linalg.norm(mesh.normals, axis=1), 1.0, atol=1e-12), name
        assert boundary_edges(mesh) == 0 and areas(mesh).min() >= 1e-10, name
    box = made["box"]
    assert len(box.points) == 36 and np.allclose(box.points.min(axis=0), [-0.2, -0.15, -0.1])
    assert outward(box, np.zeros(3)) and outward(made["ellipsoid"], np.zeros(3))
    assert np.allclose(box.st.max(axis=0) - box.st.min(axis=0), [0.4, 0.3]) and box.st.max() <= 0.2 + 1e-12  # metres
    cyl = made["cylinder"]
    assert np.isclose(cyl.points[:, 2].min(), 0.0) and np.isclose(cyl.points[:, 2].max(), 0.5)
    assert np.isclose(np.hypot(cyl.points[:, 0], cyl.points[:, 1]).max(), 0.1)
    assert np.isclose(cyl.st[:, 0].max(), 2 * math.pi * 0.1) and np.isclose(cyl.st[:, 1].max(), 0.5)  # around, along
    rot = shapes.rotation_z(0.7) @ shapes.rotation_x(0.3)
    moved = shapes.moved(box, rot, (1.0, 2.0, 3.0))
    assert np.allclose(moved.points, box.points @ rot.T + [1.0, 2.0, 3.0])
    assert np.allclose(moved.normals, box.normals @ rot.T) and np.allclose(np.linalg.norm(moved.normals, axis=1), 1.0)
    side = clutter.Side(10.0, -5.0, 0.9, {}, {}, [])
    world = shapes.to_world(box, side, 3.0)
    assert world.points.dtype == np.float32 and world.normals.dtype == np.float32
    c, s = jsnum.js_cos(0.9), jsnum.js_sin(0.9)
    u, v, z = box.points.T
    assert np.allclose(world.points, np.stack([10.0 + u * c - v * s, -5.0 + u * s + v * c, 3.0 + z], axis=1),
                       atol=1e-5)
    assert np.allclose(np.linalg.norm(world.normals, axis=1), 1.0, atol=1e-6)
    assert np.allclose(world.normals[:, :2], np.stack([box.normals[:, 0] * c - box.normals[:, 1] * s,
                                                       box.normals[:, 0] * s + box.normals[:, 1] * c], 1), atol=1e-6)
    joined = shapes.join([box, cyl])
    assert len(joined.points) == len(box.points) + len(cyl.points) and joined.points.dtype == np.float64


def test_rotations_and_frames():
    for a in (0.0, 0.4, -2.0):
        for r in (shapes.rotation_x(a), shapes.rotation_y(a), shapes.rotation_z(a)):
            assert np.allclose(r @ r.T, np.eye(3)) and np.isclose(np.linalg.det(r), 1.0)
    assert np.allclose(shapes.rotation_z(math.pi / 2) @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    with pytest.raises(ValueError):
        shapes.lathe([(0.1, 0.0)], 8)                       # a profile of one point
    with pytest.raises(ValueError):
        shapes.tube(np.zeros((1, 3)), 0.01, 6)
