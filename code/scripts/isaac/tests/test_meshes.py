"""M2 Task 6: the part meshes (meshes), boxes, bars and ceiling plates as triangles with the browser's normals and uv,
checked against three.js in node."""
import math
import os
import re
import subprocess

import numpy as np
import pytest

import meshes
import paths as P
import scene_pkg
from conftest import NEEDS_SCENE, NODE_DIR, needs_node, run_node

UNIT_BOX = {"geometry": "BoxGeometry", "args": [1, 1, 1]}                   # app.js unitBox (470)
UNIT_BAR = {"geometry": "CylinderGeometry", "args": [0.5, 0.5, 1, 8, 1]}    # app.js unitBar (471)
L_RING = ((0.0, 0.0), (6.0, 0.0), (6.0, 3.0), (3.0, 3.0), (3.0, 6.0), (0.0, 6.0))    # 27 m2, counter-clockwise
L_HOLE = ((1.0, 1.0), (1.0, 2.0), (2.0, 2.0), (2.0, 1.0))                             # 1 m2, clockwise


def scene_axes(rows) -> np.ndarray:
    """three.js rows (x, y, z), flat or (N, 3), as float32 rows of the scene's axes (x, -z, y): three.js (x, y, z) is
    the scene's (x, z, -y)."""
    a = np.asarray(rows, dtype=np.float32).reshape(-1, 3)
    return np.column_stack((a[:, 0], -a[:, 2], a[:, 1]))


def corners(mesh) -> np.ndarray:
    """The mesh's triangles as (T, 3, 3) doubles."""
    return mesh.points.astype(np.float64).reshape(-1, 3, 3)


def winding_normals(mesh) -> np.ndarray:
    """The unit normal of each triangle by the order of its corners (counter-clockwise seen from where it points)."""
    t = corners(mesh)
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def shoelace(ring) -> float:
    """The signed area of the ring, positive counter-clockwise."""
    return 0.5 * sum(ring[i - 1][0] * ring[i][1] - ring[i][0] * ring[i - 1][1] for i in range(len(ring)))


def inside(x, y, ring) -> np.ndarray:
    """The even-odd test of the points (x, y), arrays, against the ring."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    result = np.zeros(x.shape, bool)
    for (xi, yi), (xj, yj) in zip(ring, ring[-1:] + ring[:-1]):
        crosses = (yi > y) != (yj > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            result ^= crosses & (x < (xj - xi) * (y - yi) / (yj - yi) + xi)
    return result


def in_region(x, y, ring, holes) -> np.ndarray:
    """Whether the points (x, y) lie in the ring and in none of the holes."""
    result = inside(x, y, ring)
    for hole in holes:
        result &= ~inside(x, y, hole)
    return result


def caps(plate) -> tuple[np.ndarray, np.ndarray]:
    """(the top cap's triangles, the bottom cap's) of a plate as (T, 3, 3) doubles, picked by their normals."""
    t, n = corners(plate), plate.normals.reshape(-1, 3, 3)[:, 0]
    return t[n[:, 2] == 1], t[n[:, 2] == -1]


def area(triangles) -> float:
    """The summed plan area of the triangles, (T, 3, 3) or (T, 3, 2)."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    doubled = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    return float(np.abs(doubled).sum() / 2)


def cover(triangles, x, y) -> np.ndarray:
    """How many of the counter-clockwise plan triangles (T, 3, 2 or more) hold each point (x, y) strictly inside."""
    p = np.stack((np.ravel(x), np.ravel(y)), axis=-1)[None]
    a, b, c = (triangles[:, k, None, :2] for k in range(3))

    def left(u, v):
        return (v[..., 0] - u[..., 0]) * (p[..., 1] - u[..., 1]) - (v[..., 1] - u[..., 1]) * (p[..., 0] - u[..., 0]) > 0

    return (left(a, b) & left(b, c) & left(c, a)).sum(axis=0)


def check_plate(ring, holes, step) -> None:
    """plate_mesh(ring, holes, 2.0, 2.021) against the region of the ring less the holes, which lie inside it and
    apart, with every point exactly a float32: each cap has the region's area, its triangles turn counter-clockwise
    seen from the side they face, and the points of a grid (step apart, off the edges) inside the region lie in one
    top triangle each and the others in none."""
    plate = meshes.plate_mesh(ring, holes, 2.0, 2.021)
    top, bottom = caps(plate)
    expected = abs(shoelace(ring)) - sum(abs(shoelace(hole)) for hole in holes)
    assert abs(area(top) - expected) < 1e-6 and abs(area(bottom) - expected) < 1e-6
    w = winding_normals(plate)
    assert np.all(w[plate.normals[::3, 2] == 1][:, 2] > 0) and np.all(w[plate.normals[::3, 2] == -1][:, 2] < 0)
    xs, ys = np.array(ring, np.float64).T
    gx, gy = np.meshgrid(np.arange(xs.min() + 0.0123, xs.max(), step), np.arange(ys.min() + 0.0371, ys.max(), step))
    count = cover(top, gx, gy)
    region = in_region(gx.ravel(), gy.ravel(), list(ring), [list(hole) for hole in holes])
    assert np.all(count[region] == 1) and np.all(count[~region] == 0)


@needs_node
def test_cylinder_matches_three(tmp_path):
    # the unit bar (diameter 1 from z -0.5 to 0.5 at the origin) is three.js's CylinderGeometry(0.5, 0.5, 1, 8, 1) in
    # the scene's axes, triangle by triangle in its index order, with its normals, and its first ring vertex (theta
    # 0, three.js's +z) lies at the scene's (0, -0.5); the side uv is (u pi diameter, z), the caps' (x, y)
    ref = run_node("three_ref.mjs", {"cases": [UNIT_BAR]}, tmp_path)["results"][0]
    index = np.array(ref["index"])
    bar = meshes.bar_mesh(0.0, 0.0, -0.5, 0.5, 1.0)
    assert bar.points.dtype == bar.normals.dtype == bar.st.dtype == np.float32
    assert np.array_equal(bar.points, scene_axes(ref["position"])[index])
    assert np.array_equal(bar.normals, scene_axes(ref["normal"])[index])
    assert tuple(scene_axes(ref["position"])[0, :2]) == (0.0, -0.5) == tuple(bar.points[0, :2])
    u = np.asarray(ref["uv"], np.float64).reshape(-1, 2)[index, 0]
    side = np.abs(np.asarray(ref["normal"]).reshape(-1, 3)[index, 1]) < 0.5
    assert side.sum() == 48
    assert np.allclose(bar.st[side], np.column_stack((u[side] * math.pi, bar.points[side, 2])), rtol=0, atol=1e-7)
    assert np.array_equal(bar.st[~side], bar.points[~side, :2])


def test_box_corners():
    # a box at yaw 0.3 has 12 triangles, its corners are the centre plus Rz(yaw)(+-sx/2, +-sy/2) at cz +- sz/2, and
    # its normals are unit and outward, under either uv rule
    cx, cy, cz, sx, sy, sz, yaw = 4.0, -2.5, 1.5, 0.8, 0.3, 2.6, 0.3
    c, s = math.cos(yaw), math.sin(yaw)
    expected = np.array([(cx + a * sx / 2 * c - b * sy / 2 * s, cy + a * sx / 2 * s + b * sy / 2 * c, cz + h * sz / 2)
                         for a in (-1, 1) for b in (-1, 1) for h in (-1, 1)])
    for uv in meshes.UV_RULES:
        box = meshes.box_mesh(cx, cy, cz, sx, sy, sz, yaw, uv)
        assert box.points.shape == box.normals.shape == (36, 3) and box.st.shape == (36, 2)
        d = np.linalg.norm(box.points[:, None, :] - expected[None], axis=2)
        assert np.all(d.min(axis=1) < 1e-6) and set(d.argmin(axis=1)) == set(range(8))
        n = box.normals.astype(np.float64)
        assert np.allclose(np.linalg.norm(n, axis=1), 1.0, rtol=0, atol=1e-6)
        assert np.all(np.einsum("ij,ij->i", box.points - np.array([cx, cy, cz]), n) > 0)
        assert np.allclose(winding_normals(box), n[::3], rtol=0, atol=1e-5)


def test_box_uv():
    # at yaw 0 both uv rules give (y, z) on the +-x faces, (x, z) on the +-y faces and (x, y) on top and bottom
    for uv in meshes.UV_RULES:
        box = meshes.box_mesh(2.0, 3.0, 1.0, 0.5, 0.25, 2.0, 0.0, uv)
        for axis, plane in ((0, [1, 2]), (1, [0, 2]), (2, [0, 1])):
            faces = np.abs(box.normals[:, axis]) == 1
            assert faces.sum() == 12
            assert np.array_equal(box.st[faces], box.points[faces][:, plane])


def test_plate_caps():
    # an L-shaped ring with a square hole: each cap's area equals the ring's area minus the hole's, every triangle's
    # centroid lies inside the ring and outside the hole, the strips number the ring's edges plus the hole's, and the
    # strip normals point away from the region
    plate = meshes.plate_mesh(L_RING, (L_HOLE,), 2.0, 2.021)
    top, bottom = caps(plate)
    for cap, z in ((top, np.float32(2.021)), (bottom, np.float32(2.0))):
        assert abs(area(cap) - 26.0) < 1e-9 and np.all(cap[:, :, 2] == z)
        centroids = cap.mean(axis=1)
        assert np.all(inside(centroids[:, 0], centroids[:, 1], list(L_RING)))
        assert not np.any(inside(centroids[:, 0], centroids[:, 1], list(L_HOLE)))
    n = plate.normals.reshape(-1, 3, 3)[:, 0].astype(np.float64)
    strips = corners(plate)[n[:, 2] == 0][::2]                   # the first triangle of each strip: a, b at z0, b at z1
    assert len(strips) == len(L_RING) + len(L_HOLE) and 2 * len(strips) == int((n[:, 2] == 0).sum())
    middle = (strips[:, 0, :2] + strips[:, 1, :2]) / 2
    out = n[n[:, 2] == 0][::2, :2]
    for sign, expected in ((1, False), (-1, True)):
        x, y = (middle + sign * 1e-3 * out).T
        assert np.all(in_region(x, y, list(L_RING), [list(L_HOLE)]) == expected)


def test_merge():
    # merge joins the meshes' triangles in order, float32; no meshes give an empty mesh
    parts = (meshes.box_mesh(1.0, 2.0, 0.5, 1.0, 1.0, 1.0, 0.0, "merged"), meshes.bar_mesh(3.0, 0.0, 0.0, 2.0, 0.02),
             meshes.plate_mesh(L_RING, (L_HOLE,), 2.0, 2.021))
    joined = meshes.merge(parts)
    for field in meshes.Mesh._fields:
        assert np.array_equal(getattr(joined, field), np.concatenate([getattr(m, field) for m in parts]))
        assert getattr(joined, field).dtype == np.float32
    empty = meshes.merge([])
    assert empty.points.shape == empty.normals.shape == (0, 3) and empty.st.shape == (0, 2)
    assert empty.points.dtype == empty.normals.dtype == empty.st.dtype == np.float32


# Beyond the brief's list: the oracle's own contract; the unit box against three.js's BoxGeometry; a placed bar; the
# tie rules of the two uv rules; plateData's reading of the rings; the windings of every kind; the caps of harder
# plans (a hole behind a reflex vertex, holes in a row, a comb with straight runs, a ray that meets a bridge's end,
# a hole behind a taller one) and of every slab of the base scene, each covered once; and plateData's sliver rule.

@needs_node
def test_three_ref_writes_one_new_file(tmp_path):
    # the response names node's version, three.js's revision and the sha256 of three.module.js and holds each
    # geometry's attribute arrays; an existing response file stays as it was (the 'wx' flag), and a geometry other
    # than the two of app.js stops node before it writes
    ref = run_node("three_ref.mjs", {"cases": [UNIT_BOX, UNIT_BAR]}, tmp_path)
    assert ref["node"].startswith("v") and ref["three"] == "170" and re.fullmatch("[0-9a-f]{64}", ref["three_sha256"])
    box, bar = ref["results"]
    assert [len(box[k]) for k in ("position", "normal", "uv", "index")] == [72, 72, 48, 36]
    assert [len(bar[k]) for k in ("position", "normal", "uv", "index")] == [156, 156, 104, 96]
    request, existing = tmp_path / "request.json", tmp_path / "response.json"
    request.write_text('{"cases": []}', encoding="utf-8")
    existing.write_text("kept", encoding="utf-8")
    done = subprocess.run(["node", os.path.join(NODE_DIR, "three_ref.mjs"), str(request),
                           P.check_writable(str(existing))], capture_output=True, timeout=600)
    assert done.returncode != 0 and b"EEXIST" in done.stderr and existing.read_text(encoding="utf-8") == "kept"
    with pytest.raises(subprocess.CalledProcessError) as failed:
        run_node("three_ref.mjs", {"cases": [UNIT_BOX, {"geometry": "SphereGeometry", "args": [1]}]}, tmp_path)
    assert "three_ref.mjs makes no" in "".join(failed.value.__notes__)
    assert not (tmp_path / "response-1.json").exists() and (tmp_path / "request-1.json").exists()


@needs_node
def test_unit_box_matches_three(tmp_path):
    # an instanced part is three.js's BoxGeometry(1, 1, 1) scaled and turned (app.js:649): box_mesh's unit box has the
    # same six faces, each the same four corners with the same normal, in the scene's axes
    ref = run_node("three_ref.mjs", {"cases": [UNIT_BOX]}, tmp_path)["results"][0]
    position, normal = scene_axes(ref["position"]), scene_axes(ref["normal"])

    def face(normals, points):
        return tuple(float(v) + 0.0 for v in normals[0]), frozenset(tuple(float(v) + 0.0 for v in p) for p in points)

    faces = {face(normal[f], position[f]) for f in np.array(ref["index"]).reshape(6, 6)}
    box = meshes.box_mesh(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, "instanced")
    assert {face(box.normals[i:i + 6], box.points[i:i + 6]) for i in range(0, 36, 6)} == faces and len(faces) == 6


def test_bar_mesh():
    # a bar is the unit bar scaled (diameter, diameter, z1 - z0) about its centre and moved, never turned: the same
    # normals, the side uv (u pi diameter, z) and the caps' (x, y)
    unit = meshes.bar_mesh(0.0, 0.0, -0.5, 0.5, 1.0)
    bar = meshes.bar_mesh(2.5, -1.25, 3.0, 4.5, 0.02)
    assert np.allclose(bar.points, np.array([2.5, -1.25, 3.75]) + unit.points * np.array([0.02, 0.02, 1.5]),
                       rtol=0, atol=1e-6)
    assert bar.points[:, 2].min() == np.float32(3.0) and bar.points[:, 2].max() == np.float32(4.5)
    assert np.array_equal(bar.normals, unit.normals)
    side = np.abs(unit.normals[:, 2]) < 0.5
    assert np.allclose(bar.st[side], np.column_stack((unit.st[side, 0] * 0.02, bar.points[side, 2])),
                       rtol=0, atol=1e-7)
    assert np.array_equal(bar.st[~side], bar.points[~side, :2])


def test_uv_ties():
    # the plane goes with the largest |normal component|; a tie goes to the later axis in the merged rule
    # (app.js:493) and to x, then up (three.js's y, the scene's z), in the instanced rule (materials.js:298-299).
    # Box face normals hardly ever tie as doubles, so the rule is checked on its own. The instanced rule compares
    # float32 values as the shader does: 1e-9 past yaw 45 degrees, where sin exceeds cos as doubles but both round to
    # one float32, all four sides of an instanced box take (y, z), while the merged rule gives the +-u faces (x, z)
    for normal, merged, instanced in (((1, 1, 0), 1, 0), ((1, 0, 1), 2, 0), ((0, 1, 1), 2, 2), ((1, 1, 1), 2, 0),
                                      ((-0.6, 0.8, 0), 1, 1), ((0, 0, -1), 2, 2), ((0.8, -0.6, 0), 0, 0)):
        assert meshes._uv_axis(normal, "merged") == merged
        assert meshes._uv_axis(normal, "instanced") == instanced
    yaw = math.pi / 4 + 1e-9
    for uv, along_u, along_v in (("instanced", [1, 2], [1, 2]), ("merged", [0, 2], [1, 2])):
        box = meshes.box_mesh(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, yaw, uv)
        for face, plane in ((0, along_u), (1, along_u), (2, along_v), (3, along_v)):    # +u, -u, +v, -v
            rows = slice(6 * face, 6 * face + 6)
            assert np.array_equal(box.st[rows], box.points[rows][:, plane])
    with pytest.raises(ValueError, match="uv"):
        meshes.box_mesh(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, "world")


def test_plate_reads_rings_as_plate_data():
    # non-finite points, a point within 1e-9 of the one before it and a closing repeat are dropped, a null point
    # reads as (0, 0), the ring turns counter-clockwise and the holes clockwise, and a hole of fewer than 3 points is
    # left out: such a clockwise L-shaped ring and counter-clockwise hole give the clean plate; fewer than 3 points or
    # no height give no triangles
    clean = meshes.plate_mesh(L_RING, (L_HOLE,), 2.0, 2.021)
    ring = list(reversed(L_RING))                                          # clockwise, from (0, 6) to (0, 0)
    ring[-1] = None
    ring[2:2] = [(ring[1][0] + 1e-10, ring[1][1]), (math.nan, 1.0), (2.0, math.inf), [4.0]]
    ring.append((0.0, 6.0))
    hole = [*reversed(L_HOLE), L_HOLE[-1]]                                 # counter-clockwise and closed
    messy = meshes.plate_mesh(ring, [hole, [(5.0, 1.0), (5.5, 1.0)]], 2.0, 2.021)
    for field in meshes.Mesh._fields:
        assert np.array_equal(getattr(messy, field), getattr(clean, field))
    for args in ((L_RING[:2], (), 2.0, 2.021), (L_RING, (), 2.0, 2.0), (L_RING, (), 2.0, math.nan),
                 ("not a ring", (), 2.0, 2.021)):
        assert meshes.plate_mesh(*args).points.shape == (0, 3)


def test_windings_match_normals():
    # every triangle turns counter-clockwise seen from the side its normals face (USD's right-handed default); the
    # cylinder's smooth side normals lean at most 22.5 degrees off their triangle's
    for mesh in (meshes.box_mesh(1.0, 2.0, 3.0, 0.4, 0.2, 1.0, 2.2, "merged"),
                 meshes.box_mesh(1.0, 2.0, 3.0, 0.4, 0.2, 1.0, -0.7, "instanced"),
                 meshes.bar_mesh(1.0, 2.0, 0.0, 1.2, 0.02), meshes.plate_mesh(L_RING, (L_HOLE,), 2.0, 2.021)):
        dot = np.einsum("tj,tkj->tk", winding_normals(mesh), mesh.normals.astype(np.float64).reshape(-1, 3, 3))
        assert np.all(dot > math.cos(math.radians(22.6)))


SPIKE_RING = ((0, 0), (6, 0), (6, 2), (9, 8), (9, 10), (7, 10), (6.5, 5.5), (6, 10), (0, 10))
SPIKE_HOLE = ((1, 4), (1, 5), (2, 5), (2, 4))          # its ray meets the slanted edge behind the spike's tip
ROW_RING = ((0, 0), (10, 0), (10, 4), (0, 4))
ROW_HOLES = (((1, 1), (1, 2), (2, 2), (2, 1)), ((4, 1), (4, 2), (5, 2), (5, 1)), ((7, 1), (7, 2), (8, 2), (8, 1)))
COMB_RING = ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 0), (8, 0), (8, 2), (8, 4), (7, 4), (7, 2),
             (6, 2), (6, 4), (5, 4), (5, 2), (4, 2), (4, 4), (3, 4), (3, 2), (2, 2), (2, 4), (1, 4), (0, 4), (0, 2))
COMB_HOLES = (((0.5, 1.5), (0.5, 2), (1, 2), (1, 1.5)), ((0.5, 0.5), (0.5, 1), (1, 1), (1, 0.5)),
              ((2.5, 0.5), (2.5, 1), (3, 1), (3, 0.5)), ((5.5, 0.5), (5.5, 1), (6, 1), (6, 0.5)))
# the first hole's bridge ends at (10, 5); the second hole's ray meets that vertex, whose first copy faces away
BRIDGE_RING = ((0, 0), (10, 0), (10, 5), (10, 10), (0, 10))
BRIDGE_HOLES = (((7, 2), (7, 3), (8, 3), (8, 2)), ((4, 4), (4, 5), (5, 5), (5, 4)))
# a bridge from the left hole to the ring would pass through the taller hole on its right, which is joined first
FENCE_RING = ((0, 0), (10, 0), (10, 4), (0, 4))
FENCE_HOLES = (((1, 1), (1, 3), (2, 3), (2, 1)), ((4, 0.5), (4, 3.5), (5, 3.5), (5, 0.5)))


@pytest.mark.parametrize("ring, holes", [(L_RING, (L_HOLE,)), (SPIKE_RING, (SPIKE_HOLE,)), (ROW_RING, ROW_HOLES),
                                         (COMB_RING, COMB_HOLES), (tuple(reversed(COMB_RING)), ()),
                                         (BRIDGE_RING, BRIDGE_HOLES), (FENCE_RING, FENCE_HOLES)],
                         ids=["l", "spike", "row", "comb", "comb-clockwise", "bridge-end", "fence"])
def test_plate_cover(ring, holes):
    check_plate(ring, holes, 0.05)


def test_plate_drops_slivers():
    # a cap triangle whose doubled area is below 1e-12 is left out (app.js:528-529): the quad with a dent of 1e-13
    # m keeps one triangle a cap; a ring of four points on a line, which is not simple, still ends, with no cap
    # triangle and a strip per edge
    top, bottom = caps(meshes.plate_mesh(((0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1e-13)), (), 0.0, 0.021))
    assert len(top) == len(bottom) == 1 and abs(area(top) - 0.5) < 1e-9
    line = meshes.plate_mesh(((0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0)), (), 0.0, 0.021)
    assert len(line.points) == 3 * 2 * 4 and np.all(line.normals[:, 2] == 0)


@NEEDS_SCENE
def test_real_slab_caps():
    # every slab footprint of the base scene, with its holes, rounded to float32 as the caps store them
    pkg = scene_pkg.load_scene(os.path.join(P.SCENES_DIR, P.SCENE_ID))
    slabs = [e for e in pkg.elements if e.role == "slab" and e.footprint]
    assert slabs
    for e in slabs:
        rounded = [tuple(tuple(float(np.float32(c)) for c in p) for p in r) for r in (e.footprint, *e.holes)]
        check_plate(rounded[0], rounded[1:], 0.25)
