"""Task 3: the read guard (paths), the labels and the scene package reader (scene_pkg)."""
import collections
import hashlib
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
import pytest

import labels as L
import paths as P
import scene_pkg as S
from conftest import COL_OBB, NEEDS_SCENE, box_vertices, element_record, write_package


def write_bad_package(tmp_path, bad):
    """The two-element package of test_load_scene_reads_elements with one defect: format "x" (format), 32 bytes more
    in geometry.bin than 32 x vertex_count (size), the slab's geom range past the end (range), the slab's vertex count
    35 (count3), the slab's id 2 at position 1 (id_order), or a source.twin key (twin)."""
    els = [element_record(0, "column", 1, 0, 36, 0.6, 3.6, obb=COL_OBB),
           element_record(1, "slab", 2, 36, 36, 3.45, 3.6)]
    verts = np.concatenate([box_vertices(1, 1, .25, .15, .6, 3.6), box_vertices(5, 5, 5, 5, 3.45, 3.6)])
    over = {}
    if bad == "format":
        over["format"] = "x"
    elif bad == "range":
        els[1]["geom"] = [36, 39]                       # 75 > 72 vertices; 39 is a multiple of 3
    elif bad == "count3":
        els[1]["geom"] = [36, 35]
    elif bad == "id_order":
        els[1]["id"] = 2
    elif bad == "twin":
        over["source"] = {"twin": {"base": P.SCENE_ID}}
    else:
        assert bad == "size", bad
    folder = write_package(tmp_path / bad, els, verts, **over)
    if bad == "size":
        with open(os.path.join(folder, "geometry.bin"), "ab") as f:
            f.write(bytes(32))
    return folder


def test_labels_follow_datagen_post():
    assert L.CLASSES[:6] == ("ground", "slab", "beam", "column", "wall", "stair") and len(L.CLASSES) == 13
    assert L.SKY == 255 and L.CODE["worker"] == 12 and L.class_of_role("other") == "stair"

@pytest.mark.parametrize("rel", [
    "work/out/cmp728/sim3d/scenes/c105edc105edc105/scene.json", "work/out/cmp728/sim3d/replay/kat1-twin.json",
    "work/out/cmp728/labels/a.json", "work/out/cmp728/sim3d/kontrol/a.html", "work/out/main_finding/closed/a",
    "work/out/visit2/floor_states.json", "scripts/cmp728/croprule.py", "work/out/cmp728/ros2/v5/a.mcap",
    os.path.join(tempfile.gettempdir(), "claude", "x.json"),                           # absolute: join keeps it
    "work/out/cmp728/sim3d/datasets/gercekci-v2/frames/c000/f0000/meta.json"])      # not confirmed
def test_check_allowed_refuses(rel):
    with pytest.raises(PermissionError):
        P.check_allowed(os.path.join(P.PROJECT, rel))

def test_check_allowed_accepts(monkeypatch):
    for rel in ("work/out/cmp728/sim3d/scenes/e5127354c1703815/scene.json",
                "work/out/cmp728/sim3d/datasets/kat1-twin/config.json", "work/out/isaac/m1/x.json",
                "scripts/isaac/encode.py"):
        P.check_allowed(os.path.join(P.PROJECT, rel))
    monkeypatch.setattr(P, "CONFIRMED", {os.path.normpath(os.path.join(P.DATASETS_DIR, "gercekci-v2"))})
    P.check_allowed(os.path.join(P.DATASETS_DIR, "gercekci-v2", "frames", "c000", "f0000", "meta.json"))
    with pytest.raises(PermissionError):
        P.check_allowed("C:/data/CLOSED_KEYS/k.json")

def test_scripts_import_from_any_folder():
    r = subprocess.run([sys.executable, "-B", "-c", "import labels; print(len(labels.CLASSES))"],
                       cwd=os.path.join(P.PROJECT, "scripts", "isaac"), capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "13", r.stderr

def test_load_scene_reads_elements(tmp_path):
    folder = write_package(tmp_path / "s", [element_record(0, "column", 1, 0, 36, 0.6, 3.6, obb=COL_OBB),
                                            element_record(1, "slab", 2, 36, 36, 3.45, 3.6)],
                           np.concatenate([box_vertices(1, 1, .25, .15, .6, 3.6), box_vertices(5, 5, 5, 5, 3.45, 3.6)]))
    pkg = S.load_scene(folder)
    assert [e.role for e in pkg.elements] == ["column", "slab"] and pkg.vertices.shape == (72, 8)
    assert S.element_vertices(pkg, pkg.elements[1]).shape == (36, 8)
    assert pkg.sha256["geometry.bin"] == hashlib.sha256(open(os.path.join(folder, "geometry.bin"), "rb").read()).hexdigest()

@pytest.mark.parametrize("bad", ["format", "size", "range", "count3", "id_order", "twin"])
def test_load_scene_rejects_bad_packages(tmp_path, bad):
    folder = write_bad_package(tmp_path, bad)     # helper in the test file: one defect per case
    with pytest.raises(ValueError):
        S.load_scene(folder)

@NEEDS_SCENE
def test_real_base_scene():
    pkg = S.load_scene(os.path.join(P.SCENES_DIR, P.SCENE_ID))
    assert len(pkg.elements) == 934 and pkg.vertices.shape == (58452, 8)
    assert collections.Counter(e.role for e in pkg.elements) == {"beam": 435, "column": 329, "slab": 7, "stair": 123, "wall": 40}
    assert sorted({e.storey for e in pkg.elements}) == [0, 1, 2, 3, 4, 5, 6]
    assert np.round(pkg.vertices[:, :3].min(0).astype(float), 3).tolist() == [0.0, 0.0, -0.6]       # float32 -> float
    assert np.round(pkg.vertices[:, :3].max(0).astype(float), 3).tolist() == [76.0, 65.0, 15.684]
    # M2 Task 3: scene.json's bounds, and plan rings on the slabs only (counted over all of them)
    assert pkg.bounds_min == (0.0, 0.0, -0.6) and pkg.bounds_max == (76.0, 65.0, 15.684)
    slabs = [e for e in pkg.elements if e.role == "slab"]
    assert sum(len(e.footprint) for e in slabs) == 329 and sum(len(e.holes) for e in slabs) == 48
    assert sum(len(hole) for e in slabs for hole in e.holes) == 212
    assert all(e.footprint is None and e.holes == () for e in pkg.elements if e.role != "slab")


def test_load_scene_reads_plan_rings_and_bounds(tmp_path):
    # M2 Task 3: a slab's footprint and holes become tuples of (x, y) floats, a null footprint or holes and an element
    # without the two keys give None and (), and bounds_min and bounds_max are scene.json's bounds as floats
    slab = element_record(1, "slab", 2, 36, 36, 3.45, 3.6)
    slab["footprint"] = [[0, 0], [10, 0], [10, 8.5], [0, 8.5]]
    slab["holes"] = [[[2, 2], [3, 2], [3, 3]], [[5, 5], [6, 5], [6, 6.5], [5, 6.5]]]
    bare = element_record(2, "stair", 1, 72, 0, 0.6, 3.6, obb=COL_OBB)
    del bare["footprint"], bare["holes"]
    folder = write_package(tmp_path / "s", [element_record(0, "column", 1, 0, 36, 0.6, 3.6, obb=COL_OBB), slab, bare],
                           np.concatenate([box_vertices(1, 1, .25, .15, .6, 3.6), box_vertices(5, 5, 5, 5, 3.45, 3.6)]),
                           bounds={"min": [-1, -2, -0.5], "max": [10, 8.5, 3.6]})
    pkg = S.load_scene(folder)
    column, floor, stair = pkg.elements
    assert floor.footprint == ((0.0, 0.0), (10.0, 0.0), (10.0, 8.5), (0.0, 8.5))
    assert floor.holes == (((2.0, 2.0), (3.0, 2.0), (3.0, 3.0)), ((5.0, 5.0), (6.0, 5.0), (6.0, 6.5), (5.0, 6.5)))
    assert {type(c) for ring in (floor.footprint, *floor.holes) for point in ring for c in point} == {float}
    assert (column.footprint, column.holes, stair.footprint, stair.holes) == (None, (), None, ())
    assert pkg.bounds_min == (-1.0, -2.0, -0.5) and pkg.bounds_max == (10.0, 8.5, 3.6)
    assert {type(v) for v in pkg.bounds_min + pkg.bounds_max} == {float}


# Beyond the brief's list: the produced interfaces that no test above covers (log_line, code_hashes, box_vertices).

def test_log_line_appends_dated_lines(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path))
    (tmp_path / "LOG.md").write_bytes(b"# log\n\nan entry without its newline")
    P.log_line("first")
    P.log_line("second entry")
    lines = (tmp_path / "LOG.md").read_bytes().decode("utf-8").split("\n")
    assert lines[:3] == ["# log", "", "an entry without its newline"] and len(lines) == 6 and lines[5] == ""
    assert re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d first", lines[3]), lines[3]
    assert re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d second entry", lines[4]), lines[4]

def test_code_hashes_read_scripts_isaac_only():
    with open(os.path.join(P.PROJECT, "scripts", "isaac", "labels.py"), "rb") as f:
        assert P.code_hashes("labels.py") == {"labels.py": hashlib.sha256(f.read()).hexdigest()[:16]}
    with pytest.raises(PermissionError):                # refused before it is opened
        P.code_hashes(os.path.join("..", "cmp728", "croprule.py"))

def test_box_vertices_are_outward_counter_clockwise_and_box_projected():
    v = box_vertices(2, 3, 0.3, 0.2, 0.6, 3.6, 0.5).astype(float)
    p, n = v[:, :3].reshape(12, 3, 3), v[:, 3:6].reshape(12, 3, 3)
    w = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    assert np.array_equal(n, np.repeat(n[:, :1], 3, axis=1))                                    # flat
    assert np.allclose(w / np.linalg.norm(w, axis=1)[:, None], n[:, 0], atol=1e-5)               # counter-clockwise
    assert (np.einsum("ij,ij->i", p.mean(axis=1) - [2.0, 3.0, 2.1], n[:, 0]) > 0).all()        # outward
    planes = np.array([[1, 2], [0, 2], [0, 1]])[np.abs(v[:, 3:6]).argmax(axis=1)]
    assert np.allclose(v[:, 6:8], np.take_along_axis(v[:, :3], planes, axis=1))                  # uv in metres
