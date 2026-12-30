"""Tests of the twin scene of the CMP 728 3D simulator: bim_scene.twin() (TWIN_DESIGN.md section 5.2, TWIN_PLAN.md
Task 1).

NEW file, written 2026-11-30.

Run: PYTHONIOENCODING=utf-8 python -B scripts/cmp728/sim3d/test_sim3d_twin.py   (also runs under pytest)
CPU only. No image is opened and no label file is read.
- The synthetic tests write a small base scene package (scene.json + geometry.bin) and a small drawing into their own
  temporary folder and derive the twin there.
- test_real_twin_counts reads two real, non-label inputs: the base scene package e5127354c1703815 and the drawing
  sheet_k13.json. It copies the base package into a temporary folder and derives the twin there, so nothing is
  written into the project. It is skipped when the base scene folder or the drawing is missing.
Every temporary folder is removed at the end.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import bim_scene as B  # noqa: E402

BASE_ID = "e5127354c1703815"
REAL_SCENES = os.path.join(B.ROOT, "work", "out", "cmp728", "sim3d", "scenes")
REAL_DRAWING = os.path.join(B.ROOT, "work", "out", "q7", "k2acc", "register", "sheet_k13.json")
SHIFT = (10.0, 20.0)                                 # the synthetic tests' plan-to-scene shift


# ------------------------------------------------------------------------------------------------ synthetic inputs
def _box(cx: float, cy: float, sx: float, sy: float) -> np.ndarray:
    """The four plan corners of an axis-aligned rectangle (centre, full sizes), counter-clockwise."""
    return np.array([(cx - sx / 2, cy - sy / 2), (cx + sx / 2, cy - sy / 2), (cx + sx / 2, cy + sy / 2),
                     (cx - sx / 2, cy + sy / 2)], float)


def _closed(corners: np.ndarray, z0: float, z1: float) -> np.ndarray:
    o = B._obb(corners)
    v, fa = B._prism_below(o, z0, z1)
    return B._triangles(v, np.vstack([fa, [(4, 5, 6), (4, 6, 7)]]))


class Base:
    """A base scene package written element by element; elements get the order and ids of build()."""

    def __init__(self):
        self.rows = []

    def add(self, guid, ifc, role, storey, corners, z0, z1):
        self.rows.append((guid, ifc, role, int(storey), np.asarray(corners, float), float(z0), float(z1)))
        return self

    def write(self, scenes_dir: str, sid: str = "ba5e000000000001") -> str:
        rows = sorted(self.rows, key=lambda r: (r[3], r[2], r[0]))
        elements, chunks, nvert = [], [], 0
        for i, (guid, ifc, role, storey, corners, z0, z1) in enumerate(rows):
            tri = _closed(corners, z0, z1)
            el = {"guid": guid, "ifc": ifc, "role": role, "storey": storey, "z0": z0, "z1": z1, "obb": None,
                  "geom": [nvert, len(tri)], "footprint": None, "holes": None, "id": i}
            if role == "slab":
                el["footprint"], el["holes"] = [[float(x), float(y)] for x, y in corners], []
            else:
                cx, cy, ux, uy, a, b = B._obb(corners)
                el["obb"] = {"cx": round(cx, 4), "cy": round(cy, 4), "ux": round(ux, 6), "uy": round(uy, 6),
                             "a": round(a, 4), "b": round(b, 4)}
            elements.append(el)
            chunks.append(tri)
            nvert += len(tri)
        geo = np.concatenate(chunks).astype("<f4")
        lo, hi = geo[:, 0:3].min(0), geo[:, 0:3].max(0)
        scene = {"format": B.FORMAT, "units": "m",
                 "source": {"ifc": "synthetic.ifc", "sha256": "0" * 64, "building": "Bina 1", "cluster": 0,
                            "cluster_kind": "structural"},
                 "frame": {"world_origin": [0.0, 0.0], "rotation_rad": 0.0},
                 "storeys": [{"index": k, "name": "Kat %d" % k, "elevation": 3.0 * k, "next_elevation": 3.0 * k + 3,
                              "floor_top": 3.0 * k, "soffit": 3.0 * k + 2.7} for k in range(3)],
                 "elements": elements,
                 "geometry": {"file": "geometry.bin", "vertex_count": int(len(geo)), "layout": "x"},
                 "bounds": {"min": [round(float(x), 3) for x in lo], "max": [round(float(x), 3) for x in hi]},
                 "start": {"storey": 0, "x": 1.0, "y": 1.0, "psi": 0.0},
                 "notes": {"build_version": B.BUILD_VERSION}}
        folder = os.path.join(scenes_dir, sid)
        os.makedirs(folder)
        geo.tofile(os.path.join(folder, "geometry.bin"))
        with open(os.path.join(folder, "scene.json"), "w", encoding="utf-8") as fh:
            json.dump(scene, fh, ensure_ascii=False)
        return sid


def _drawing(path: str, cols: list) -> str:
    """A drawing file of (cid, scene-frame corners): the corners are stored in the sheet frame (scene - SHIFT)."""
    out = []
    for cid, corners in cols:
        c = np.asarray(corners, float) - np.asarray(SHIFT)
        out.append({"cid": cid, "center": c.mean(0).tolist(), "corners": c.tolist()})
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"name": "synthetic", "units": "m", "columns": out}, fh)
    return path


def _load(scenes_dir: str, sid: str):
    with open(os.path.join(scenes_dir, sid, "scene.json"), encoding="utf-8") as fh:
        sc = json.load(fh)
    geo = np.fromfile(os.path.join(scenes_dir, sid, "geometry.bin"), "<f4").reshape(-1, 8)
    return sc, geo


def _mesh(geo: np.ndarray, el: dict) -> np.ndarray:
    return geo[el["geom"][0]:el["geom"][0] + el["geom"][1]]


def _obb_corners(o: dict) -> np.ndarray:
    return np.array([(o["cx"] + sa * o["a"] * o["ux"] - sb * o["b"] * o["uy"],
                      o["cy"] + sa * o["a"] * o["uy"] + sb * o["b"] * o["ux"])
                     for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def _corner_gap(a: np.ndarray, b: np.ndarray) -> float:
    """The largest coordinate difference between two corner sets, each corner of a paired with its nearest of b."""
    d = np.abs(np.asarray(a)[:, None, :] - np.asarray(b)[None, :, :]).max(2)
    return float(max(d.min(1).max(), d.min(0).max()))


def _volume(tri: np.ndarray) -> float:
    """Signed volume of a closed triangle mesh (positive when wound outwards)."""
    P = tri[:, 0:3].astype(float).reshape(-1, 3, 3)
    return float(np.einsum("ij,ij->i", P[:, 0], np.cross(P[:, 1], P[:, 2])).sum() / 6.0)


# The three BIM columns of storey 0 and the drawing's three rectangles (scene frame):
#   A  at (2, 2)        <- target S1@0 at 0.1 m (mutual nearest)
#   Bw at (8, 2)        <- target S1@1, wall-shaped, its centre 0.9 m away, covering 32 % of Bw
#   C  at (5, 2)        no target: 3 m from A and from Bw
# The drawing's third rectangle is K13_1, which the key rule drops; nothing stands near it.
COL_A, COL_B, COL_C = _box(2.0, 2.0, 0.5, 0.5), _box(8.0, 2.0, 0.5, 0.5), _box(5.0, 2.0, 0.5, 0.5)
TGT_A, TGT_B = _box(2.1, 2.0, 0.4, 0.6), _box(8.9, 2.0, 2.1, 0.2)
TGT_HOLE = _box(5.0, 9.0, 0.5, 0.5)


def _base() -> Base:
    b = Base()
    b.add("gA", "IfcColumn", "column", 0, COL_A, 0.0, 2.7)
    b.add("gZ", "IfcColumn", "column", 0, COL_B, 0.1, 2.6)
    b.add("gM", "IfcColumn", "column", 0, COL_C, 0.0, 2.7)
    b.add("gBeam", "IfcBeam", "beam", 0, _box(5.0, 5.0, 6.0, 0.3), -0.5, 0.0)
    b.add("gSlab", "IfcSlab", "slab", 0, _box(5.0, 5.0, 12.0, 12.0), -0.2, 0.0)
    b.add("gWall0", "IfcWall", "wall", 0, _box(5.0, 7.0, 3.0, 0.2), 0.0, 2.7)
    b.add("gCol1", "IfcColumn", "column", 1, COL_A, 3.0, 5.7)
    b.add("gWall1", "IfcWall", "wall", 1, _box(5.0, 7.0, 3.0, 0.2), 3.0, 5.7)
    b.add("gSlab1", "IfcSlab", "slab", 1, _box(5.0, 5.0, 12.0, 12.0), 2.8, 3.0)
    return b


@contextlib.contextmanager
def _tmp():
    d = tempfile.mkdtemp(prefix="sim3d_twin_test_")
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _std(d: str):
    """The standard synthetic case: (scenes dir, base id, drawing path)."""
    scenes = os.path.join(d, "scenes")
    os.makedirs(scenes)
    sid = _base().write(scenes)
    dr = _drawing(os.path.join(d, "sheet.json"), [("S1", TGT_A), ("S1", TGT_B), ("K13_1", TGT_HOLE)])
    return scenes, sid, dr


# ------------------------------------------------------------------------------------------------ tests
def test_twin_replaces_each_target_once():
    with _tmp() as d:
        scenes, sid, dr = _std(d)
        base, bgeo = _load(scenes, sid)
        old = {e["guid"]: e for e in base["elements"]}
        tid = B.twin(sid, dr, shift=SHIFT, storeys=(0,), scenes_dir=scenes)
        sc, geo = _load(scenes, tid)
        els = sc["elements"]
        by = {e["guid"]: e for e in els}
        # 2 removed, each by its own target, and recorded with their old ids
        assert sc["notes"]["twin"]["removed"] == {"0": sorted([old["gA"]["id"], old["gZ"]["id"]])}, sc["notes"]["twin"]
        assert sc["notes"]["twin"]["by_cover"] == {"0": [old["gZ"]["id"]]}, sc["notes"]["twin"]
        # 2 added, with the croprule keys (a repeated cid gets '@<index>'), K13_1 dropped by the key rule
        twins = [e for e in els if e.get("twin")]
        assert sorted(e["target_key"] for e in twins) == ["S1@0", "S1@1"], twins
        assert [e for e in els if "target_key" in e] == twins
        assert all(e["twin"] is True for e in twins)
        assert by["gA"]["target_key"] == "S1@0" and by["gZ"]["target_key"] == "S1@1"
        # no doubled column: one element per guid; the base's count less the storey's one IfcWall
        assert len(els) == len(base["elements"]) - 1 and len(by) == len(els)
        assert len([e for e in els if e["storey"] == 0 and e["role"] == "column"]) == 3
        # the new elements: guid, role, ifc, z0 and z1 of the removed one; the obb and the mesh of the drawing
        for g, tgt in (("gA", TGT_A), ("gZ", TGT_B)):
            e = by[g]
            assert (e["role"], e["ifc"], e["storey"]) == ("column", "IfcColumn", 0), e
            assert (e["z0"], e["z1"]) == (old[g]["z0"], old[g]["z1"]), e
            assert _corner_gap(_obb_corners(e["obb"]), tgt) <= 1e-4, (e["obb"], tgt)
            assert e["footprint"] is None and e["holes"] is None
            m = _mesh(geo, e)
            assert len(m) == 36, len(m)               # a closed box: 12 triangles
            assert abs(_volume(m) - float(np.prod(tgt.max(0) - tgt.min(0))) * (e["z1"] - e["z0"])) < 1e-4
            assert abs(float(m[:, 0].min()) - tgt[:, 0].min()) < 1e-5 and abs(float(m[:, 1].max()) - tgt[:, 1].max()) < 1e-5
            assert abs(float(m[:, 2].min()) - e["z0"]) < 1e-6 and abs(float(m[:, 2].max()) - e["z1"]) < 1e-6
            assert np.allclose(np.linalg.norm(m[:, 3:6], axis=1), 1.0, atol=1e-6)
        # the third column is kept as it was, mesh included
        assert "target_key" not in by["gM"] and "twin" not in by["gM"]
        assert {k: v for k, v in by["gM"].items() if k not in ("id", "geom")} == \
               {k: v for k, v in old["gM"].items() if k not in ("id", "geom")}
        for g in ("gM", "gBeam", "gSlab", "gWall1", "gCol1", "gSlab1"):
            assert np.array_equal(_mesh(geo, by[g]), _mesh(bgeo, old[g])), g
        # ids re-sorted by (storey, role, guid) and renumbered; the geometry holds exactly the elements' meshes
        assert [(e["storey"], e["role"], e["guid"]) for e in els] == \
               sorted((e["storey"], e["role"], e["guid"]) for e in els)
        assert [e["id"] for e in els] == list(range(len(els)))
        assert sc["geometry"]["vertex_count"] == len(geo) == sum(e["geom"][1] for e in els)
        spans = sorted(tuple(e["geom"]) for e in els if e["geom"][1])
        assert spans[0][0] == 0 and all(a[0] + a[1] == b[0] for a, b in zip(spans, spans[1:]))
        assert sc["bounds"]["max"][0] == round(float(geo[:, 0].max()), 3)
        # the record of the inputs
        with open(dr, "rb") as fh:
            dsha = hashlib.sha256(fh.read()).hexdigest()
        tw = sc["source"]["twin"]
        assert tw["base"] == sid and tw["drawing_sha256"] == dsha and tw["shift"] == [10.0, 20.0], tw
        assert tw["storeys"] == [0] and tw["version"] == B.TWIN_VERSION == 1 and tw["drawing"], tw
        assert sc["source"]["ifc"] == base["source"]["ifc"] and sc["format"] == base["format"]
        assert sc["storeys"] == base["storeys"] and sc["frame"] == base["frame"] and sc["start"] == base["start"]
        assert sc["notes"]["build_version"] == base["notes"]["build_version"]
        assert [x for x in os.listdir(scenes) if x.endswith(".tmp")] == [], os.listdir(scenes)


def _raises(scenes, sid, dr, **kw) -> str:
    before = sorted(os.listdir(scenes))
    try:
        B.twin(sid, dr, shift=SHIFT, scenes_dir=scenes, **{"storeys": (0,), **kw})
    except ValueError as e:
        assert sorted(os.listdir(scenes)) == before, os.listdir(scenes)   # nothing written, no temp folder left
        return str(e)
    raise AssertionError("twin() must raise ValueError")


def test_twin_raises_on_unmatched_target():
    with _tmp() as d:
        scenes, sid, _ = _std(d)
        # 0.6 m from A (beyond 0.5 m) and covering 10 % of it (under 20 %)
        far = _box(2.6, 2.0, 0.8, 0.5)
        dr = _drawing(os.path.join(d, "far.json"), [("S1", far), ("S2", TGT_B)])
        assert "S1" in _raises(scenes, sid, dr)
        # a target far from every element
        dr = _drawing(os.path.join(d, "none.json"), [("S1", TGT_A), ("S9", _box(5.0, 10.0, 0.5, 0.5))])
        assert "S9" in _raises(scenes, sid, dr)
        # the same drawing matches on a storey where it fits, so the refusals above are the rule's
        dr = _drawing(os.path.join(d, "ok.json"), [("S1", TGT_A), ("S2", TGT_B)])
        assert re.fullmatch(r"[0-9a-f]{16}", B.twin(sid, dr, shift=SHIFT, storeys=(0,), scenes_dir=scenes))


def test_twin_raises_on_doubly_claimed_element():
    with _tmp() as d:
        scenes, sid, _ = _std(d)
        # two targets on one BIM column: A is the mutual nearest of the first and 30 % covered by the second
        dr = _drawing(os.path.join(d, "two.json"), [("S1", TGT_A), ("S2", _box(2.0, 1.65, 0.5, 0.5)), ("S3", TGT_B)])
        assert "S2" in _raises(scenes, sid, dr)
        # one target claiming two elements: it is the mutual nearest of A and covers 24 % of a second column
        b = _base().add("gN", "IfcColumn", "column", 0, _box(2.65, 2.0, 0.5, 0.5), 0.0, 2.7)
        sid2 = b.write(scenes, "ba5e000000000002")
        dr = _drawing(os.path.join(d, "wide.json"), [("S1", _box(2.1, 2.0, 0.84, 0.5)), ("S3", TGT_B)])
        assert "S1" in _raises(scenes, sid2, dr)
        # a storey that the scene does not have, and a missing base scene
        dr = _drawing(os.path.join(d, "ok.json"), [("S1", TGT_A), ("S2", TGT_B)])
        _raises(scenes, sid, dr, storeys=(0, 7))
        _raises(scenes, "0" * 16, dr)


def test_twin_drops_ifcwall_on_twin_storeys_only():
    with _tmp() as d:
        scenes, sid, dr = _std(d)
        base, _ = _load(scenes, sid)
        old = {e["guid"]: e for e in base["elements"]}
        tid = B.twin(sid, dr, shift=SHIFT, storeys=(0,), scenes_dir=scenes)
        sc, _ = _load(scenes, tid)
        guids = {e["guid"] for e in sc["elements"]}
        assert "gWall0" not in guids and "gWall1" in guids, guids
        assert sc["notes"]["twin"]["dropped"] == {"0": [old["gWall0"]["id"]]}, sc["notes"]["twin"]
        assert len(sc["elements"]) == len(base["elements"]) - 1
        # with storey 1 as a twin storey too, its wall goes as well; its column needs a target of its own
        dr2 = _drawing(os.path.join(d, "both.json"), [("S1", TGT_A), ("S2", TGT_B)])
        assert "S2" in _raises(scenes, sid, dr2, storeys=(0, 1))          # storey 1 has nothing for S2
        b = _base().add("gCol1b", "IfcColumn", "column", 1, COL_B, 3.0, 5.7)
        sid2 = b.write(scenes, "ba5e000000000003")
        tid2 = B.twin(sid2, dr2, shift=SHIFT, storeys=(0, 1), scenes_dir=scenes)
        sc2, _ = _load(scenes, tid2)
        assert not [e for e in sc2["elements"] if e["ifc"] == "IfcWall"]
        assert sorted(sc2["notes"]["twin"]["dropped"]) == ["0", "1"]
        assert all(len(v) == 1 for v in sc2["notes"]["twin"]["dropped"].values())
        assert sorted((e["storey"], e["target_key"]) for e in sc2["elements"] if e.get("twin")) == \
               [(0, "S1"), (0, "S2"), (1, "S1"), (1, "S2")]
        # a replaced element that is itself an IfcWall is replaced, not lost
        b = Base().add("gA", "IfcWall", "wall", 0, COL_A, 0.0, 2.7).add("gW", "IfcWall", "wall", 0,
                                                                         _box(5.0, 7.0, 3.0, 0.2), 0.0, 2.7)
        sid3 = b.write(scenes, "ba5e000000000004")
        dr3 = _drawing(os.path.join(d, "one.json"), [("S1", TGT_A)])
        sc3, _ = _load(scenes, B.twin(sid3, dr3, shift=SHIFT, storeys=(0,), scenes_dir=scenes))
        assert [(e["guid"], e.get("target_key")) for e in sc3["elements"]] == [("gA", "S1")], sc3["elements"]


def test_twin_id_is_stable_and_differs_from_base():
    with _tmp() as d:
        scenes, sid, dr = _std(d)
        tid = B.twin(sid, dr, shift=SHIFT, storeys=(0,), scenes_dir=scenes)
        assert re.fullmatch(r"[0-9a-f]{16}", tid) and tid != sid, tid
        with open(dr, "rb") as fh:
            dsha = hashlib.sha256(fh.read()).hexdigest()
        key = json.dumps([sid, dsha, [10.0, 20.0], [0], ["IfcWall"], B.TWIN_VERSION])
        assert tid == hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        # an existing complete folder is reused: nothing is written again
        f = os.path.join(scenes, tid, "scene.json")
        with open(f, "rb") as fh:
            before = fh.read()
        t0 = os.stat(f).st_mtime_ns
        assert B.twin(sid, dr, shift=SHIFT, storeys=(0,), scenes_dir=scenes) == tid
        with open(f, "rb") as fh:
            assert fh.read() == before
        assert os.stat(f).st_mtime_ns == t0
        # a folder without its geometry is not complete: it is built again
        os.remove(os.path.join(scenes, tid, "geometry.bin"))
        assert B.twin(sid, dr, shift=SHIFT, storeys=(0,), scenes_dir=scenes) == tid
        assert os.path.exists(os.path.join(scenes, tid, "geometry.bin"))
        with open(f, "rb") as fh:
            assert fh.read() == before                # and the build is deterministic
        # the id follows the shift, the storeys and the drawing
        b = _base().add("gCol1b", "IfcColumn", "column", 1, COL_B, 3.0, 5.7)
        sid2 = b.write(scenes, "ba5e000000000005")
        dr2 = _drawing(os.path.join(d, "both.json"), [("S1", TGT_A), ("S1", TGT_B)])
        ids = {B.twin(sid2, dr2, shift=SHIFT, storeys=(0,), scenes_dir=scenes),
               B.twin(sid2, dr2, shift=SHIFT, storeys=(0, 1), scenes_dir=scenes),
               B.twin(sid2, dr2, shift=(10.0, 20.01), storeys=(0,), scenes_dir=scenes),
               B.twin(sid2, dr, shift=SHIFT, storeys=(0,), scenes_dir=scenes), tid, sid, sid2}
        assert len(ids) == 7, ids
        # the command line prints the id
        saved, out = B.SCENES, io.StringIO()
        B.SCENES = scenes
        try:
            with contextlib.redirect_stdout(out):
                B.main(["twin", sid, "--drawing", dr, "--shift", "10,20", "--storeys", "0"])
        finally:
            B.SCENES = saved
        assert out.getvalue().split() == [tid], out.getvalue()
        assert [x for x in os.listdir(scenes) if x.endswith(".tmp")] == [], os.listdir(scenes)


def test_real_twin_counts():
    src = os.path.join(REAL_SCENES, BASE_ID)
    if not (os.path.exists(os.path.join(src, "scene.json")) and os.path.exists(os.path.join(src, "geometry.bin"))
            and os.path.exists(REAL_DRAWING)):
        print("SKIP test_real_twin_counts (the base scene or the drawing is missing)", flush=True)
        return
    assert B.TWIN_SHIFT == (11.9219, 19.7858) and B.TWIN_STOREYS == (1, 2)
    with _tmp() as d:
        scenes = os.path.join(d, "scenes")
        os.makedirs(os.path.join(scenes, BASE_ID))
        for name in ("scene.json", "geometry.bin"):
            shutil.copyfile(os.path.join(src, name), os.path.join(scenes, BASE_ID, name))
        real_before = sorted(os.listdir(REAL_SCENES))
        tid = B.twin(BASE_ID, REAL_DRAWING, scenes_dir=scenes)            # the design's shift and storeys
        assert sorted(os.listdir(REAL_SCENES)) == real_before             # nothing written into the project
        base, bgeo = _load(scenes, BASE_ID)
        sc, geo = _load(scenes, tid)
        tw, notes = sc["source"]["twin"], sc["notes"]["twin"]
        assert tw["base"] == BASE_ID and tw["shift"] == [11.9219, 19.7858] and tw["storeys"] == [1, 2], tw
        assert tw["drawing"] == "work/out/q7/k2acc/register/sheet_k13.json", tw
        # 51 removed per storey, 2 of them by cover; 10 IfcWall dropped on storey 2 and none on storey 1
        assert {k: len(v) for k, v in notes["removed"].items()} == {"1": 51, "2": 51}, notes
        assert {k: len(v) for k, v in notes["by_cover"].items()} == {"1": 2, "2": 2}, notes
        assert {k: len(v) for k, v in notes["dropped"].items()} == {"1": 0, "2": 10}, notes
        old = {e["id"]: e for e in base["elements"]}
        assert all(old[i]["role"] in ("column", "wall") and old[i]["storey"] == int(k)
                   for k, v in notes["removed"].items() for i in v)
        assert all(old[i]["ifc"] == "IfcWall" and old[i]["storey"] == int(k)
                   for k, v in notes["dropped"].items() for i in v)
        assert len(sc["elements"]) == len(base["elements"]) - 10
        assert not [e for e in sc["elements"] if e["ifc"] == "IfcWall" and e["storey"] in (1, 2)]
        assert len([e for e in sc["elements"] if e["ifc"] == "IfcWall"]) == \
               len([e for e in base["elements"] if e["ifc"] == "IfcWall"]) - 10
        # the targets: the 51 croprule keys on each twin storey, nowhere else; corners = drawing + shift
        with open(REAL_DRAWING, encoding="utf-8") as fh:
            cols = json.load(fh)["columns"]
        n = {}
        for c in cols:
            n[c["cid"]] = n.get(c["cid"], 0) + 1
        want = {(c["cid"] if n[c["cid"]] == 1 else "%s@%d" % (c["cid"], i)): np.asarray(c["corners"], float)
                for i, c in enumerate(cols) if c["cid"] != "K13_1"}
        assert len(want) == 51
        twins = [e for e in sc["elements"] if "target_key" in e]
        assert all(e.get("twin") is True for e in twins) and not [e for e in sc["elements"]
                                                                  if e.get("twin") and "target_key" not in e]
        for k in (1, 2):
            mine = [e for e in twins if e["storey"] == k]
            assert sorted(e["target_key"] for e in mine) == sorted(want), k
            removed = {old[i]["guid"]: old[i] for i in notes["removed"][str(k)]}
            assert sorted(e["guid"] for e in mine) == sorted(removed), k
            for e in mine:
                gap = _corner_gap(_obb_corners(e["obb"]), want[e["target_key"]] + np.array([11.9219, 19.7858]))
                assert gap <= 1e-4, (e["target_key"], gap)
                r = removed[e["guid"]]
                assert (e["role"], e["ifc"], e["z0"], e["z1"]) == (r["role"], r["ifc"], r["z0"], r["z1"]), e
                m = _mesh(geo, e)
                assert len(m) == 36 and _volume(m) > 0
                mc = np.unique(np.round(m[:, 0:2].astype(float), 4), axis=0)
                assert _corner_gap(mc, want[e["target_key"]] + np.array([11.9219, 19.7858])) <= 1e-4
        assert len(twins) == 102 and not [e for e in twins if e["storey"] not in (1, 2)]
        # everything else comes from the BIM unchanged: same fields and the same mesh
        kept = [e for e in sc["elements"] if "target_key" not in e]
        gone = {i for v in notes["removed"].values() for i in v} | {i for v in notes["dropped"].values() for i in v}
        rest = [e for e in base["elements"] if e["id"] not in gone]
        assert len(kept) == len(rest)
        bykey = {(e["storey"], e["role"], e["guid"]): e for e in rest}
        assert len(bykey) == len(rest)
        for e in kept:
            o = bykey[(e["storey"], e["role"], e["guid"])]
            assert {k: v for k, v in e.items() if k not in ("id", "geom")} == \
                   {k: v for k, v in o.items() if k not in ("id", "geom")}, e["guid"]
            assert e["geom"][1] == o["geom"][1]
            assert np.array_equal(_mesh(geo, e), _mesh(bgeo, o)), e["guid"]
        assert [(e["storey"], e["role"], e["guid"]) for e in sc["elements"]] == \
               sorted((e["storey"], e["role"], e["guid"]) for e in sc["elements"])
        assert [e["id"] for e in sc["elements"]] == list(range(len(sc["elements"])))
        assert sc["geometry"]["vertex_count"] == len(geo)
        assert sc["storeys"] == base["storeys"] and sc["frame"] == base["frame"] and sc["start"] == base["start"]


def _main() -> None:
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("PASS", name, flush=True)
    print("%d of %d tests passed" % (len(tests), len(tests)))


if __name__ == "__main__":
    _main()
