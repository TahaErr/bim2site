"""M4 Task 20: the checks of design section 8.10 (m4_checks.py): the LiDAR agreement rule, the page's triangle list of
the LiDAR oracle, the reports (report.md, then report.json, never overwritten), the refusal of a device profile in a
carry-over check, and both groups run on small synthetic runs and tours, each check reporting ok, numbers, limit and
source."""
import json
import math
import os
import shutil

import numpy as np
import pytest

import labels
import m4_checks as MC
import m4_paths
import paths as P
import profiles
import raycast
import sensor_out
import tour_build
import trajectory as T
import test_sensor_out as TS
from conftest import draw_record, import_closure, loaded_on_import, needs_node, write_draw_package
from test_collision import DEFAULT_DRAW
from test_ground_tour import device_case
from test_trajectory import drone_content, robot_content

needs_node_and_scene = pytest.mark.skipif(shutil.which("node") is None
                                          or not os.path.isdir(os.path.join(P.SCENES_DIR, P.SCENE_ID)),
                                          reason="node or the base scene missing")


# ----------------------------------------------------------------------------------------------- the LiDAR rule

def _dirs(el_deg, az_deg):
    el, az = np.radians(el_deg), np.radians(az_deg)
    return np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])


def _sweep(table, hits):
    """A stored sweep of every beam of table: hits maps (channel, column) to (range, element, class, el, az), the
    direction given by el and az (degrees, the beam's own when None)."""
    el_t, az_t = table["elevations_deg"], table["azimuths_deg"]
    n = len(el_t) * len(az_t)
    out = {"points": np.full((n, 3), np.nan, np.float32), "ranges": np.full(n, np.nan), "hit": np.zeros(n, bool),
           "element": np.full(n, -1, np.int64), "cls": np.full(n, -1, np.int32),
           "channel": np.repeat(np.arange(len(el_t)), len(az_t)).astype(np.int32),
           "column": np.tile(np.arange(len(az_t)), len(el_t)).astype(np.int32)}
    for (c, a), (r, element, cls, el, az) in hits.items():
        b = c * len(az_t) + a
        d = _dirs(el_t[c] if el is None else el, az_t[a] if az is None else az)
        out["points"][b] = (d * r).astype(np.float32)
        out["ranges"][b], out["hit"][b], out["element"][b], out["cls"][b] = r, True, element, cls
    return out


def _scan(table, hits):
    """A page scan's kept returns: hits maps (channel, column) to (range, element, class)."""
    beams = sorted(c * len(table["azimuths_deg"]) + a for c, a in hits)
    n = len(table["elevations_deg"]) * len(table["azimuths_deg"])
    by = {c * len(table["azimuths_deg"]) + a: v for (c, a), v in hits.items()}
    return {"beam": np.array(beams, np.int32), "range": np.array([by[b][0] for b in beams], np.float32),
            "element": np.array([by[b][1] for b in beams], np.int64),
            "cls": np.array([by[b][2] for b in beams], np.int32), "beams": n}


def test_lidar_agreement_rule():
    table = {"elevations_deg": [-10.0, 10.0], "azimuths_deg": [-180.0 + 45.0 * k for k in range(8)], "full_turn": True}
    rtx = {(0, 0): (10.0, 7, 3, None, None),          # both hit: element and range agree
           (0, 1): (10.0, 7, 3, None, None),          # both hit: the element agrees, the range does not
           (0, 2): (10.0, 7, 3, None, None),          # both hit: another element of the same class
           (0, 3): (10.0, 7, 3, None, None),          # both hit: another element and class
           (1, 0): (5.0, 9, 1, 10.0, 179.9),          # RTX only, its direction wrapped round to column 0 (-180)
           (1, 5): (5.0, 9, 1, 31.0, None)}           # off its channel by more than half a step: not paired
    page = {(0, 0): (10.01, 7, 3), (0, 1): (10.05, 7, 3), (0, 2): (10.0, 8, 3), (0, 3): (10.0, 9, 1),
            (1, 1): (0.35, 4, 6),                     # the page only, nearer than RTX's 0.4 m
            (1, 2): (5.0, 4, 6)}                      # the page only
    got = MC.lidar_agreement([_sweep(table, rtx)], [_scan(table, page)], table)
    assert got["both"] == 4 and got["element_agree"] == 2 and got["range_within"] == 1 and got["class_agree"] == 3
    assert got["element_share"] == 0.5 and got["range_share"] == 0.5 and got["class_share"] == 0.75
    assert got["rtx_only"] == 1 and got["page_only"] == 2 and got["page_only_near"] == 1 and got["unpaired"] == 1
    assert got["off_stored"] == 0 and got["duplicates"] == 0 and got["sweeps"] == 1
    assert got["sweep_min"]["element_share"] == 0.5
    # a sector of one channel: no wrap and no elevation test; the elevation off the plane is reported
    sector = {"elevations_deg": [0.0], "azimuths_deg": [-135.0, -45.0, 45.0, 135.0], "full_turn": False}
    rtx = {(0, 3): (3.0, 5, 4, 2.0, 179.0), (0, 0): (3.0, 5, 4, None, -134.0)}
    page = {(0, 3): (3.005, 5, 4), (0, 0): (3.0, 5, 4)}
    got = MC.lidar_agreement([_sweep(sector, rtx)], [_scan(sector, page)], sector)
    assert got["both"] == 2 and got["element_share"] == 1.0 and got["range_share"] == 1.0 and got["unpaired"] == 0
    assert abs(got["max_el_off_deg"] - 2.0) < 1e-5
    narrow = {"elevations_deg": [0.0], "azimuths_deg": [-30.0, -10.0, 10.0, 30.0], "full_turn": False}
    rtx = {(0, 0): (3.0, 5, 4, None, 179.0), (0, 1): (3.0, 5, 4, None, 41.0)}    # outside the sector's half steps
    got = MC.lidar_agreement([_sweep(narrow, rtx)], [_scan(narrow, {})], narrow)
    assert got["unpaired"] == 2 and got["both"] == 0 and got["element_share"] is None
    rtx = {(0, 0): (3.0, 5, 4, None, 39.0)}           # stored on column 0, its direction column 3's
    got = MC.lidar_agreement([_sweep(narrow, rtx)], [_scan(narrow, {(0, 3): (3.0, 5, 4)})], narrow)
    assert got["off_stored"] == 1 and got["both"] == 1


def test_lidar_agreement_pools_and_pairs():
    """The mutations a weaker rule would let through: shares pooled over the sweeps (not the mean of each sweep's),
    the join on the beam (not on the position among the returns), half an elevation step, class -1 left out and
    counted, two hits on one beam counted as a duplicate, and no wrap for a sector."""
    table = {"elevations_deg": [-10.0, 10.0], "azimuths_deg": [-180.0 + 45.0 * k for k in range(8)], "full_turn": True}
    a = {(0, 0): (10.0, 1, 3, None, None), (0, 1): (10.0, 1, 3, None, None), (0, 2): (10.0, 1, 3, None, None),
         (0, 3): (10.0, 1, 3, None, None)}
    pa = {(0, 0): (10.0, 1, 3), (0, 1): (10.0, 1, 3), (0, 2): (10.0, 2, 3), (0, 3): (10.0, 2, 3)}
    b = {(0, 0): (10.0, 1, 3, None, None), (0, 2): (10.0, 1, 3, None, None)}
    pb = {(0, 0): (10.0, 1, 3), (0, 1): (4.0, 9, 9), (0, 2): (10.0, 1, 3)}      # a page-only beam between the two
    got = MC.lidar_agreement([_sweep(table, a), _sweep(table, b)], [_scan(table, pa), _scan(table, pb)], table)
    assert got["both"] == 6 and got["element_agree"] == 4 and abs(got["element_share"] - 4 / 6) < 1e-12
    assert got["sweep_min"]["element_share"] == 0.5 and got["page_only"] == 1
    c = {(1, 4): (6.0, 1, 3, 25.0, None),             # 0.75 of an elevation step above its channel: not paired
         (1, 5): (6.0, 1, -1, None, None),            # a hit without a prim: left out and counted
         (1, 6): (6.0, 1, 3, None, None), (1, 7): (6.0, 1, 3, None, -180.0 + 45.0 * 6 + 1.0)}   # both on beam 6
    got = MC.lidar_agreement([_sweep(table, c)], [_scan(table, {(1, 6): (6.0, 1, 3)})], table)
    assert got["unpaired"] == 1 and got["class_minus_one"] == 1 and got["duplicates"] == 1 and got["off_stored"] == 1
    assert got["rtx_hits"] == 3
    sector = {"elevations_deg": [0.0], "azimuths_deg": [160.0, 175.0], "full_turn": False}
    got = MC.lidar_agreement([_sweep(sector, {(0, 1): (3.0, 5, 4, None, -178.0)})], [_scan(sector, {})], sector)
    assert got["unpaired"] == 1                       # -178 deg lies 7 deg from 175 only round the wrap


def test_lidar_breakdowns():
    """The element disagreements counted by RTX's and the page's class and by the frame of the sweep (k_of_beam)."""
    table = {"elevations_deg": [-10.0, 10.0], "azimuths_deg": [-180.0 + 45.0 * k for k in range(8)], "full_turn": True}
    rtx = {(0, 0): (10.0, 1, 2, None, None), (0, 1): (10.0, 1, 2, None, None), (0, 5): (10.0, 7, 3, None, None)}
    page = {(0, 0): (10.0, 4, 1), (0, 1): (10.0, 4, 1), (0, 5): (10.0, 7, 3)}
    k = np.array([0, 0, 0, 0, 1, 1, 1, 1] * 2)          # the frame of each beam (channel-major): columns 4 to 7 later
    got = MC.lidar_agreement([_sweep(table, rtx)], [_scan(table, page)], table, k_of_beam=k)
    assert got["element_disagree_by_class"] == {"2>1": 2}
    assert got["element_disagree_by_frame"] == {"0": 2} and got["both_by_frame"] == {"0": 2, "1": 1}


def test_scan_pose_and_held_poses():
    th = 2.0
    pose = MC._scan_pose([1.0, 2.0, 0.25, math.cos(th / 2), 0.0, 0.0, math.sin(th / 2)])
    assert abs(pose["yaw"] - th) < 1e-12 and (pose["x"], pose["y"], pose["z"], pose["pitch"]) == (1.0, 2.0, 0.25, 0.0)
    with pytest.raises(ValueError):
        MC._scan_pose([1.0, 2.0, 0.25, 0.99, 0.1, 0.0, 0.0])
    rows = np.array([[0.0, 0, 0, 1, 0, 0, 0]] * 3 + [[5.0, 1, 0, math.cos(0.5), 0, 0, math.sin(0.5)]] * 3)
    got = MC._held_poses({"s_pose": rows}, "s", 2, 3)
    assert np.array_equal(got[0], rows[0]) and np.array_equal(got[1], rows[3])
    bad = rows.copy()
    bad[4, 0] = 5.5
    with pytest.raises(ValueError):
        MC._held_poses({"s_pose": bad}, "s", 2, 3)


def test_page_ground():
    """app.js makeGround: a 700 m square at min(0, the first floor top) - 0.05 (0 for a missing floor top) about the
    plan centre of the bounds, as two triangles."""
    for top, z in ((0.0, -0.05), (0.5, -0.05), (-1.2, -1.25), (None, -0.05)):
        meta = {"storeys": [{"index": 0} if top is None else {"index": 0, "floor_top": top}],
                "bounds": {"min": [0.0, -2.0, 0.0], "max": [10.0, 6.0, 9.0]}}
        tris = MC.page_ground(meta)
        assert tris.shape == (2, 3, 3) and np.all(tris[:, :, 2] == z), top
        pts = tris.reshape(-1, 3)[:, :2]
        assert np.allclose(pts.min(axis=0), [5.0 - 350, 2.0 - 350]) and np.allclose(pts.max(axis=0), [355.0, 352.0])
    assert MC.page_ground({"storeys": [], "bounds": {"min": [0, 0, 0], "max": [1, 1, 1]}})[0, 0, 2] == -0.05


# ------------------------------------------------------------------------------------------ the page's soup

def _deck_package(tmp_path):
    return write_draw_package(str(tmp_path / "pkg"))


def test_scan_oracle_soup(tmp_path):
    pkg = _deck_package(tmp_path)
    meshes_all = raycast.SceneMeshes(pkg, draw_record(["concrete", "concrete"])["scene_draw"])
    by_id = {el.id: el for el in meshes_all.elements}
    # bodies (both storeys concrete): columns, walls and beams 2 mm lower, slabs as drawn, each with its class
    soup = MC.page_soup(pkg, draw_record(["concrete", "concrete"])["scene_draw"])
    pos, element, cls, kind = soup["positions"], soup["element"], soup["cls"], soup["kind"]
    assert pos.dtype == np.float32 and pos.shape == (len(element), 9) and element.dtype == np.int32
    assert cls.dtype == np.int32 and len(cls) == len(element) == len(kind)
    for eid, el in by_id.items():
        sel = (kind == MC.KIND_BODY) & (element == eid)
        ref = meshes_all.tri[(meshes_all.tri_id == eid)
                             & (meshes_all.tri_cls == labels.CODE[labels.class_of_role(el.role)])]
        z = pos[sel].reshape(-1, 3, 3)[:, :, 2]
        dz = -0.002 if el.role in ("column", "wall", "beam") else 0.0
        assert sel.any() and np.array_equal(z, (ref[:, :, 2] + dz).astype(np.float32)), el.role
        assert np.array_equal(pos[sel].reshape(-1, 3, 3)[:, :, :2], ref[:, :, :2].astype(np.float32)), el.role
        assert np.all(cls[sel] == labels.CODE[labels.class_of_role(el.role)])
    assert {by_id[e].role for e in set(element[kind == MC.KIND_BODY].tolist())} == {"column", "wall", "beam", "slab"}
    # the deck under the storey above (storey 0 formwork_deck): the panels of the columns and walls, the deck, props
    draw = draw_record(["formwork_deck", "concrete"])["scene_draw"]
    soup = MC.page_soup(pkg, draw)
    pos, element, cls, kind = soup["positions"], soup["element"], soup["cls"], soup["kind"]
    # parts: the columns' and walls' panels 2 mm lower, the deck's panels and the kickers, props and clutter not
    panel = labels.CODE["panel"]
    vertical = (kind == MC.KIND_PART) & (cls == panel)
    deck = kind == MC.KIND_DECK
    assert vertical.any() and deck.any() and np.all(cls[deck] == panel)
    assert np.all(soup["dz"][vertical] == np.float32(-0.002)) and np.all(soup["dz"][deck] == 0)
    assert np.all(soup["dz"][(kind == MC.KIND_PART) & (cls != panel)] == 0)
    props = kind == MC.KIND_PROP
    assert props.any() and np.all(cls[props] == labels.CODE["prop"]) and np.all(soup["dz"][props] == 0)
    assert np.all(element[props] >= len(by_id))
    # the ground: two triangles 700 m wide at min(0, the first floor top) - 0.05, about the plan centre
    g = kind == MC.KIND_GROUND
    assert g.sum() == 2 and np.all(element[g] == -1) and np.all(cls[g] == labels.CODE["ground"])
    gz = pos[g].reshape(-1, 3, 3)
    assert np.all(gz[:, :, 2] == np.float32(-0.05))
    ext = np.concatenate(gz)[:, :2]
    assert np.allclose(ext.max(axis=0) - ext.min(axis=0), 700.0)
    assert np.allclose(ext.mean(axis=0), [2.4, 1.8], atol=1e-4)
    # no vehicle: every triangle is a body's, a part's, a prop's, a clutter part's or the ground's, as many as the
    # scene's draw gives (SceneMeshes draws the same bodies, parts and props)
    known = set(by_id) | set(element[props].tolist()) | set(element[kind == MC.KIND_CLUTTER].tolist()) | {-1}
    assert set(element.tolist()) <= known
    assert set(np.unique(kind).tolist()) <= set(MC.KINDS)
    meshes = raycast.SceneMeshes(pkg, draw)
    assert not (kind == MC.KIND_CLUTTER).any() and len(element) == len(meshes.tri)   # this draw places no clutter


def test_scan_oracle_soup_clutter_cylinders(tmp_path):
    """The page's clutter: boxes as the unit box, cylinders as the 8-sided unit bar under the page's instance matrices
    (upright: yaw, then the scale (sx, sz, sy); lying: yaw, a quarter turn about three.js's z, scale (sz, sx, sy))."""
    from conftest import site_draw, write_site_package
    pkg = write_site_package(str(tmp_path / "site"))
    draw = site_draw("site")["scene_draw"]
    soup = MC.page_soup(pkg, draw)
    kind, element = soup["kind"], soup["element"]
    clutter = kind == MC.KIND_CLUTTER
    assert clutter.any() and np.all(soup["dz"][clutter] == 0)
    for part in soup["clutter_parts"]:
        sel = soup["part_index"] == part["index"]
        want = 12 if part["shape"] == "box" else 32
        assert sel.sum() == want, part
        p = soup["positions"][sel].reshape(-1, 3).astype(np.float64)
        if part["shape"] != "box" and part["axis"] == "z":     # an upright bar: its axis is vertical, its height sz
            assert abs(p[:, 2].max() - p[:, 2].min() - part["sz"]) <= 1e-5
            r = np.hypot(p[:, 0] - part["cx"], p[:, 1] - part["cy"])
            assert r.max() <= max(part["sx"], part["sy"]) / 2 + 1e-5
        if part["shape"] != "box" and part["axis"] == "u":     # a lying bar: its length sx along (cos yaw, sin yaw)
            u = np.array([math.cos(part["yaw"]), math.sin(part["yaw"]), 0.0])
            along = (p - [part["cx"], part["cy"], part["cz"]]) @ u
            assert abs(along.max() - along.min() - part["sx"]) <= 1e-5
    assert any(pt["shape"] != "box" and pt["axis"] == "u" for pt in soup["clutter_parts"])
    assert any(pt["shape"] != "box" and pt["axis"] == "z" for pt in soup["clutter_parts"])
    # the counts: 12 per box and 32 per bar, every clutter part once; bodies as SceneMeshes draws them
    n_parts = sum(12 if pt["shape"] == "box" else 32 for pt in soup["clutter_parts"])
    assert clutter.sum() == n_parts
    meshes = raycast.SceneMeshes(pkg, draw)
    bodies = sum(int(((meshes.tri_id == el.id) & (meshes.tri_cls == labels.CODE[labels.class_of_role(el.role)])).sum())
                 for el in meshes.elements)
    assert bodies > 0 and (kind == MC.KIND_BODY).sum() == bodies
    # a turned upright bar: its corners lie at theta_k + yaw - 90 deg about its axis (the unit bar's theta_k = k 45 deg)
    turned = [pt for pt in soup["clutter_parts"] if pt["shape"] != "box" and pt["axis"] == "z"
              and abs(math.remainder(pt["yaw"], math.pi / 4)) > 0.05 and abs(pt["sx"] - pt["sy"]) < 1e-9]
    assert turned
    for pt in turned[:5]:
        p = soup["positions"][soup["part_index"] == pt["index"]].reshape(-1, 3).astype(np.float64)
        rim = np.hypot(p[:, 0] - pt["cx"], p[:, 1] - pt["cy"]) > pt["sx"] / 4
        ang = np.arctan2(p[rim, 1] - pt["cy"], p[rim, 0] - pt["cx"]) - (pt["yaw"] - math.pi / 2)
        off = np.abs(np.remainder(ang + math.pi / 8, math.pi / 4) - math.pi / 8)
        assert off.max() < 1e-4, pt


@needs_node
def test_scan_oracle_reads_the_soup(tmp_path, monkeypatch):
    """The oracle's scan on the soup: every kept return names its triangle, whose element and class it takes, at the
    range of a Python cast on the same float32 triangles; a vehicle at the pose would have added nothing."""
    pkg = _deck_package(tmp_path)
    draw = draw_record(["concrete", "concrete"])["scene_draw"]
    soup = MC.page_soup(pkg, draw)
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "out"))
    runner = MC.Oracle(str(tmp_path / "out" / "oracle"))
    pose = [2.4, 1.8, 1.0, 1.0, 0.0, 0.0, 0.0]
    got = MC.page_scan(soup, "ugv_3d", [pose], runner)[0]
    assert got["beams"] == 16 * 900 and got["count"] > 1000
    tri = got["tri"]
    assert np.array_equal(got["element"], soup["element"][tri]) and np.array_equal(got["cls"], soup["cls"][tri])
    table = MC.page_table("ugv_3d", runner)
    d = MC.beam_dirs(table)[got["beam"]]
    tris = soup["positions"].astype(np.float64).reshape(-1, 3, 3)
    for k in range(0, got["count"], max(1, got["count"] // 40)):
        t, i = _cast(np.array(pose[:3]), d[k], tris)
        assert abs(t - float(got["range"][k])) <= 1e-4 and soup["element"][i] == got["element"][k]


def _cast(o, d, tris):
    """The nearest hit (t, triangle) of the ray o + t d, t > 0, with any face of tris (Moller and Trumbore)."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    e1, e2 = b - a, c - a
    p = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = o - a
    u = np.einsum("ij,ij->i", s, p) * inv
    q = np.cross(s, e1)
    v = (q @ d) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
    t = np.where(hit, t, np.inf)
    i = int(np.argmin(t))
    return float(t[i]), i


# ------------------------------------------------------------------------------------------------- the reports

def test_reports_written_last(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "out"))
    order = []
    real = P.write_new
    monkeypatch.setattr(P, "write_new", lambda path, data: (order.append(os.path.basename(path)), real(path, data)))
    source = "M4 design 8.10; plan Task 20; Borenstein and Feng (1996), the square test of a robot's odometry"

    def good(src):
        order.append("good")
        return [MC.check("a good check", True, {"n": 1, "share": 0.98765432}, {"equal": "bitwise"}, "design 8.10")]

    def reported(src):
        order.append("reported")
        return [MC.check("a reported number", None, {"e_max_m": 1.23456789, "ends": {"cw": 1}}, None, source)]

    monkeypatch.setitem(MC.CHECKS, "validation", (good, reported))
    rec = MC.run_group("validation", MC.Sources())
    assert order[-2:] == ["report.md", "report.json"] and order.index("reported") < order.index("report.md")
    folder = m4_paths.m4_folder("checks", "validation")
    with open(os.path.join(folder, "report.json"), encoding="utf-8") as f:
        assert json.load(f) == json.loads(json.dumps(rec))
    assert [c["result"] for c in rec["checks"]] == ["pass", "reported"]
    md = open(os.path.join(folder, "report.md"), encoding="utf-8").read()
    head = md.splitlines()[0]
    assert head.startswith("# ") and ":" not in head and "validation" in head
    assert "a good check" in md and source in md and "1.23457" in md and "0.987654" in md and "none" in md
    assert "null" not in md and "\u2014" not in md and "\u2013" not in md
    assert "1 check passed" in md and "1 number was reported" in md and "report.json" in md
    before = {n: os.path.getmtime(os.path.join(folder, n)) for n in os.listdir(folder)}
    with pytest.raises(SystemExit):
        MC.run_group("validation", MC.Sources())
    assert {n: os.path.getmtime(os.path.join(folder, n)) for n in os.listdir(folder)} == before

    def broken(src):
        raise RuntimeError("an input is missing")

    monkeypatch.setitem(MC.CHECKS, "carry_over", (broken,))
    rec = MC.run_group("carry_over", MC.Sources())
    assert rec["checks"][0]["ok"] is False and "an input is missing" in rec["checks"][0]["numbers"]["error"]


def test_main_log_line(tmp_path, monkeypatch):
    """The CLI's LOG.md line: the group and each check's result in words, no tour stem, draw code or dash."""
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "out"))
    lines = []
    monkeypatch.setattr(P, "log_line", lambda text: lines.append(text))

    def good(src):
        return [MC.check("the IMU of the robot's device tour without noise", True, {}, {"max": 1}, "s")]

    monkeypatch.setitem(MC.CHECKS, "validation", (good,))
    assert MC.main(["--group", "validation"]) == 0
    assert len(lines) == 1 and "validation group" in lines[0] and "1 passed" in lines[0]
    assert "robot's device tour" in lines[0]
    for code in ("robot_device", "drone_browser", "c040", "_d02", "\u2014", "\u2013"):
        assert code not in lines[0], code


def test_check_record():
    c = MC.check("x", True, {"n": 3}, {"max": 4}, "the plan")
    assert c == {"name": "x", "ok": True, "numbers": {"n": 3}, "limit": {"max": 4}, "source": "the plan",
                 "result": "pass"}
    assert MC.check("y", None, {}, None, "s")["result"] == "reported"
    assert MC.check("z", False, {}, {"max": 4}, "s")["result"] == "FAIL"
    with pytest.raises(ValueError):
        MC.check("w", True, {}, None, "s")                # a reported number carries ok None
    with pytest.raises(ValueError):
        MC.check("v", None, {}, {"max": 1}, "s")          # a check with a limit passes or fails


def test_m4_checks_imports():
    assert loaded_on_import("m4_checks", ["isaacsim", "omni", "carb", "pxr"]) == []
    assert len(MC.CODE_FILES) == len(set(MC.CODE_FILES)) and set(MC.CODE_FILES) == import_closure("m4_checks.py")


# ------------------------------------------------------------------------------------- carry-over and devices

class DeviceSources(MC.Sources):
    """Every tour of the device profile: each carry-over check must refuse it before any work."""

    def tour(self, name):
        if name.startswith("drone"):
            return drone_content()
        return robot_content("device")


def test_carry_over_refuses_device(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx"))
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "out"))
    for fn in MC.CHECKS["carry_over"]:
        with pytest.raises(ValueError, match="takes a tour of the browser profile"):
            fn(DeviceSources())


def test_run_folders_leave_out_kept_runs(tmp_path, monkeypatch):
    """The run list holds the runs whose folder is named <pass>-<mode>; a run kept aside under a time suffix (with or
    without its run.json) is listed apart, so that no check counts or names it."""
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx"))
    for name in ("flat-moving", "flat-moving.20261211-1403", "flat-repeat.20261211-0912", "colour-static"):
        folder = m4_paths.m4_folder("tour_runs", "full", "robot_device") + os.sep + name
        os.makedirs(folder)
        if name != "flat-repeat.20261211-0912":
            P.write_new(os.path.join(folder, "run.json"), P.json_bytes({"tour": "robot_device"}))
    src = MC.Sources()
    assert [os.path.basename(f) for f in src.run_folders()] == ["colour-static", "flat-moving"]
    assert sorted(os.path.basename(f) for f in src.kept_folders()) == ["flat-moving.20261211-1403",
                                                                       "flat-repeat.20261211-0912"]


class RebuildSources(MC.Sources):
    """The four tours in memory, the drone's browser tour failing to rebuild."""

    def __init__(self):
        super().__init__()
        self.contents = {"robot_device": robot_content("device"), "robot_browser": robot_content("browser"),
                         "drone_device": drone_content(),
                         "drone_browser": drone_content(prof=profiles.profile("drone", "browser"))}

    def _all(self, name):
        c = self.contents[name]
        prof = profiles.profile(c["meta"]["vehicle"], c["meta"]["profile"]["kind"])
        return {"trajectory": c, **tour_build.records(c, prof, int(c["meta"]["seed"]))}

    def rebuild(self, name):
        if name == "drone_browser":
            raise OSError("the dataset cannot be read")
        return self._all(name)

    def tour_files(self, name):
        rec = self._all(name)
        out = dict(zip((f"{name}.npz", f"{name}.json"), T.content_bytes(rec["trajectory"])))
        for r in tour_build.RECORDS:
            out.update(zip((f"{name}_{r}.npz", f"{name}_{r}.json"), tour_build.record_bytes(rec[r])))
        return out


def test_rows_fail_alone():
    """A check of several rows gives a FAIL with its error for the row that raises and keeps the other rows."""
    rows = MC.check_tours_rebuilt(RebuildSources())
    assert [r["result"] for r in rows] == ["pass", "pass", "pass", "FAIL"]
    assert "the dataset cannot be read" in rows[3]["numbers"]["error"] and "drone's browser tour" in rows[3]["name"]


# ------------------------------------------------------------------------------------------ both groups, small

FX_DRAW = {"path_value": {TS.GROUND: 0, TS.WALL: 6, TS.SLAB: 3}}
FX_IDS = {6: {"element": 5, "role": "wall", "state": "concrete"}, 3: {"element": 2, "role": "slab", "state": "concrete"}}
FX_SCENE_DRAW = {"seeds": DEFAULT_DRAW["seeds"], "requested": DEFAULT_DRAW["requested"], "mixed": DEFAULT_DRAW["mixed"],
                 "clutter_density": DEFAULT_DRAW["clutter_density"]}
FX_RUNS = (("full", "robot_device", "flat-moving"), ("full", "robot_device", "flat-static"),
           ("full", "robot_device", "flat-repeat"), ("full", "robot_device", "colour-moving"),
           ("full", "robot_device", "colour-repeat"), ("carryover", "robot_browser", "flat-hold"),
           ("carryover", "drone_browser", "flat-hold"), ("carryover", "drone_browser", "colour-static"),
           ("full", "drone_device", "flat-moving"), ("full", "drone_device", "colour-moving"))
FX_TIE_RUNS = (("full", "robot_device", "tie-moving"), ("full", "robot_device", "tie-static"),
               ("full", "robot_device", "tie-repeat"), ("carryover", "robot_browser", "tie-hold"),
               ("carryover", "drone_browser", "tie-hold"), ("full", "drone_device", "tie-moving"))
HOLD_POSES = {"ugv_2d": [2.0, 1.8, 0.25, 1.0, 0.0, 0.0, 0.0], "ugv_3d": [2.0, 1.8, 0.75, 1.0, 0.0, 0.0, 0.0]}


class FixtureSources(MC.Sources):
    """Small synthetic runs and tours for every check: the test's tmp folders, the real base scene for the browser
    world, the synthetic draw package for the page's soup, and node for the oracles. differ changes one input of
    several checks (test_run_group_finds_differences)."""
    n_queries, n_steps, n_noise_draws, n_d455_frames = 30, 60, 3, 2
    lidar_runs = (("robot_browser", ("ugv_2d", "ugv_3d")),)
    run_tours = ("robot_device",)
    repeat_samples = 2
    planned_runs = FX_RUNS
    planned_tie_runs = FX_TIE_RUNS

    def __init__(self, root, differ=False):
        super().__init__()
        self.root, self.differ = root, differ
        self.asked = []
        self.contents = {"robot_device": robot_content("device"), "robot_browser": robot_content("browser"),
                         "drone_device": drone_content(),
                         "drone_browser": drone_content(prof=profiles.profile("drone", "browser"))}
        for c in self.contents.values():
            c["meta"]["scene_draw"] = dict(FX_SCENE_DRAW)
        self.soup_package = write_draw_package(os.path.join(root, "pkg"))

    def tour(self, name):
        self.asked.append(name)
        return self.contents[name]

    def _records(self, name):
        c = self.contents[name]
        prof = profiles.profile(c["meta"]["vehicle"], c["meta"]["profile"]["kind"])
        return tour_build.records(c, prof, int(c["meta"]["seed"]))

    def record(self, name, kind):
        return self._records(name)[kind]

    def rebuild(self, name):
        return {"trajectory": self.contents[name], **self._records(name)}

    def tour_files(self, name):
        rec = self._records(name)
        out = dict(zip((f"{name}.npz", f"{name}.json"), T.content_bytes(self.contents[name])))
        for r in tour_build.RECORDS:
            out.update(zip((f"{name}_{r}.npz", f"{name}_{r}.json"), tour_build.record_bytes(rec[r])))
        if self.differ and name == "robot_device":
            out[f"{name}.json"] = out[f"{name}.json"] + b" "
        return out

    def tracker_inputs(self, content):
        return device_case()

    def soup(self, scene_draw):
        return MC.page_soup(self.soup_package, draw_record(["concrete", "concrete"])["scene_draw"])

    def draw(self, dataset, draw, variant):
        return FX_DRAW

    def m3_folder(self, dataset, variant):
        return os.path.join(self.root, "m3raw", variant)

    def m3_report(self, dataset, variant):
        return [{"key": f"c040_f{10 + k:04d}", "passes": True, "fails_on": []} for k in range(3)]

    def probe(self):
        return {"files": {}}, os.path.join(self.root, "probe")

    def addendum(self):
        return {"sha256": "0" * 64, "record_sha256": MC.replay.PROBE_SHA256}


def _write(folder, name, data):
    os.makedirs(os.path.join(folder, os.path.dirname(name)) or folder, exist_ok=True)
    P.write_new(os.path.join(folder, name), data)


def _hold_run(src):
    """The robot's browser tour's hold run with two sweeps of its 2D and 3D LiDARs, stored as the page scans them (the
    shares are 1 by construction, or 0 with differ: the plumbing; the rule is test_lidar_agreement_rule's), and its tie
    run, equal to it but on every fifth hit of each sweep, which it gives to another element at the same range (so
    that the data's labels after the tie rule agree with the page on about 80 % of the beams)."""
    for pass_ in ("tie", "flat"):
        _hold_run_of(src, pass_)


def _hold_run_of(src, pass_):
    folder = src.run("carryover", "robot_browser", f"{pass_}-hold")
    soup = src.soup(None)
    frames = {"t_start": np.arange(12) / 60, "t_end": (np.arange(12) + 1) / 60, "drain": np.zeros(12, bool),
              "timeline_t": (np.arange(12) + 1) / 60}
    for s, pose in HOLD_POSES.items():
        scans = MC.page_scan(soup, s, [pose, pose], src.oracle())
        table = MC.page_table(s, src.oracle())
        dirs = MC.beam_dirs(table)
        n, ncol = len(dirs), len(table["azimuths_deg"])
        for i, sc in enumerate(scans):
            hit = np.zeros(n, bool)
            hit[sc["beam"]] = True
            rng = np.full(n, np.nan)
            rng[sc["beam"]] = sc["range"].astype(np.float64)
            el = np.full(n, -1, np.int64)
            el[sc["beam"]] = sc["element"] + (1000 if src.differ else 0)
            if pass_ == "tie":
                el[np.asarray(sc["beam"])[::5]] += 500
            cl = np.full(n, -1, np.int32)
            cl[sc["beam"]] = sc["cls"]
            arrays = {"points": (dirs * rng[:, None]).astype(np.float32), "ranges": rng,
                      "channel": (np.arange(n) // ncol).astype(np.int32),
                      "column": (np.arange(n) % ncol).astype(np.int32), "time_offset_s": np.zeros(n),
                      "cos_incidence": np.where(hit, 0.9, np.nan), "element": el, "cls": cl, "hit": hit}
            _write(folder, f"lidar/{s}/{i}.npz", P.npz_bytes(**arrays))
        frames[f"{s}_t_pose"] = np.zeros(12)
        frames[f"{s}_pose"] = np.array([pose] * 12)
    _write(folder, "frames.npz", P.npz_bytes(**frames))
    _write(folder, "run.json", P.json_bytes({"tour": "robot_browser", "variant": "carryover", "pass": pass_,
                                             "mode": "hold", "dataset": "gercekci-v2", "draw": "c040_d02",
                                             "samples": 0, "d455": 0, "sweeps": {"ugv_2d": 2, "ugv_3d": 2},
                                             "frames": 12, "step_hz": 60, "placement": "held_pose",
                                             "trajectory": src.tour_hashes("robot_browser")}))


def _stored_pose_runs(src, variant="carryover", tour="drone_browser", colour="static", flat="hold", os0=False,
                      coplanar=False):
    """A drone tour at each stored pose: a colour and a flat frame and M3's frame of the variant, equal; with os0 the
    flat run also holds two OS0-32 sweeps (test_sensor_out's synthetic wall) placed with the frames' poses. Its tie
    run equals the flat run, or with coplanar shows the slab on row 4, 0.4 mm farther than the flat frame's wall, as
    the colour frames and M3's frames do (the colour image's own labels then differ from the flat run's on row 4 and
    agree with the data's)."""
    goals = src.tour(tour)["meta"]["goals"]
    sem = np.zeros((TS.H, TS.W), np.uint32)
    sem[4:] = 1
    depth = np.full((TS.H, TS.W), 3.0, np.float32)
    maps = {"semantic": {"0": {"class": "BACKGROUND"}, "1": {"class": "wall"}, "2": {"class": "slab"}},
            "instance": {"0": "BACKGROUND", "1": TS.WALL, "2": TS.SLAB}}
    tsem, tdepth = sem.copy(), depth.copy()
    if coplanar:
        tsem[4] = 2
        tdepth[4] = 3.0004
    tie_npz = P.npz_bytes(sem=tsem, inst=tsem.copy(), depth=tdepth)
    raw = P.npz_bytes(rgba=np.zeros((TS.H, TS.W, 4), np.uint8), sem=tsem, inst=tsem.copy(), depth=depth)
    hdr = P.npy_bytes(np.full((TS.H, TS.W, 4), 0.5, np.float16))
    cfolder = src.run(variant, tour, f"colour-{colour}")
    ffolder = src.run(variant, tour, f"flat-{flat}")
    tfolder = src.run(variant, tour, f"tie-{flat}")
    for k, goal in enumerate(goals):
        meta = {"key": str(k), "index": k, "t": goal["arrival_t"], "capture_t": goal["arrival_t"],
                "pose": goal["pose"], "exposure": None, "sun": TS.SUN}
        m3 = os.path.join(src.m3_folder("gercekci-v2", variant), f"c040_f{10 + k:04d}")
        for folder in (os.path.join(cfolder, "camera", str(k)), m3):
            _write(folder, "raw.npz", raw)
            _write(folder, "hdr.npy", hdr)
            _write(folder, "labels.json", P.json_bytes(maps))
            _write(folder, "meta.json", P.json_bytes(meta))
        _write(m3, "depth_flat.npy", P.npy_bytes(depth))
        for folder, pass_ in ((ffolder, "flat"), (tfolder, "tie")):
            cam = os.path.join(folder, "camera", str(k))
            _write(cam, "labels.npz", P.npz_bytes(sem=sem, inst=sem.copy(), depth=depth) if pass_ == "flat"
                   else tie_npz)
            _write(cam, "labels.json", P.json_bytes(maps))
            _write(cam, f"{pass_}.json", P.json_bytes(meta))
    lidar = {}
    if os0:
        for folder in (ffolder, tfolder):
            for i in range(2):
                _write(folder, f"lidar/os0_32/{i}.npz", P.npz_bytes(**TS.sweep_file("os0_32", i)))
            _write(folder, "frames.npz", P.npz_bytes(
                t_start=np.arange(10) / 50, t_end=(np.arange(10) + 1) / 50, drain=np.zeros(10, bool),
                timeline_t=(np.arange(10) + 1) / 50, os0_32_t_pose=np.arange(10) / 50,
                os0_32_pose=np.array([[0.1 * f, 0.0, 4.5, 1.0, 0.0, 0.0, 0.0] for f in range(10)])))
        lidar = {"sweeps": {"os0_32": 2}, "frames": 10, "step_hz": 50, "placement": "frame_pose"}
    for folder, pass_, mode in ((tfolder, "tie", flat), (ffolder, "flat", flat), (cfolder, "colour", colour)):
        rec = {"tour": tour, "variant": variant, "pass": pass_, "mode": mode, "dataset": "gercekci-v2",
               "draw": "c040_d02", "samples": len(goals), "d455": 0, "sweeps": {}, "frames": 0, "step_hz": None,
               "placement": None, "trajectory": src.tour_hashes(tour)}
        if pass_ in ("flat", "tie"):
            rec.update(lidar)
        _write(folder, "run.json", P.json_bytes(rec))
        if pass_ != "tie":
            sensor_out.run(folder, content=TS.content(), draw=FX_DRAW, ids=FX_IDS, pose_at=TS.pose_at)


def _device_runs(src, monkeypatch):
    """The robot's device tour's flat and colour runs (moving 3 samples, static 3, repeat the first 2) and their sensor
    outputs, through test_sensor_out's synthetic runs with the LMS111 and the VLP-16 (so that the point map is
    rebuilt); with differ the static run is shifted and the colour repeat run is brighter."""
    monkeypatch.setattr(TS, "VARIANT", "full")
    monkeypatch.setattr(TS, "TOUR", "robot_device")
    monkeypatch.setattr(TS, "LIDARS", {"lms111": 25.0, "vlp16": 10.0})
    shift = 0.5 if src.differ else 0.0
    made = {"trajectory": src.tour_hashes("robot_device")}
    runs = {"flat-moving": TS.write_run("flat", "moving", extra=made),
            "flat-static": TS.write_run("flat", "static", pose_shift=shift, extra=made),
            "flat-repeat": TS.write_run("flat", "repeat", n=2, extra=made),
            "colour-moving": TS.write_run("colour", "moving", extra=made),
            "colour-repeat": TS.write_run("colour", "repeat", n=2, hdr=5.0 if src.differ else 0.5, extra=made)}
    content = TS.content(sweeps={"lms111": 5, "vlp16": 2})
    for name in ("flat-moving", "flat-static", "flat-repeat", "colour-moving", "colour-repeat"):
        sensor_out.run(runs[name], content=content, draw=FX_DRAW, ids=FX_IDS, pose_at=TS.pose_at)
    return runs


def write_fixture_inputs(src, monkeypatch):
    """Every synthetic input of the fixture's checks: the runs and their outputs, the probe files and M3's frames."""
    _device_runs(src, monkeypatch)
    _hold_run(src)
    sensor_out.run(src.run("carryover", "robot_browser", "flat-hold"), content=TS.content(), draw=FX_DRAW, ids=FX_IDS,
                   pose_at=TS.pose_at)
    _stored_pose_runs(src, coplanar=True)
    _stored_pose_runs(src, "full", "drone_device", "moving", "moving", os0=True)
    probe = os.path.join(src.root, "probe")
    rng = np.random.default_rng(4)
    for s in ("vlp16", "lms111", "os0_32"):
        n = 1200
        r = np.full(n, 5.0)
        d = rng.normal(size=(n, 3))
        d /= np.linalg.norm(d, axis=1)[:, None]
        _write(probe, f"lidar_{s}.npz", P.npz_bytes(
            points=(d * r[:, None]).astype(np.float32), ranges=r, channel=np.zeros(n, np.int32),
            column=np.arange(n, dtype=np.int32), time_offset_s=np.zeros(n), cos_incidence=np.full(n, 0.9),
            element=np.ones(n, np.int64), cls=np.full(n, 4, np.int32), hit=np.ones(n, bool)))
    _write(probe, "d455_depth.npy", P.npy_bytes(np.full((720, 1280), 4.0, np.float32)))


@pytest.fixture
def fixture_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx"))
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "out"))
    return tmp_path


def _run_groups(src):
    results = {}
    for group in MC.GROUPS:
        asked = len(src.asked)
        rec = MC.run_group(group, src)
        assert rec["group"] == group and len(rec["checks"]) >= len(MC.CHECKS[group])
        if group == "carry_over":
            assert {t for t in src.asked[asked:]} <= {"robot_browser", "drone_browser"}, src.asked[asked:]
        for c in rec["checks"]:
            assert set(c) == {"name", "ok", "numbers", "limit", "source", "result"}, c
            assert isinstance(c["numbers"], dict) and c["source"] and "error" not in c["numbers"], c
            assert (c["ok"] is None) == (c["limit"] is None), c
            results[c["name"]] = c
        assert os.path.isfile(os.path.join(m4_paths.m4_folder("checks", group), "report.json"))
    return results


@needs_node_and_scene
def test_run_group_on_fixtures(fixture_paths, monkeypatch):
    src = FixtureSources(str(fixture_paths))
    write_fixture_inputs(src, monkeypatch)
    results = _run_groups(src)
    failed = sorted(name for name, c in results.items() if c["result"] == "FAIL")
    assert failed == [], failed
    lidar = [c for name, c in results.items() if "lidar.js scan" in name and c["ok"] is not None]
    assert len(lidar) == 2 and all(c["numbers"]["both"] > 0 for c in lidar)
    # the M4 addendum (12 Dec 2026): the tie runs under rows of their own with the flat runs' rules, the existing rows
    # on the runs they read before, and the tie rule's effect reported
    for name in ("the moving against the static tie run of the robot's device tour",
                 "the tie repeat run of the robot's device tour against the moving run's first samples",
                 "every tie run is named, with its run.json's sha256, by the outputs of its flat run",
                 "the data's camera labels among the sensor outputs of the repeat runs of the robot's device tour "
                 "against those of the same samples"):
        assert results[name]["result"] == "pass", name
    for s in ("the VLP-16", "the LMS111", "the OS0-32"):
        old, new = (results[f"every stored sweep of {s} against its beam table"],
                    results[f"every stored sweep of {s} in the tie runs against its beam table"])
        assert old["result"] == new["result"] == "pass" and old["numbers"]["sweeps"] == new["numbers"]["sweeps"] > 0
        assert not any("/tie-" in r for r in old["numbers"]["runs"]) and all("/tie-" in r for r in new["numbers"]["runs"])
    outputs = results["every tour run has its sensor outputs with the seeds of every stream it draws"]
    assert outputs["numbers"]["planned"] == len(FX_RUNS) and "tie_runs" not in outputs["limit"]
    assert not any("/tie-" in r["run"] for r in outputs["numbers"]["rows"])
    named = results["every tie run is named, with its run.json's sha256, by the outputs of its flat run"]["numbers"]
    assert named["planned"] == len(FX_TIE_RUNS) and len(named["rows"]) == 6 and all(r["named_by_flat_run"]
                                                                                     for r in named["rows"])
    tied = {name: c for name, c in results.items() if "after the tie rule against lidar.js scan" in name}
    assert len(tied) == 2 and all(c["ok"] is None and c["limit"] is None for c in tied.values())
    for c in tied.values():          # every fifth hit of the tie runs goes to another element: the rows read them
        n = c["numbers"]
        assert n["element_share_before_the_tie_rule"] == 1.0 and 0.75 < n["element_share"] < 0.85
        assert n["returns_relabelled"] > 0
    own = {name: c for name, c in results.items() if name.startswith("the colour image's own labels against")}
    assert len(own) == 4 and all(c["ok"] is None and c["numbers"]["class_pixels_differ"] == 0 for c in own.values())
    browser = own["the colour image's own labels against the data's camera labels of the drone's browser tour's "
                  "colour static run"]["numbers"]
    assert browser["flat_class_pixels_differ"] == browser["frames"] * TS.W > 0     # row 4: the slab only after the rule
    rep = [c for name, c in results.items() if name.startswith("the sensor outputs of the repeat runs")][0]
    assert rep["numbers"]["map_equal"] is True


@needs_node_and_scene
def test_outputs_row_refuses_runs_of_other_tour_files(fixture_paths, monkeypatch):
    """A run whose run.json names other tour files than the present ones fails the outputs row, whose seeds come from
    the present tour (the final review of M4); the stored-pose row of the device tour reports the match."""
    src = FixtureSources(str(fixture_paths))
    write_fixture_inputs(src, monkeypatch)
    rows = MC.check_outputs_seeds(src)
    assert [r["result"] for r in rows] == ["pass"] and all(r["tour_files"] for r in rows[0]["numbers"]["rows"])
    assert MC.check_stored_poses_device(src)[0]["numbers"]["run_made_from_this_tour"] is True
    real = src.tour_hashes
    monkeypatch.setattr(src, "tour_hashes", lambda name: {k: "0" * 64 for k in real(name)})
    rows = MC.check_outputs_seeds(src)
    assert [r["result"] for r in rows] == ["FAIL"]
    assert not any(r["tour_files"] for r in rows[0]["numbers"]["rows"])
    assert MC.check_stored_poses_device(src)[0]["numbers"]["run_made_from_this_tour"] is False


def _rewrite(path, data):
    os.remove(path)
    P.write_new(path, data)


@needs_node_and_scene
def test_tie_rows_read_the_tie_runs(fixture_paths, monkeypatch):
    """Rows of the M4 addendum read the tie runs, and the rows that existed before do not: a tie-static frame whose
    labels differ, a tie-repeat sweep whose elements differ and a tie run.json rewritten after the outputs fail the tie
    rows (moving against static, repeat, named by the flat run's outputs) and leave the flat rows and the outputs row
    as they were."""
    src = FixtureSources(str(fixture_paths))
    write_fixture_inputs(src, monkeypatch)
    cam = os.path.join(src.run("full", "robot_device", "tie-static"), "camera", "1", "labels.npz")
    arr = dict(P.load_npz(cam))
    arr["depth"] = arr["depth"] + np.float32(0.25)
    _rewrite(cam, P.npz_bytes(**arr))
    sweep = os.path.join(src.run("full", "robot_device", "tie-repeat"), "lidar", "lms111", "0.npz")
    arr = dict(P.load_npz(sweep))
    arr["element"] = arr["element"] + 1
    _rewrite(sweep, P.npz_bytes(**arr))
    rec = os.path.join(src.run("full", "drone_device", "tie-moving"), "run.json")
    _rewrite(rec, P.read_bytes(rec) + b" ")
    rows = {c["name"]: c for c in MC.check_moving_static(src) + MC.check_repeat(src) + MC.check_outputs_seeds(src)
            + MC.check_tie_runs_named(src)}
    assert rows["the moving against the static tie run of the robot's device tour"]["result"] == "FAIL"
    assert rows["the moving against the static flat run of the robot's device tour"]["result"] == "pass"
    assert rows["the tie repeat run of the robot's device tour against the moving run's first samples"]["result"] == "FAIL"
    assert rows["the flat repeat run of the robot's device tour against the moving run's first samples"]["result"] == "pass"
    named = rows["every tie run is named, with its run.json's sha256, by the outputs of its flat run"]
    assert named["result"] == "FAIL" and named["numbers"]["failing"] == ["full/drone_device/tie-moving"]
    assert rows["every tour run has its sensor outputs with the seeds of every stream it draws"]["result"] == "pass"


@needs_node_and_scene
def test_run_group_finds_differences(fixture_paths, monkeypatch):
    """Inputs that differ make their checks fail: a shifted static run, stored LiDAR elements that are not the page's,
    a tour file one byte longer and a brighter colour repeat run."""
    src = FixtureSources(str(fixture_paths), differ=True)
    write_fixture_inputs(src, monkeypatch)
    results = _run_groups(src)
    failed = {name for name, c in results.items() if c["result"] == "FAIL"}
    want = {"the moving against the static flat run of the robot's device tour",
            "the moving against the static tie run of the robot's device tour",
            "the robot's device tour rebuilt in memory against its files",
            "the colour repeat run of the robot's device tour against the moving run's first samples"}
    assert want <= failed, sorted(failed)
    assert sum(1 for name in failed if "lidar.js scan" in name) == 2, sorted(failed)
