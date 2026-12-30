"""Tests of the CMP 728 3D simulator's replay tables, replay_table.py (TWIN_DESIGN.md sections 5-8).

Run: PYTHONIOENCODING=utf-8 python -B scripts/cmp728/sim3d/test_replay_table.py   (also runs under pytest)
CPU only. The state, draw and keep-out tests use synthetic scenes, poses and a synthetic label file in temporary
folders. The tests named 'real files' read the real non-label inputs (poses.csv, sfm.json, registration.json,
views.json and a scene.json) for numeric checks and are skipped when a file is missing. No image and no real label
file is opened, and nothing is written under work/out/.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import random
import shutil
import sys
import tempfile
import unittest
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import replay_table as T  # noqa: E402
from datagen_post import SLAB_CAST, STOREY_STATES, check_rules  # noqa: E402

BASE_SCENE = "e5127354c1703815"
SKIPPED = []


class _Skip(unittest.SkipTest):
    pass


def _need_real(*floor_codes, scene=False):
    paths = [T.VIEWS]
    for fc in floor_codes:
        paths += [T.POSES[fc], T.SFM[fc], T.REGISTRATION[fc]]
    if scene:
        paths.append(os.path.join("work", "out", "cmp728", "sim3d", "scenes", BASE_SCENE, "scene.json"))
    missing = [p for p in paths if not os.path.exists(os.path.join(T.PROJECT, p))]
    if missing:
        raise _Skip("missing: " + ", ".join(missing))


_POSES = {}


def _real_poses(fc):
    if fc not in _POSES:
        _POSES[fc] = T.poses_for_floor(fc)
    return _POSES[fc]


# ------------------------------------------------------------------------------------------------ synthetic data


def _obb(cx, cy, a=0.25, b=0.25):
    return {"cx": cx, "cy": cy, "ux": 1.0, "uy": 0.0, "a": a, "b": b}


def _scene(targets=("A", "B", "C", "D@3", "E", "F", "G"), extra=2):
    """Six storeys; storey 1 and 2 each have a 60 x 50 slab with a hole at x, y in [30, 32], the target columns on
    a row at y = 25 and `extra` columns with no target_key."""
    storeys = [{"index": k, "name": "S%d" % k, "elevation": 0.6 + 3.0 * (k - 1) if k else 0.0,
                "floor_top": (0.0, 0.6, 3.6, 6.6, 9.6, 12.6)[k]} for k in range(6)]
    els = []
    for st in (1, 2):
        z = storeys[st]["floor_top"]
        els.append({"guid": "slab%d" % st, "ifc": "IfcSlab", "role": "slab", "storey": st, "z0": z - 0.15, "z1": z,
                    "obb": None, "footprint": [[0, 0], [60, 0], [60, 50], [0, 50]],
                    "holes": [[[30, 30], [32, 30], [32, 32], [30, 32]]]})
        for i, key in enumerate(targets):
            els.append({"guid": "t%d_%d" % (st, i), "ifc": "IfcColumn", "role": "column", "storey": st, "z0": z,
                        "z1": z + 3.0, "obb": _obb(20.0 + 3.0 * i, 25.0), "footprint": None, "holes": None,
                        "target_key": key, "twin": True})
        for i in range(extra):
            els.append({"guid": "x%d_%d" % (st, i), "ifc": "IfcColumn", "role": "column", "storey": st, "z0": z,
                        "z1": z + 3.0, "obb": _obb(20.0 + 3.0 * i, 40.0), "footprint": None, "holes": None})
        els.append({"guid": "b%d" % st, "ifc": "IfcBeam", "role": "beam", "storey": st, "z0": z + 2.5, "z1": z + 3.0,
                    "obb": _obb(5.0, 5.0), "footprint": None, "holes": None})
    for i, e in enumerate(els):
        e["id"] = i
    return {"format": "cmp728-sim3d-scene/1", "frame": {"world_origin": [-79.209, -5.1964], "rotation_rad": 0.0},
            "storeys": storeys, "elements": els}


def _poses(n=400, step=0.07, offlevel=(3, 4), rolled=(10,), fc="1d"):
    """A straight walk along +x in plan coordinates, 0.07 m a frame, starting at plan (0, 0)."""
    out = []
    for i in range(n):
        out.append({"frame": "Kat_%s_%04d_t%07.2fs.jpg" % (fc, i + 1, i * 0.5), "t_s": i * 0.5,
                    "plan_x": 0.5 + step * i, "plan_y": 3.0 + 0.001 * i, "heading_deg": 10.0 + 0.1 * i,
                    "pitch_deg": -1.0 + 0.01 * i, "roll_deg": 0.5 - 0.01 * i, "h": 1.4 + 0.0005 * i,
                    "offlevel": int(i in offlevel), "rolled": int(i in rolled), "has_views": int(i % 3 == 0)})
    return out


def _crop_keys(poses, keys=("A", "B")):
    return {p["frame"]: list(keys) for p in poses if p["has_views"]}


def _labels_file(folder, items):
    path = os.path.join(folder, "labels%d.json" % len(os.listdir(folder)))
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"labeler": "test", "pass": 1, "items": items}, f)
    return path


def _item(key, label, floor="Kat_1", code="1d"):
    return {"floor": floor, "column_id": "%s_%s" % (code, key), "label": label, "time": 1.0}


def _table(kind="rows", fc="1d", seed=1, poses=None, scene=None, labels=None, name="t"):
    poses = _poses(fc=fc) if poses is None else poses
    return T.make_table(kind, fc, scene or _scene(), "0123456789abcdef", poses, _crop_keys(poses), name, seed=seed,
                        labels=labels)


# ------------------------------------------------------------------------------------------------ real files


def test_recipe_matches_poses_csv_and_views():
    """Real files: the recipe gives one row per poses.csv row and agrees with poses.csv and views.json."""
    _need_real("1d", "2d")
    for fc, n in (("1d", 1942), ("2d", 2344)):
        rows = _real_poses(fc)
        assert len(rows) == n, (fc, len(rows))
        assert set(rows[0]) == {"frame", "t_s", "plan_x", "plan_y", "heading_deg", "pitch_deg", "roll_deg", "h",
                                "offlevel", "rolled", "has_views"}, sorted(rows[0])
        assert all(a["t_s"] < b["t_s"] for a, b in zip(rows, rows[1:])), "rows are in the walk's time order"
        err = T.recipe_errors(fc)
        assert err["rows"] == n and err["poses_csv_max"] < 1e-4, err
        assert err["views_frames"] > 0 and err["views_cam_h_max"] < 1e-6, err
        assert err["views_frames"] == sum(r["has_views"] for r in rows), err


def test_rows_exclude_offlevel_only():
    """Real files: every registered frame except the stair frames; rolled frames are kept."""
    _need_real("1d", "2d", scene=True)
    scene = T.load_scene(BASE_SCENE)
    for fc, n_all, n in (("1d", 1942, 1936), ("2d", 2344, 2211)):
        poses = _real_poses(fc)
        t = T.make_table("rows", fc, scene, BASE_SCENE, poses, T.crop_keys_for_floor(fc), "rows-" + fc)
        assert len(t["rows"]) == n and len(t["excluded"]) == n_all - n, (fc, len(t["rows"]), len(t["excluded"]))
        assert {e["reason"] for e in t["excluded"]} == {"offlevel"}
        assert {e["frame"] for e in t["excluded"]} == {p["frame"] for p in poses if p["offlevel"]}
        assert [r["row"] for r in t["rows"]] == list(range(n))
        rolled = sum(p["rolled"] for p in poses if not p["offlevel"])
        assert sum(r["flags"]["rolled"] for r in t["rows"]) == rolled
        if fc == "2d":
            # 314 rolled frames in all (TWIN_DESIGN section 6); 2 of them are stair frames, so 312 are rows
            assert sum(p["rolled"] for p in poses) == 314 and rolled == 312, rolled
        else:
            # TWIN_DESIGN section 6 counts 52 over all 1942 frames; 6 of them are the excluded stair frames
            assert sum(r["flags"]["outside_slab"] for r in t["rows"]) == 46
            every = T.make_table("rows", fc, scene, BASE_SCENE, [dict(p, offlevel=0) for p in poses],
                                 T.crop_keys_for_floor(fc), "all-" + fc)
            assert sum(r["flags"]["outside_slab"] for r in every["rows"]) == 52
        assert t["states"] is None and t["floor"] == {"1d": "Kat_1", "2d": "Kat_2"}[fc]
        assert t["camera_storey"] == {"1d": 1, "2d": 2}[fc] and t["floor_top"] == {"1d": 0.6, "2d": 3.6}[fc]
        assert all(r["crop_keys"] for r in t["rows"] if r["flags"]["has_views"])
        assert not any(r["crop_keys"] for r in t["rows"] if not r["flags"]["has_views"])


def test_kat1_ceiling_distance():
    """Real files: the camera to slab soffit distance agrees with the registration's ceiling plane (1.395 m)."""
    _need_real("1d", scene=True)
    scene_id = T.find_twin_scene(BASE_SCENE) or BASE_SCENE       # the slabs of the twin are the base's
    scene = T.load_scene(scene_id)
    t = T.make_table("rows", "1d", scene, scene_id, _real_poses("1d"), T.crop_keys_for_floor("1d"), "c")
    slabs = [e for e in scene["elements"] if e["role"] == "slab" and e["storey"] == 2]
    assert len(slabs) == 1, len(slabs)
    d = sorted(slabs[0]["z0"] - r["z"] for r in t["rows"])
    med = (d[(len(d) - 1) // 2] + d[len(d) // 2]) / 2
    assert abs(med - 1.395) <= 0.1, med


def test_shift_recomputed_from_the_files():
    """Real files: the median offset between the drawing's centres and the BIM columns is the pinned shift."""
    _need_real(scene=True)
    if not os.path.exists(os.path.join(T.PROJECT, T.DRAWING)):
        raise _Skip("missing: " + T.DRAWING)
    got = T.shift_from_files(T.load_scene(BASE_SCENE))
    assert math.hypot(got[0] - 11.9219, got[1] - 19.7858) <= 1e-3, got
    moved = T.load_scene(BASE_SCENE)
    for e in moved["elements"]:
        if e["obb"]:
            e["obb"]["cx"] += 0.01
    try:
        T.check_shift(moved)
    except ValueError as e:
        assert "kayma" in str(e).lower(), e
    else:
        raise AssertionError("a scene 1 cm off the pinned shift must be refused")


def test_build_table_writes_file_and_digest():
    """Real files: build_table writes <name>.json and <name>.json.sha256 into out_dir, deterministically."""
    _need_real("2d", scene=True)
    tmp = tempfile.mkdtemp(prefix="replay_table_")
    try:
        path = T.build_table("rows", "2d", BASE_SCENE, "kat2-twin-rows", out_dir=tmp)
        assert path == os.path.join(tmp, "kat2-twin-rows.json") and os.path.isfile(path)
        data = open(path, "rb").read()
        digest = open(path + ".sha256", encoding="ascii").read()
        assert digest == hashlib.sha256(data).hexdigest(), "the .sha256 file holds the hex digest only"
        t = json.loads(data.decode("utf-8"))
        assert t["format"] == "cmp728-replay/1" and t["name"] == "kat2-twin-rows" and t["kind"] == "rows"
        assert t["scene"] == BASE_SCENE and t["floor_code"] == "2d" and t["states"] is None and t["seed"] == 1
        assert t["shift"] == [11.9219, 19.7858]
        assert t["camera"] == {"width": 1920, "height": 1080, "fx": 975.1129669899238, "fy": 975.3848432181964,
                               "cx": 960, "cy": 540}
        assert t["draw"]["sun"] == {"elevation": 57, "azimuth": 17, "compass_azimuth": 163, "assumed": True}
        assert len(t["rows"]) == 2211
        for k in ("poses", "sfm", "registration", "views", "scene"):
            assert len(t["inputs"][k]["sha256"]) == 64 and t["inputs"][k]["path"], k
        assert "labels" not in t["inputs"], "no label file is read for a rows table"
        assert T.build_table("rows", "2d", BASE_SCENE, "kat2-twin-rows", out_dir=tmp) == path     # same bytes: fine
        assert open(path, "rb").read() == data
        for bad in ("Kat2", "a_b", "", "x" * 41, "../x"):
            try:
                T.build_table("rows", "2d", BASE_SCENE, bad, out_dir=tmp)
            except ValueError:
                pass
            else:
                raise AssertionError("the table name %r must be refused" % bad)
        try:
            T.build_table("rows", "2d", BASE_SCENE, "kat2-twin-rows", seed=2, out_dir=tmp)
        except ValueError as e:
            assert "replace" in str(e), e
        else:
            raise AssertionError("an existing table with other contents must not be overwritten silently")
        assert open(path, "rb").read() == data
        T.build_table("rows", "2d", BASE_SCENE, "kat2-twin-rows", seed=2, out_dir=tmp, replace=True)
        assert open(path + ".sha256").read() == hashlib.sha256(open(path, "rb").read()).hexdigest() != digest
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ synthetic


def test_scene_coordinates():
    poses = _poses()
    t = _table(poses=poses)
    kept = [p for p in poses if not p["offlevel"]]
    assert len(t["rows"]) == len(kept) == 398 and t["floor_top"] == 0.6
    for r, p in zip(t["rows"], kept):
        assert r["frame"] == p["frame"] and r["t_s"] == p["t_s"]
        assert r["plan_x"] == p["plan_x"] and r["plan_y"] == p["plan_y"]
        assert abs(r["x"] - (p["plan_x"] + 11.9219)) < 1e-12 and abs(r["y"] - (p["plan_y"] + 19.7858)) < 1e-12
        assert abs(r["z"] - (0.6 + p["h"])) < 1e-12 and r["h"] == p["h"]
        assert r["yaw_deg"] == p["heading_deg"] and r["pitch_deg"] == p["pitch_deg"]
        assert r["roll_deg"] == p["roll_deg"]
        assert set(r["flags"]) == {"rolled", "has_views", "outside_slab", "over_hole", "near_element"}
        assert r["flags"]["rolled"] == bool(p["rolled"]) and r["flags"]["has_views"] == bool(p["has_views"])
        assert r["crop_keys"] == (["A", "B"] if p["has_views"] else [])
    t2 = _table(fc="2d", poses=_poses(fc="2d"))
    assert t2["floor_top"] == 3.6 and t2["camera_storey"] == 2 and abs(t2["rows"][0]["z"] - (3.6 + 1.4)) < 1e-12
    assert t2["camera"]["fx"] == 975.1129669899238 and t["camera"]["fy"] == 986.3235067609775
    assert t["tour"] == "Kat_1d" and t2["tour"] == "Kat_2d"


def test_flags_against_the_scene():
    """outside_slab, over_hole (camera storey's slab) and near_element (0.3 m from a vertical element's obb)."""
    def pose(x, y):                                   # scene coordinates -> a one-frame walk
        p = _poses(n=1, offlevel=(), rolled=())[0]
        p["plan_x"], p["plan_y"] = x - 11.9219, y - 19.7858
        return p
    cases = {"in": (10.0, 10.0), "out": (61.0, 10.0), "hole": (31.0, 31.0),
             "near": (20.0 + 0.25 + 0.29, 25.0), "far": (20.0 + 0.25 + 0.31, 25.0), "inside": (20.0, 25.0),
             "beam": (5.0, 5.0)}
    got = {}
    for k, (x, y) in cases.items():
        got[k] = _table(poses=[pose(x, y)])["rows"][0]["flags"]
    assert not got["in"]["outside_slab"] and not got["in"]["over_hole"] and not got["in"]["near_element"]
    assert got["out"]["outside_slab"] and not got["out"]["over_hole"]
    assert got["hole"]["over_hole"] and not got["hole"]["outside_slab"]
    assert got["near"]["near_element"] and not got["far"]["near_element"] and got["inside"]["near_element"]
    assert not got["beam"]["near_element"], "only columns and walls count"
    scene = _scene()                                  # the other storey's elements do not count
    scene["elements"] = [e for e in scene["elements"] if not (e["storey"] == 1 and e["role"] == "column")]
    assert not _table(poses=[pose(20.0, 25.0)], scene=scene)["rows"][0]["flags"]["near_element"]
    try:                                              # a crop key the twin scene has no target for
        p = pose(10.0, 10.0)
        T.make_table("rows", "1d", _scene(), "0123456789abcdef", [p], {p["frame"]: ["A", "NOPE"]}, "t")
    except ValueError as e:
        assert "NOPE" in str(e), e
    else:
        raise AssertionError("a crop key with no target element must be refused")


def _chi2_p(counts):
    """Upper tail of the chi-square test of equal shares (Wilson-Hilferty)."""
    n, k = sum(counts), len(counts)
    x = sum((c - n / k) ** 2 / (n / k) for c in counts)
    df = k - 1
    z = ((x / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
    return 0.5 * math.erfc(z / math.sqrt(2))


def test_mixed_assignment():
    combos = T.realistic_combinations()
    assert len(combos) == 116 and all(len(c) == 5 and check_rules(list(c), "realistic") for c in combos)
    assert len({tuple(c) for c in combos}) == 116
    assert "formwork_deck" in STOREY_STATES and any("formwork_deck" in c for c in combos)
    want = [list(c) for c in itertools.product(STOREY_STATES, repeat=5) if check_rules(list(c), "realistic")]
    assert combos == want, "stages.js enumerateCombinations order"
    for fc, n, cam in (("1d", 1936, 0), ("2d", 2211, 1)):
        s = T.mixed_states(n, fc, 1)
        assert s["range"] == [1, 5] and s["list"] == "realistic"
        kept = combos if fc == "1d" else [c for c in combos if c[0] in SLAB_CAST]
        assert s["combinations"] == kept, fc
        assert len(kept) == (116 if fc == "1d" else 111), (fc, len(kept))
        assert all(len(c) == 5 and check_rules(list(c), "realistic") for c in s["combinations"]), fc
        if fc == "2d":
            assert all(c[0] in SLAB_CAST for c in s["combinations"])
        assert len(s["row_combo"]) == n and all(isinstance(i, int) and 0 <= i < len(kept) for i in s["row_combo"])
        states = sorted({c[cam] for c in kept})
        # the camera storey takes eight states (every one but 'empty'): storey 1 on Kat_1, storey 2 on Kat_2
        assert len(states) == 8 and "formwork_deck" in states and "empty" not in states, (fc, states)
        count = Counter(kept[i][cam] for i in s["row_combo"])
        assert sorted(count) == states, (fc, sorted(count))
        p = _chi2_p([count[k] for k in states])
        assert p > 0.01, (fc, p, dict(count))
        for st in states:                             # and uniform over the combinations with that state
            members = [i for i, c in enumerate(kept) if c[cam] == st]
            used = Counter(i for i in s["row_combo"] if kept[i][cam] == st)
            if len(members) > 1:
                assert _chi2_p([used[i] for i in members]) > 0.001, (fc, st)
        assert s == T.mixed_states(n, fc, 1), "deterministic for a fixed seed"
        assert s["row_combo"][:200] == T.mixed_states(200, fc, 1)["row_combo"], "a row's draw depends on its row only"
        assert s["row_combo"] != T.mixed_states(n, fc, 2)["row_combo"]
        assert len(s["mixed_settings"]) == len(kept)
        for c, ms in zip(kept, s["mixed_settings"]):
            assert len(ms) == 5
            for key, m in zip(c, ms):
                if key in ("stripping", "erection"):
                    assert set(m) == {"share", "frontDir", "halfShare", "frontSeed"}
                    assert 0.1 <= m["share"] <= 0.9 and 0 <= m["frontDir"] < 2 * math.pi
                    assert 0.10 <= m["halfShare"] <= 0.20
                    assert isinstance(m["frontSeed"], int) and 0 <= m["frontSeed"] < 2 ** 32
                else:
                    assert m is None
    rng = random.Random("1|replay-mixed|1d|7")        # the documented stream
    st = rng.choice(sorted({c[0] for c in combos}))
    pick = rng.choice([i for i, c in enumerate(combos) if c[0] == st])
    assert T.mixed_states(8, "1d", 1)["row_combo"][7] == pick
    t = _table("mixed")
    assert t["kind"] == "mixed" and t["states"] == T.mixed_states(len(t["rows"]), "1d", 1)


def test_twin_states_mapping():
    """A synthetic label file and a synthetic scene."""
    tmp = tempfile.mkdtemp(prefix="replay_table_")
    try:
        scene = _scene()
        items = [_item("A", "concrete"), _item("B", "formwork"), _item("C", "starter_bars"),
                 _item("D@3", "mixed_unclear"), _item("E", "not_a_column"), _item("G", "formwork"),
                 _item("A", "starter_bars", floor="Kat_2", code="2d")]      # another floor's row is not used
        path = _labels_file(tmp, items)
        s = T.twin_states(scene, path, "1d")
        assert s["storey_keys"] == ["concrete", "stripping", "empty", "empty", "empty", "empty"]
        by_key = {e["key"]: e for e in s["elements"] if e["key"] is not None}
        verticals = [e for e in scene["elements"] if e["storey"] == 1 and e["role"] == "column"]
        assert [e["id"] for e in s["elements"]] == [e["id"] for e in verticals], "every vertical of the storey"
        assert all(set(e) == {"id", "key", "state", "open_faces", "source"} for e in s["elements"])
        assert all(e["open_faces"] is None for e in s["elements"]), "the page draws the open faces"
        assert (by_key["A"]["state"], by_key["A"]["source"]) == ("concrete", "label")
        assert (by_key["B"]["state"], by_key["B"]["source"]) == ("formwork", "label")
        assert (by_key["C"]["state"], by_key["C"]["source"]) == ("starter_bars", "label")
        assert (by_key["D@3"]["state"], by_key["D@3"]["source"]) == ("stripping_partial", "mapped")
        assert (by_key["E"]["state"], by_key["E"]["source"]) == ("formwork", "default")       # not_a_column
        assert (by_key["F"]["state"], by_key["F"]["source"]) == ("formwork", "default")       # no label
        others = [e for e in s["elements"] if e["key"] is None]
        assert len(others) == 2 and all((e["state"], e["source"]) == ("formwork", "default") for e in others)
        for e, v in zip(s["elements"], verticals):
            assert e["key"] == v.get("target_key")

        tie = _labels_file(tmp, [_item("A", "formwork"), _item("B", "starter_bars"), _item("C", "concrete"),
                                 _item("D@3", "starter_bars"), _item("E", "formwork")])
        s = T.twin_states(scene, tie, "1d")
        assert {e["state"] for e in s["elements"] if e["source"] == "default"} == {"concrete"}, "tie: concrete"
        none = _labels_file(tmp, [_item("D@3", "mixed_unclear")])
        s = T.twin_states(scene, none, "1d")
        assert {e["state"] for e in s["elements"] if e["source"] == "default"} == {"concrete"}

        for bad, word in (([_item("A", "concrete"), _item("ZZ", "formwork")], "ZZ"),          # no such target
                          ([_item("A", "concrete"), _item("A", "formwork")], "A"),            # labelled twice
                          ([_item("A", "painted")], "A")):                                    # unknown label
            try:
                T.twin_states(scene, _labels_file(tmp, bad), "1d")
            except ValueError as e:
                assert word in str(e), e
                assert "painted" not in str(e) and "formwork" not in str(e), "no label value in a message"
            else:
                raise AssertionError("refused expected: %r" % (bad,))
        plain = _scene()
        for e in plain["elements"]:
            e.pop("target_key", None)
        try:
            T.twin_states(plain, path, "1d")
        except ValueError as e:
            assert "ikiz" in str(e), e
        else:
            raise AssertionError("a scene without targets is not a twin scene")

        t = _table("twin", labels=path)
        assert t["kind"] == "twin" and t["states"] == T.twin_states(scene, path, "1d")
        assert len(t["states"]["storey_keys"]) == 6
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class _patched:
    """Sets attributes of replay_table for a with block and puts the old values back."""

    def __init__(self, **attrs):
        self.attrs, self.old = attrs, {}

    def __enter__(self):
        for k, v in self.attrs.items():
            self.old[k] = getattr(T, k)
            setattr(T, k, v)
        return self

    def __exit__(self, *exc):
        for k, v in self.old.items():
            setattr(T, k, v)
        return False


def _never(what):
    def fail(*args, **kwargs):
        raise AssertionError("%s must not be reached" % what)
    return fail


def _k2(key, label):
    return _item(key, label, floor="Kat_2", code="2d")


def _kat2_items():
    """Synthetic Kat_2 labels of _scene()'s targets, with Kat_1 rows that must be ignored."""
    return [_k2("A", "starter_bars"), _k2("B", "starter_bars"), _k2("C", "concrete"), _k2("D@3", "mixed_unclear"),
            _k2("E", "not_a_column"), _k2("G", "formwork"),
            _item("A", "formwork"), _item("B", "formwork"), _item("C", "formwork"),     # Kat_1 rows: not used
            _item("ZZ", "formwork")]                                                    # not even a target


def _scene_kat2():
    """_scene() with one wall with no target_key added to storey 2 (the last id)."""
    scene = _scene()
    scene["elements"].append({"guid": "w2", "ifc": "IfcWall", "role": "wall", "storey": 2, "z0": 3.6, "z1": 6.6,
                              "obb": _obb(50.0, 45.0, 2.0, 0.1), "footprint": None, "holes": None,
                              "id": len(scene["elements"])})
    return scene


def _check_kat2_states(s, scene):
    assert s["storey_keys"] == ["concrete", "concrete", "stripping", "empty", "empty", "empty"], s["storey_keys"]
    verticals = [e for e in scene["elements"] if e["storey"] == 2 and e["role"] in ("column", "wall")]
    assert len(verticals) == 10 and [e["id"] for e in verticals] == sorted(e["id"] for e in verticals)
    assert [e["id"] for e in s["elements"]] == [e["id"] for e in verticals], "every vertical of storey 2, in id order"
    assert [e["key"] for e in s["elements"]] == [e.get("target_key") for e in verticals]
    assert all(set(e) == {"id", "key", "state", "open_faces", "source"} for e in s["elements"])
    assert all(e["open_faces"] is None for e in s["elements"])
    got = {e["key"]: (e["state"], e["source"]) for e in s["elements"] if e["key"] is not None}
    assert got == {"A": ("starter_bars", "label"), "B": ("starter_bars", "label"), "C": ("concrete", "label"),
                   "D@3": ("stripping_partial", "mapped"),
                   "E": ("starter_bars", "default"),            # not_a_column
                   "F": ("starter_bars", "default"),            # no label
                   "G": ("formwork", "label")}, got
    others = [(e["state"], e["source"]) for e in s["elements"] if e["key"] is None]
    assert others == [("starter_bars", "default")] * 3, others   # the two plain columns and the wall


def test_kat2_constants():
    """Strings only: the sealed label file is named and never opened here."""
    assert T.LABELS.get("2d") == "work/out/cmp728/labels/user_kat2/user_labels_pass1.json"
    assert getattr(T, "LABELS_SHA256", None) == {
        "2d": "81e289f8f36f9ed346d6c2656bc06dc73ca98eb5a2139e3af692f2452c47feb6"}, "Kat_2 only: Kat_1 has no check"
    assert T.TWIN_STOREY_KEYS.get("2d") == ["concrete", "concrete", "stripping", "empty", "empty", "empty"]
    assert T.TWIN_STOREY_KEYS["1d"] == ["concrete", "stripping", "empty", "empty", "empty", "empty"]
    assert T.LABELS["1d"] == "work/out/cmp728/labels/user_kat1/user_labels_pass1.json"
    assert not hasattr(T, "KAT2_TWIN_MESSAGE")


def test_twin_states_kat2():
    """A synthetic 6-storey twin scene with targets on storey 2 and a synthetic Kat_2 label file."""
    tmp = tempfile.mkdtemp(prefix="replay_table_")
    try:
        scene = _scene_kat2()
        path = _labels_file(tmp, _kat2_items())
        _check_kat2_states(T.twin_states(scene, path, "2d"), scene)

        tie = _labels_file(tmp, [_k2("A", "formwork"), _k2("B", "starter_bars"),
                                 _item("C", "formwork"), _item("D@3", "formwork")])      # Kat_1 rows break no tie
        s = T.twin_states(scene, tie, "2d")
        assert {e["state"] for e in s["elements"] if e["source"] == "default"} == {"concrete"}, "tie: concrete"
        none = _labels_file(tmp, [_item("A", "formwork")])                               # no Kat_2 row at all
        s = T.twin_states(scene, none, "2d")
        assert {(e["state"], e["source"]) for e in s["elements"]} == {("concrete", "default")}

        for bad, word in (([_k2("ZZ", "formwork")], "2d_ZZ"),                            # no such target
                          ([_item("A", "concrete", floor="Kat_2", code="1d")], "1d_A"),  # a Kat_1 id on Kat_2
                          ([_k2("A", "concrete"), _k2("A", "formwork")], "2d_A"),        # labelled twice
                          ([_k2("A", "painted")], "2d_A")):                              # unknown label
            try:
                T.twin_states(scene, _labels_file(tmp, bad), "2d")
            except ValueError as e:
                assert word in str(e), e
                assert "painted" not in str(e) and "formwork" not in str(e), "no label value in a message"
            else:
                raise AssertionError("refused expected: %r" % (bad,))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_make_table_kat2_twin():
    tmp = tempfile.mkdtemp(prefix="replay_table_")
    try:
        scene = _scene_kat2()
        path = _labels_file(tmp, _kat2_items())
        t = _table("twin", fc="2d", poses=_poses(fc="2d"), scene=scene, labels=path, name="kat2-twin")
        assert t["kind"] == "twin" and t["floor"] == "Kat_2" and t["floor_code"] == "2d" and t["camera_storey"] == 2
        assert t["name"] == "kat2-twin" and t["tour"] == "Kat_2d" and t["floor_top"] == 3.6
        _check_kat2_states(t["states"], scene)
        assert t["states"] == T.twin_states(scene, path, "2d")
        assert len(t["rows"]) == 398 and all(k["storey"] == 2 for k in t["keep_out"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_build_table_kat2_twin_refuses_an_unsealed_label_file():
    """The sha256 of the label file is checked before the file is parsed and before the scene is loaded."""
    tmp = tempfile.mkdtemp(prefix="replay_table_")
    out = os.path.join(tmp, "out")
    os.makedirs(out)
    try:
        labels = _labels_file(tmp, _kat2_items())
        with _patched(_read_json=_never("_read_json"), load_scene=_never("load_scene"),
                      check_shift=_never("check_shift"), poses_for_floor=_never("poses_for_floor"),
                      crop_keys_for_floor=_never("crop_keys_for_floor"), make_table=_never("make_table"),
                      twin_states=_never("twin_states")):
            try:
                T.build_table("twin", "2d", BASE_SCENE, "kat2-twin", out_dir=out, labels_path=labels)
            except ValueError as e:
                msg = str(e)
            else:
                raise AssertionError("a label file that is not the sealed one must be refused")
        assert "freeze/user_labels_kat2.sha256" in msg and os.path.basename(labels) in msg, msg
        for word in ("concrete", "formwork", "starter_bars", "mixed_unclear", "not_a_column", "2d_A", "test"):
            assert word not in msg, (word, msg)
        assert os.listdir(out) == [], "nothing is written on refusal"
        assert not os.path.exists(os.path.join(out, "kat2-twin.json"))
        assert not os.path.exists(os.path.join(out, "kat2-twin.json.sha256"))
        # the name is checked first: a bad name is refused before the label file is hashed
        with _patched(_sha256=_never("_sha256")):
            try:
                T.build_table("twin", "2d", BASE_SCENE, "Kat2_twin", out_dir=out, labels_path=labels)
            except ValueError as e:
                assert "freeze" not in str(e) and "Kat2_twin" in str(e), e
            else:
                raise AssertionError("a bad table name must be refused")
        for kind in ("drawn", "", None):
            try:
                T.build_table(kind, "1d", BASE_SCENE, "x", out_dir=out)
            except ValueError:
                pass
            else:
                raise AssertionError("unknown kind %r" % (kind,))
        try:
            T.build_table("rows", "3d", BASE_SCENE, "x", out_dir=out)
        except ValueError:
            pass
        else:
            raise AssertionError("unknown floor")
        assert os.listdir(out) == []
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_build_table_kat2_twin_with_the_pinned_digest():
    """Synthetic inputs throughout: with the pinned digest set to the synthetic file's, the table is written; a
    Kat_1 twin is never hash-checked."""
    tmp = tempfile.mkdtemp(prefix="replay_table_")
    out = os.path.join(tmp, "out")
    os.makedirs(out)
    try:
        scene = _scene_kat2()
        labels = _labels_file(tmp, _kat2_items())
        with open(labels, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        fake = lambda path: {"path": os.path.basename(path), "sha256": "0" * 64}  # noqa: E731
        common = dict(load_scene=lambda scene_id, scenes_dir=None: scene,
                      check_shift=lambda scene, scenes_dir=None: {},
                      poses_for_floor=lambda fc: _poses(fc=fc),
                      crop_keys_for_floor=lambda fc: _crop_keys(_poses(fc=fc)), _input=fake)
        with _patched(LABELS_SHA256={"2d": digest}, **common):
            path = T.build_table("twin", "2d", "0123456789abcdef", "kat2-twin", out_dir=out, labels_path=labels)
        with open(path, "rb") as f:
            data = f.read()
        with open(path + ".sha256", encoding="ascii") as f:
            assert f.read() == hashlib.sha256(data).hexdigest()
        t = json.loads(data.decode("utf-8"))
        assert t["kind"] == "twin" and t["floor"] == "Kat_2" and t["camera_storey"] == 2
        _check_kat2_states(t["states"], scene)
        assert t["inputs"]["labels"]["path"] == os.path.basename(labels), t["inputs"]["labels"]
        # the file is swapped between the first check and the read: refused after the read, nothing written
        other = os.path.join(tmp, "swapped.json")
        with open(other, "w", encoding="utf-8") as f:
            json.dump({"labeler": "test", "pass": 1, "items": [_k2("A", "concrete")]}, f)

        def swap(scene_id, scenes_dir=None):
            shutil.copyfile(other, labels)
            return scene
        with _patched(LABELS_SHA256={"2d": digest}, **dict(common, load_scene=swap)):
            try:
                T.build_table("twin", "2d", "0123456789abcdef", "kat2-swapped", out_dir=out, labels_path=labels)
            except ValueError as e:
                assert "freeze/user_labels_kat2.sha256" in str(e), e
            else:
                raise AssertionError("a label file that changed after the first check must be refused")
        assert sorted(os.listdir(out)) == ["kat2-twin.json", "kat2-twin.json.sha256"], os.listdir(out)
        # Kat_1: any label file is taken, with no digest to compare
        k1 = _labels_file(tmp, [_item("A", "concrete")])
        with _patched(_sha256=_never("_sha256"), **common):
            p1 = T.build_table("twin", "1d", "0123456789abcdef", "kat1-twin", out_dir=out, labels_path=k1)
        with open(p1, encoding="utf-8") as f:
            t1 = json.load(f)
        assert t1["floor"] == "Kat_1" and t1["states"]["storey_keys"][1] == "stripping"
        assert t1["inputs"]["labels"] == {"path": os.path.basename(k1), "sha256": "0" * 64}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_twin_refused_for_a_floor_without_entries():
    """A floor with no TWIN_STOREY_KEYS or LABELS entry is refused with a clear message, before any file is read."""
    tmp = tempfile.mkdtemp(prefix="replay_table_")
    try:
        missing = os.path.join(tmp, "no.json")
        for patch in ({"TWIN_STOREY_KEYS": {"1d": T.TWIN_STOREY_KEYS["1d"]}}, {"LABELS": {"1d": T.LABELS["1d"]}}):
            with _patched(_read_json=_never("_read_json"), load_scene=_never("load_scene"),
                          _sha256=_never("_sha256"), **patch):
                for call in (lambda: T.build_table("twin", "2d", BASE_SCENE, "kat2-twin", out_dir=tmp,
                                                   labels_path=missing),
                             lambda: _table("twin", fc="2d", poses=_poses(fc="2d"), labels=missing),
                             lambda: T.twin_states(_scene(), missing, "2d")):
                    try:
                        call()
                    except ValueError as e:
                        assert "Kat_2" in str(e) and "ikiz" in str(e) and "D111" not in str(e), e
                    else:
                        raise AssertionError("a floor without twin entries must be refused")
        assert os.listdir(tmp) == [], "nothing is written"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_main_kat2_twin_refuses_an_unsealed_label_file():
    import contextlib
    import io
    tmp = tempfile.mkdtemp(prefix="replay_table_")
    out = os.path.join(tmp, "out")
    os.makedirs(out)
    try:
        labels = _labels_file(tmp, _kat2_items())
        so, se = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(so), contextlib.redirect_stderr(se), \
                _patched(_read_json=_never("_read_json"), load_scene=_never("load_scene")):
            rc = T.main(["twin", "2d", BASE_SCENE, "kat2-twin", "--labels", labels, "--out", out])
        assert rc == 2, (rc, se.getvalue())
        assert "freeze/user_labels_kat2.sha256" in se.getvalue() and se.getvalue().startswith("Hata: "), se.getvalue()
        assert so.getvalue() == "", so.getvalue()
        for word in ("concrete", "formwork", "starter_bars", "mixed_unclear", "not_a_column"):
            assert word not in se.getvalue(), word
        assert os.listdir(out) == [], "no file"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_draw_and_exposure():
    tmp = tempfile.mkdtemp(prefix="replay_table_")
    try:
        labels = _labels_file(tmp, [_item("A", "concrete")])
        tw, mx, rw = _table("twin", labels=labels), _table("mixed"), _table("rows")
        d = tw["draw"]
        assert set(d) == {"sun", "clutter_density", "seeds"} and set(d["seeds"]) == {"geometry", "plywood", "clutter"}
        assert all(isinstance(v, int) and 0 <= v < 2 ** 32 for v in d["seeds"].values()), d["seeds"]
        assert len(set(d["seeds"].values())) == 3
        assert 0.6 <= d["clutter_density"] <= 3.0
        assert d["sun"] == {"elevation": 56, "azimuth": 22, "compass_azimuth": 158, "assumed": True}
        assert d["sun"]["azimuth"] == (180 - d["sun"]["compass_azimuth"]) % 360
        assert d == mx["draw"] == rw["draw"], "one draw per floor, shared by the twin and the mixed set"
        assert d["seeds"]["geometry"] == random.Random("1|replay|1d|geometry").randrange(2 ** 32)
        assert d["clutter_density"] == random.Random("1|replay|1d|density").uniform(0.6, 3.0)
        ex = [r["exposure"] for r in tw["rows"]]
        assert ex == [r["exposure"] for r in mx["rows"]] == [r["exposure"] for r in rw["rows"]]
        assert all(0.9 * 2 ** -0.3 <= e <= 0.9 * 2 ** 0.3 for e in ex) and len(set(ex)) == len(ex)
        assert ex[5] == 0.9 * 2 ** random.Random("1|replay|1d|row|5").uniform(-0.3, 0.3)
        assert [r["exposure"] for r in _table("mixed")["rows"]] == ex, "deterministic"
        other = _table("mixed", seed=2)
        assert other["draw"]["seeds"] != d["seeds"] and other["rows"][0]["exposure"] != ex[0] and other["seed"] == 2
        k2 = _table("mixed", fc="2d", poses=_poses(fc="2d"))
        assert k2["draw"]["seeds"] != d["seeds"] and k2["draw"]["sun"]["elevation"] == 57
        assert tw["keep_out"] == mx["keep_out"] and [r["x"] for r in tw["rows"]] == [r["x"] for r in mx["rows"]]
        assert tw["camera"] == mx["camera"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_keep_out_thinned():
    poses = _poses(n=400, step=0.07)
    t = _table(poses=poses)
    ko = t["keep_out"]
    assert len(ko) > 50 and all(set(k) == {"storey", "x", "y", "r"} for k in ko)
    assert all(k["r"] == 0.4 and k["storey"] == 1 for k in ko)
    assert (ko[0]["x"], ko[0]["y"]) == (t["rows"][0]["x"], t["rows"][0]["y"]), "thinned in time order"
    for a, b in zip(ko, ko[1:]):
        assert math.hypot(a["x"] - b["x"], a["y"] - b["y"]) >= 0.25
    pts = {(k["x"], k["y"]) for k in ko}
    assert pts <= {(r["x"], r["y"]) for r in t["rows"]}, "keep-out points are track points"
    for r in t["rows"]:                               # every track point is within the spacing of a kept point
        assert min(math.hypot(r["x"] - k["x"], r["y"] - k["y"]) for k in ko) < 0.25
    assert len(ko) < len(t["rows"]) / 2
    t2 = _table(fc="2d", poses=_poses(fc="2d"))
    assert all(k["storey"] == 2 for k in t2["keep_out"])


def test_cli_prints_counts_and_digest_only():
    """Real files: the CLI prints the counts and the sha256, and no state or label word."""
    _need_real("1d", scene=True)
    import contextlib
    import io
    tmp = tempfile.mkdtemp(prefix="replay_table_")
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = T.main(["mixed", "1d", BASE_SCENE, "kat1-mixed", "--seed", "3", "--out", tmp])
        out = buf.getvalue()
        assert rc == 0, out
        digest = open(os.path.join(tmp, "kat1-mixed.json.sha256")).read()
        assert digest in out and "1936" in out, out
        for word in ("concrete", "formwork", "starter_bars", "mixed_unclear", "not_a_column", "stripping"):
            assert word not in out, word
        t = json.load(open(os.path.join(tmp, "kat1-mixed.json"), encoding="utf-8"))
        assert t["seed"] == 3 and t["kind"] == "mixed" and len(t["states"]["row_combo"]) == 1936
        assert "labels" not in t["inputs"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _main() -> None:
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for name, fn in tests:
        try:
            fn()
        except _Skip as e:
            SKIPPED.append(name)
            print("SKIP", name, "(%s)" % e, flush=True)
            continue
        passed += 1
        print("PASS", name, flush=True)
    print("%d of %d tests passed, %d skipped" % (passed, len(tests), len(SKIPPED)))


if __name__ == "__main__":
    _main()
