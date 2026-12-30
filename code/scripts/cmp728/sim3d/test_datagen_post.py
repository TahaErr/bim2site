"""Tests of the CMP 728 3D simulator's data generation post-processor, datagen_post.py.

Run: PYTHONIOENCODING=utf-8 python -B scripts/cmp728/sim3d/test_datagen_post.py   (also runs under pytest)
CPU only. Every test builds a synthetic dataset (a box column, a camera, numpy images) in a temporary folder; no real
dataset, scene, image or label is read.
"""
from __future__ import annotations

import contextlib
import copy
import csv
import hashlib
import io
import itertools
import json
import math
import os
import shutil
import sys
import tempfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE)))
import croprule  # noqa: E402
import datagen_post as P  # noqa: E402

W, H = 1920, 1080
STATES9 = ['concrete', 'stripping', 'formwork_cast', 'concrete_open', 'formwork_open', 'formwork_deck', 'erection',
           'starter_bars', 'empty']

# ------------------------------------------------------------------------------------------------ synthetic data


def _obb(cx, cy, a=0.2, b=0.2, ux=1.0, uy=0.0):
    return {"cx": cx, "cy": cy, "ux": ux, "uy": uy, "a": a, "b": b}


def _scene():
    els = [
        {"id": 7, "role": "column", "storey": 1, "obb": _obb(10.0, 0.0)},
        {"id": 8, "role": "column", "storey": 0, "obb": _obb(10.0, 2.0)},       # another storey
        {"id": 9, "role": "wall", "storey": 1, "obb": _obb(12.0, -2.0, a=1.0, b=0.1)},
        {"id": 10, "role": "beam", "storey": 1, "obb": _obb(9.0, 1.0, a=1.5, b=0.1)},
    ]
    return {"format": "x", "storeys": [], "elements": els}


POSE = {"x": 5.0, "y": 0.0, "z": 6.5, "h": 1.4, "yaw_deg": 2.0, "pitch_deg": 3.0, "roll_deg": 0.5}


def _window_by_hand(el, pose):
    """The croprule chain written out again in the test."""
    o = el["obb"]
    u = np.array([o["ux"], o["uy"]])
    v = np.array([-o["uy"], o["ux"]])
    c = np.array([o["cx"], o["cy"]])
    corners = np.array([c + o["a"] * u + o["b"] * v, c - o["a"] * u + o["b"] * v, c - o["a"] * u - o["b"] * v,
                        c + o["a"] * u - o["b"] * v])
    R = croprule.cam_matrix(math.radians(pose["yaw_deg"]), math.radians(pose["pitch_deg"]),
                            math.radians(pose["roll_deg"]))
    sp = croprule.silhouette_points(corners, c, np.array([pose["x"], pose["y"], pose["h"]]), R, croprule.Camera())
    L, Rr = np.round(np.asarray(sp[0], float), 2), np.round(np.asarray(sp[1], float), 2)
    return [int(x) for x in croprule.window_of(L, Rr)]


def _inst(scene, id_, state, vis, parts, pose=POSE, storey=1, box=None, distance=6.0, **kw):
    """An instance record as the page writes it: pixels is the box's area (_images fills the box), open_faces one
    face on a half state, [] on any other column or wall, None on other roles."""
    el = next(e for e in scene["elements"] if e["id"] == id_)
    vertical = el["role"] in ("column", "wall")
    has_win = vertical and vis is not None
    box = box or [800, 300, 900, 700]
    faces = (["+u"] if state in ("stripping_partial", "erection_partial") else []) if vertical else None
    d = {"id": id_, "group": id_, "kind": "element", "role": el["role"], "clutter_kind": None, "subkind": None,
         "storey": storey, "state": state, "open_faces": faces, "box": box,
         "pixels": (box[2] - box[0]) * (box[3] - box[1]),
         "visible_share": vis, "parts_share": parts, "window": _window_by_hand(el, pose) if has_win else None,
         "distance": distance, "plan": [el["obb"]["cx"], el["obb"]["cy"]]}
    d.update(kw)
    return d


def _meta(scene, combo=0, frame=0, mode="target", combination=("concrete", "stripping"), insts=None, pose=POSE,
          seed=1, scene_id="scn1"):
    storeys = [{"index": 0, "name": "Level 1", "state": combination[0], "slab_above": True, "floor": True,
                "mixed": None},
               {"index": 1, "name": "Level 2", "state": combination[1], "slab_above": True, "floor": True,
                "mixed": {"share": 0.5, "frontDir": 1.0, "halfShare": 0.15, "frontSeed": 3}
                if combination[1] in ("stripping", "erection") else None}]
    p = dict(pose)
    if mode == "drone":
        p["h"] = None
    return {"dataset": "t", "scene": scene_id, "seed": seed, "combo": combo, "frame": frame, "draw": 0,
            "verify": False, "combination": list(combination), "mode": mode, "planned_mode": mode, "fallback": None,
            "target": {"id": 7, "state": "stripping_partial", "visible_share": 0.9} if mode == "target" else None,
            "camera": {"pose": p, "intrinsics": {"width": W, "height": H, "fx": 976.9, "fy": 976.9, "cx": 960,
                                                 "cy": 540},
                       "storey": None if mode == "drone" else 1,
                       "storey_name": None if mode == "drone" else "Level 2", "exposure": 1.0},
            "storeys": storeys, "instances": insts or [], "files": {}}


def _sem_of(i):
    """The label class the page draws an instance with (sensors.js CLASSES): a concrete or partly stripped column 3
    or wall 4, a formed one its panels 6, starter bars 8, a slab 1, a beam 2, a worker 12, other clutter 11."""
    if i["kind"] == "clutter":
        return {"worker": 12, "prop_field": 9}.get(i["clutter_kind"], 11)
    if i["kind"] == "prop":
        return 9
    if i["role"] in ("column", "wall"):
        if i["state"] in ("concrete", "stripping_partial"):
            return 3 if i["role"] == "column" else 4
        return 8 if i["state"] == "starter_bars" else 6
    return {"slab": 1, "beam": 2}.get(i["role"], 5)


def _images(meta):
    """rgb (BGR gradient), sem, inst, depth for a meta: each instance with a box fills it in inst (its class in
    sem, 6 m in depth); everything else is sky (class 255, no instance, depth 0)."""
    yy, xx = np.mgrid[0:H, 0:W]
    rgb = np.stack([(xx // 8) % 256, (yy // 5) % 256, ((xx + yy) // 12) % 256], -1).astype(np.uint8)
    sem = np.full((H, W), 255, np.uint8)
    inst = np.zeros((H, W), np.uint16)
    depth = np.zeros((H, W), np.uint16)
    for i in meta["instances"]:
        x0, y0, x1, y1 = i["box"]
        inst[y0:y1, x0:x1] = i["id"] + 1
        sem[y0:y1, x0:x1] = _sem_of(i)
        depth[y0:y1, x0:x1] = 6000
    return rgb, sem, inst, depth


def _write_img(path, arr, ext):
    ok, buf = cv2.imencode(ext, arr, [int(cv2.IMWRITE_JPEG_QUALITY), 100] if ext == ".jpg" else [])
    assert ok
    with open(path, "wb") as f:
        f.write(buf.tobytes())


IMAGE_FILES = ("rgb.jpg", "sem.png", "inst.png", "depth.png")


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _write_frame(folder, meta, rgb, sem, inst, depth):
    """The five files of a frame; meta.json gets files: {name: sha256} of the four images, as server.py writes it."""
    os.makedirs(folder, exist_ok=True)
    _write_img(os.path.join(folder, "rgb.jpg"), rgb, ".jpg")
    _write_img(os.path.join(folder, "sem.png"), sem, ".png")
    _write_img(os.path.join(folder, "inst.png"), inst, ".png")
    _write_img(os.path.join(folder, "depth.png"), depth, ".png")
    meta = {**meta, "files": {n: _sha(os.path.join(folder, n)) for n in IMAGE_FILES}}
    with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)


def _good_insts(scene, state1="stripping"):
    """Instances that fit a camera storey (index 1) in the storey state state1, over a concrete storey 0."""
    col, wall = {"stripping": ("stripping_partial", "formwork"), "concrete": ("concrete", "concrete"),
                 "starter_bars": ("starter_bars", "starter_bars")}[state1]
    return [_inst(scene, 7, col, 0.9, 0.8, box=[800, 300, 900, 700]),
            _inst(scene, 9, wall, 0.3, 0.2, box=[1000, 300, 1100, 700]),                      # visible_share < 0.5
            _inst(scene, 8, "concrete", 0.9, 0.8, storey=0, box=[100, 300, 200, 700]),        # another storey
            _inst(scene, 10, "concrete", None, None, box=[300, 300, 400, 400],
                  storey_state=state1)]                                                       # a beam


@contextlib.contextmanager
def _dataset(frames=None, combinations=None, list_name="realistic", seed=1, per_combo=None, verify=True):
    """A temp tree root/{scenes/scn1/scene.json, datasets/ds}; yields (dataset dir, scene). verify: the first frame
    is also in verify/, as after 'Doğrula' (a dataset without any verify frame is not sound)."""
    root = tempfile.mkdtemp(prefix="dgpost_")
    try:
        scene = _scene()
        os.makedirs(os.path.join(root, "scenes", "scn1"))
        with open(os.path.join(root, "scenes", "scn1", "scene.json"), "w", encoding="utf-8") as f:
            json.dump(scene, f)
        ds = os.path.join(root, "datasets", "ds")
        combos = combinations or [["concrete", "stripping"]]
        cfg = {"version": 1, "scene": "scn1", "chosen": [0, 1], "list": list_name, "combinations": combos,
               "framesPerCombination": per_combo or 1, "seed": seed}
        os.makedirs(ds)
        with open(os.path.join(ds, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        if frames is None:
            m = _meta(scene, insts=_good_insts(scene, combos[0][1] if combos[0][1] in ("concrete", "starter_bars")
                                               else "stripping"), combination=combos[0])
            frames = [(0, 0, m)]
        for ci, fi, m in frames:
            rgb, sem, inst, depth = _images(m)
            _write_frame(os.path.join(ds, "frames", "c%03d" % ci, "f%04d" % fi), m, rgb, sem, inst, depth)
        if verify and frames:
            ci, fi, _m = frames[0]
            shutil.copytree(os.path.join(ds, "frames", "c%03d" % ci, "f%04d" % fi),
                            os.path.join(ds, "verify", "c%03d_f%04d" % (ci, fi)))
        yield ds, scene
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _rewrite_meta(ds, ci, fi, fn):
    p = os.path.join(ds, "frames", "c%03d" % ci, "f%04d" % fi, "meta.json")
    m = json.load(open(p, encoding="utf-8"))
    fn(m)
    json.dump(m, open(p, "w", encoding="utf-8"))


def _rewrite_image(ds, ci, fi, name, fn):
    """Change one image of a frame in place (fn gets the array and returns it or None) and keep meta.json's sha256 of
    it right, so that only the change itself is a problem."""
    folder = os.path.join(ds, "frames", "c%03d" % ci, "f%04d" % fi)
    p = os.path.join(folder, name)
    a = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_UNCHANGED)
    out = fn(a)
    _write_img(p, a if out is None else out, os.path.splitext(name)[1])
    _rewrite_meta(ds, ci, fi, lambda m: m["files"].__setitem__(name, _sha(p)))
    v = os.path.join(ds, "verify", "c%03d_f%04d" % (ci, fi), name)
    if os.path.isfile(v):                                           # the re-render shows the same
        shutil.copyfile(p, v)


def _has(problems, *words):
    return any(all(w.lower() in p.lower() for w in words) for p in problems)


# ------------------------------------------------------------------------------------------------ tests


def test_crop_windows_equal_croprules_rounded_window():
    scene = _scene()
    meta = _meta(scene, insts=_good_insts(scene))
    rgb, _, _, _ = _images(meta)
    crops = P.crops_for_frame(meta, rgb, scene)
    assert [c["id"] for c in crops] == [7], [c["id"] for c in crops]      # not the 0.3 wall, the other storey, the beam
    c = crops[0]
    el = scene["elements"][0]
    assert c["window"] == _window_by_hand(el, POSE)
    # the port itself: rounded to 2 decimals before croprule.window_of
    L = np.array([[100.004, 200.006]] * 12)
    R = np.array([[300.0049, 220.0051]] * 12)
    assert P.window_of_edges(L, R) == [int(v) for v in croprule.window_of(np.round(L, 2), np.round(R, 2))]
    img = cv2.imdecode(np.frombuffer(c["jpeg"], np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (768, 576, 3)
    _, _, grey = croprule.cut(rgb, c["window"])
    assert abs(c["grey_share"] - grey) < 1e-12
    assert c["jpeg"] == croprule.encode_jpeg(croprule.cut(rgb, c["window"])[0], 90)
    for k, v in (("visible_share", 0.9), ("parts_share", 0.8), ("state", "stripping_partial"), ("role", "column"),
                 ("storey", 1), ("mode", "target"), ("open_faces", ["+u"])):
        assert c[k] == v, (k, c[k])
    # the walk mode crops too; a drone frame and a frame without a camera storey give none
    assert [x["id"] for x in P.crops_for_frame({**meta, "mode": "walk"}, rgb, scene)] == [7]
    drone = _meta(scene, mode="drone", insts=_good_insts(scene))
    assert P.crops_for_frame(drone, rgb, scene) == []
    # exactly 0.5 counts, just under does not
    m2 = copy.deepcopy(meta)
    m2["instances"][0]["visible_share"] = 0.5
    assert len(P.crops_for_frame(m2, rgb, scene)) == 1
    m2["instances"][0]["visible_share"] = 0.4999
    assert P.crops_for_frame(m2, rgb, scene) == []


HUGE_WINDOW = [-100000, -80000, 106648, 74986]     # the size of gercekci-v2's c061/f0002 window: about 89 GB to cut


def test_window_too_large_rule():
    """A window over MAX_WINDOW_FRAMES frames in area (at least 98.4 % grey padding) is too large to cut."""
    assert P.MAX_WINDOW_FRAMES == 64
    assert not P.window_too_large([0, 0, W, H], W, H)
    assert not P.window_too_large([-3 * W, -3 * H, 5 * W, 5 * H], W, H)        # exactly 64 frames in area
    assert P.window_too_large([-3 * W, -3 * H, 5 * W, 5 * H + 1], W, H)
    assert P.window_too_large(HUGE_WINDOW, 1920, 1080)


def test_crops_for_frame_leaves_out_a_window_too_large_to_cut():
    scene = _scene()
    meta = _meta(scene, insts=_good_insts(scene))
    rgb, _, _, _ = _images(meta)
    real = P._element_window
    try:
        P._element_window = lambda el, pose, cam=None, noise=(0.0, 0.0, 0.0): list(HUGE_WINDOW)
        left = []
        assert P.crops_for_frame(meta, rgb, scene, left_out=left) == []     # croprule.cut is never asked for it
        assert [(x["id"], x["window"]) for x in left] == [(7, HUGE_WINDOW)]
        assert P.crops_for_frame(meta, rgb, scene) == []                    # left_out is optional
    finally:
        P._element_window = real
    left = []
    assert [c["id"] for c in P.crops_for_frame(meta, rgb, scene, left_out=left)] == [7] and left == []


def test_run_counts_windows_too_large_apart_from_missing_silhouettes():
    with _run_dataset() as (ds, scene):
        base = P.run(ds)                                   # the fixture's own problems, with every window cut
        assert base["crops"] == 4, base
        real = P.window_too_large                          # every window too large (the frame checks keep theirs)
        try:
            P.window_too_large = lambda win, width, height: True
            res = P.run(ds, replace=True)
        finally:
            P.window_too_large = real
        with open(os.path.join(ds, "post", "stats.json"), encoding="utf-8") as f:
            st = json.load(f)
        assert res["crops"] == 0 and res["problems"] == base["problems"], (res, base)   # counted, not a problem
        assert st["crop_candidates_window_too_large"] == 4 and st["crop_candidates_without_silhouette"] == 0, st
        with open(os.path.join(ds, "post", "validation.md"), encoding="utf-8") as f:
            md = f.read()
        assert "window is larger than 64 frames in area" in md and ": 4 (counted, not a problem)" in md, md


def test_captions_name_the_storey_stages_and_element_states():
    scene = _scene()
    insts = [_inst(scene, 7, "stripping_partial", 0.9, 0.8, box=[100, 300, 200, 700], distance=3.0),
             _inst(scene, 9, "formwork", 0.9, 0.8, box=[1500, 300, 1700, 700], distance=9.0),
             {"id": 1720, "group": 1720, "kind": "clutter", "role": None, "clutter_kind": "worker", "subkind": None,
              "storey": 1, "state": None, "open_faces": None, "box": [900, 400, 950, 900], "pixels": 9000,
              "visible_share": None, "parts_share": None, "window": None, "distance": 3.0, "plan": [1, 1]}]
    meta = _meta(scene, insts=insts)
    cap = P.captions(meta, scene)
    assert len(cap["tr"]) == 3 and len(cap["en"]) == 3 and len(set(cap["tr"])) == 3 and len(set(cap["en"])) == 3
    for s in cap["tr"]:
        assert "kalıp sökülüyor" in s, s                  # Level 2's stage
        assert "kalıbı kısmen sökülmüş" in s, s           # the column's state
        assert "kolon" in s and "perde" in s and "solda" in s and "sağda" in s, s
        assert "işçi" in s and "beton" in s, s            # the worker, and Level 1 of the building's progress
    for s in cap["en"]:
        assert "stripp" in s and "partly stripped formwork" in s, s
        assert "column" in s and "wall" in s and "left" in s and "right" in s and "worker" in s, s
    rec = cap["record"]
    assert rec["mode"] == "target" and rec["storey_name"] == "Level 2" and rec["storey_state"] == "stripping"
    els = {(e["role"], e["state"], e["position"], e["near"]): e["count"] for e in rec["elements"]}
    assert els == {("column", "stripping_partial", "left", True): 1, ("wall", "formwork", "right", False): 1}, els
    assert rec["clutter"] == {"worker": 1}
    assert [p["state"] for p in rec["progress"]] == ["concrete", "stripping"]
    assert rec["progress"][1]["mixed_share"] == 0.5
    # deterministic, and a drone frame still gets three phrasings of the building's progress
    assert P.captions(meta, scene) == cap
    d = P.captions(_meta(scene, mode="drone", insts=insts), scene)
    assert len(d["tr"]) == 3 and all("kalıp sökülüyor" in s for s in d["tr"]) and d["record"]["storey_name"] is None


def test_check_rules_ports_isValidCombination():
    # the counts stages.js documents: 'rules' 4 (3^n - 1) (n = 4: 320), 'realistic' 4 n^2 + 3 n + 1 (n = 4: 77)
    for n, rules, real in ((1, 8, 8), (2, 32, 23), (3, 104, 46), (4, 320, 77)):
        r = sum(P.check_rules(list(s), "rules") for s in itertools.product(STATES9, repeat=n))
        q = sum(P.check_rules(list(s), "realistic") for s in itertools.product(STATES9, repeat=n))
        assert (r, q) == (rules, real), (n, r, q)
        assert (r, q) == (4 * (3 ** n - 1), 4 * n * n + 3 * n + 1), n
    # the whole storey in formwork: not cast, so only 'empty' stands above it; fine above cast slabs and as the top
    assert P.check_rules(["formwork_deck"], "realistic") and P.check_rules(["concrete", "formwork_deck", "empty"], "realistic")
    assert P.check_rules(["stripping", "formwork_cast", "formwork_deck"], "realistic")
    assert not P.check_rules(["formwork_deck", "starter_bars"], "rules")
    assert not P.check_rules(["formwork_deck", "formwork_deck"], "rules")
    assert P.check_rules(["concrete", "stripping"], "realistic")
    assert not P.check_rules(["starter_bars", "concrete"], "rules")
    assert not P.check_rules(["empty", "empty"], "rules") and not P.check_rules([], "rules")
    assert not P.check_rules(["stripping", "concrete"], "realistic") and P.check_rules(["stripping", "concrete"], "rules")
    assert not P.check_rules(["concrete", "bogus"], "rules") and not P.check_rules("concrete", "rules")
    try:
        P.check_rules(["concrete"], "other")
        raise AssertionError("an unknown list must raise")
    except ValueError:
        pass


def test_validation_passes_a_good_dataset():
    with _dataset() as (ds, scene):
        assert P.validate(ds) == []


def test_validation_catches_a_broken_mask_and_a_rule_break():
    with _dataset() as (ds, scene):
        p = os.path.join(ds, "frames", "c000", "f0000", "inst.png")
        inst = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_UNCHANGED)
        inst[10:20, 10:20] = 4000                                   # id 3999: not in meta
        _write_img(p, inst, ".png")
        problems = P.validate(ds)
        assert _has(problems, "c000/f0000", "inst", "3999"), problems
    with _dataset(combinations=[["starter_bars", "concrete"]]) as (ds, scene):
        problems = P.validate(ds)
        assert _has(problems, "combination", "rule"), problems
    with _dataset(combinations=[["stripping", "concrete"]], list_name="rules") as (ds, scene):
        assert not _has(P.validate(ds), "rule"), "valid under 'rules'"
    with _dataset(combinations=[["stripping", "concrete"]], list_name="realistic") as (ds, scene):
        assert _has(P.validate(ds), "combination", "rule")
    with _dataset() as (ds, scene):                                  # a meta that disagrees with the config
        _rewrite_meta(ds, 0, 0, lambda m: m.update(combination=["concrete", "concrete"]))
        assert _has(P.validate(ds), "combination"), "meta combination differs from config"
    with _dataset() as (ds, scene):                                  # a missing file
        os.remove(os.path.join(ds, "frames", "c000", "f0000", "depth.png"))
        assert _has(P.validate(ds), "depth.png"), "missing file"


def test_validation_checks_the_pages_windows():
    def shift(dx):
        def f(m):
            m["instances"][0]["window"][0] += dx
            m["instances"][0]["window"][2] += dx
        return f
    with _dataset() as (ds, scene):
        _rewrite_meta(ds, 0, 0, shift(2))
        assert P.validate(ds) == [], "2 px apart is within the tolerance"
    with _dataset() as (ds, scene):
        _rewrite_meta(ds, 0, 0, shift(5))
        problems = P.validate(ds)
        assert _has(problems, "c000/f0000", "window", "id 7"), problems

    def away(m):
        m["instances"][0]["window"] = [-3000, 100, -2424, 868]
    with _dataset() as (ds, scene):
        _rewrite_meta(ds, 0, 0, away)
        problems = P.validate(ds)
        assert _has(problems, "window", "misses the frame"), problems
        assert _has(problems, "window", "px"), problems          # also far from croprule's


def _make_verify(ds, frame="c000_f0000", alter=None):
    src = os.path.join(ds, "frames", "c000", "f0000")
    dst = os.path.join(ds, "verify", frame)
    shutil.copytree(src, dst)
    if alter:
        alter(dst)
    return dst


def test_verify_frames_are_compared():
    with _dataset(verify=False) as (ds, scene):
        _make_verify(ds)
        r = P.compare_verify(ds)
        assert r["checked"] == 1 and r["ok"] == 1 and r["failed"] == [], r
        assert P.validate(ds) == []
    with _dataset(verify=False) as (ds, scene):
        def depth(d):
            p = os.path.join(d, "depth.png")
            a = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_UNCHANGED)
            a[305, 805] += 1
            _write_img(p, a, ".png")
        _make_verify(ds, alter=depth)
        r = P.compare_verify(ds)
        assert r["checked"] == 1 and r["ok"] == 0 and len(r["failed"]) == 1 and "depth" in r["failed"][0], r
        assert _has(P.validate(ds), "verify", "c000_f0000", "depth")
    with _dataset(verify=False) as (ds, scene):
        def sem(d):
            p = os.path.join(d, "sem.png")
            a = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_UNCHANGED)
            a[0, 0] = 3
            _write_img(p, a, ".png")
        _make_verify(ds, alter=sem)
        assert "sem" in P.compare_verify(ds)["failed"][0]
    with _dataset(verify=False) as (ds, scene):                       # a mean difference of 3 grey levels fails
        def rgb(d):
            p = os.path.join(d, "rgb.jpg")
            a = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
            _write_img(p, np.clip(a.astype(int) + 3, 0, 255).astype(np.uint8), ".jpg")
        _make_verify(ds, alter=rgb)
        r = P.compare_verify(ds)
        assert r["ok"] == 0 and "rgb" in r["failed"][0], r
    with _dataset(verify=False) as (ds, scene):                       # a tiny mean difference (< 0.5) passes
        def rgb(d):
            p = os.path.join(d, "rgb.jpg")
            a = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
            a[:100, :100] = np.clip(a[:100, :100].astype(int) + 20, 0, 255).astype(np.uint8)   # 20 * 1% = 0.2
            _write_img(p, a, ".jpg")
        _make_verify(ds, alter=rgb)
        r = P.compare_verify(ds)
        assert r["ok"] == 1, r
    with _dataset(verify=False) as (ds, scene):                       # a verify frame without its source
        _make_verify(ds, frame="c000_f0009")
        r = P.compare_verify(ds)
        assert r["checked"] == 1 and r["ok"] == 0 and "source" in r["failed"][0], r


def test_splits_are_deterministic():
    frames = {c: ["frames/c%03d/f%04d" % (c, f) for f in range(3)] for c in range(61)}
    a = P.make_splits(frames, seed=7)
    assert a == P.make_splits(frames, seed=7)
    assert a != P.make_splits(frames, seed=8)
    assert sorted(a["combos"]) == ["test", "train", "val"]
    n = {k: len(v) for k, v in a["combos"].items()}
    assert n == {"train": 49, "val": 6, "test": 6}, n
    seen = [c for k in ("train", "val", "test") for c in a["combos"][k]]
    assert sorted(seen) == list(range(61)), "each combination in exactly one split"
    for k in ("train", "val", "test"):                       # whole combinations: the frame lists follow the combos
        assert a[k] == sorted(p for c in a["combos"][k] for p in frames[c])
    assert a["seed"] == 7 and a["fractions"] == [0.8, 0.1, 0.1]
    # tiny sets: a combination is never split, train never empty
    one = P.make_splits({0: ["frames/c000/f0000"]}, seed=1)
    assert one["train"] == ["frames/c000/f0000"] and one["val"] == [] and one["test"] == []
    two = P.make_splits({0: ["a"], 1: ["b"]}, seed=1)
    assert len(two["train"]) >= 1 and sorted(two["train"] + two["val"] + two["test"]) == ["a", "b"]


def _big_dataset_frames(scene):
    out = []
    state1 = ("stripping", "concrete")
    for ci in range(2):
        for fi in range(2):
            out.append((ci, fi, _meta(scene, combo=ci, frame=fi, insts=_good_insts(scene, state1[ci]),
                                      combination=["concrete", state1[ci]])))
    for ci in range(2):
        out.append((ci, 2, _meta(scene, combo=ci, frame=2, mode="drone", insts=_good_insts(scene, state1[ci]),
                                 combination=["concrete", state1[ci]])))
    return out


def _run_dataset(**kw):
    scene = _scene()
    return _dataset(frames=_big_dataset_frames(scene),
                    combinations=[["concrete", "stripping"], ["concrete", "concrete"]], per_combo=3, **kw)


def test_run_writes_the_outputs_and_swaps_folders():
    with _run_dataset() as (ds, scene):
        before = sorted(os.listdir(ds))
        res = P.run(ds)
        post = os.path.join(ds, "post")
        for name in ("manifest.csv", "captions.jsonl", "stats.json", "validation.md", "splits.json"):
            assert os.path.isfile(os.path.join(post, name)), name
        assert sorted(os.listdir(ds)) == sorted(before + ["post"])        # nothing else written next to frames
        crops = sorted(os.listdir(os.path.join(post, "crops", "c000")))
        assert crops == ["f0000_7.jpg", "f0001_7.jpg"], crops
        assert sorted(os.listdir(os.path.join(post, "crops", "c001"))) == ["f0000_7.jpg", "f0001_7.jpg"]
        rows = list(csv.DictReader(open(os.path.join(post, "manifest.csv"), encoding="utf-8", newline="")))
        assert sum(r["kind"] == "frame" for r in rows) == 6 and sum(r["kind"] == "crop" for r in rows) == 4, rows
        crow = [r for r in rows if r["kind"] == "crop"][0]
        for k in ("grey_share", "visible_share", "parts_share", "state", "role", "storey", "open_faces", "mode",
                  "window", "crop", "combo", "frame"):
            assert k in crow, k
        assert crow["crop"] == "crops/c000/f0000_7.jpg" and float(crow["visible_share"]) == 0.9
        caps = [json.loads(l) for l in open(os.path.join(post, "captions.jsonl"), encoding="utf-8")]
        assert len(caps) == 6 and caps[0]["path"] == "frames/c000/f0000" and len(caps[0]["tr"]) == 3
        stats = json.load(open(os.path.join(post, "stats.json"), encoding="utf-8"))
        assert stats["frames"] == 6 and stats["crops"] == 4 and stats["modes"] == {"drone": 2, "target": 4}, stats
        assert stats["verify"] == {"checked": 1, "ok": 1, "failed": 0}, stats["verify"]
        sp = json.load(open(os.path.join(post, "splits.json"), encoding="utf-8"))
        assert sorted(sp["train"] + sp["val"] + sp["test"]) == sorted(
            "frames/c%03d/f%04d" % (c, f) for c, f in itertools.product((0, 1), (0, 1, 2)))
        assert "problems" in res and res["problems"] == 0, res
        assert "0 problems" in open(os.path.join(post, "validation.md"), encoding="utf-8").read()
        # a second run refuses and changes nothing
        stamp = os.path.getmtime(os.path.join(post, "stats.json"))
        try:
            P.run(ds)
            raise AssertionError("must refuse")
        except P.PostError as e:
            assert "--replace" in str(e) and "post" in str(e)
        assert os.path.getmtime(os.path.join(post, "stats.json")) == stamp and not os.path.exists(ds + "/post.new")
        # --replace: written in post.new, then swapped; the old one is kept as post.prev (replacing an older one)
        os.makedirs(os.path.join(ds, "post.prev"))
        open(os.path.join(ds, "post.prev", "old.txt"), "w").write("older")
        open(os.path.join(post, "marker.txt"), "w").write("first")
        P.run(ds, replace=True)
        assert os.path.isfile(os.path.join(ds, "post.prev", "marker.txt"))
        assert not os.path.exists(os.path.join(ds, "post.prev", "old.txt"))
        assert os.path.isfile(os.path.join(post, "stats.json")) and not os.path.exists(os.path.join(post, "marker.txt"))
        assert not os.path.exists(os.path.join(ds, "post.new"))
        assert sorted(os.listdir(ds)) == sorted(before + ["post", "post.prev"])


def test_run_refuses_before_writing_when_the_disk_would_fill():
    with _run_dataset() as (ds, scene):
        real = P._free_bytes
        try:
            P._free_bytes = lambda path: 20 * 1024 ** 3 + 3 * 100_000      # 4 crops need 400 KB: 100 KB short
            try:
                P.run(ds)
                raise AssertionError("must refuse")
            except P.PostError as e:
                assert "20 GB" in str(e), str(e)
            assert not any(n.startswith("post") for n in os.listdir(ds)), os.listdir(ds)
            P._free_bytes = lambda path: 20 * 1024 ** 3 + 4 * 100_000
            P.run(ds)
            assert os.path.isdir(os.path.join(ds, "post"))
        finally:
            P._free_bytes = real


def test_run_reports_problems_in_validation_md():
    with _run_dataset() as (ds, scene):
        _rewrite_meta(ds, 0, 0, lambda m: m["instances"][0]["window"].__setitem__(0, m["instances"][0]["window"][0] + 9))
        res = P.run(ds)
        assert res["problems"] == 1, res
        md = open(os.path.join(ds, "post", "validation.md"), encoding="utf-8").read()
        assert "1 problems" in md and "window" in md


def test_validation_compares_the_masks_with_meta_both_ways():
    # a good frame with a formed wall drawn in two classes (panels and soldiers) and a concrete column with bars
    with _dataset() as (ds, scene):
        def two(sem):
            sem[300:700, 1000:1010] = 7                              # the wall's soldiers
            sem[300:310, 100:200] = 8                                # continuity bars on the storey-0 column
        _rewrite_image(ds, 0, 0, "sem.png", two)
        assert P.validate(ds) == [], P.validate(ds)
    # a meta instance that is not in inst.png
    with _dataset() as (ds, scene):
        def gone(inst):
            inst[inst == 11] = 0                                     # the beam, id 10
        _rewrite_image(ds, 0, 0, "inst.png", gone)
        _rewrite_image(ds, 0, 0, "sem.png", lambda sem: sem.__setitem__((slice(300, 400), slice(300, 400)), 255))
        _rewrite_image(ds, 0, 0, "depth.png", lambda d: d.__setitem__((slice(300, 400), slice(300, 400)), 0))
        problems = P.validate(ds)
        assert _has(problems, "c000/f0000", "id 10", "not in inst.png"), problems
        assert not _has(problems, "sha256") and not _has(problems, "sky"), problems
    # pixels and box against the mask
    with _dataset() as (ds, scene):
        _rewrite_meta(ds, 0, 0, lambda m: m["instances"][0].__setitem__("pixels", m["instances"][0]["pixels"] + 1))
        problems = P.validate(ds)
        assert _has(problems, "c000/f0000", "id 7", "pixels", "40001", "40000"), problems
        assert len(problems) == 1, problems
    with _dataset() as (ds, scene):
        _rewrite_meta(ds, 0, 0, lambda m: m["instances"][0].__setitem__("box", [800, 300, 901, 700]))
        problems = P.validate(ds)
        assert _has(problems, "c000/f0000", "id 7", "box"), problems
        assert len(problems) == 1, problems
    with _dataset() as (ds, scene):                                  # the mask moved by one pixel row: box only
        def grow(inst):
            inst[299, 800] = 8
            inst[699, 800] = 0
        _rewrite_image(ds, 0, 0, "inst.png", grow)
        _rewrite_image(ds, 0, 0, "sem.png", lambda sem: sem.__setitem__((299, 800), 3))
        _rewrite_image(ds, 0, 0, "sem.png", lambda sem: sem.__setitem__((699, 800), 255))
        _rewrite_image(ds, 0, 0, "depth.png", lambda d: d.__setitem__((299, 800), 6000))
        _rewrite_image(ds, 0, 0, "depth.png", lambda d: d.__setitem__((699, 800), 0))
        problems = P.validate(ds)
        assert _has(problems, "id 7", "box", "[800, 299, 900, 700]"), problems
        assert not _has(problems, "id 7", "pixels"), problems


def test_validation_checks_the_class_of_every_instance_and_the_sky():
    cases = (
        ("a column drawn as a wall", lambda sem: sem.__setitem__((slice(300, 320), slice(800, 900)), 4), ("id 7", "class", "wall")),
        ("a formed wall with a concrete body", lambda sem: sem.__setitem__((slice(300, 320), slice(1000, 1100)), 4), ("id 9", "class", "wall")),
        ("a concrete column with formwork panels", lambda sem: sem.__setitem__((slice(300, 320), slice(100, 200)), 6), ("id 8", "class", "panel")),
        ("a beam drawn as a slab", lambda sem: sem.__setitem__((slice(300, 400), slice(300, 400)), 1), ("id 10", "class", "slab")),
        ("a class the page does not have", lambda sem: sem.__setitem__((0, 0), 77), ("sem.png", "77")),
    )
    for what, change, words in cases:
        with _dataset() as (ds, scene):
            _rewrite_image(ds, 0, 0, "sem.png", change)
            problems = P.validate(ds)
            assert _has(problems, "c000/f0000", *words), (what, problems)
    with _dataset() as (ds, scene):                                  # sky inside an instance
        _rewrite_image(ds, 0, 0, "sem.png", lambda sem: sem.__setitem__((slice(300, 310), slice(800, 810)), 255))
        problems = P.validate(ds)
        assert _has(problems, "c000/f0000", "sky", "100", "instance"), problems
    with _dataset() as (ds, scene):                                  # sky with a depth
        _rewrite_image(ds, 0, 0, "depth.png", lambda d: d.__setitem__((slice(0, 2), slice(0, 5)), 4000))
        problems = P.validate(ds)
        assert _has(problems, "c000/f0000", "sky", "10", "depth"), problems
        assert len(problems) == 1, problems
    # clutter and the page's props: a worker 12, other clutter 11, a prop 9
    scene = P_scene = _scene()
    extra = [{"id": 1720, "group": 1720, "kind": "clutter", "role": None, "clutter_kind": "worker", "subkind": None,
              "storey": 1, "state": None, "open_faces": None, "box": [900, 800, 950, 900], "pixels": 5000,
              "visible_share": None, "parts_share": None, "window": None, "distance": 3.0, "plan": [1, 1]},
             {"id": 1721, "group": 1721, "kind": "clutter", "role": None, "clutter_kind": "debris", "subkind": None,
              "storey": 1, "state": None, "open_faces": None, "box": [1000, 800, 1050, 900], "pixels": 5000,
              "visible_share": None, "parts_share": None, "window": None, "distance": 3.0, "plan": [1, 1]},
             {"id": 1700, "group": 1700, "kind": "prop", "role": "prop", "clutter_kind": None, "subkind": None,
              "storey": 1, "state": "prop", "open_faces": None, "box": [1100, 800, 1110, 900], "pixels": 1000,
              "visible_share": None, "parts_share": None, "window": None, "distance": 3.0, "plan": [1, 1]}]
    frames = [(0, 0, _meta(P_scene, insts=_good_insts(scene) + extra))]
    with _dataset(frames=frames) as (ds, scene):
        assert P.validate(ds) == [], P.validate(ds)
        _rewrite_image(ds, 0, 0, "sem.png", lambda sem: sem.__setitem__((slice(800, 900), slice(900, 950)), 11))
        problems = P.validate(ds)
        assert _has(problems, "id 1720", "class", "material") and len(problems) == 1, problems


def test_the_storey_state_mirrors_know_the_whole_storey_in_formwork():
    # stages.js STOREY_STATES, in its order, and the two name tables (STOREY_WORDS; the English ones are Python's)
    assert list(P.STOREY_STATES) == STATES9
    assert list(P.STOREY_TR) == STATES9 and list(P.STOREY_EN) == STATES9
    assert set(P.ELEMENT_STATES_OF) == set(STATES9)
    assert P.STOREY_TR["formwork_deck"] == "tüm kat kalıpta"
    assert P.STOREY_EN["formwork_deck"] == "whole storey in formwork"
    assert P.ELEMENT_STATES_OF["formwork_deck"] == ("formwork",)
    assert "formwork_deck" not in P.SLAB_CAST and "formwork_deck" not in P.FORMS_UNDER_SLAB
    assert "formwork_deck" not in P.STRIPPED_COLUMNS
    # a column in formwork fits such a storey; a concrete one or starter bars do not
    scene = _scene()
    for state, fits in (("formwork", True), ("concrete", False), ("starter_bars", False), ("erection_partial", False)):
        meta = _meta(scene, combination=("concrete", "formwork_deck"), insts=[_inst(scene, 7, state, 0.9, 0.8)])
        assert (P._state_problems("t", meta) == []) == fits, (state, P._state_problems("t", meta))


def test_a_slab_or_beam_drawn_as_its_formwork_is_a_panel():
    # the ceiling of a storey that is all in formwork (datagen_run.js describeInstances: state 'formwork'): the page
    # draws plywood under the slab's or beam's id (class panel 6), never the concrete body
    for role in ("slab", "beam"):
        inst = {"kind": "element", "role": role, "state": "formwork"}
        assert P.allowed_classes(inst) == {P.C_PANEL}, role
    # every other rule stays
    assert P.allowed_classes({"kind": "element", "role": "slab", "state": "concrete"}) == {P.C_SLAB}
    assert P.allowed_classes({"kind": "element", "role": "beam", "state": "concrete"}) == {P.C_BEAM}
    assert P.allowed_classes({"kind": "element", "role": "slab", "state": None}) == {P.C_SLAB}
    assert P.allowed_classes({"kind": "element", "role": "stair", "state": "formwork"}) == {P.C_OTHER}
    assert P.allowed_classes({"kind": "element", "role": "column", "state": "formwork"}) == {
        P.C_REBAR, P.C_PANEL, P.C_FORMWORK, P.C_KICKER}
    assert P.allowed_classes({"kind": "prop", "role": "prop", "state": "prop"}) == {P.C_PROP}
    # through validate: the beam (id 10) labelled 'formwork' must be drawn as panels, and as nothing else
    box = (slice(300, 400), slice(300, 400))
    with _dataset() as (ds, scene):
        _rewrite_meta(ds, 0, 0, lambda m: m["instances"][3].update(state="formwork"))
        problems = P.validate(ds)
        assert _has(problems, "c000/f0000", "id 10", "class", "beam") and len(problems) == 1, problems
        _rewrite_image(ds, 0, 0, "sem.png", lambda sem: sem.__setitem__(box, 6))
        assert P.validate(ds) == [], P.validate(ds)
    with _dataset() as (ds, scene):                                  # and a concrete beam is never panels
        _rewrite_image(ds, 0, 0, "sem.png", lambda sem: sem.__setitem__(box, 6))
        problems = P.validate(ds)
        assert _has(problems, "c000/f0000", "id 10", "class", "panel") and len(problems) == 1, problems


def test_validation_checks_element_states_against_their_storey():
    def set_inst(k, **kw):
        return lambda m: m["instances"][k].update(kw)
    bad = (
        ("a formed column on a concrete storey", set_inst(2, state="formwork"), ("id 8", "state", "formwork", "concrete")),
        ("starter bars on a stripping storey", set_inst(0, state="starter_bars", open_faces=[]), ("id 7", "state", "starter_bars", "stripping")),
        ("the other half state", set_inst(0, state="erection_partial"), ("id 7", "state", "erection_partial", "stripping")),
        ("no state", set_inst(1, state=None), ("id 9", "state")),
        ("a half state without an open face", set_inst(0, open_faces=[]), ("id 7", "open_faces")),
        ("a half state with four open faces", set_inst(0, open_faces=["+u", "-u", "+v", "-v"]), ("id 7", "open_faces")),
        ("a face twice", set_inst(0, open_faces=["+u", "+u"]), ("id 7", "open_faces")),
        ("an unknown face", set_inst(0, open_faces=["+w"]), ("id 7", "open_faces")),
        ("open faces on a whole state", set_inst(1, open_faces=["+u"]), ("id 9", "open_faces")),
    )
    for what, change, words in bad:
        with _dataset() as (ds, scene):
            _rewrite_meta(ds, 0, 0, change)
            problems = P.validate(ds)
            assert _has(problems, "c000/f0000", *words), (what, problems)
    for faces in (["-v"], ["+u", "-v"], ["+u", "-u", "+v"]):         # 1 to 3 distinct faces are fine
        with _dataset() as (ds, scene):
            _rewrite_meta(ds, 0, 0, set_inst(0, open_faces=faces))
            assert P.validate(ds) == [], (faces, P.validate(ds))
    # every storey state with the element states it allows (stages.js ELEMENT_OF_STOREY and MIXED_ELEMENT)
    assert P.ELEMENT_STATES_OF == {
        "concrete": ("concrete",), "concrete_open": ("concrete",), "formwork_cast": ("formwork",),
        "formwork_open": ("formwork",), "formwork_deck": ("formwork",), "starter_bars": ("starter_bars",),
        "stripping": ("concrete", "formwork", "stripping_partial"),
        "erection": ("formwork", "starter_bars", "erection_partial"), "empty": ()}
    # a column or wall on an empty storey is a problem whatever its state; a beam's state is not judged by its storey
    with _dataset(combinations=[["concrete", "starter_bars"]]) as (ds, scene):
        assert P.validate(ds) == [], P.validate(ds)
        _rewrite_meta(ds, 0, 0, lambda m: m["storeys"][1].update(state="empty"))
        problems = P.validate(ds)
        assert _has(problems, "id 7", "state", "empty") and _has(problems, "id 9", "state", "empty"), problems
        assert not _has(problems, "id 10"), problems


def test_an_empty_verify_folder_is_a_problem_and_the_exit_code_says_so():
    with _run_dataset(verify=False) as (ds, scene):
        problems = P.validate(ds)
        assert len(problems) == 1 and "Doğrula çalıştırılmamış" in problems[0], problems
        code = P.main([ds])
        assert code != 0, code
        md = open(os.path.join(ds, "post", "validation.md"), encoding="utf-8").read()
        assert "1 problems" in md and "Doğrula çalıştırılmamış" in md, md
        os.makedirs(os.path.join(ds, "verify"))                      # an empty folder is the same
        assert _has(P.validate(ds), "Doğrula çalıştırılmamış")
        _make_verify(os.path.join(ds), frame="c000_f0000")
        assert P.validate(ds) == []
        assert P.main([ds, "--replace"]) == 0
    with _run_dataset() as (ds, scene):                              # any other problem also gives a non-zero code
        _rewrite_meta(ds, 0, 0, lambda m: m["instances"][0].__setitem__("pixels", 1))
        assert P.main([ds]) != 0


def test_validation_compares_the_files_with_their_sha256_in_meta():
    with _dataset() as (ds, scene):
        folder = os.path.join(ds, "frames", "c000", "f0000")
        p = os.path.join(folder, "rgb.jpg")
        a = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
        a[0, 0] = (1, 2, 3)
        _write_img(p, a, ".jpg")                                     # the file changed after the server hashed it
        problems = P.validate(ds)
        assert _has(problems, "c000/f0000", "rgb.jpg", "sha256"), problems
        assert not _has(problems, "sem.png", "sha256"), problems
    for name in ("sem.png", "inst.png", "depth.png"):
        with _dataset() as (ds, scene):
            _rewrite_meta(ds, 0, 0, lambda m: m["files"].__setitem__(name, "0" * 64))
            problems = P.validate(ds)
            assert _has(problems, "c000/f0000", name, "sha256") and len(problems) == 1, problems
    with _dataset() as (ds, scene):                                  # a meta without the record
        _rewrite_meta(ds, 0, 0, lambda m: m["files"].pop("inst.png"))
        assert _has(P.validate(ds), "c000/f0000", "inst.png", "sha256")
    with _dataset() as (ds, scene):
        _rewrite_meta(ds, 0, 0, lambda m: m.pop("files"))
        problems = P.validate(ds)
        assert all(_has(problems, "c000/f0000", n, "sha256") for n in IMAGE_FILES), problems


def test_run_drops_each_crops_jpeg_bytes_once_the_file_is_written():
    with _run_dataset() as (ds, scene):
        real, seen = P.crops_for_frame, []

        def spy(meta, bgr, scn, **kw):
            out = real(meta, bgr, scn, **kw)
            assert all(isinstance(c.get("jpeg"), bytes) and c["jpeg"] for c in out)
            seen.extend(out)
            return out
        try:
            P.crops_for_frame = spy
            res = P.run(ds)
        finally:
            P.crops_for_frame = real
        assert res["crops"] == 4 and len(seen) == 4, (res, len(seen))
        assert not any("jpeg" in c for c in seen), "the JPEG bytes of every crop must be dropped after the write"
        for c in ("c000/f0000_7.jpg", "c001/f0001_7.jpg"):           # and the files are whole
            img = cv2.imdecode(np.fromfile(os.path.join(ds, "post", "crops", c), np.uint8), cv2.IMREAD_COLOR)
            assert img is not None and img.shape == (768, 576, 3), c


# ------------------------------------------------------------------------------------------------ replay datasets
# A synthetic replay tree (TWIN_DESIGN.md §8, §9): a scene whose box targets carry target_key, a 3-row table per
# kind, the views of the floor, the course crops' manifest and flags. Nothing real is read.

CAM1 = {"width": W, "height": H, "fx": 976.0772588472522, "fy": 986.3235067609775, "cx": 960, "cy": 540}
R_T = (1.0, 1.5, 9.0)
R_FRAMES = ["Kat_1d_%04d_t%07.2fs.jpg" % (i + 1, t) for i, t in enumerate(R_T)]
R_EXCLUDED = "Kat_1d_0099_t0050.00s.jpg"
R_POSES = [dict(POSE), dict(POSE, x=5.2, yaw_deg=1.0), dict(POSE, x=4.8, y=0.3, yaw_deg=-2.0, roll_deg=4.0)]
R_KEYS = [["S9001", "P7@3"], ["S9001"], []]
R_NOISE = {0: (0.02, -0.01, 0.4), 1: (-0.03, 0.02, -0.6)}       # tour: (dx, dy, dpsi_deg)
R_MIXED = [["stripping", "erection"], ["starter_bars", "empty"]]
R_KEY_ID = {"S9001": 7, "P7@3": 9}


def _replay_scene():
    els = [
        {"id": 7, "role": "column", "storey": 1, "obb": _obb(10.0, 0.0), "target_key": "S9001", "twin": True},
        {"id": 8, "role": "column", "storey": 0, "obb": _obb(10.0, 2.0)},
        {"id": 9, "role": "column", "storey": 1, "obb": _obb(12.0, -2.0, a=1.0, b=0.1), "target_key": "P7@3",
         "twin": True},
        {"id": 10, "role": "beam", "storey": 1, "obb": _obb(9.0, 1.0, a=1.5, b=0.1)},
        {"id": 11, "role": "column", "storey": 1, "obb": _obb(14.0, 3.0)},                 # a core column: no key
        {"id": 12, "role": "column", "storey": 2, "obb": _obb(10.5, 0.5), "target_key": "S9001", "twin": True},
    ]
    return {"format": "x", "storeys": [{"name": "Level %d" % (k + 1)} for k in range(3)], "elements": els}


def _rwindow(el, pose, cam=CAM1, noise=(0.0, 0.0, 0.0)):
    """The croprule chain with a pinhole camera of the given intrinsics, at pose + (dx, dy, dpsi_deg)."""
    o = el["obb"]
    u = np.array([o["ux"], o["uy"]])
    v = np.array([-o["uy"], o["ux"]])
    c = np.array([o["cx"], o["cy"]])
    corners = np.array([c + o["a"] * u + o["b"] * v, c - o["a"] * u + o["b"] * v, c - o["a"] * u - o["b"] * v,
                        c + o["a"] * u - o["b"] * v])
    R = croprule.cam_matrix(math.radians(pose["yaw_deg"] + noise[2]), math.radians(pose["pitch_deg"]),
                            math.radians(pose["roll_deg"]))
    C = np.array([pose["x"] + noise[0], pose["y"] + noise[1], pose["h"]])
    sp = croprule.silhouette_points(corners, c, C, R, croprule.Camera(cam["fx"], cam["fy"], cam["cx"], cam["cy"]))
    L, Rr = np.round(np.asarray(sp[0], float), 2), np.round(np.asarray(sp[1], float), 2)
    return [int(x) for x in croprule.window_of(L, Rr)]


def _el(scene, id_):
    return next(e for e in scene["elements"] if e["id"] == id_)


def _replay_table(kind, name):
    rows = []
    for i, p in enumerate(R_POSES):
        rows.append({"row": i, "frame": R_FRAMES[i], "t_s": R_T[i], "x": p["x"], "y": p["y"], "z": p["z"],
                     "h": p["h"], "yaw_deg": p["yaw_deg"], "pitch_deg": p["pitch_deg"], "roll_deg": p["roll_deg"],
                     "exposure": 0.9 * 2 ** (0.1 * (i - 1)), "plan_x": p["x"] - 11.9219, "plan_y": p["y"] - 19.7858,
                     "flags": {"rolled": i == 2, "has_views": bool(R_KEYS[i]), "outside_slab": False,
                               "over_hole": False, "near_element": False},
                     "crop_keys": list(R_KEYS[i])})
    if kind == "twin":
        states = {"storey_keys": ["concrete", "stripping", "empty"],
                  "elements": [{"id": 7, "key": "S9001", "state": "formwork", "open_faces": None, "source": "label"},
                               {"id": 9, "key": "P7@3", "state": "stripping_partial", "open_faces": None,
                                "source": "mapped"},
                               {"id": 11, "key": None, "state": "concrete", "open_faces": None, "source": "default"}]}
    else:
        states = {"range": [1, 2], "list": "realistic", "combinations": copy.deepcopy(R_MIXED),
                  "row_combo": [0, 1, 0],
                  "mixed_settings": [[{"share": 0.5, "frontDir": 1.0, "halfShare": 0.15, "frontSeed": 3},
                                      {"share": 0.4, "frontDir": 2.0, "halfShare": 0.15, "frontSeed": 4}],
                                     [None, None]]}
    return {"format": "cmp728-replay/1", "name": name, "kind": kind, "floor": "Kat_1", "floor_code": "1d",
            "tour": "K2A_1d_gate_a", "scene": "scn1", "shift": [11.9219, 19.7858], "camera_storey": 1,
            "floor_top": 0.6, "seed": 1, "camera": dict(CAM1),
            "draw": {"sun": {"elevation": 56, "azimuth": 22, "compass_azimuth": 158, "assumed": True},
                     "clutter_density": 1.5, "seeds": {"geometry": 11, "plywood": 22, "clutter": 33}},
            "keep_out": [{"storey": 1, "x": 5.0, "y": 0.0, "r": 0.4}],
            "states": states, "rows": rows, "excluded": [{"frame": R_EXCLUDED, "reason": "offlevel"}],
            "inputs": {}}


CLUTTER = {"id": 20001, "group": 20001, "kind": "clutter", "role": None, "clutter_kind": "debris", "subkind": None,
           "storey": 1, "state": None, "open_faces": None, "box": [1500, 800, 1550, 900], "pixels": 5000,
           "visible_share": None, "parts_share": None, "window": None, "distance": 3.0, "plan": [7.0, 1.0],
           "obb": {"cx": 7.0, "cy": 1.0, "ux": 1.0, "uy": 0.0, "a": 0.3, "b": 0.2}}


def _replay_meta(scene, table, i, sha):
    """The meta.json of row i as the page writes a replay frame (mode 'replay', combo 0, frame = row)."""
    kind, r = table["kind"], table["rows"][i]
    pose = {k: r[k] for k in ("x", "y", "z", "h", "yaw_deg", "pitch_deg", "roll_deg")}
    if kind == "twin":
        keys = list(table["states"]["storey_keys"])
        st = {e["id"]: e["state"] for e in table["states"]["elements"]}
        faces = {e["id"]: e["open_faces"] for e in table["states"]["elements"]}
        comb = None
    else:
        comb = table["states"]["combinations"][table["states"]["row_combo"][i]]
        keys = ["concrete"] + list(comb)
        st = {"stripping": {7: "stripping_partial", 9: "formwork", 11: "concrete"},
              "starter_bars": {7: "starter_bars", 9: "starter_bars", 11: "starter_bars"}}.get(
                  comb[0], {7: "concrete", 9: "concrete", 11: "concrete"})
        faces = {}
    insts = []
    for id_, box in ((7, [800, 300, 900, 700]), (9, [1000, 300, 1100, 700]), (11, [1300, 300, 1350, 700])):
        el = _el(scene, id_)
        cand = el.get("target_key") in r["crop_keys"]
        d = _inst(scene, id_, st.get(id_, "concrete"), 0.9 if cand else None, 0.8 if cand else None, pose=pose,
                  box=box, storey_state=keys[1])
        d["window"] = _rwindow(el, pose, table["camera"]) if cand else None
        if faces.get(id_) is not None:
            d["open_faces"] = list(faces[id_])
        insts.append(d)
    insts.append(_inst(scene, 8, "concrete", None, None, storey=0, box=[100, 300, 200, 700], storey_state=keys[0]))
    insts.append(_inst(scene, 10, "concrete", None, None, box=[300, 300, 400, 400], storey_state=keys[1]))
    insts.append(copy.deepcopy(CLUTTER))
    insts.sort(key=lambda d: d["id"])
    storeys = [{"index": k, "name": "Level %d" % (k + 1), "state": s, "slab_above": s in P.SLAB_CAST, "floor": True,
                "mixed": None} for k, s in enumerate(keys)]
    return {"dataset": table["name"], "scene": "scn1", "seed": 1, "combo": 0, "frame": i, "draw": 0, "verify": False,
            "combination": ["replay"], "mode": "replay", "planned_mode": "replay", "fallback": None, "target": None,
            "camera": {"pose": pose, "intrinsics": dict(table["camera"]), "storey": 1, "storey_name": "Level 2",
                       "exposure": r["exposure"]},
            "storeys": storeys,
            "scene_draw": {"seeds": dict(table["draw"]["seeds"]), "sun_elevation": 56, "sun_azimuth": 22,
                           "clutter_density": 1.5, "requested": list(keys), "mixed": [None] * len(keys)},
            "replay": {"table": table["name"], "table_sha256": sha, "kind": kind, "floor": table["floor"], "row": i,
                       "frame": r["frame"], "t_s": r["t_s"], "flags": dict(r["flags"]),
                       "combination": None if comb is None else list(comb)},
            "instances": insts, "files": {}}


def _real_rows(scene, offset=(3, 0, 3, 0)):
    """(views rows, course manifest rows, flags rows) of the synthetic floor. The stored real window of every view
    is the pinhole window plus `offset` (the real camera's lens is not rendered: check B measures the difference);
    a noise row's stored window is the pinhole window at its noise triple, exactly."""
    views, man, flags = [], [], []
    for i, keys in enumerate(R_KEYS):
        for key in keys:
            w = _rwindow(_el(scene, R_KEY_ID[key]), R_POSES[i])
            views.append({"floor": "1d", "frame": R_FRAMES[i], "key": key, "item": "1d_%s_t%07.2f" % (key, R_T[i]),
                          "window": [a + b for a, b in zip(w, offset)], "t": R_T[i], "in_t3": i == 0,
                          "in_pool": True, "test_column": key == "S9001",
                          "pose": {"x_m": R_POSES[i]["x"] - 11.9219, "y_m": R_POSES[i]["y"] - 19.7858,
                                   "heading_deg": R_POSES[i]["yaw_deg"], "cam_h_m": R_POSES[i]["h"],
                                   "roll_deg": -R_POSES[i]["roll_deg"]}})
    views.append({"floor": "1d", "frame": R_EXCLUDED, "key": "S9001", "item": "1d_S9001_t0050.00",
                  "window": [0, 0, 600, 800], "t": 50.0, "in_t3": False, "in_pool": False, "test_column": True,
                  "pose": {}})
    views.append({"floor": "2d", "frame": "Kat_2d_0001_t0001.00s.jpg", "key": "S9001", "item": "2d_S9001_t0001.00",
                  "window": [0, 0, 600, 800], "t": 1.0, "in_t3": False, "in_pool": False, "test_column": False,
                  "pose": {}})

    def course(variant, tour, i, noise, floor="Kat_1", code="1d"):
        w = _rwindow(_el(scene, 7), R_POSES[i], noise=noise)
        cid = "%s_%s_S9001_tour%d" % (variant, code, tour)
        man.append({"crop_id": cid, "variant": variant, "floor": floor, "tour": tour, "column_id": code + "_S9001",
                    "view_item": "%s_S9001_t%07.2f" % (code, R_T[i]), "frame": R_FRAMES[i].replace("1d", code),
                    "frame_path": "x", "noise_dx": noise[0], "noise_dy": noise[1], "noise_dpsi_deg": noise[2],
                    "x0": w[0], "y0": w[1], "x1": w[2], "y1": w[3], "crop_path": "x", "sha256": "0" * 64})
        flags.append({"crop_id": cid, "column_id": code + "_S9001", "test_column": 1, "near_sealed": int(tour == 1)})
    course("zero", 0, 0, (0.0, 0.0, 0.0))
    course("noise", 0, 0, R_NOISE[0])
    course("noise", 1, 1, R_NOISE[1])
    course("zero", 2, 0, (0.0, 0.0, 0.0), floor="Kat_2", code="2d")       # the other floor: never used
    return views, man, flags


MAN_COLS = ["crop_id", "variant", "floor", "tour", "column_id", "view_item", "frame", "frame_path", "noise_dx",
            "noise_dy", "noise_dpsi_deg", "x0", "y0", "x1", "y1", "crop_path", "sha256"]


class _Tree:
    pass


@contextlib.contextmanager
def _replay_tree(kinds=("twin",), offset=(3, 0, 3, 0), table_edit=None, verify=True, views_edit=None,
                 scene_edit=None):
    """A temp tree root/{scenes/scn1, replay/<name>.json(.sha256), real/{views.json, crops_manifest.csv,
    crops_flags.csv}, datasets/<name>}; yields an object with ds[kind], tables[kind], sha[kind], scene, real (the
    real_inputs paths) and replay_dir. table_edit(kind, table) changes a table before it is written and rendered."""
    root = tempfile.mkdtemp(prefix="dgreplay_")
    try:
        t = _Tree()
        t.root, t.scene, t.ds, t.tables, t.sha = root, _replay_scene(), {}, {}, {}
        if scene_edit:
            scene_edit(t.scene)
        os.makedirs(os.path.join(root, "scenes", "scn1"))
        with open(os.path.join(root, "scenes", "scn1", "scene.json"), "w", encoding="utf-8") as f:
            json.dump(t.scene, f)
        t.replay_dir = os.path.join(root, "replay")
        os.makedirs(t.replay_dir)
        real = os.path.join(root, "real")
        os.makedirs(real)
        views, man, flags = _real_rows(t.scene, offset)
        if views_edit:
            views_edit(views, man, flags)
        t.real = {"views": os.path.join(real, "views.json"), "manifest": os.path.join(real, "crops_manifest.csv"),
                  "flags": os.path.join(real, "crops_flags.csv")}
        with open(t.real["views"], "w", encoding="utf-8") as f:
            json.dump({"n": len(views), "views": views}, f)
        with open(t.real["manifest"], "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, MAN_COLS, lineterminator="\n")
            w.writeheader()
            w.writerows(man)
        with open(t.real["flags"], "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, ["crop_id", "column_id", "test_column", "near_sealed"], lineterminator="\n")
            w.writeheader()
            w.writerows(flags)
        for kind in kinds:
            name = "kat1-%s" % kind
            table = _replay_table(kind, name)
            if table_edit:
                table_edit(kind, table)
            tp = os.path.join(t.replay_dir, name + ".json")
            with open(tp, "w", encoding="utf-8") as f:
                json.dump(table, f)
            sha = _sha(tp)
            with open(tp + ".sha256", "w", encoding="utf-8") as f:
                f.write(sha + "\n")
            ds = os.path.join(root, "datasets", name)
            os.makedirs(ds)
            cfg = {"version": 1, "replay": {"table": name, "sha256": sha, "kind": kind}, "scene": "scn1", "seed": 1,
                   "framesPerCombination": len(table["rows"]), "combinations": [["replay"]], "estimateBytes": 1}
            with open(os.path.join(ds, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg, f)
            for i in range(len(table["rows"])):
                m = _replay_meta(t.scene, table, i, sha)
                rgb, sem, inst, depth = _images(m)
                _write_frame(os.path.join(ds, "frames", "c000", "f%04d" % i), m, rgb, sem, inst, depth)
            if verify:
                shutil.copytree(os.path.join(ds, "frames", "c000", "f0000"), os.path.join(ds, "verify", "c000_f0000"))
            t.ds[kind], t.tables[kind], t.sha[kind] = ds, table, sha
        yield t
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _vr(t, kind="twin"):
    return P.validate_replay(t.ds[kind], real_inputs=t.real)


def test_replay_crops_zero_and_noise():
    scene = _replay_scene()
    table = _replay_table("twin", "kat1-twin")
    meta = _replay_meta(scene, table, 0, "a" * 64)
    rgb = _images(meta)[0]
    views, man, flags = _real_rows(scene)
    fl = {f["crop_id"]: f for f in flags}
    course = [{**{k: str(v) for k, v in m.items()}, "test_column": str(fl[m["crop_id"]]["test_column"]),
               "near_sealed": str(fl[m["crop_id"]]["near_sealed"])} for m in man]     # every row: other frames too
    vof = [v for v in views if v["frame"] == R_FRAMES[0]]
    crops = P.replay_crops_for_frame(meta, rgb, scene, table["rows"][0], vof, course)
    got = [(c["key"], c["variant"]) for c in crops]
    assert got == [("S9001", "zero"), ("S9001", "noise"), ("P7@3", "zero")], got
    assert all(c["skipped"] is None for c in crops)
    z, n, p = crops
    el7, el9 = _el(scene, 7), _el(scene, 9)
    # the dataset camera (fx != fy), a pinhole, at the meta pose; the noise row at pose + its triple
    assert z["window"] == _rwindow(el7, R_POSES[0], CAM1) and p["window"] == _rwindow(el9, R_POSES[0], CAM1)
    assert n["window"] == _rwindow(el7, R_POSES[0], CAM1, R_NOISE[0])
    assert n["window"] != z["window"], "the noise triple moves the window"
    far = dict(CAM1, fx=700.0, fy=700.0, cx=900.0)
    m2 = copy.deepcopy(meta)
    m2["camera"]["intrinsics"] = far
    c2 = P.replay_crops_for_frame(m2, rgb, scene, table["rows"][0], vof, course)[0]
    assert c2["window"] == _rwindow(el7, R_POSES[0], far) and c2["window"] != z["window"], "the meta's camera is used"
    # the element is the one of the camera storey (id 12 has the same key on storey 2)
    assert z["element_id"] == 7 and n["element_id"] == 7 and p["element_id"] == 9
    # the join to the real side
    assert z["view_item"] == "1d_S9001_t0001.00" and z["column_id"] == "1d_S9001"
    assert z["real_crop_id"] == "zero_1d_S9001_tour0" and n["real_crop_id"] == "noise_1d_S9001_tour0"
    assert p["real_crop_id"] == "" and p["course_test"] is False and z["course_test"] and n["course_test"]
    assert (n["noise_dx"], n["noise_dy"], n["noise_dpsi_deg"]) == R_NOISE[0]
    assert (z["noise_dx"], z["noise_dy"], z["noise_dpsi_deg"]) == (0.0, 0.0, 0.0)
    assert str(n["tour"]) == "0" and str(z["tour"]) == "0" and p["tour"] == ""
    assert z["real_window"] == vof[0]["window"] and z["window_diff_px"] == 3
    assert n["real_window"] == _rwindow(el7, R_POSES[0], CAM1, R_NOISE[0]) and n["window_diff_px"] == 0
    assert z["in_t3"] is True and z["in_pool"] is True and z["test_column"] is True and p["test_column"] is False
    # the cut: croprule.cut of the frame at the window, JPEG quality 90
    for c in crops:
        img, _s, grey = croprule.cut(rgb, c["window"])
        assert c["jpeg"] == croprule.encode_jpeg(img, 90) and abs(c["grey_share"] - grey) < 1e-12
        assert cv2.imdecode(np.frombuffer(c["jpeg"], np.uint8), cv2.IMREAD_COLOR).shape == (768, 576, 3)
    assert [c["file"] for c in crops] == ["f0000_S9001.jpg", "f0000_S9001_noise_tour0.jpg", "f0000_P7@3.jpg"]
    assert z["state"] == "formwork" and p["state"] == "stripping_partial" and p["open_faces"] == ["+u"]
    assert z["visible_share"] == 0.9 and z["parts_share"] == 0.8
    # a view whose key has no element on the camera storey, and a crop key of the row without a view: listed, no crop
    odd = dict(vof[0], key="NOPE", item="1d_NOPE_t0001.00")
    row = dict(table["rows"][0], crop_keys=["S9001", "P7@3", "LOST"])
    more = P.replay_crops_for_frame(meta, rgb, scene, row, vof + [odd], course)
    sk = {c["key"]: c["skipped"] for c in more if c["skipped"]}
    assert sorted(sk) == ["LOST", "NOPE"] and all("jpeg" not in c for c in more if c["skipped"]), sk
    assert "target_key" in sk["NOPE"] and "views" in sk["LOST"], sk
    # a silhouette behind the camera gives no crop either
    back = copy.deepcopy(meta)
    back["camera"]["pose"]["yaw_deg"] = 180.0
    b = P.replay_crops_for_frame(back, rgb, scene, table["rows"][0], vof, course)
    assert all(c["skipped"] and "behind" in c["skipped"] for c in b), b


def test_replay_validation_coverage():
    with _replay_tree() as t:
        assert _vr(t) == [], _vr(t)
        assert P.validate_replay(t.ds["twin"], replay_dir=t.replay_dir, real_inputs=t.real) == []
        assert P.validate(t.ds["twin"], real_inputs=t.real) == [], "validate() hands a replay dataset over"
        rep = P.replay_report(t.ds["twin"], real_inputs=t.real)
        assert rep["rows"] == {"table": 3, "rendered": 3}, rep["rows"]
        # 4 views of the floor: 3 in the table's frames, 1 in an excluded frame (counted, with its reason)
        assert rep["views"]["total"] == 4 and rep["views"]["with_crop"] == 3, rep["views"]
        assert list(rep["views"]["reasons"].values()) == [1] and "offlevel" in list(rep["views"]["reasons"])[0]
        assert rep["noise"] == {"total": 2, "with_crop": 2}, rep["noise"]
        # a row without a frame
        shutil.rmtree(os.path.join(t.ds["twin"], "frames", "c000", "f0001"))
        problems = _vr(t)
        assert _has(problems, "row 1", R_FRAMES[1], "no frame"), problems
        assert not _has(problems, "row 0", "no frame") and not _has(problems, "row 2", "no frame"), problems
        rep = P.replay_report(t.ds["twin"], real_inputs=t.real)
        assert rep["views"]["with_crop"] == 2 and rep["noise"]["with_crop"] == 1, rep
        assert any("not rendered" in k for k in rep["views"]["reasons"]), rep["views"]
    with _replay_tree() as t:                                        # a frame the table does not have
        f = os.path.join(t.ds["twin"], "frames", "c000")
        shutil.copytree(os.path.join(f, "f0002"), os.path.join(f, "f0007"))
        shutil.copytree(os.path.join(f, "f0002"), os.path.join(t.ds["twin"], "frames", "c001", "f0000"))
        problems = _vr(t)
        assert _has(problems, "c000/f0007", "table") and _has(problems, "c001/f0000"), problems
    with _replay_tree() as t:                                        # the table changed after the run
        tp = os.path.join(t.replay_dir, "kat1-twin.json")
        open(tp, "a", encoding="utf-8").write("\n")
        problems = _vr(t)
        assert len(problems) == 1 and "sha256" in problems[0], problems
        try:
            P.load_replay_table(json.load(open(os.path.join(t.ds["twin"], "config.json"), encoding="utf-8")),
                                t.replay_dir)
            raise AssertionError("must refuse")
        except P.PostError as e:
            assert "sha256" in str(e)
    with _replay_tree() as t:                                        # the frame is another row's, or moved
        _rewrite_meta(t.ds["twin"], 0, 1, lambda m: m["replay"].update(row=2, frame=R_FRAMES[2]))
        _rewrite_meta(t.ds["twin"], 0, 2, lambda m: m["camera"]["pose"].update(x=m["camera"]["pose"]["x"] + 0.01))
        _rewrite_meta(t.ds["twin"], 0, 0, lambda m: m.update(mode="walk"))
        problems = _vr(t)
        assert _has(problems, "c000/f0001", "replay", "row") and _has(problems, "c000/f0001", R_FRAMES[1]), problems
        assert _has(problems, "c000/f0002", "pose", "x"), problems
        assert _has(problems, "c000/f0000", "mode"), problems
    with _replay_tree() as t:                                        # camera, exposure, sun, seeds against the table
        def chg(m):
            m["camera"]["intrinsics"]["fy"] = 976.9
            m["camera"]["exposure"] *= 1.01
            m["scene_draw"]["sun_azimuth"] = 23
            m["scene_draw"]["seeds"]["clutter"] = 34
        _rewrite_meta(t.ds["twin"], 0, 0, chg)
        problems = _vr(t)
        for w in ("intrinsics", "exposure", "sun", "seeds"):
            assert _has(problems, "c000/f0000", w), (w, problems)

    def lost_view(views, man, flags):
        views.append(dict(views[0], frame="Kat_1d_0500_t0400.00s.jpg", item="1d_S9001_t0400.00"))
        views[1]["key"] = "NOPE"                                     # row 0's second view: no such target
    with _replay_tree(views_edit=lost_view) as t:
        problems = _vr(t)
        assert _has(problems, "Kat_1d_0500_t0400.00s.jpg", "neither"), problems
        assert _has(problems, "row 0", "NOPE", "target_key"), problems
        assert _has(problems, "row 0", "crop_keys"), problems       # the table's keys differ from the views'
    with _replay_tree(verify=False) as t:                            # Doğrula is part of it
        problems = _vr(t)
        assert len(problems) == 1 and "Doğrula çalıştırılmamış" in problems[0], problems
        d = os.path.join(t.ds["twin"], "verify", "c000_f0001")
        shutil.copytree(os.path.join(t.ds["twin"], "frames", "c000", "f0001"), d)
        assert _vr(t) == []
        a = cv2.imdecode(np.fromfile(os.path.join(d, "depth.png"), np.uint8), cv2.IMREAD_UNCHANGED)
        a[305, 805] += 1
        _write_img(os.path.join(d, "depth.png"), a, ".png")
        assert _has(_vr(t), "verify", "c000_f0001", "depth")
    with _replay_tree() as t:                                        # files and masks, as in a drawn-state dataset
        _rewrite_meta(t.ds["twin"], 0, 2, lambda m: m["instances"][0].__setitem__("pixels", 1))
        os.remove(os.path.join(t.ds["twin"], "frames", "c000", "f0001", "sem.png"))
        problems = _vr(t)
        assert _has(problems, "c000/f0002", "pixels") and _has(problems, "c000/f0001", "sem.png", "missing"), problems
    with _replay_tree() as t:                                        # window check A: page against croprule, 2 px
        def shift(dx):
            def f(m):
                i = next(i for i in m["instances"] if i["id"] == 7)
                i["window"][0] += dx
                i["window"][2] += dx
            return f
        _rewrite_meta(t.ds["twin"], 0, 1, shift(2))
        assert _vr(t) == []
        _rewrite_meta(t.ds["twin"], 0, 1, shift(3))
        problems = _vr(t)
        assert len(problems) == 1 and _has(problems, "c000/f0001", "window", "id 7", "5 px"), problems


def test_replay_twin_states_checked_against_table():
    def find(m, id_):
        return next(i for i in m["instances"] if i["id"] == id_)
    with _replay_tree() as t:
        ds = t.ds["twin"]
        assert _vr(t) == []
        # an element whose state is not the table's: the message names the element, never a state (twin states are
        # the user's labels)
        _rewrite_meta(ds, 0, 0, lambda m: find(m, 7).update(state="concrete"))
        problems = _vr(t)
        hit = [p for p in problems if "id 7" in p and "table" in p]
        assert len(hit) == 1 and "c000/f0000" in hit[0], problems
        for p in problems:
            for word in ("concrete", "formwork", "starter_bars", "stripping_partial"):
                assert word not in p, ("a twin problem must not print a state", p)
    with _replay_tree() as t:                                        # a storey key
        _rewrite_meta(t.ds["twin"], 0, 2, lambda m: m["storeys"][2].update(state="starter_bars"))
        problems = _vr(t)
        assert _has(problems, "c000/f0002", "storey", "table"), problems
    with _replay_tree() as t:                                        # an element the table does not list
        _rewrite_meta(t.ds["twin"], 0, 1, lambda m: find(m, 8).update(state="formwork"))
        problems = _vr(t)
        assert _has(problems, "c000/f0001", "id 8", "storey"), problems

    def bars(kind, table):                                           # the table may give any state on any storey key
        table["states"]["elements"][0]["state"] = "starter_bars"
        table["states"]["elements"][1]["open_faces"] = ["-v", "+u"]
    with _replay_tree(table_edit=bars) as t:
        assert _vr(t) == [], _vr(t)
        _rewrite_meta(t.ds["twin"], 0, 0, lambda m: find(m, 9).update(open_faces=["-v"]))
        problems = _vr(t)
        assert _has(problems, "c000/f0000", "id 9", "open_faces", "table"), problems
    with _replay_tree() as t:                                        # a half state the page drew without faces
        _rewrite_meta(t.ds["twin"], 0, 0, lambda m: find(m, 9).update(open_faces=[]))
        assert _has(_vr(t), "c000/f0000", "id 9", "open_faces")
    with _replay_tree() as t:                                        # the line shows neither the faces nor a state
        _rewrite_meta(t.ds["twin"], 0, 0, lambda m: find(m, 7).update(open_faces=["+u", "-v"]))
        problems = _vr(t)
        hit = [p for p in problems if "id 7" in p and "open_faces" in p]
        assert len(hit) == 1 and "c000/f0000" in hit[0], problems
        for p in problems:
            for word in ("+u", "-v", "[", "formwork", "stripping_partial", "concrete"):
                assert word not in p, ("a twin problem must not print the faces or a state", p)
    with _replay_tree() as t:                                        # a twin frame must not carry a combination
        _rewrite_meta(t.ds["twin"], 0, 0, lambda m: m["replay"].update(combination=["concrete", "concrete"]))
        assert _has(_vr(t), "c000/f0000", "combination")


def test_replay_mixed_states_checked_against_rules():
    def find(m, id_):
        return next(i for i in m["instances"] if i["id"] == id_)
    with _replay_tree(kinds=("mixed",)) as t:
        ds = t.ds["mixed"]
        assert _vr(t, "mixed") == [], _vr(t, "mixed")
        _rewrite_meta(ds, 0, 0, lambda m: m["storeys"][2].update(state="formwork_open"))
        _rewrite_meta(ds, 0, 1, lambda m: m["replay"].update(combination=list(R_MIXED[0])))
        _rewrite_meta(ds, 0, 2, lambda m: find(m, 7).update(state="starter_bars", open_faces=[]))
        problems = _vr(t, "mixed")
        assert _has(problems, "c000/f0000", "storeys", "combination"), problems
        assert _has(problems, "c000/f0001", "meta.replay", "combination"), problems
        assert _has(problems, "c000/f0002", "id 7", "state", "starter_bars", "stripping"), problems

    def broken(kind, table):
        table["states"]["combinations"][1] = ["starter_bars", "concrete"]      # a storey on an uncast slab
    with _replay_tree(kinds=("mixed",), table_edit=broken) as t:
        problems = _vr(t, "mixed")
        assert _has(problems, "combination 1", "starter_bars/concrete", "rules"), problems

    def unreal(kind, table):
        table["states"]["combinations"][1] = ["stripping", "concrete"]        # valid under 'rules', not 'realistic'
    with _replay_tree(kinds=("mixed",), table_edit=unreal) as t:
        assert _has(_vr(t, "mixed"), "combination 1", "realistic", "rules")

    def kat2(kind, table):                                           # the camera on storey 2 needs storey 1's slab
        table["camera_storey"] = 2
    with _replay_tree(kinds=("mixed",), table_edit=kat2) as t:
        problems = _vr(t, "mixed")
        assert _has(problems, "combination 1", "camera storey", "slab"), problems
        assert not _has(problems, "combination 0", "camera storey"), problems
    with _replay_tree(kinds=("mixed",)) as t:                        # an index is accepted as the combination too
        _rewrite_meta(t.ds["mixed"], 0, 1, lambda m: m["replay"].update(combination=1))
        assert _vr(t, "mixed") == []
        _rewrite_meta(t.ds["mixed"], 0, 1, lambda m: m["replay"].update(combination=0))
        assert _has(_vr(t, "mixed"), "c000/f0001", "meta.replay", "combination")


def test_window_b_reported_not_asserted_under_16px():
    with _replay_tree(offset=(9, 0, 9, 0)) as t:
        assert _vr(t) == []
        b = P.replay_report(t.ds["twin"], real_inputs=t.real)["window_b"]
        assert b["zero"]["n"] == 3 and b["zero"]["max"] == 9 and b["zero"]["median"] == 9, b
        assert b["zero"]["over_limit"] == 0 and b["limit_px"] == 32      # TWIN_DESIGN section 9: failing above 32 px
        assert b["zero"]["histogram"] == {"0": 0, "1-2": 0, "3-4": 0, "5-8": 0, "9-16": 3, "17-32": 0, ">32": 0}, b
        assert b["noise"]["n"] == 2 and b["noise"]["max"] == 0, b
        res = P.run(t.ds["twin"], real_inputs=t.real)
        assert res["problems"] == 0
        stats = json.load(open(os.path.join(t.ds["twin"], "post", "stats.json"), encoding="utf-8"))
        assert stats["window_b"]["zero"]["max"] == 9 and stats["window_b"]["zero"]["n"] == 3, stats["window_b"]
        md = open(os.path.join(t.ds["twin"], "post", "validation.md"), encoding="utf-8").read()
        assert "0 problems" in md and "9" in md and "32 px" in md, md
    with _replay_tree(offset=(0, 16, 0, 16)) as t:                   # one 3:4 size step (16 px) is expected
        assert _vr(t) == []
        b = P.replay_report(t.ds["twin"], real_inputs=t.real)["window_b"]
        assert b["zero"]["histogram"]["9-16"] == 3 and b["zero"]["over_limit"] == 0, b
    with _replay_tree(offset=(0, 17, 0, 0)) as t:                    # past one step: reported, still no problem
        assert _vr(t) == []
        b = P.replay_report(t.ds["twin"], real_inputs=t.real)["window_b"]
        assert b["zero"]["histogram"]["17-32"] == 3 and b["zero"]["max"] == 17 and b["zero"]["over_limit"] == 0, b
    with _replay_tree(offset=(0, 32, 0, 32)) as t:                   # exactly 32 px is not a problem
        assert _vr(t) == []
    with _replay_tree(offset=(0, 33, 0, 0)) as t:                    # above 32 px is one, per crop
        problems = _vr(t)
        assert len(problems) == 3 and all("33 px" in p and "32 px" in p for p in problems), problems
        assert _has(problems, "row 0", "P7@3", "zero") and _has(problems, "row 1", "S9001"), problems
        b = P.replay_report(t.ds["twin"], real_inputs=t.real)["window_b"]
        assert b["zero"]["over_limit"] == 3 and b["zero"]["histogram"][">32"] == 3 and b["noise"]["over_limit"] == 0

    def noisy(n):
        def f(views, man, flags):
            man[1]["x0"] += n                                        # the noise crop of tour 0
        return f
    with _replay_tree(views_edit=noisy(20)) as t:
        assert _vr(t) == []
        assert P.replay_report(t.ds["twin"], real_inputs=t.real)["window_b"]["noise"]["histogram"]["17-32"] == 1
    with _replay_tree(views_edit=noisy(40)) as t:
        problems = _vr(t)
        assert len(problems) == 1 and _has(problems, "row 0", "S9001", "noise", "40 px"), problems


def test_pair_check_flags_a_changed_exposure_and_a_moved_clutter_item():
    def clutter(m):
        return next(i for i in m["instances"] if i["kind"] == "clutter")
    with _replay_tree(kinds=("twin", "mixed")) as t:
        tw, mx = t.ds["twin"], t.ds["mixed"]
        assert P.pair_check(tw, mx) == [], P.pair_check(tw, mx)
        assert P.main(["pair", tw, mx]) == 0
        _rewrite_meta(mx, 0, 1, lambda m: m["camera"].update(exposure=m["camera"]["exposure"] * 1.02))

        def move(m):
            clutter(m)["plan"] = [7.5, 1.0]
            clutter(m)["obb"]["cx"] = 7.5
        _rewrite_meta(mx, 0, 2, move)
        problems = P.pair_check(tw, mx)
        assert len(problems) == 2, problems
        assert _has(problems, "row 1", "exposure") and _has(problems, "row 2", "clutter", "20001"), problems
        assert P.main(["pair", tw, mx]) != 0
    with _replay_tree(kinds=("twin", "mixed")) as t:                 # the box alone, and the kind
        tw, mx = t.ds["twin"], t.ds["mixed"]
        _rewrite_meta(mx, 0, 0, lambda m: clutter(m)["obb"].update(a=0.31))
        _rewrite_meta(mx, 0, 1, lambda m: clutter(m).update(clutter_kind="bucket"))
        problems = P.pair_check(tw, mx)
        assert _has(problems, "row 0", "clutter", "obb") and _has(problems, "row 1", "clutter", "clutter_kind")
        assert len(problems) == 2, problems
    with _replay_tree(kinds=("twin", "mixed")) as t:                 # pose, camera, sun, seeds, density, rows
        tw, mx = t.ds["twin"], t.ds["mixed"]

        def chg(m):
            m["camera"]["pose"]["yaw_deg"] += 0.001
            m["camera"]["intrinsics"]["fx"] = 976.9
            m["scene_draw"]["sun_elevation"] = 57
            m["scene_draw"]["seeds"]["plywood"] = 23
            m["scene_draw"]["clutter_density"] = 1.6
        _rewrite_meta(tw, 0, 0, chg)
        shutil.rmtree(os.path.join(mx, "frames", "c000", "f0002"))
        problems = P.pair_check(tw, mx)
        for w in ("pose", "intrinsics", "sun_elevation", "seeds", "clutter_density"):
            assert _has(problems, "row 0", w), (w, problems)
        assert _has(problems, "row 2", "only in the twin"), problems
        assert not _has(problems, "row 1"), problems
    with _replay_tree(kinds=("twin", "mixed")) as t:                 # an item one frame hides is not a difference
        tw, mx = t.ds["twin"], t.ds["mixed"]

        def hide(m):
            m["instances"] = [i for i in m["instances"] if i["kind"] != "clutter"]
        _rewrite_meta(mx, 0, 0, hide)
        assert P.pair_check(tw, mx) == []
        rep = P.pair_report(tw, mx)
        assert rep["problems"] == [] and rep["rows"] == 3, rep
        assert rep["clutter"] == {"compared": 2, "without_obb": 0, "only_twin": 1, "only_mixed": 0}, rep["clutter"]
        assert _has(P.pair_check(tw, tw), "kind") and _has(P.pair_check(mx, tw), "kind")

    def other_draw(kind, table):
        if kind == "mixed":
            table["draw"]["seeds"]["clutter"] = 34
            table["rows"][1]["exposure"] *= 1.5
            table["keep_out"][0]["x"] = 5.5
    with _replay_tree(kinds=("twin", "mixed"), table_edit=other_draw) as t:     # the tables themselves
        _rewrite_meta(t.ds["mixed"], 0, 0, lambda m: None)
        problems = P.pair_check(t.ds["twin"], t.ds["mixed"])
        assert _has(problems, "tables", "draw") and _has(problems, "tables", "keep_out"), problems
        assert _has(problems, "tables", "row 1", "exposure"), problems


def test_pair_report_counts_one_sided_clutter_and_items_without_a_box():
    def clutter(m):
        return next(i for i in m["instances"] if i["kind"] == "clutter")

    def capture(argv):
        buf, old = io.StringIO(), sys.stdout
        sys.stdout = buf
        try:
            code = P.main(argv)
        finally:
            sys.stdout = old
        return code, buf.getvalue()

    def extra(id_):
        return lambda m: m["instances"].append(dict(copy.deepcopy(CLUTTER), id=id_, group=id_))
    with _replay_tree(kinds=("twin", "mixed")) as t:
        tw, mx = t.ds["twin"], t.ds["mixed"]
        rep = P.pair_report(tw, mx)
        assert rep["problems"] == [] and rep["rows"] == 3, rep
        assert rep["clutter"] == {"compared": 3, "without_obb": 0, "only_twin": 0, "only_mixed": 0}, rep["clutter"]
        assert P.pair_check(tw, mx) == rep["problems"]
        # an item only one of the two frames shows: counted, never a problem (the states change what is in view)
        _rewrite_meta(mx, 0, 1, extra(20002))
        _rewrite_meta(mx, 0, 2, extra(20003))
        _rewrite_meta(tw, 0, 2, extra(20004))
        rep = P.pair_report(tw, mx)
        assert rep["problems"] == [], rep["problems"]
        assert rep["clutter"] == {"compared": 3, "without_obb": 0, "only_twin": 1, "only_mixed": 2}, rep["clutter"]
        code, out = capture(["pair", tw, mx])
        assert code == 0 and "pair: 0 problems" in out, out
        assert "only in the twin: 1" in out and "only in the mixed set: 2" in out, out
    with _replay_tree(kinds=("twin", "mixed")) as t:                 # meta.json without `obb` on clutter (the page today)
        tw, mx = t.ds["twin"], t.ds["mixed"]
        for ds in (tw, mx):
            for i in range(3):
                _rewrite_meta(ds, 0, i, lambda m: clutter(m).pop("obb"))
        rep = P.pair_report(tw, mx)
        assert rep["problems"] == [], rep["problems"]
        assert rep["clutter"]["compared"] == 3 and rep["clutter"]["without_obb"] == 3, rep["clutter"]
        code, out = capture(["pair", tw, mx])
        assert code == 0 and "without a box" in out and "3 of 3" in out, out
        # the plan centre is still compared; a box only one side carries is a difference
        _rewrite_meta(mx, 0, 0, lambda m: clutter(m).update(plan=[7.5, 1.0]))
        _rewrite_meta(mx, 0, 1, lambda m: clutter(m).update(obb=dict(CLUTTER["obb"])))
        problems = P.pair_check(tw, mx)
        assert len(problems) == 2 and _has(problems, "row 0", "clutter", "plan"), problems
        assert _has(problems, "row 1", "clutter", "obb"), problems


def test_replay_damaged_frames_are_problems_not_crashes():
    with _replay_tree() as t:                                        # meta.json without the camera intrinsics
        ds = t.ds["twin"]
        _rewrite_meta(ds, 0, 0, lambda m: m["camera"].pop("intrinsics"))
        _rewrite_meta(ds, 0, 1, lambda m: m["camera"]["intrinsics"].pop("fx"))
        problems = _vr(t)
        assert _has(problems, "c000/f0000", "intrinsics", "no crop"), problems
        assert _has(problems, "c000/f0001", "intrinsics", "no crop"), problems
        rep = P.replay_report(ds, real_inputs=t.real)
        assert rep["views"]["with_crop"] == 0 and rep["noise"]["with_crop"] == 0, rep
        assert sum(n for r, n in rep["views"]["reasons"].items() if "intrinsics" in r) == 3, rep["views"]
        try:
            P.replay_crops_for_frame(json.load(open(os.path.join(ds, "frames", "c000", "f0000", "meta.json"),
                                                    encoding="utf-8")),
                                     np.zeros((1080, 1920, 3), np.uint8), t.scene, t.tables["twin"]["rows"][0], [], [])
            raise AssertionError("must refuse")
        except P.PostError as e:
            assert "intrinsics" in str(e)
        res = P.run(ds, real_inputs=t.real)                          # the run goes on and writes what it can
        assert res["frames"] == 3 and res["crops"] == 0 and res["problems"] == len(problems), res
        assert not os.path.exists(os.path.join(ds, "post.new"))
    with _replay_tree() as t:                                        # a frame without rgb.jpg, and one that is not a jpeg
        ds = t.ds["twin"]
        os.remove(os.path.join(ds, "frames", "c000", "f0000", "rgb.jpg"))
        with open(os.path.join(ds, "frames", "c000", "f0001", "rgb.jpg"), "wb") as f:
            f.write(b"not a jpeg")
        problems = _vr(t)
        assert _has(problems, "c000/f0000", "rgb.jpg", "missing"), problems
        assert _has(problems, "c000/f0000", "no crop") and _has(problems, "c000/f0001", "no crop"), problems
        rep = P.replay_report(ds, real_inputs=t.real)
        assert rep["views"]["with_crop"] == 0 and rep["noise"]["with_crop"] == 0, rep
        assert sum(n for r, n in rep["views"]["reasons"].items() if "rgb.jpg" in r) == 3, rep["views"]
        res = P.run(ds, real_inputs=t.real)
        assert res["frames"] == 3 and res["crops"] == 0 and res["problems"] == len(problems) > 0, res
        post = os.path.join(ds, "post")
        assert not os.path.exists(os.path.join(ds, "post.new")) and os.listdir(os.path.join(post, "crops", "c000")) == []
        md = open(os.path.join(post, "validation.md"), encoding="utf-8").read()
        assert "c000/f0000: rgb.jpg is missing" in md and "c000/f0001" in md, md


def test_replay_table_needs_its_sha256_file():
    with _replay_tree() as t:
        cfg = json.load(open(os.path.join(t.ds["twin"], "config.json"), encoding="utf-8"))
        assert P.load_replay_table(cfg, t.replay_dir)["name"] == "kat1-twin"
        os.remove(os.path.join(t.replay_dir, "kat1-twin.json.sha256"))
        try:
            P.load_replay_table(cfg, t.replay_dir)
            raise AssertionError("must refuse")
        except P.PostError as e:
            assert ".sha256" in str(e) and "kat1-twin" in str(e), e
        problems = _vr(t)
        assert len(problems) == 1 and ".sha256" in problems[0], problems


def test_a_dataset_folder_named_pair_is_post_processed():
    with _replay_tree(kinds=("twin", "mixed")) as t:
        ds = os.path.join(os.path.dirname(t.ds["twin"]), "pair")
        os.rename(t.ds["twin"], ds)
        args = ["--replay", t.replay_dir, "--views", t.real["views"], "--course-manifest", t.real["manifest"],
                "--course-flags", t.real["flags"]]
        assert P.main([ds] + args) == 0
        old = os.getcwd()
        os.chdir(os.path.dirname(ds))
        try:
            assert P.main(["pair", "--replace"] + args) == 0, "no two folders after `pair`: the dataset named pair"
            assert P.main(["pair", "pair", os.path.basename(t.ds["mixed"]), "--replay", t.replay_dir]) == 0
        finally:
            os.chdir(old)


def test_replay_run_writes_the_join_manifest_and_no_splits():
    with _replay_tree(kinds=("twin", "mixed")) as t:
        for kind in ("twin", "mixed"):
            ds = t.ds[kind]
            before = sorted(os.listdir(ds))
            res = P.run(ds, real_inputs=t.real)
            post = os.path.join(ds, "post")
            assert sorted(os.listdir(ds)) == sorted(before + ["post"])
            assert sorted(os.listdir(post)) == ["captions.jsonl", "crops", "manifest.csv", "stats.json",
                                                "validation.md"], os.listdir(post)     # no splits.json
            assert res["frames"] == 3 and res["crops"] == 5 and res["problems"] == 0, res
            assert sorted(os.listdir(os.path.join(post, "crops", "c000"))) == [
                "f0000_P7@3.jpg", "f0000_S9001.jpg", "f0000_S9001_noise_tour0.jpg", "f0001_S9001.jpg",
                "f0001_S9001_noise_tour1.jpg"]
            rows = list(csv.DictReader(open(os.path.join(post, "manifest.csv"), encoding="utf-8", newline="")))
            assert list(rows[0]) == P.REPLAY_MANIFEST_COLUMNS
            for col in ("set", "floor", "floor_code", "row", "frame", "t", "key", "column_id", "view_item",
                        "element_id", "variant", "tour", "noise_dx", "noise_dy", "noise_dpsi_deg", "real_crop_id",
                        "window", "real_window", "window_diff_px", "visible_share", "parts_share", "grey_share",
                        "state", "state_source", "course_test", "test_column", "near_sealed", "in_t3", "in_pool",
                        "near_course_test", "crop"):
                assert col in rows[0], col
            assert len(rows) == 5 and {r["set"] for r in rows} == {kind}
            by = {(r["row"], r["key"], r["variant"]): r for r in rows}
            z, n, p, z1 = by[("0", "S9001", "zero")], by[("0", "S9001", "noise")], by[("0", "P7@3", "zero")], \
                by[("1", "S9001", "zero")]
            assert (z["floor"], z["floor_code"], z["frame"], float(z["t"])) == ("Kat_1", "1d", R_FRAMES[0], 1.0)
            assert z["column_id"] == "1d_S9001" and z["view_item"] == "1d_S9001_t0001.00" and z["element_id"] == "7"
            assert z["real_crop_id"] == "zero_1d_S9001_tour0" and n["real_crop_id"] == "noise_1d_S9001_tour0"
            assert z["window"] == " ".join(map(str, _rwindow(_el(t.scene, 7), R_POSES[0])))
            assert z["window_diff_px"] == "3" and n["window_diff_px"] == "0"
            assert [int(v) for v in z["real_window"].split()] == [a + b for a, b in zip(
                _rwindow(_el(t.scene, 7), R_POSES[0]), (3, 0, 3, 0))]
            assert float(n["noise_dx"]) == R_NOISE[0][0] and float(n["noise_dpsi_deg"]) == R_NOISE[0][2]
            assert z["crop"] == "crops/c000/f0000_S9001.jpg" and os.path.isfile(os.path.join(post, *z["crop"].split("/")))
            # the real side's flags
            assert (z["course_test"], z["test_column"], z["near_sealed"], z["in_t3"], z["in_pool"]) == \
                ("1", "1", "0", "1", "1"), z
            assert (p["course_test"], p["test_column"], p["near_sealed"], p["in_t3"]) == ("0", "0", "", "1"), p
            assert by[("1", "S9001", "noise")]["near_sealed"] == "1"
            # within 1.0 s of a course-test frame (t 1.0 and 1.5): every crop of rows 0 and 1
            assert {r["near_course_test"] for r in rows} == {"1"}
            assert z1["course_test"] == "1", "its noise crop makes the view a course-test view"
            if kind == "twin":
                assert (z["state"], z["state_source"]) == ("formwork", "label") and p["state_source"] == "mapped"
                assert z["combination"] == ""
            else:
                assert (z["state"], z["state_source"]) == ("stripping_partial", "draw")
                assert z["combination"] == "stripping/erection" and z1["combination"] == "starter_bars/empty"
            caps = [json.loads(l) for l in open(os.path.join(post, "captions.jsonl"), encoding="utf-8")]
            assert len(caps) == 3 and caps[1]["path"] == "frames/c000/f0001" and caps[1]["real_frame"] == R_FRAMES[1]
            assert caps[0]["set"] == kind and len(caps[0]["tr"]) == 3 and len(set(caps[0]["tr"])) == 3
            assert all("gerçek yürüyüş" in s.lower() for s in caps[0]["tr"]), caps[0]["tr"]
            assert all(("ikiz" in s) == (kind == "twin") for s in caps[0]["tr"]), caps[0]["tr"]
            assert all("real walk" in s or "real-walk" in s for s in caps[0]["en"]), caps[0]["en"]
            if kind == "twin":
                assert all("kalıp" in s and "kalıbı kısmen sökülmüş" in s for s in caps[0]["tr"]), caps[0]["tr"]
            stats = json.load(open(os.path.join(post, "stats.json"), encoding="utf-8"))
            assert stats["set"] == kind and stats["frames"] == 3 and stats["crops"] == 5, stats
            assert stats["crops_per_variant"] == {"noise": 2, "zero": 3} and stats["table"]["sha256"] == t.sha[kind]
            assert stats["views"]["total"] == 4 and stats["views"]["with_crop"] == 3, stats["views"]
            assert ("crops_per_state" in stats) == (kind == "mixed"), "label counts of the twin are not written"
            try:
                P.run(ds, real_inputs=t.real)
                raise AssertionError("must refuse")
            except P.PostError as e:
                assert "--replace" in str(e)
            assert P.run(ds, replace=True, real_inputs=t.real)["crops"] == 5
            assert os.path.isdir(os.path.join(ds, "post.prev")) and not os.path.exists(os.path.join(ds, "post.new"))
        assert P.pair_check(t.ds["twin"], t.ds["mixed"]) == []
        # the CLI, with the real-side files and the table folder named
        code = P.main([t.ds["twin"], "--replace", "--replay", t.replay_dir, "--views", t.real["views"],
                       "--course-manifest", t.real["manifest"], "--course-flags", t.real["flags"]])
        assert code == 0, code


# ---- the final fix wave: code of a pair, crops without a pixel, row flags, the noise rows' shares


def _set_config(ds, **kw):
    p = os.path.join(ds, "config.json")
    cfg = json.load(open(p, encoding="utf-8"))
    cfg.update(kw)
    json.dump(cfg, open(p, "w", encoding="utf-8"))


def _redraw_frame(ds, fi, fn):
    """Change the meta of one replay frame and write its five files again from it (the masks follow the instances),
    and the verify copy when the frame has one."""
    folder = os.path.join(ds, "frames", "c000", "f%04d" % fi)
    m = json.load(open(os.path.join(folder, "meta.json"), encoding="utf-8"))
    fn(m)
    rgb, sem, inst, depth = _images(m)
    _write_frame(folder, m, rgb, sem, inst, depth)
    v = os.path.join(ds, "verify", "c000_f%04d" % fi)
    if os.path.isdir(v):
        shutil.rmtree(v)
        shutil.copytree(folder, v)


def _drop_inst(id_):
    def fn(m):
        m["instances"] = [i for i in m["instances"] if i["id"] != id_]
    return fn


def _manifest(ds):
    with open(os.path.join(ds, "post", "manifest.csv"), encoding="utf-8", newline="") as f:
        return {(r["row"], r["key"], r["variant"]): r for r in csv.DictReader(f)}


def _post_text(ds, name="validation.md"):
    with open(os.path.join(ds, "post", name), encoding="utf-8") as f:
        return f.read()


def _capture(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = P.main(argv)
    return code, buf.getvalue()


def test_pair_check_compares_the_code_of_the_two_sets():
    code = {"web/app.js": "a" * 64, "web/datagen_run.js": "b" * 64, "server.py": "c" * 64}
    with _replay_tree(kinds=("twin", "mixed")) as t:
        tw, mx = t.ds["twin"], t.ds["mixed"]
        _set_config(tw, codeHashes=dict(code))
        _set_config(mx, codeHashes=dict(code))
        assert P.pair_check(tw, mx) == [], P.pair_check(tw, mx)
        rep = P.pair_report(tw, mx)
        assert rep["code"]["twin"] == rep["code"]["mixed"] and len(rep["code"]["twin"]) >= 12, rep["code"]
        rc, text = _capture(["pair", tw, mx])
        assert rc == 0 and text.count(rep["code"]["twin"]) == 2 and "codeHashes" in text, text
        # another file hash, a file only one set has: a problem that names the files
        _set_config(mx, codeHashes={**code, "web/app.js": "d" * 64, "web/stages.js": "e" * 64})
        problems = P.pair_check(tw, mx)
        assert len(problems) == 1 and _has(problems, "codeHashes", "web/app.js", "web/stages.js"), problems
        assert "server.py" not in problems[0] and "datagen_run" not in problems[0], problems
        rep = P.pair_report(tw, mx)
        assert rep["code"]["twin"] != rep["code"]["mixed"]
        rc, text = _capture(["pair", tw, mx])
        assert rc == 2 and rep["code"]["twin"] in text and rep["code"]["mixed"] in text, text
        # only one of the two has code hashes at all
        _set_config(mx, codeHashes=None)
        assert _has(P.pair_check(tw, mx), "codeHashes", "mixed"), P.pair_check(tw, mx)
        assert P.pair_report(tw, mx)["code"]["mixed"] is None
        _set_config(mx, codeHashes=dict(code))
        assert P.pair_check(tw, mx) == []
        # a resume under changed code (server.py's line: {time, codeHashes}) in either set
        with open(os.path.join(tw, "resumes.jsonl"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"time": "2026-11-30T23:59:00+03:00",
                                "codeHashes": {**code, "server.py": "f" * 64}}) + "\n")
        problems = P.pair_check(tw, mx)
        assert len(problems) == 1 and _has(problems, "twin", "resumes.jsonl", "server.py"), problems
        os.remove(os.path.join(tw, "resumes.jsonl"))
        with open(os.path.join(mx, "resumes.jsonl"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"time": "x", "codeChanged": False}) + "\n")
            f.write(json.dumps({"time": "y", "codeChanged": True}) + "\n")
            f.write(json.dumps({"time": "z", "codeChanged": True}) + "\n\n")
        problems = P.pair_check(tw, mx)
        assert len(problems) == 1 and _has(problems, "mixed", "resumes.jsonl", "2 of 3"), problems
        assert P.main(["pair", tw, mx]) == 2
        with open(os.path.join(mx, "resumes.jsonl"), "w", encoding="utf-8") as f:   # resumes under the same code
            f.write(json.dumps({"time": "x", "codeChanged": False}) + "\n")
            f.write(json.dumps({"time": "y", "codeHashes": dict(code)}) + "\n")
        assert P.pair_check(tw, mx) == [], P.pair_check(tw, mx)
        with open(os.path.join(mx, "resumes.jsonl"), "w", encoding="utf-8") as f:   # a line that cannot be read
            f.write("{not json\n")
        assert _has(P.pair_check(tw, mx), "mixed", "resumes.jsonl", "line 1"), P.pair_check(tw, mx)
    with _replay_tree(kinds=("twin", "mixed")) as t:                 # no hashes on either side: nothing to compare
        rc, text = _capture(["pair", t.ds["twin"], t.ds["mixed"]])
        assert rc == 0 and "codeHashes" in text and "none" in text, text
        assert P.pair_report(t.ds["twin"], t.ds["mixed"])["code"] == {"twin": None, "mixed": None}


def test_replay_crop_whose_target_has_no_pixel():
    # the records: a target that is not among the instances has no pixel, so its shares are 0
    scene = _replay_scene()
    table = _replay_table("mixed", "kat1-mixed")
    meta = _replay_meta(scene, table, 0, "a" * 64)
    views, man, flags = _real_rows(scene)
    course = [{k: str(v) for k, v in m.items()} for m in man]
    vof = [v for v in views if v["frame"] == R_FRAMES[0]]
    full = P._replay_specs(meta, scene, table["rows"][0], vof, course)
    assert [s["pixel"] for s in full] == [1, 1, 1] and full[0]["visible_share"] == 0.9
    gone = copy.deepcopy(meta)
    _drop_inst(7)(gone)
    specs = P._replay_specs(gone, scene, table["rows"][0], vof, course)
    z, n, p = specs
    assert [s["window"] for s in specs] == [s["window"] for s in full], "the crop is still cut, at the same window"
    for s in (z, n):
        assert (s["skipped"], s["pixel"], s["visible_share"], s["parts_share"], s["state"]) == \
            (None, 0, 0.0, 0.0, None), s
    assert (p["pixel"], p["visible_share"]) == (1, 0.9)
    odd = P._replay_specs(gone, scene, dict(table["rows"][0], crop_keys=["S9001", "P7@3", "LOST"]),
                          vof + [dict(vof[0], key="NOPE", item="1d_NOPE_t0001.00")], course)
    assert sum(bool(s["skipped"]) for s in odd) == 2 and all(s.get("pixel") is None for s in odd if s["skipped"])
    # a mixed set: the state comes from another frame of the same combination (rows 0 and 2 share combination 0);
    # row 1 is the only frame of combination 1, so its target's state stays unknown
    with _replay_tree(kinds=("mixed",)) as t:
        ds = t.ds["mixed"]
        _redraw_frame(ds, 0, _drop_inst(9))
        _redraw_frame(ds, 1, _drop_inst(7))
        assert _vr(t, "mixed") == [], _vr(t, "mixed")
        res = P.run(ds, real_inputs=t.real)
        assert res["crops"] == 5 and res["problems"] == 0, res
        by = _manifest(ds)
        assert "pixel" in P.REPLAY_MANIFEST_COLUMNS
        p, z, n = by[("0", "P7@3", "zero")], by[("0", "S9001", "zero")], by[("0", "S9001", "noise")]
        assert (p["pixel"], float(p["visible_share"]), float(p["parts_share"])) == ("0", 0.0, 0.0), p
        assert (p["state"], p["state_source"], p["open_faces"]) == ("formwork", "draw", ""), p
        assert (z["pixel"], z["visible_share"], z["state"], z["state_source"]) == \
            ("1", "0.9", "stripping_partial", "draw") and n["pixel"] == "1", z
        for r in (by[("1", "S9001", "zero")], by[("1", "S9001", "noise")]):
            assert (r["pixel"], r["state"], r["state_source"], float(r["visible_share"])) == \
                ("0", "", "unknown", 0.0), r
            assert os.path.isfile(os.path.join(ds, "post", *r["crop"].split("/")))
        md = _post_text(ds)
        line = next(l for l in md.splitlines() if "no pixel" in l)
        assert "3 crops" in line and "unknown: 2" in line, line
        assert "0 problems" in md, md
        stats = json.loads(_post_text(ds, "stats.json"))
        assert stats["no_pixel"] == {"crops": 3, "state_unknown": 2}, stats["no_pixel"]
    # a half state's open faces come with the state
    with _replay_tree(kinds=("mixed",)) as t:
        ds = t.ds["mixed"]
        _redraw_frame(ds, 0, _drop_inst(7))
        P.run(ds, real_inputs=t.real)
        z = _manifest(ds)[("0", "S9001", "zero")]
        assert (z["pixel"], z["state"], z["state_source"], z["open_faces"]) == \
            ("0", "stripping_partial", "draw", "+u"), z
    # frames of one combination that disagree on the element's state give no state
    with _replay_tree(kinds=("mixed",), table_edit=lambda k, tb: tb["states"].update(row_combo=[0, 0, 0])) as t:
        ds = t.ds["mixed"]
        _redraw_frame(ds, 0, _drop_inst(9))
        _redraw_frame(ds, 1, lambda m: next(i for i in m["instances"] if i["id"] == 9).update(state="concrete"))
        P.run(ds, real_inputs=t.real)
        p = _manifest(ds)[("0", "P7@3", "zero")]
        assert (p["pixel"], p["state"], p["state_source"]) == ("0", "", "unknown"), p
    # a twin: the state comes from the table, as before
    with _replay_tree(kinds=("twin",)) as t:
        ds = t.ds["twin"]
        _redraw_frame(ds, 0, _drop_inst(9))
        assert _vr(t) == [], _vr(t)
        res = P.run(ds, real_inputs=t.real)
        assert res["crops"] == 5 and res["problems"] == 0, res
        by = _manifest(ds)
        p, z = by[("0", "P7@3", "zero")], by[("0", "S9001", "zero")]
        assert (p["pixel"], p["state"], p["state_source"], float(p["visible_share"]), float(p["parts_share"])) == \
            ("0", "stripping_partial", "mapped", 0.0, 0.0), p
        assert p["open_faces"] == "+u", "the table gives no faces: the faces the other frames show"
        assert (z["pixel"], z["state"], z["state_source"]) == ("1", "formwork", "label")
        md = _post_text(ds)
        line = next(l for l in md.splitlines() if "no pixel" in l)
        assert "1 crop" in line and "unknown: 0" in line, line
        assert "stripping" not in md and "formwork" not in md, "no state of a twin is printed"
        assert json.loads(_post_text(ds, "stats.json"))["no_pixel"] == {"crops": 1, "state_unknown": 0}


def test_stair_boxes():
    r = math.sqrt(0.5)
    scene = {"elements": [
        {"id": 1, "role": "stair", "storey": 1, "obb": _obb(5.0, 0.0, a=1.0, b=0.5), "z0": 3.0, "z1": 5.0},
        {"id": 2, "role": "stair", "storey": 1, "obb": _obb(20.0, 20.0, a=2.0, b=0.1, ux=r, uy=r), "z0": 0.0,
         "z1": 1.0},
        {"id": 3, "role": "column", "storey": 1, "obb": _obb(40.0, 0.0), "z0": 0.0, "z1": 9.0},
        {"id": 4, "role": "stair", "storey": 1, "z0": 0.0, "z1": 9.0}]}                 # no box: never inside
    boxes = P.stair_boxes(scene)
    assert len(boxes) == 2
    assert P.in_stair_box(boxes, 5.9, 0.4, 4.0) == 1 and P.in_stair_box(boxes, 6.0, 0.5, 5.0) == 1   # the edges count
    assert P.in_stair_box(boxes, 6.1, 0.0, 4.0) == 0 and P.in_stair_box(boxes, 5.0, 0.6, 4.0) == 0
    assert P.in_stair_box(boxes, 5.0, 0.0, 5.1) == 0 and P.in_stair_box(boxes, 5.0, 0.0, 2.9) == 0   # above, below
    assert P.in_stair_box(boxes, 21.0, 21.0, 0.5) == 1 and P.in_stair_box(boxes, 21.0, 19.0, 0.5) == 0   # turned
    assert P.in_stair_box(boxes, 40.0, 0.0, 1.0) == 0, "a column is not a stair"
    assert P.in_stair_box(boxes, None, 0.0, 1.0) == "" and P.in_stair_box([], 5.0, 0.0, 4.0) == 0


def test_replay_manifest_carries_the_row_flags_the_stair_box_and_share_of():
    def stairs(scene):
        # row 1's camera (5.2, 0.0, z 6.5) stands in the first box; the second holds row 0's plan point, lower down
        scene["elements"].append({"id": 13, "role": "stair", "storey": 1, "obb": _obb(5.3, 0.0, a=0.15, b=0.2),
                                  "z0": 5.0, "z1": 6.6})
        scene["elements"].append({"id": 14, "role": "stair", "storey": 0, "obb": _obb(5.0, 0.0, a=0.1, b=0.1),
                                  "z0": 2.0, "z1": 6.4})

    def flags(kind, table):
        table["rows"][0]["flags"].update(outside_slab=True)
        table["rows"][1]["flags"].update(rolled=True, over_hole=True, near_element=True)
    for kind in ("twin", "mixed"):
        with _replay_tree(kinds=(kind,), scene_edit=stairs, table_edit=flags) as t:
            ds = t.ds[kind]
            res = P.run(ds, real_inputs=t.real)
            assert res["problems"] == 0 and res["crops"] == 5, res
            by = _manifest(ds)
            cols = ("rolled", "outside_slab", "over_hole", "near_element", "in_stair_box")
            for col in cols + ("share_of", "pixel"):
                assert col in P.REPLAY_MANIFEST_COLUMNS, col
            for key, r in by.items():
                want = ("0", "1", "0", "0", "0") if key[0] == "0" else ("1", "0", "1", "1", "1")
                assert tuple(r[c] for c in cols) == want, (key, r)
                assert r["share_of"] == ("zero" if key[2] == "noise" else ""), (key, r)
            z, n = by[("0", "S9001", "zero")], by[("0", "S9001", "noise")]
            assert n["visible_share"] == z["visible_share"] and n["parts_share"] == z["parts_share"]
            md = _post_text(ds)
            line = next(l for l in md.splitlines() if "stair" in l)
            assert "1 row" in line and "2 crops" in line, line
            assert any("share_of" in l and "noise" in l and "zero" in l for l in md.splitlines()), md
            stats = json.loads(_post_text(ds, "stats.json"))
            assert stats["in_stair_box"] == {"rows": 1, "crops": 2}, stats["in_stair_box"]
    with _replay_tree(kinds=("twin",), table_edit=lambda k, tb: [r["flags"].clear() for r in tb["rows"]]) as t:
        ds = t.ds["twin"]                                            # a table without flags: blank, not 0
        P.run(ds, real_inputs=t.real)
        r = _manifest(ds)[("0", "S9001", "zero")]
        assert (r["rolled"], r["outside_slab"], r["over_hole"], r["near_element"], r["in_stair_box"]) == \
            ("", "", "", "", "0"), r


def test_drawn_state_datasets_unchanged():
    # the replay branch is taken only on config['replay']: a drawn-state dataset is validated and post-processed as
    # before (the 17 tests above are that check; this one pins the seams)
    assert P.MANIFEST_COLUMNS == ["kind", "combo", "frame", "path", "mode", "planned_mode", "fallback", "storey",
                                  "storey_name", "id", "role", "state", "open_faces", "visible_share", "parts_share",
                                  "grey_share", "window", "crop", "combination", "seed"]
    assert P.MODES == ("target", "walk", "drone")
    with _run_dataset() as (ds, scene):
        assert P.validate(ds) == []
        res = P.run(ds)
        assert res["frames"] == 6 and res["crops"] == 4 and res["problems"] == 0, res
        assert os.path.isfile(os.path.join(ds, "post", "splits.json"))
        rows = list(csv.DictReader(open(os.path.join(ds, "post", "manifest.csv"), encoding="utf-8", newline="")))
        assert list(rows[0]) == P.MANIFEST_COLUMNS
        # validate_replay refuses it, and a replay frame in it is a problem: neither kind passes as the other
        problems = P.validate_replay(ds)
        assert len(problems) == 1 and "replay" in problems[0], problems
        _rewrite_meta(ds, 0, 0, lambda m: m.update(mode="replay"))
        assert _has(P.validate(ds), "c000/f0000", "unknown mode", "replay")
    # the default camera of the windows stays the frozen pinhole
    scene = _scene()
    assert P._element_window(scene["elements"][0], POSE) == _window_by_hand(scene["elements"][0], POSE)


@contextlib.contextmanager
def _huge_replay_window(huge):
    """Patches P._element_window so that huge(el, noise) picks the calls that get HUGE_WINDOW, and croprule.cut so
    that a window over the limit raises at once (the real cut would ask for about 89 GB). Yields the windows cut."""
    real_window, real_cut = P._element_window, croprule.cut
    cuts = []

    def window(el, pose, cam=None, noise=(0.0, 0.0, 0.0)):
        if huge(el, noise):
            return list(HUGE_WINDOW)
        return real_window(el, pose, cam, noise)

    def cut(bgr, win, *a, **k):
        if P.window_too_large(win, bgr.shape[1], bgr.shape[0]):
            raise AssertionError("croprule.cut was asked for a window over the limit: %s" % (list(win),))
        cuts.append([int(x) for x in win])
        return real_cut(bgr, win, *a, **k)
    P._element_window, croprule.cut = window, cut
    try:
        yield cuts
    finally:
        P._element_window, croprule.cut = real_window, real_cut


HUGE_REASON = "its window is %.1f frames in area, over the 64-frame limit (MAX_WINDOW_FRAMES)" % (
    (HUGE_WINDOW[2] - HUGE_WINDOW[0]) * (HUGE_WINDOW[3] - HUGE_WINDOW[1]) / float(W * H))


def _replay_frame0():
    scene = _replay_scene()
    table = _replay_table("twin", "kat1-twin")
    meta = _replay_meta(scene, table, 0, "a" * 64)
    views, man, _flags = _real_rows(scene)
    course = [{k: str(v) for k, v in m.items()} for m in man]
    vof = [v for v in views if v["frame"] == R_FRAMES[0]]
    return scene, table, meta, vof, course


def test_replay_specs_skip_a_window_too_large_to_cut():
    scene, table, meta, vof, course = _replay_frame0()
    full = P._replay_specs(meta, scene, table["rows"][0], vof, course)
    assert [(s["key"], s["variant"]) for s in full] == [("S9001", "zero"), ("S9001", "noise"), ("P7@3", "zero")]
    assert (P.FRAME_W, P.FRAME_H) == (W, H)
    # a zero record: the view of element 9 gets the huge window
    with _huge_replay_window(lambda el, noise: el["id"] == 9):
        specs = P._replay_specs(meta, scene, table["rows"][0], vof, course)
    z, n, p = specs
    assert p["skipped"] == HUGE_REASON, p["skipped"]
    assert p["window"] is None and p["window_diff_px"] is None and p["real_window"] == full[2]["real_window"]
    assert {k: v for k, v in p.items() if k != "skipped" and k != "window" and k != "window_diff_px"} == \
        {k: v for k, v in full[2].items() if k != "skipped" and k != "window" and k != "window_diff_px"}
    assert [z, n] == full[:2], "the other views are unchanged"
    # a noise record: only the noise window of element 7 is huge
    with _huge_replay_window(lambda el, noise: el["id"] == 7 and tuple(noise) != (0.0, 0.0, 0.0)):
        specs = P._replay_specs(meta, scene, table["rows"][0], vof, course)
    z, n, p = specs
    assert n["skipped"] == HUGE_REASON and n["window"] is None and n["window_diff_px"] is None
    assert n["real_window"] == full[1]["real_window"] and n["variant"] == "noise" and n["file"] == full[1]["file"]
    assert [z, p] == [full[0], full[2]]
    # exactly at the limit is still cut
    edge = [-3 * W, -3 * H, 5 * W, 5 * H]
    real = P._element_window
    try:
        P._element_window = lambda el, pose, cam=None, noise=(0.0, 0.0, 0.0): list(edge)
        specs = P._replay_specs(meta, scene, table["rows"][0], vof, course)
    finally:
        P._element_window = real
    assert all(s["skipped"] is None and s["window"] == edge for s in specs), specs


def test_replay_crops_never_cut_a_window_too_large():
    scene, table, meta, vof, course = _replay_frame0()
    rgb = _images(meta)[0]
    with _huge_replay_window(lambda el, noise: el["id"] == 9) as cuts:
        crops = P.replay_crops_for_frame(meta, rgb, scene, table["rows"][0], vof, course)     # raises nothing
    z, n, p = crops
    assert p["skipped"] == HUGE_REASON and "jpeg" not in p and "grey_share" not in p, p
    assert z["skipped"] is None and n["skipped"] is None and z["jpeg"] and n["jpeg"]
    assert cuts == [z["window"], n["window"]], "croprule.cut is asked for the two other crops only"


def test_replay_report_and_run_count_a_window_too_large():
    with _replay_tree(kinds=("twin",)) as t:
        ds = t.ds["twin"]
        with _huge_replay_window(lambda el, noise: el["id"] == 9):
            rep = P.replay_report(ds, real_inputs=t.real)
            line = "row 0 (%s), key P7@3, zero variant: no crop: %s" % (R_FRAMES[0], HUGE_REASON)
            assert line in rep["problems"], rep["problems"]
            assert rep["views"]["reasons"].get(HUGE_REASON) == 1, rep["views"]["reasons"]
            res = P.run(ds, real_inputs=t.real)                                               # no crash
        assert res["crops"] == 4 and res["problems"] >= 1, res
        files = sorted(os.listdir(os.path.join(ds, "post", "crops", "c000")))
        assert files == ["f0000_S9001.jpg", "f0000_S9001_noise_tour0.jpg", "f0001_S9001.jpg",
                         "f0001_S9001_noise_tour1.jpg"], files
        assert ("0", "P7@3", "zero") not in _manifest(ds) and len(_manifest(ds)) == 4
        assert HUGE_REASON in _post_text(ds)
        stats = json.loads(_post_text(ds, "stats.json"))
        assert HUGE_REASON in json.dumps(stats), stats


def _main() -> None:
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("PASS", name, flush=True)
    print("%d of %d tests passed" % (len(tests), len(tests)))


if __name__ == "__main__":
    _main()
