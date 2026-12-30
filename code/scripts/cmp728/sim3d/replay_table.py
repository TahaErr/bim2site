"""CMP 728 3D simulator: the replay tables of the real-walk twin and mixed sets (TWIN_DESIGN.md sections 5-8).

Run: PYTHONIOENCODING=utf-8 python -B scripts/cmp728/sim3d/replay_table.py <kind> <floor_code> <scene_id> <name>
         [--seed N] [--out DIR] [--scenes DIR] [--labels PATH] [--replace]
  kind        twin (real states from the user's labels), mixed (a rule-consistent combination per row) or rows
              (no states)
  floor_code  1d (Kat_1) or 2d (Kat_2)
It writes <name>.json and <name>.json.sha256 (the hex digest of the JSON file's bytes) into
work/out/cmp728/sim3d/replay/ (or --out) and prints only counts and the digest, never a label or a state.

A table holds every on-level registered frame of the floor in the walk's time order, each with its pose in the scene
frame, its camera height, its exposure, its flags and the real crop keys; the floor's camera; the one draw of the floor
(seeds, clutter density, the assumed sun); the keep-out points of the walk path; and the states.

Reads (never writes): poses.csv, sfm.json and registration.json of the floor's R0 registration, views.json (frame, key
and pose.cam_h_m only), the scene's scene.json, the drawing sheet_k13.json (the shift check) and, for kind 'twin',
the user's pass-1 labels of the floor. For Kat_2 that is the sealed label file only: a file whose sha256 is not the
sealed one (LABELS_SHA256, work/out/cmp728/freeze/user_labels_kat2.sha256; protocol D102, D118) is refused before
anything is parsed or written. No image is opened. The pose math is the registration's own recipe
(acc3_register.poses_of with placement.transform), written here with numpy only: no PhD module is imported.
From datagen_post it imports check_rules, SLAB_CAST and STOREY_STATES only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import random
import re
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from datagen_post import SLAB_CAST, STOREY_STATES, check_rules  # noqa: E402  (read-only)

FORMAT = "cmp728-replay/1"
NAME_RE = re.compile(r"^[a-z0-9-]{1,40}$")
SCENE_RE = re.compile(r"^[0-9a-f]{16}$")
KINDS = ("twin", "mixed", "rows")
DEFAULT_SCENES = os.path.join(PROJECT, "work", "out", "cmp728", "sim3d", "scenes")
REPLAY_DIR = os.path.join(PROJECT, "work", "out", "cmp728", "sim3d", "replay")

# the inputs, relative to the project (TWIN_DESIGN section 4)
_R0 = "work/out/q7/acc3/register/K2A_%s_gate_a/k13_all/R0/"
POSES = {fc: _R0 % fc + "poses.csv" for fc in ("1d", "2d")}
REGISTRATION = {fc: _R0 % fc + "registration.json" for fc in ("1d", "2d")}
SFM = {fc: "work/sfm/K2A_%s_gate_a/sfm.json" % fc for fc in ("1d", "2d")}
VIEWS = "work/out/main_finding/views/views.json"
DRAWING = "work/out/q7/k2acc/register/sheet_k13.json"
LABELS = {"1d": "work/out/cmp728/labels/user_kat1/user_labels_pass1.json",
          "2d": "work/out/cmp728/labels/user_kat2/user_labels_pass1.json"}
# the sealed sha256 of the Kat_2 label file, as written in work/out/cmp728/freeze/user_labels_kat2.sha256 (protocol
# D102, D118): a Kat_2 twin is built from a file with this digest only. Kat_1 has no such check.
LABELS_SHA256 = {"2d": "81e289f8f36f9ed346d6c2656bc06dc73ca98eb5a2139e3af692f2452c47feb6"}
LABELS_SEAL = {"2d": "work/out/cmp728/freeze/user_labels_kat2.sha256"}           # named in the refusal message

# values pinned by the design
SHIFT = (11.9219, 19.7858)                 # local_xy = sheet_xy + SHIFT
SHIFT_TOLERANCE = 1e-3                     # the recomputed median may differ by 1 mm
WORLD_ORIGIN = (-79.209, -5.1964)          # the shift holds for scenes with this origin and rotation 0
FLOOR_NAME = {"1d": "Kat_1", "2d": "Kat_2"}
TOUR = {"1d": "Kat_1d", "2d": "Kat_2d"}    # the walk (the frames' folder and name prefix)
CAMERA_STOREY = {"1d": 1, "2d": 2}
CAMERAS = {
    "1d": {"width": 1920, "height": 1080, "fx": 976.0772588472522, "fy": 986.3235067609775, "cx": 960, "cy": 540},
    "2d": {"width": 1920, "height": 1080, "fx": 975.1129669899238, "fy": 975.3848432181964, "cx": 960, "cy": 540},
}
# the assumed sun (section 7.4); azimuth is the page's az_sim = (180 - compass_azimuth) mod 360
SUN = {"1d": {"elevation": 56, "azimuth": 22, "compass_azimuth": 158, "assumed": True},
       "2d": {"elevation": 57, "azimuth": 17, "compass_azimuth": 163, "assumed": True}}
OFFLEVEL_M = 0.5                           # on-level: |z - median z| * s <= 0.5 m
POSES_TOLERANCE = 1e-4                     # recipe against poses.csv (metres and degrees)
VIEWS_TOLERANCE = 1e-6                     # recipe height against views.json cam_h_m
KEEP_OUT_R = 0.4
KEEP_OUT_SPACING = 0.25
NEAR_ELEMENT_M = 0.3
VERTICAL_ROLES = ("column", "wall")
# the generator's ranges (datagen_run.js RANGES)
CLUTTER_DENSITY = (0.6, 3.0)
EXPOSURE_BASE, EXPOSURE_EV = 0.9, (-0.3, 0.3)
MIXED_SHARE, HALF_SHARE = (0.1, 0.9), (0.10, 0.20)
MIXED_KEYS = ("stripping", "erection")     # the storey states that carry their own mixed settings
MIXED_RANGE = (1, 5)
MIXED_LIST = "realistic"
TWIN_STOREY_KEYS = {"1d": ["concrete", "stripping", "empty", "empty", "empty", "empty"],      # storeys 0-5
                    "2d": ["concrete", "concrete", "stripping", "empty", "empty", "empty"]}
LABEL_STATE = {"concrete": "concrete", "formwork": "formwork", "starter_bars": "starter_bars"}
LABEL_MAPPED = {"mixed_unclear": "stripping_partial"}
LABEL_DEFAULT = ("not_a_column",)


# ------------------------------------------------------------------------------------------------ files


def _abs(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(PROJECT, path)


def _read_json(path: str):
    with open(_abs(path), encoding="utf-8") as f:
        return json.load(f)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(_abs(path), "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _input(path: str) -> dict:
    """{path, sha256} of an input; the path is relative to the project when the file lies inside it."""
    full = os.path.abspath(_abs(path))
    try:
        rel = os.path.relpath(full, PROJECT)
    except ValueError:
        rel = full
    shown = full if rel.startswith("..") else rel
    return {"path": shown.replace("\\", "/"), "sha256": _sha256(full)}


def _floor(floor_code: str) -> str:
    if floor_code not in FLOOR_NAME:
        raise ValueError("bilinmeyen kat kodu %r: '1d' ya da '2d' olmalı" % (floor_code,))
    return floor_code


def _twin_floor(floor_code: str) -> str:
    """The floor code of a twin table; refuses a floor with no TWIN_STOREY_KEYS or LABELS entry."""
    fc = _floor(floor_code)
    if fc not in TWIN_STOREY_KEYS or fc not in LABELS:
        raise ValueError("%s için ikiz tablo tanımlı değil: kat durumları ya da etiket dosyası girdisi yok."
                         % FLOOR_NAME[fc])
    return fc


def _check_sealed_labels(floor_code: str, labels_path: str) -> None:
    """Refuses (ValueError) a label file of a floor with a sealed digest (Kat_2) whose sha256 is not that digest.
    The file's bytes are hashed and nothing of it is parsed; the message names the file's base name and the seal
    file only. A floor without a sealed digest (Kat_1) is not checked."""
    want = LABELS_SHA256.get(floor_code)
    if want is None:
        return
    if not os.path.isfile(_abs(labels_path)) or _sha256(labels_path) != want:
        raise ValueError("%s ikizi yalnızca mühürlü etiket dosyasından kurulur: %s dosyasının sha256 değeri %s "
                         "içindeki değerle aynı değil." % (FLOOR_NAME[floor_code], os.path.basename(labels_path),
                                                           LABELS_SEAL[floor_code]))


def _scene_path(scene_id: str, scenes_dir=None) -> str:
    if not isinstance(scene_id, str) or not SCENE_RE.match(scene_id):
        raise ValueError("geçersiz sahne kimliği %r" % (scene_id,))
    return os.path.join(scenes_dir or DEFAULT_SCENES, scene_id, "scene.json")


def load_scene(scene_id: str, scenes_dir: str | None = None) -> dict:
    """scenes/<scene_id>/scene.json as a dict."""
    path = _scene_path(scene_id, scenes_dir)
    if not os.path.isfile(path):
        raise ValueError("sahne bulunamadı: %s" % scene_id)
    return _read_json(path)


def find_twin_scene(base_id: str, scenes_dir: str | None = None):
    """The id of a twin scene derived from base_id (source.twin.base), the first in name order, or None."""
    root = scenes_dir or DEFAULT_SCENES
    if not os.path.isdir(root):
        return None
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name, "scene.json")
        if not SCENE_RE.match(name) or not os.path.isfile(path):
            continue
        try:
            twin = (_read_json(path).get("source") or {}).get("twin")
        except (OSError, ValueError):
            continue
        if isinstance(twin, dict) and twin.get("base") == base_id:
            return name
    return None


# ------------------------------------------------------------------------------------------------ poses


def _wrap_deg(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def recipe(sfm: dict, registration: dict) -> dict:
    """The registration's pose recipe on a map: {frame: {plan_x, plan_y, heading_deg, pitch_deg, roll_deg, h,
    onlevel}}.

    The registration gives a similarity transform (W, s, R, t) and the camera height. How it was found is not part of
    this package. on-level means within 0.5 m of the median height.
    """
    tf = registration["placement"]["transform"]
    W, s = np.array(tf["W"], float), float(tf["s"])
    R, t = np.array(tf["R"], float), np.array(tf["t"], float)
    cam_height = float(registration["placement_validity"]["cam_height_m"])
    poses = sfm["poses"]
    C = np.array([p["center"] for p in poses], float)
    R_cw = np.array([p["R_cw"] for p in poses], float)
    Cw = C @ W.T
    xy = s * (Cw[:, :2] @ R.T) + t
    rot = math.atan2(R[1, 0], R[0, 0])
    fwd = R_cw[:, 2] @ W.T
    yaw = np.arctan2(fwd[:, 1], fwd[:, 0]) + rot
    yaw = (yaw + np.pi) % (2 * np.pi) - np.pi
    pitch = np.arcsin(np.clip(-fwd[:, 2], -1.0, 1.0))
    up = R_cw[:, 1] @ W.T
    right = np.cross(fwd, up)
    roll = np.arctan2(right[:, 2], -up[:, 2])
    z = Cw[:, 2]
    onlevel = np.abs(z - np.median(z)) * s <= OFFLEVEL_M
    floor_u = float(np.median(z[onlevel])) - cam_height / s
    h = (z - floor_u) * s
    out = {}
    for i, p in enumerate(poses):
        name = p["name"].replace("\\", "/").split("/")[-1]
        if name in out:
            raise ValueError("sfm.json lists the frame %s twice" % name)
        out[name] = {"plan_x": float(xy[i, 0]), "plan_y": float(xy[i, 1]), "heading_deg": float(np.degrees(yaw[i])),
                     "pitch_deg": float(np.degrees(pitch[i])), "roll_deg": float(np.degrees(roll[i])),
                     "h": float(h[i]), "onlevel": bool(onlevel[i])}
    return out


_VIEWS = {}


def _views_rows(floor_code: str) -> list:
    """[(frame, key, cam_h_m)] of the floor's views.json rows; no other field of a row is kept."""
    if not _VIEWS:
        rows = _read_json(VIEWS)["views"]
        for fc in FLOOR_NAME:
            _VIEWS[fc] = [(r["frame"], r["key"], float(r["pose"]["cam_h_m"])) for r in rows if r["floor"] == fc]
    return _VIEWS[floor_code]


def crop_keys_for_floor(floor_code: str) -> dict:
    """{frame: [key, ...]}: the views.json keys of each frame of the floor, sorted, each once."""
    out = {}
    for frame, key, _ in _views_rows(_floor(floor_code)):
        out.setdefault(frame, set()).add(key)
    return {f: sorted(k) for f, k in out.items()}


_FLOORS = {}


def _load_floor(floor_code: str):
    if floor_code in _FLOORS:
        return _FLOORS[floor_code]
    sfm = _read_json(SFM[floor_code])
    cams = sfm["cameras"]
    if len(cams) != 1:
        raise ValueError("expected one camera in %s" % SFM[floor_code])
    cam = next(iter(cams.values()))
    want = CAMERAS[floor_code]
    got = [cam["width"], cam["height"]] + list(cam["params"][:4])
    pinned = [want["width"], want["height"], want["fx"], want["fy"], want["cx"], want["cy"]]
    if cam.get("model") != "OPENCV" or max(abs(a - b) for a, b in zip(got, pinned)) > 1e-9:
        raise ValueError("the camera of %s is not the design's pinned camera" % SFM[floor_code])
    computed = recipe(sfm, _read_json(REGISTRATION[floor_code]))
    with open(_abs(POSES[floor_code]), encoding="utf-8", newline="") as f:
        stored = list(csv.DictReader(f))
    if len(stored) != len(computed) or {r["frame"] for r in stored} != set(computed):
        raise ValueError("%s and %s do not list the same frames" % (POSES[floor_code], SFM[floor_code]))
    views = _views_rows(floor_code)
    with_views = {v[0] for v in views}
    rows, worst, differ = [], 0.0, 0
    for r in stored:
        c = computed[r["frame"]]
        offlevel = int(r["offlevel"])
        differ += int(bool(offlevel) == c["onlevel"])
        worst = max(worst, abs(c["plan_x"] - float(r["x_m"])), abs(c["plan_y"] - float(r["y_m"])),
                    abs(float(_wrap_deg(c["heading_deg"] - float(r["heading_deg"])))),
                    abs(c["pitch_deg"] - float(r["pitch_deg"])),
                    abs(float(_wrap_deg(c["roll_deg"] - float(r["roll_deg"])))))
        rows.append({"frame": r["frame"], "t_s": float(r["t_s"]), "plan_x": c["plan_x"], "plan_y": c["plan_y"],
                     "heading_deg": c["heading_deg"], "pitch_deg": c["pitch_deg"], "roll_deg": c["roll_deg"],
                     "h": c["h"], "offlevel": offlevel, "rolled": int(r["rolled"]),
                     "has_views": int(r["frame"] in with_views)})
    if any(a["t_s"] >= b["t_s"] for a, b in zip(rows, rows[1:])):
        raise ValueError("%s is not in time order" % POSES[floor_code])
    missing = with_views - set(computed)
    if missing:
        raise ValueError("views.json names %d frames of %s that have no pose" % (len(missing), floor_code))
    worst_h = max((abs(computed[f]["h"] - h) for f, _, h in views), default=0.0)
    errors = {"rows": len(rows), "poses_csv_max": worst, "views_frames": len(with_views),
              "views_rows": len(views), "views_cam_h_max": worst_h,
              "onlevel_rule_differs": differ}
    if worst >= POSES_TOLERANCE:
        raise ValueError("the pose recipe is %.3g from %s (tolerance %g)" % (worst, POSES[floor_code],
                                                                           POSES_TOLERANCE))
    if worst_h >= VIEWS_TOLERANCE:
        raise ValueError("the recipe's camera height is %.3g m from views.json (tolerance %g)"
                         % (worst_h, VIEWS_TOLERANCE))
    _FLOORS[floor_code] = (rows, errors)
    return _FLOORS[floor_code]


def poses_for_floor(floor_code: str) -> list:
    """One dict per poses.csv row, in the walk's time order: frame, t_s, plan_x, plan_y, heading_deg, pitch_deg,
    roll_deg, h, offlevel, rolled, has_views.

    x, y, heading, pitch, roll and h are computed from sfm.json and registration.json by the registration's recipe
    at full precision; offlevel and rolled are poses.csv's; has_views says that views.json has a row of the frame.
    Raises ValueError unless the recipe agrees with poses.csv (1e-4) and with views.json cam_h_m (1e-6).
    """
    return [dict(r) for r in _load_floor(_floor(floor_code))[0]]


def recipe_errors(floor_code: str) -> dict:
    """{rows, poses_csv_max, views_frames, views_rows, views_cam_h_max}: the recipe's largest differences."""
    return dict(_load_floor(_floor(floor_code))[1])


# ------------------------------------------------------------------------------------------------ the shift


def shift_from_files(base_scene: dict, drawing_path: str | None = None, storey: int = 1) -> tuple:
    """The median offset (BIM column centre - drawing centre) over the one-to-one matches of a BASE scene's storey:
    a drawing target (K13_1 dropped) and a column or wall that are each other's nearest within 0.5 m once the
    pinned shift is applied."""
    cols = _read_json(drawing_path or DRAWING)["columns"]
    targets = np.array([c["center"] for c in cols if c["cid"] != "K13_1"], float)
    bim = np.array([[e["obb"]["cx"], e["obb"]["cy"]] for e in base_scene["elements"]
                    if e["storey"] == storey and e["role"] in VERTICAL_ROLES and e.get("obb")
                    and "target_key" not in e], float)
    if not len(targets) or not len(bim):
        raise ValueError("kayma hesaplanamadı: çizimde ya da sahnede eleman yok")
    d = np.linalg.norm((targets + np.array(SHIFT))[:, None] - bim[None], axis=2)
    near_b, near_t = d.argmin(1), d.argmin(0)
    pairs = [(a, int(b)) for a, b in enumerate(near_b) if near_t[b] == a and d[a, b] <= 0.5]
    if len(pairs) < 10:
        raise ValueError("kayma hesaplanamadı: yalnızca %d eşleşme var" % len(pairs))
    off = np.median(np.array([bim[b] - targets[a] for a, b in pairs]), axis=0)
    return float(off[0]), float(off[1])


def check_shift(scene: dict, scenes_dir: str | None = None, drawing_path: str | None = None) -> dict:
    """Refuses (ValueError) a scene whose plan-to-scene shift is not the pinned one within 1 mm: the scene's frame,
    a twin scene's recorded shift, and the median recomputed from the drawing and the base scene's columns.
    Returns the inputs it read, {name: path}."""
    frame = scene.get("frame") or {}
    origin = frame.get("world_origin") or [None, None]
    if (len(origin) != 2 or any(not isinstance(v, (int, float)) for v in origin)
            or max(abs(origin[0] - WORLD_ORIGIN[0]), abs(origin[1] - WORLD_ORIGIN[1])) > 1e-6
            or abs(float(frame.get("rotation_rad") or 0.0)) > 1e-9):
        raise ValueError("Kayma bu sahne için geçerli değil: sahnenin başlangıç noktası ya da dönüşü farklı.")
    used = {"drawing": drawing_path or DRAWING}
    base = scene
    twin = (scene.get("source") or {}).get("twin")
    if isinstance(twin, dict):
        rec = twin.get("shift") or [None, None]
        if any(not isinstance(v, (int, float)) for v in rec) or math.hypot(rec[0] - SHIFT[0],
                                                                         rec[1] - SHIFT[1]) > SHIFT_TOLERANCE:
            raise ValueError("Kayma tutmuyor: ikiz sahnenin kayması tasarımdaki değerden farklı.")
        base = load_scene(twin.get("base"), scenes_dir)
        used["base_scene"] = _scene_path(twin.get("base"), scenes_dir)
    got = shift_from_files(base, drawing_path)
    if math.hypot(got[0] - SHIFT[0], got[1] - SHIFT[1]) > SHIFT_TOLERANCE:
        raise ValueError("Kayma tutmuyor: dosyalardan hesaplanan (%.4f, %.4f), tasarımdaki (%.4f, %.4f)."
                         % (got[0], got[1], SHIFT[0], SHIFT[1]))
    return used


# ------------------------------------------------------------------------------------------------ the draw


def _uint32(rng) -> int:
    return rng.randrange(2 ** 32)


def draw_for(floor_code: str, seed: int = 1) -> dict:
    """The one draw of a floor, shared by its twin and its mixed set: {sun, clutter_density, seeds}. Each value has
    its own stream, random.Random(f"{seed}|replay|{floor_code}|<what>") with what in geometry, plywood, clutter,
    density."""
    fc = _floor(floor_code)
    rng = lambda what: random.Random("%d|replay|%s|%s" % (seed, fc, what))  # noqa: E731
    return {"sun": dict(SUN[fc]),
            "clutter_density": rng("density").uniform(*CLUTTER_DENSITY),
            "seeds": {k: _uint32(rng(k)) for k in ("geometry", "plywood", "clutter")}}


def exposure_for(floor_code: str, row: int, seed: int = 1) -> float:
    """A row's exposure, 0.9 x 2^U(-0.3, 0.3), from random.Random(f"{seed}|replay|{floor_code}|row|{row}")."""
    u = random.Random("%d|replay|%s|row|%d" % (seed, _floor(floor_code), row)).uniform(*EXPOSURE_EV)
    return EXPOSURE_BASE * 2 ** u


def keep_out_points(rows: list, storey: int) -> list:
    """[{storey, x, y, r}]: the rows' camera positions in time order, thinned so that each kept point is at least
    0.25 m from the one kept before it; r is the 0.4 m clearance."""
    out = []
    for r in rows:
        if not out or math.hypot(r["x"] - out[-1]["x"], r["y"] - out[-1]["y"]) >= KEEP_OUT_SPACING:
            out.append({"storey": storey, "x": r["x"], "y": r["y"], "r": KEEP_OUT_R})
    return out


# ------------------------------------------------------------------------------------------------ states


def realistic_combinations() -> list:
    """The 116 realistic combinations of the five storeys 1-5 (4 n^2 + 3 n + 1 for n = 5, with the nine storey states
    since 'formwork_deck', 1 Dec 2026; 91 with the eight before it), in stages.js enumerateCombinations' order.
    Kat_2's mixed table keeps 111 of them (mixed_states)."""
    n = MIXED_RANGE[1] - MIXED_RANGE[0] + 1
    return [list(c) for c in itertools.product(STOREY_STATES, repeat=n) if check_rules(list(c), MIXED_LIST)]


def mixed_states(n_rows: int, floor_code: str, seed: int = 1) -> dict:
    """The states of a mixed table: {range, list, combinations, row_combo, mixed_settings}.

    combinations: the realistic combinations of storeys 1-5; Kat_2 keeps those whose storey 1 has its slab above
    cast (the camera stands on it). row_combo[row] indexes combinations: the camera storey's state is drawn
    uniformly among the states it takes in the kept list, then a combination uniformly among the kept ones with that
    state, both from random.Random(f"{seed}|replay-mixed|{floor_code}|{row}"). mixed_settings[ci][k] is
    {share, frontDir, halfShare, frontSeed} when combinations[ci][k] is 'stripping' or 'erection' (k = 0 is storey
    1), from random.Random(f"{seed}|replay-mixed-settings|{floor_code}|{ci}|{k}"), else None.
    """
    fc = _floor(floor_code)
    cam = CAMERA_STOREY[fc] - MIXED_RANGE[0]
    kept = [c for c in realistic_combinations() if fc == "1d" or c[0] in SLAB_CAST]
    states = sorted({c[cam] for c in kept})
    members = {st: [i for i, c in enumerate(kept) if c[cam] == st] for st in states}
    row_combo = []
    for row in range(n_rows):
        rng = random.Random("%d|replay-mixed|%s|%d" % (seed, fc, row))
        row_combo.append(rng.choice(members[rng.choice(states)]))
    settings = []
    for ci, combo in enumerate(kept):
        per = []
        for k, key in enumerate(combo):
            if key not in MIXED_KEYS:
                per.append(None)
                continue
            rng = random.Random("%d|replay-mixed-settings|%s|%d|%d" % (seed, fc, ci, k))
            per.append({"share": rng.uniform(*MIXED_SHARE), "frontDir": rng.random() * 2 * math.pi,
                        "halfShare": rng.uniform(*HALF_SHARE), "frontSeed": _uint32(rng)})
        settings.append(per)
    return {"range": list(MIXED_RANGE), "list": MIXED_LIST, "combinations": kept, "row_combo": row_combo,
            "mixed_settings": settings}


def _verticals(scene: dict, storey: int) -> list:
    return [e for e in scene["elements"] if e["storey"] == storey and e["role"] in VERTICAL_ROLES]


def _target_keys(scene: dict, storey: int) -> dict:
    out = {}
    for e in _verticals(scene, storey):
        key = e.get("target_key")
        if key is None:
            continue
        if key in out:
            raise ValueError("sahnede %s hedefi iki kez var" % key)
        out[key] = e["id"]
    return out


def twin_states(scene: dict, labels_path: str, floor_code: str) -> dict:
    """The states of a twin table: {storey_keys (6), elements [{id, key, state, open_faces, source}]}.

    elements holds every column and wall of the camera storey, in id order. A target with a pass-1 label of
    concrete, formwork or starter_bars takes it (source 'label'); mixed_unclear becomes stripping_partial with
    open_faces None, which the page draws (source 'mapped'); not_a_column, a target without a label and an element
    that is not a target take the most frequent of the three among the floor's labels, concrete on a tie or when
    there is none (source 'default'). Only the items of the floor ('Kat_1' or 'Kat_2') are read; their column_id is
    '<floor code>_<key>' (make_label_page.py's rule). The camera storey is 1 for '1d' and 2 for '2d'. A floor with
    no TWIN_STOREY_KEYS or LABELS entry is refused. This function does not check the file's sha256: build_table
    does, for Kat_2, before it calls this. Messages name column ids only, never a label.
    """
    fc = _twin_floor(floor_code)
    storey = CAMERA_STOREY[fc]
    targets = _target_keys(scene, storey)
    if not targets:
        raise ValueError("Bu sahne ikiz sahne değil: kamera katında hedef eleman (target_key) yok.")
    if len(scene["storeys"]) != len(TWIN_STOREY_KEYS[fc]):
        raise ValueError("İkiz kat durumları 6 katlı sahne içindir; bu sahnede %d kat var." % len(scene["storeys"]))
    prefix = fc + "_"
    label_of = {}
    for it in _read_json(labels_path)["items"]:
        if it.get("floor") != FLOOR_NAME[fc]:
            continue
        cid = str(it.get("column_id"))
        key = cid[len(prefix):]
        if not cid.startswith(prefix) or key not in targets:
            raise ValueError("Etiket dosyasındaki %s sahnede hedef değil." % cid)
        if key in label_of:
            raise ValueError("Etiket dosyasında %s iki kez var." % cid)
        if it.get("label") not in LABEL_STATE and it.get("label") not in LABEL_MAPPED \
                and it.get("label") not in LABEL_DEFAULT:
            raise ValueError("Etiket dosyasında %s için bilinmeyen bir etiket var." % cid)
        label_of[key] = it["label"]
    count = Counter(LABEL_STATE[v] for v in label_of.values() if v in LABEL_STATE)
    top = [s for s in LABEL_STATE.values() if count and count[s] == max(count.values())]
    default = top[0] if len(top) == 1 else "concrete"
    elements = []
    for e in _verticals(scene, storey):
        key = e.get("target_key")
        label = label_of.get(key) if key is not None else None
        if label in LABEL_STATE:
            state, source = LABEL_STATE[label], "label"
        elif label in LABEL_MAPPED:
            state, source = LABEL_MAPPED[label], "mapped"
        else:
            state, source = default, "default"
        elements.append({"id": e["id"], "key": key, "state": state, "open_faces": None, "source": source})
    return {"storey_keys": list(TWIN_STOREY_KEYS[fc]), "elements": elements}


# ------------------------------------------------------------------------------------------------ flags


def _in_ring(x: float, y: float, ring) -> bool:
    inside = False
    n = len(ring)
    for i in range(n):
        x0, y0 = ring[i][0], ring[i][1]
        x1, y1 = ring[(i + 1) % n][0], ring[(i + 1) % n][1]
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


def _obb_distance(x: float, y: float, o: dict) -> float:
    dx, dy = x - o["cx"], y - o["cy"]
    u = abs(dx * o["ux"] + dy * o["uy"]) - o["a"]
    v = abs(-dx * o["uy"] + dy * o["ux"]) - o["b"]
    return math.hypot(max(u, 0.0), max(v, 0.0))


def _flagger(scene: dict, storey: int):
    """(x, y) -> (outside_slab, over_hole, near_element) against the storey's floor slabs and its columns and
    walls. over_hole is a point inside a slab's outline and inside one of its holes."""
    slabs = [e for e in scene["elements"] if e["storey"] == storey and e["role"] == "slab" and e.get("footprint")]
    if not slabs:
        raise ValueError("Sahnenin %d. katında döşeme yok." % storey)
    obbs = [e["obb"] for e in _verticals(scene, storey) if e.get("obb")]

    def flags(x, y):
        on = [s for s in slabs if _in_ring(x, y, s["footprint"])]
        hole = any(_in_ring(x, y, h) for s in on for h in (s.get("holes") or []))
        near = any(_obb_distance(x, y, o) <= NEAR_ELEMENT_M for o in obbs)
        return (not on), hole, near
    return flags


# ------------------------------------------------------------------------------------------------ the table


def make_table(kind: str, floor_code: str, scene: dict, scene_id: str, poses: list, crop_keys: dict, name: str,
               seed: int = 1, labels: str | None = None, inputs: dict | None = None) -> dict:
    """The table dict (see build_table) from loaded inputs: scene (a scene.json dict), poses (poses_for_floor's
    rows), crop_keys ({frame: [key]}), labels (the label file's path, read for kind 'twin' only)."""
    if kind not in KINDS:
        raise ValueError("bilinmeyen tür %r: twin, mixed ya da rows olmalı" % (kind,))
    fc = _twin_floor(floor_code) if kind == "twin" else _floor(floor_code)
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise ValueError("geçersiz tablo adı %r: küçük harf, rakam ve tire, en çok 40 karakter" % (name,))
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("geçersiz tohum %r" % (seed,))
    storey = CAMERA_STOREY[fc]
    if storey >= len(scene["storeys"]):
        raise ValueError("Sahnede %d. kat yok." % storey)
    floor_top = float(scene["storeys"][storey]["floor_top"])
    flags = _flagger(scene, storey)
    targets = _target_keys(scene, storey)
    rows, excluded = [], []
    for p in poses:
        if p["offlevel"]:
            excluded.append({"frame": p["frame"], "reason": "offlevel"})
            continue
        keys = sorted(set(crop_keys.get(p["frame"], ())))
        if bool(keys) != bool(p["has_views"]):
            raise ValueError("%s: has_views ile kırpma anahtarları uyuşmuyor" % p["frame"])
        if targets:
            lost = [k for k in keys if k not in targets]
            if lost:
                raise ValueError("%s: sahnede hedefi olmayan kırpma anahtarı: %s" % (p["frame"], ", ".join(lost)))
        x, y = p["plan_x"] + SHIFT[0], p["plan_y"] + SHIFT[1]
        outside, hole, near = flags(x, y)
        row = len(rows)
        rows.append({"row": row, "frame": p["frame"], "t_s": p["t_s"], "x": x, "y": y, "z": floor_top + p["h"],
                     "h": p["h"], "yaw_deg": p["heading_deg"], "pitch_deg": p["pitch_deg"],
                     "roll_deg": p["roll_deg"], "exposure": exposure_for(fc, row, seed),
                     "plan_x": p["plan_x"], "plan_y": p["plan_y"],
                     "flags": {"rolled": bool(p["rolled"]), "has_views": bool(p["has_views"]),
                               "outside_slab": outside, "over_hole": hole, "near_element": near},
                     "crop_keys": keys})
    if not rows:
        raise ValueError("Tabloda hiç satır yok.")
    if any(a["t_s"] >= b["t_s"] for a, b in zip(rows, rows[1:])):
        raise ValueError("Satırlar zaman sırasında değil.")
    if kind == "twin":
        states = twin_states(scene, labels, fc)
    elif kind == "mixed":
        states = mixed_states(len(rows), fc, seed)
    else:
        states = None
    return {"format": FORMAT, "name": name, "kind": kind, "floor": FLOOR_NAME[fc], "floor_code": fc,
            "tour": TOUR[fc], "scene": scene_id, "shift": list(SHIFT), "camera_storey": storey,
            "floor_top": floor_top, "seed": seed, "camera": dict(CAMERAS[fc]), "draw": draw_for(fc, seed),
            "keep_out": keep_out_points(rows, storey), "states": states, "rows": rows, "excluded": excluded,
            "inputs": dict(inputs or {})}


def build_table(kind: str, floor_code: str, scene_id: str, name: str, seed: int = 1, out_dir: str | None = None,
                *, scenes_dir: str | None = None, labels_path: str | None = None, replace: bool = False) -> str:
    """Writes the replay table <name>.json and <name>.json.sha256 into out_dir (default: the replay folder) and
    returns the JSON file's path.

    kind 'twin' needs a twin scene (elements with target_key) and reads the floor's labels: labels_path, or
    LABELS[floor_code] when it is None. For '2d' the label file must be the sealed one: right after the kind, floor
    and name checks, before the scene or any other input is loaded and before the label file is parsed, the file's
    sha256 is compared with LABELS_SHA256['2d'] (work/out/cmp728/freeze/user_labels_kat2.sha256), and a ValueError
    is raised when they differ; nothing is written then. The digest is compared once more after the file was read,
    before the table is written. For '1d' there is no such check. An existing table with the same bytes is left as
    it is; one with other bytes is refused unless replace is True (datasets name a table by its sha256).
    """
    if kind not in KINDS:
        raise ValueError("bilinmeyen tür %r: twin, mixed ya da rows olmalı" % (kind,))
    fc = _twin_floor(floor_code) if kind == "twin" else _floor(floor_code)
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise ValueError("geçersiz tablo adı %r: küçük harf, rakam ve tire, en çok 40 karakter" % (name,))
    labels = None
    if kind == "twin":
        labels = labels_path or LABELS[fc]
        _check_sealed_labels(fc, labels)
    scene = load_scene(scene_id, scenes_dir)
    used = check_shift(scene, scenes_dir)
    inputs = {"poses": _input(POSES[fc]), "sfm": _input(SFM[fc]), "registration": _input(REGISTRATION[fc]),
              "views": _input(VIEWS), "scene": _input(_scene_path(scene_id, scenes_dir))}
    for k, path in used.items():
        inputs[k] = _input(path)
    if kind == "twin":
        inputs["labels"] = _input(labels)
    inputs["script"] = _input(os.path.abspath(__file__))
    table = make_table(kind, fc, scene, scene_id, poses_for_floor(fc), crop_keys_for_floor(fc), name, seed=seed,
                       labels=labels, inputs=inputs)
    if kind == "twin":
        _check_sealed_labels(fc, labels)       # the file that was read is still the sealed one
    data = (json.dumps(table, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()
    folder = out_dir or REPLAY_DIR
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name + ".json")
    if os.path.exists(path) and not replace:
        with open(path, "rb") as f:
            same = f.read() == data
        if not same:
            raise ValueError("%s zaten var ve içeriği farklı; üzerine yazmak için replace (--replace) gerekir."
                             % (name + ".json"))
    for target, payload in ((path, data), (path + ".sha256", digest.encode("ascii"))):
        tmp = target + ".tmp"
        with open(tmp, "wb") as f:
            f.write(payload)
        os.replace(tmp, target)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Yeniden oynatma tablosu (ikiz, karma ya da yalnızca satırlar).")
    ap.add_argument("kind", choices=KINDS)
    ap.add_argument("floor_code", choices=sorted(FLOOR_NAME))
    ap.add_argument("scene_id")
    ap.add_argument("name")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None, help="çıktı klasörü (varsayılan: work/out/cmp728/sim3d/replay)")
    ap.add_argument("--scenes", default=None, help="sahne klasörü")
    ap.add_argument("--labels", default=None,
                    help="etiket dosyası (yalnızca twin; varsayılan: katın kendi dosyası). Kat_2 için yalnızca "
                         "mühürlü dosya kabul edilir: sha256 değeri freeze/user_labels_kat2.sha256 içindekiyle "
                         "aynı olmalı")
    ap.add_argument("--replace", action="store_true", help="içeriği farklı olan tablonun üzerine yaz")
    a = ap.parse_args(argv)
    try:
        path = build_table(a.kind, a.floor_code, a.scene_id, a.name, seed=a.seed, out_dir=a.out,
                           scenes_dir=a.scenes, labels_path=a.labels, replace=a.replace)
    except (ValueError, OSError) as e:
        print("Hata: %s" % e, file=sys.stderr)
        return 2
    with open(path, encoding="utf-8") as f:
        t = json.load(f)
    with open(path + ".sha256", encoding="ascii") as f:
        digest = f.read()
    rows = t["rows"]
    print("tablo: %s  tür: %s  kat: %s  sahne: %s  tohum: %d" % (t["name"], t["kind"], t["floor"], t["scene"],
                                                              t["seed"]))
    print("satır: %d  dışarıda bırakılan: %d  görünümü olan satır: %d  kırpma anahtarı: %d"
          % (len(rows), len(t["excluded"]), sum(r["flags"]["has_views"] for r in rows),
             sum(len(r["crop_keys"]) for r in rows)))
    print("bayraklar: " + "  ".join("%s %d" % (k, sum(r["flags"][k] for r in rows))
                                    for k in ("rolled", "outside_slab", "over_hole", "near_element")))
    print("yol noktası (keep_out): %d" % len(t["keep_out"]))
    if t["kind"] == "mixed":
        print("kombinasyon: %d  kullanılan: %d" % (len(t["states"]["combinations"]),
                                                  len(set(t["states"]["row_combo"]))))
    elif t["kind"] == "twin":
        print("durumu yazılan eleman: %d" % len(t["states"]["elements"]))
    print("dosya: %s" % path)
    print("sha256: %s" % digest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
