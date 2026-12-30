"""CMP 728 3D simulator: the post-processor of a generated dataset (DATAGEN_DESIGN.md §9).

Run: PYTHONIOENCODING=utf-8 python -B scripts/cmp728/sim3d/datagen_post.py <dataset folder> [--replace] [--scenes DIR]
Reads <dataset>/config.json, frames/c*/f*/{rgb.jpg, sem.png, inst.png, depth.png, meta.json}, verify/ and the scene's
scene.json; writes only <dataset>/post/ (via post.new/, swapped in when complete):
  crops/c%03d/f%04d_<id>.jpg   576 x 768 crops of the columns and walls of the camera storey (visible_share >= 0.5)
  manifest.csv                 one row per frame (kind=frame) and one per crop (kind=crop)
  captions.jsonl               per frame: three Turkish and three English template captions, and a structured record
  stats.json, validation.md    counts, and the problems validate() found (the checks are listed at validate())
  splits.json                  whole combinations assigned to train / val / test, seeded by config.seed
It imports croprule's pure functions only (cam_matrix, Camera, silhouette_points, window_of, cut, encode_jpeg). It uses
no model and no network, and never reads real_frames.py or sim_render.py.

A replay dataset (config.json has `replay`: a twin or a mixed set, TWIN_DESIGN.md §9) takes its own branch of run():
crops for every real view of the floor (and the course's noise crops), joined to the real side in manifest.csv;
captions.jsonl, stats.json, validation.md; no splits.json. It reads the replay table, views.json and the course's
crops_manifest.csv / crops_flags.csv (no image of the site, no label file).
Pairing check: PYTHONIOENCODING=utf-8 python -B scripts/cmp728/sim3d/datagen_post.py pair <twin folder> <mixed folder>
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import math
import os
import re
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
import croprule  # noqa: E402  (read-only; pure functions only)

DEFAULT_SCENES = os.path.join(PROJECT, "work", "out", "cmp728", "sim3d", "scenes")
FRAME_W, FRAME_H = croprule.FRAME_W, croprule.FRAME_H
CROP_ROLES = ("column", "wall")
MIN_SHARE = 0.5                          # a crop needs this visible_share
# A crop window over this many frames in area is left out and counted (at least 98.4 % of it is grey padding).
# croprule.cut fills a canvas of the window's size before it shrinks it, and an element that reaches the camera
# plane can give a window of hundreds of thousands of pixels: gercekci-v2's c061/f0002 asked for 89.5 GB (1 Dec 2026).
MAX_WINDOW_FRAMES = 64
WINDOW_TOLERANCE = 2                     # px between the page's window and croprule's
VERIFY_MAD = 0.5                         # grey levels
MIN_FREE = 20 * 1024 ** 3                # the run must leave this much free
CROP_BYTES = 100_000                     # the estimate per crop
NEAR_M = 4.0                             # near < 4 m
MIN_PIXELS = 100                         # an element or clutter item smaller than this is not "in view"
MODES = ("target", "walk", "drone")
# replay datasets (TWIN_DESIGN.md §8, §9)
DEFAULT_REPLAY = os.path.join(PROJECT, "work", "out", "cmp728", "sim3d", "replay")
REPLAY_FORMAT = "cmp728-replay/1"
REPLAY_NAME = re.compile(r"^[a-z0-9-]{1,40}$")
REPLAY_KINDS = ("twin", "mixed")
REPLAY_MODE = "replay"
WINDOW_B_LIMIT = 32                      # px between a replay crop's window and the real one: above it, a problem
WINDOW_B_STEP = 16                       # one 3:4 size step: a difference the real camera's lens distortion explains
NEAR_COURSE_S = 1.0                      # "within 1.0 s of a course-test frame"
POSE_KEYS = ("x", "y", "z", "h", "yaw_deg", "pitch_deg", "roll_deg")
INTRINSIC_KEYS = ("width", "height", "fx", "fy", "cx", "cy")
REAL_INPUTS = {"views": os.path.join(PROJECT, "work", "out", "main_finding", "views", "views.json"),
               "manifest": os.path.join(PROJECT, "work", "out", "cmp728", "real", "crops_manifest.csv"),
               "flags": os.path.join(PROJECT, "work", "out", "cmp728", "real", "crops_flags.csv")}
FRAME_FILES = ("rgb.jpg", "sem.png", "inst.png", "depth.png", "meta.json")

# stages.js
STOREY_STATES = ('concrete', 'stripping', 'formwork_cast', 'concrete_open', 'formwork_open', 'formwork_deck',
                 'erection', 'starter_bars', 'empty')
SLAB_CAST = ('concrete', 'stripping', 'formwork_cast')
FORMS_UNDER_SLAB = ('stripping', 'formwork_cast')
STRIPPED_COLUMNS = ('concrete', 'stripping', 'concrete_open')
# the element states of a column or wall that each storey state allows (stages.js ELEMENT_OF_STOREY, MIXED_ELEMENT)
ELEMENT_STATES_OF = {'concrete': ('concrete',), 'concrete_open': ('concrete',), 'formwork_cast': ('formwork',),
                     'formwork_open': ('formwork',), 'formwork_deck': ('formwork',),
                     'starter_bars': ('starter_bars',),
                     'stripping': ('concrete', 'formwork', 'stripping_partial'),
                     'erection': ('formwork', 'starter_bars', 'erection_partial'), 'empty': ()}
HALF_STATES = ('stripping_partial', 'erection_partial')
FACES = ('+u', '-u', '+v', '-v')
# sensors.js CLASSES, by index (sem.png's values); 255 is sky
CLASSES = ('ground', 'slab', 'beam', 'column', 'wall', 'stair', 'panel', 'formwork', 'rebar', 'prop', 'kicker',
           'material', 'worker')
SKY = 255
C_SLAB, C_BEAM, C_COLUMN, C_WALL, C_OTHER, C_PANEL, C_FORMWORK, C_REBAR, C_PROP, C_KICKER, C_MATERIAL, C_WORKER = \
    range(1, 13)

STOREY_TR = {'concrete': 'beton', 'stripping': 'kalıp sökülüyor', 'formwork_cast': 'kalıp, üstü dökülmüş',
             'concrete_open': 'beton, üstü açık', 'formwork_open': 'kalıp, üstü açık',
             'formwork_deck': 'tüm kat kalıpta', 'erection': 'kalıp kuruluyor', 'starter_bars': 'filiz',
             'empty': 'boş'}
STOREY_EN = {'concrete': 'concrete', 'stripping': 'formwork being stripped',
             'formwork_cast': 'formwork, slab above cast', 'concrete_open': 'concrete, top open',
             'formwork_open': 'formwork, top open', 'formwork_deck': 'whole storey in formwork',
             'erection': 'formwork being erected', 'starter_bars': 'starter bars', 'empty': 'empty'}
ELEMENT_TR = {'concrete': 'beton', 'formwork': 'kalıp', 'starter_bars': 'filiz',
              'stripping_partial': 'kalıbı kısmen sökülmüş', 'erection_partial': 'kalıbı kısmen kurulmuş'}
ELEMENT_EN = {'concrete': 'concrete', 'formwork': 'formwork', 'starter_bars': 'starter bars',
              'stripping_partial': 'partly stripped formwork', 'erection_partial': 'partly erected formwork'}
ROLE_TR = {'column': 'kolon', 'wall': 'perde'}
ROLE_EN = {'column': 'column', 'wall': 'wall'}
CLUTTER_TR = {'prop_field': 'dikme alanı', 'panel_stack': 'kalıp paneli yığını', 'material_stack': 'malzeme yığını',
              'timber_stack': 'kereste yığını', 'worker': 'işçi', 'wheelbarrow': 'el arabası', 'bucket': 'kova',
              'debris': 'moloz', 'cable_reel': 'kablo makarası'}
CLUTTER_EN = {'prop_field': 'prop field', 'panel_stack': 'formwork panel stack', 'material_stack': 'material stack',
              'timber_stack': 'timber stack', 'worker': 'worker', 'wheelbarrow': 'wheelbarrow', 'bucket': 'bucket',
              'debris': 'debris', 'cable_reel': 'cable reel'}
POS_TR = {'left': 'solda', 'centre': 'ortada', 'right': 'sağda'}
POS_EN = {'left': 'on the left', 'centre': 'in the centre', 'right': 'on the right'}
MODE_TR = {'target': 'hedefe bakan kare', 'walk': 'yürüyüş karesi', 'drone': 'havadan dron karesi'}
MODE_EN = {'target': 'target-facing frame', 'walk': 'walking frame', 'drone': 'aerial drone frame'}


class PostError(Exception):
    """A refusal, with a plain message."""


# ------------------------------------------------------------------------------------------------ small helpers


def _free_bytes(path: str) -> int:
    return shutil.disk_usage(path).free


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _read_image(path, flags):
    import cv2
    a = np.fromfile(path, np.uint8)
    img = cv2.imdecode(a, flags) if a.size else None
    if img is None:
        raise ValueError("cannot read %s" % os.path.basename(path))
    return img


def _rel(*parts) -> str:
    return "/".join(parts)


def _frames(dataset_dir):
    """[(combo, frame, folder)] of every finished frame folder (f%04d with a meta.json), in order."""
    out = []
    for p in sorted(glob.glob(os.path.join(dataset_dir, "frames", "c[0-9][0-9][0-9]", "f[0-9][0-9][0-9][0-9]"))):
        c, f = os.path.basename(os.path.dirname(p)), os.path.basename(p)
        if re.fullmatch(r"c\d{3,}", c) and re.fullmatch(r"f\d{4,}", f) and os.path.isdir(p):
            out.append((int(c[1:]), int(f[1:]), p))
    return out


def load_scene(dataset_dir, config, scenes_dir=None):
    """The scene.json of the dataset's scene: scenes_dir, else the sibling scenes/ folder of datasets/, else the
    project's work/out/cmp728/sim3d/scenes."""
    name = config["scene"]
    cands = [scenes_dir] if scenes_dir else [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(dataset_dir))),
                                                           "scenes"), DEFAULT_SCENES]
    for base in cands:
        p = os.path.join(base, name, "scene.json")
        if os.path.isfile(p):
            return _read_json(p)
    raise PostError("The scene %s was not found (looked for scene.json in %s)." % (name, ", ".join(cands)))


# ------------------------------------------------------------------------------------------------ rules


def check_rules(states, list_name) -> bool:
    """A port of stages.js isValidCombination: 'rules' is the support rule and not all empty; 'realistic' adds the
    two realism rules. A non-list, an unknown state and an empty combination are not valid; an unknown list name
    raises ValueError (stages.js raises RangeError)."""
    if list_name not in ("rules", "realistic"):
        raise ValueError("unknown combination list %r: use 'rules' or 'realistic'" % (list_name,))
    realistic = list_name == "realistic"
    if not isinstance(states, (list, tuple)):
        return False
    seq = list(states)
    for k, s in enumerate(seq):
        if s not in STOREY_STATES:
            return False
        if k > 0 and s != 'empty' and seq[k - 1] not in SLAB_CAST:                      # rule 1
            return False
        if not realistic:
            continue
        if s in STRIPPED_COLUMNS and any(seq[j] in FORMS_UNDER_SLAB for j in range(k)):  # rule 3
            return False
        if s == 'empty' and (k == 0 or seq[k - 1] in SLAB_CAST):                         # rule 4
            return False
    return any(s != 'empty' for s in seq)


# ------------------------------------------------------------------------------------------------ crops


def window_of_edges(L, R) -> list:
    """The P0 window of silhouette edges: rounded to 2 decimals (np.round, as real_frames.window_of_edges does),
    then croprule.window_of."""
    L = np.round(np.asarray(L, float), 2)
    R = np.round(np.asarray(R, float), 2)
    return [int(v) for v in croprule.window_of(L, R)]


def _elements_by_id(scene):
    return {e["id"]: e for e in scene.get("elements", []) if "id" in e}


def _element_window(el, pose, cam=None, noise=(0.0, 0.0, 0.0)):
    """The croprule window of one scene element seen from a pose {x, y, h, yaw_deg, pitch_deg, roll_deg}; None when
    the element has no obb or a silhouette sample lies behind the camera. cam: a croprule.Camera (default: the
    frozen pinhole fx = fy = 976.9). noise: (dx, dy, dpsi_deg) added to x, y and the heading, as real_frames.recut
    adds them."""
    o = el.get("obb")
    if not o:
        return None
    u = np.array([o["ux"], o["uy"]], float)
    v = np.array([-o["uy"], o["ux"]], float)
    c = np.array([o["cx"], o["cy"]], float)
    corners = np.array([c + o["a"] * u + o["b"] * v, c - o["a"] * u + o["b"] * v, c - o["a"] * u - o["b"] * v,
                        c + o["a"] * u - o["b"] * v])
    R = croprule.cam_matrix(math.radians(pose["yaw_deg"] + noise[2]), math.radians(pose["pitch_deg"]),
                            math.radians(pose["roll_deg"]))
    C = np.array([pose["x"] + noise[0], pose["y"] + noise[1], pose["h"]], float)
    sp = croprule.silhouette_points(corners, c, C, R, cam if cam is not None else croprule.Camera())
    if sp is None:
        return None
    return window_of_edges(sp[0], sp[1])


def _crop_candidates(meta):
    """The instances of a frame that earn a crop: target and walk frames only, columns and walls of the camera
    storey, visible_share >= 0.5."""
    cam = meta.get("camera") or {}
    pose = cam.get("pose") or {}
    if meta.get("mode") not in ("target", "walk") or cam.get("storey") is None or pose.get("h") is None:
        return []
    out = []
    for i in meta.get("instances", []):
        vs = i.get("visible_share")
        if (i.get("kind") == "element" and i.get("role") in CROP_ROLES and i.get("storey") == cam["storey"]
                and vs is not None and vs >= MIN_SHARE):
            out.append(i)
    return out


def window_too_large(win, width, height) -> bool:
    """Whether a crop window [x0, y0, x1, y1] is over MAX_WINDOW_FRAMES frames of width x height in area."""
    return (win[2] - win[0]) * (win[3] - win[1]) > MAX_WINDOW_FRAMES * width * height


def crops_for_frame(meta, bgr, scene, left_out=None) -> list:
    """The crops of one frame: [{id, role, state, storey, open_faces, visible_share, parts_share, window,
    grey_share, mode, file, jpeg}]. bgr is rgb.jpg read with cv2.imread (BGR). An element without a silhouette
    (a sample behind the camera, no obb) gives no crop. Neither does a window too large to cut (window_too_large):
    when left_out is a list, {id, window} of each such candidate is appended to it."""
    by_id = _elements_by_id(scene)
    pose = meta["camera"]["pose"]
    frame = int(meta["frame"])
    out = []
    for i in _crop_candidates(meta):
        el = by_id.get(i["id"])
        win = _element_window(el, pose) if el else None
        if win is None:
            continue
        if window_too_large(win, bgr.shape[1], bgr.shape[0]):
            if left_out is not None:
                left_out.append({"id": i["id"], "window": win})
            continue
        img, _scale, grey = croprule.cut(bgr, win)
        out.append({"id": i["id"], "role": i["role"], "state": i.get("state"), "storey": i.get("storey"),
                    "open_faces": i.get("open_faces"), "visible_share": i["visible_share"],
                    "parts_share": i.get("parts_share"), "window": win, "grey_share": float(grey),
                    "mode": meta["mode"], "file": "f%04d_%d.jpg" % (frame, i["id"]),
                    "jpeg": croprule.encode_jpeg(img, 90)})
    return out


# ------------------------------------------------------------------------------------------------ captions


def _position(box):
    cx = (box[0] + box[2]) / 2.0
    return "left" if cx < FRAME_W / 3.0 else ("centre" if cx < 2 * FRAME_W / 3.0 else "right")


def _record(meta):
    cam = meta.get("camera") or {}
    k = cam.get("storey")
    storeys = meta.get("storeys", [])
    cur = next((s for s in storeys if s.get("index") == k), None) if k is not None else None
    insts = meta.get("instances", [])
    groups = {}
    for i in insts:
        if i.get("kind") != "element" or i.get("role") not in CROP_ROLES or not i.get("state"):
            continue
        if (i.get("pixels") or 0) < MIN_PIXELS or (k is not None and i.get("storey") != k):
            continue
        d = i.get("distance")
        key = (i["role"], i["state"], _position(i["box"]), d is not None and d < NEAR_M)
        groups[key] = groups.get(key, 0) + 1
    elements = [{"role": r, "state": s, "position": p, "near": n, "count": c}
                for (r, s, p, n), c in sorted(groups.items())]
    clutter = {}
    seen = set()
    for i in insts:
        if i.get("kind") == "clutter" and (i.get("pixels") or 0) >= MIN_PIXELS and i.get("clutter_kind"):
            g = (i["clutter_kind"], i.get("group", i["id"]))
            if g not in seen:
                seen.add(g)
                clutter[i["clutter_kind"]] = clutter.get(i["clutter_kind"], 0) + 1
    progress = [{"index": s.get("index"), "name": s.get("name"), "state": s.get("state"),
                 "mixed_share": (s.get("mixed") or {}).get("share")} for s in storeys]
    return {"mode": meta.get("mode"), "planned_mode": meta.get("planned_mode"), "fallback": meta.get("fallback"),
            "storey": k, "storey_name": cam.get("storey_name"), "storey_state": cur.get("state") if cur else None,
            "elements": elements, "clutter": dict(sorted(clutter.items())),
            "workers": clutter.get("worker", 0), "progress": progress,
            "combination": meta.get("combination")}


def _plural_en(n, word):
    return "%d %s%s" % (n, word, "" if n == 1 else "s")


def _percent(x):
    return "%d" % round(100 * x)


def _parts(rec, lang):
    """The phrases of one language: where, stage, elements, clutter, progress (empty strings when not applicable)."""
    tr = lang == "tr"
    stw, elw = (STOREY_TR, ELEMENT_TR) if tr else (STOREY_EN, ELEMENT_EN)
    rw, cw, pw = (ROLE_TR, CLUTTER_TR, POS_TR) if tr else (ROLE_EN, CLUTTER_EN, POS_EN)
    mode = (MODE_TR if tr else MODE_EN).get(rec["mode"], str(rec["mode"]))
    if rec["storey"] is not None:
        where = rec["storey_name"] or ("kat %s" % rec["storey"] if tr else "storey %s" % rec["storey"])
        stage = stw.get(rec["storey_state"], str(rec["storey_state"]))
    else:
        where, stage = "", ""
    el = []
    for e in rec["elements"]:
        near = ("yakın" if e["near"] else "uzak") if tr else ("near" if e["near"] else "far")
        who = ("%d %s" % (e["count"], rw[e["role"]])) if tr else _plural_en(e["count"], rw[e["role"]])
        el.append("%s (%s, %s, %s)" % (who, elw.get(e["state"], e["state"]), pw[e["position"]], near))
    if el:
        elements = "; ".join(el)
    else:
        elements = "görünür kolon veya perde yok" if tr else "no column or wall in view"
    cl = []
    for kind, n in rec["clutter"].items():
        name = cw.get(kind, kind)
        cl.append(("%d %s" % (n, name)) if tr else _plural_en(n, name))
    clutter = ", ".join(cl) if cl else ("belirgin şantiye malzemesi yok" if tr else "no site clutter in view")
    pr = []
    for s in rec["progress"]:
        t = "%s: %s" % (s["name"], stw.get(s["state"], s["state"]))
        if s["mixed_share"] is not None and s["state"] in ("stripping", "erection"):
            if tr:
                t += " (%%%s %s)" % (_percent(s["mixed_share"]), "sökülmüş" if s["state"] == "stripping" else "kurulmuş")
            else:
                t += " (%s%% %s)" % (_percent(s["mixed_share"]), "stripped" if s["state"] == "stripping" else "erected")
        pr.append(t)
    return {"mode": mode, "where": where, "stage": stage, "elements": elements, "clutter": clutter,
            "progress": "; ".join(pr), "aerial": rec["storey"] is None}


def _phrase(p, lang, n):
    """Phrasing n (0, 1 or 2) from the parts of one language."""
    if lang == "tr":
        if p["aerial"]:
            t = [("Havadan bir dron görüntüsü. Kolon ve perdeler: %(elements)s. Sahada: %(clutter)s. Binanın durumu: %(progress)s."),
                 ("Dron kadrajı; yapı kat kat şöyle ilerlemiş: %(progress)s. Görünen elemanlar: %(elements)s. %(clutter)s."),
                 ("Yukarıdan bakış. Katların aşamaları: %(progress)s. Elemanlar: %(elements)s. Saha: %(clutter)s.")]
        else:
            t = [("%(mode)s, %(where)s katında; kat aşaması: %(stage)s. Görünen elemanlar: %(elements)s. Sahada: %(clutter)s. "
                  "Binanın durumu: %(progress)s."),
                 ("%(where)s: %(stage)s. Kadrajda %(elements)s. Saha: %(clutter)s. Katlar: %(progress)s."),
                 ("Kamera %(where)s katında (%(mode)s). Bu katın aşaması %(stage)s. Elemanlar: %(elements)s. %(clutter)s. "
                  "Yapının ilerleyişi: %(progress)s.")]
    else:
        if p["aerial"]:
            t = ["An aerial drone view. Columns and walls: %(elements)s. On site: %(clutter)s. Building progress: %(progress)s.",
                 "A drone frame; the building stands storey by storey as follows: %(progress)s. In view: %(elements)s. %(clutter)s.",
                 "A view from above. Storey stages: %(progress)s. Elements: %(elements)s. Site: %(clutter)s."]
        else:
            t = ["A %(mode)s on %(where)s, whose stage is %(stage)s. In view: %(elements)s. On site: %(clutter)s. "
                 "Building progress: %(progress)s.",
                 "%(where)s: %(stage)s. The frame shows %(elements)s. Site: %(clutter)s. Storeys: %(progress)s.",
                 "The camera stands on %(where)s (%(mode)s). This storey is at the stage %(stage)s. Elements: %(elements)s. "
                 "%(clutter)s. How the building stands: %(progress)s."]
    return t[n] % p


def captions(meta, scene=None) -> dict:
    """Template captions from the meta only (no model): {'tr': [3 str], 'en': [3 str], 'record': dict}. They name the
    camera storey's stage, the elements in view (state, left / centre / right by the box centre's thirds, near < 4 m
    or far), the clutter and workers, and each storey's stage. record holds the same facts."""
    rec = _record(meta)
    out = {"record": rec}
    for lang in ("tr", "en"):
        p = _parts(rec, lang)
        out[lang] = [_phrase(p, lang, n) for n in range(3)]
    return out


# ------------------------------------------------------------------------------------------------ verify


def compare_verify(dataset_dir) -> dict:
    """Every verify/cXXX_fYYYY against frames/cXXX/fYYYY: sem, inst and depth array-equal, rgb within a mean absolute
    difference of VERIFY_MAD grey levels. Returns {checked, ok, failed: [message]}."""
    import cv2
    checked = ok = 0
    failed = []
    for d in sorted(glob.glob(os.path.join(dataset_dir, "verify", "c*_f*"))):
        name = os.path.basename(d)
        m = re.fullmatch(r"c(\d+)_f(\d+)", name)
        if not m or not os.path.isdir(d):
            continue
        checked += 1
        src = os.path.join(dataset_dir, "frames", "c%03d" % int(m.group(1)), "f%04d" % int(m.group(2)))
        if not os.path.isdir(src):
            failed.append("verify/%s: no source frame" % name)
            continue
        bad = []
        for fn, flags in (("sem.png", cv2.IMREAD_UNCHANGED), ("inst.png", cv2.IMREAD_UNCHANGED),
                          ("depth.png", cv2.IMREAD_UNCHANGED), ("rgb.jpg", cv2.IMREAD_COLOR)):
            try:
                a, b = _read_image(os.path.join(src, fn), flags), _read_image(os.path.join(d, fn), flags)
            except (OSError, ValueError) as e:
                bad.append("%s (%s)" % (fn[:-4], e))
                continue
            if a.shape != b.shape or a.dtype != b.dtype:
                bad.append("%s (shape or type differs)" % fn[:-4])
            elif fn == "rgb.jpg":
                mad = float(np.abs(a.astype(np.int32) - b.astype(np.int32)).mean())
                if mad > VERIFY_MAD:
                    bad.append("rgb (mean difference %.2f grey levels)" % mad)
            elif not np.array_equal(a, b):
                bad.append("%s (%d pixels differ)" % (fn[:-4], int((a != b).sum())))
        if bad:
            failed.append("verify/%s: %s" % (name, "; ".join(bad)))
        else:
            ok += 1
    return {"checked": checked, "ok": ok, "failed": failed}


# ------------------------------------------------------------------------------------------------ validation


def allowed_classes(inst) -> set:
    """The sem classes the page can draw one instance with (app.js: buildGroups' bodies, buildParts' formwork and
    bars, the shoring props, buildClutter; sensors.js CLASSES). An id covers an element's body and its own parts:
    - a column or wall: its body (column 3, wall 4) while it is concrete or partly stripped; panels 6 and soldiers
      and clamps 7 in formwork and in the two half states; bars and ties 8 in every state; a kicker 10 in every state
      but concrete (an unknown state: all of these);
    - a slab 1, a beam 2, a stair or any other building element 5;
    - a slab or beam in the state 'formwork': panels 6 only. It is the ceiling of a storey that is all in formwork
      ('formwork_deck', 1 Dec 2026): not cast yet, drawn as its plywood formwork under its own id (stages.js
      ceilingFormwork; datagen_run.js describeInstances gives it this state);
    - a shoring prop of the page 9; clutter: a prop field's prop 9, a worker 12, every other kind 11."""
    kind, role = inst.get("kind"), inst.get("role")
    if kind == "prop":
        return {C_PROP}
    if kind == "clutter":
        return {{"prop_field": C_PROP, "worker": C_WORKER}.get(inst.get("clutter_kind"), C_MATERIAL)}
    if role in CROP_ROLES:
        body = C_COLUMN if role == "column" else C_WALL
        st = inst.get("state")
        if st not in ELEMENT_EN:
            return {body, C_PANEL, C_FORMWORK, C_REBAR, C_KICKER}
        out = {C_REBAR}
        if st in ("concrete", "stripping_partial"):
            out.add(body)
        if st == "formwork" or st in HALF_STATES:
            out |= {C_PANEL, C_FORMWORK}
        if st != "concrete":
            out.add(C_KICKER)
        return out
    if role in ("slab", "beam") and inst.get("state") == "formwork":
        return {C_PANEL}
    return {{"slab": C_SLAB, "beam": C_BEAM}.get(role, C_OTHER)}


def mask_stats(inst, sem) -> dict:
    """Per instance id in inst.png (value - 1; 0 is no instance): {id: (pixels, [x0, y0, x1, y1], classes)} with the
    box as meta.json has it (datagen_run.js instanceStats: x1 and y1 exclusive, rows top-down) and classes the set of
    sem.png values on its pixels."""
    w = inst.shape[1]
    flat = inst.ravel()
    idx = np.flatnonzero(flat)
    if idx.size == 0:
        return {}
    order = np.argsort(flat[idx], kind="stable")                    # within an id the pixels stay in row order
    pos = idx[order]
    sid = flat[pos]
    starts = np.flatnonzero(np.r_[True, sid[1:] != sid[:-1]])
    ends = np.r_[starts[1:], sid.size]
    ys, xs = pos // w, pos % w
    x0, x1 = np.minimum.reduceat(xs, starts), np.maximum.reduceat(xs, starts) + 1
    y0, y1 = ys[starts], ys[ends - 1] + 1
    group = np.repeat(np.arange(starts.size), ends - starts)
    table = np.bincount(group * 256 + sem.ravel()[pos], minlength=starts.size * 256).reshape(starts.size, 256) > 0
    return {int(sid[s]) - 1: (int(e - s), [int(x0[g]), int(y0[g]), int(x1[g]), int(y1[g])],
                              {int(c) for c in np.flatnonzero(table[g])})
            for g, (s, e) in enumerate(zip(starts, ends))}


def _class_name(c) -> str:
    return "%s (%d)" % (CLASSES[c], c) if 0 <= c < len(CLASSES) else str(c)


def _label_problems(tag, meta, imgs, show_state=True) -> list:
    """The masks of one frame against its meta.json, both ways (imgs: {file name: array}, only the files that
    could be read): every inst.png id is in meta and every meta instance is in inst.png; pixels and box equal the
    mask's; the classes on an instance's pixels are ones the page draws it with; sem.png holds only the page's
    classes; a sky pixel (class 255) has no instance and no depth. show_state False leaves the element's state out
    of a message (a twin's states are the user's labels)."""
    out = []
    inst, sem, depth = imgs.get("inst.png"), imgs.get("sem.png"), imgs.get("depth.png")
    if sem is not None:
        present = np.flatnonzero(np.bincount(sem.ravel(), minlength=256))
        odd = [int(c) for c in present if c >= len(CLASSES) and c != SKY]
        if odd:
            out.append("%s: sem.png has classes the page does not have: %s" % (tag, ", ".join(map(str, odd))))
        sky = sem == SKY
        if inst is not None:
            n = int(np.count_nonzero(inst[sky]))
            if n:
                out.append("%s: sky (class 255 in sem.png) has an instance in inst.png on %d pixels" % (tag, n))
        if depth is not None:
            n = int(np.count_nonzero(depth[sky]))
            if n:
                out.append("%s: sky (class 255 in sem.png) has a depth in depth.png on %d pixels" % (tag, n))
    if inst is None:
        return out
    stats = mask_stats(inst, sem if sem is not None else np.zeros(inst.shape, np.uint8))
    by_id = {}
    for i in meta.get("instances", []):
        by_id.setdefault(i.get("id"), i)
    for id_ in sorted(stats):
        if id_ not in by_id:
            out.append("%s: inst id %d in inst.png is not in meta.json" % (tag, id_))
    for id_, i in by_id.items():
        if id_ not in stats:
            if (i.get("pixels") or 0) > 0:
                out.append("%s: id %s of meta.json (%s pixels) is not in inst.png" % (tag, id_, i.get("pixels")))
            continue
        pixels, box, classes = stats[id_]
        if i.get("pixels") != pixels:
            out.append("%s: id %s: meta.json says %s pixels, the mask has %d" % (tag, id_, i.get("pixels"), pixels))
        if list(i.get("box") or []) != box:
            out.append("%s: id %s: meta.json's box %s is not the mask's %s" % (tag, id_, i.get("box"), box))
        if sem is not None:
            wrong = sorted(classes - allowed_classes(i) - {SKY})    # sky inside an instance is reported above
            if wrong:
                what = i.get("role") or i.get("clutter_kind") or i.get("kind")
                state = "state %s" % i.get("state") if show_state else "its state"
                out.append("%s: id %s (%s, %s) has the class %s in sem.png, which the page does not draw it with"
                           % (tag, id_, what, state, ", ".join(_class_name(c) for c in wrong)))
    return out


def _state_problems(tag, meta) -> list:
    """The element states of one frame's columns and walls against their storey's state (ELEMENT_STATES_OF), and
    their open_faces: 1 to 3 distinct FACES exactly on the two half states, none on any other state."""
    out = []
    storey_state = {s.get("index"): s.get("state") for s in meta.get("storeys", [])}
    for i in meta.get("instances", []):
        if i.get("kind") != "element" or i.get("role") not in CROP_ROLES:
            continue
        st, ss = i.get("state"), storey_state.get(i.get("storey"))
        if st not in ELEMENT_STATES_OF.get(ss, ()):
            out.append("%s: id %s (%s): its state %r does not fit its storey's state %r (storey %s)"
                       % (tag, i.get("id"), i.get("role"), st, ss, i.get("storey")))
        faces = i.get("open_faces")
        if st in HALF_STATES:
            ok = (isinstance(faces, list) and 1 <= len(faces) <= 3 and len(set(faces)) == len(faces)
                  and all(f in FACES for f in faces))
        else:
            ok = faces is None or faces == []
        if not ok:
            out.append("%s: id %s (%s, state %s): open_faces %s (a half state has 1 to 3 distinct faces of %s, any "
                       "other state none)" % (tag, i.get("id"), i.get("role"), st, json.dumps(faces), " ".join(FACES)))
    return out


FRAME_SHAPES = {"rgb.jpg": ((FRAME_H, FRAME_W, 3), np.uint8, 1), "sem.png": ((FRAME_H, FRAME_W), np.uint8, -1),
                "inst.png": ((FRAME_H, FRAME_W), np.uint16, -1), "depth.png": ((FRAME_H, FRAME_W), np.uint16, -1)}
# the third number is cv2's read flag: IMREAD_COLOR 1, IMREAD_UNCHANGED -1


def _frame_image_problems(tag, folder, meta, miss, show_state=True) -> list:
    """The four images of one frame: each against its sha256 in meta.json, its shape and type, and the masks
    against meta.json (_label_problems). miss: the files already reported as missing."""
    import cv2
    problems = []
    imgs = {}
    sums = meta.get("files") if isinstance(meta.get("files"), dict) else {}
    for fn, (shape, dt, flags) in FRAME_SHAPES.items():
        if fn in miss:
            continue
        try:
            with open(os.path.join(folder, fn), "rb") as fh:
                data = fh.read()
        except OSError as e:
            problems.append("%s: cannot read %s (%s)" % (tag, fn, e))
            continue
        if fn not in sums:
            problems.append("%s: meta.json has no sha256 of %s" % (tag, fn))
        elif hashlib.sha256(data).hexdigest() != sums[fn]:
            problems.append("%s: %s differs from its sha256 in meta.json" % (tag, fn))
        a = cv2.imdecode(np.frombuffer(data, np.uint8), flags) if data else None
        if a is None:
            problems.append("%s: cannot read %s" % (tag, fn))
            continue
        if a.shape != shape or a.dtype != dt:
            problems.append("%s: %s is %s %s, not %s %s" % (tag, fn, a.shape, a.dtype, shape, np.dtype(dt)))
            continue
        imgs[fn] = a
    problems.extend(_label_problems(tag, meta, imgs, show_state))
    return problems


def validate(dataset_dir, scenes_dir=None, replay_dir=None, real_inputs=None) -> list:
    """The problems found in a dataset (an empty list when it is sound), DATAGEN_DESIGN.md §9:
    - files: a missing file, an image of the wrong shape or type, a file that differs from its sha256 in meta.json
      (`files`, written by the server), missing frames;
    - masks against meta.json, both ways (_label_problems): ids, pixels, boxes, the class of every instance, sky;
    - states: a combination that breaks the rules or differs from the config, the chosen storeys' states against
      the combination, every column's and wall's state and open_faces against its storey's state (_state_problems);
    - windows: a page window more than 2 px from croprule's, or missing the frame;
    - the re-render check: verify frames that differ, and a dataset without any verify frame ('Doğrula' was never
      run: nothing shows that the frames can be rendered again).
    A replay dataset (config.json has `replay`) is validated apart, by validate_replay (replay_dir and real_inputs
    are its arguments)."""
    problems = []
    cpath = os.path.join(dataset_dir, "config.json")
    if not os.path.isfile(cpath):
        return ["config.json is missing"]
    cfg = _read_json(cpath)
    if cfg.get("replay"):
        return validate_replay(dataset_dir, scenes_dir, replay_dir, real_inputs)
    try:
        scene = load_scene(dataset_dir, cfg, scenes_dir)
        by_id = _elements_by_id(scene)
    except PostError as e:
        problems.append(str(e))
        by_id = None
    combos = cfg.get("combinations", [])
    list_name = cfg.get("list", "realistic")
    for ci, comb in enumerate(combos):
        try:
            if not check_rules(comb, list_name):
                problems.append("c%03d: combination %s breaks the %s rules" % (ci, "/".join(map(str, comb)), list_name))
        except ValueError as e:
            problems.append("config: %s" % e)
            break
    frames = _frames(dataset_dir)
    per = {}
    for ci, fi, folder in frames:
        per[ci] = per.get(ci, 0) + 1
        tag = "c%03d/f%04d" % (ci, fi)
        miss = [f for f in FRAME_FILES if not os.path.isfile(os.path.join(folder, f))]
        for f in miss:
            problems.append("%s: %s is missing" % (tag, f))
        if "meta.json" in miss:
            continue
        try:
            meta = _read_json(os.path.join(folder, "meta.json"))
        except ValueError as e:
            problems.append("%s: meta.json is not valid JSON (%s)" % (tag, e))
            continue
        if meta.get("combo") != ci or meta.get("frame") != fi:
            problems.append("%s: meta says combo %s frame %s" % (tag, meta.get("combo"), meta.get("frame")))
        if meta.get("seed") != cfg.get("seed") or meta.get("scene") != cfg.get("scene"):
            problems.append("%s: meta seed or scene differs from the config" % tag)
        if ci < len(combos) and meta.get("combination") != combos[ci]:
            problems.append("%s: meta combination %s differs from the config's combination" % (tag, meta.get("combination")))
        if meta.get("mode") not in MODES:
            problems.append("%s: unknown mode %r" % (tag, meta.get("mode")))
        if meta.get("mode") == "target" and not meta.get("target"):
            problems.append("%s: a target frame without a target" % tag)
        ch = cfg.get("chosen")
        if ch and ci < len(combos) and len(ch) == 2 and len(combos[ci]) == ch[1] - ch[0] + 1:
            got = [s.get("state") for s in meta.get("storeys", [])[ch[0]:ch[1] + 1]]
            if got != combos[ci]:
                problems.append("%s: the chosen storeys' states %s differ from the combination" % (tag, got))
        problems.extend(_state_problems(tag, meta))
        problems.extend(_frame_image_problems(tag, folder, meta, miss))
        # the page's windows against croprule's
        cam = meta.get("camera") or {}
        pose = cam.get("pose") or {}
        if by_id is None or cam.get("storey") is None or pose.get("h") is None:
            continue
        for i in meta.get("instances", []):
            w = i.get("window")
            if not w or i.get("kind") != "element":
                continue
            if w[2] <= 0 or w[0] >= FRAME_W or w[3] <= 0 or w[1] >= FRAME_H:
                problems.append("%s: window of id %s misses the frame %s" % (tag, i["id"], w))
            el = by_id.get(i["id"])
            ref = _element_window(el, pose) if el else None
            if ref is None:
                problems.append("%s: window of id %s: croprule gives no window for it" % (tag, i["id"]))
                continue
            d = max(abs(a - b) for a, b in zip(ref, w))
            if d > WINDOW_TOLERANCE:
                problems.append("%s: window of id %s is %d px from croprule's (page %s, croprule %s)"
                                % (tag, i["id"], d, w, ref))
    want = cfg.get("framesPerCombination")
    if want:
        for ci in range(len(combos)):
            if per.get(ci, 0) != want:
                problems.append("c%03d: %d of %d frames present" % (ci, per.get(ci, 0), want))
    ver = compare_verify(dataset_dir)
    problems.extend(ver["failed"])
    if ver["checked"] == 0:
        problems.append("verify: Doğrula çalıştırılmamış (verify/ has no frame: run 'Doğrula' in the page's 'Veri "
                        "üretimi' dialog, then this again; until then nothing shows that the frames re-render the same)")
    return problems


# ------------------------------------------------------------------------------------------------ replay datasets
# TWIN_DESIGN.md §8 and §9. A replay dataset renders the rows of one replay table (frames/c000/f<row:04d>, mode
# 'replay'): a twin (the real states) or a mixed set (a drawn combination per row). Its crops are the real views of
# the floor, cut from the rendered frame with the dataset's pinhole camera, and joined to the real side.


def _same(a, b, tol=1e-9) -> bool:
    """Equal values: numbers within tol, lists and dicts item by item (a bool is not a number here)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= tol
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y, tol) for x, y in zip(a, b))
    return a == b


def _differing(a, b, keys) -> list:
    """The keys of `keys` whose values differ between two dicts (a missing dict counts as empty)."""
    a, b = a or {}, b or {}
    return [k for k in keys if not _same(a.get(k), b.get(k))]


def _flag(x) -> int:
    """A stored flag as 0 or 1: a bool, a number, or the strings of a csv ('1', 'true', 'True')."""
    if isinstance(x, str):
        return int(x.strip().lower() in ("1", "true", "yes"))
    return int(bool(x))


def _safe(name) -> str:
    return re.sub(r"[^A-Za-z0-9_@.-]", "_", str(name))


def _replay_dirs(replay_dir, dataset_dir):
    if replay_dir:
        return [replay_dir]
    out = []
    if dataset_dir:
        out.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(dataset_dir))), "replay"))
    out.append(DEFAULT_REPLAY)
    return out


def load_replay_table(config, replay_dir=None, dataset_dir=None) -> dict:
    """The replay table a dataset was rendered from: config['replay'] = {table, sha256, kind}. Looked for in
    replay_dir, else in the sibling replay/ folder of datasets/ (dataset_dir), else in the project's
    work/out/cmp728/sim3d/replay. Refuses (PostError) a bad name, a missing file, a file whose sha256 is not the
    config's (the table changed after the run) or not its own <name>.json.sha256, a table without that .sha256 file,
    another format, and a kind other than the config's."""
    rp = config.get("replay") if isinstance(config, dict) else None
    if not isinstance(rp, dict):
        raise PostError("config.json has no replay: this is not a replay dataset.")
    name = rp.get("table")
    if not isinstance(name, str) or not REPLAY_NAME.fullmatch(name):
        raise PostError("config.replay.table %r is not a table name (%s)." % (name, REPLAY_NAME.pattern))
    dirs = _replay_dirs(replay_dir, dataset_dir)
    path = next((p for p in (os.path.join(d, name + ".json") for d in dirs) if os.path.isfile(p)), None)
    if path is None:
        raise PostError("The replay table %s.json was not found (looked in %s)." % (name, ", ".join(dirs)))
    with open(path, "rb") as f:
        data = f.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != rp.get("sha256"):
        raise PostError("The replay table %s differs from the dataset's: its sha256 is %s, config.json has %s (the "
                        "table changed after the run)." % (path, digest, rp.get("sha256")))
    side = path + ".sha256"
    if not os.path.isfile(side):
        raise PostError("The replay table %s has no %s beside it (a table is <name>.json plus <name>.json.sha256; "
                        "replay_table.py writes both)." % (path, os.path.basename(side)))
    with open(side, encoding="utf-8") as f:
        stored = (f.read().split() or [""])[0].lower()
    if stored != digest:
        raise PostError("The replay table %s differs from its own .sha256 file (sha256 %s, the file says %s)."
                        % (path, digest, stored))
    try:
        table = json.loads(data.decode("utf-8"))
    except ValueError as e:
        raise PostError("The replay table %s is not valid JSON (%s)." % (path, e))
    if not isinstance(table, dict) or table.get("format") != REPLAY_FORMAT:
        raise PostError("The replay table %s has the format %r, not %r."
                        % (path, table.get("format") if isinstance(table, dict) else None, REPLAY_FORMAT))
    if table.get("kind") not in REPLAY_KINDS or table.get("kind") != rp.get("kind"):
        raise PostError("The replay table %s is of the kind %r; config.json says %r (a dataset is a %s)."
                        % (path, table.get("kind"), rp.get("kind"), " or a ".join(REPLAY_KINDS)))
    if not isinstance(table.get("rows"), list) or not isinstance(table.get("states"), dict):
        raise PostError("The replay table %s has no rows or no states." % path)
    return table


def _real_paths(real_inputs):
    out = dict(REAL_INPUTS)
    for k, v in (real_inputs or {}).items():
        if k not in out:
            raise ValueError("unknown real input %r: use %s" % (k, ", ".join(sorted(REAL_INPUTS))))
        if v:
            out[k] = v
    return out


def load_views(floor_code, path=None) -> list:
    """The views.json rows of one floor ('1d' or '2d'), in the file's order: the fields this module uses (frame, key,
    item, window, t, in_t3, in_pool, test_column, floor). Geometry and flags only: views.json holds no label."""
    data = _read_json(path or REAL_INPUTS["views"])
    rows = data.get("views") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise PostError("%s has no list of views." % (path or REAL_INPUTS["views"]))
    keep = ("floor", "frame", "key", "item", "window", "t", "in_t3", "in_pool", "test_column")
    return [{k: v.get(k) for k in keep} for v in rows if v.get("floor") == floor_code]


def load_course_rows(floor_code, manifest=None, flags=None) -> list:
    """The course's crops of one floor: the rows of crops_manifest.csv whose column_id starts with '<floor code>_'
    (crop_id, variant, tour, column_id, view_item, frame, the noise triple, x0, y0, x1, y1), each with test_column
    and near_sealed of crops_flags.csv ('' when the crop has no flags row)."""
    with open(manifest or REAL_INPUTS["manifest"], encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    with open(flags or REAL_INPUTS["flags"], encoding="utf-8", newline="") as f:
        fl = {r["crop_id"]: r for r in csv.DictReader(f)}
    out = []
    for r in rows:
        if not str(r.get("column_id", "")).startswith(floor_code + "_"):
            continue
        f_ = fl.get(r["crop_id"], {})
        out.append({**r, "test_column": f_.get("test_column", ""), "near_sealed": f_.get("near_sealed", "")})
    return out


def _intrinsics_ok(intr) -> bool:
    """meta.json's or the table's intrinsics hold the four numbers a pinhole camera needs."""
    return isinstance(intr, dict) and all(isinstance(intr.get(k), (int, float)) and not isinstance(intr.get(k), bool)
                                          for k in ("fx", "fy", "cx", "cy"))


def _camera_of(intr):
    """A croprule pinhole camera (no distortion) of meta.json's or the table's intrinsics."""
    return croprule.Camera(fx=intr["fx"], fy=intr["fy"], cx=intr["cx"], cy=intr["cy"],
                           width=intr.get("width", FRAME_W), height=intr.get("height", FRAME_H))


def _targets_by_key(scene, storey):
    """{target_key: element} of one storey (a twin scene has every key once per twin storey)."""
    return {e["target_key"]: e for e in scene.get("elements", [])
            if e.get("target_key") and e.get("storey") == storey}


def _tour_key(c):
    return (str(c.get("tour")), str(c.get("crop_id")))


def _replay_specs(meta, scene, row, views_of_frame, course_rows) -> list:
    """The crops one replay frame owes, without the image (replay_crops_for_frame adds the cut): one record per
    views row (variant 'zero') and per noise row of the course on those views (variant 'noise'), in the views' order,
    then one skipped record per crop key of the table row that has no views row. Each record:
      key, column_id, view_item, variant, tour, noise_dx, noise_dy, noise_dpsi_deg, real_crop_id, course_test,
      test_column, near_sealed, in_t3, in_pool, element_id, pixel, state, open_faces, visible_share, parts_share,
      window, real_window, window_diff_px, file, skipped (None, or why there is no crop).
    pixel: 1 when the target is among meta.json's instances, 0 when it is not (the page writes an instance only when
    it has a pixel in the frame): then visible_share and parts_share are 0 and state and open_faces are None (the
    run fills them, _run_replay). A noise record carries the shares of the zero window, not of its own.
    A zero record of a view the course cut in several tours carries their tours and crop ids joined by ';'.
    skipped, on a zero or noise record (window and window_diff_px are then None, real_window stays): no element with
    the view's target_key on the camera storey; its silhouette behind the camera (or no box); or its window over
    MAX_WINDOW_FRAMES frames of FRAME_W x FRAME_H in area (window_too_large: too large to cut, the reason gives the
    area).
    Raises PostError when meta.json has no complete camera intrinsics (no window can be computed)."""
    cam = meta.get("camera") or {}
    pose = cam.get("pose") or {}
    if not _intrinsics_ok(cam.get("intrinsics")):
        raise PostError("meta.json has no complete camera intrinsics (fx, fy, cx, cy): no crop can be cut from "
                        "the frame.")
    camera = _camera_of(cam["intrinsics"])
    targets = _targets_by_key(scene, cam.get("storey"))
    insts = {i.get("id"): i for i in meta.get("instances", []) if i.get("kind") == "element"}
    rowi = int(row["row"])
    by_item = {}
    for c in course_rows or []:
        by_item.setdefault(c.get("view_item"), []).append(c)
    out = []
    seen = set()
    for v in views_of_frame or []:
        key = v["key"]
        seen.add(key)
        mine = by_item.get(v.get("item"), [])
        zero = sorted((c for c in mine if c.get("variant") == "zero"), key=_tour_key)
        noise = sorted((c for c in mine if c.get("variant") == "noise"), key=_tour_key)
        el = targets.get(key)
        inst = insts.get(el["id"]) if el else None
        floor = v.get("floor")
        base = {"key": key, "column_id": "%s_%s" % (floor, key) if floor else key, "view_item": v.get("item"),
                "course_test": bool(mine), "test_column": bool(_flag(v.get("test_column"))),
                "in_t3": bool(_flag(v.get("in_t3"))), "in_pool": bool(_flag(v.get("in_pool"))),
                "element_id": el["id"] if el else None, "pixel": None if el is None else int(inst is not None),
                "state": inst.get("state") if inst else None, "open_faces": inst.get("open_faces") if inst else None,
                "visible_share": inst.get("visible_share") if inst else (None if el is None else 0.0),
                "parts_share": inst.get("parts_share") if inst else (None if el is None else 0.0)}
        variants = [("zero", None)] + [("noise", c) for c in noise]
        for variant, c in variants:
            if c is None:
                triple = (0.0, 0.0, 0.0)
                real = [int(x) for x in v["window"]] if v.get("window") else None
                ids = [z["crop_id"] for z in zero]
                sealed = [z.get("near_sealed", "") for z in zero]
                rec = {"variant": "zero", "tour": ";".join(str(z.get("tour")) for z in zero),
                       "real_crop_id": ";".join(ids),
                       "near_sealed": "" if not any(s_ != "" for s_ in sealed) else int(any(_flag(s_) for s_ in sealed)),
                       "file": "f%04d_%s.jpg" % (rowi, _safe(key))}
            else:
                triple = (float(c["noise_dx"]), float(c["noise_dy"]), float(c["noise_dpsi_deg"]))
                real = [int(float(c[k])) for k in ("x0", "y0", "x1", "y1")]
                rec = {"variant": "noise", "tour": str(c.get("tour")), "real_crop_id": c["crop_id"],
                       "near_sealed": "" if c.get("near_sealed", "") == "" else _flag(c["near_sealed"]),
                       "file": "f%04d_%s_noise_tour%s.jpg" % (rowi, _safe(key), _safe(c.get("tour")))}
            rec = {**base, **rec, "noise_dx": triple[0], "noise_dy": triple[1], "noise_dpsi_deg": triple[2],
                   "real_window": real, "window": None, "window_diff_px": None, "skipped": None}
            if el is None:
                rec["skipped"] = "no element with this target_key on the camera storey"
            else:
                win = _element_window(el, pose, camera, triple) if pose.get("h") is not None else None
                if win is None:
                    rec["skipped"] = "its silhouette is behind the camera (or the element has no box)"
                elif window_too_large(win, FRAME_W, FRAME_H):       # croprule.cut would fill a canvas of its size
                    rec["skipped"] = ("its window is %.1f frames in area, over the %d-frame limit (MAX_WINDOW_FRAMES)"
                                      % ((win[2] - win[0]) * (win[3] - win[1]) / float(FRAME_W * FRAME_H),
                                         MAX_WINDOW_FRAMES))
                else:
                    rec["window"] = win
                    if real is not None:
                        rec["window_diff_px"] = int(max(abs(a - b) for a, b in zip(win, real)))
            out.append(rec)
    for key in row.get("crop_keys") or []:
        if key not in seen:
            out.append({"key": key, "variant": "zero", "view_item": None, "element_id": None, "window": None,
                        "real_window": None, "window_diff_px": None,
                        "skipped": "the table row's crop key has no views row of this frame"})
    return out


def replay_crops_for_frame(meta, bgr, scene, row, views_of_frame, course_rows) -> list:
    """The crops of one replay frame (TWIN_DESIGN.md §9). meta: its meta.json; bgr: its rgb.jpg (cv2, BGR); scene:
    the twin scene.json; row: its row of the replay table; views_of_frame: the views.json rows of the row's real
    frame; course_rows: the course's crops (load_course_rows; rows of other views are ignored).
    - one zero-variant crop per views row: the element of the camera storey whose target_key is the view's key, its
      window from croprule.silhouette_points / window_of_edges with a pinhole croprule.Camera(fx, fy, cx, cy) of the
      meta's intrinsics (no distortion) at the meta's pose;
    - one noise-variant crop per noise row of the course on that view, at pose + (noise_dx, noise_dy,
      noise_dpsi_deg): x, y and the heading, as real_frames.recut.
    Each record is _replay_specs' plus grey_share and jpeg (576 x 768, quality 90); a record with `skipped` set has
    no crop (no window, no jpeg) and says why: croprule.cut is never asked for it. That holds for a window too
    large to cut too (over MAX_WINDOW_FRAMES frames in area, window_too_large), which _replay_specs skips. Raises
    PostError when meta.json has no complete camera intrinsics."""
    out = []
    for s in _replay_specs(meta, scene, row, views_of_frame, course_rows):
        if s["skipped"] is None:
            img, _scale, grey = croprule.cut(bgr, s["window"])
            s["grey_share"] = float(grey)
            s["jpeg"] = croprule.encode_jpeg(img, 90)
        out.append(s)
    return out


def _half_faces_ok(state, faces) -> bool:
    if state in HALF_STATES:
        return (isinstance(faces, list) and 1 <= len(faces) <= 3 and len(set(faces)) == len(faces)
                and all(f in FACES for f in faces))
    return faces is None or faces == []


def _twin_state_problems(tag, meta, table) -> list:
    """A twin frame against the table's states: every storey's key, and every column and wall the table lists (its
    state; its open faces when the table gives them, else 1 to 3 faces on a half state). An element the table does
    not list is judged by its storey's state, as in a drawn-state dataset. The messages name elements and never a
    state or the open faces: the states of a twin are the user's labels."""
    out = []
    st = table["states"]
    keys = list(st.get("storey_keys") or [])
    got = [s.get("state") for s in meta.get("storeys", [])]
    if got != keys:
        bad = [k for k in range(max(len(got), len(keys))) if k >= len(got) or k >= len(keys) or got[k] != keys[k]]
        out.append("%s: the storey states differ from the table's storey_keys (storeys %s)"
                   % (tag, ", ".join(map(str, bad))))
    by_id = {e.get("id"): e for e in st.get("elements") or []}
    storey_state = {s.get("index"): s.get("state") for s in meta.get("storeys", [])}
    for i in meta.get("instances", []):
        if i.get("kind") != "element" or i.get("role") not in CROP_ROLES:
            continue
        e = by_id.get(i.get("id"))
        state, faces = i.get("state"), i.get("open_faces")
        if e is None:
            if state not in ELEMENT_STATES_OF.get(storey_state.get(i.get("storey")), ()):
                out.append("%s: id %s (%s) is not in the table, and its state does not fit its storey's state "
                           "(storey %s)" % (tag, i.get("id"), i.get("role"), i.get("storey")))
        else:
            if state != e.get("state"):
                out.append("%s: id %s (%s): its state is not the table's" % (tag, i.get("id"), i.get("role")))
            if e.get("open_faces") is not None and sorted(faces or []) != sorted(e["open_faces"]):
                out.append("%s: id %s (%s): its open_faces are not the table's" % (tag, i.get("id"), i.get("role")))
        if not _half_faces_ok(state, faces):
            out.append("%s: id %s (%s): its open_faces do not fit its state (a half state has 1 to 3 distinct "
                       "faces, any other state none)" % (tag, i.get("id"), i.get("role")))
    return out


def _mixed_table_problems(table) -> list:
    """The combinations of a mixed table: each obeys its list's rules (check_rules), and, when the camera storey
    lies above the first storey of the range, the storey under the camera has its slab cast."""
    out = []
    st = table["states"]
    rng = st.get("range") or [1, 1]
    list_name = st.get("list", "realistic")
    below = int(table.get("camera_storey", rng[0])) - 1 - int(rng[0])
    for ci, comb in enumerate(st.get("combinations") or []):
        name = "/".join(map(str, comb)) if isinstance(comb, list) else repr(comb)
        if not isinstance(comb, list) or len(comb) != rng[1] - rng[0] + 1:
            out.append("table: combination %d (%s) does not have one state per storey of the range %s"
                       % (ci, name, rng))
            continue
        try:
            if not check_rules(comb, list_name):
                out.append("table: combination %d (%s) breaks the %s rules" % (ci, name, list_name))
        except ValueError as e:
            out.append("table: %s" % e)
            break
        if below >= 0 and comb[below] not in SLAB_CAST:
            out.append("table: combination %d (%s): the storey under the camera storey has no cast slab to stand on"
                       % (ci, name))
    rc = st.get("row_combo")
    n = len(st.get("combinations") or [])
    if not isinstance(rc, list) or len(rc) != len(table["rows"]):
        out.append("table: row_combo does not have one combination per row")
    elif any(not isinstance(c, int) or isinstance(c, bool) or not 0 <= c < n for c in rc):
        out.append("table: row_combo names a combination the table does not have")
    return out


def _row_combination(table, rowi):
    """(index, combination) of a mixed table's row; (None, None) when the table does not give one."""
    st = table["states"]
    rc, combos = st.get("row_combo"), st.get("combinations") or []
    if not isinstance(rc, list) or rowi >= len(rc) or not isinstance(rc[rowi], int) or not 0 <= rc[rowi] < len(combos):
        return None, None
    return rc[rowi], combos[rc[rowi]]


def _mixed_state_problems(tag, meta, table, rowi) -> list:
    """A mixed frame against its row's combination: meta.replay.combination (the states, or the index), the storeys'
    states (concrete below the range, then the combination), and every column's and wall's state against its
    storey's (_state_problems)."""
    out = []
    ci, comb = _row_combination(table, rowi)
    if comb is not None:
        got = (meta.get("replay") or {}).get("combination")
        if not ((isinstance(got, int) and not isinstance(got, bool) and got == ci) or got == comb):
            out.append("%s: meta.replay.combination %s is not the table's combination of the row (%d: %s)"
                       % (tag, json.dumps(got), ci, "/".join(map(str, comb))))
        lo = int((table["states"].get("range") or [1, 1])[0])
        want = ["concrete"] * lo + list(comb)
        have = [s.get("state") for s in meta.get("storeys", [])]
        if have[:len(want)] != want:
            out.append("%s: the storeys' states %s differ from the row's combination (%s)"
                       % (tag, "/".join(map(str, have)), "/".join(want)))
    out.extend(_state_problems(tag, meta))
    return out


def _dist(values) -> dict:
    """A distribution of window differences (px): n, mean, median, p90, p95, p99, max, the count above the limit and
    a histogram."""
    edges = (("0", 0), ("1-2", 2), ("3-4", 4), ("5-8", 8), ("9-%d" % WINDOW_B_STEP, WINDOW_B_STEP),
             ("%d-%d" % (WINDOW_B_STEP + 1, WINDOW_B_LIMIT), WINDOW_B_LIMIT))
    hist = {name: 0 for name, _ in edges}
    hist[">%d" % WINDOW_B_LIMIT] = 0
    for v in values:
        hist[next((name for name, top in edges if v <= top), ">%d" % WINDOW_B_LIMIT)] += 1
    if not values:
        return {"n": 0, "over_limit": 0, "histogram": hist}
    a = np.asarray(values, float)
    return {"n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)),
            "p90": float(np.percentile(a, 90)), "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99)), "max": int(a.max()),
            "over_limit": int((a > WINDOW_B_LIMIT).sum()), "histogram": hist}


def _load_real(table, real_inputs):
    """(views of the floor, course rows of the floor, problems): the real side of a table's floor."""
    paths = _real_paths(real_inputs)
    problems = []
    views = course = None
    try:
        views = load_views(table.get("floor_code"), paths["views"])
    except (OSError, ValueError, PostError) as e:
        problems.append("views: cannot read %s (%s): no crop can be joined to a real view" % (paths["views"], e))
    try:
        course = load_course_rows(table.get("floor_code"), paths["manifest"], paths["flags"])
    except (OSError, ValueError, KeyError) as e:
        problems.append("course crops: cannot read %s or %s (%s)" % (paths["manifest"], paths["flags"], e))
    return views, course, problems


def _replay_frame_problems(tag, fi, meta, cfg, table) -> list:
    """One replay frame's meta.json against the config and its row of the table: identity, pose, camera, exposure,
    sun, seeds and clutter density."""
    out = []
    rp = cfg["replay"]
    row = table["rows"][fi]
    if meta.get("combo") != 0 or meta.get("frame") != fi:
        out.append("%s: meta says combo %s frame %s" % (tag, meta.get("combo"), meta.get("frame")))
    if meta.get("seed") != cfg.get("seed") or meta.get("scene") != cfg.get("scene"):
        out.append("%s: meta seed or scene differs from the config" % tag)
    if meta.get("mode") != REPLAY_MODE:
        out.append("%s: mode %r, not %r (a frame of a replay dataset is a replay frame)"
                   % (tag, meta.get("mode"), REPLAY_MODE))
    mr = meta.get("replay")
    if not isinstance(mr, dict):
        out.append("%s: meta.json has no replay record" % tag)
        mr = {}
    else:
        if mr.get("table") != rp.get("table") or mr.get("table_sha256") != rp.get("sha256") \
                or mr.get("kind") != rp.get("kind"):
            out.append("%s: meta.replay names another table, sha256 or kind than config.json" % tag)
        if mr.get("row") != fi or mr.get("frame") != row.get("frame"):
            out.append("%s: meta.replay says row %s, frame %s; the table's row %d is %s"
                       % (tag, mr.get("row"), mr.get("frame"), fi, row.get("frame")))
        if "t_s" in row and not _same(mr.get("t_s"), row["t_s"]):
            out.append("%s: meta.replay.t_s %s is not the table's %s" % (tag, mr.get("t_s"), row["t_s"]))
        if mr.get("floor") not in (table.get("floor"), table.get("floor_code")):
            out.append("%s: meta.replay.floor %r is not the table's floor %s" % (tag, mr.get("floor"), table.get("floor")))
        if "flags" in row and "flags" in mr and not _same(mr["flags"], row["flags"]):
            out.append("%s: meta.replay.flags differ from the table's row" % tag)
    cam = meta.get("camera") or {}
    pose = cam.get("pose") or {}
    bad = [k for k in POSE_KEYS if k in row and not _same(pose.get(k), row[k])]
    if bad:
        out.append("%s: the camera pose differs from the table's row in %s" % (tag, ", ".join(bad)))
    if "camera_storey" in table and cam.get("storey") != table["camera_storey"]:
        out.append("%s: the camera storey %s is not the table's %s" % (tag, cam.get("storey"), table["camera_storey"]))
    bad = _differing(cam.get("intrinsics"), table.get("camera"), INTRINSIC_KEYS)
    if bad:
        out.append("%s: the camera intrinsics differ from the table's camera in %s" % (tag, ", ".join(bad)))
    if "exposure" in row and not _same(cam.get("exposure"), row["exposure"]):
        out.append("%s: the exposure %s is not the table row's %s" % (tag, cam.get("exposure"), row["exposure"]))
    draw = table.get("draw") or {}
    sd = meta.get("scene_draw") or {}
    sun = draw.get("sun") or {}
    if draw.get("seeds") is not None and not _same(sd.get("seeds"), draw["seeds"]):
        out.append("%s: scene_draw.seeds differ from the table's draw" % tag)
    if sun and (not _same(sd.get("sun_elevation"), sun.get("elevation"))
                or not _same(sd.get("sun_azimuth"), sun.get("azimuth"))):
        out.append("%s: the sun (elevation %s, azimuth %s) is not the table's (%s, %s)"
                   % (tag, sd.get("sun_elevation"), sd.get("sun_azimuth"), sun.get("elevation"), sun.get("azimuth")))
    if "clutter_density" in draw and not _same(sd.get("clutter_density"), draw["clutter_density"]):
        out.append("%s: scene_draw.clutter_density %s is not the table's %s"
                   % (tag, sd.get("clutter_density"), draw["clutter_density"]))
    return out


def replay_report(dataset_dir, scenes_dir=None, replay_dir=None, real_inputs=None) -> dict:
    """Everything validation finds in a replay dataset: {problems, rows, views, noise, window_b}.
    problems: see validate_replay. rows: {table, rendered}. views: {total, with_crop, reasons: {reason: count}} of
    the floor's views.json rows. noise: {total, with_crop} of the course's noise crops on the floor. window_b:
    {limit_px, zero, noise}, each a distribution (_dist) of the difference between a replay crop's window and the
    real one: reported, and a problem only above 32 px (one 3:4 size step, 16 px, is expected: the real window uses
    the lens distortion). uncut: {row: why} of the rendered frames no crop can be cut from (no rgb.jpg that can be
    read, or a meta.json without complete camera intrinsics); each is a problem and its views are counted."""
    rep = {"problems": [], "rows": {"table": 0, "rendered": 0}, "views": {"total": 0, "with_crop": 0, "reasons": {}},
           "noise": {"total": 0, "with_crop": 0},
           "window_b": {"limit_px": WINDOW_B_LIMIT, "zero": _dist([]), "noise": _dist([])}, "uncut": {}}
    problems = rep["problems"]
    uncut = rep["uncut"]
    cpath = os.path.join(dataset_dir, "config.json")
    if not os.path.isfile(cpath):
        problems.append("config.json is missing")
        return rep
    cfg = _read_json(cpath)
    if not cfg.get("replay"):
        problems.append("config.json has no replay: this is a drawn-state dataset, not a replay dataset (validate() "
                        "checks it)")
        return rep
    try:
        table = load_replay_table(cfg, replay_dir, dataset_dir)
    except PostError as e:
        problems.append(str(e))
        return rep
    kind = table["kind"]
    trows = table["rows"]
    rep["rows"]["table"] = len(trows)
    if cfg.get("scene") != table.get("scene"):
        problems.append("config: the scene %s is not the table's scene %s" % (cfg.get("scene"), table.get("scene")))
    if cfg.get("framesPerCombination") != len(trows):
        problems.append("config: framesPerCombination %s is not the table's %d rows"
                        % (cfg.get("framesPerCombination"), len(trows)))
    cam_t = table.get("camera") or {}
    if (cam_t.get("width"), cam_t.get("height")) != (FRAME_W, FRAME_H):
        problems.append("table: the camera is %s x %s, not %d x %d" % (cam_t.get("width"), cam_t.get("height"),
                                                                     FRAME_W, FRAME_H))
    for k, r in enumerate(trows):
        if r.get("row") != k:
            problems.append("table: row %d carries the index %s" % (k, r.get("row")))
    if kind == "mixed":
        problems.extend(_mixed_table_problems(table))
    try:
        scene = load_scene(dataset_dir, cfg, scenes_dir)
        by_id = _elements_by_id(scene)
    except PostError as e:
        problems.append(str(e))
        scene = by_id = None
    views, course, real_problems = _load_real(table, real_inputs)
    problems.extend(real_problems)
    views_by_frame = {}
    for v in views or []:
        views_by_frame.setdefault(v["frame"], []).append(v)
    camera = None
    if all(isinstance(cam_t.get(k), (int, float)) for k in INTRINSIC_KEYS):
        camera = _camera_of(cam_t)
    specs_by_row = {}
    done = set()
    for ci, fi, folder in _frames(dataset_dir):
        tag = "c%03d/f%04d" % (ci, fi)
        if ci != 0 or fi >= len(trows):
            problems.append("%s: the table has no such row (a replay dataset holds c000/f<row>, rows 0 to %d)"
                            % (tag, len(trows) - 1))
            continue
        miss = [f for f in FRAME_FILES if not os.path.isfile(os.path.join(folder, f))]
        for f in miss:
            problems.append("%s: %s is missing" % (tag, f))
        if "meta.json" in miss:
            continue
        try:
            meta = _read_json(os.path.join(folder, "meta.json"))
        except ValueError as e:
            problems.append("%s: meta.json is not valid JSON (%s)" % (tag, e))
            continue
        done.add(fi)
        problems.extend(_replay_frame_problems(tag, fi, meta, cfg, table))
        if kind == "twin":
            if (meta.get("replay") or {}).get("combination") is not None:
                problems.append("%s: a twin frame carries a combination in meta.replay" % tag)
            problems.extend(_twin_state_problems(tag, meta, table))
        else:
            problems.extend(_mixed_state_problems(tag, meta, table, fi))
        image_problems = _frame_image_problems(tag, folder, meta, miss, show_state=kind != "twin")
        problems.extend(image_problems)
        cam = meta.get("camera") or {}
        pose = cam.get("pose") or {}
        # a frame no crop can be cut from: a problem here, and run() skips its crops
        if not _intrinsics_ok(cam.get("intrinsics")):
            uncut[fi] = "meta.json has no complete camera intrinsics"
        elif "rgb.jpg" in miss or any(q.startswith(("%s: cannot read rgb.jpg" % tag, "%s: rgb.jpg is " % tag))
                                      for q in image_problems):
            uncut[fi] = "rgb.jpg is missing or cannot be read as a %d x %d image" % (FRAME_W, FRAME_H)
        if fi in uncut:
            problems.append("%s: no crop is cut from this frame: %s" % (tag, uncut[fi]))
        # window check A: the page's windows against croprule's, with the dataset camera
        if by_id is not None and camera is not None and pose.get("h") is not None:
            for i in meta.get("instances", []):
                w = i.get("window")
                if not w or i.get("kind") != "element":
                    continue
                if w[2] <= 0 or w[0] >= FRAME_W or w[3] <= 0 or w[1] >= FRAME_H:
                    problems.append("%s: window of id %s misses the frame %s" % (tag, i["id"], w))
                el = by_id.get(i["id"])
                ref = _element_window(el, pose, camera) if el else None
                if ref is None:
                    problems.append("%s: window of id %s: croprule gives no window for it" % (tag, i["id"]))
                    continue
                d = max(abs(a - b) for a, b in zip(ref, w))
                if d > WINDOW_TOLERANCE:
                    problems.append("%s: window of id %s is %d px from croprule's (page %s, croprule %s)"
                                    % (tag, i["id"], d, w, ref))
        if scene is not None and views is not None and fi not in uncut:
            specs_by_row[fi] = _replay_specs(meta, scene, trows[fi], views_by_frame.get(trows[fi].get("frame"), []),
                                             course or [])
    rep["rows"]["rendered"] = len(done)
    # coverage of the table: every row has one frame
    for k, r in enumerate(trows):
        if k not in done:
            problems.append("row %d (%s): no frame (frames/c000/f%04d has no meta.json)" % (k, r.get("frame"), k))
    # coverage of the views: every views row of the floor has one crop, or a counted reason
    if views is not None:
        reasons = rep["views"]["reasons"]
        row_of = {r.get("frame"): k for k, r in enumerate(trows)}
        excluded = {e.get("frame"): e.get("reason") for e in table.get("excluded") or []}
        rep["views"]["total"] = len(views)
        rep["noise"]["total"] = sum(c.get("variant") == "noise" for c in course or [])

        def count(reason):
            reasons[reason] = reasons.get(reason, 0) + 1
        for frame, vs in views_by_frame.items():
            if frame in row_of:
                k = row_of[frame]
                keys, want = sorted(v["key"] for v in vs), sorted(trows[k].get("crop_keys") or [])
                if keys != want:
                    problems.append("row %d (%s): the table's crop_keys differ from the keys of the frame's views "
                                    "(table %d, views %d): the table was made from another views.json"
                                    % (k, frame, len(want), len(keys)))
                if k not in done:
                    for _ in vs:
                        count("its frame is not rendered")
                elif k in uncut:
                    for _ in vs:
                        count("its frame gives no crop: %s" % uncut[k])
            elif frame in excluded:
                for _ in vs:
                    count("its frame is excluded from the table (%s)" % excluded[frame])
            else:
                for _ in vs:
                    count("its frame is neither in the table's rows nor in its excluded list")
                problems.append("views: the frame %s (%d views) is neither in the table's rows nor in its excluded "
                                "list" % (frame, len(vs)))
        diffs = {"zero": [], "noise": []}
        for k in sorted(specs_by_row):
            for s in specs_by_row[k]:
                what = "row %d (%s), key %s, %s variant" % (k, trows[k].get("frame"), s["key"], s["variant"])
                if s["skipped"] is not None:
                    if s.get("view_item") is not None and s["variant"] == "zero":
                        count(s["skipped"])
                    problems.append("%s: no crop: %s" % (what, s["skipped"]))
                    continue
                if s["variant"] == "zero":
                    rep["views"]["with_crop"] += 1
                else:
                    rep["noise"]["with_crop"] += 1
                d = s["window_diff_px"]
                if d is None:
                    problems.append("%s: the real side gives no window to compare with" % what)
                    continue
                diffs[s["variant"]].append(d)
                if d > WINDOW_B_LIMIT:                  # window check B
                    problems.append("%s: its window %s is %d px from the real window %s (more than %d px)"
                                    % (what, s["window"], d, s["real_window"], WINDOW_B_LIMIT))
        rep["views"]["reasons"] = dict(sorted(reasons.items()))
        rep["window_b"]["zero"], rep["window_b"]["noise"] = _dist(diffs["zero"]), _dist(diffs["noise"])
    ver = compare_verify(dataset_dir)
    problems.extend(ver["failed"])
    if ver["checked"] == 0:
        problems.append("verify: Doğrula çalıştırılmamış (verify/ has no frame: run 'Doğrula' in the page's 'Veri "
                        "üretimi' dialog, then this again; until then nothing shows that the frames re-render the same)")
    return rep


def validate_replay(dataset_dir, scenes_dir=None, replay_dir=None, real_inputs=None) -> list:
    """The problems found in a replay dataset (an empty list when it is sound), TWIN_DESIGN.md §9:
    - the table: found, its sha256 equal to the config's, its kind; a mixed table's combinations against the rules;
    - coverage: every row of the table has one frame and no frame is outside the table; every views row of the floor
      has one crop or a counted reason (replay_report lists the counts); a view that cannot get a crop although its
      frame is rendered is a problem;
    - every frame against its row: row, frame name, pose, camera, exposure, sun, seeds, clutter density;
    - twin: the storeys' and the elements' states equal the table's (no state is printed);
    - mixed: the storeys' states equal the row's combination, the combination obeys the rules (check_rules), and
      every column's and wall's state fits its storey's;
    - files and masks, as in validate();
    - window check A: a page window more than 2 px from croprule's with the dataset camera;
    - window check B: a crop window more than 32 px from the real one (below that it is only reported, as a
      distribution in replay_report and stats.json; up to one 3:4 size step, 16 px, is expected);
    - Doğrula: verify frames that differ, and a dataset without any verify frame.
    real_inputs: {views, manifest, flags} paths (default: the project's views.json and the course's crop files)."""
    return replay_report(dataset_dir, scenes_dir, replay_dir, real_inputs)["problems"]


# ---- pairing


def _load_pair_side(dataset_dir, want, replay_dir):
    """(config, table or None, {row: meta}, problems) of one side of a pair."""
    problems = []
    cpath = os.path.join(dataset_dir, "config.json")
    if not os.path.isfile(cpath):
        return None, None, {}, ["%s: config.json is missing in %s" % (want, dataset_dir)]
    cfg = _read_json(cpath)
    kind = (cfg.get("replay") or {}).get("kind") if isinstance(cfg.get("replay"), dict) else None
    if kind != want:
        problems.append("%s: the dataset %s is of the kind %r, not a %s set" % (want, dataset_dir, kind, want))
    table = None
    if isinstance(cfg.get("replay"), dict):
        try:
            table = load_replay_table(cfg, replay_dir, dataset_dir)
        except PostError as e:
            problems.append("%s: %s" % (want, e))
    metas = {}
    for ci, fi, folder in _frames(dataset_dir):
        mp = os.path.join(folder, "meta.json")
        if ci != 0 or not os.path.isfile(mp):
            continue
        try:
            metas[fi] = _read_json(mp)
        except ValueError as e:
            problems.append("%s: c%03d/f%04d: meta.json is not valid JSON (%s)" % (want, ci, fi, e))
    return cfg, table, metas, problems


PAIR_STATE_KEYS = ("requested", "mixed", "elementStates", "element_states", "states")   # scene_draw: the states
PAIR_CLUTTER_KEYS = ("clutter_kind", "subkind", "group", "storey", "plan", "obb")
PAIR_ROW_KEYS = ("frame", "t_s", "x", "y", "z", "h", "yaw_deg", "pitch_deg", "roll_deg", "exposure", "flags",
                 "crop_keys")
PAIR_TABLE_KEYS = ("floor", "floor_code", "tour", "scene", "shift", "seed", "camera", "camera_storey", "floor_top",
                   "draw", "keep_out")


def code_digest(hashes):
    """A short digest of a config's codeHashes ({file: sha256}): the first 16 hex digits of the sha256 of its JSON
    with sorted keys; None when the config has none."""
    if not isinstance(hashes, dict) or not hashes:
        return None
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _changed_files(a, b) -> list:
    """The files whose hash differs between two codeHashes dicts (a file only one has counts)."""
    a, b = (a if isinstance(a, dict) else {}), (b if isinstance(b, dict) else {})
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def _resume_problems(who, dataset_dir, hashes) -> list:
    """The resumes.jsonl of one dataset (server.py appends a line {time, codeHashes} when a run is resumed under
    code other than config.json's): a problem when an entry records a code change, that is `codeChanged` true, or,
    on a line without that key, codeHashes other than the config's. A line that is not a JSON object is a problem
    too. No file, or only resumes under the same code: no problem."""
    path = os.path.join(dataset_dir, "resumes.jsonl")
    if not os.path.isfile(path):
        return []
    out, n, changed, files = [], 0, 0, set()
    with open(path, encoding="utf-8") as f:
        for k, line in enumerate(f, 1):
            if not line.strip():
                continue
            n += 1
            try:
                e = json.loads(line)
            except ValueError:
                e = None
            if not isinstance(e, dict):
                out.append("%s: resumes.jsonl line %d is not a JSON object: it cannot be told whether the code "
                           "changed" % (who, k))
                continue
            there = isinstance(e.get("codeHashes"), dict)
            if _flag(e["codeChanged"]) if "codeChanged" in e else (there and e["codeHashes"] != hashes):
                changed += 1
                if there:
                    files.update(_changed_files(hashes, e["codeHashes"]))
    if changed:
        out.append("%s: resumes.jsonl records a code change in %d of %d resumes%s: the set was not rendered by one "
                   "version of the code" % (who, changed, n, " (%s)" % ", ".join(sorted(files)) if files else ""))
    return out


def pair_report(twin_dir, mixed_dir, replay_dir=None) -> dict:
    """The pairing of a floor's twin and its mixed set, TWIN_DESIGN.md §9: {problems, rows, clutter, code}.
    code: {twin, mixed}, the digest (code_digest) of each set's config.codeHashes, None when it has none. The two
    sets must be rendered by the same code: codeHashes that differ are a problem that names the files, and so is a
    resumes.jsonl in either set that records a code change (_resume_problems). When neither config has codeHashes
    there is nothing to compare, and that is not a problem (the CLI prints `none`).
    problems: what differs besides the states (empty when they pair). Per row, from the two meta.json: the real
    frame and its time, the pose, the camera (intrinsics, storey), the exposure, the draw (seeds, sun, clutter
    density and every other scene_draw field but the states) and the clutter: every clutter item the two frames
    both show must have the same kind, subkind, group, storey, plan centre and box (`obb`) under the same id. A row
    that only one of the two has is a problem. The two tables are compared too: scene, floor, camera, draw, keep-out
    points and every row's frame, pose and exposure.
    rows: the rows both sets have.
    clutter: counts over those rows, for what the problems cannot show:
    - compared: clutter items both frames of a row show;
    - without_obb: those of them whose meta.json carries no `obb` on either side. Their size and rotation are NOT
      compared, only kind, subkind, group, storey and plan centre: an item resized or turned about its centre would
      pass. (The page's meta.json writes `plan` and no `obb` on an instance; the layout is then tied only through the
      equal clutter seed and density in scene_draw, which are compared.) A box only one side carries is a problem;
    - only_twin, only_mixed: clutter items only one frame of a row shows. Not a problem by itself (the states change
      what is in view), but a layout that depended on the states would show here first, so the numbers are given."""
    out = {"problems": [], "rows": 0, "clutter": {"compared": 0, "without_obb": 0, "only_twin": 0, "only_mixed": 0},
           "code": {"twin": None, "mixed": None}}
    counts = out["clutter"]
    cfg_t, tab_t, metas_t, problems = _load_pair_side(twin_dir, "twin", replay_dir)
    cfg_m, tab_m, metas_m, more = _load_pair_side(mixed_dir, "mixed", replay_dir)
    problems.extend(more)
    out["problems"] = problems
    if cfg_t is None or cfg_m is None:
        return out
    ht, hm = cfg_t.get("codeHashes"), cfg_m.get("codeHashes")
    out["code"] = {"twin": code_digest(ht), "mixed": code_digest(hm)}
    if out["code"]["twin"] != out["code"]["mixed"]:
        lacking = [w for w in ("twin", "mixed") if out["code"][w] is None]
        if lacking:
            problems.append("configs: the %s set's config.json has no codeHashes, the other set's has: the code of "
                            "the two runs cannot be compared" % lacking[0])
        else:
            problems.append("configs: codeHashes differ between the twin and the mixed set (%s): the two sets were "
                            "not rendered by the same code" % ", ".join(_changed_files(ht, hm)))
    problems.extend(_resume_problems("twin", twin_dir, ht))
    problems.extend(_resume_problems("mixed", mixed_dir, hm))
    if cfg_t.get("scene") != cfg_m.get("scene") or cfg_t.get("seed") != cfg_m.get("seed"):
        problems.append("configs: the scene or the seed differs (twin %s, %s; mixed %s, %s)"
                        % (cfg_t.get("scene"), cfg_t.get("seed"), cfg_m.get("scene"), cfg_m.get("seed")))
    if tab_t is not None and tab_m is not None:
        bad = _differing(tab_t, tab_m, PAIR_TABLE_KEYS)
        if bad:
            problems.append("tables: %s differ between the twin's and the mixed set's table" % ", ".join(bad))
        if len(tab_t["rows"]) != len(tab_m["rows"]):
            problems.append("tables: the twin's table has %d rows, the mixed set's %d"
                            % (len(tab_t["rows"]), len(tab_m["rows"])))
        for k, (a, b) in enumerate(zip(tab_t["rows"], tab_m["rows"])):
            bad = _differing(a, b, PAIR_ROW_KEYS)
            if bad:
                problems.append("tables: row %d differs in %s" % (k, ", ".join(bad)))
    for k in sorted(set(metas_t) | set(metas_m)):
        if k not in metas_m:
            problems.append("row %d: only in the twin (the mixed set has no frame c000/f%04d)" % (k, k))
            continue
        if k not in metas_t:
            problems.append("row %d: only in the mixed set (the twin has no frame c000/f%04d)" % (k, k))
            continue
        a, b = metas_t[k], metas_m[k]
        out["rows"] += 1
        tag = "row %d" % k
        ra, rb = a.get("replay") or {}, b.get("replay") or {}
        bad = _differing(ra, rb, ("row", "frame", "t_s", "floor", "flags"))
        if bad:
            problems.append("%s: meta.replay differs in %s" % (tag, ", ".join(bad)))
        if a.get("scene") != b.get("scene"):
            problems.append("%s: the scene differs (%s, %s)" % (tag, a.get("scene"), b.get("scene")))
        ca, cb = a.get("camera") or {}, b.get("camera") or {}
        bad = _differing(ca.get("pose"), cb.get("pose"), POSE_KEYS)
        if bad:
            problems.append("%s: the camera pose differs in %s" % (tag, ", ".join(bad)))
        bad = _differing(ca.get("intrinsics"), cb.get("intrinsics"), INTRINSIC_KEYS)
        if bad:
            problems.append("%s: the camera intrinsics differ in %s" % (tag, ", ".join(bad)))
        if ca.get("storey") != cb.get("storey"):
            problems.append("%s: the camera storey differs (%s, %s)" % (tag, ca.get("storey"), cb.get("storey")))
        if not _same(ca.get("exposure"), cb.get("exposure")):
            problems.append("%s: the exposure differs (twin %s, mixed %s)" % (tag, ca.get("exposure"), cb.get("exposure")))
        sa, sb = a.get("scene_draw") or {}, b.get("scene_draw") or {}
        bad = _differing(sa, sb, sorted((set(sa) | set(sb)) - set(PAIR_STATE_KEYS)))
        if bad:
            problems.append("%s: scene_draw differs in %s" % (tag, ", ".join(bad)))
        ia = {i.get("id"): i for i in a.get("instances", [])}
        ib = {i.get("id"): i for i in b.get("instances", [])}
        counts["only_twin"] += sum(i.get("kind") == "clutter" for id_, i in ia.items() if id_ not in ib)
        counts["only_mixed"] += sum(i.get("kind") == "clutter" for id_, i in ib.items() if id_ not in ia)
        for id_ in sorted(set(ia) & set(ib), key=str):
            x, y = ia[id_], ib[id_]
            if x.get("kind") != "clutter" and y.get("kind") != "clutter":
                continue
            if x.get("kind") != y.get("kind"):
                problems.append("%s: id %s is a clutter item in one set and %r in the other"
                                % (tag, id_, y.get("kind") if x.get("kind") == "clutter" else x.get("kind")))
                continue
            counts["compared"] += 1
            counts["without_obb"] += int(x.get("obb") is None and y.get("obb") is None)
            bad = _differing(x, y, PAIR_CLUTTER_KEYS)
            if bad:
                problems.append("%s: clutter item %s differs in %s" % (tag, id_, ", ".join(bad)))
    return out


def pair_check(twin_dir, mixed_dir, replay_dir=None) -> list:
    """What differs between a floor's twin and its mixed set besides the states (an empty list when they pair):
    pair_report's problems. The limits of the clutter check (boxes when meta.json has no `obb`, items only one frame
    shows) are counted in pair_report and printed by the CLI."""
    return pair_report(twin_dir, mixed_dir, replay_dir)["problems"]


# ---- captions and the run


REPLAY_MODE_TR = {"twin": "gerçek yürüyüşün ikiz karesi, elemanlar gerçek durumlarında",
                  "mixed": "gerçek yürüyüş konumundan çekilmiş karma durumlu kare"}
REPLAY_MODE_EN = {"twin": "twin frame of the real walk, elements in their real states",
                  "mixed": "mixed-state frame from a real-walk pose"}
REPLAY_PHRASES = {
    "tr": ("%(Mode)s. Kamera %(where)s katında; kat aşaması: %(stage)s. Görünen elemanlar: %(elements)s. Sahada: "
           "%(clutter)s. Binanın durumu: %(progress)s.",
           "%(where)s (%(mode)s): %(stage)s. Kadrajda %(elements)s. Saha: %(clutter)s. Katlar: %(progress)s.",
           "Kamera %(where)s katında; bu, %(mode)s. Bu katın aşaması %(stage)s. Elemanlar: %(elements)s. "
           "%(clutter)s. Yapının ilerleyişi: %(progress)s."),
    "en": ("%(Mode)s. The camera storey is %(where)s, at the stage %(stage)s. In view: %(elements)s. On site: "
           "%(clutter)s. Building progress: %(progress)s.",
           "%(where)s (%(mode)s): %(stage)s. The frame shows %(elements)s. Site: %(clutter)s. Storeys: %(progress)s.",
           "The camera stands on %(where)s; this is a %(mode)s. This storey is at the stage %(stage)s. Elements: "
           "%(elements)s. %(clutter)s. How the building stands: %(progress)s.")}


def replay_captions(meta, kind) -> dict:
    """captions() for a replay frame: the same facts from the meta (the camera storey's stage, the element states in
    view, the clutter, each storey's stage), in three phrasings that say what the frame is: a frame of the real walk
    ('gerçek yürüyüş'), the twin with the elements in their real states, the mixed set with drawn states. record
    also carries the replay record {set, row, frame, t_s}."""
    rec = _record(meta)
    rp = meta.get("replay") or {}
    rec["replay"] = {"set": kind, "row": rp.get("row"), "frame": rp.get("frame"), "t_s": rp.get("t_s")}
    out = {"record": rec}
    for lang, names in (("tr", REPLAY_MODE_TR), ("en", REPLAY_MODE_EN)):
        p = _parts(rec, lang)
        p["mode"] = names.get(kind, str(kind))
        p["Mode"] = p["mode"][:1].upper() + p["mode"][1:]
        out[lang] = [t % p for t in REPLAY_PHRASES[lang]]
    return out


ROW_FLAG_COLUMNS = ("rolled", "outside_slab", "over_hole", "near_element")       # the table row's flags
STAIR_ROLE = "stair"                                                              # bim_scene.py ROLE_NAMES
REPLAY_MANIFEST_COLUMNS = ["set", "floor", "floor_code", "row", "frame", "t", "key", "column_id", "view_item",
                           "element_id", "variant", "tour", "noise_dx", "noise_dy", "noise_dpsi_deg", "real_crop_id",
                           "window", "real_window", "window_diff_px", "visible_share", "parts_share", "share_of",
                           "pixel", "grey_share", "state", "state_source", "open_faces", "course_test",
                           "test_column", "near_sealed", "in_t3", "in_pool", "near_course_test", "rolled",
                           "outside_slab", "over_hole", "near_element", "in_stair_box", "combination", "path", "crop"]
# share_of: 'zero' on a noise row (its visible_share and parts_share are the zero window's, copied), '' on a zero row.
# pixel: 1 when the target has a pixel in the frame (it is an instance of meta.json), else 0.
# state_source: a twin's is the table's source of the state; a mixed set's 'draw'; 'unknown' when the target has no
# pixel and no state could be found for it (the state is then blank).
# rolled .. near_element: the table row's flags (blank when the row does not carry the flag); in_stair_box: 1 when
# the row's camera lies inside the plan box and the heights of a stair element of the scene.


def _blank(x):
    return "" if x is None else x


def stair_boxes(scene) -> list:
    """[(obb, z0, z1)] of the scene's stair elements (role 'stair') that carry a plan box and both heights."""
    out = []
    for e in scene.get("elements", []):
        o = e.get("obb")
        if e.get("role") == STAIR_ROLE and o and e.get("z0") is not None and e.get("z1") is not None:
            out.append((o, float(e["z0"]), float(e["z1"])))
    return out


def in_stair_box(boxes, x, y, z, tol=1e-9):
    """1 when the point (x, y) lies inside the plan box of one of stair_boxes' elements and z0 <= z <= z1 (the edges
    count), else 0; '' when x, y or z is missing. A flight is sloped: the box cannot tell whether the camera is above,
    under or inside it."""
    if any(v is None or isinstance(v, bool) or not isinstance(v, (int, float)) for v in (x, y, z)):
        return ""
    for o, z0, z1 in boxes:
        dx, dy = x - o["cx"], y - o["cy"]
        if (z0 - tol <= z <= z1 + tol and abs(dx * o["ux"] + dy * o["uy"]) <= o["a"] + tol
                and abs(-dx * o["uy"] + dy * o["ux"]) <= o["b"] + tol):
            return 1
    return 0


def _states_seen(metas, table, kind) -> dict:
    """{(combination index, element id): {(state, open faces)}} over the rendered frames' column and wall
    instances; the index is None for a twin (its states do not depend on the row) and for a mixed row without a
    combination."""
    seen = {}
    for fi, (_folder, meta) in metas.items():
        ci = _row_combination(table, fi)[0] if kind == "mixed" else None
        for i in meta.get("instances", []):
            if i.get("kind") == "element" and i.get("role") in CROP_ROLES and i.get("state"):
                seen.setdefault((ci, i.get("id")), set()).add((i["state"], tuple(i.get("open_faces") or ())))
    return seen


def _state_elsewhere(seen, ci, element_id):
    """(state, open faces) of an element in the other frames of its combination; None when no frame shows it or the
    frames disagree."""
    got = seen.get((ci, element_id)) or ()
    if len(got) != 1:
        return None
    state, faces = next(iter(got))
    return state, list(faces)


def _run_replay(dataset_dir, cfg, scenes_dir=None, replay_dir=None, real_inputs=None) -> dict:
    """run() for a replay dataset. Writes post/ (through post.new/): crops/c000/f<row>_<key>.jpg (zero variant) and
    f<row>_<key>_noise_tour<k>.jpg, manifest.csv (one row per crop, REPLAY_MANIFEST_COLUMNS: the join to the real
    side), captions.jsonl (one line per frame), stats.json and validation.md. No splits.json: the registered study
    chooses its split from the real side's flags. A twin's stats hold no count per state. A frame no crop can be
    cut from (replay_report's `uncut`: no readable rgb.jpg, no camera intrinsics) keeps its caption line, gets no
    crop and is a problem in validation.md; the run goes on.
    A crop whose target has no pixel in the frame (pixel 0) is still cut; its shares are 0 and its state is filled:
    a twin's from the table (a half state's faces, when the table gives none, from the frames that show the
    element), a mixed set's from another frame of the same combination (row_combo) that shows the element; when
    there is none, or those frames disagree, the state stays blank with state_source 'unknown'. These crops, the
    rows inside a stair's box and the row flags are counted in validation.md and stats.json, not as problems."""
    import bisect
    import cv2
    post, new, prev = (os.path.join(dataset_dir, n) for n in ("post", "post.new", "post.prev"))
    table = load_replay_table(cfg, replay_dir, dataset_dir)
    kind = table["kind"]
    trows = table["rows"]
    scene = load_scene(dataset_dir, cfg, scenes_dir)
    paths = _real_paths(real_inputs)
    try:
        views = load_views(table.get("floor_code"), paths["views"])
        course = load_course_rows(table.get("floor_code"), paths["manifest"], paths["flags"])
    except (OSError, ValueError, KeyError) as e:
        raise PostError("The real side cannot be read (%s). Nothing was written." % e)
    views_by_frame = {}
    for v in views:
        views_by_frame.setdefault(v["frame"], []).append(v)
    # the times of the course-test frames, for "within 1.0 s of a course-test frame"
    course_items = {c.get("view_item") for c in course}
    course_t = sorted(float(v["t"]) for v in views if v.get("item") in course_items and v.get("t") is not None)

    def near_course(t):
        if t is None or not course_t:
            return 0
        j = bisect.bisect_left(course_t, float(t))
        return int(any(abs(course_t[q] - float(t)) <= NEAR_COURSE_S + 1e-9 for q in (j - 1, j) if 0 <= q < len(course_t)))
    metas = {}
    n_cand = 0
    for ci, fi, folder in _frames(dataset_dir):
        mp = os.path.join(folder, "meta.json")
        if ci != 0 or fi >= len(trows) or not os.path.isfile(mp):
            continue
        metas[fi] = (folder, _read_json(mp))
        try:
            n_cand += len(_replay_specs(metas[fi][1], scene, trows[fi],
                                        views_by_frame.get(trows[fi].get("frame"), []), course))
        except PostError:
            pass                                        # no intrinsics: no crop; replay_report lists the frame
    free = _free_bytes(dataset_dir)
    if free - n_cand * CROP_BYTES < MIN_FREE:
        raise PostError("Refused: %d crops (about %.1f MB) would leave %.1f GB free, less than 20 GB. Nothing was "
                        "written." % (n_cand, n_cand * CROP_BYTES / 1e6, (free - n_cand * CROP_BYTES) / 1024 ** 3))
    rep = replay_report(dataset_dir, scenes_dir, replay_dir, real_inputs)
    problems = rep["problems"]
    if os.path.exists(new):
        shutil.rmtree(new)
    cdir = os.path.join(new, "crops", "c000")
    os.makedirs(cdir)
    twin_elements = {e.get("id"): e for e in (table["states"].get("elements") or [])} if kind == "twin" else {}
    seen_states = _states_seen(metas, table, kind)
    boxes = stair_boxes(scene)
    rows, cap_lines, crop_recs = [], [], []
    no_pixel = {"crops": 0, "state_unknown": 0}
    stair = {"rows": 0, "crops": 0}
    for fi in sorted(metas):
        folder, meta = metas[fi]
        trow = trows[fi]
        tflags = trow.get("flags") if isinstance(trow.get("flags"), dict) else {}
        row_flags = {k: _flag(tflags[k]) if k in tflags else "" for k in ROW_FLAG_COLUMNS}
        row_flags["in_stair_box"] = in_stair_box(boxes, trow.get("x"), trow.get("y"), trow.get("z"))
        stair["rows"] += int(row_flags["in_stair_box"] == 1)
        combo_index = _row_combination(table, fi)[0] if kind == "mixed" else None
        path = _rel("frames", "c000", "f%04d" % fi)
        comb = _row_combination(table, fi)[1] if kind == "mixed" else None
        cap = replay_captions(meta, kind)
        cap_lines.append(json.dumps({"combo": 0, "frame": fi, "path": path, "set": kind, "real_frame": trow.get("frame"),
                                     "t_s": trow.get("t_s"), "tr": cap["tr"], "en": cap["en"],
                                     "record": cap["record"]}, ensure_ascii=False))
        vof = views_by_frame.get(trow.get("frame"), [])
        if not vof or fi in rep["uncut"]:               # an uncut frame is a problem in validation.md, not a crash
            continue
        bgr = _read_image(os.path.join(folder, "rgb.jpg"), cv2.IMREAD_COLOR)
        t_of = {v.get("item"): v.get("t") for v in vof}
        for c in replay_crops_for_frame(meta, bgr, scene, trow, vof, course):
            if c["skipped"] is not None:
                continue
            with open(os.path.join(cdir, c["file"]), "wb") as f:
                f.write(c.pop("jpeg"))                  # written: the bytes are dropped
            state, faces, source = c["state"], c["open_faces"], "draw"
            lost = state is None and not c["pixel"]     # no pixel: the target is not an instance of meta.json
            if kind == "twin":
                e = twin_elements.get(c["element_id"]) or {}
                state = state if state is not None else e.get("state")
                source = e.get("source", "")
                if lost and state is not None:
                    faces = e.get("open_faces")
                    other = _state_elsewhere(seen_states, None, c["element_id"])
                    if faces is None and other and other[0] == state:
                        faces = other[1]                # the table leaves a half state's faces to the page's seed
            elif lost:                                  # mixed: the states depend only on the combination
                other = _state_elsewhere(seen_states, combo_index, c["element_id"]) if combo_index is not None \
                    else None
                if other:
                    state, faces = other
            if lost and state is None:
                source = "unknown"
            c["open_faces"] = faces
            no_pixel["crops"] += int(not c["pixel"])
            no_pixel["state_unknown"] += int(source == "unknown")
            stair["crops"] += int(row_flags["in_stair_box"] == 1)
            rows.append({"set": kind, "floor": table.get("floor"), "floor_code": table.get("floor_code"), "row": fi,
                         "frame": trow.get("frame"), "t": _blank(trow.get("t_s")), "key": c["key"],
                         "column_id": c["column_id"], "view_item": c["view_item"], "element_id": c["element_id"],
                         "variant": c["variant"], "tour": c["tour"], "noise_dx": repr(c["noise_dx"]),
                         "noise_dy": repr(c["noise_dy"]), "noise_dpsi_deg": repr(c["noise_dpsi_deg"]),
                         "real_crop_id": c["real_crop_id"], "window": " ".join(map(str, c["window"])),
                         "real_window": " ".join(map(str, c["real_window"])) if c["real_window"] else "",
                         "window_diff_px": _blank(c["window_diff_px"]), "visible_share": _blank(c["visible_share"]),
                         "parts_share": _blank(c["parts_share"]),
                         "share_of": "zero" if c["variant"] == "noise" else "", "pixel": int(bool(c["pixel"])),
                         "grey_share": "%.6f" % c["grey_share"],
                         "state": _blank(state), "state_source": source,
                         "open_faces": " ".join(faces or []), "course_test": int(c["course_test"]),
                         "test_column": int(c["test_column"]), "near_sealed": c["near_sealed"],
                         "in_t3": int(c["in_t3"]), "in_pool": int(c["in_pool"]),
                         "near_course_test": near_course(t_of.get(c["view_item"])), **row_flags,
                         "combination": "/".join(comb) if comb else "", "path": path,
                         "crop": _rel("crops", "c000", c["file"])})
            crop_recs.append({**c, "state": state})
    with open(os.path.join(new, "manifest.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, REPLAY_MANIFEST_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(new, "captions.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(l + "\n" for l in cap_lines))
    ver = compare_verify(dataset_dir)
    stats = {"dataset": os.path.basename(dataset_dir), "scene": cfg.get("scene"), "seed": cfg.get("seed"),
             "set": kind, "floor": table.get("floor"), "floor_code": table.get("floor_code"),
             "table": {"name": cfg["replay"].get("table"), "sha256": cfg["replay"].get("sha256"), "rows": len(trows),
                       "excluded": len(table.get("excluded") or [])},
             "frames": len(metas), "crops": len(crop_recs),
             "crops_per_variant": _count(c["variant"] for c in crop_recs),
             "views": rep["views"], "noise": rep["noise"], "window_b": rep["window_b"],
             "course_test_crops": sum(bool(c["course_test"]) for c in crop_recs),
             "grey_share": _stats_of([c["grey_share"] for c in crop_recs]),
             "visible_share": _stats_of([c["visible_share"] for c in crop_recs if c["visible_share"] is not None]),
             "parts_share": _stats_of([c["parts_share"] for c in crop_recs if c["parts_share"] is not None]),
             "no_pixel": no_pixel, "in_stair_box": stair,
             "row_flags": {k: sum(_flag((trows[fi].get("flags") or {}).get(k)) for fi in metas)
                           for k in ROW_FLAG_COLUMNS},
             "verify": {"checked": ver["checked"], "ok": ver["ok"], "failed": len(ver["failed"])},
             "problems": len(problems)}
    if kind == "mixed":                                 # a twin's states are the user's labels: no count of them
        stats["crops_per_state"] = _count(str(c["state"]) for c in crop_recs)
        stats["frames_per_combination"] = _count("/".join(_row_combination(table, fi)[1] or []) for fi in metas)
    with open(os.path.join(new, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=1, ensure_ascii=False)
    wb = rep["window_b"]
    md = ["# Validation of %s" % stats["dataset"], "",
          "%d problems in %d frames, %d crops; verify frames: %d checked, %d match, %d differ."
          % (len(problems), stats["frames"], stats["crops"], ver["checked"], ver["ok"], len(ver["failed"])), "",
          "Replay set: %s, %s; table %s (%d rows, %d rendered)."
          % (kind, table.get("floor"), cfg["replay"].get("table"), len(trows), len(metas)), "",
          "Views of the floor: %d; with a crop: %d. Noise crops of the course: %d; with a crop: %d."
          % (rep["views"]["total"], rep["views"]["with_crop"], rep["noise"]["total"], rep["noise"]["with_crop"]), ""]
    if rep["views"]["reasons"]:
        md.append("Views without a crop, by reason:")
        md.extend("- %d: %s" % (n, r) for r, n in rep["views"]["reasons"].items())
        md.append("")
    md.append("Window check B (crop window against the real window; a problem above %d px):" % WINDOW_B_LIMIT)
    for name in ("zero", "noise"):
        d = wb[name]
        if d["n"]:
            md.append("- %s: n %d, median %.1f, p90 %.1f, p99 %.1f, max %d px; above %d px: %d; histogram %s"
                      % (name, d["n"], d["median"], d["p90"], d["p99"], d["max"], WINDOW_B_LIMIT, d["over_limit"],
                         ", ".join("%s: %d" % kv for kv in d["histogram"].items())))
        else:
            md.append("- %s: no crop" % name)
    md.append("")

    def plural(n, word):
        return "%d %s%s" % (n, word, "" if n == 1 else "s")
    md.append("Crops whose target has no pixel in the frame (manifest column pixel = 0; visible_share and "
              "parts_share are 0): %s; of them with the state unknown: %d (state blank, state_source unknown; "
              "counted, not a problem). The state of the others is %s."
              % (plural(no_pixel["crops"], "crop"), no_pixel["state_unknown"],
                 "the table's" if kind == "twin" else "the one another frame of the same combination shows"))
    md.append("")
    md.append("Rows whose camera lies inside the plan box and the heights of a stair element of the scene (manifest "
              "column in_stair_box = 1): %s, with %s (counted, not a problem; the box of a sloped flight cannot "
              "tell whether the camera is above, under or inside it)."
              % (plural(stair["rows"], "row"), plural(stair["crops"], "crop")))
    md.append("")
    md.append("Row flags of the table in the manifest (rendered rows with the flag): %s."
              % ", ".join("%s %d" % (k, stats["row_flags"][k]) for k in ROW_FLAG_COLUMNS))
    md.append("")
    md.append("Noise rows (%d): their visible_share and parts_share are the zero window's, copied, not measured at "
              "the noise window; the manifest says so with share_of = zero (share_of is empty on a zero row)."
              % stats["crops_per_variant"].get("noise", 0))
    md.append("")
    md.extend("- %s" % p for p in problems)
    with open(os.path.join(new, "validation.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md) + "\n")
    _swap_in(post, new, prev)
    return {"frames": stats["frames"], "crops": stats["crops"], "problems": len(problems), "post": post,
            "verify": stats["verify"]}


# ------------------------------------------------------------------------------------------------ splits


def make_splits(frames_by_combo, seed, fractions=(0.8, 0.1, 0.1)) -> dict:
    """Whole combinations to train / val / test. frames_by_combo: {combo index: [frame path]}. The order of the
    combinations is a hash of (seed, index), so the same inputs always give the same split. Returns {seed, fractions,
    combos: {train, val, test: [combo index]}, train, val, test: [frame path, sorted]}."""
    ids = sorted(frames_by_combo)
    n = len(ids)
    order = sorted(ids, key=lambda c: hashlib.sha256(("%s:%s" % (seed, c)).encode()).hexdigest())
    n_val, n_test = int(round(fractions[1] * n)), int(round(fractions[2] * n))
    if n >= 3:
        n_val = max(n_val, 1) if fractions[1] > 0 else 0
        n_test = max(n_test, 1) if fractions[2] > 0 else 0
    while n_val + n_test > n - 1 and (n_val or n_test):
        if n_val >= n_test and n_val:
            n_val -= 1
        else:
            n_test -= 1
    sets = {"test": order[:n_test], "val": order[n_test:n_test + n_val], "train": order[n_test + n_val:]}
    out = {"seed": seed, "fractions": list(fractions), "method": "whole combinations, sha256(seed:combo) order",
           "combos": {k: sorted(v) for k, v in sets.items()}}
    for k in ("train", "val", "test"):
        out[k] = sorted(p for c in sets[k] for p in frames_by_combo[c])
    return out


# ------------------------------------------------------------------------------------------------ run


def _stats_of(values):
    if not values:
        return {"n": 0}
    a = np.asarray(values, float)
    return {"n": int(a.size), "mean": float(a.mean()), "min": float(a.min()), "max": float(a.max())}


def _count(items):
    out = {}
    for x in items:
        out[x] = out.get(x, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: str(kv[0])))


MANIFEST_COLUMNS = ["kind", "combo", "frame", "path", "mode", "planned_mode", "fallback", "storey", "storey_name",
                    "id", "role", "state", "open_faces", "visible_share", "parts_share", "grey_share", "window",
                    "crop", "combination", "seed"]


def _swap_in(post, new, prev):
    """post.new/ becomes post/; an existing post/ becomes post.prev/ (replacing an older post.prev/)."""
    if os.path.exists(post):
        if os.path.exists(prev):
            shutil.rmtree(prev)
        os.rename(post, prev)
    os.rename(new, post)


def run(dataset_dir, scenes_dir=None, replace=False, fractions=(0.8, 0.1, 0.1), replay_dir=None,
        real_inputs=None) -> dict:
    """Post-process a dataset into <dataset>/post/. Refuses (PostError) when post/ exists and replace is false, and
    when fewer than 20 GB would stay free. Writes post.new/ first and swaps it in when complete (the old post/ becomes
    post.prev/, replacing an older post.prev/). Returns the counts: {frames, crops, problems, post}.
    A replay dataset (config.json has `replay`) takes _run_replay: the same refusals and the same swap, other
    outputs (replay_dir: the tables' folder; real_inputs: {views, manifest, flags} paths of the real side)."""
    import cv2
    dataset_dir = os.path.abspath(dataset_dir)
    cpath = os.path.join(dataset_dir, "config.json")
    if not os.path.isfile(cpath):
        raise PostError("%s is not a dataset folder (no config.json)." % dataset_dir)
    post, new, prev = (os.path.join(dataset_dir, n) for n in ("post", "post.new", "post.prev"))
    if os.path.exists(post) and not replace:
        raise PostError("%s already exists. Nothing was written; run again with --replace to rebuild it "
                        "(the old folder is kept as post.prev)." % post)
    cfg = _read_json(cpath)
    if cfg.get("replay"):
        return _run_replay(dataset_dir, cfg, scenes_dir, replay_dir, real_inputs)
    scene = load_scene(dataset_dir, cfg, scenes_dir)
    frames = _frames(dataset_dir)
    metas = {}
    n_cand = 0
    for ci, fi, folder in frames:
        mp = os.path.join(folder, "meta.json")
        if os.path.isfile(mp):
            metas[(ci, fi)] = _read_json(mp)
            n_cand += len(_crop_candidates(metas[(ci, fi)]))
    free = _free_bytes(dataset_dir)
    if free - n_cand * CROP_BYTES < MIN_FREE:
        raise PostError("Refused: %d crops (about %.1f MB) would leave %.1f GB free, less than 20 GB. Nothing was "
                        "written." % (n_cand, n_cand * CROP_BYTES / 1e6, (free - n_cand * CROP_BYTES) / 1024 ** 3))
    problems = validate(dataset_dir, scenes_dir)
    if os.path.exists(new):
        shutil.rmtree(new)
    os.makedirs(os.path.join(new, "crops"))
    rows = []
    cap_lines = []
    crop_recs = []
    frames_by_combo = {}
    skipped = 0
    too_large = 0
    for ci, fi, folder in frames:
        meta = metas.get((ci, fi))
        if meta is None:
            continue
        path = _rel("frames", "c%03d" % ci, "f%04d" % fi)
        frames_by_combo.setdefault(ci, []).append(path)
        cam = meta.get("camera") or {}
        base = {"combo": ci, "frame": fi, "path": path, "mode": meta.get("mode"), "planned_mode": meta.get("planned_mode"),
                "fallback": json.dumps(meta.get("fallback")) if meta.get("fallback") is not None else "",
                "storey": "" if cam.get("storey") is None else cam["storey"], "storey_name": cam.get("storey_name") or "",
                "combination": "/".join(meta.get("combination") or []), "seed": meta.get("seed")}
        rows.append({**base, "kind": "frame"})
        cap = captions(meta, scene)
        cap_lines.append(json.dumps({"combo": ci, "frame": fi, "path": path, "tr": cap["tr"], "en": cap["en"],
                                     "record": cap["record"]}, ensure_ascii=False))
        cands = _crop_candidates(meta)
        if not cands:
            continue
        bgr = _read_image(os.path.join(folder, "rgb.jpg"), cv2.IMREAD_COLOR)
        big = []
        crops = crops_for_frame(meta, bgr, scene, left_out=big)
        skipped += len(cands) - len(crops) - len(big)
        too_large += len(big)
        cdir = os.path.join(new, "crops", "c%03d" % ci)
        os.makedirs(cdir, exist_ok=True)
        for c in crops:
            with open(os.path.join(cdir, c["file"]), "wb") as f:
                f.write(c.pop("jpeg"))                  # written: the bytes are dropped (42 KB a crop adds up)
            rows.append({**base, "kind": "crop", "id": c["id"], "role": c["role"], "state": c["state"],
                         "open_faces": " ".join(c["open_faces"] or []), "visible_share": c["visible_share"],
                         "parts_share": "" if c["parts_share"] is None else c["parts_share"],
                         "grey_share": "%.6f" % c["grey_share"], "window": " ".join(map(str, c["window"])),
                         "crop": _rel("crops", "c%03d" % ci, c["file"])})
            crop_recs.append(c)
    with open(os.path.join(new, "manifest.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, MANIFEST_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(new, "captions.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(l + "\n" for l in cap_lines))
    splits = make_splits(frames_by_combo, cfg.get("seed", 0), fractions)
    with open(os.path.join(new, "splits.json"), "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=1)
    ver = compare_verify(dataset_dir)
    stats = {"dataset": os.path.basename(dataset_dir), "scene": cfg.get("scene"), "seed": cfg.get("seed"),
             "frames": sum(r["kind"] == "frame" for r in rows),
             "crops": len(crop_recs), "crop_candidates_without_silhouette": skipped,
             "crop_candidates_window_too_large": too_large,
             "modes": _count(r["mode"] for r in rows if r["kind"] == "frame"),
             "frames_per_combination": _count("c%03d" % r["combo"] for r in rows if r["kind"] == "frame"),
             "crops_per_state": _count(c["state"] for c in crop_recs), "crops_per_role": _count(c["role"] for c in crop_recs),
             "crops_per_mode": _count(c["mode"] for c in crop_recs),
             "grey_share": _stats_of([c["grey_share"] for c in crop_recs]),
             "visible_share": _stats_of([c["visible_share"] for c in crop_recs]),
             "parts_share": _stats_of([c["parts_share"] for c in crop_recs if c["parts_share"] is not None]),
             "split_combinations": {k: len(v) for k, v in splits["combos"].items()},
             "split_frames": {k: len(splits[k]) for k in ("train", "val", "test")},
             "verify": {"checked": ver["checked"], "ok": ver["ok"], "failed": len(ver["failed"])},
             "problems": len(problems)}
    with open(os.path.join(new, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=1, ensure_ascii=False)
    md = ["# Validation of %s" % stats["dataset"], "",
          "%d problems in %d frames, %d crops; verify frames: %d checked, %d match, %d differ."
          % (len(problems), stats["frames"], stats["crops"], ver["checked"], ver["ok"], len(ver["failed"])), "",
          "Crop candidates left out because their window is larger than %d frames in area (at least %.1f %% grey "
          "padding): %d (counted, not a problem)." % (MAX_WINDOW_FRAMES, 100.0 * (1 - 1.0 / MAX_WINDOW_FRAMES), too_large),
          ""]
    md.extend("- %s" % p for p in problems)
    with open(os.path.join(new, "validation.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md) + "\n")
    _swap_in(post, new, prev)
    return {"frames": stats["frames"], "crops": stats["crops"], "problems": len(problems), "post": post,
            "verify": stats["verify"]}


def main(argv=None) -> int:
    import argparse
    argv = list(sys.argv[1:] if argv is None else argv)

    class _PairParser(argparse.ArgumentParser):
        def error(self, message):                       # not two folders after `pair`: not the pairing check
            raise ValueError(message)
    a = None
    if argv and argv[0] == "pair":
        ap = _PairParser(prog="datagen_post.py pair",
                         description="Check that a floor's twin and mixed set differ only in the states.")
        ap.add_argument("twin", help="the twin's dataset folder")
        ap.add_argument("mixed", help="the mixed set's dataset folder")
        ap.add_argument("--replay", default=None, help="the folder that holds the replay tables")
        try:
            a = ap.parse_args(argv[1:])
        except ValueError:
            a = None                                    # a dataset folder named `pair`: post-processed below
    if a is not None:
        rep = pair_report(a.twin, a.mixed, replay_dir=a.replay)
        problems, c = rep["problems"], rep["clutter"]
        for p in problems:
            print("- %s" % p)
        print("codeHashes digest: twin %s; mixed %s" % (rep["code"]["twin"] or "none", rep["code"]["mixed"] or "none"))
        print("rows compared: %d; clutter items compared: %d" % (rep["rows"], c["compared"]))
        if c["without_obb"]:
            print("note: %d of %d compared clutter items are without a box (meta.json has no obb): their kind, "
                  "subkind, group, storey and plan centre were compared, not their size or rotation"
                  % (c["without_obb"], c["compared"]))
        print("clutter items only in the twin: %d; only in the mixed set: %d (hidden in the other frame of the row; "
              "counted, not a problem)" % (c["only_twin"], c["only_mixed"]))
        print("pair: %d problems" % len(problems))
        return 0 if not problems else 2
    ap = argparse.ArgumentParser(description="Post-process a generated dataset into <dataset>/post/. "
                                             "(Pairing check: datagen_post.py pair <twin folder> <mixed folder>; "
                                             "`pair` followed by anything but two folders is a dataset named pair.)")
    ap.add_argument("dataset", help="the dataset folder")
    ap.add_argument("--replace", action="store_true", help="rebuild an existing post/ (the old one becomes post.prev/)")
    ap.add_argument("--scenes", default=None, help="the folder that holds <scene>/scene.json")
    ap.add_argument("--replay", default=None, help="replay datasets: the folder that holds the replay tables")
    ap.add_argument("--views", default=None, help="replay datasets: views.json")
    ap.add_argument("--course-manifest", default=None, help="replay datasets: the course's crops_manifest.csv")
    ap.add_argument("--course-flags", default=None, help="replay datasets: the course's crops_flags.csv")
    a = ap.parse_args(argv)
    real = {"views": a.views, "manifest": a.course_manifest, "flags": a.course_flags}
    try:
        res = run(a.dataset, scenes_dir=a.scenes, replace=a.replace, replay_dir=a.replay, real_inputs=real)
    except PostError as e:
        print(str(e))
        return 1
    print("%d frames, %d crops, %d problems (verify: %s) -> %s" % (res["frames"], res["crops"], res["problems"],
                                                                   res["verify"], res["post"]))
    return 0 if res["problems"] == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
