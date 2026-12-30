"""Agreement of the three simulators' frames of a shared plan (plan Task 8, spec section 5.5).

compare_frame(a, b) measures how far two renders of one plan frame agree. A frame is a dict of sem (uint8 class codes,
labels.SKY for sky), inst (instance id + 1, 0 for none) and depth (float metres, or the uint16 millimetres of a decoded
depth.png; 0 where nothing was hit). The kept pixels (kept_mask) are those where neither class is sky and that lie at
least 1 px from a label edge in either map: a pixel on a label edge (edge_mask) has another pixel of its 3 x 3
neighbourhood with another instance value or another class, as in boundary_mask(inst, sem, 1) of
scripts/isaac/compare.py. A part carries its host's instance value, so the border between a part and its host is a
label edge too. On the kept pixels compare_frame gives the class agreement, the share of the instances with at least
INST_MIN_PIXELS kept pixels in a that have as many in b, and the median absolute depth difference in millimetres where
both depths are valid (depth_mm: finite and above 0, and below 65535 for a decoded depth.png, whose 65535 stands for
65.535 m and beyond). Beside the class agreement it gives the class agreement without site content, over the kept
pixels where neither map shows a class of SITE (material 11 and worker 12), with their count: Isaac draws site content
as realistic models inside the browser's boxes (approved in M3), and scripts/isaac/compare.py leaves it out. The
acceptance reads the class agreement only.

The loaders give one simulator's render of a plan frame as such a dict plus rgb (uint8 BGR, as cv2 reads it), where
(the folder read) and notes; a render that does not exist, or whose folder is not finished, raises Missing:
- load_sim25d(plan, key, variant='site'): work/out/samedata/<plan>/sim25d/<key>/ (rgb.png, sem.png, inst.png,
  depth.png, meta.json), or sim25d_nosite/<key>/ for the variant without site content (render25d --site without), with
  its meta.json (a record), the label rule that it records (labels.rule, else the labels entry as text) and its code
  hashes.
- load_browser(dataset, key, index=None): the frame of work/out/samedata/browser/<dataset>/frames/c###/f####/ whose
  meta.json names the plan key in its field plan_key (browser_index maps every finished frame; a frame folder is
  finished once its meta.json exists, and temp folders f####.<random>.tmp are skipped), with that meta.json. A plan key
  held by two frames is a ValueError.
- load_isaac_m3(key): M3's encoded frame D:/isaac/out/m3/carryover/encoded/gercekci-v2/<key>/ (sem.png, inst.png,
  depth.png and rgb.png, with enc.json, which encode.py writes last).
- load_isaac_tour(tour, index): camera sample index of an M4 tour run under D:/isaac/out/m4/tour_runs/<variant>/<tour>/.
  The colour image is out/exposure/<index>.png of the first colour run in RUN_MODES order that holds it (sensor_out.py
  writes out/out.json last), and the labels come from the flat run that its out/exposure.json names as its partner:
  cls and inst of out/camera/<index>.npz (the labels by the tie rule), the depth of camera/<index>/labels.npz (float
  metres, inf where nothing was hit) and the sample's t, pose and draw from camera/<index>/flat.json. Without such a
  colour run the first finished flat run in RUN_MODES order gives the labels, rgb is None and a note says so.
- load_isaac_m5(plan, set_name, key): M5's encoded frame of a render set, D:/isaac/out/m5/encoded/<plan>/<set>/<key>/
  (m5_encoded_folder, the folder of m5_paths.m5_folder('encoded', plan, set, key)): sem.png, inst.png, depth.png
  (uint16 millimetres), meta.json (a record) and the set's files of M5_SET_FILES, rgb.jpg (hlg_cut.py's cut) and
  planes.npz in the six colour sets of design 5.12 (varied, single and even, and their twins without site content,
  varied_nosite, single_nosite and even_nosite) and rgb.png in the plain set, which stays readable as a record. The
  folder is finished once all of them exist.

compare_plan(name, plan, sha, dataset, m5_set=None, variant='site') loads each frame of the plan (read_plan:
work/out/samedata/plans/<name>.json, whose .sha256 must hold its digest) from the three simulators, the Isaac render
from M3 for a dataset frame and from M4 for a tour sample '<tour>-<index:04d>'; with an M5 render set (m5_set), every
frame's Isaac render comes from M5's encoded folder of that set instead (load_isaac_m5), and M3's frames and M4's runs
are not read. A missing or unfinished render is reported as missing, and a render that fails its checks as invalid
(an unreadable file; a 2.5-D render whose meta.json names another plan sha256, key, draw key or pose than the plan
file's; a browser frame whose pose, or an Isaac tour sample whose pose or draw, is not the plan's; an M5 render whose
meta.json names another plan sha256 (plan_sha256) than the plan file's, another key (key) than the frame's or another
render set (set) than its folder's, or lacks one of them); neither stops the run. The report records the M5 render
set as isaac_set (None without one) and, per frame, the 2.5-D render's label rule and code hashes from its
meta.json. A pair with a missing render records {"missing": [simulators]} and a pair with an invalid render
{"invalid": [simulators], "reason": ...} (both keys when it has one of each), so that the summary, the acceptance and
the page name such a frame as missing or as invalid. Each pair of PAIRS whose renders both loaded gets compare_frame,
with the first named as a (renders of another size make the pair {"invalid": the reason}, not the run fail); the
report adds a summary per pair and the acceptance fixed before any result (spec 5.5): class agreement of at least
ACCEPT_MIN for the 2.5-D copy against the browser in every frame.

Without site content (variant 'nosite'; M5 design 5.12, the user's decision of 13 Dec 2026, M5 Task 30). Every view
is rendered with and without site content: the browser's site items (clutter.page_layout), its material stacks and
workers, the classes material (11) and worker (12) of SITE, are left out, and the building and its construction
elements stay. compare_plan with variant 'nosite' compares the renders without site content: the 2.5-D renders of
sim25d_nosite/, the frames of the browser's run of the plan without site content, the dataset <plan>_nosite
(nosite_dataset), and with an M5 set <set> M5's twin <set>_nosite (m5_set names the set with site content; the plain
set has no twin). Without an M5 set Isaac has no such render, since M3's frames and M4's runs hold site content, and
Isaac is reported missing without anything of Isaac read. Each render without site content must record proof of its
variant, else it is invalid: a 2.5-D render's meta.json says "site": false and its scene counts show no clutter
triangle (sim25d_proof); a browser frame's dataset config.json says "site": false at the top level, its meta.json's
replay.site is false and its instances hold none of kind 'clutter' (browser_proof); an M5 render's meta.json names the
variant "nosite" and, in layers.records.nosite, the record of its draw's no-site layer with its sha256 (isaac_proof).
Each is checked against the same simulator's render of the frame with site content (the 2.5-D render in sim25d/, the
browser frame of dataset and M5's frame of the set itself), which must not record the variant without site content.
Per frame and simulator the report gives design 5.12's rules (a) (rule_a: no pixel of a SITE class and no site
instance value, the instance value of a pixel of a SITE class in the render with site content) and (b) (rule_b:
outside the pixels of a SITE class in the render with site content, class, instance value and depth exactly equal) and
the effect of site content (site_effect: the share of the frame's pixels whose class or depth changes), each with a
summary per simulator; the pairs, their summary and the acceptance of ACCEPT_MIN (rule (c)) apply unchanged to the
renders without site content. With variant 'site', the default, the comparison is the one above, unchanged.

page_html shows, per frame, the three colour images and class maps side by side (thumbnails: JPEG files THUMB_W pixels
wide in img/) with the agreement values (without site content also the rules and the effect), and leaves out frames
whose camera storey is PAGE_LEFT_OUT_STOREY. main() writes work/out/samedata/<plan>/compare/, or compare-m5-<set>/
with --isaac m5:<set>, and compare-nosite/ or compare-m5-<set>_nosite/ with --variant nosite (img/, report.json, then
page.html), refusing a folder that exists, a plan that fails its checks, a browser dataset whose config.json names
another plan (with --variant nosite also <plan>_nosite) and, with --variant nosite, <plan>_nosite given as --dataset:

    PYTHONIOENCODING=utf-8 python -B scripts/samedata/compare.py --plan <name> --dataset <browser dataset>
        [--isaac m5:<set>] [--variant site|nosite]

Every read passes check_read, which refuses REFUSED_MARKS anywhere in the lower-case path and a folder named labels,
and takes only work/out/samedata/, M3's encoded gercekci-v2 frames, M4's tour runs and M5's encoded frames. Every
write passes check_write, which takes only the folders of COMPARE_FOLDERS in work/out/samedata/<plan>/ (compare/,
compare-nosite/, compare-m5-<set>/ and compare-m5-<set>_nosite/) and what lies below them. All file access goes
through IO (DiskIO), which the tests replace; only the sha256 of compare.py itself, which the report records, is read
directly.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import os
import platform
import re
import sys
import time

import cv2
import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ISAAC_DIR = os.path.join(PROJECT, "scripts", "isaac")
if ISAAC_DIR not in sys.path:
    sys.path.append(ISAAC_DIR)

import labels  # noqa: E402  (Isaac's class codes; it puts scripts/cmp728 on sys.path through paths)

SKY = labels.SKY
# site content, material and worker (11, 12): Isaac draws it as realistic models inside the browser's boxes (approved
# in M3), and scripts/isaac/compare.py leaves it out (its SITE); class_agree_without_site leaves it out too
SITE = (labels.CODE["material"], labels.CODE["worker"])
INST_MIN_PIXELS = 50                           # kept pixels that make an instance count as visible
DEPTH_SATURATED_MM = 65535                     # depth.png's value for 65.535 m and beyond: not a measured depth

SAMEDATA_OUT = os.path.join(PROJECT, "work", "out", "samedata")
ISX_OUT = "D:/isaac/out"
M3_DATASET = "gercekci-v2"                     # the one dataset whose frames M3 rendered
M3_ENCODED = os.path.join(ISX_OUT, "m3", "carryover", "encoded", M3_DATASET)
TOUR_RUNS = os.path.join(ISX_OUT, "m4", "tour_runs")
TOUR_VARIANTS = ("carryover", "full")          # paths.VARIANTS
RUN_MODES = ("moving", "static", "hold", "repeat")
M5_ENCODED = os.path.join(ISX_OUT, "m5", "encoded")   # m5_paths.m5_folder("encoded"): <plan>/<set>/<key>/ below it
M5_LIGHT_SETS = ("varied", "single", "even")  # M5's colour sets with site content (design 5.12; m5_paths.SETS)
NOSITE_SUFFIX = "_nosite"                      # a set's twin without site content, and the browser's run of a plan
# the files of an M5 encoded frame beside sem.png, inst.png, depth.png and meta.json, by render set (M5 plan Tasks 11,
# 19 and 26), the colour image first: the HLG chain's rgb.jpg (cut by hlg_cut.py) and its planes.npz in the six colour
# sets of design 5.12, each set of M5_LIGHT_SETS and its twin <set>_nosite, and encode.post_rgb's rgb.png in the plain
# set, which stays readable as a record
M5_SET_FILES = {**{s: ("rgb.jpg", "planes.npz") for s in M5_LIGHT_SETS},
                **{s + NOSITE_SUFFIX: ("rgb.jpg", "planes.npz") for s in M5_LIGHT_SETS}, "plain": ("rgb.png",)}
VARIANTS = ("site", "nosite")                  # m5_paths.VARIANTS: every view with and without site content
SIM25D_FOLDERS = {"site": "sim25d", "nosite": "sim25d_nosite"}   # render25d's folders, --site with and without
# the folders that main() writes in work/out/samedata/<plan>/: compare/ and compare-nosite/, and compare-m5-<set>/ with
# an M5 render set (compare-m5-<set>_nosite/ without site content)
COMPARE_FOLDERS = ("compare", "compare-nosite") + tuple(f"compare-m5-{s}" for s in M5_SET_FILES)
SHA256 = re.compile(r"[0-9a-f]{64}")
# why a comparison without site content and without an M5 set has no Isaac render
ISAAC_NOSITE_MISSING = ("Isaac: M3's encoded frames and M4's tour runs hold site content, so Isaac's renders without "
                        "it come from M5 only (--isaac m5:<set>)")
PLAIN = re.compile(r"[A-Za-z0-9_-]+")
COMBO = re.compile(r"c[0-9]{3}")
FRAME = re.compile(r"f[0-9]{4}")
# sealed, held-out, label and twin places, refused wherever they appear in the lower-case path
REFUSED_MARKS = ("c105edc105edc105", "replay", "kontrol", "ros2", "real", "closed_scores", "visit2", "main_finding",
                 "w6_columns", "q7", "sfm", "p2_student", "closed_labels", "closed_keys", "docs/reports")
REFUSED_FOLDERS = ("labels",)


class Missing(Exception):
    """A simulator's render of a plan frame that does not exist or is not finished: reported, never fatal."""


# ------------------------------------------------------------------------------------------------- guards and files

def _form(path: str) -> str:
    return os.path.abspath(path).replace("\\", "/").lower()


def _under(form: str, root: str) -> bool:
    root = _form(root)
    return form == root or form.startswith(root + "/")


def _unmarked(path: str) -> str:
    """The lower-case form of path; PermissionError when a refusal mark or a folder named labels is in it."""
    form = _form(path)
    for mark in REFUSED_MARKS:
        if mark in form:
            raise PermissionError(f"refused ({mark}): {path}")
    if any(part in REFUSED_FOLDERS for part in form.split("/")):
        raise PermissionError(f"refused (a folder named labels): {path}")
    return form


def check_read(path: str) -> str:
    """The absolute path when compare.py may read it (module docstring); PermissionError otherwise."""
    form = _unmarked(path)
    if any(_under(form, root) for root in (SAMEDATA_OUT, M3_ENCODED, TOUR_RUNS, M5_ENCODED)):
        return os.path.abspath(path)
    raise PermissionError(f"outside the places compare.py may read: {path}")


def check_write(path: str) -> str:
    """The absolute path when compare.py may write it: a folder of COMPARE_FOLDERS in work/out/samedata/<plan>/
    (compare/ or compare-m5-<set>/) and below; PermissionError otherwise."""
    form = _unmarked(path)
    if _under(form, SAMEDATA_OUT):
        rel = form[len(_form(SAMEDATA_OUT)) + 1:].split("/")
        if len(rel) >= 2 and PLAIN.fullmatch(rel[0]) and rel[1] in COMPARE_FOLDERS:
            return os.path.abspath(path)
    raise PermissionError(f"outside the places compare.py may write: {path}")


class DiskIO:
    """The file access of the loaders and of main(), on paths that passed check_read or check_write. A file is only
    ever created new (mode "xb") and a folder made new (os.mkdir), so nothing is overwritten."""

    def read_bytes(self, path: str) -> bytes:
        with open(path, "rb") as f:
            return f.read()

    def listdir(self, path: str) -> list[str]:
        return sorted(os.listdir(path))

    def isfile(self, path: str) -> bool:
        return os.path.isfile(path)

    def isdir(self, path: str) -> bool:
        return os.path.isdir(path)

    def make_parents(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)

    def make_folder(self, path: str) -> None:
        os.mkdir(path)

    def write_new(self, path: str, data: bytes) -> None:
        with open(path, "xb") as f:
            f.write(data)


IO = DiskIO()


def _read(path: str) -> bytes:
    return IO.read_bytes(check_read(path))


def _isfile(path: str) -> bool:
    return IO.isfile(check_read(path))


def _isdir(path: str) -> bool:
    return IO.isdir(check_read(path))


def _listdir(path: str) -> list[str]:
    return IO.listdir(check_read(path))


def posix(path: str) -> str:
    return os.path.abspath(path).replace("\\", "/")


def _plain(name, what: str) -> str:
    if not isinstance(name, str) or not PLAIN.fullmatch(name):
        raise ValueError(f"{what} {name!r} is not a plain name (letters, digits, '_' and '-')")
    return name


def _json(path: str):
    data = _read(path)
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"{posix(path)}: not valid JSON ({e})") from None


def _npz(path: str):
    try:
        return np.load(io.BytesIO(_read(path)), allow_pickle=False)
    except (ValueError, OSError, EOFError) as e:
        raise ValueError(f"{posix(path)}: not an .npz archive ({e})") from None


_IMAGE_KINDS = {"sem": (np.uint8, 2), "inst": (np.uint16, 2), "depth": (np.uint16, 2), "rgb": (np.uint8, 3)}


def _image(path: str, kind: str) -> np.ndarray:
    """The image at path as cv2 decodes it unchanged, checked for its kind: sem uint8 (H, W), inst and depth uint16
    (H, W), rgb uint8 (H, W, 3); ValueError naming the file otherwise."""
    data = _read(path)
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED) if data else None
    dtype, ndim = _IMAGE_KINDS[kind]
    if img is None:
        raise ValueError(f"{posix(path)}: cv2 cannot decode it")
    if img.dtype != dtype or img.ndim != ndim or (ndim == 3 and img.shape[2] != 3):
        raise ValueError(f"{posix(path)}: {img.dtype} of shape {img.shape}, expected {np.dtype(dtype)} with "
                         f"{'3 channels' if ndim == 3 else 'one channel'}")
    return img


def _need(folder: str, names, what: str) -> None:
    if not _isdir(folder):
        raise Missing(f"{what}: no folder {posix(folder)}")
    for name in names:
        if not _isfile(os.path.join(folder, name)):
            raise Missing(f"{what}: no {name} in {posix(folder)}")


def _check_shapes(f: dict, where: str) -> dict:
    shape = f["sem"].shape
    for k in ("inst", "depth"):
        if f[k].shape != shape:
            raise ValueError(f"{where}: {k} has shape {f[k].shape}, sem {shape}")
    if f.get("rgb") is not None and f["rgb"].shape[:2] != shape:
        raise ValueError(f"{where}: rgb has shape {f['rgb'].shape}, sem {shape}")
    return f


# ------------------------------------------------------------------------------------------------------------ loaders

def _variant(variant) -> str:
    """variant when it is one of VARIANTS ('site': with site content, 'nosite': without it); ValueError otherwise."""
    if not isinstance(variant, str) or variant not in VARIANTS:
        raise ValueError(f"the variant is one of {', '.join(VARIANTS)}, not {variant!r}")
    return variant


def sim25d_folder(plan: str, key: str, variant: str = "site") -> str:
    """work/out/samedata/<plan>/sim25d/<key>, or sim25d_nosite/<key> for the variant without site content
    (SIM25D_FOLDERS); ValueError for a variant outside VARIANTS."""
    return os.path.join(SAMEDATA_OUT, _plain(plan, "plan"), SIM25D_FOLDERS[_variant(variant)], _plain(key, "key"))


def browser_folder(dataset: str) -> str:
    return os.path.join(SAMEDATA_OUT, "browser", _plain(dataset, "dataset"))


def nosite_dataset(plan: str) -> str:
    """The browser dataset of the plan's run without site content, <plan>_nosite (M5 Task 29,
    datagen_run.nositeDataset); ValueError for a plan that is not a plain name."""
    return _plain(plan, "plan") + NOSITE_SUFFIX


def m3_folder(key: str) -> str:
    return os.path.join(M3_ENCODED, _plain(key, "key"))


def _m5_set(set_name) -> str:
    if not isinstance(set_name, str) or set_name not in M5_SET_FILES:
        raise ValueError(f"M5 has no render set {set_name!r}; the sets are {', '.join(M5_SET_FILES)}")
    return set_name


def m5_encoded_folder(plan: str, set_name: str, key: str) -> str:
    """M5's encoded folder of a plan frame in a render set: M5_ENCODED/<plan>/<set>/<key>, the folder that
    m5_paths.m5_folder('encoded', plan, set, key) gives. ValueError for a set that M5_SET_FILES does not hold or a
    plan or key that is not a plain name."""
    return os.path.join(M5_ENCODED, _plain(plan, "plan"), _m5_set(set_name), _plain(key, "key"))


def _label_rule(meta: dict):
    """The label rule that a 2.5-D meta.json records: labels.rule when labels is a record that holds it, else the
    labels entry as text (a string as it is, any other value as JSON); None without a labels entry."""
    rec = meta.get("labels")
    if isinstance(rec, dict) and "rule" in rec:
        return rec["rule"]
    if rec is None or isinstance(rec, str):
        return rec
    return json.dumps(rec, sort_keys=True)


def load_sim25d(plan: str, key: str, variant: str = "site") -> dict:
    """The 2.5-D copy's render of a plan frame (module docstring), from sim25d/ or, for the variant 'nosite',
    sim25d_nosite/, with meta (its meta.json, which must be a record), label_rule (_label_rule) and code (meta.json's
    code hashes, None without them)."""
    folder = sim25d_folder(plan, key, variant)
    _need(folder, ("rgb.png", "sem.png", "inst.png", "depth.png", "meta.json"), "the 2.5-D render")
    meta = _json(os.path.join(folder, "meta.json"))
    if not isinstance(meta, dict):
        raise ValueError(f"{posix(folder)}: meta.json is not a record")
    f = {k: _image(os.path.join(folder, f"{k}.png"), k) for k in ("sem", "inst", "depth", "rgb")}
    return _check_shapes({**f, "where": posix(folder), "notes": [], "meta": meta, "label_rule": _label_rule(meta),
                          "code": meta.get("code")}, posix(folder))


def browser_index(dataset: str) -> dict:
    """{plan key: frame folder} of the browser dataset's finished frames (module docstring); Missing without the
    dataset's frames folder, ValueError for a frame without a plan key or a plan key held by two frames."""
    frames = os.path.join(browser_folder(dataset), "frames")
    if not _isdir(frames):
        raise Missing(f"the browser: no dataset {dataset} ({posix(frames)})")
    index: dict[str, str] = {}
    for combo in _listdir(frames):
        cdir = os.path.join(frames, combo)
        if not COMBO.fullmatch(combo) or not _isdir(cdir):
            continue
        for frame in _listdir(cdir):
            fdir = os.path.join(cdir, frame)
            if not FRAME.fullmatch(frame) or not _isfile(os.path.join(fdir, "meta.json")):
                continue
            key = _json(os.path.join(fdir, "meta.json")).get("plan_key")
            if not isinstance(key, str):
                raise ValueError(f"the browser frame {posix(fdir)} names no plan key")
            if key in index:
                raise ValueError(f"the plan key {key} is held by two browser frames: {posix(index[key])} and "
                                 f"{posix(fdir)}")
            index[key] = fdir
    return index


def load_browser(dataset: str, key: str, index: dict | None = None) -> dict:
    """The browser copy's render of a plan frame (module docstring), with pose, the camera pose of its meta.json (None
    without one), and meta, its meta.json; index is browser_index(dataset), built when None."""
    _plain(key, "key")
    folder = (browser_index(dataset) if index is None else index).get(key)
    if folder is None:
        raise Missing(f"the browser: no frame of the plan key {key} in the dataset {dataset}")
    _need(folder, ("rgb.jpg", "sem.png", "inst.png", "depth.png", "meta.json"), "the browser render")
    meta = _json(os.path.join(folder, "meta.json"))
    camera = meta.get("camera")
    pose = camera.get("pose") if isinstance(camera, dict) else None
    f = {k: _image(os.path.join(folder, f"{k}.png"), k) for k in ("sem", "inst", "depth")}
    f["rgb"] = _image(os.path.join(folder, "rgb.jpg"), "rgb")
    notes = [] if pose is not None else ["meta.json holds no camera pose, so the pose is not checked"]
    return _check_shapes({**f, "where": posix(folder), "notes": notes, "pose": pose, "meta": meta}, posix(folder))


def load_isaac_m3(key: str) -> dict:
    """M3's encoded render of a gercekci-v2 frame (module docstring)."""
    folder = m3_folder(key)
    _need(folder, ("sem.png", "inst.png", "depth.png", "rgb.png", "enc.json"), "Isaac (M3)")
    f = {k: _image(os.path.join(folder, f"{k}.png"), k) for k in ("sem", "inst", "depth", "rgb")}
    return _check_shapes({**f, "where": posix(folder), "notes": []}, posix(folder))


def load_isaac_m5(plan: str, set_name: str, key: str) -> dict:
    """M5's encoded render of a plan frame in a render set (module docstring), with meta, its meta.json, which must be
    a record. Missing when the folder or one of its files is absent."""
    folder = m5_encoded_folder(plan, set_name, key)
    files = M5_SET_FILES[set_name]
    _need(folder, ("sem.png", "inst.png", "depth.png", *files, "meta.json"), f"Isaac (M5 {set_name})")
    meta = _json(os.path.join(folder, "meta.json"))
    if not isinstance(meta, dict):
        raise ValueError(f"{posix(folder)}: meta.json is not a record")
    f = {k: _image(os.path.join(folder, f"{k}.png"), k) for k in ("sem", "inst", "depth")}
    f["rgb"] = _image(os.path.join(folder, files[0]), "rgb")
    return _check_shapes({**f, "where": posix(folder), "notes": [], "meta": meta}, posix(folder))


def _flat_done(run: str, index: int) -> bool:
    return all(_isfile(os.path.join(run, *parts)) for parts in (
        ("out", "out.json"), ("out", "camera", f"{index}.npz"), ("camera", str(index), "labels.npz"),
        ("camera", str(index), "flat.json")))


def load_isaac_tour(tour: str, index: int) -> dict:
    """Camera sample index of an M4 tour run (module docstring), with runs {flat, colour} ('<variant>/<tour>/<run>',
    colour None without a colour image), t, pose and draw."""
    _plain(tour, "tour")
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError(f"a camera sample index is a whole number >= 0, not {index!r}")
    variants = [v for v in TOUR_VARIANTS if _isdir(os.path.join(TOUR_RUNS, v, tour))]
    if not variants:
        raise Missing(f"Isaac (M4): no run of the tour {tour} in {posix(TOUR_RUNS)}")
    if len(variants) > 1:
        raise ValueError(f"the tour {tour} has runs in more than one variant ({', '.join(variants)})")
    variant = variants[0]
    tdir = os.path.join(TOUR_RUNS, variant, tour)
    notes = []
    colour = next((m for m in RUN_MODES if _isfile(os.path.join(tdir, f"colour-{m}", "out", "out.json"))
                   and _isfile(os.path.join(tdir, f"colour-{m}", "out", "exposure", f"{index}.png"))), None)
    if colour is not None:
        crun = os.path.join(tdir, f"colour-{colour}")
        partner = _json(os.path.join(crun, "out", "exposure.json")).get("partner")
        parts = partner.split("/") if isinstance(partner, str) else []
        if len(parts) != 3 or parts[:2] != [variant, tour] or not re.fullmatch(r"flat-[a-z]+", parts[2]):
            raise ValueError(f"{posix(crun)}: out/exposure.json names the partner {partner!r}, not a flat run of "
                             f"{variant}/{tour}")
        flat = parts[2]
        if not _flat_done(os.path.join(tdir, flat), index):
            raise Missing(f"Isaac (M4): the flat run {variant}/{tour}/{flat} has no finished sample {index}")
    else:
        flat = next((f"flat-{m}" for m in RUN_MODES if _flat_done(os.path.join(tdir, f"flat-{m}"), index)), None)
        if flat is None:
            raise Missing(f"Isaac (M4): no finished flat run of the tour {tour} holds sample {index}")
        notes.append(f"no colour run of the tour {tour} holds an exposed image of sample {index}")
    run = os.path.join(tdir, flat)
    out = _npz(os.path.join(run, "out", "camera", f"{index}.npz"))
    depth = np.asarray(_npz(os.path.join(run, "camera", str(index), "labels.npz"))["depth"])
    rec = _json(os.path.join(run, "camera", str(index), "flat.json"))
    sem, inst = np.asarray(out["cls"]), np.asarray(out["inst"])
    where = posix(run)
    if sem.dtype != np.uint8 or sem.ndim != 2 or inst.dtype.kind not in "ui" or depth.dtype.kind != "f":
        raise ValueError(f"{where}: sample {index} holds cls {sem.dtype}, inst {inst.dtype} and depth {depth.dtype}")
    rgb = None
    if colour is not None:
        rgb = _image(os.path.join(tdir, f"colour-{colour}", "out", "exposure", f"{index}.png"), "rgb")
    f = {"sem": sem, "inst": inst, "depth": depth, "rgb": rgb, "where": where, "notes": notes,
         "runs": {"flat": f"{variant}/{tour}/{flat}",
                  "colour": None if colour is None else f"{variant}/{tour}/colour-{colour}"},
         "t": rec.get("t"), "pose": rec.get("pose"), "draw": rec.get("draw")}
    return _check_shapes(f, f"{where} sample {index}")


# ---------------------------------------------------------------------------------------------------- one frame pair

def _arrays(f: dict, name: str) -> tuple:
    """(sem, inst, depth) of frame f as arrays; ValueError naming the frame for a wrong type or shape."""
    sem, inst, depth = (np.asarray(f[k]) for k in ("sem", "inst", "depth"))
    if sem.ndim != 2 or sem.dtype != np.uint8:
        raise ValueError(f"frame {name}: sem must be a 2-D uint8 array, not {sem.dtype} of shape {sem.shape}")
    if inst.shape != sem.shape or inst.dtype.kind not in "ui":
        raise ValueError(f"frame {name}: inst must be an integer array of shape {sem.shape}, not {inst.dtype} of "
                         f"shape {inst.shape}")
    if depth.shape != sem.shape:
        raise ValueError(f"frame {name}: depth has shape {depth.shape}, sem {sem.shape}")
    return sem, inst, depth


def edge_mask(inst, sem) -> np.ndarray:
    """The label edges of a frame: True where another pixel of the 3 x 3 neighbourhood has another instance value or
    another class; neighbours outside the image are ignored. This is boundary_mask(inst, sem, 1) of
    scripts/isaac/compare.py. ValueError unless inst and sem are 2-D arrays of one shape."""
    inst, sem = np.asarray(inst), np.asarray(sem)
    if inst.ndim != 2 or inst.shape != sem.shape:
        raise ValueError(f"inst {inst.shape} and sem {sem.shape} must be 2-D maps of one shape")
    rows, cols = inst.shape
    edge = np.zeros(inst.shape, bool)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):   # each neighbour pair once; both of a differing pair are marked
        p = (slice(0, rows - dy), slice(max(0, -dx), cols - max(0, dx)))
        q = (slice(dy, rows), slice(max(0, dx), cols - max(0, -dx)))
        differ = (inst[p] != inst[q]) | (sem[p] != sem[q])
        edge[p] |= differ
        edge[q] |= differ
    return edge


def kept_mask(a: dict, b: dict) -> np.ndarray:
    """The kept pixels of frames a and b: neither class sky and no label edge (edge_mask) in either map."""
    sa, ia, _ = _arrays(a, "a")
    sb, ib, _ = _arrays(b, "b")
    if sa.shape != sb.shape:
        raise ValueError(f"the frames differ in shape: {sa.shape} and {sb.shape}")
    return (sa != SKY) & (sb != SKY) & ~edge_mask(ia, sa) & ~edge_mask(ib, sb)


def depth_mm(depth) -> np.ndarray:
    """float64 millimetres of a depth map, NaN where it holds no depth. A uint16 map is millimetres (a decoded
    depth.png: 0 no hit, DEPTH_SATURATED_MM beyond its range); a float map is metres (no hit: not finite or not above
    0). ValueError for any other type."""
    d = np.asarray(depth)
    if d.dtype == np.uint16:
        out = d.astype(np.float64)
        out[(d == 0) | (d == DEPTH_SATURATED_MM)] = np.nan
        return out
    if d.dtype.kind == "f":
        out = d.astype(np.float64) * 1000.0
        out[~(np.isfinite(out) & (out > 0))] = np.nan
        return out
    raise ValueError(f"a depth map is float metres or uint16 millimetres, not {d.dtype}")


def compare_frame(a: dict, b: dict) -> dict:
    """{kept, class_agree, kept_without_site, class_agree_without_site, inst_found, instances, depth_median_mm,
    depth_pixels} of frames a and b (module docstring). class_agree_without_site is the class agreement over the
    kept_without_site kept pixels where neither map shows a class of SITE. instances counts the instances of a with at
    least INST_MIN_PIXELS kept pixels (inst_found's denominator) and depth_pixels the kept pixels where both depths are
    valid (depth_median_mm's sample); a share or median without a pixel or instance to count is None."""
    kept = kept_mask(a, b)
    sa, ia, da = _arrays(a, "a")
    sb, ib, db = _arrays(b, "b")
    n = int(np.count_nonzero(kept))
    out = {"kept": n, "class_agree": None, "kept_without_site": 0, "class_agree_without_site": None,
           "inst_found": None, "instances": 0, "depth_median_mm": None, "depth_pixels": 0}
    if n == 0:
        return out
    ka, kb = sa[kept], sb[kept]
    out["class_agree"] = float(np.count_nonzero(ka == kb) / n)
    rest = ~np.isin(ka, SITE) & ~np.isin(kb, SITE)
    out["kept_without_site"] = int(np.count_nonzero(rest))
    if out["kept_without_site"]:
        out["class_agree_without_site"] = float(np.count_nonzero(ka[rest] == kb[rest]) / out["kept_without_site"])
    seen = []
    for inst in (ia, ib):
        ids, counts = np.unique(inst[kept], return_counts=True)
        seen.append({int(i) for i in ids[(counts >= INST_MIN_PIXELS) & (ids != 0)]})
    out["instances"] = len(seen[0])
    if seen[0]:
        out["inst_found"] = len(seen[0] & seen[1]) / len(seen[0])
    ma, mb = depth_mm(da)[kept], depth_mm(db)[kept]
    valid = ~np.isnan(ma) & ~np.isnan(mb)
    out["depth_pixels"] = int(np.count_nonzero(valid))
    if out["depth_pixels"]:
        out["depth_median_mm"] = float(np.median(np.abs(ma[valid] - mb[valid])))
    return out


# ---------------------------------------------------------------- one frame with and without site content

def _two_variants(site: dict, nosite: dict) -> tuple:
    """(sem, inst, depth) of a simulator's render of a frame with site content (site) and of its render without it
    (nosite), each checked by _arrays; ValueError for renders of another shape."""
    a, b = _arrays(site, "with site content"), _arrays(nosite, "without site content")
    if a[0].shape != b[0].shape:
        raise ValueError(f"the renders with and without site content differ in shape: {a[0].shape} and {b[0].shape}")
    return a, b


def depth_differs(a, b) -> np.ndarray:
    """True where two depth maps of one shape differ: their values when both are integer maps (decoded depth.png
    millimetres), else their millimetres by depth_mm, where a pixel with a depth in one map only differs too."""
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype.kind in "ui" and b.dtype.kind in "ui":
        return a.astype(np.int64) != b.astype(np.int64)
    ma, mb = depth_mm(a), depth_mm(b)
    na, nb = np.isnan(ma), np.isnan(mb)
    return (na != nb) | (~na & ~nb & (ma != mb))


def rule_a(site: dict, nosite: dict) -> dict:
    """Design 5.12's rule (a) on a simulator's render nosite of a frame without site content, against its render site
    with it: nosite holds no pixel of a class of SITE (material 11, worker 12) and no site instance value, an instance
    value that a pixel of a class of SITE holds in site (0 left out). {"met", "class_pixels" (nosite's pixels of a
    class of SITE), "value_pixels" (nosite's pixels with a site instance value), "site_values" (how many site instance
    values site holds), "values_left" (the site instance values that nosite holds, ascending)}. The rule's proof of
    the variant is checked when nosite is loaded (sim25d_proof, browser_proof, isaac_proof). ValueError for renders of
    another shape."""
    (ss, si, _), (ns, ni, _) = _two_variants(site, nosite)
    values = np.unique(si[np.isin(ss, SITE)])
    values = values[values != 0]
    holds = np.isin(ni, values)
    class_pixels, value_pixels = int(np.count_nonzero(np.isin(ns, SITE))), int(np.count_nonzero(holds))
    return {"met": class_pixels == 0 and value_pixels == 0, "class_pixels": class_pixels, "value_pixels": value_pixels,
            "site_values": int(values.size), "values_left": [int(v) for v in np.unique(ni[holds])]}


RULE_B_CLASS_SHARE = 1e-4        # rule (b)'s class tolerance, a share of the frame's pixels (14 Dec 2026)


def rule_b(site: dict, nosite: dict) -> dict:
    """Design 5.12's rule (b): outside the pixels that site content covers in site (its pixels of a class of SITE), the
    class, the instance value and the depth of nosite equal site's exactly (depth_differs). {"met", "outside" (the
    pixels outside site content), "class_differs", "inst_differs", "depth_differs" (the pixels outside site content
    where each differs)}. ValueError for renders of another shape."""
    (ss, si, sd), (ns, ni, nd) = _two_variants(site, nosite)
    outside = ~np.isin(ss, SITE)
    counts = {name: int(np.count_nonzero(differs & outside)) for name, differs in (
        ("class_differs", ss != ns), ("inst_differs", si.astype(np.int64) != ni.astype(np.int64)),
        ("depth_differs", depth_differs(sd, nd)))}
    # the user's decision of 14 Dec 2026: class and depth decide; instances are reported
    # (14 Dec 2026): depth exactly, class within 0.01 % of the frame's pixels
    met = not counts["depth_differs"] and counts["class_differs"] <= int(RULE_B_CLASS_SHARE * ss.size)
    return {"met": met, "outside": int(np.count_nonzero(outside)), **counts}


def site_effect(site: dict, nosite: dict) -> dict:
    """The effect of site content on a simulator's render of a frame: {"pixels" (the frame's), "site_pixels" (site's
    pixels of a class of SITE), "site_share" (site_pixels over pixels), "class_changed" and "depth_changed" (the pixels
    whose class, or depth by depth_differs, differs between site and nosite), "changed" (the pixels whose class or depth
    differs, each counted once) and "share" (changed over pixels)}. ValueError for renders of another shape."""
    (ss, _, sd), (ns, _, nd) = _two_variants(site, nosite)
    pixels, site_pixels = int(ss.size), int(np.count_nonzero(np.isin(ss, SITE)))
    cls, depth = ss != ns, depth_differs(sd, nd)
    changed = int(np.count_nonzero(cls | depth))
    return {"pixels": pixels, "site_pixels": site_pixels, "site_share": site_pixels / pixels,
            "class_changed": int(np.count_nonzero(cls)), "depth_changed": int(np.count_nonzero(depth)),
            "changed": changed, "share": changed / pixels}


# ------------------------------------------------------------------------------------------------- the plan's frames

PLAN_FORMAT = "samedata-plan/1"
REPORT_FORMAT = "samedata-compare/1"
SIMS = ("sim25d", "browser", "isaac")
SIM_TITLES = {"sim25d": "2.5-D", "browser": "Browser", "isaac": "Isaac"}
# the pairs compared; inst_found counts the instances of the first named
PAIRS = (("browser", "sim25d"), ("browser", "isaac"), ("isaac", "sim25d"))
ACCEPT_PAIR = "browser-sim25d"                 # spec 5.5: the 2.5-D copy against the browser
ACCEPT_MIN = 0.99                              # class agreement on kept pixels, in every frame (fixed before results)
PAGE_LEFT_OUT_STOREY = 2                       # frames whose camera stands on this storey index stay off the page
POSE_KEYS = ("x", "y", "z", "h", "yaw_deg", "pitch_deg", "roll_deg")
POSE_TOL = 1e-6                                # m or degrees
THUMB_W = 480                                  # the page's image width in pixels
TOUR_KEY = re.compile(r"([A-Za-z0-9_-]+)-([0-9]{4,})")


def plan_path(name: str) -> str:
    return os.path.join(SAMEDATA_OUT, "plans", _plain(name, "plan") + ".json")


def _isaac_sets(m5_set, variant) -> tuple:
    """(the M5 render set whose renders a comparison reads, the M5 render set of the renders with site content that a
    comparison without site content checks them against) for an M5 set m5_set (None: none, giving (None, None)) and a
    variant of VARIANTS: (m5_set, None) with site content, (<m5_set>_nosite, m5_set) without it. ValueError for a
    variant outside VARIANTS, a set that M5_SET_FILES does not hold, a set without site content (its set and the
    variant name it) and, without site content, a set without a twin <set>_nosite (plain)."""
    variant = _variant(variant)
    if m5_set is None:
        return None, None
    _m5_set(m5_set)
    if m5_set.endswith(NOSITE_SUFFIX):
        raise ValueError(f"the M5 render set {m5_set} holds renders without site content: name its set, "
                         f"{m5_set[:-len(NOSITE_SUFFIX)]}, with the variant nosite")
    if variant == "site":
        return m5_set, None
    if m5_set + NOSITE_SUFFIX not in M5_SET_FILES:
        raise ValueError(f"the M5 render set {m5_set} has no twin without site content")
    return m5_set + NOSITE_SUFFIX, m5_set


def compare_folder(plan: str, m5_set: str | None = None, variant: str = "site") -> str:
    """work/out/samedata/<plan>/compare/, or compare-m5-<set>/ for a comparison with M5's render set m5_set; without
    site content (variant 'nosite') compare-nosite/, or compare-m5-<set>_nosite/. ValueError as _isaac_sets."""
    isaac_set, _ = _isaac_sets(m5_set, variant)
    if isaac_set is None:
        name = "compare" if variant == "site" else "compare-nosite"
    else:
        name = f"compare-m5-{isaac_set}"
    return os.path.join(SAMEDATA_OUT, _plain(plan, "plan"), name)


def read_plan(name: str) -> tuple[dict, str]:
    """(plan, sha256 of its file) of work/out/samedata/plans/<name>.json. ValueError when the file or its .sha256 is
    missing, when the digest in the .sha256 (its first word) is not the file's, when the format is not PLAN_FORMAT or
    when the plan names another name."""
    path = plan_path(name)
    for p in (path, path + ".sha256"):
        if not _isfile(p):
            raise ValueError(f"no {posix(p)}")
    data = _read(path)
    digest = hashlib.sha256(data).hexdigest()
    words = _read(path + ".sha256").decode("ascii", "replace").split()
    if not words or words[0] != digest:
        raise ValueError(f"{posix(path)}: its sha256 {digest} is not the one in its .sha256 file")
    try:
        plan = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"{posix(path)}: not valid JSON ({e})") from None
    if not isinstance(plan, dict) or plan.get("format") != PLAN_FORMAT:
        raise ValueError(f"{posix(path)}: format {plan.get('format') if isinstance(plan, dict) else None!r}, "
                         f"expected {PLAN_FORMAT!r}")
    if plan.get("name") != name:
        raise ValueError(f"{posix(path)} names the plan {plan.get('name')!r}, not {name!r}")
    return plan, digest


def tour_key(key: str) -> tuple[str, int]:
    """(tour, sample index) of a tour sample's plan key '<tour>-<index:04d>'; ValueError otherwise."""
    m = TOUR_KEY.fullmatch(key) if isinstance(key, str) else None
    if m is None:
        raise ValueError(f"{key!r} is not a tour sample's key '<tour>-<index:04d>'")
    return m.group(1), int(m.group(2))


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def plan_frames(plan: dict) -> list[dict]:
    """The plan's frames, checked for what compare.py reads: a plain key held once, source 'dataset' or 'tour' (a
    tour sample's key in tour_key's form), camera_storey an integer or None, draw an index into draws (each a record)
    and a pose whose POSE_KEYS are numbers (h may be None)."""
    frames, draws = plan.get("frames"), plan.get("draws")
    if not isinstance(frames, list) or not frames or not isinstance(draws, list):
        raise ValueError("the plan lists no frames or no draws")
    if not all(isinstance(d, dict) for d in draws):
        raise ValueError("a draw of the plan is not a record")
    seen = set()
    for fr in frames:
        key = _plain(fr.get("key") if isinstance(fr, dict) else None, "a plan frame's key")
        if key in seen:
            raise ValueError(f"the plan lists the key {key} twice")
        seen.add(key)
        if fr.get("source") not in ("dataset", "tour"):
            raise ValueError(f"the plan frame {key} has the source {fr.get('source')!r}")
        if fr["source"] == "tour":
            tour_key(key)
        storey, draw = fr.get("camera_storey"), fr.get("draw")
        if storey is not None and (isinstance(storey, bool) or not isinstance(storey, int)):
            raise ValueError(f"the plan frame {key} has the camera storey {storey!r}")
        if isinstance(draw, bool) or not isinstance(draw, int) or not 0 <= draw < len(draws):
            raise ValueError(f"the plan frame {key} names the draw {draw!r} of {len(draws)}")
        pose = fr.get("pose")
        if not isinstance(pose, dict) or not all(_number(pose.get(k)) or (k == "h" and pose.get(k) is None)
                                                 for k in POSE_KEYS):
            raise ValueError(f"the plan frame {key} has the pose {pose!r}")
    return frames


def browser_plan_problem(dataset: str, name: str, sha: str) -> str | None:
    """None when the browser dataset is absent or its config.json names the plan (replay {table: name, sha256: sha,
    kind: 'plan'}); else the problem in words."""
    root = browser_folder(dataset)
    if not _isdir(root):
        return None
    cfg = os.path.join(root, "config.json")
    if not _isfile(cfg):
        return f"the browser dataset {dataset} has no config.json ({posix(root)})"
    replay = _json(cfg).get("replay")
    want = {"table": name, "sha256": sha, "kind": "plan"}
    if not isinstance(replay, dict) or any(replay.get(k) != v for k, v in want.items()):
        return (f"the browser dataset {dataset} was made from {json.dumps(replay)}, not from the plan {name} "
                f"(sha256 {sha})")
    return None


# ---------------------------------------------------------------------------------------------- comparing a plan

def _pose_problem(got, want) -> str | None:
    """The first pose field that differs between got and want (beyond POSE_TOL, or None against a number)."""
    if not isinstance(got, dict):
        return f"the render records no pose ({got!r})"
    for k in POSE_KEYS:
        a, b = got.get(k), want.get(k)
        if a is None and b is None:
            continue
        if not (_number(a) and _number(b)) or abs(float(a) - float(b)) > POSE_TOL:
            return f"its pose differs from the plan's in {k} ({a!r} against {b!r})"
    return None


def _sim25d_problem(meta: dict, plan: dict, fr: dict, sha: str) -> str | None:
    """What differs between a 2.5-D render's meta.json and the plan, in words: the plan sha256 (sha, the plan file's),
    the frame's key, its draw's key and its pose (camera.pose, beyond POSE_TOL); None when nothing does. A field that
    meta.json lacks differs."""
    draw = plan["draws"][fr["draw"]].get("key")
    problems = [f"its meta.json names the {what} {got!r}, the plan's is {want!r}" for what, got, want in (
        ("plan sha256", meta.get("plan_sha256"), sha), ("key", meta.get("key"), fr["key"]),
        ("draw", meta.get("draw"), draw)) if got != want]
    camera = meta.get("camera")
    pose = _pose_problem(camera.get("pose") if isinstance(camera, dict) else None, fr["pose"])
    return "; ".join(problems + ([pose] if pose else [])) or None


def _m5_problem(meta: dict, key: str, sha: str, set_name: str) -> str | None:
    """What differs between an M5 render's meta.json and the plan, in words: the plan sha256 (plan_sha256 against
    sha, the plan file's), the frame's key (key) and the render set of its folder (set); None when nothing does. A
    field that meta.json lacks differs."""
    problems = [f"its meta.json names the {what} {got!r}, {whose} is {want!r}" for what, got, want, whose in (
        ("plan sha256", meta.get("plan_sha256"), sha, "the plan's"), ("key", meta.get("key"), key, "the plan's"),
        ("set", meta.get("set"), set_name, "its folder's")) if got != want]
    return "; ".join(problems) or None


def _count(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def sim25d_proof(meta: dict) -> str | None:
    """None when a 2.5-D render's meta.json proves that the render has no site content (render25d --site without, M5
    Task 28): "site": false and scene counts without a clutter triangle (scene.by_kind.clutter 0); else what it lacks,
    in words. A render with site content has no "site" field."""
    problems = []
    if "site" not in meta:
        problems.append('its meta.json has no "site" field, as a render with site content')
    elif meta["site"] is not False:
        problems.append(f'its meta.json says "site": {json.dumps(meta["site"])}, not false')
    scene = meta.get("scene")
    by_kind = scene.get("by_kind") if isinstance(scene, dict) else None
    clutter = by_kind.get("clutter") if isinstance(by_kind, dict) else None
    if not _count(clutter):
        problems.append("its meta.json holds no count of clutter triangles (scene.by_kind.clutter)")
    elif clutter != 0:
        problems.append(f"its scene counts show {clutter} clutter triangles, not 0")
    return "; ".join(problems) or None


def browser_proof(config, meta) -> str | None:
    """None when a browser frame proves that it has no site content (M5 Task 29): its dataset's config.json (config,
    None when the dataset has none) says "site": false at the top level, and its meta.json (meta) has replay.site false
    and an instances list in which no instance has the kind 'clutter' (a site item); else what it lacks, in words. A
    run with site content writes no "site" in either."""
    problems = []
    if config is None:
        problems.append("its dataset has no config.json")
    elif not isinstance(config, dict):
        problems.append("its dataset's config.json is not a record")
    elif "site" not in config:
        problems.append('its dataset\'s config.json has no "site" field, as a run with site content')
    elif config["site"] is not False:
        problems.append(f'its dataset\'s config.json says "site": {json.dumps(config["site"])}, not false')
    if not isinstance(meta, dict):
        return "; ".join(problems + ["its meta.json is not a record"])
    replay = meta.get("replay")
    if not isinstance(replay, dict):
        problems.append("its meta.json holds no replay record")
    elif "site" not in replay:
        problems.append('its meta.json\'s replay has no "site" field, as a frame with site content')
    elif replay["site"] is not False:
        problems.append(f"its meta.json's replay.site is {json.dumps(replay['site'])}, not false")
    instances = meta.get("instances")
    if not isinstance(instances, list):
        problems.append("its meta.json holds no instances list, so its site items cannot be counted")
    else:
        items = [str(i.get("id")) for i in instances if isinstance(i, dict) and i.get("kind") == "clutter"]
        if items:
            problems.append(f"its meta.json lists {len(items)} site item{'s' if len(items) > 1 else ''} (instances "
                            f"of kind 'clutter': ids {', '.join(items)})")
    return "; ".join(problems) or None


def isaac_proof(meta: dict, draw) -> str | None:
    """None when an M5 render proves that it has no site content (M5 Task 26): its meta.json names the variant "nosite"
    and, in layers.records.nosite, the record of its draw's no-site layer, {"path": a path that ends in
    layers/nosite/<draw>/nosite.json (render_list.layer_paths), "sha256": 64 hexadecimal digits}; else what it lacks,
    in words. draw is the key of the plan frame's draw."""
    problems = []
    if "variant" not in meta:
        problems.append("its meta.json names no variant, as a render with site content")
    elif meta["variant"] != "nosite":
        problems.append(f'its meta.json names the variant {json.dumps(meta["variant"])}, not "nosite"')
    layers = meta.get("layers")
    records = layers.get("records") if isinstance(layers, dict) else None
    record = records.get("nosite") if isinstance(records, dict) else None
    if not isinstance(record, dict):
        problems.append("its meta.json names no record of the no-site layer (layers.records.nosite)")
    else:
        path, digest = record.get("path"), record.get("sha256")
        if not isinstance(path, str) or path.replace("\\", "/").split("/")[-4:] != ["layers", "nosite", draw,
                                                                                     "nosite.json"]:
            problems.append(f"its no-site layer record {path!r} is not the record of its draw {draw} "
                            f"(layers/nosite/{draw}/nosite.json)")
        if not (isinstance(digest, str) and SHA256.fullmatch(digest)):
            problems.append(f"its no-site layer record names the sha256 {digest!r}, not 64 hexadecimal digits")
    return "; ".join(problems) or None


def _with_site_problem(sim: str, f: dict, config) -> str | None:
    """What a render that stands for the frame with site content records of the variant without it, in words; None
    when it records nothing of it (as a render with site content, where a missing field means with site content): a
    2.5-D meta.json's "site" other than true, the browser dataset's config.json (config) "site" or the frame
    meta.json's replay.site other than true, and an M5 meta.json's variant other than "site"."""
    meta = f.get("meta") if isinstance(f.get("meta"), dict) else {}
    said = []
    if sim == "sim25d" and "site" in meta and meta["site"] is not True:
        said.append(f'its meta.json says "site": {json.dumps(meta["site"])}')
    if sim == "browser":
        if isinstance(config, dict) and "site" in config and config["site"] is not True:
            said.append(f'its dataset\'s config.json says "site": {json.dumps(config["site"])}')
        replay = meta.get("replay")
        if isinstance(replay, dict) and "site" in replay and replay["site"] is not True:
            said.append(f"its meta.json's replay.site is {json.dumps(replay['site'])}")
    if sim == "isaac" and "variant" in meta and meta["variant"] != "site":
        said.append(f"its meta.json names the variant {json.dumps(meta['variant'])}")
    return "; ".join(said) or None


def _variant_problem(sim: str, f: dict, side: dict, draw) -> str | None:
    """What the render f of sim lacks for its side of the comparison (_side), in words: a render without site content
    its proof (sim25d_proof, browser_proof, isaac_proof), and a render that stands for the frame with site content
    in a comparison without it the absence of any mark of that variant (_with_site_problem); None otherwise, and
    always in a comparison with site content."""
    if side["variant"] == "nosite":
        if sim == "sim25d":
            problem = sim25d_proof(f["meta"])
        elif sim == "browser":
            problem = browser_proof(side["config"], f["meta"])
        else:
            problem = isaac_proof(f["meta"], draw)
        return None if problem is None else f"no proof that it has no site content: {problem}"
    if side["reference"]:
        problem = _with_site_problem(sim, f, side["config"])
        return None if problem is None else ("it cannot stand for the frame with site content, since it records the "
                                             f"variant without it: {problem}")
    return None


def _side(dataset: str, m5_set: str | None, variant: str, reference: bool = False) -> dict:
    """What one side of a comparison reads its renders from: {"variant" (the 2.5-D folder and the checks of
    _variant_problem), "reference" (True for the renders with site content that a comparison without it checks
    against), "dataset", "index" (browser_index of the dataset, None when it has no frames), "browser_missing" (why),
    "config" (the dataset's config.json, read only for the variant's checks; None without one), "m5_set"}."""
    try:
        index, browser_missing = browser_index(dataset), None
    except Missing as e:
        index, browser_missing = None, str(e)
    config = None
    if variant == "nosite" or reference:
        path = os.path.join(browser_folder(dataset), "config.json")
        if _isfile(path):
            config = _json(path)
    return {"variant": variant, "reference": reference, "dataset": dataset, "index": index,
            "browser_missing": browser_missing, "config": config, "m5_set": m5_set}


def _load(sim: str, name: str, plan: dict, fr: dict, sha: str, side: dict) -> dict:
    """The render of plan frame fr by sim from one side of the comparison (_side), checked against the plan where the
    render records it: the 2.5-D render's meta.json (_sim25d_problem), the browser frame's pose, and the tour sample's
    pose and draw in Isaac's flat run (_isaac_m3_m4). With an M5 render set (side's m5_set) the Isaac render is M5's
    encoded frame of that set, whose meta.json is checked (_m5_problem). The render is then checked for its side's
    variant (_variant_problem); an M5 render without site content keeps its no-site layer record as nosite_record.
    Without an M5 set, a side without site content, or one that stands for the frame with site content, has no Isaac
    render (Missing)."""
    key = fr["key"]
    if sim == "sim25d":
        f = load_sim25d(name, key, side["variant"])
        what, problem = f"the 2.5-D render {f['where']}", _sim25d_problem(f["meta"], plan, fr, sha)
    elif sim == "browser":
        if side["index"] is None:
            raise Missing(side["browser_missing"])
        f = load_browser(side["dataset"], key, side["index"])
        what = f"the browser frame {f['where']}"
        problem = None if f["pose"] is None else _pose_problem(f["pose"], fr["pose"])
    elif side["m5_set"] is not None:
        f = load_isaac_m5(name, side["m5_set"], key)
        what, problem = f"the M5 render {f['where']}", _m5_problem(f["meta"], key, sha, side["m5_set"])
    elif side["variant"] == "nosite" or side["reference"]:
        raise Missing(ISAAC_NOSITE_MISSING)
    else:
        return _isaac_m3_m4(plan, fr)
    problem = problem or _variant_problem(sim, f, side, plan["draws"][fr["draw"]].get("key"))
    if problem:
        raise ValueError(f"{what}: {problem}")
    if sim == "isaac" and side["variant"] == "nosite":
        record = f["meta"]["layers"]["records"]["nosite"]
        f["nosite_record"] = {"path": record["path"], "sha256": record["sha256"]}
    return f


def _isaac_m3_m4(plan: dict, fr: dict) -> dict:
    """Isaac's render of plan frame fr without an M5 set: the tour sample of M4's runs, whose pose and draw must be the
    plan's, or M3's encoded frame of a dataset frame (Missing when the plan's dataset is not the one M3 rendered)."""
    key = fr["key"]
    if fr["source"] == "tour":
        f = load_isaac_tour(*tour_key(key))
        problem = _pose_problem(f["pose"], fr["pose"])
        draw = plan["draws"][fr["draw"]].get("key")
        if problem is None and f["draw"] != draw:
            problem = f"it was rendered from the draw {f['draw']!r}, the plan names {draw!r}"
        if problem:
            raise ValueError(f"the Isaac run {f['runs']['flat']} sample {tour_key(key)[1]}: {problem}")
        return f
    if plan.get("dataset") != M3_DATASET:
        raise Missing(f"Isaac (M3): M3 rendered frames of {M3_DATASET} only, and the plan's dataset is "
                      f"{plan.get('dataset')}")
    return load_isaac_m3(key)


def _output(f: dict) -> dict:
    out = {"where": f["where"], "notes": list(f["notes"])}
    for k in ("runs", "t", "label_rule", "code", "nosite_record"):
        if k in f:
            out[k] = f[k]
    return out


def _load_frame(name: str, plan: dict, fr: dict, sha: str, side: dict) -> tuple[dict, dict]:
    """(loaded, outputs) of plan frame fr's renders by the three simulators from one side of the comparison (_side):
    {sim: the render} for the renders that loaded and passed their checks (_load), and {sim: _output of the render,
    {"missing": why} or {"invalid": why}}."""
    loaded, outputs = {}, {}
    for sim in SIMS:
        try:
            loaded[sim] = _load(sim, name, plan, fr, sha, side)
            outputs[sim] = _output(loaded[sim])
        except Missing as e:
            outputs[sim] = {"missing": str(e)}
        except ValueError as e:
            outputs[sim] = {"invalid": str(e)}
    return loaded, outputs


def _site_check(site_out: dict, nosite_out: dict, site, nosite) -> tuple[dict, dict]:
    """(rules, effect) of a simulator's renders of one frame with site content (site, its output site_out) and without
    it (nosite, nosite_out): {"a": rule_a, "b": rule_b} and site_effect when both loaded. Otherwise both are
    {"missing": [variants]} for renders that do not exist or are not finished and {"invalid": [variants], "reason":
    their reasons} for renders that failed a check (both keys when it has one of each), or {"invalid": the reason} for
    two renders that cannot be checked against each other (another shape)."""
    outs = {"site": site_out, "nosite": nosite_out}
    absent = [v for v in VARIANTS if "missing" in outs[v]]
    failed = [v for v in VARIANTS if "invalid" in outs[v]]
    if absent or failed:
        out = {"missing": absent} if absent else {}
        if failed:
            out.update(invalid=failed, reason="; ".join(outs[v]["invalid"] for v in failed))
        return out, dict(out)
    try:
        return {"a": rule_a(site, nosite), "b": rule_b(site, nosite)}, site_effect(site, nosite)
    except ValueError as e:                            # renders of another shape
        return {"invalid": str(e)}, {"invalid": str(e)}


def _site_summary(entries: list[dict]) -> dict:
    """Per simulator, of rules (a) and (b): the frames checked, those that fail rule (a) and those that fail rule (b),
    those whose renders were missing or invalid, and met (no frame fails a rule, misses a render or holds an invalid
    one)."""
    out = {}
    for sim in SIMS:
        recs = [(e["key"], e["site_rules"][sim]) for e in entries]
        checked = [(k, r) for k, r in recs if "a" in r]
        s = {"frames": len(checked), "a_failed": [k for k, r in checked if not r["a"]["met"]],
             "b_failed": [k for k, r in checked if not r["b"]["met"]],
             "missing": [k for k, r in recs if "missing" in r], "invalid": [k for k, r in recs if "invalid" in r]}
        s["met"] = not any(s[k] for k in ("a_failed", "b_failed", "missing", "invalid"))
        out[sim] = s
    return out


def _effect_summary(entries: list[dict]) -> dict:
    """Per simulator, of the effect of site content: the frames checked with their share's lowest, median and highest
    value, and the same over the frames whose render with site content shows a pixel of a class of SITE."""
    out = {}
    for sim in SIMS:
        got = [e["effect"][sim] for e in entries if "share" in e["effect"][sim]]
        shown = [g for g in got if g["site_pixels"]]
        out[sim] = {"frames": len(got), "share": _stats(g["share"] for g in got), "frames_with_site": len(shown),
                    "share_with_site": _stats(g["share"] for g in shown)}
    return out


def _stats(values) -> dict | None:
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {"min": min(values), "median": float(np.median(values)), "max": max(values)}


def _summary(entries: list[dict]) -> dict:
    out = {}
    for a, b in PAIRS:
        name = f"{a}-{b}"
        got = [e["pairs"][name] for e in entries if "kept" in e["pairs"][name]]
        out[name] = {"frames": len(got), "missing": [e["key"] for e in entries if "missing" in e["pairs"][name]],
                     "invalid": [e["key"] for e in entries if "invalid" in e["pairs"][name]],
                     **{k: _stats(g[k] for g in got)
                        for k in ("class_agree", "class_agree_without_site", "inst_found", "depth_median_mm")}}
    return out


def _acceptance(entries: list[dict]) -> dict:
    below, missing, invalid = [], [], []
    for e in entries:
        p = e["pairs"][ACCEPT_PAIR]
        if "missing" in p or "invalid" in p:          # a pair with one render of each kind is listed under both
            if "missing" in p:
                missing.append(e["key"])
            if "invalid" in p:
                invalid.append(e["key"])
        elif p["class_agree"] is None or p["class_agree"] < ACCEPT_MIN:
            below.append(e["key"])
    return {"pair": ACCEPT_PAIR, "min_class_agree": ACCEPT_MIN,
            "rule": "class agreement on kept pixels of at least 0.99 for the 2.5-D copy against the browser in "
                    "every frame of the plan", "frames": len(entries), "below": below, "missing": missing,
            "invalid": invalid, "met": not below and not missing and not invalid}


def _jpeg(img: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(img), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("cv2.imencode('.jpg') failed")
    return buf.tobytes()


# the class map's colours (RGB) by class code; codes outside the browser's classes and sky show OTHER_RGB
CLASS_RGB = {0: (140, 110, 80), 1: (170, 170, 170), 2: (230, 159, 0), 3: (0, 114, 178), 4: (86, 180, 233),
             5: (204, 121, 167), 6: (240, 228, 66), 7: (213, 94, 0), 8: (0, 158, 115), 9: (130, 70, 180),
             10: (110, 50, 20), 11: (245, 245, 245), 12: (220, 20, 60), SKY: (30, 30, 50)}
OTHER_RGB = (255, 0, 255)
PALETTE_BGR = np.array([CLASS_RGB.get(c, OTHER_RGB)[::-1] for c in range(256)], np.uint8)


def thumbnails(f: dict) -> dict:
    """{rgb, cls}: JPEG bytes THUMB_W pixels wide of the frame's colour image (None without one; INTER_AREA) and of
    its class map in PALETTE_BGR (INTER_NEAREST)."""
    h, w = f["sem"].shape
    size = (THUMB_W, max(1, round(THUMB_W * h / w)))
    cls = _jpeg(cv2.resize(PALETTE_BGR[f["sem"]], size, interpolation=cv2.INTER_NEAREST), 90)
    rgb = None if f.get("rgb") is None else _jpeg(cv2.resize(f["rgb"], size, interpolation=cv2.INTER_AREA), 85)
    return {"rgb": rgb, "cls": cls}


def _code_sha256() -> str:
    with open(os.path.abspath(__file__), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _pair(outputs: dict, loaded: dict, a: str, b: str) -> dict:
    """The record of the pair (a, b) of one frame: compare_frame of the two renders; else {"missing": [simulators]}
    for renders that do not exist or are not finished and {"invalid": [simulators], "reason": their reasons} for
    renders that exist but failed a check (both keys when the pair has one of each); {"invalid": the reason} when the
    two loaded renders cannot be compared with each other (another size)."""
    absent = [s for s in (a, b) if "missing" in outputs[s]]
    failed = [s for s in (a, b) if "invalid" in outputs[s]]
    if absent or failed:
        out = {"missing": absent} if absent else {}
        if failed:
            out.update(invalid=failed, reason="; ".join(outputs[s]["invalid"] for s in failed))
        return out
    try:
        return compare_frame(loaded[a], loaded[b])
    except ValueError as e:                            # renders of another size or type
        return {"invalid": str(e)}


def _sources(name: str, side: dict) -> dict:
    """The places that one side of a comparison (_side) reads, for the report: its 2.5-D folder, its browser dataset
    and, with an M5 set, M5's encoded folder of that set."""
    out = {"sim25d": posix(os.path.join(SAMEDATA_OUT, name, SIM25D_FOLDERS[side["variant"]])),
           "browser": posix(browser_folder(side["dataset"]))}
    if side["m5_set"] is not None:
        out["isaac_m5"] = posix(os.path.join(M5_ENCODED, name, side["m5_set"]))
    return out


# the rules that a report without site content adds to its rules
NOSITE_RULES = {
    "variant": "renders without site content (design 5.12): the browser's site items (clutter.page_layout), its "
               "material stacks (class 11) and workers (class 12), are left out, and the building and its "
               "construction elements stay",
    "proof": "a render without site content records proof of its variant, else it is invalid: a 2.5-D render's "
             "meta.json says \"site\": false and its scene counts show no clutter triangle (scene.by_kind.clutter 0); "
             "a browser frame's dataset config.json says \"site\": false at the top level, its meta.json's replay.site "
             "is false and its instances hold none of kind 'clutter'; an M5 render's meta.json names the variant "
             "\"nosite\" and, in layers.records.nosite, the record of its draw's no-site layer "
             "(layers/nosite/<draw>/nosite.json) with its sha256",
    "with_site": "each render without site content is checked against the same simulator's render of the frame with "
                 "site content (with_site: the 2.5-D render in sim25d/, the browser frame of the dataset with site "
                 "content and the M5 render of the set itself), which must record nothing of the variant without "
                 "site content",
    "site_rule_a": "rule (a) of design 5.12: the render without site content holds no pixel of class 11 or 12 and no "
                   "site instance value, an instance value that a pixel of class 11 or 12 holds in the render with "
                   "site content (0 left out); its proof is checked when it is read",
    "site_rule_b": "rule (b) of design 5.12: outside the pixels of class 11 or 12 in the render with site content, "
                   "the class, the instance value and the depth of the render without it equal that render's exactly",
    "effect": "the share of a frame's pixels whose class or depth differs between a simulator's renders with and "
              "without site content, each pixel counted once; the summary gives it over every frame checked and over "
              "the frames whose render with site content shows a pixel of class 11 or 12"}


def compare_plan(name: str, plan: dict, sha: str, dataset: str, m5_set: str | None = None,
                 variant: str = "site") -> tuple[dict, dict]:
    """(report, images) of the plan's frames: each simulator's render loaded (a missing or unfinished render and one
    that fails its checks are reported, not raised), compare_frame for each pair of PAIRS whose renders both loaded,
    and for each frame on the page the thumbnails, images {'img/<key>_<sim>_<rgb|cls>.jpg': JPEG bytes}. The Isaac
    renders come from M5's render set m5_set when it is given, else from M3 and M4. With variant 'nosite' the renders
    compared are those without site content (module docstring), each checked for its proof; each entry adds with_site
    (the outputs of the renders with site content: dataset's frames and M5's set m5_set) and, per simulator,
    site_rules and effect (_site_check), and the report adds variant, with_site and the summaries site_rules and
    effect. ValueError as _isaac_sets for m5_set and variant."""
    frames = plan_frames(plan)
    isaac_set, site_set = _isaac_sets(m5_set, variant)
    nosite = variant == "nosite"
    side = _side(nosite_dataset(name) if nosite else dataset, isaac_set, variant)
    ref = _side(dataset, site_set, "site", reference=True) if nosite else None
    entries, images = [], {}
    for fr in frames:
        loaded, outputs = _load_frame(name, plan, fr, sha, side)
        pairs = {f"{a}-{b}": _pair(outputs, loaded, a, b) for a, b in PAIRS}
        entry = {"key": fr["key"], "source": fr["source"], "kind": fr.get("kind"),
                 "camera_storey": fr["camera_storey"], "on_page": fr["camera_storey"] != PAGE_LEFT_OUT_STOREY,
                 "outputs": outputs, "pairs": pairs}
        if nosite:
            site_loaded, site_outputs = _load_frame(name, plan, fr, sha, ref)
            per_sim = {sim: _site_check(site_outputs[sim], outputs[sim], site_loaded.get(sim), loaded.get(sim))
                       for sim in SIMS}
            entry.update(with_site=site_outputs, site_rules={sim: c[0] for sim, c in per_sim.items()},
                         effect={sim: c[1] for sim, c in per_sim.items()})
        if entry["on_page"]:
            entry["images"] = {}
            for sim in (s for s in SIMS if s in loaded):
                names = {}
                for kind, data in thumbnails(loaded[sim]).items():
                    names[kind] = None if data is None else f"img/{fr['key']}_{sim}_{kind}.jpg"
                    if data is not None:
                        images[names[kind]] = data
                entry["images"][sim] = names
        entries.append(entry)
    sources = _sources(name, side)
    sim25d_check = ("a 2.5-D render's meta.json names the plan file's sha256, the frame's key, its draw's key and its "
                    "pose")
    m5_check = ("an M5 render's meta.json names the plan file's sha256 (plan_sha256), the frame's key (key) and the "
                "render set of its folder (set)")
    if isaac_set is None and not nosite:
        sources.update(isaac_m3=posix(M3_ENCODED), isaac_tours=posix(TOUR_RUNS))
        checks = (f"{sim25d_check}; a browser frame's pose, and an Isaac tour sample's pose and draw, equal the "
                  f"plan's (poses within {POSE_TOL} m or degrees)")
    else:
        checks = f"{sim25d_check}; a browser frame's pose equals the plan's (poses within {POSE_TOL} m or degrees)"
        checks += "" if isaac_set is None else f"; {m5_check}"
    if nosite:
        checks += ("; a render without site content records proof of its variant (rules.proof), and a render with "
                   "site content that it is checked against records nothing of that variant (rules.with_site)")
    report = {"format": REPORT_FORMAT, "plan": name, "plan_sha256": sha, "plan_dataset": plan.get("dataset"),
              "browser_dataset": side["dataset"], "isaac_set": isaac_set}
    if nosite:
        report.update(variant="nosite",
                      with_site={"browser_dataset": dataset, "isaac_set": site_set, "sources": _sources(name, ref)})
    report.update({
        "time": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "sources": sources,
        "rules": {
            "kept": "both classes not sky, and at least 1 px from a label edge in either map: no other pixel of the "
                    "3 x 3 neighbourhood has another instance value or another class",
            "class_agree": "the share of kept pixels whose class codes are equal",
            "class_agree_without_site": "the share of kept pixels whose class codes are equal, over the "
                                        "kept_without_site kept pixels where neither map shows class 11 (material) "
                                        "or 12 (worker): Isaac draws this site content as realistic models inside "
                                        "the browser's boxes (approved in M3), and scripts/isaac/compare.py leaves "
                                        "these pixels out; the acceptance does not read it",
            "inst_found": f"the share of the instances of the pair's first simulator with at least {INST_MIN_PIXELS} "
                          "kept pixels that have as many in the second",
            "depth_median_mm": "the median absolute depth difference (mm) on kept pixels where both depths are "
                               "valid: finite, above 0 and, in a depth.png, below 65535",
            "checks": checks,
            "sim25d": "outputs.sim25d of each frame records label_rule, the label rule of the 2.5-D render's "
                      "meta.json (labels.rule, else its labels entry as text), and code, its code hashes",
            "pairs": "a pair records {missing: [simulators]} for renders that do not exist or are not finished, "
                     "{invalid: [simulators], reason} for renders that exist but fail a check or cannot be read "
                     "(both keys when it has one of each), and {invalid: reason} for two renders that cannot be "
                     "compared with each other (another size); the summary and the acceptance list such a frame "
                     "under missing or under invalid",
            "page": f"frames whose camera storey is {PAGE_LEFT_OUT_STOREY} are left out of the page; their numbers "
                    "stay in this report"},
        "frames": entries, "summary": _summary(entries), "acceptance": _acceptance(entries)})
    if nosite:
        report["rules"].update(NOSITE_RULES)
        report.update(site_rules=_site_summary(entries), effect=_effect_summary(entries))
    report.update(code={"compare.py": _code_sha256()},
                  versions={"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__})
    return report, images


# ----------------------------------------------------------------------------------------------------------- page

_CSS = """body{font-family:system-ui,Segoe UI,sans-serif;margin:16px 24px;color:#1d1d1f;background:#fbfbfb}
h1{font-size:22px}h2{font-size:17px;margin:26px 0 4px}p{max-width:1000px}
table.views{border-collapse:collapse}table.views th{font-weight:600;padding:2px 4px}
table.views td{padding:3px;vertical-align:top}table.views img{display:block;width:480px;height:auto}
.miss{box-sizing:border-box;width:480px;min-height:120px;padding:10px;background:#ececec;color:#555;font-size:12px}
table.num{border-collapse:collapse;margin:6px 0 4px;font-size:13px}
table.num th,table.num td{border:1px solid #c8c8c8;padding:2px 8px;text-align:right}
table.num th:first-child,table.num td:first-child{text-align:left}
.legend span{display:inline-block;margin:0 12px 4px 0;font-size:13px}
.sw{display:inline-block;width:12px;height:12px;margin-right:4px;vertical-align:-1px;border:1px solid #888}
.notes{font-size:12px;color:#555}"""


def _share(v) -> str:
    return "-" if v is None else f"{100 * v:.2f} %"


def _mm(v) -> str:
    return "-" if v is None else f"{v:.1f}"


def _pair_title(name: str) -> str:
    a, b = name.split("-")
    return f"{SIM_TITLES[a]} and {SIM_TITLES[b]}"


def _not_compared(p: dict) -> str:
    """Why a pair was not compared, in words: the simulators without a render, and those whose render exists but
    cannot be compared, with the reason."""
    said = []
    if p.get("missing"):
        said.append("No render from " + " or ".join(SIM_TITLES[s] for s in p["missing"]))
    if isinstance(p.get("invalid"), list):
        sims = " and ".join(SIM_TITLES[s] for s in p["invalid"])
        said.append(f"The {sims} render{'s' if len(p['invalid']) > 1 else ''} cannot be compared: {p['reason']}")
    elif "invalid" in p:
        said.append(f"Not compared: {p['invalid']}")
    return ". ".join(said)


def _cell(entry: dict, sim: str, kind: str) -> str:
    out = entry["outputs"][sim]
    src = entry.get("images", {}).get(sim, {}).get(kind)
    if src:
        what = "colour image" if kind == "rgb" else "class map"
        return f'<td><img src="{html.escape(src)}" alt="{SIM_TITLES[sim]} {what}"></td>'
    reason = out.get("missing") or out.get("invalid") or "no colour image"
    return f'<td><div class="miss">{html.escape(reason[:1].upper() + reason[1:])}</div></td>'


VARIANT_TITLES = {"site": "with site content", "nosite": "without site content"}


def _not_checked(r: dict) -> str:
    """Why a simulator's renders of a frame with and without site content were not checked against each other, in
    words: the variants without a render, and those whose render exists but cannot be checked, with the reason."""
    said = []
    if r.get("missing"):
        said.append("No render " + " or ".join(VARIANT_TITLES[v] for v in r["missing"]))
    if isinstance(r.get("invalid"), list):
        names = " and ".join(VARIANT_TITLES[v] for v in r["invalid"])
        said.append(f"The render{'s' if len(r['invalid']) > 1 else ''} {names} cannot be checked: {r['reason']}")
    elif "invalid" in r:
        said.append(f"Not checked: {r['invalid']}")
    return ". ".join(said)


def _nosite_intro(report: dict) -> list[str]:
    """The paragraphs that open the page of a comparison without site content."""
    esc, w = html.escape, report["with_site"]
    refs = [f"the 2.5-D renders of {esc(w['sources']['sim25d'])}",
            f"the browser frames of the dataset {esc(w['browser_dataset'])}"]
    isaac = []
    if report.get("isaac_set") is None:
        isaac = ["<p>Isaac has no render without site content here: M3's encoded frames and M4's tour runs hold site "
                 "content, so Isaac's renders without it come from M5's render sets only.</p>"]
    else:
        refs.append(f"the renders of M5's {esc(w['isaac_set'])} render set ({esc(w['sources']['isaac_m5'])})")
    return [
        "<p>Every render on this page is a render without site content: the browser's site items, its material stacks "
        "(class 11) and workers (class 12), are left out, and the building with its construction elements stays. The "
        f"2.5-D renders come from {esc(report['sources']['sim25d'])} and the browser frames from the dataset "
        f"{esc(report['browser_dataset'])}. Each is checked against the same simulator's render of the frame with site "
        f"content: {', '.join(refs[:-1])} and {refs[-1]}.</p>", *isaac,
        "<p>A render without site content must record proof of its variant, or it is invalid. A 2.5-D render's "
        "meta.json says \"site\": false and its scene counts show no clutter triangle. A browser frame's dataset "
        "config.json says \"site\": false, its meta.json's replay.site is false, and it lists no instance of kind "
        "clutter. An Isaac render's meta.json names the variant nosite and the record of its draw's no-site layer with "
        "its sha256. A render with site content that one is checked against must record nothing of that variant.</p>",
        "<p>Rule (a) asks that a render without site content holds no pixel of class 11 or 12 and no site instance "
        "value, that is no instance value that a pixel of class 11 or 12 holds in the render with site content. Rule "
        "(b) asks that outside the pixels of class 11 or 12 in the render with site content, the class, the instance "
        "value and the depth equal that render's exactly. The effect of site content is the share of a frame's pixels "
        "whose class or depth differs between the two renders. The acceptance below applies unchanged to the renders "
        "without site content. Since such a render holds no pixel of class 11 or 12 where rule (a) is met, the class "
        "agreement without site content in the tables below then equals the class agreement.</p>"]


def _site_tables(report: dict) -> list[str]:
    """The page's summary of rules (a) and (b) and of the effect of site content, per simulator."""
    lines = ["<h2>Rules (a) and (b)</h2>", '<table class="num">',
             "<tr><th>Simulator</th><th>Frames checked</th><th>Frames failing rule (a)</th><th>Frames failing rule "
             "(b)</th><th>Frames with a render missing</th><th>Frames with a render that cannot be checked</th>"
             "<th>Both rules met in every frame</th></tr>"]
    for sim, s in report["site_rules"].items():
        lines.append(f"<tr><td>{SIM_TITLES[sim]}</td><td>{s['frames']}</td><td>{len(s['a_failed'])}</td>"
                     f"<td>{len(s['b_failed'])}</td><td>{len(s['missing'])}</td><td>{len(s['invalid'])}</td>"
                     f"<td>{'yes' if s['met'] else 'no'}</td></tr>")
    lines += ["</table>", "<h2>Effect of site content</h2>",
              "<p>The share of a frame's pixels whose class or depth changes with site content, over every frame "
              "checked and over the frames whose render with site content shows a pixel of class 11 or 12.</p>",
              '<table class="num">', "<tr><th>Simulator</th><th>Frames</th><th>Lowest share</th><th>Median share</th>"
              "<th>Highest share</th><th>Frames with site content</th><th>Median share over them</th><th>Highest "
              "share over them</th></tr>"]
    for sim, s in report["effect"].items():
        a, w = s["share"] or {}, s["share_with_site"] or {}
        lines.append(f"<tr><td>{SIM_TITLES[sim]}</td><td>{s['frames']}</td><td>{_share(a.get('min'))}</td>"
                     f"<td>{_share(a.get('median'))}</td><td>{_share(a.get('max'))}</td>"
                     f"<td>{s['frames_with_site']}</td><td>{_share(w.get('median'))}</td>"
                     f"<td>{_share(w.get('max'))}</td></tr>")
    lines.append("</table>")
    return lines


def _site_frame_table(entry: dict) -> list[str]:
    """The table of a frame's rules (a) and (b) and effect of site content, per simulator."""
    esc = html.escape
    lines = ["<p>Against the renders with site content:</p>", '<table class="num">',
             "<tr><th>Simulator</th><th>Pixels of class 11 or 12 with site content</th><th>Rule (a)</th>"
             "<th>Rule (b)</th><th>Pixels whose class or depth changes</th><th>Share of the frame</th></tr>"]
    for sim in SIMS:
        rules, effect = entry["site_rules"][sim], entry["effect"][sim]
        if "a" not in rules:
            lines.append(f'<tr><td>{SIM_TITLES[sim]}</td><td colspan="5">{esc(_not_checked(rules))}</td></tr>')
            continue
        a, b = rules["a"], rules["b"]
        said_a = "met" if a["met"] else (f"not met: {a['class_pixels']} pixels of class 11 or 12 and "
                                         f"{a['value_pixels']} with a site instance value")
        said_b = "met" if b["met"] else (f"not met: outside site content the class differs in {b['class_differs']}, "
                                         f"the instance value in {b['inst_differs']} and the depth in "
                                         f"{b['depth_differs']} pixels")
        lines.append(f"<tr><td>{SIM_TITLES[sim]}</td><td>{effect['site_pixels']}</td><td>{esc(said_a)}</td>"
                     f"<td>{esc(said_b)}</td><td>{effect['changed']}</td><td>{_share(effect['share'])}</td></tr>")
    lines.append("</table>")
    return lines


def page_html(report: dict) -> str:
    """The page of a report: per frame on the page the three colour images and class maps side by side, with the
    agreement of each pair (without site content also its rules (a) and (b) and effect of site content per simulator,
    with their summary); frames whose camera storey is PAGE_LEFT_OUT_STOREY are left out."""
    esc = html.escape
    shown = [e for e in report["frames"] if e["on_page"]]
    nosite = report.get("variant") == "nosite"
    title = "Same data in three simulators" + (" without site content" if nosite else "")
    acc = report["acceptance"]
    if acc["met"]:
        verdict = "It is met."
    else:
        verdict = (f"It is not met, since {len(acc['below'])} frames fall below it, {len(acc['missing'])} frames "
                   f"lack one of the two renders and {len(acc['invalid'])} frames hold renders that cannot be "
                   "compared.")
    m5 = [] if report.get("isaac_set") is None else [
        f"<p>Isaac's renders come from M5's {esc(report['isaac_set'])} render set "
        f"({esc(report['sources']['isaac_m5'])}), for dataset frames and tour samples alike.</p>"]
    lines = ["<!DOCTYPE html>", '<html lang="en">', "<head>", '<meta charset="utf-8">',
             f"<title>{title}: plan {esc(report['plan'])}</title>",
             f"<style>{_CSS}</style>", "</head>", "<body>", f"<h1>{title}</h1>",
             f"<p>Plan {esc(report['plan'])} (sha256 {esc(report['plan_sha256'][:16])}), base dataset "
             f"{esc(str(report['plan_dataset']))}, browser dataset {esc(report['browser_dataset'])}, written "
             f"{esc(report['time'])}. The page shows {len(shown)} of the plan's {len(report['frames'])} frames. "
             f"Frames whose camera stands on storey {PAGE_LEFT_OUT_STOREY} are left out, and report.json holds the "
             "numbers of every frame.</p>", *m5, *(_nosite_intro(report) if nosite else []),
             "<p>The acceptance rule asks for a class agreement of at least 99 % on kept pixels between the 2.5-D "
             f"copy and the browser in every frame. {esc(verdict)}</p>",
             "<p>Kept pixels are those where neither class is sky and that lie at least 1 px from a label edge in "
             "either map. A label edge separates two instances or two classes, so the border between a part and "
             "the element that holds it counts as one. Isaac draws materials (class 11) and workers (class 12) as "
             "realistic models inside the browser's boxes, as approved in M3, so the class agreement without site "
             "content leaves out the kept pixels where either map shows one of these two classes, as Isaac's own "
             "comparison does. Instances found is the share of the first simulator's "
             f"instances with at least {INST_MIN_PIXELS} kept pixels that have as many in the second. The depth "
             "difference is the "
             "median over kept pixels where both depths are valid.</p>",
             "<h2>Summary</h2>", "<p>The summary covers every frame of the plan.</p>", '<table class="num">',
             "<tr><th>Pair</th><th>Frames</th><th>Lowest class agreement</th><th>Median class agreement</th>"
             "<th>Lowest class agreement without site content</th><th>Median class agreement without site content"
             "</th><th>Lowest share of instances found</th><th>Highest median depth difference (mm)</th></tr>"]
    for name, s in report["summary"].items():
        ca, inst, dep = s["class_agree"] or {}, s["inst_found"] or {}, s["depth_median_mm"] or {}
        ws = s["class_agree_without_site"] or {}
        lines.append(f"<tr><td>{esc(_pair_title(name))}</td><td>{s['frames']}</td><td>{_share(ca.get('min'))}</td>"
                     f"<td>{_share(ca.get('median'))}</td><td>{_share(ws.get('min'))}</td>"
                     f"<td>{_share(ws.get('median'))}</td><td>{_share(inst.get('min'))}</td>"
                     f"<td>{_mm(dep.get('max'))}</td></tr>")
    lines.append("</table>")
    if nosite:
        lines += _site_tables(report)
    legend = "".join(f'<span><i class="sw" style="background:rgb{CLASS_RGB[c]}"></i>{esc(n)}</span>'
                     for c, n in list(enumerate(labels.CLASSES)) + [(SKY, "sky")])
    lines.append(f'<p class="legend">Colours of the class maps {legend}</p>')
    for e in shown:
        storey = "none (drone)" if e["camera_storey"] is None else str(e["camera_storey"])
        runs = e["outputs"]["isaac"].get("runs")
        used = ""
        if runs:
            used = f" Isaac's labels come from the run {runs['flat']}" + (
                f" and its colour image from the run {runs['colour']}." if runs["colour"] else ".")
        lines += ["<section>", f"<h2>{esc(e['key'])}</h2>",
                  f"<p>Source {esc(e['source'])}, kind {esc(str(e['kind']))}, camera storey {esc(storey)}."
                  f"{esc(used)}</p>",
                  '<table class="views">', "<tr>" + "".join(f"<th>{SIM_TITLES[s]}</th>" for s in SIMS) + "</tr>",
                  "<tr>" + "".join(_cell(e, s, "rgb") for s in SIMS) + "</tr>",
                  "<tr>" + "".join(_cell(e, s, "cls") for s in SIMS) + "</tr>", "</table>",
                  '<table class="num">', "<tr><th>Pair</th><th>Kept pixels</th><th>Class agreement</th>"
                  "<th>Kept pixels without site content</th><th>Class agreement without site content</th>"
                  "<th>Instances found</th><th>Median depth difference (mm)</th></tr>"]
        for name, p in e["pairs"].items():
            if "missing" in p or "invalid" in p:
                lines.append(f'<tr><td>{esc(_pair_title(name))}</td><td colspan="6">{esc(_not_compared(p))}</td>'
                             "</tr>")
            else:
                lines.append(f"<tr><td>{esc(_pair_title(name))}</td><td>{p['kept']}</td>"
                             f"<td>{_share(p['class_agree'])}</td><td>{p['kept_without_site']}</td>"
                             f"<td>{_share(p['class_agree_without_site'])}</td><td>{_share(p['inst_found'])} of "
                             f"{p['instances']}</td><td>{_mm(p['depth_median_mm'])}</td></tr>")
        lines.append("</table>")
        if nosite:
            lines += _site_frame_table(e)
        notes = [f"{SIM_TITLES[s]}: {n}" for s in SIMS for n in e["outputs"][s].get("notes", [])]
        if notes:
            lines.append('<p class="notes">' + esc(" ".join(notes)) + "</p>")
        lines.append("</section>")
    lines += ["</body>", "</html>"]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------------------------------------- main

def _exists(path: str) -> bool:
    return _isdir(path) or _isfile(path)


def write_outputs(out: str, report: dict, images: dict, page: str) -> None:
    """Make the folder out new (its parent may exist) and create img/ with the images, report.json and page.html
    last, each file new; SystemExit when out exists. The report is serialised (ValueError for a value JSON cannot
    hold) and every path checked before anything is made."""
    files = [(os.path.join(out, *rel.split("/")), data) for rel, data in images.items()]
    text = json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    files += [(os.path.join(out, "report.json"), text.encode("utf-8")),
              (os.path.join(out, "page.html"), page.encode("utf-8"))]
    for path, _ in files:
        check_write(path)
    check_write(out)
    IO.make_parents(os.path.dirname(out))
    try:
        IO.make_folder(out)
    except FileExistsError:
        raise SystemExit(f"{posix(out)} exists already: rename it to keep it, then run again") from None
    if images:
        IO.make_folder(check_write(os.path.join(out, "img")))
    for path, data in files:
        IO.write_new(path, data)


def isaac_option(text: str) -> str:
    """The M5 render set of an --isaac value 'm5:<set>' whose set M5_SET_FILES holds with site content (a set whose
    name does not end in _nosite: with --variant nosite its twin without site content is read); argparse.
    ArgumentTypeError otherwise."""
    kind, _, set_name = text.partition(":")
    named = [s for s in M5_SET_FILES if not s.endswith(NOSITE_SUFFIX)]
    if kind != "m5" or set_name not in named:
        hint = ""
        if kind == "m5" and set_name in M5_SET_FILES:
            hint = (f"; {set_name} holds renders without site content, which --variant nosite --isaac "
                    f"m5:{set_name[:-len(NOSITE_SUFFIX)]} compares")
        raise argparse.ArgumentTypeError(f"{text!r} is not m5:<set> with a set of {', '.join(named)}{hint}")
    return set_name


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Compare the 2.5-D, browser and Isaac renders of a shared plan.")
    ap.add_argument("--plan", required=True, help="the plan's name (work/out/samedata/plans/<name>.json)")
    ap.add_argument("--dataset", required=True, help="the browser copy's dataset of the plan, with site content "
                                                     "(work/out/samedata/browser/<name>/)")
    ap.add_argument("--isaac", type=isaac_option, default=None, metavar="m5:<set>",
                    help="take Isaac's renders from M5's encoded render set (m5:varied, m5:single, m5:even or "
                         "m5:plain) and write compare-m5-<set>/, with --variant nosite from its twin without site "
                         "content (<set>_nosite) into compare-m5-<set>_nosite/; without it they come from M3's encoded "
                         "frames and M4's tour runs and compare/ (with --variant nosite compare-nosite/, without Isaac "
                         "renders) is written")
    ap.add_argument("--variant", choices=VARIANTS, default="site",
                    help="site: the renders with site content, as before (the default); nosite: the renders without "
                         "it (sim25d_nosite, the browser dataset <plan>_nosite and M5's <set>_nosite), each checked "
                         "for its proof, by rules (a) and (b) and for the effect of site content against the renders "
                         "with it (sim25d, --dataset and M5's <set>)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Compare a plan's renders and write report.json and page.html with img/ under work/out/samedata/<plan>/compare/,
    or compare-m5-<set>/ with --isaac m5:<set>, and compare-nosite/ or compare-m5-<set>_nosite/ with --variant nosite,
    which must not exist. SystemExit, before anything is written, for an existing compare folder, a plan that fails
    read_plan or plan_frames, a browser dataset made from another plan, an --isaac value other than m5:<set> with a
    set with site content, a variant outside VARIANTS and, with --variant nosite, the plain set, a browser run
    without site content (<plan>_nosite) made from another plan, or <plan>_nosite given as --dataset."""
    args = parse_args(argv)
    nosite = args.variant == "nosite"
    try:
        out = compare_folder(args.plan, args.isaac, args.variant)
        _plain(args.dataset, "dataset")
        if _exists(out):
            raise SystemExit(f"{posix(out)} exists already: rename it to keep it, then run again")
        plan, sha = read_plan(args.plan)
        problem = browser_plan_problem(args.dataset, args.plan, sha)
        if problem:
            raise SystemExit(problem)
        if nosite and args.dataset == nosite_dataset(args.plan):
            raise SystemExit(f"--dataset names {args.dataset}, the browser's run without site content; give the plan's "
                             "browser dataset with site content, against which the renders without it are checked")
        problem = browser_plan_problem(nosite_dataset(args.plan), args.plan, sha) if nosite else None
        if problem:
            raise SystemExit(problem)
        report, images = compare_plan(args.plan, plan, sha, args.dataset, args.isaac, args.variant)
    except ValueError as e:
        raise SystemExit(f"compare.py: {e}") from None
    write_outputs(out, report, images, page_html(report))
    print(f"wrote {posix(os.path.join(out, 'report.json'))}, page.html and {len(images)} images")
    if report["isaac_set"] is not None:
        print(f"  Isaac's renders: M5's {report['isaac_set']} render set ({report['sources']['isaac_m5']})")
    for name, s in report["summary"].items():
        ca = s["class_agree"] or {}
        print(f"  {name}: {s['frames']} frames, class agreement lowest {_share(ca.get('min'))}, "
              f"median {_share(ca.get('median'))}")
    acc = report["acceptance"]
    print(f"  acceptance ({acc['pair']} >= {acc['min_class_agree']} in every frame): "
          f"{'met' if acc['met'] else 'not met'}; below {acc['below']}, missing {acc['missing']}, "
          f"invalid {acc['invalid']}")
    if nosite:
        w = report["with_site"]
        print(f"  without site content, checked against {w['sources']['sim25d']}, the browser dataset "
              f"{w['browser_dataset']}" + ("" if w["isaac_set"] is None else f" and M5's {w['isaac_set']} render set"))
        for sim, s in report["site_rules"].items():
            print(f"  rules (a) and (b), {SIM_TITLES[sim]}: {'met' if s['met'] else 'not met'}; rule (a) failed "
                  f"{s['a_failed']}, rule (b) failed {s['b_failed']}, missing {s['missing']}, invalid {s['invalid']}")
        for sim, s in report["effect"].items():
            every, shown = s["share"] or {}, s["share_with_site"] or {}
            print(f"  effect of site content, {SIM_TITLES[sim]}: {s['frames']} frames, share median "
                  f"{_share(every.get('median'))}, highest {_share(every.get('max'))}; {s['frames_with_site']} frames "
                  f"with site content, median {_share(shown.get('median'))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
