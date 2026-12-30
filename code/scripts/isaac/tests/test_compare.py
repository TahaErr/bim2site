"""The comparison of Isaac Sim's frames with the browser's (compare), as M2 Task 9 and M3 Tasks 16 and 17 changed it.

The frame-level tests of M1 come first (the brief's, the lead's amendment and the final fix wave), then M2's: the
kept classes, the panels' tiers by host, the clutter, where an encoded frame comes from (its files, the manifests of
its draw and the raw render), the base named by each draw manifest, the regression against M2's report (in place of
M1's) and the comparison with an earlier report. Then M3's: the site content left out of both renders, the alignment
limit, the stage manifests' scene_draw and the sha256 of frames.json in the raw records, --draws, the site fields that
--against compares, and the box check of the site items (fill, presence, the browser's test, the window of a box).
Every frame is synthetic, 100 x 100 pixels unless a test says otherwise, and every file goes to pytest's tmp_path.
"""
import copy
import hashlib
import json
import os

import cv2
import numpy as np
import pytest

import compare as K
import encode as E
import labels as L
import paths as P
from conftest import NEEDS_SCENE, import_closure

SLAB, COLUMN, WALL, BEAM = 101, 202, 303, 404       # inst values (element id + 1) of the synthetic elements
# the synthetic base manifest's elements: the hosts of the panels by the role of their id
ELEMENTS = [{"id": SLAB - 1, "path": "/World/Building/Storey_0/E0100", "role": "slab"},
            {"id": COLUMN - 1, "path": "/World/Building/Storey_0/E0201", "role": "column"},
            {"id": WALL - 1, "path": "/World/Building/Storey_0/E0302", "role": "wall"},
            {"id": BEAM - 1, "path": "/World/Building/Storey_0/E0403", "role": "beam"}]
RENDER_CODE = {"render_frames.py": "1" * 16, "isaac_app.py": "2" * 16, "frame_ref.py": "3" * 16, "camera.py": "4" * 16,
               "paths.py": "5" * 16}
ISAAC_BUILD = "6.2.0-rc.14+test"
OTHER_BUILD = "6.2.0-rc.15+test"                    # another Isaac Sim build
POSE = {"x": 1.0, "y": 2.0, "z": 3.0, "h": 1.5, "yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0}
EXPOSURE = 0.9                                      # each synthetic record's exposure (frames.json)
SUN = {"sun_elevation": 40.0, "sun_azimuth": 200.0}   # each synthetic draw's sun (the stage manifests' scene_draw)
# each synthetic draw's scene_draw, which its frames.json records and its stage manifests hold alike (pipeline-1)
SCENE_DRAW = {"seeds": {"geometry": 1, "plywood": 1, "clutter": 2}, **SUN}
DROP = "<drop>"                                     # an override value that removes the key from a raw record
# M3 Task 18 (minor 245): render_frames' rule of the two compared HDR captures, which meta.json's hdr_repeat records
HDR_RULE = {"rtol": 0.01, "atol": 0.002, "allowed_share": 0.0001}


def repeat(pixels, max_abs, outside, **rule):
    """meta.json's hdr_repeat of a 100 x 100 frame: the pixels where the two compared HDR captures differ, the largest
    difference, the pixels outside the tolerance, their share of the frame (M3 Task 18) and HDR_RULE, whose values
    rule replaces."""
    return {"pixels": pixels, "max_abs": max_abs, "outside": outside, "share_outside": outside / 10000,
            **dict(HDR_RULE, **rule)}
_COLOUR = {255: (235, 206, 135), 0: (74, 107, 139), 1: (177, 164, 154), 2: (124, 101, 85), 3: (59, 163, 224),
           4: (42, 83, 180), 11: (181, 138, 240)}   # BGR of a few classes for the synthetic rgb


def colour_of(sem):
    """A BGR image with one colour per class code of sem (_COLOUR, grey for the rest)."""
    lut = np.full((256, 3), 128, np.uint8)
    for code, bgr in _COLOUR.items():
        lut[code] = bgr
    return lut[sem]


def synthetic_frame():
    """100 x 100 arrays sem, inst, depth (uint16 mm), depth_m (float32, depth / 1000) and rgb (BGR): sky on rows 0-9,
    the slab band (inst SLAB) on rows 10-19, then on rows 20-79 ground at columns 0-29, the column (inst COLUMN) at
    columns 30-69 and the wall (inst WALL) at columns 70-99, and ground on rows 80-99. Depths: slab 4000, column 5000,
    wall 6000, ground 8000 and sky 0 mm."""
    sem = np.zeros((100, 100), np.uint8)
    inst = np.zeros((100, 100), np.uint16)
    depth = np.full((100, 100), 8000, np.uint16)
    for region, code, value, mm in ((np.s_[0:10, :], 255, 0, 0), (np.s_[10:20, :], 1, SLAB, 4000),
                                    (np.s_[20:80, 30:70], 3, COLUMN, 5000), (np.s_[20:80, 70:100], 4, WALL, 6000)):
        sem[region], inst[region], depth[region] = code, value, mm
    return {"sem": sem, "inst": inst, "depth": depth, "depth_m": (depth / 1000).astype(np.float32),
            "rgb": colour_of(sem)}


def black_hdr(shape):
    """Isaac Sim's kept HDR (hdr.npy) of a frame of shape (H, W): float16 (H, W, 4), red, green and blue 0 and alpha
    1, as the rgb product's black background reads."""
    hdr = np.zeros(tuple(shape) + (4,), np.float16)
    hdr[..., 3] = 1.0
    return hdr


def shift_column_edge(frame, n):
    """Move the column's left edge n pixels to the left: columns 30 - n to 29 of rows 20-79 take the column's class,
    instance, depth and colour."""
    for name in ("sem", "inst", "depth", "depth_m", "rgb"):
        frame[name][20:80, 30 - n:30] = frame[name][20:80, 30:31]


def ramp_frame(z0, m):
    """100 x 100 pixels of one column (inst COLUMN, sem 3) whose 1/depth falls linearly along u (the pixel column), so
    that K.DEPTH_SCALE x |d(1/z)/du| = m, with the depth z0 (m) at u = 50; depth in mm (rounded) and depth_m in
    metres (float32)."""
    u = np.arange(100, dtype=np.float64)
    z = np.tile(1.0 / (1.0 / z0 - m / K.DEPTH_SCALE * (u - 50)), (100, 1))
    sem = np.full((100, 100), 3, np.uint8)
    return {"sem": sem, "inst": np.full((100, 100), COLUMN, np.uint16),
            "depth": np.round(z * 1000).astype(np.uint16), "depth_m": z.astype(np.float32), "rgb": colour_of(sem)}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path) -> str:
    with open(path, "rb") as f:
        return sha(f.read())


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    """obj as JSON in the file path, its folder made when missing; returns path as a string."""
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    return str(path)


def posix(path):
    return str(path).replace("\\", "/")


def draw_of(key):
    """The key of a frame's scene draw: "c052_f0048" is in "c052_d09"."""
    return f"{key[:4]}_d{int(key[6:]) // 5:02d}"


def synthetic_record(folder, corrupt, frame=None, key="c000_f0000", mode="target"):
    """Write the browser's four files of frame (synthetic_frame() by default) into folder, made with its parents:
    rgb.jpg (cv2's JPEG), sem.png, inst.png and depth.png. Returns the frame's frames.json record (frame_ref's keys,
    M2's draw and the exposure EXPOSURE among them) with each file's absolute path and sha256; the sha256 of the file
    named corrupt is wrong (None: all are right)."""
    frame = synthetic_frame() if frame is None else frame
    folder = str(folder)
    os.makedirs(folder, exist_ok=True)
    data = {"rgb.jpg": cv2.imencode(".jpg", frame["rgb"])[1].tobytes(), "sem.png": E.png_bytes(frame["sem"]),
            "inst.png": E.png_bytes(frame["inst"]), "depth.png": E.png_bytes(frame["depth"])}
    files = {}
    for name, content in data.items():
        path = os.path.join(folder, name)
        with open(path, "wb") as f:
            f.write(content)
        files[name] = [path, "0" * 64 if name == corrupt else sha(content)]
    combo, number = key.split("_")
    return {"dataset": "synth", "combo": int(combo[1:]), "frame": int(number[1:]), "key": key, "mode": mode,
            "pose": dict(POSE), "files": files, "clutter_pixels": 0, "element_pixels": 0, "draw": draw_of(key),
            "exposure": EXPOSURE, "scene_draw": copy.deepcopy(SCENE_DRAW)}


def stage_manifest(name, draw, flavour):
    return os.path.join(P.ISX_OUT, "m3", "carryover", "stages", name, draw, flavour, "manifest.json")


def isaac_folder(name, key):
    return os.path.join(P.ISX_OUT, "m3", "carryover", "encoded", name, key)


def raw_folder(name, key):
    return os.path.join(P.ISX_OUT, "m3", "carryover", "raw", name, key)


def write_stages(name, draw, base, code=None, deck_hosts=None, site=None):
    """The inset and flat stage manifests of the draw in ISX_OUT/m3/carryover/stages/<name>/<draw>/, as draw_usd.py
    writes them (the fields that compare and encode read): dataset, draw, flavour, the base entry naming the base
    manifest base with its sha256, the site entry naming the draw's site.json (written to <draw>/site/site.json: site,
    by default no item and no group) with its sha256, the stage file and its sha256 ("a" * 64 inset, "b" * 64 flat), the
    draw's scene_draw SCENE_DRAW, an empty path_value, the code hashes code (by default today's hash of look.py, whose
    light the stage was drawn with) and deck_hosts ({str(id): role} of the deck plywood's hosts, by default none)."""
    site_json = os.path.join(os.path.dirname(os.path.dirname(stage_manifest(name, draw, "inset"))), "site", "site.json")
    write_json(site_json, {"items": [], "groups": {}} if site is None else site)
    for flavour, letter in (("inset", "a"), ("flat", "b")):
        path = stage_manifest(name, draw, flavour)
        write_json(path, {"dataset": name, "draw": draw, "flavour": flavour,
                          "site": {"manifest": posix(site_json), "manifest_sha256": file_sha(site_json)},
                          "base": {"manifest": posix(base), "manifest_sha256": file_sha(base), "usd": "C:/b/scene.usdc",
                                   "usd_sha256": "e" * 64},
                          "usd": posix(os.path.join(os.path.dirname(path), "stage.usdc")), "usd_sha256": letter * 64,
                          "scene_draw": copy.deepcopy(SCENE_DRAW), "deck_hosts": dict(deck_hosts or {}),
                          "path_value": {}, "code": P.code_hashes("look.py") if code is None else code})


def write_raw(folder, rec, name, hdr, frames_sha, over=None):
    """Write a raw render folder as render_frames leaves it, for compare's checks of where a frame comes from: raw.npz,
    labels.json and depth_flat.npy (a few bytes each, which compare only hashes), hdr.npy (the HDR hdr, which compare
    also decodes), meta.json {"key", "draw", "variant": "carryover", "frames_json_sha256": frames_sha (the frames.json
    that the render read), "pose", "usd_sha256" and "manifest_sha256" (those of the draw's inset stage and manifest),
    "isaac_build": ISAAC_BUILD, "code": RENDER_CODE, "versions": {"isaac_build": ISAAC_BUILD}, "settle": {"captures": 1,
    "labels": "kept"}, "hdr_repeat": repeat(0, 0.0, 0)} and flat.json (the same for the flat
    stage, without pose, the top-level isaac_build, settle and hdr_repeat: as in render_frames' flat.json, its build is
    in versions only); over {"meta": {...}, "flat": {...}} replaces fields (DROP removes one). Returns {file name:
    sha256} of the six files."""
    folder = str(folder)
    key = os.path.basename(folder)
    os.makedirs(folder)
    over = over or {}
    data = {"raw.npz": b"inset pass of " + key.encode(), "hdr.npy": P.npy_bytes(hdr),
            "labels.json": b'{"semantic": {}, "instance": {}}', "depth_flat.npy": b"flat pass of " + key.encode()}
    inset_extra = {"pose": rec["pose"], "isaac_build": ISAAC_BUILD, "settle": {"captures": 1, "labels": "kept"},
                   "hdr_repeat": repeat(0, 0.0, 0)}
    for file_name, flavour, extra in (("meta.json", "inset", inset_extra), ("flat.json", "flat", {})):
        manifest = stage_manifest(name, rec["draw"], flavour)
        record = {"key": key, "draw": rec["draw"], "variant": "carryover", "frames_json_sha256": frames_sha, **extra,
                  "usd_sha256": read_json(manifest)["usd_sha256"], "manifest_sha256": file_sha(manifest),
                  "code": RENDER_CODE, "versions": {"isaac_build": ISAAC_BUILD}}
        record.update(over.get(file_name.split(".")[0], {}))
        data[file_name] = json.dumps({k: v for k, v in record.items() if v != DROP}).encode("utf-8")
    for file_name, content in data.items():
        with open(os.path.join(folder, file_name), "wb") as f:
            f.write(content)
    return {file_name: sha(content) for file_name, content in data.items()}


def write_encoded(folder, frame, enc):
    """Write Isaac's encoded files of frame into folder, made with its parents, as encode.encode_render names them:
    sem.png, inst.png, depth.png and rgb.png (encode.png_bytes), depth_m.npy and enc.json holding enc, with "key" (the
    folder's name), "code" (today's code hashes of encode.CODE_FILES) and "files" (the sha256 of the five files)
    added when enc lacks them, as encode_render writes them. Returns folder as a string."""
    folder = str(folder)
    os.makedirs(folder)
    data = {"sem.png": E.png_bytes(frame["sem"]), "inst.png": E.png_bytes(frame["inst"]),
            "depth.png": E.png_bytes(frame["depth"]), "depth_m.npy": P.npy_bytes(frame["depth_m"]),
            "rgb.png": E.png_bytes(frame["rgb"])}
    for name, content in data.items():
        with open(os.path.join(folder, name), "wb") as f:
            f.write(content)
    enc = {"key": os.path.basename(os.path.normpath(folder)), "code": P.code_hashes(*E.CODE_FILES),
           "files": {name: sha(content) for name, content in data.items()}, **enc}
    write_json(os.path.join(folder, "enc.json"), enc)
    return folder


def synthetic_dataset(tmp_path, monkeypatch, name, frames, config=None, listed_as=None, base_dir=None, over=None,
                      m2_frames=(), stage_code=None, deck_hosts=None, site=None):
    """Point P.DATASETS_DIR, P.OUT_DIR and P.ISX_OUT at tmp_path / "datasets", "out" and "isx" and write there the
    dataset name: its config.json (scene SCENE_ID, or config); the base manifest (scene SCENE_ID, ELEMENTS) in
    base_dir, by default OUT_DIR/scenes/SCENE_ID, when it is missing; for each (key, mode, ref, got) of frames the
    browser's files of ref in frames/cNNN/fNNNN (synthetic_record) and the stage manifests of its draw (write_stages,
    once per draw, with the code stage_code[draw], the deck hosts deck_hosts[draw] and the site.json site[draw] when
    they name the draw); then
    OUT_DIR/m3/name/frames.json, whose "dataset" is listed_as when given; then for each frame the raw render folder
    ISX_OUT/m3/carryover/raw/name/key (write_raw, at the record's pose, naming frames.json's sha256, with
    over[key]["meta"] and ["flat"], its hdr.npy got's "hdr" or black with alpha 1) and, unless got is None, Isaac's
    encoded folder of got in ISX_OUT/m3/carryover/encoded/name/key (write_encoded, its enc.json with the key's draw,
    the record's exposure, the draw's sun SUN, the raw files' sha256, the manifests' sha256 and over[key]["enc"]); and
    M2's report OUT_DIR/m2/name/report/report.json holding m2_frames. Returns the frames.json path."""
    monkeypatch.setattr(P, "DATASETS_DIR", str(tmp_path / "datasets"))
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "out"))
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx"))
    over = over or {}
    dataset = tmp_path / "datasets" / name
    write_json(dataset / "config.json", {"scene": P.SCENE_ID} if config is None else config)
    base = os.path.join(str(base_dir or tmp_path / "out" / "scenes" / P.SCENE_ID), "manifest.json")
    if not os.path.exists(base):
        write_json(base, {"scene_id": P.SCENE_ID, "elements": ELEMENTS, "path_value": {}})
    records = []
    for key, mode, ref, got in frames:
        combo, number = key.split("_")
        rec = dict(synthetic_record(dataset / "frames" / combo / number, None, frame=ref, key=key, mode=mode),
                   dataset=name)
        records.append(rec)
        if not os.path.exists(stage_manifest(name, rec["draw"], "inset")):
            write_stages(name, rec["draw"], base, (stage_code or {}).get(rec["draw"]),
                         (deck_hosts or {}).get(rec["draw"]), (site or {}).get(rec["draw"]))
    frames_json = write_json(tmp_path / "out" / "m3" / name / "frames.json",
                             {"dataset": name if listed_as is None else listed_as, "scene": P.SCENE_ID,
                              "config_sha256": "0" * 64, "frames": records})
    for rec, (key, _, ref, got) in zip(records, frames):
        hdr = (got or {}).get("hdr")
        if hdr is None:
            hdr = black_hdr((got or ref)["sem"].shape)
        raw = write_raw(raw_folder(name, key), rec, name, hdr, file_sha(frames_json), over.get(key))
        if got is not None:
            manifests = {"base": file_sha(base), **{flavour: file_sha(stage_manifest(name, rec["draw"], flavour))
                                                    for flavour in ("inset", "flat")}}
            write_encoded(isaac_folder(name, key), got, {"draw": rec["draw"], "exposure": rec["exposure"],
                                                         "sun": dict(SUN), "raw": raw, "manifests": manifests,
                                                         **over.get(key, {}).get("enc", {})})
    write_json(tmp_path / "out" / "m2" / name / "report" / "report.json", {"frames": list(m2_frames)})
    return frames_json


def files_under(folder):
    """{relative path: bytes} of every file under folder."""
    out = {}
    for root, _, names in os.walk(folder):
        for name in names:
            path = os.path.join(root, name)
            with open(path, "rb") as f:
                out[os.path.relpath(path, folder)] = f.read()
    return out


def report_of(tmp_path, name="synth"):
    return read_json(tmp_path / "out" / "m3" / name / "carryover" / "report" / "report.json")


def label_table(md):
    """The lines of report.md's first table, the label and depth table: from its header (line 4) to the blank line
    after it."""
    return md[4:md.index("", 4)]


def no_images_read(monkeypatch):
    monkeypatch.setattr(K, "load_reference", lambda rec: pytest.fail("a browser image was read"))
    monkeypatch.setattr(K, "load_isaac", lambda *args: pytest.fail("an Isaac Sim image was read"))


def hosts():
    """compare's lookup of the panels' hosts for ELEMENTS."""
    return K.panel_hosts(ELEMENTS)


# The brief's tests of M1.

def test_identical_frames_pass():
    # synthetic_frame(): 100 x 100 arrays sem, inst, depth (uint16 mm), depth_m (float32, depth / 1000) and rgb: sky on
    # top, a slab band (inst value SLAB), a column at rows 20-79 by columns 30-69 (inst value COLUMN), a wall to its
    # right (inst value WALL), ground below; depths slab 4000, column 5000, wall 6000, ground 8000 and sky 0 mm; BEAM is
    # a further inst value; shift_column_edge(frame, n) moves the column's left edge n pixels; synthetic_record(folder,
    # corrupt) writes a frame's four files and a frames.json record whose sha256 for `corrupt` is wrong
    # (None: all right)
    f = synthetic_frame()
    s = K.compare_frame(f, copy.deepcopy(f))
    assert s["class_agree"] == 1.0 and s["inst_agree"] == 1.0 and s["other"] == 0 and K.frame_passes(s)

def test_clutter_pixels_left_out():
    ref, got = synthetic_frame(), synthetic_frame()
    ref["sem"][10:20, 10:20] = 11; ref["inst"][10:20, 10:20] = 2000
    s = K.compare_frame(ref, got)
    assert s["kept"] == ref["sem"].size - 100 and s["other"] == 0

def test_one_pixel_shift_is_boundary():
    ref, got = synthetic_frame(), synthetic_frame()
    shift_column_edge(got, 1)                           # moves the column's left edge by one pixel
    s = K.compare_frame(ref, got)
    assert s["boundary"] > 0 and s["other"] == 0 and K.frame_passes(s)

def test_compare_classes():
    ref, got = synthetic_frame(), synthetic_frame()
    r = np.s_[40:60, 40:60]                                             # inside the column, away from its edges
    got["inst"][r] = WALL; got["sem"][r] = 4                            # wall over column at equal depth: same tier
    s = K.compare_frame(ref, got)
    assert s["tie"] == 400 and s["cross_tier"] == 0 and K.frame_passes(s)
    got["inst"][r] = SLAB; got["sem"][r] = 1                            # slab over column at equal depth: cross tier
    s = K.compare_frame(ref, got)
    assert s["cross_tier"] == 400 and not K.frame_passes(s)
    got = synthetic_frame(); got["inst"][r] = WALL; got["sem"][r] = 4
    got["depth"][r] += 500; got["depth_m"][r] += 0.5                    # a wall half a metre behind the column
    s = K.compare_frame(ref, got)
    assert s["other"] == 400 and not K.frame_passes(s)
    got = synthetic_frame(); got["sem"][r] = 4                          # the same column called a wall
    s = K.compare_frame(ref, got)
    assert s["class_error"] == 400 and s["other"] == 400 and not K.frame_passes(s)
    got = synthetic_frame(); got["inst"][r] = 0; got["sem"][r] = 0                  # column missing, far ground behind
    got["depth"][r] = 65535; got["depth_m"][r] = 120.0
    s = K.compare_frame(ref, got)
    assert s["far"] == 0 and s["other"] == 400 and not K.frame_passes(s)
    far_ref = synthetic_frame(); far_ref["inst"][r] = 0; far_ref["sem"][r] = 0; far_ref["depth"][r] = 65535
    s = K.compare_frame(far_ref, synthetic_frame())                                  # an extra column over far ground
    assert s["far"] == 0 and s["other"] == 324 and not K.frame_passes(s)             # its 76 ring pixels are boundary
    ref2, got2 = synthetic_frame(), synthetic_frame()
    for f in (ref2, got2):
        f["depth"][r] = 65535; f["depth_m"][r] = 70.0
    got2["inst"][r] = WALL; got2["sem"][r] = 4                                        # both beyond 65.535 m
    s = K.compare_frame(ref2, got2)
    assert s["far"] == 400 and s["other"] == 0 and K.frame_passes(s)

def test_offset_rule():
    # ramp_frame(z0, m): 100 x 100, one column (inst COLUMN, sem 3) whose 1/depth falls linearly along u so that
    # K.DEPTH_SCALE * |d(1/z)/du| = m, with depth z0 at u = 50; depth in mm (rounded) and depth_m in metres
    ref, r = ramp_frame(20.0, 5e-6), np.s_[40:60, 40:60]
    for lead_mm, kind in ((3, "offset"), (100, "other")):              # the browser's band here: about 76 mm
        got = ramp_frame(20.0, 5e-6)
        got["inst"][r] = BEAM; got["sem"][r] = 2; got["depth"][r] -= lead_mm; got["depth_m"][r] -= lead_mm / 1000
        assert K.compare_frame(ref, got)[kind] == 400

def test_depth_stats():
    ref, got = synthetic_frame(), synthetic_frame()
    got["depth"][got["depth"] > 0] += 1
    s = K.compare_frame(ref, got)
    assert s["depth_median_mm"] == 1 and s["depth_p99_mm"] == 1 and s["depth_within_3mm"] == 1.0

def test_sha_mismatch_refused(tmp_path):
    rec = synthetic_record(tmp_path, corrupt="sem.png")  # helper: files on disk, one with a wrong sha256 in the record
    with pytest.raises(ValueError):
        K.load_reference(rec)

def test_load_reference_refuses_unconfirmed(tmp_path):
    rec = synthetic_record(tmp_path, corrupt=None)
    rec["files"] = {k: [os.path.join(P.DATASETS_DIR, "zz-not-confirmed", "frames", "c000", "f0000", k), v[1]]
                    for k, v in rec["files"].items()}
    # the paths do not exist: a missing guard gives FileNotFoundError
    with pytest.raises(PermissionError):
        K.load_reference(rec)


# The tests of the lead's amendment (M1).

def test_depth_off_by_4mm_fails():
    ref, got = synthetic_frame(), synthetic_frame()
    got["depth"][got["sem"] != 255] += 4                                # every non-sky pixel 4 mm farther
    s = K.compare_frame(ref, got)
    assert s["depth_within_3mm"] == 0.0 and s["depth_median_mm"] == 4 and not K.frame_passes(s)

def test_compare_dataset_confirms_the_dataset_first(tmp_path, monkeypatch):
    frames = [("c000_f0000", "target", synthetic_frame(), synthetic_frame()),
              ("c000_f0001", "walk", synthetic_frame(), synthetic_frame())]
    frames_json = synthetic_dataset(tmp_path, monkeypatch, "synth", frames)
    report = K.compare_dataset(frames_json)
    assert (report["passed"], report["total"]) == (2, 2)
    assert [(f["key"], f["mode"], f["passes"], f["fails_on"]) for f in report["frames"]] == [
        ("c000_f0000", "target", True, []), ("c000_f0001", "walk", True, [])]
    assert report["per_class_total"]["column"] == {"kept": 4800, "sem_equal": 4800, "inst_equal": 4800}
    assert json.loads(json.dumps(report)) == report                     # JSON numbers, strings, lists and dicts only
    assert report["frames_json_sha256"] == file_sha(frames_json)
    # the same frames in a dataset whose config.json has a "replay" key: refused before any image is read
    replay_json = synthetic_dataset(tmp_path, monkeypatch, "synth-replay", frames,
                                    config={"scene": P.SCENE_ID, "replay": {"walk": "w1"}})
    read = []
    read_bytes, decode_png = P.read_bytes, E.decode_png
    monkeypatch.setattr(P, "read_bytes", lambda path: read.append(str(path)) or read_bytes(path))
    monkeypatch.setattr(E, "decode_png", lambda data, name: read.append(str(name)) or decode_png(data, name))
    with pytest.raises(PermissionError):
        K.compare_dataset(replay_json)
    assert read and not [path for path in read if path.endswith((".png", ".jpg", ".npy"))]

def test_main_stops_when_the_report_exists(tmp_path, monkeypatch, capsys):
    frames = [("c000_f0000", "target", synthetic_frame(), synthetic_frame())]
    synthetic_dataset(tmp_path, monkeypatch, "synth", frames)
    report_dir = tmp_path / "out" / "m3" / "synth" / "carryover" / "report"
    report_dir.mkdir(parents=True)
    before = files_under(tmp_path)
    with pytest.raises(SystemExit) as stop:
        K.main(["--dataset", "synth"])
    shown = P.shown(str(report_dir))                    # paths.rename_text's words since M2
    assert str(stop.value) == f"rename {shown} to {shown}.<YYYYmmdd-HHMM> first"
    assert files_under(tmp_path) == before and os.listdir(report_dir) == [] and capsys.readouterr().out == ""

def test_categories_give_each_code():
    ref, got = ramp_frame(20.0, 5e-6), ramp_frame(20.0, 5e-6)
    ref["sem"][0:10, 0:10] = 11; ref["inst"][0:10, 0:10] = 2000                     # clutter: left out
    got["inst"][10, 0:10] = WALL; got["sem"][10, 0:10] = 4                          # next to the clutter: boundary
    region = {code: np.s_[rows, cols] for code, rows, cols in (
        (3, slice(30, 35), slice(10, 15)), (4, slice(30, 35), slice(30, 35)), (5, slice(30, 35), slice(50, 55)),
        (6, slice(60, 65), slice(10, 15)), (7, slice(60, 65), slice(30, 35)), (8, slice(60, 65), slice(50, 55)))}
    got["inst"][region[3]] = WALL; got["sem"][region[3]] = 4                        # a wall at equal depth
    got["inst"][region[4]] = SLAB; got["sem"][region[4]] = 1                        # a slab at equal depth
    got["inst"][region[5]] = BEAM; got["sem"][region[5]] = 2                        # a beam 3 mm in front
    got["depth"][region[5]] -= 3; got["depth_m"][region[5]] -= 0.003
    for f in (ref, got):                                                            # both beyond 65.535 m
        f["depth"][region[6]] = 65535; f["depth_m"][region[6]] = 70.0
    got["inst"][region[6]] = WALL; got["sem"][region[6]] = 4
    got["sem"][region[7]] = 4                                                       # the column called a wall
    got["inst"][region[8]] = BEAM; got["sem"][region[8]] = 2                        # a beam 100 mm in front
    got["depth"][region[8]] -= 100; got["depth_m"][region[8]] -= 0.1
    codes = K.categories(ref, got)
    assert codes.dtype == np.uint8 and codes.shape == (100, 100)
    expected = np.ones((100, 100), np.uint8)
    expected[0:10, 0:10] = 0
    expected[10, 0:10] = 2
    for code, r in region.items():
        expected[r] = code
    assert np.array_equal(codes, expected) and set(np.unique(codes).tolist()) == set(range(9))
    s = K.compare_frame(ref, got)
    counts = np.bincount(codes.ravel(), minlength=9)
    assert (s["boundary"], s["tie"], s["cross_tier"], s["offset"], s["far"], s["class_error"], s["other"]) == (
        counts[2], counts[3] + counts[4], counts[4], counts[5], counts[6], counts[7], counts[7] + counts[8])

def test_no_comparable_depth_pixel_fails_with_none():
    ref, got = synthetic_frame(), synthetic_frame()
    got["depth"][:] = 0; got["depth_m"][:] = 0                          # the inset-free render saw nothing
    s = K.compare_frame(ref, got)
    assert s["other"] == 0 and s["depth_pixels"] == 0
    assert (s["depth_median_mm"], s["depth_p99_mm"], s["depth_max_mm"],
            s["depth_within_3mm"]) == (None, None, None, 0.0)
    assert not K.frame_passes(s)


# Beyond M1's brief and amendment: the stops of compare_frame, the stats of report.json and the sheet.

def test_compare_frame_refuses_degenerate_and_mismatched_frames():
    ref = synthetic_frame()
    ref["sem"][:] = 11
    with pytest.raises(ValueError, match="no kept pixel"):
        K.compare_frame(ref, synthetic_frame())
    small = {name: a[:50] for name, a in synthetic_frame().items()}
    with pytest.raises(ValueError):
        K.compare_frame(synthetic_frame(), small)

def test_stats_per_class_pairs_and_boundary_share():
    ref, got = synthetic_frame(), synthetic_frame()
    shift_column_edge(got, 1)                                           # 60 boundary pixels
    got["inst"][40:60, 40:60] = WALL; got["sem"][40:60, 40:60] = 4      # 400 ties of column and wall
    got["sem"][85:90, 10:20] = 1                                        # 50 ground pixels called slab: other
    s = K.compare_frame(ref, got)
    assert s["per_class"]["column"] == {"kept": 2400, "sem_equal": 2000, "inst_equal": 2000}
    assert s["per_class"]["ground"] == {"kept": 3800, "sem_equal": 3690, "inst_equal": 3740}
    assert s["per_class"]["sky"] == {"kept": 1000, "sem_equal": 1000, "inst_equal": 1000}
    assert s["pairs"] == {"other": [["ground", "slab", 50]], "tie": [["column", "wall", 400]], "offset": []}
    edge = K.boundary_mask(ref["inst"], ref["sem"])
    assert s["boundary"] == 60 and s["boundary_share"] == 60 / int(edge.sum())
    assert s["other"] == s["class_error"] == 50 and not K.frame_passes(s)

def test_depth_stats_leave_out_ref_edges():
    ref, got = synthetic_frame(), synthetic_frame()
    edge = K.boundary_mask(ref["inst"], ref["sem"])
    got["depth"][edge & (ref["depth"] > 0)] += 10                       # equal labels, 10 mm off on the browser's edges
    s = K.compare_frame(ref, got)
    assert s["depth_within_3mm"] == 1.0 and s["depth_max_mm"] == 0
    assert s["depth_pixels"] == int(np.count_nonzero(~edge & (ref["depth"] > 0)))

def test_depth_share_counts_3mm_as_within():
    ref, got = synthetic_frame(), synthetic_frame()
    got["depth"][got["sem"] != 255] += 3
    s = K.compare_frame(ref, got)
    assert s["depth_within_3mm"] == 1.0 and s["depth_max_mm"] == 3 and K.frame_passes(s)

def test_offset_rule_tolerance_and_units():
    # a flat face at 10 m: the browser saw a beam where Isaac's column is 2 mm nearer; the column's 16 units against
    # the beam's 6 push it back by 10 R, which with the 1 mm allowance at 10 m covers the 2 mm lead
    ref, got, r = synthetic_frame(), synthetic_frame(), np.s_[40:60, 40:60]
    for f in (ref, got):
        f["depth"][20:80, 30:70] = 10000; f["depth_m"][20:80, 30:70] = 10.0
    ref["inst"][r] = BEAM; ref["sem"][r] = 2
    got["depth"][r] = 9998; got["depth_m"][r] = 9.998
    s = K.compare_frame(ref, got)
    assert (s["offset"], s["boundary"], s["other"]) == (324, 76, 0)
    assert s["pairs"]["offset"] == [["beam", "column", 324]]

def test_tiers_follow_labels():
    # classes 0 to 5 by labels.TIE_TIER (ground with the slab), the part classes 7 to 10 on the slab's tier; a panel
    # (class 6) takes its tier from its host (test_panel_tier_by_host)
    assert K.TIER_OF_CLASS == {**{L.CODE[n]: t for n, t in L.TIE_TIER.items() if n in L.CODE}, 0: L.TIE_TIER["slab"],
                               7: 0, 8: 0, 9: 0, 10: 0}
    ref, got, r = synthetic_frame(), synthetic_frame(), np.s_[85:95, 40:50]
    got["inst"][r] = SLAB; got["sem"][r] = 1                            # a slab on the ground at its depth
    s = K.compare_frame(ref, got)
    assert (s["tie"], s["cross_tier"]) == (100, 0)

def test_tie_limit_and_classes_outside_offset():
    ref, r = synthetic_frame(), np.s_[40:60, 40:60]
    for lead_mm, kind in ((1, "tie"), (2, "other")):                    # a flat column: no slope offset
        got = synthetic_frame(); got["inst"][r] = WALL; got["sem"][r] = 4
        got["depth"][r] -= lead_mm; got["depth_m"][r] -= lead_mm / 1000
        assert K.compare_frame(ref, got)[kind] == 400
    got = synthetic_frame(); got["inst"][r] = 0; got["sem"][r] = 255    # a class outside OFFSET at equal depth
    s = K.compare_frame(ref, got)
    assert s["tie"] == 0 and s["other"] == 400
    got = synthetic_frame(); got["inst"][r] = 2000; got["sem"][r] = 11  # M3: Isaac Sim's site content is left out
    s = K.compare_frame(ref, got)
    assert (s["tie"], s["other"], s["site_isaac"], s["kept"]) == (0, 0, 400, 10000 - 400)

def test_boundary_mask_and_depth_slope():
    inst = np.array([[1, 1, 2], [1, 1, 1], [1, 1, 1]], np.uint16)
    sem = np.zeros((3, 3), np.uint8)
    assert K.boundary_mask(inst, sem).tolist() == [[False, True, True], [False, True, True], [False, False, False]]
    assert K.boundary_mask(inst, sem, width=2).sum() == 9
    assert K.boundary_mask(sem.astype(np.uint16), inst.astype(np.uint8)).sum() == 4     # a class edge alone counts
    z = np.array([[2.0, 4.0, 8.0], [2.0, 0.0, 8.0]], np.float32)       # 1/z: 0.5, 0.25, 0.125 along u
    inst = np.array([[7, 7, 7], [7, 7, 9]], np.uint16)
    m = K.depth_slope(z, inst) / K.DEPTH_SCALE
    assert np.allclose(m, [[0.25, 0.1875, 0.125], [0.0, 0.0, 0.0]])
    # row 0 along u: one-sided, central, one-sided. Row 1: (1, 1) has depth 0 and slope 0, and its neighbours (1, 0)
    # and (1, 2) have none along u; along v, (0, 0) and (1, 0) share the inst and 1/z, and (1, 2) has another inst

def test_compare_dataset_stops(tmp_path, monkeypatch):
    frames = [("c000_f0000", "target", synthetic_frame(), synthetic_frame()),
              ("c000_f0001", "target", synthetic_frame(), None)]                # no Isaac folder for this key
    frames_json = synthetic_dataset(tmp_path, monkeypatch, "synth", frames)
    with pytest.raises(ValueError, match="c000_f0001"):
        K.compare_dataset(frames_json)
    content = read_json(frames_json)
    write_json(frames_json, dict(content, scene="0123456789abcdef"))
    with pytest.raises(ValueError, match="scene"):
        K.compare_dataset(frames_json)

def test_main_refuses_another_dataset(tmp_path, monkeypatch):
    synthetic_dataset(tmp_path, monkeypatch, "synth", [("c000_f0000", "target", synthetic_frame(), synthetic_frame())],
                      listed_as="other")
    with pytest.raises(ValueError, match="other"):
        K.main(["--dataset", "synth"])
    assert not (tmp_path / "out" / "m3" / "synth" / "carryover" / "report").exists()

def test_main_writes_the_report_and_sheets(tmp_path, monkeypatch, capsys):
    other = synthetic_frame()                                           # a wall behind the column: 400 other pixels
    other["inst"][40:60, 40:60] = WALL; other["sem"][40:60, 40:60] = 4
    other["depth"][40:60, 40:60] += 500; other["depth_m"][40:60, 40:60] += 0.5
    ties = synthetic_frame()                                            # a wall at the column's depth: 400 ties
    ties["inst"][40:60, 40:60] = WALL; ties["sem"][40:60, 40:60] = 4
    frames = [("c000_f0000", "target", synthetic_frame(), synthetic_frame()),
              ("c000_f0001", "target", synthetic_frame(), other),
              ("c000_f0002", "walk", synthetic_frame(), synthetic_frame()),
              ("c000_f0005", "walk", synthetic_frame(), ties)]             # in the second draw of c000
    synthetic_dataset(tmp_path, monkeypatch, "synth", frames)
    K.main(["--dataset", "synth"])
    assert capsys.readouterr().out == "3/4 frames pass\n"
    out = tmp_path / "out" / "m3" / "synth" / "carryover" / "report"
    assert sorted(os.listdir(out)) == ["report.json", "report.md", "sheets"]
    assert sorted(os.listdir(out / "sheets")) == sorted([
        "target_first_c000_f0000.jpg", "target_most_other_c000_f0001.jpg", "walk_first_c000_f0002.jpg",
        "walk_most_other_c000_f0005.jpg", "c000_f0001_fail.jpg"])
    for name in os.listdir(out / "sheets"):
        assert cv2.imread(str(out / "sheets" / name)).shape == (150, 100, 3)
    report = read_json(out / "report.json")
    assert (report["dataset"], report["scene"], report["passed"], report["total"]) == ("synth", P.SCENE_ID, 3, 4)
    base = posix(tmp_path / "out" / "scenes" / P.SCENE_ID / "manifest.json")
    assert report["manifests"] == {"base": {base: file_sha(base)}, "draws": {
        draw: {flavour: file_sha(stage_manifest("synth", draw, flavour)) for flavour in ("inset", "flat")}
        for draw in ("c000_d00", "c000_d01")}}
    assert report["limits"] == {"other": 0.001, "cross_tier": 0.0005, "depth_within_3mm": 0.99, "alignment": 50}
    assert report["code"] == P.code_hashes(*K.CODE_FILES) and report["tie_mm"] == 1.0
    assert set(report["versions"]) == {"python", "numpy", "cv2"}
    assert [f["fails_on"] for f in report["frames"]] == [[], ["other"], [], []]
    assert report["frames"][1]["pairs"]["other"] == [["column", "wall", 400]]
    assert report["per_class_total"]["column"] == {"kept": 9600, "sem_equal": 8800, "inst_equal": 8800}
    md = (out / "report.md").read_text(encoding="utf-8").splitlines()
    assert md[-1] == "3/4 frames pass" and sum(line.startswith("| c000_f") for line in label_table(md)) == 4
    assert any(line.startswith("- c000_f0001 (target)") for line in md)
    colour = md[md.index("## Colour"):]                 # M2 Task 14: a row per frame in the colour section too
    assert sum(line.startswith("| c000_f") for line in colour[:colour.index("", 4)]) == 4

def test_sheet_layout(tmp_path):
    big = {}
    for name, a in synthetic_frame().items():                           # 1080 x 1920: panels of 960 x 540
        big[name] = cv2.resize(a, (1920, 1080), interpolation=cv2.INTER_NEAREST)
    ref, got = big, copy.deepcopy(big)
    r = np.s_[400:700, 700:1100]                                        # inside the column
    got["inst"][r] = WALL; got["sem"][r] = 4; got["depth"][r] += 500; got["depth_m"][r] += 0.5
    stats = K.compare_frame(ref, got)
    rec = {"key": "c000_f0000", "mode": "target"}
    K.make_sheet(rec, ref, got, stats, str(tmp_path / "sheet.jpg"))
    sheet = cv2.imread(str(tmp_path / "sheet.jpg"))
    assert sheet.shape == (1620, 1920, 3)
    def near(y, x, bgr):
        return np.abs(sheet[y, x].astype(int) - bgr).max() <= 40
    assert near(275, 450, ref["rgb"][550, 900]) and near(275, 1410, ref["rgb"][550, 900])     # rgb, both columns
    assert near(540 + 275, 450, (59, 163, 224)) and near(540 + 275, 960 + 450, (42, 83, 180))   # column, wall
    assert near(1080 + 275, 450, K.CATEGORY_COLOURS[8]) and near(1080 + 100, 450, K.CATEGORY_COLOURS[1])
    assert near(1080 + 275, 960 + 450, (255, 0, 0)) and near(1080 + 100, 960 + 450, (255, 255, 255))
    with pytest.raises(FileExistsError):                                # never overwritten
        K.make_sheet(rec, ref, got, stats, str(tmp_path / "sheet.jpg"))


# The final fix wave of M1: where the compared frames come from, the alignment count, the single read of frames.json,
# the one depth rule and the one-line stop, then the refusals of wrong images and the 2 x 2 rules of the sheet.

def test_load_isaac_refuses_another_key_draw_or_encoder(tmp_path, monkeypatch):
    synthetic_dataset(tmp_path, monkeypatch, "synth", [("c000_f0000", "target", synthetic_frame(), synthetic_frame())])
    raw, draw = raw_folder("synth", "c000_f0000"), E.load_draw("synth", "c000_d00", "carryover")
    images = K.load_isaac(isaac_folder("synth", "c000_f0000"), raw, draw)     # its key, its draw, today's encode.py
    assert sorted(images) == ["depth", "depth_m", "hdr", "inst", "rgb", "sem"]       # the raw HDR since M2 Task 14
    assert images["hdr"].dtype == np.float16 and images["hdr"].tobytes() == black_hdr((100, 100)).tobytes()
    enc = read_json(os.path.join(isaac_folder("synth", "c000_f0000"), "enc.json"))
    monkeypatch.setattr(E, "decode_png", lambda data, name: pytest.fail(f"an image was decoded: {name}"))
    stale = ({"key": "c000_f0001"}, {"key": None}, {"draw": "c000_d01"}, {"code": {"encode.py": "0" * 16}},
             {"code": None})
    for i, change in enumerate(stale):                  # another frame's encoding, or frames of another encode.py
        other = write_encoded(tmp_path / f"isaac{i}" / "c000_f0000", synthetic_frame(), dict(enc, **change))
        with pytest.raises(ValueError, match="c000_f0000"):
            K.load_isaac(other, raw, draw)

def test_report_names_the_render_of_the_frames(tmp_path, monkeypatch):
    frames = [("c000_f0000", "target", synthetic_frame(), synthetic_frame()),
              ("c000_f0001", "walk", synthetic_frame(), synthetic_frame())]
    report = K.compare_dataset(synthetic_dataset(tmp_path, monkeypatch, "synth", frames))
    assert (report["render_code"], report["isaac_build"], report["passed"]) == (RENDER_CODE, ISAAC_BUILD, 2)
    assert report["code"] == P.code_hashes(*K.CODE_FILES)

@pytest.mark.parametrize("change", ["raw.npz", "labels.json", "depth_flat.npy", "pose", "draw", "flat pass",
                                    "both passes", "build"])
def test_compare_dataset_checks_where_the_frames_come_from(tmp_path, monkeypatch, change):
    frames = [("c000_f0000", "target", synthetic_frame(), synthetic_frame()),
              ("c000_f0001", "walk", synthetic_frame(), synthetic_frame())]
    other = dict(RENDER_CODE, **{"render_frames.py": "6" * 16})
    over = {"pose": {"meta": {"pose": dict(POSE, x=1.001)}},
            "draw": {"meta": {"draw": "c000_d01"}, "flat": {"draw": "c000_d01"}},
            "flat pass": {"flat": {"code": other}},     # the two passes of the key ran different code
            "both passes": {"meta": {"code": other}, "flat": {"code": other}},    # other code than the first key
            "build": {"meta": {"isaac_build": OTHER_BUILD},                       # another Isaac Sim build than
                      "flat": {"versions": {"isaac_build": OTHER_BUILD}}}}        # the first key, in both passes
    frames_json = synthetic_dataset(tmp_path, monkeypatch, "synth", frames, over={"c000_f0001": over.get(change, {})})
    if change in ("raw.npz", "labels.json", "depth_flat.npy"):    # a raw folder holding another render than the one
        with open(os.path.join(raw_folder("synth", "c000_f0001"), change), "wb") as f:      # encoded
            f.write(b"another render")
    no_images_read(monkeypatch)
    with pytest.raises(ValueError, match="c000_f0001"):  # refused before any image of any frame is read
        K.compare_dataset(frames_json)

def test_alignment_counts_ground_slab_and_sky_disagreements():
    ref, got = synthetic_frame(), synthetic_frame()
    got["sem"][10, :] = 255; got["inst"][10, :] = 0                         # the slab's top row shown as sky: 100
    got["sem"][85:87, 0:10] = 1; got["inst"][85:87, 0:10] = SLAB            # ground shown as the slab: 20
    got["inst"][15, 40:45] = SLAB + 1                                       # another slab: 5
    got["sem"][90, 0:10] = 2; got["inst"][90, 0:10] = BEAM                  # ground shown as a beam: not counted
    got["sem"][50, 40:45] = 1; got["inst"][50, 40:45] = SLAB                # the column shown as the slab: not counted
    assert K.compare_frame(ref, got)["alignment"] == 125
    got = synthetic_frame()
    got["sem"][10, :] = 255; got["inst"][10, :] = 0                         # on the browser's edge: boundary only
    s = K.compare_frame(ref, got)
    # 100 px at a frame width of 100 px lies above the alignment limit there (50 x 100 / 1920 = 2.6 px): M3's limit
    assert (s["alignment"], s["boundary"], s["width"], K.fails_on(s)) == (100, 100, 100, ["alignment"])

def test_report_gives_the_alignment_count_and_what_was_checked(tmp_path, monkeypatch):
    shifted = synthetic_frame()
    shifted["sem"][10, :] = 255; shifted["inst"][10, :] = 0
    synthetic_dataset(tmp_path, monkeypatch, "synth", [("c000_f0000", "target", synthetic_frame(), synthetic_frame()),
                                                       ("c000_f0001", "target", synthetic_frame(), shifted)])
    K.main(["--dataset", "synth"])
    out = tmp_path / "out" / "m3" / "synth" / "carryover" / "report"
    report = read_json(out / "report.json")
    assert [f["alignment"] for f in report["frames"]] == [0, 100] and report["passed"] == 1
    md = (out / "report.md").read_text(encoding="utf-8").splitlines()
    assert any(line.startswith("- c000_f0001 (target) broke the limit on the alignment count") for line in md)
    header = [cell.strip() for cell in md[4].strip("|").split("|")]
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in label_table(md)
            if line.startswith("| c000_f")]
    assert [row[header.index("alignment")] for row in rows] == ["0", "100"]
    assert [row[header.index("clutter")] for row in rows] == ["0", "0"]
    sentences = md[2].split(". ")                       # the first paragraph defines the count and names the checks
    assert any(s.startswith("The alignment count ") for s in sentences)
    assert sum(s.startswith("Before the comparison, ") for s in sentences) == 1

def test_frames_json_is_read_once(tmp_path, monkeypatch):
    frames_json = synthetic_dataset(tmp_path, monkeypatch, "synth",
                                    [("c000_f0000", "target", synthetic_frame(), synthetic_frame())])
    reads, read_bytes, read_json_ = [], P.read_bytes, P.read_json
    monkeypatch.setattr(P, "read_bytes", lambda path: reads.append(os.path.abspath(path)) or read_bytes(path))
    monkeypatch.setattr(P, "read_json", lambda path: reads.append(os.path.abspath(path)) or read_json_(path))
    K.main(["--dataset", "synth"])
    assert reads.count(os.path.abspath(frames_json)) == 1    # the dataset check, the comparison and the sheets
    assert report_of(tmp_path)["frames_json_sha256"] == file_sha(frames_json)

def test_the_depth_rule_is_one_helper(monkeypatch):
    rd, gd = np.array([0, 1, 65534, 65535, 100, 100], np.int64), np.array([5, 5, 5, 5, 0, 65535], np.int64)
    assert K._depth_valid(rd, gd).tolist() == [False, True, True, False, False, False]
    ref, got = synthetic_frame(), synthetic_frame()
    monkeypatch.setattr(K, "_depth_valid", lambda rd, gd: np.zeros(rd.shape, bool))   # no depth qualifies
    assert K.compare_frame(ref, got)["depth_pixels"] == 0                   # the statistics follow the helper
    assert (K._depth_panel(ref["depth"], got["depth"]) == K.GREY).all()     # and so does the sheet's panel

def test_sheet_plan_ties_go_to_the_first_frame_of_frames_json():
    def frame(key):
        return {"key": key, "mode": "walk", "kept": 100, "other": 1, "tie": 0, "offset": 0, "far": 0, "passes": True}
    assert K._sheet_plan([frame("c001_f0000"), frame("c000_f0000")]) == [
        ("c001_f0000", "walk_first_c001_f0000.jpg"), ("c001_f0000", "walk_most_other_c001_f0000.jpg")]

def test_cli_gives_a_refusal_as_one_line(tmp_path, monkeypatch, capsys):
    synthetic_dataset(tmp_path, monkeypatch, "synth", [("c000_f0000", "target", synthetic_frame(), synthetic_frame())],
                      listed_as="other")
    with pytest.raises(ValueError, match="other"):     # main and the functions still raise
        K.main(["--dataset", "synth"])
    with pytest.raises(SystemExit) as stop:             # the command line gets one line and exit status 1
        K.cli(["--dataset", "synth"])
    text = str(stop.value)
    assert text.startswith("STOP: ") and "'other'" in text and "\n" not in text and stop.value.code == text
    assert not (tmp_path / "out" / "m3" / "synth" / "carryover" / "report").exists()
    (tmp_path / "out" / "m3" / "synth" / "carryover" / "report").mkdir(parents=True)
    with pytest.raises(SystemExit) as stop:             # the rename stop passes unchanged
        K.cli(["--dataset", "synth"])
    assert str(stop.value).startswith("rename ")

def test_load_reference_refuses_a_wrong_type_or_size(tmp_path):
    frame = synthetic_frame()
    frame["sem"] = frame["sem"].astype(np.uint16)       # a uint16 sem.png whose sha256 is the record's
    with pytest.raises(ValueError, match="sem is uint16"):
        K.load_reference(synthetic_record(tmp_path / "a", None, frame=frame))
    frame = synthetic_frame()
    frame["depth"] = frame["depth"][:50]                # a depth.png of another size
    with pytest.raises(ValueError, match="differ in height or width"):
        K.load_reference(synthetic_record(tmp_path / "b", None, frame=frame))

def test_load_isaac_refuses_a_wrong_type_or_size(tmp_path, monkeypatch):
    synthetic_dataset(tmp_path, monkeypatch, "synth", [("c000_f0000", "target", synthetic_frame(), synthetic_frame())])
    raw, draw = raw_folder("synth", "c000_f0000"), E.load_draw("synth", "c000_d00", "carryover")
    enc = read_json(os.path.join(isaac_folder("synth", "c000_f0000"), "enc.json"))
    enc.pop("files")                                    # write_encoded hashes the files it writes
    frame = synthetic_frame()
    frame["sem"] = frame["sem"].astype(np.uint16)
    with pytest.raises(ValueError, match="sem is uint16"):
        K.load_isaac(write_encoded(tmp_path / "a" / "c000_f0000", frame, enc), raw, draw)
    for name in ("inst", "depth_m"):
        frame = synthetic_frame()
        frame[name] = frame[name][:, :50]
        with pytest.raises(ValueError, match="differ in height or width"):
            K.load_isaac(write_encoded(tmp_path / name / "c000_f0000", frame, enc), raw, draw)
    # M2 Task 14: the raw hdr.npy that load_isaac decodes, once enc.json names its sha256, is float16 (H, W, 4) of
    # the frame's height and width
    for name, hdr, words in (("hdr dtype", np.zeros((100, 100, 4), np.float32), "hdr is float32"),
                             ("hdr channels", np.zeros((100, 100, 3), np.float16),
                              r"hdr is float16 of shape \(100, 100, 3\)"),
                             ("hdr size", black_hdr((100, 50)), "differ in height or width")):
        with open(os.path.join(raw, "hdr.npy"), "wb") as f:
            f.write(P.npy_bytes(hdr))
        named = dict(enc, raw=dict(enc["raw"], **{"hdr.npy": file_sha(os.path.join(raw, "hdr.npy"))}))
        with pytest.raises(ValueError, match=words):
            K.load_isaac(write_encoded(tmp_path / name / "c000_f0000", synthetic_frame(), named), raw, draw)

def test_worst_blocks_and_depth_panel_on_mixed_2x2_blocks():
    # the order of amendment 13, from the most severe: 8, 7, 4, 6, 5, 3, 2, 1, 0; each block holds the next code
    a = np.array([[7, 4, 4, 6], [6, 8, 7, 5], [6, 4, 6, 5], [5, 3, 3, 2]], np.uint8)
    b = np.array([[3, 5, 2, 1], [2, 1, 0, 3], [0, 1, 0, 0], [2, 0, 0, 1]], np.uint8)
    assert K._worst_blocks(a).tolist() == [[8, 7], [4, 6]] and K._worst_blocks(b).tolist() == [[5, 3], [2, 1]]
    ref = np.array([[1000, 1000, 2000, 2000], [1000, 0, 2000, 65535],
                    [0, 65535, 3000, 3000], [500, 65535, 3000, 3000]], np.uint16)
    got = np.array([[995, 1012, 1975, 2003], [997, 1000, 2000, 1000],
                    [0, 65535, 3000, 2995], [0, 500, 3004, 65535]], np.uint16)
    # blocks: +5, -12, +3 and one without depth keep -12; +25, -3 and 0 keep +25 (clipped at 20 mm), and the
    # saturated pixel is left out; no valid pixel gives grey; 0, +5 and -4 keep +5
    assert K._depth_panel(ref, got).tolist() == [[[255, 102, 102], [0, 0, 255]], [[128, 128, 128], [191, 191, 255]]]


# M2 Task 9: the module, the kept classes, the panels' tiers by host and the clutter.

def test_code_files_cover_the_imports_and_the_docstring_says_copy():
    closure = import_closure("compare.py")
    # M4 Task 15: compare_dataset's explain option imports exceptions.py, which brings the scene's ray tracing
    assert len(K.CODE_FILES) == len(set(K.CODE_FILES)) and set(K.CODE_FILES) == closure
    assert {"compare.py", "camera.py", "encode.py", "frame_ref.py", "jsnum.py", "labels.py", "look.py", "paths.py",
            "exceptions.py", "raycast.py"} <= closure
    assert "the inset-free copy" in K.__doc__ and "the inset-free render" not in K.__doc__

def test_m2_keep_classes():
    # KEEP is classes 0 to 10 and sky, per_class covers KEEP, and SITE (material and worker) is left out of both
    # renders (M3)
    assert K.KEEP == (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 255) and K.SITE == (11, 12) and not hasattr(K, "CLUTTER")
    ref, got = synthetic_frame(), synthetic_frame()
    for i, code in enumerate(range(6, 11)):            # a patch of each part class inside the column, in both renders
        r = np.s_[30:40, 32 + 7 * i:37 + 7 * i]
        for f in (ref, got):
            f["sem"][r] = code
            f["inst"][r] = 935 if code == 9 else COLUMN
    s = K.compare_frame(ref, got, hosts=hosts())
    assert list(s["per_class"]) == ["ground", "slab", "beam", "column", "wall", "stair", "panel", "formwork", "rebar",
                                    "prop", "kicker", "sky"]
    assert s["kept"] == 10000 and s["clutter"] == 0 and s["other"] == 0 and K.frame_passes(s)
    assert all(s["per_class"][name] == {"kept": 50, "sem_equal": 50, "inst_equal": 50}
               for name in ("panel", "formwork", "rebar", "prop", "kicker"))
    got["inst"][30:40, 32:37] = WALL                    # the panel given another host: an instance disagreement
    s = K.compare_frame(ref, got, hosts=hosts())
    assert s["per_class"]["panel"] == {"kept": 50, "sem_equal": 50, "inst_equal": 0} and s["inst_agree"] < 1.0

def test_panel_tier_by_host():
    # a column's or wall's panel: tier 2.5 and the offset (1, 4); a slab's or beam's deck plywood: tier 0, no offset;
    # formwork, rebar, props and kickers: tier 0, no offset
    r = np.s_[40:60, 40:60]                             # inside the column, away from its edges

    def tie_counts(ref_sem, ref_inst, got_sem, got_inst):
        """(tie, cross_tier, other) when the browser shows ref_sem and ref_inst and Isaac got_sem and got_inst at r
        at equal depth; the region's 76 ring pixels are boundary, since the browser's labels change there."""
        ref, got = synthetic_frame(), synthetic_frame()
        ref["sem"][r], ref["inst"][r], got["sem"][r], got["inst"][r] = ref_sem, ref_inst, got_sem, got_inst
        s = K.compare_frame(ref, got, hosts=hosts())
        assert s["boundary"] == 76
        return s["tie"], s["cross_tier"], s["other"]

    assert tie_counts(6, COLUMN, 4, WALL) == (324, 324, 0)       # the column's panel (2.5) and a wall (1)
    assert tie_counts(6, WALL, 2, BEAM) == (324, 324, 0)         # the wall's panel (2.5) and a beam (3)
    assert tie_counts(6, SLAB, 0, 0) == (324, 0, 0)              # the slab's deck plywood (0) and the ground (0)
    assert tie_counts(6, BEAM, 1, SLAB) == (324, 0, 0)           # the beam's deck plywood (0) and a slab (0)
    assert tie_counts(7, COLUMN, 1, SLAB) == (324, 0, 0)         # formwork (0) and a slab (0)
    assert tie_counts(10, WALL, 4, WALL + 1) == (324, 324, 0)    # a kicker (0) and another wall (1)
    assert tie_counts(6, 999, 4, WALL) == (0, 0, 324)            # a panel of no known host: no tier, other
    ref, got = synthetic_frame(), synthetic_frame()
    ref["sem"][r] = 6                                            # the column's panel, compared without the hosts
    got["sem"][r], got["inst"][r] = 4, WALL
    s = K.compare_frame(ref, got)
    assert (s["tie"], s["other"], s["boundary"]) == (0, 324, 76)
    # the offsets at 20 m, Isaac's surface 2 mm nearer than the browser's slab: the panel of a column keeps its
    # (1, 4) and is an offset; the deck plywood of a beam has none and is other
    for host, kind in ((COLUMN, "offset"), (BEAM, "other")):
        ref, got = synthetic_frame(), synthetic_frame()
        for f in (ref, got):
            f["depth"][20:80, 30:70] = 20000; f["depth_m"][20:80, 30:70] = 20.0
        ref["sem"][r], ref["inst"][r] = 1, SLAB
        got["sem"][r], got["inst"][r], got["depth"][r], got["depth_m"][r] = 6, host, 19998, 19.998
        s = K.compare_frame(ref, got, hosts=hosts())
        assert (s[kind], s["boundary"]) == (324, 76)
    # M3 Task 16 (PORT-2): a split slab's count-0 part is no element of the base manifest; its draw manifest's
    # deck_hosts names its role, merged into a copy of the base's lookup and cached per (base path, draw), so that two
    # draws over one base whose count-0 deck hosts differ each get their own
    split = 505                                          # the inst value of a count-0 slab part (id 504)
    base = {"path": "B/manifest.json", "content": {"elements": ELEMENTS}}
    with_part = {"draw": "c000_d00", "base": base, "inset": {"content": {"deck_hosts": {str(split - 1): "slab"}}}}
    without = {"draw": "c000_d01", "base": base, "inset": {"content": {"deck_hosts": {}}}}
    cache = {}
    first, second = K._hosts_of(with_part, cache), K._hosts_of(without, cache)
    assert first[split] == K._HOST_ROLES.index("slab") + 1 and second[split] == 0
    assert first[COLUMN] == second[COLUMN] == K._HOST_ROLES.index("column") + 1 == hosts()[COLUMN]
    assert K._hosts_of(with_part, cache) is first and sorted(cache) == [("B/manifest.json", "c000_d00"),
                                                                        ("B/manifest.json", "c000_d01")]
    ref, got = synthetic_frame(), synthetic_frame()      # the part's deck plywood (tier 0) against the slab (0)
    ref["sem"][r], ref["inst"][r] = 6, split
    got["sem"][r], got["inst"][r] = 1, SLAB
    assert K.compare_frame(ref, got, hosts=first)["tie"] == 324
    assert K.compare_frame(ref, got, hosts=second)["other"] == 324                  # no host known: other

def test_clutter_left_out():
    # the browser's material (11) and worker (12) pixels are not kept, and report.json counts them as clutter
    ref, got = synthetic_frame(), synthetic_frame()
    ref["sem"][10:20, 10:20] = 11; ref["inst"][10:20, 10:20] = 2000
    ref["sem"][85:90, 10:20] = 12; ref["inst"][85:90, 10:20] = 2001
    s = K.compare_frame(ref, got)
    assert (s["clutter"], s["kept"], s["other"]) == (150, 10000 - 150, 0)
    assert (s["site_isaac"], s["site_shared"]) == (0, 0)  # Isaac Sim shows no site content here
    assert "material" not in s["per_class"] and "worker" not in s["per_class"] and K.frame_passes(s)


# M2 Task 9: where an encoded frame comes from.

def test_load_isaac_refuses_changed_sem(tmp_path, monkeypatch):
    # each encoded file must have the sha256 that enc.json names before it is decoded
    synthetic_dataset(tmp_path, monkeypatch, "synth", [("c000_f0000", "target", synthetic_frame(), synthetic_frame())])
    folder, raw = isaac_folder("synth", "c000_f0000"), raw_folder("synth", "c000_f0000")
    draw = E.load_draw("synth", "c000_d00", "carryover")
    assert sorted(K.load_isaac(folder, raw, draw)) == ["depth", "depth_m", "hdr", "inst", "rgb", "sem"]
    changed = synthetic_frame()
    changed["sem"][40:60, 40:60] = 4                    # a valid sem.png of other classes
    with open(os.path.join(folder, "sem.png"), "wb") as f:
        f.write(E.png_bytes(changed["sem"]))
    decoded, decode_png = [], E.decode_png
    monkeypatch.setattr(E, "decode_png", lambda data, name: decoded.append(os.path.basename(name))
                        or decode_png(data, name))
    with pytest.raises(ValueError, match=r"c000_f0000: .*sem\.png.*enc\.json"):
        K.load_isaac(folder, raw, draw)
    assert "sem.png" not in decoded

@pytest.mark.parametrize("change,words", [
    ("enc base", "manifests"), ("enc inset", "manifests"), ("enc flat", "manifests"),
    ("inset manifest written again", "manifests"), ("meta.json manifest", "meta.json"),
    ("flat.json manifest", "flat.json"), ("meta.json usd", "meta.json"), ("raw file", "raw.npz")])
def test_manifest_hashes_checked(tmp_path, monkeypatch, change, words):
    # enc.json's three manifest hashes are checked against the manifests on disk and against those that meta.json and
    # flat.json name, and its raw hashes against the raw files
    frames = [("c000_f0000", "target", synthetic_frame(), synthetic_frame())]
    frames_json = synthetic_dataset(tmp_path, monkeypatch, "synth", frames)
    folder, raw = isaac_folder("synth", "c000_f0000"), raw_folder("synth", "c000_f0000")
    enc_path = os.path.join(folder, "enc.json")
    enc = read_json(enc_path)
    if change.startswith("enc "):                       # enc.json names another manifest than the one on disk
        enc["manifests"][change[4:]] = "0" * 64
    elif change == "inset manifest written again":      # the manifest on disk changed after the frame was encoded
        path = stage_manifest("synth", "c000_d00", "inset")
        write_json(path, dict(read_json(path), note="written again"))
    elif change == "raw file":                          # a raw file changed after the frame was encoded
        with open(os.path.join(raw, "raw.npz"), "ab") as f:
            f.write(b"\0")
    else:                                               # a raw record naming another hash, which enc.json hashes
        name, field = {"meta.json manifest": ("meta.json", "manifest_sha256"),
                       "flat.json manifest": ("flat.json", "manifest_sha256"),
                       "meta.json usd": ("meta.json", "usd_sha256")}[change]
        write_json(os.path.join(raw, name), dict(read_json(os.path.join(raw, name)), **{field: "0" * 64}))
        enc["raw"][name] = file_sha(os.path.join(raw, name))
    write_json(enc_path, enc)
    with pytest.raises(ValueError, match=words):
        K.load_isaac(folder, raw, E.load_draw("synth", "c000_d00", "carryover"))
    no_images_read(monkeypatch)
    with pytest.raises(ValueError, match="c000_f0000"):  # compare_dataset refuses it before any image is read
        K.compare_dataset(frames_json)

def test_base_from_draw_manifest(tmp_path, monkeypatch):
    # the base manifest is the one that each draw manifest names, wherever it lies, checked against its sha256; no
    # fixed manifest under work/out/isaac/scenes is read
    base_dir = tmp_path / "isx" / "m2" / "scene" / P.SCENE_ID
    frames = [("c000_f0000", "target", synthetic_frame(), synthetic_frame()),
              ("c052_f0045", "drone", synthetic_frame(), synthetic_frame())]
    frames_json = synthetic_dataset(tmp_path, monkeypatch, "synth", frames, base_dir=base_dir)
    assert not os.path.exists(tmp_path / "out" / "scenes")
    report = K.compare_dataset(frames_json)
    base = posix(base_dir / "manifest.json")
    assert report["manifests"]["base"] == {base: file_sha(base)} and report["passed"] == 2
    assert sorted(report["manifests"]["draws"]) == ["c000_d00", "c052_d09"]
    with open(base, "ab") as f:                         # a base manifest changed after the stages were written
        f.write(b"\n")
    with pytest.raises(ValueError, match="sha256"):
        K.compare_dataset(frames_json)

@pytest.mark.parametrize("missing", ["folder", "file"])
def test_missing_raw_folder_one_line(tmp_path, monkeypatch, missing):
    frames = [("c000_f0000", "target", synthetic_frame(), synthetic_frame()),
              ("c000_f0001", "walk", synthetic_frame(), synthetic_frame())]
    synthetic_dataset(tmp_path, monkeypatch, "synth", frames)
    raw = raw_folder("synth", "c000_f0001")
    if missing == "folder":                             # moved away: the key has no raw folder
        os.rename(raw, raw + ".moved")
    else:
        os.rename(os.path.join(raw, "depth_flat.npy"), os.path.join(raw, "depth_flat.npy.moved"))
    no_images_read(monkeypatch)
    with pytest.raises(SystemExit) as stop:
        K.cli(["--dataset", "synth"])
    text = str(stop.value)
    assert text.startswith("STOP: c000_f0001: ") and "\n" not in text and stop.value.code == text
    assert ("raw folder" if missing == "folder" else "depth_flat.npy") in text
    assert not (tmp_path / "out" / "m3" / "synth" / "carryover" / "report").exists()

@pytest.mark.parametrize("change", [{"meta": {"code": DROP}}, {"meta": {"code": {}}}, {"flat": {"code": DROP}},
                                    {"meta": {"isaac_build": DROP}}, {"meta": {"isaac_build": ""}}],
                         ids=["meta.json without code", "meta.json with empty code", "flat.json without code",
                              "meta.json without isaac_build", "meta.json with empty isaac_build"])
def test_raw_record_without_code_refused(tmp_path, monkeypatch, change):
    frames = [("c000_f0000", "target", synthetic_frame(), synthetic_frame()),
              ("c000_f0001", "walk", synthetic_frame(), synthetic_frame())]
    frames_json = synthetic_dataset(tmp_path, monkeypatch, "synth", frames, over={"c000_f0001": change})
    no_images_read(monkeypatch)
    words = "isaac_build" if "isaac_build" in str(change) else "code"
    with pytest.raises(ValueError, match=rf"c000_f0001: .*{words}"):
        K.compare_dataset(frames_json)


NO_FLAT_BUILD = ("c000_f0001: its raw flat.json records no versions.isaac_build; a raw record must name the Isaac Sim "
                 "build that rendered it")


@pytest.mark.parametrize("change,message", [
    ({"flat": {"versions": DROP}}, NO_FLAT_BUILD),
    ({"flat": {"versions": {"python": "3.12.16"}}}, NO_FLAT_BUILD),
    ({"flat": {"versions": {"isaac_build": ""}}}, NO_FLAT_BUILD),
    ({"flat": {"versions": {"isaac_build": OTHER_BUILD}}},
     f"c000_f0001: the inset pass ran in the Isaac Sim build {ISAAC_BUILD!r} and the flat pass in {OTHER_BUILD!r}"),
    ({"meta": {"isaac_build": OTHER_BUILD}},
     f"c000_f0001: the inset pass ran in the Isaac Sim build {OTHER_BUILD!r} and the flat pass in {ISAAC_BUILD!r}"),
    ({"meta": {"isaac_build": OTHER_BUILD}, "flat": {"versions": {"isaac_build": OTHER_BUILD}}},
     f"c000_f0001: rendered with the code {RENDER_CODE} in the Isaac Sim build {OTHER_BUILD!r}, while c000_f0000 was "
     f"rendered with {RENDER_CODE} in {ISAAC_BUILD!r}")],
    ids=["flat.json without versions", "flat.json versions without isaac_build", "flat.json with empty isaac_build",
         "flat.json of another build", "meta.json of another build", "both passes of another build than c000_f0000"])
def test_both_passes_name_one_isaac_build(tmp_path, monkeypatch, change, message):
    # the build is read from both raw records, meta.json's isaac_build and flat.json's versions.isaac_build: a key is
    # refused, before any image is read, when a record names no build, when its two passes name different builds, and
    # when both name another build than the first key
    frames = [("c000_f0000", "target", synthetic_frame(), synthetic_frame()),
              ("c000_f0001", "walk", synthetic_frame(), synthetic_frame())]
    frames_json = synthetic_dataset(tmp_path, monkeypatch, "synth", frames, over={"c000_f0001": change})
    no_images_read(monkeypatch)
    with pytest.raises(ValueError) as refusal:
        K.compare_dataset(frames_json)
    assert str(refusal.value) == message


# M3 Task 16: the regression against M2 (in place of M1's), and M2 Task 9's comparison with an earlier report.

def m2_frame(key, mode, ref, got):
    """M2's record of a frame pair as M2's report.json holds it: the key, the mode, the label and depth fields of
    today's statistics of the pair (M2's, without M3's width and site fields) and the verdict."""
    stats = K.compare_frame(ref, got, hosts=hosts())
    frame = {"key": key, "mode": mode, **{name: stats[name] for name in K.LABEL_FIELDS + K.DEPTH_FIELDS},
             "passes": True, "fails_on": []}
    return json.loads(json.dumps(frame))


def test_regression_against_m2(tmp_path, monkeypatch, capsys):
    # over the keys of M2's report whose M2 clutter is 0 and whose M3 site_isaac is 0, every label and depth field that
    # M2's frame holds, nested fields included, is compared with this run's; the other keys of M2's report are listed
    # as excluded, in its order; a field outside the label and depth fields is not compared
    shifted = synthetic_frame()
    shift_column_edge(shifted, 1)
    site = synthetic_frame()
    site["sem"][85:87, 10:15] = 11; site["inst"][85:87, 10:15] = 2000         # Isaac Sim shows site content
    frames = [("c000_f0000", "target", synthetic_frame(), synthetic_frame()),
              ("c000_f0001", "walk", synthetic_frame(), shifted),
              ("c000_f0002", "walk", synthetic_frame(), site),
              ("c052_f0045", "target", synthetic_frame(), synthetic_frame())]
    equal = m2_frame("c000_f0000", "target", synthetic_frame(), synthetic_frame())
    differs = m2_frame("c000_f0001", "walk", synthetic_frame(), shifted)
    kept = differs["per_class"]["column"]["kept"]
    differs["per_class"]["column"]["kept"] = kept + 1   # a nested field
    differs["seconds"] = 0.5                            # no label or depth field: not compared
    with_site = m2_frame("c000_f0002", "walk", synthetic_frame(), synthetic_frame())
    cluttered = dict(m2_frame("c052_f0045", "target", synthetic_frame(), synthetic_frame()), clutter=40)
    elsewhere = m2_frame("c000_f0009", "target", synthetic_frame(), synthetic_frame())     # not compared here
    synthetic_dataset(tmp_path, monkeypatch, "synth", frames,
                      m2_frames=[equal, differs, with_site, cluttered, elsewhere])
    K.main(["--dataset", "synth"])
    regression = report_of(tmp_path)["regression"]
    m2_path = tmp_path / "out" / "m2" / "synth" / "report" / "report.json"
    assert (regression["report"], regression["sha256"]) == (P.shown(str(m2_path)), file_sha(m2_path))
    assert (regression["equal"], regression["total"]) == (1, 2)
    assert regression["excluded"] == ["c000_f0002", "c052_f0045", "c000_f0009"]
    fields = len(K._leaves({name: equal[name] for name in K.LABEL_FIELDS + K.DEPTH_FIELDS}))
    assert regression["frames"] == [
        {"key": "c000_f0000", "fields": fields, "differences": []},
        {"key": "c000_f0001", "fields": fields, "differences": [
            {"field": "per_class.column.kept", "m2": kept + 1, "m3": kept}]}]
    md = (tmp_path / "out" / "m3" / "synth" / "carryover" / "report" / "report.md").read_text(encoding="utf-8")
    assert "1 of 2 frames equalled M2's label and depth fields" in md and "per_class.column.kept" in md
    assert "3 keys of M2's report were left out" in md and md.splitlines()[-1] == "4/4 frames pass"


def test_regression_needs_m2s_report(tmp_path, monkeypatch):
    synthetic_dataset(tmp_path, monkeypatch, "synth", [("c000_f0000", "target", synthetic_frame(), synthetic_frame())])
    m2_path = tmp_path / "out" / "m2" / "synth" / "report" / "report.json"
    os.rename(m2_path, str(m2_path) + ".moved")
    with pytest.raises(SystemExit) as stop:
        K.cli(["--dataset", "synth"])
    assert str(stop.value).startswith("STOP: no M2's report.json") and P.shown(str(m2_path)) in str(stop.value)
    assert not (tmp_path / "out" / "m3" / "synth" / "carryover" / "report").exists()


def test_against_report(tmp_path, monkeypatch, capsys):
    # --against: every label and depth field of this run against the named report, for every key of both reports;
    # the differences go into report.json and report.md, and other fields (rgb statistics, for example) are left out
    shifted = synthetic_frame()
    shift_column_edge(shifted, 1)
    frames = [("c000_f0000", "target", synthetic_frame(), synthetic_frame()),
              ("c000_f0001", "walk", synthetic_frame(), shifted),
              ("c052_f0045", "target", synthetic_frame(), synthetic_frame())]
    frames_json = synthetic_dataset(tmp_path, monkeypatch, "synth", frames)
    earlier = K.compare_dataset(frames_json)
    first, second = earlier["frames"][0], earlier["frames"][1]
    first["rgb_mean"] = [1.0, 2.0, 3.0]                 # not a label or depth field
    second["rgb"]["mean_abs"] = [99.0, 99.0, 99.0]      # nor are the colour statistics (M2 Task 14)
    second["other"] += 1
    second["depth_median_mm"] = 9.0
    second["per_class"]["column"]["inst_equal"] -= 1
    earlier["frames"] = [first, second, dict(first, key="c000_f0009")]
    path = write_json(tmp_path / "out" / "m2" / "synth" / "report.earlier" / "report.json", earlier)
    K.main(["--dataset", "synth", "--against", path])
    assert capsys.readouterr().out == "3/3 frames pass\n"
    report = report_of(tmp_path)
    here = {f["key"]: f for f in report["frames"]}
    assert report["against"] == {
        "report": P.shown(path), "sha256": file_sha(path), "keys": 2, "equal": 1, "only_here": ["c052_f0045"],
        "only_there": ["c000_f0009"],
        "differences": [{"key": "c000_f0001", "field": "other", "here": here["c000_f0001"]["other"],
                         "there": here["c000_f0001"]["other"] + 1},
                        {"key": "c000_f0001", "field": "depth_median_mm",
                         "here": here["c000_f0001"]["depth_median_mm"], "there": 9.0},
                        {"key": "c000_f0001", "field": "per_class.column.inst_equal",
                         "here": here["c000_f0001"]["per_class"]["column"]["inst_equal"],
                         "there": here["c000_f0001"]["per_class"]["column"]["inst_equal"] - 1}]}
    md = (tmp_path / "out" / "m3" / "synth" / "carryover" / "report" / "report.md").read_text(encoding="utf-8")
    assert P.shown(path) in md and "depth_median_mm" in md and "per_class.column.inst_equal" in md
    assert "rgb_mean" not in md and md.splitlines()[-1] == "3/3 frames pass"


# M2 Task 14: the colour statistics, and the exposure and the sun that encode used for rgb.png.

RGB_NAMES = ("ground", "slab", "beam", "column", "wall", "stair", "panel", "formwork", "rebar", "prop", "kicker")
EMPTY_CLASS = {"pixels": 0, "browser": None, "isaac": None}


def bgr(rgb):
    """An RGB image (..., 3) as uint8 BGR, the order of rgb.jpg and rgb.png as cv2 decodes them."""
    return np.ascontiguousarray(np.asarray(rgb)[..., ::-1].astype(np.uint8))


def colour_pair():
    """A 20 x 20 frame pair with the same labels: sky on rows 0-9, below it the column (inst COLUMN) at columns 0-9 and
    the wall (inst WALL) at columns 10-19. The browser's colours (RGB) are sky (100, 150, 200), column (90, 60, 30)
    and wall (30, 20, 10). Isaac Sim's differ from them by (-1, 0, +3) on the sky, by (+2, -2, 0) on the column but
    (+20, 0, 0) on its 4 x 4 block at rows 16-19 and columns 0-3, and by (0, 0, +6) on the wall; on rows 8-11 and on
    columns 8-11 below them, within 2 px of a label edge, they are (255, 0, 255). Both frames' rgb is BGR."""
    sem = np.full((20, 20), L.SKY, np.uint8)
    inst = np.zeros((20, 20), np.uint16)
    sem[10:, :10], inst[10:, :10] = 3, COLUMN
    sem[10:, 10:], inst[10:, 10:] = 4, WALL
    ref_rgb = np.zeros((20, 20, 3), np.int16)
    ref_rgb[:10], ref_rgb[10:, :10], ref_rgb[10:, 10:] = (100, 150, 200), (90, 60, 30), (30, 20, 10)
    got_rgb = ref_rgb.copy()
    got_rgb[:10] += (-1, 0, 3)
    got_rgb[10:, :10] += (2, -2, 0)
    got_rgb[16:, :4] = ref_rgb[16:, :4] + (20, 0, 0)
    got_rgb[10:, 10:] += (0, 0, 6)
    got_rgb[8:12], got_rgb[12:, 8:12] = (255, 0, 255), (255, 0, 255)
    return ({"sem": sem, "inst": inst, "rgb": bgr(ref_rgb)},
            {"sem": sem.copy(), "inst": inst.copy(), "rgb": bgr(got_rgb)})


def test_rgb_statistics():
    # over the pixels of classes 0 to 10 whose two classes agree and that lie at least 2 px from every label edge of
    # both renders: the mean absolute difference per channel (red, green, blue), its median, the share of pixels
    # within 16 levels in all three channels, and the per-class mean colours of both renders; the interior sky apart
    ref, got = colour_pair()
    s = K.rgb_stats(ref, got)
    assert s == {"pixels": 128, "mean_abs": [3.25, 0.75, 3.0], "median_abs": [1.0, 0.0, 3.0],
                 "within_share": 0.875,
                 "per_class": {**{name: EMPTY_CLASS for name in RGB_NAMES},
                               "column": {"pixels": 64, "browser": [90.0, 60.0, 30.0], "isaac": [96.5, 58.5, 30.0]},
                               "wall": {"pixels": 64, "browser": [30.0, 20.0, 10.0], "isaac": [30.0, 20.0, 16.0]}},
                 "sky": {"pixels": 160, "mean_abs": [1.0, 0.0, 3.0]}}
    assert list(s) == ["pixels", "mean_abs", "median_abs", "within_share", "per_class", "sky"]
    assert list(s["per_class"]) == list(RGB_NAMES)
    # Isaac Sim calls a 2 x 2 block of the wall a panel: its 4 pixels disagree, and its own label edges take the 32
    # wall pixels within 2 px of it out too
    got["sem"][15:17, 15:17] = 6
    s = K.rgb_stats(ref, got)
    assert (s["pixels"], s["per_class"]["wall"]["pixels"], s["per_class"]["panel"]) == (92, 28, EMPTY_CLASS)
    assert s["mean_abs"] == [416 / 92, 96 / 92, 168 / 92] and s["median_abs"] == [2.0, 2.0, 0.0]
    assert s["within_share"] == 76 / 92 and s["per_class"]["wall"]["isaac"] == [30.0, 20.0, 16.0]
    assert json.loads(json.dumps(s)) == s                                # JSON numbers, lists, dicts and None only


def test_rgb_empty_sets():
    # a statistic over an empty set is None with its pixel count 0: the browser shows clutter, a sky stripe 2 px high
    # and a column where Isaac Sim shows a wall, so no colour pixel and no interior sky pixel remain
    ref, got = synthetic_frame(), synthetic_frame()
    for f in (ref, got):
        f["sem"][:], f["inst"][:] = 11, 2000
        f["sem"][0:2], f["inst"][0:2] = L.SKY, 0
    ref["sem"][50:70, 40:60], ref["inst"][50:70, 40:60] = 3, COLUMN
    got["sem"][50:70, 40:60], got["inst"][50:70, 40:60] = 4, WALL
    assert K.rgb_stats(ref, got) == {"pixels": 0, "mean_abs": None, "median_abs": None, "within_share": None,
                                     "per_class": {name: EMPTY_CLASS for name in RGB_NAMES},
                                     "sky": {"pixels": 0, "mean_abs": None}}


def test_sky_statistic():
    # the interior sky: the pixels that both renders show as sky at least 2 px from every label edge of both, with the
    # mean absolute difference per channel; a beam that Isaac Sim shows in the sky's top right corner takes its own
    # pixels and the sky within 2 px of it out, and the sky next to the slab is left out too
    sem, inst = np.full((20, 20), 1, np.uint8), np.full((20, 20), SLAB, np.uint16)
    sem[:10], inst[:10] = L.SKY, 0
    ref_rgb = np.zeros((20, 20, 3), np.int16)
    ref_rgb[:10], ref_rgb[10:] = (100, 150, 200), (50, 50, 50)
    got_rgb = ref_rgb.copy()
    got_rgb[:4] += (2, -4, 0)
    got_rgb[4:8] += (0, 0, 5)
    got_rgb[8:12] = (0, 0, 0)
    ref = {"sem": sem, "inst": inst, "rgb": bgr(ref_rgb)}
    got = {"sem": sem.copy(), "inst": inst.copy(), "rgb": bgr(got_rgb)}
    got["sem"][0:2, 17:20], got["inst"][0:2, 17:20] = 2, BEAM
    s = K.rgb_stats(ref, got)
    assert s["sky"] == {"pixels": 140, "mean_abs": [120 / 140, 240 / 140, 400 / 140]}     # 60 and 80 sky pixels
    assert (s["pixels"], s["mean_abs"], s["within_share"]) == (160, [0.0, 0.0, 0.0], 1.0)    # the slab's rows 12-19
    assert s["per_class"]["slab"] == {"pixels": 160, "browser": [50.0, 50.0, 50.0], "isaac": [50.0, 50.0, 50.0]}


@pytest.mark.parametrize("change,words", [
    ({"exposure": 1.25}, "exposure"), ({"exposure": None}, "exposure"),
    ({"sun": {"sun_elevation": 41.0, "sun_azimuth": 200.0}}, "sun"), ({"sun": None}, "sun")])
def test_exposure_checked(tmp_path, monkeypatch, change, words):
    # enc.json's exposure must be the frames.json record's and its sun that of the draw's inset manifest on disk;
    # otherwise the key is refused before any image is read
    frames = [("c000_f0000", "target", synthetic_frame(), synthetic_frame()),
              ("c000_f0001", "walk", synthetic_frame(), synthetic_frame())]
    frames_json = synthetic_dataset(tmp_path, monkeypatch, "synth", frames, over={"c000_f0001": {"enc": change}})
    no_images_read(monkeypatch)
    with pytest.raises(ValueError, match=rf"^c000_f0001: enc.json's {words} "):
        K.compare_dataset(frames_json)


def test_report_gives_the_colour_statistics(tmp_path, monkeypatch, capsys):
    # every frame's colour statistics and their totals over the frames go into report.json and report.md; the colour
    # decides no pass, and report.md names each frame whose interior sky reached 3 levels in a channel
    shifted = synthetic_frame()
    shifted["rgb"][:10] = shifted["rgb"][:10] - 40      # Isaac Sim's sky 40 levels darker in every channel
    frames = [("c000_f0000", "target", synthetic_frame(), synthetic_frame()),
              ("c000_f0001", "walk", synthetic_frame(), shifted)]
    synthetic_dataset(tmp_path, monkeypatch, "synth", frames)
    K.main(["--dataset", "synth"])
    assert capsys.readouterr().out == "2/2 frames pass\n"
    report = report_of(tmp_path)
    rgb = [f["rgb"] for f in report["frames"]]
    assert all(sorted(r) == ["mean_abs", "median_abs", "per_class", "pixels", "sky", "within_share"] for r in rgb)
    assert min(rgb[1]["sky"]["mean_abs"]) >= 3 and report["frames"][1]["passes"]
    assert report["rgb_rules"] == {"edge_px": 2, "within_levels": 16, "sky_below_levels": 3}
    total = report["rgb_total"]
    assert total["pixels"] == sum(r["pixels"] for r in rgb) and total["sky"]["pixels"] == sum(
        r["sky"]["pixels"] for r in rgb)
    for k in range(3):
        assert total["mean_abs"][k] == pytest.approx(sum(r["mean_abs"][k] * r["pixels"] for r in rgb) / total["pixels"])
        assert total["sky"]["mean_abs"][k] == pytest.approx(
            sum(r["sky"]["mean_abs"][k] * r["sky"]["pixels"] for r in rgb) / total["sky"]["pixels"])
        column = [r["per_class"]["column"] for r in rgb]
        assert total["per_class"]["column"]["isaac"][k] == pytest.approx(
            sum(c["isaac"][k] * c["pixels"] for c in column) / total["per_class"]["column"]["pixels"])
    assert total["within_share"] == pytest.approx(
        sum(r["within_share"] * r["pixels"] for r in rgb) / total["pixels"])
    assert total["per_class"]["kicker"] == EMPTY_CLASS
    md = (tmp_path / "out" / "m3" / "synth" / "carryover" / "report" / "report.md").read_text(encoding="utf-8")
    colour = md[md.index("## Colour"):]
    assert "| mean absolute difference (red, green, blue) |" in colour   # the channels in words, no letters alone
    paragraph = colour.splitlines()[2]                  # the section's paragraph gives the edge margin once
    assert paragraph.startswith("The colour statistics compared ") and paragraph.count("2 px") == 1
    above = [f["key"] for f in report["frames"] if max(f["rgb"]["sky"]["mean_abs"]) >= 3]
    assert "c000_f0001" in above
    sentence = next(line for line in colour.splitlines() if "3 levels or more" in line)
    assert all(key in sentence for key in above) and md.splitlines()[-1] == "2/2 frames pass"


# Fix round 1 of M2 Task 14: the interior sky that Isaac Sim's kept HDR lights, the capture records of the inset pass,
# the look.py of rgb.png against the stage's, and the one helper that gives a draw's sun.

def test_hdr_sky_lit():
    # the interior sky of Isaac Sim's own labels (its sem sky, outside boundary_mask of its inst and sem with the
    # colour statistics' margin) whose kept HDR exceeds 0.01 in red, green or blue, the float16 values read as
    # float32: the path tracer's background floor (at most 0.0086) stays below it, and alpha never counts
    assert (K.SKY_LIT, K.EDGE_PX) == (0.01, 2)
    got = synthetic_frame()                             # sky on rows 0-9, its interior rows 0-7
    got["hdr"] = black_hdr((100, 100))
    assert K.hdr_sky_lit(got) == 0
    got["hdr"][0, 0, 0] = 0.02                          # the image's corner
    got["hdr"][3, 50, 1] = 1311 / 131072                # float16's 0.0100021 lies above 0.01
    got["hdr"][4, 50, 2] = 1310 / 131072                # and its 0.0099945 does not
    got["hdr"][5, 60, :3] = 0.0086
    got["hdr"][8, 50, 0] = got["hdr"][9, 20, 0] = 0.5   # within 2 px of the slab
    got["hdr"][50, 50, 0] = 0.9                         # the column
    got["hdr"][6, 70, 3] = 3.0                          # alpha
    assert K.hdr_sky_lit(got) == 2
    # Isaac Sim shows a beam on rows 0-1 at columns 40-59: its own pixels and the sky within 2 px of it are left out
    got["sem"][0:2, 40:60], got["inst"][0:2, 40:60] = 2, BEAM
    got["hdr"][1, 50, 0] = 0.3
    assert K.hdr_sky_lit(got) == 1


def test_report_gives_the_capture_records(tmp_path, monkeypatch, capsys):
    # report.json gives each frame's hdr_sky_lit and its total over the frames, and sums up the raw meta.json records
    # of the inset pass: the frames whose settle capture's labels were the kept capture's, the previous frame's or
    # neither, the largest difference of the two compared HDR captures and (fix round 2) the largest number of a
    # frame's pixels outside the tolerance, here from another frame; report.md gives them with the rule of the inset
    # pass and names each frame with lit interior sky pixels and its count, or says that no frame had one; none of it
    # decides a pass
    lit = synthetic_frame()
    lit["hdr"] = black_hdr((100, 100))
    lit["hdr"][0:2, 0:3, 0] = 0.5                       # 6 lit pixels of the interior sky
    lit["hdr"][9, 50, 1] = 0.5                          # within 2 px of the slab: not interior
    one = synthetic_frame()
    one["hdr"] = black_hdr((100, 100))
    one["hdr"][7, 99, 2] = 0.25
    frames = [("c000_f0000", "target", synthetic_frame(), synthetic_frame()),
              ("c000_f0001", "walk", synthetic_frame(), lit),
              ("c000_f0002", "walk", synthetic_frame(), synthetic_frame()),
              ("c000_f0003", "target", synthetic_frame(), one)]
    over = {"c000_f0001": {"meta": {"settle": {"captures": 1, "labels": "previous"},
                                    "hdr_repeat": repeat(12, 0.000732421875, 0)}},
            "c000_f0002": {"meta": {"settle": {"captures": 1, "labels": "other"},
                                    "hdr_repeat": repeat(3, 0.016357421875, 1)}},
            "c000_f0003": {"meta": {"hdr_repeat": repeat(40, 0.0078125, 2)}}}
    synthetic_dataset(tmp_path, monkeypatch, "synth", frames, over=over)
    K.main(["--dataset", "synth"])
    assert capsys.readouterr().out == "4/4 frames pass\n"
    report = report_of(tmp_path)
    assert [f["hdr_sky_lit"] for f in report["frames"]] == [0, 6, 0, 1] and report["hdr_sky_lit_total"] == 7
    assert report["captures"] == {"settle_labels": {"kept": 2, "previous": 1, "other": 1},
                                  "hdr_repeat_max_abs": 0.016357421875, "hdr_repeat_max_outside": 2,
                                  "hdr_rule": HDR_RULE}
    keys = list(report)
    assert keys.index("rgb_total") + 1 == keys.index("hdr_sky_lit_total") == keys.index("captures") - 1
    assert keys.index("captures") + 1 == keys.index("passed")
    report_md = tmp_path / "out" / "m3" / "synth" / "carryover" / "report" / "report.md"
    md = report_md.read_text(encoding="utf-8").splitlines()
    section = md[md.index("## Capture records"):]
    assert section[1] == "" and section[3] == "" and md.index("## Colour") < md.index("## Capture records")
    sentences = section[2].split(". ")
    assert ("The settle capture's labels equalled those of the kept capture in 2 frames, those of the previous "
            "frame's kept capture in 1 frame and neither in 1 frame") in sentences
    assert "The two compared HDR captures of a frame differed by at most 0.0163574 in red, green or blue" in sentences
    assert ("On at most 2 pixels of a frame they differed in red, green or blue by more than 0.002 plus 0.01 times "
            "the first one's value, which the inset pass allowed on up to a share of 0.0001 of a frame's pixels"
            ) in sentences
    assert sentences[-1].endswith(" exceeded 0.01 in red, green or blue on 6 pixels of c000_f0001 and 1 pixel of "
                                  "c000_f0003.")
    assert "c000_f0000" not in section[2] and "c000_f0002" not in section[2] and md[-1] == "4/4 frames pass"
    # a dataset without a lit interior sky pixel: report.md says that no frame had one
    synthetic_dataset(tmp_path, monkeypatch, "synth2", frames[:1])
    K.main(["--dataset", "synth2"])
    assert capsys.readouterr().out == "1/1 frames pass\n"
    assert report_of(tmp_path, "synth2")["hdr_sky_lit_total"] == 0
    assert report_of(tmp_path, "synth2")["captures"]["hdr_repeat_max_outside"] == 0
    report_md = tmp_path / "out" / "m3" / "synth2" / "carryover" / "report" / "report.md"
    md = report_md.read_text(encoding="utf-8").splitlines()
    text = md[md.index("## Capture records") + 2]
    assert text.endswith(" stayed at or below 0.01 in red, green and blue in every frame.")
    # M3 Task 18 (minor 245): a largest count of 0 reads "no pixel"
    assert "at most 0 in red, green or blue" in text and "pixels of a frame" not in text
    assert (" On no pixel of a frame did they differ in red, green or blue by more than 0.002 plus 0.01 times the "
            "first one's value, which the inset pass allowed on up to a share of 0.0001 of a frame's pixels.") in text


@pytest.mark.parametrize("change,words", [
    ({"settle": DROP}, "settle"), ({"settle": {"captures": 1}}, "settle"),
    ({"settle": {"captures": 1, "labels": "late"}}, "settle"), ({"hdr_repeat": DROP}, "hdr_repeat"),
    ({"hdr_repeat": {"pixels": 0}}, "hdr_repeat"), ({"hdr_repeat": {"pixels": 0, "max_abs": -1.0}}, "hdr_repeat"),
    ({"hdr_repeat": {"pixels": 0, "max_abs": "0"}}, "hdr_repeat"),
    ({"hdr_repeat": {"pixels": 0, "max_abs": True}}, "hdr_repeat"),
    ({"hdr_repeat": {"pixels": 0, "max_abs": float("nan")}}, "hdr_repeat"),
    ({"hdr_repeat": {"pixels": 0, "max_abs": 0.0}}, "hdr_repeat"),
    ({"hdr_repeat": {"pixels": 0, "max_abs": 0.0, "outside": -1}}, "hdr_repeat"),
    ({"hdr_repeat": {"pixels": 0, "max_abs": 0.0, "outside": 0.5}}, "hdr_repeat"),
    ({"hdr_repeat": {"pixels": 0, "max_abs": 0.0, "outside": "0"}}, "hdr_repeat"),
    ({"hdr_repeat": {"pixels": 0, "max_abs": 0.0, "outside": False}}, "hdr_repeat"),
    ({"hdr_repeat": {k: v for k, v in repeat(0, 0.0, 0).items() if k != "rtol"}}, "hdr_repeat"),
    ({"hdr_repeat": repeat(0, 0.0, 0, atol=-0.002)}, "hdr_repeat"),
    ({"hdr_repeat": repeat(0, 0.0, 0, allowed_share="0.0001")}, "hdr_repeat"),
    ({"hdr_repeat": repeat(0, 0.0, 0, rtol=True)}, "hdr_repeat"),
    ({"hdr_repeat": repeat(0, 0.0, 0, allowed_share=float("inf"))}, "hdr_repeat")],
    ids=["no settle", "settle without labels", "other settle labels", "no hdr_repeat", "hdr_repeat without max_abs",
         "negative max_abs", "max_abs a string", "max_abs a bool", "max_abs not a number", "hdr_repeat without outside",
         "negative outside", "outside not whole", "outside a string", "outside a bool", "no rtol", "negative atol",
         "allowed share a string", "rtol a bool", "allowed share not finite"])
def test_capture_records_checked(tmp_path, monkeypatch, change, words):
    # report.json sums up the settle and hdr_repeat records of the raw meta.json, so a meta.json without them, with
    # settle labels other than "kept", "previous" and "other", with an hdr_repeat max_abs that is not a finite number
    # of at least 0, or (fix round 2) with an hdr_repeat outside that is not a whole number of at least 0 is refused
    # with the key before any image is read
    frames = [("c000_f0000", "target", synthetic_frame(), synthetic_frame()),
              ("c000_f0001", "walk", synthetic_frame(), synthetic_frame())]
    frames_json = synthetic_dataset(tmp_path, monkeypatch, "synth", frames, over={"c000_f0001": {"meta": change}})
    no_images_read(monkeypatch)
    with pytest.raises(ValueError, match=rf"^c000_f0001: its raw meta.json records no {words} "):
        K.compare_dataset(frames_json)


def test_hdr_rule_from_the_records(tmp_path, monkeypatch, capsys):
    # M3 Task 18 (minor 245): report.md states the rule of the two compared HDR captures as meta.json's hdr_repeat
    # records it, and report.json gives it; a record of another rule than the first frame's is refused with its key
    # before any image is read
    frames = [("c000_f0000", "target", synthetic_frame(), synthetic_frame()),
              ("c000_f0001", "walk", synthetic_frame(), synthetic_frame())]
    rule = {"rtol": 0.02, "atol": 0.001, "allowed_share": 0.0005}
    over = {key: {"meta": {"hdr_repeat": repeat(0, 0.0, 0, **rule)}} for key, *_ in frames}
    synthetic_dataset(tmp_path, monkeypatch, "synth", frames, over=over)
    K.main(["--dataset", "synth"])
    assert capsys.readouterr().out == "2/2 frames pass\n"
    assert report_of(tmp_path)["captures"]["hdr_rule"] == rule
    md = (tmp_path / "out" / "m3" / "synth" / "carryover" / "report" / "report.md").read_text(encoding="utf-8")
    assert ("by more than 0.001 plus 0.02 times the first one's value, which the inset pass allowed on up to a share "
            "of 0.0005 of a frame's pixels.") in md
    over["c000_f0001"]["meta"]["hdr_repeat"] = repeat(0, 0.0, 0)
    frames_json = synthetic_dataset(tmp_path, monkeypatch, "synth2", frames, over=over)
    no_images_read(monkeypatch)
    with pytest.raises(ValueError, match=r"^c000_f0001: its raw meta.json records the HDR rule .* not that of "
                                         r"c000_f0000 "):
        K.compare_dataset(frames_json)


@pytest.mark.parametrize("code", [{"look.py": "0" * 16}, {"labels.py": "0" * 16}],
                         ids=["another look.py", "no look.py"])
def test_look_code_checked(tmp_path, monkeypatch, code):
    # enc.json's hash of look.py, whose sky, fog and tone curve made rgb.png, must be the hash of look.py that the
    # draw's inset manifest records, the look.py whose light the stage holds; otherwise the key is refused before any
    # image is read
    frames = [("c000_f0000", "target", synthetic_frame(), synthetic_frame()),
              ("c000_f0005", "walk", synthetic_frame(), synthetic_frame())]          # in the draw c000_d01
    frames_json = synthetic_dataset(tmp_path, monkeypatch, "synth", frames, stage_code={"c000_d01": code})
    no_images_read(monkeypatch)
    with pytest.raises(ValueError, match=r"^c000_f0005: enc.json's look.py "):
        K.compare_dataset(frames_json)


def test_compare_takes_the_sun_from_encode(tmp_path, monkeypatch):
    # compare checks enc.json's sun against encode.draw_sun of the draw, the helper that encode's look_inputs uses too
    frames = [("c000_f0000", "target", synthetic_frame(), synthetic_frame())]
    frames_json = synthetic_dataset(tmp_path, monkeypatch, "synth", frames)
    assert K.compare_dataset(frames_json)["passed"] == 1
    monkeypatch.setattr(E, "draw_sun", lambda draw: {"sun_elevation": 10.0, "sun_azimuth": 20.0})
    no_images_read(monkeypatch)
    with pytest.raises(ValueError, match=r"^c000_f0000: enc.json's sun .* is not the sun \{'sun_elevation': 10.0, "):
        K.compare_dataset(frames_json)


# M3 Task 16: the site content left out of both renders, the alignment limit, the stage manifests' scene_draw and
# frames.json's sha256 in the raw records (pipeline-1), and --draws.

@pytest.mark.parametrize("width,count,expected", [(1920, 49, []), (1920, 50, []), (1920, 51, ["alignment"]),
                                                  (960, 25, []), (960, 26, ["alignment"]), (1280, 33, []),
                                                  (1280, 34, ["alignment"]), (100, 2, []), (100, 3, ["alignment"]),
                                                  (3840, 100, []), (3840, 101, ["alignment"])])
def test_alignment_limit(width, count, expected):
    stats = {"kept": 1000, "other": 0, "cross_tier": 0, "depth_within_3mm": 1.0, "alignment": count, "width": width}
    assert K.fails_on(stats) == expected
    assert K.fails_on({**stats, "other": 2, "alignment": 10 ** 6}) == ["other", "alignment"]
    with pytest.raises(ValueError, match="width"):
        K.fails_on({k: v for k, v in stats.items() if k != "width"})
    assert (K.LIMITS["alignment"], K.ALIGN_WIDTH, K.LIMIT_WORDS["alignment"]) == (50, 1920, "alignment count")
    assert K.alignment_limit(width) == pytest.approx(50 * width / 1920)


def test_alignment_full_frame():
    # synthetic_frame enlarged to 1080 x 1920 (INTER_NEAREST); interior ground pixels shown as the slab at the ground's
    # depth are same-tier ties that count for the alignment: 50 pass, 51 fail on the alignment count alone
    big = {name: cv2.resize(a, (1920, 1080), interpolation=cv2.INTER_NEAREST) for name, a in synthetic_frame().items()}
    for n, expected in ((50, []), (51, ["alignment"])):
        got = copy.deepcopy(big)
        rows, cols = np.divmod(np.arange(n), 40)
        got["sem"][950 + rows, 100 + cols], got["inst"][950 + rows, 100 + cols] = 1, SLAB
        s = K.compare_frame(big, got, hosts=hosts())
        assert (s["width"], s["alignment"], s["tie"], s["other"], s["cross_tier"]) == (1920, n, n, 0, 0)
        assert K.fails_on(s) == expected


def test_site_left_out_either_render():
    # a pixel where either render shows material or worker is left out: the browser's counted in clutter, Isaac Sim's in
    # site_isaac, both in site_shared; such pixels never count as other or for the alignment
    ref, got = synthetic_frame(), synthetic_frame()
    got["sem"][85:87, 10:15], got["inst"][85:87, 10:15] = 11, 2000      # Isaac's material on the browser's ground: 10
    ref["sem"][12:15, 40:45], ref["inst"][12:15, 40:45] = 12, 2001      # the browser's worker, Isaac's slab: 15
    for f in (ref, got):                                                # both show material: 15
        f["sem"][90:93, 50:55], f["inst"][90:93, 50:55] = 11, 2002
    s = K.compare_frame(ref, got)
    assert (s["clutter"], s["site_isaac"], s["site_shared"], s["width"]) == (30, 25, 15, 100)
    assert (s["kept"], s["other"], s["alignment"]) == (10000 - 40, 0, 0) and K.frame_passes(s)
    assert list(s["per_class"]) == [K.class_name(c) for c in K.KEEP]
    assert K.SITE_FIELDS == ("site_isaac", "site_shared")
    assert not set(K.SITE_FIELDS + ("width",)) & set(K.LABEL_FIELDS)


def test_report_alignment(tmp_path, monkeypatch):
    shifted = synthetic_frame()
    shifted["sem"][10, :] = 255; shifted["inst"][10, :] = 0             # 100 px at a width of 100 px: above 2.6 px
    synthetic_dataset(tmp_path, monkeypatch, "synth", [("c000_f0000", "target", synthetic_frame(), synthetic_frame()),
                                                       ("c000_f0001", "target", synthetic_frame(), shifted)])
    K.main(["--dataset", "synth"])
    out = tmp_path / "out" / "m3" / "synth" / "carryover" / "report"
    report = read_json(out / "report.json")
    assert report["limits"] == {"other": 0.001, "cross_tier": 0.0005, "depth_within_3mm": 0.99, "alignment": 50}
    assert report["alignment_width"] == 1920 and [f["width"] for f in report["frames"]] == [100, 100]
    assert [f["fails_on"] for f in report["frames"]] == [[], ["alignment"]] and report["passed"] == 1
    md = (out / "report.md").read_text(encoding="utf-8")
    assert "no limit applies" not in md
    assert ("and its alignment count at most 50 px at a frame width of 1920 px, in proportion to its own width"
            in md)
    assert ("- c000_f0001 (target) broke the limit on the alignment count with 100 px against 2.60417 px at its "
            "width of 100 px.") in md
    assert "site content" in md.splitlines()[2]
    header = [cell.strip() for cell in md.splitlines()[4].strip("|").split("|")]
    at = header.index("clutter")
    assert header[at + 1:at + 3] == ["site (Isaac Sim)", "site (both)"]
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in label_table(md.splitlines())
            if line.startswith("| c000_f")]
    assert [row[at:at + 3] + [row[header.index("pass")]] for row in rows] == [["0", "0", "0", "yes"],
                                                                              ["0", "0", "0", "no"]]
    assert "c000_f0001_fail.jpg" in os.listdir(out / "sheets")


def test_broken_text_branches():
    frame = {"fails_on": ["alignment", "depth_within_3mm"], "alignment": 60, "width": 1920, "depth_pixels": 10,
             "depth_within_3mm": 0.5}
    assert K._broken_text(frame) == ("the limit on the alignment count with 60 px against 50 px at its width of 1920 "
                                     "px and the depth limit with a share of 50.00 %")
    with pytest.raises(ValueError, match="kept_share"):
        K._broken_text({"fails_on": ["kept_share"]})


@pytest.mark.parametrize("flavour", ["inset", "flat"])
def test_compare_refuses_other_scene_draw(tmp_path, monkeypatch, flavour):
    # pipeline-1: a draw whose inset or flat manifest's scene_draw differs from a frames.json record of the draw is
    # refused, naming the draw, before any image is read
    frames = [("c000_f0000", "target", synthetic_frame(), synthetic_frame()),
              ("c052_f0045", "drone", synthetic_frame(), synthetic_frame())]
    frames_json = synthetic_dataset(tmp_path, monkeypatch, "synth", frames)
    path = stage_manifest("synth", "c052_d09", flavour)
    manifest = read_json(path)
    write_json(path, dict(manifest, scene_draw=dict(manifest["scene_draw"], sun_elevation=41.0)))
    no_images_read(monkeypatch)
    with pytest.raises(ValueError, match=rf"c052_d09: .*{flavour}.*scene_draw"):
        K.compare_dataset(frames_json)


@pytest.mark.parametrize("change", [{"meta": {"frames_json_sha256": "0" * 64}},
                                    {"flat": {"frames_json_sha256": "0" * 64}},
                                    {"meta": {"frames_json_sha256": DROP}}],
                         ids=["meta.json of another frames.json", "flat.json of another frames.json",
                              "meta.json without frames_json_sha256"])
def test_frames_json_sha_checked(tmp_path, monkeypatch, change):
    # pipeline-1: each raw record names the sha256 of the frames.json that the render read; compare refuses a raw
    # record of another frames.json, naming the key, before any image is read
    frames = [("c000_f0000", "target", synthetic_frame(), synthetic_frame()),
              ("c000_f0001", "walk", synthetic_frame(), synthetic_frame())]
    frames_json = synthetic_dataset(tmp_path, monkeypatch, "synth", frames, over={"c000_f0001": change})
    no_images_read(monkeypatch)
    with pytest.raises(ValueError, match="c000_f0001: .*frames_json_sha256"):
        K.compare_dataset(frames_json)


def test_draws_option(tmp_path, monkeypatch, capsys):
    # --draws keeps the records of the named draws, each of which frames.json must hold
    frames = [("c000_f0000", "target", synthetic_frame(), synthetic_frame()),
              ("c052_f0045", "drone", synthetic_frame(), synthetic_frame()),
              ("c052_f0046", "walk", synthetic_frame(), synthetic_frame())]
    synthetic_dataset(tmp_path, monkeypatch, "synth", frames)
    for draws in ("c052_d09,c099_d00", "c052_d09,", ""):
        with pytest.raises(ValueError, match="draw"):
            K.main(["--dataset", "synth", "--draws", draws])
    assert not (tmp_path / "out" / "m3" / "synth" / "carryover" / "report").exists()
    K.main(["--dataset", "synth", "--draws", "c052_d09"])
    assert capsys.readouterr().out == "2/2 frames pass\n"
    report = report_of(tmp_path)
    assert [f["key"] for f in report["frames"]] == ["c052_f0045", "c052_f0046"]
    assert report["frames_json_sha256"] == file_sha(tmp_path / "out" / "m3" / "synth" / "frames.json")


def test_against_compares_site_fields_when_the_earlier_frame_holds_them():
    # --against compares M3's site counts and width only where the earlier frame holds them, so that an M2 report gives
    # no missing field
    fields = {name: 1 for name in K.LABEL_FIELDS + K.DEPTH_FIELDS}
    here = [{"key": "c000_f0000", **fields, "site_isaac": 5, "site_shared": 2, "width": 100}]
    m2_like = {"frames": [{"key": "c000_f0000", **fields}]}
    m3_like = {"frames": [{**here[0], "site_isaac": 4, "width": 1920}]}
    assert K.against(here, ("m2", "0" * 64, m2_like))["differences"] == []
    assert K.against(here, ("m3", "0" * 64, m3_like))["differences"] == [
        {"key": "c000_f0000", "field": "site_isaac", "here": 5, "there": 4},
        {"key": "c000_f0000", "field": "width", "here": 100, "there": 1920}]


# M3 Task 17: each site item's pixels against its box, reported beside the label comparison.

BOX_POSE = {"x": 0.0, "y": 0.0, "z": 1.5, "yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0}


def box_item(item_id, centre, a=0.3, b=0.25, half_height=0.25, kind="debris", cls="material", group="browser"):
    """A site item of site.json's form whose box, axis-aligned (u along +x), has its centre at centre (x, y, z), the
    half lengths a (along x) and b (along y) and the half height half_height."""
    return {"id": item_id, "group": group, "kind": kind, "cls": cls,
            "obb": {"cx": centre[0], "cy": centre[1], "ux": 1.0, "uy": 0.0, "a": a, "b": b},
            "z0": centre[2] - half_height, "z1": centre[2] + half_height}


def box_scene(item_id=5000, **kw):
    """BOX_POSE and an item whose box centre lies 10 m deep along the ray of pixel (50, 50), so that a 100 x 100 frame
    (the top left of the camera's image) sees the whole box."""
    origin = np.array([BOX_POSE["x"], BOX_POSE["y"], BOX_POSE["z"]])
    centre = origin + 10.0 * E.pixel_directions(BOX_POSE, np.array([50]), np.array([50]))[0]
    return BOX_POSE, box_item(item_id, centre, **kw)


def entry_depth(origin, dirs, item):
    """The test's own slab test: the depth along the optical axis (dirs' optical component is 1) at which each ray
    enters the item's axis-aligned box, inf where it misses."""
    obb = item["obb"]
    lows = np.array([obb["cx"] - obb["a"], obb["cy"] - obb["b"], item["z0"]])
    highs = np.array([obb["cx"] + obb["a"], obb["cy"] + obb["b"], item["z1"]])
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (lows - origin) / dirs, (highs - origin) / dirs
    near, far = np.nanmax(np.minimum(t1, t2), axis=1), np.nanmin(np.maximum(t1, t2), axis=1)
    return np.where((near <= far) & (far > 0), np.maximum(near, 0.0), np.inf)


def render_items(pose, items, shape=(100, 100)):
    """A frame (sem, inst, depth in mm, depth_m) of the items' boxes seen from pose against the sky: each pixel shows
    the nearest box that its ray enters (sem the item's class, inst its id + 1, the depths of the entry point)."""
    rows, cols = np.indices(shape)
    dirs = E.pixel_directions(pose, rows.ravel(), cols.ravel())
    origin = np.array([pose["x"], pose["y"], pose["z"]])
    best = np.full(rows.size, np.inf)
    sem, inst = np.full(rows.size, 255, np.uint8), np.zeros(rows.size, np.uint16)
    for item in items:
        t = entry_depth(origin, dirs, item)
        nearer = t < best
        best[nearer] = t[nearer]
        sem[nearer], inst[nearer] = (11 if item["cls"] == "material" else 12), item["id"] + 1
    hit = np.isfinite(best)
    depth_m = np.where(hit, best, 0.0).astype(np.float32)
    depth = np.where(hit, np.round(best * 1000), 0).astype(np.uint16)
    return {"sem": sem.reshape(shape), "inst": inst.reshape(shape), "depth": depth.reshape(shape),
            "depth_m": depth_m.reshape(shape)}


def test_box_excess_of():
    item = box_item(1, (10.0, 0.0, 1.0), a=0.5, b=0.25, half_height=0.5)
    points = np.array([[10.0, 0.0, 1.0], [10.6, 0.0, 1.0], [10.0, -0.35, 1.0], [10.0, 0.0, 0.4], [9.0, 1.0, 2.0]])
    assert K.box_excess_of(points, item) == pytest.approx([0.0, 0.1, 0.1, 0.1, 0.75])
    turned = dict(item, obb=dict(item["obb"], ux=0.0, uy=1.0))           # u along +y: a across x now
    assert K.box_excess_of(np.array([[10.0, 0.6, 1.0]]), turned) == pytest.approx([0.1])
    assert (K.BOX_TOL_M, K.MIN_PIXELS) == (0.001, 100)


def test_box_check_synthetic():
    pose, item = box_scene()
    got, ref = render_items(pose, [item]), render_items(pose, [item])
    s = K.site_frame(ref, got, pose, [item])
    (rec,) = s["items"]
    assert (s["site_outside"], s["site_class_wrong"], s["site_unknown"], s["browser_outside"]) == (0, 0, 0, 0)
    assert rec["id"] == item["id"] and rec["isaac_px"] == rec["browser_px"] > 500
    assert (rec["outside"], rec["outside_edge"], rec["class_wrong"]) == (0, 0, 0) and rec["excess_max_mm"] < 0.01
    assert set(rec) == {"id", "group", "kind", "cls", "isaac_px", "browser_px", "outside", "outside_edge",
                        "excess_max_mm", "class_wrong", "fill_isaac", "fill_browser"}
    edge = K.boundary_mask(got["inst"], got["sem"])
    mine = got["inst"] == item["id"] + 1
    rows, cols = np.nonzero(mine & ~edge)                                 # an interior pixel 2 mm nearer: outside
    moved = copy.deepcopy(got)
    moved["depth_m"][rows[len(rows) // 2], cols[len(rows) // 2]] -= 0.002
    s = K.site_frame(ref, moved, pose, [item])
    assert (s["site_outside"], s["items"][0]["outside"], s["items"][0]["id"]) == (1, 1, item["id"])
    assert 1.0 < s["items"][0]["excess_max_mm"] < 2.5
    rows, cols = np.nonzero(mine & edge)                                  # the same on an edge pixel: apart
    moved = copy.deepcopy(got)
    moved["depth_m"][rows[0], cols[0]] -= 0.002
    s = K.site_frame(ref, moved, pose, [item])
    assert (s["site_outside"], s["items"][0]["outside"], s["items"][0]["outside_edge"]) == (0, 0, 1)


def test_box_check_class_and_ids():
    pose, item = box_scene()
    got, ref = render_items(pose, [item]), render_items(pose, [item])
    rows, cols = np.nonzero(got["inst"] == item["id"] + 1)
    got["sem"][rows[0], cols[0]] = 12                                     # an item pixel of the worker class
    got["inst"][rows[-1], cols[-1]] = 4321                                # a site pixel of no shown item
    s = K.site_frame(ref, got, pose, [item])
    assert (s["site_class_wrong"], s["site_unknown"], s["items"][0]["class_wrong"]) == (1, 1, 1)


def test_box_check_fails_frame():
    clean = {"site_outside": 0, "site_class_wrong": 0, "site_unknown": 0}
    assert K.site_box_fails(clean) is False
    for name in clean:
        assert K.site_box_fails({**clean, name: 1}) is True
        with pytest.raises(ValueError, match=name):
            K.site_box_fails({k: v for k, v in clean.items() if k != name})
    stats = {"kept": 1000, "other": 0, "cross_tier": 0, "depth_within_3mm": 1.0, "alignment": 0, "width": 100,
             "site_outside": 5, "site_class_wrong": 1, "site_unknown": 1}
    assert K.fails_on(stats) == []                                        # the box check decides no label pass


def test_report_names_a_box_failure(tmp_path, monkeypatch):
    # one frame fails only the box check: Isaac Sim shows pixels of a hidden added kind's item, which count as site
    # pixels of no shown item; the frame still passes the label comparison and report.md's site section names it
    shown = box_item(1100, (5.0, 0.0, 1.0))
    hidden = box_item(1200, (6.0, 1.0, 1.0), kind="cone", group="added")
    site = {"items": [shown, hidden], "groups": {
        "browser": {"on": True, "kinds": {"debris": {"on": True}}},
        "added": {"on": False, "kinds": {"cone": {"on": False}}}}}
    seen = synthetic_frame()
    seen["sem"][85:90, 10:20], seen["inst"][85:90, 10:20] = 11, hidden["id"] + 1     # 50 pixels of the hidden cone
    synthetic_dataset(tmp_path, monkeypatch, "synth", [("c000_f0000", "target", synthetic_frame(), synthetic_frame()),
                                                       ("c000_f0001", "target", synthetic_frame(), seen)],
                      site={"c000_d00": site})
    K.main(["--dataset", "synth"])
    report = report_of(tmp_path)
    frames = report["frames"]
    assert [f["passes"] for f in frames] == [True, True] and report["passed"] == 2
    assert [f["site_box_passes"] for f in frames] == [True, False] and report["site_box"] == {"frames": 2, "passed": 1}
    assert (frames[1]["site_unknown"], frames[1]["site_outside"], frames[1]["site_class_wrong"]) == (50, 0, 0)
    md = (tmp_path / "out" / "m3" / "synth" / "carryover" / "report" / "report.md").read_text(encoding="utf-8")
    site_md = md[md.index("## Site content"):]
    assert ("- c000_f0001 (target) failed the box check with 0 pixels outside their item's box, 0 pixels of another "
            "class than their item's and 50 site pixels of no shown item.") in site_md
    assert "c000_f0000 (target) failed" not in site_md


def test_site_json_sha_checked(tmp_path, monkeypatch):
    # the draw's site.json must have the sha256 that its inset manifest names, checked before any image is read
    frames_json = synthetic_dataset(tmp_path, monkeypatch, "synth",
                                    [("c000_f0000", "target", synthetic_frame(), synthetic_frame())])
    site_json = read_json(stage_manifest("synth", "c000_d00", "inset"))["site"]["manifest"]
    with open(site_json, "ab") as f:
        f.write(b" ")
    no_images_read(monkeypatch)
    with pytest.raises(ValueError, match="c000_d00: .*site.json"):
        K.compare_dataset(frames_json)


def test_fill():
    pose, item = box_scene()
    full = render_items(pose, [item])
    half = copy.deepcopy(full)                  # the model covers the box's left half; the sky shows on the right
    mine = full["inst"] == item["id"] + 1
    rows, cols = np.nonzero(mine)
    split = int(np.median(cols))
    right = mine & (np.arange(100)[None, :] >= split)
    half["sem"][right], half["inst"][right], half["depth"][right], half["depth_m"][right] = 255, 0, 0, 0.0
    covered = int(np.count_nonzero(mine & ~right)) / int(np.count_nonzero(mine))
    assert covered == pytest.approx(0.5, abs=0.01)
    (rec,) = K.site_frame(full, half, pose, [item])["items"]
    assert rec["fill_isaac"] == pytest.approx(covered, abs=1e-9) and rec["fill_isaac"] == pytest.approx(0.5, abs=0.01)
    assert rec["fill_browser"] == pytest.approx(1.0)
    origin = np.array([pose["x"], pose["y"], pose["z"]])
    centre = origin + 30.0 * E.pixel_directions(pose, np.array([20]), np.array([20]))[0]
    tiny = box_item(7000, centre, a=0.05, b=0.05, half_height=0.05)       # a box of a few pixels at 30 m
    frame = render_items(pose, [tiny])
    (rec,) = K.site_frame(frame, frame, pose, [tiny])["items"]
    assert 0 < rec["isaac_px"] < K.MIN_PIXELS and (rec["fill_isaac"], rec["fill_browser"]) == (None, None)


def test_presence():
    def rec(kind, isaac, browser):
        return {"id": 1, "group": "browser", "kind": kind, "cls": "material", "isaac_px": isaac, "browser_px": browser,
                "outside": 0, "outside_edge": 0, "excess_max_mm": 0.0, "class_wrong": 0, "fill_isaac": None,
                "fill_browser": None}

    entries = [("k1", rec("debris", 0, 1)), ("k1", rec("debris", 1, 0)), ("k2", rec("debris", 99, 100)),
               ("k2", rec("debris", 100, 100)), ("k3", rec("bucket", 100, 99))]
    summary = K.site_summary(entries)["kinds"]
    assert summary["debris"]["presence"] == {"browser": [3, 2], "isaac": [3, 1], "both": [2, 1]}
    assert summary["bucket"]["presence"] == {"browser": [1, 0], "isaac": [1, 1], "both": [1, 0]}


def test_browser_box():
    pose, item = box_scene()
    ref, got = render_items(pose, [item]), render_items(pose, [item])
    s = K.site_frame(ref, got, pose, [item])
    assert s["browser_outside"] == 0 and s["browser_excess_max_mm"] <= 1.0      # millimetre depths within 1 mm
    rows, cols = np.nonzero((ref["inst"] == item["id"] + 1) & ~K.boundary_mask(ref["inst"], ref["sem"]))
    ref["depth"][rows[0], cols[0]] -= 3                                   # 3 mm nearer: outside by about 3 mm
    s = K.site_frame(ref, got, pose, [item])
    assert s["browser_outside"] == 1 and 2.0 < s["browser_excess_max_mm"] < 4.0
    assert s["site_outside"] == 0                                         # the browser's test decides nothing


def test_box_window_behind_the_camera():
    # a box wholly behind the camera gets an empty window, since no ray enters it (the pre-render review: the whole
    # frame cost about ten times the box check's time); one that the camera's plane cuts gets the whole frame; one in
    # front gets the bounds of its projection widened by a pixel, which hold every pixel of its render and at most four
    # more per axis; the box moves in steps of about an eighth of a pixel, so that its edges fall in either half of a
    # pixel
    behind = box_item(1, (-5.0, 0.0, 1.5))                        # BOX_POSE looks along +x
    assert K._box_window(behind, BOX_POSE, (1080, 1920)) == (slice(0, 0), slice(0, 0))
    cut = box_item(2, (0.0, 0.0, 1.5), a=1.0)
    assert K._box_window(cut, BOX_POSE, (1080, 1920)) == (slice(0, 1080), slice(0, 1920))
    pose, front = box_scene(a=0.1, b=0.1, half_height=0.1)          # about 40 x 30 px, inside the 100 x 100 frame
    middle = (front["z0"] + front["z1"]) / 2
    for step in range(8):
        item = box_item(front["id"], (front["obb"]["cx"], front["obb"]["cy"] + 0.0013 * step, middle + 0.0013 * step),
                        a=0.1, b=0.1, half_height=0.1)
        rows, cols = K._box_window(item, pose, (100, 100))
        assert 0 < rows.start and rows.stop < 100 and 0 < cols.start and cols.stop < 100
        hit_rows, hit_cols = np.nonzero(render_items(pose, [item])["inst"] == item["id"] + 1)
        assert rows.start <= hit_rows.min() and hit_rows.max() < rows.stop
        assert cols.start <= hit_cols.min() and hit_cols.max() < cols.stop
        assert rows.stop - rows.start - (hit_rows.max() - hit_rows.min() + 1) <= 4
        assert cols.stop - cols.start - (hit_cols.max() - hit_cols.min() + 1) <= 4


def test_against_text_names_the_site_fields():
    # the pre-render review: from M3 --against also compares the site counts and the width where the earlier report
    # holds them, and report.md says so
    found = {"report": "work/out/isaac/m3/x/report.json", "keys": 2, "equal": 2, "only_here": [], "only_there": [],
             "differences": []}
    lines = K._against_md(found)
    assert lines[2] == ("The label and depth fields of this report, and its site counts and width where the earlier "
                        "report holds them, were compared with those of work/out/isaac/m3/x/report.json for the 2 keys "
                        "that both reports hold; 2 of them were equal in every field.")
    assert lines[3:] == ["", "No compared field differed.", ""]


# M4 Task 15: explained exceptions, the variant and the draws in the report, and a plain line on items outside boxes

def other_frame():
    other = synthetic_frame()                                           # a wall behind the column: 400 other pixels
    other["inst"][40:60, 40:60] = WALL
    other["sem"][40:60, 40:60] = 4
    other["depth"][40:60, 40:60] += 500
    other["depth_m"][40:60, 40:60] += 0.5
    return other


@NEEDS_SCENE
def test_passing_frames_unchanged(tmp_path, monkeypatch):
    # the explanation builds the base scene's geometry of the record's scene draw, so the synthetic draw names its
    # storeys' states and clutter density as frame_ref's records do
    monkeypatch.setitem(globals(), "SCENE_DRAW", {**SCENE_DRAW, "requested": ["concrete"] * 6, "mixed": [None] * 6,
                                                  "clutter_density": 1.5})
    frames = [("c000_f0000", "target", synthetic_frame(), synthetic_frame()),
              ("c000_f0001", "walk", synthetic_frame(), other_frame()),
              ("c000_f0002", "walk", synthetic_frame(), synthetic_frame())]
    frames_json = synthetic_dataset(tmp_path, monkeypatch, "synth", frames)
    plain = K.compare_dataset(frames_json)
    explained = K.compare_dataset(frames_json, explain=True)
    assert "explained" not in plain and plain["explain"] is False and explained["explain"] is True
    for a, b in zip(plain["frames"], explained["frames"]):
        if a["passes"]:
            assert a == b                                               # a passing frame is not touched
        else:
            assert {k: v for k, v in b.items() if k not in ("explained", "explanation")} == a
            assert "explanation" not in a
            assert set(b["explanation"]) == {"reason", "explained", "set_aside", "categories_after", "passes_after"}
            assert b["explained"] == b["explanation"]["explained"]
    assert explained["passed"] == plain["passed"] == 2
    assert explained["explained"] == sum(f.get("explained", False) for f in explained["frames"])
    assert plain["variant"] == explained["variant"] == "carryover"


def test_report_names_variant_and_draws(tmp_path, monkeypatch, capsys):
    frames = [("c000_f0000", "target", synthetic_frame(), synthetic_frame()),
              ("c000_f0005", "walk", synthetic_frame(), synthetic_frame())]   # c000_d00 and c000_d01
    synthetic_dataset(tmp_path, monkeypatch, "synth", frames)
    K.main(["--dataset", "synth", "--draws", "c000_d01"])
    out = tmp_path / "out" / "m3" / "synth" / "carryover" / "report"
    report = read_json(out / "report.json")
    assert report["variant"] == "carryover" and report["draws"] == ["c000_d01"] and report["total"] == 1
    md = (out / "report.md").read_text(encoding="utf-8")
    assert "variant carryover" in md and "c000_d01" in md


def test_report_md_plain_outside_line():
    site = {"outside": [{"id": 12, "kind": "bucket", "key": "c000_f0001", "outside": 40, "excess_max_mm": None},
                        {"id": 13, "kind": "brick stack", "key": "c000_f0002", "outside": 5, "excess_max_mm": 3.0}]}
    line = K._outside_sentence(site)
    assert "at most none" not in line and not line.startswith("Items outside their boxes:")
    assert "item 12 (bucket) in c000_f0001" in line and "3.0 mm" in line and line.endswith(".")

