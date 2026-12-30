"""The browser encodings (encode) and the encoder of M2's raw frame folders (M2 Tasks 9 and 14).

Every raw folder, stage manifest and base manifest is synthetic, in pytest's tmp_path, with paths.ISX_OUT moved there.
"""
import hashlib
import io
import json
import math
import os
import platform

import cv2
import numpy as np
import pytest

import camera as C
import croprule
import encode as E
import labels as L
import look
import paths as P
from conftest import import_closure

DATASET = "synth"
DRAW, OTHER_DRAW = "c000_d00", "c052_d09"
ELEMENT, PANEL, PROP = "/World/Building/Storey_1/E0000", "/World/Parts/E0000/panel", "/World/Parts/Prop_0000/outer_0"
# the regions of fake_raw_frame: (rows and columns, semantic id, class, instance id, prim path, inst.png value, the
# flat pass's depth); the column's body, a panel of the same column (its host, id 0) and the page's first prop
REGIONS = {"column": (np.s_[1:3, 2:4], 2, 7, ELEMENT, 1, 2.5), "panel": (np.s_[0:1, 0:2], 3, 8, PANEL, 1, 2.0),
           "prop": (np.s_[3:4, 4:6], 4, 9, PROP, 935, 3.0)}
CODE = {"column": 3, "panel": 6, "prop": 9}
RAW = ("raw.npz", "hdr.npy", "labels.json", "meta.json", "depth_flat.npy", "flat.json")
WRITTEN = ("sem.png", "inst.png", "depth.png", "depth_m.npy", "rgb.png")
# M2 Task 14: the frame's pose and exposure, which meta.json copies from frames.json, the draw's sun, which the stage
# manifests' scene_draw holds and meta.json copies, and the linear colour of fake_raw_frame's hdr.npy on every pixel
POSE = {"x": 2.0, "y": -3.0, "z": 4.0, "h": 1.5, "yaw_deg": 20.0, "pitch_deg": -15.0, "roll_deg": 1.0}
EXPOSURE = 0.85
SUN = {"sun_elevation": 40.0, "sun_azimuth": 200.0}
HDR = (0.5, 0.25, 0.125, 1.0)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path) -> str:
    with open(path, "rb") as f:
        return sha(f.read())


def write_json(path, obj):
    """obj as JSON in the file path, its folder made when missing; returns path as a string."""
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    return str(path)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def files_in(folder) -> dict:
    """{file name: bytes} of the files in folder."""
    out = {}
    for name in os.listdir(folder):
        with open(os.path.join(folder, name), "rb") as f:
            out[name] = f.read()
    return out


def posix(path):
    return str(path).replace("\\", "/")


def manifest_path(draw, flavour):
    return os.path.join(P.ISX_OUT, "m3", "carryover", "stages", DATASET, draw, flavour, "manifest.json")


def setup(tmp_path, monkeypatch, draws=(DRAW, OTHER_DRAW), base_values=None):
    """paths.ISX_OUT at tmp_path / "isx"; the base manifest tmp_path / "base" / "manifest.json" (scene SCENE_ID,
    path_value base_values or ELEMENT's 1 and the ground's 0); and per draw its inset and flat stage manifests in
    ISX_OUT/m3/carryover/stages/synth/<draw>/<flavour>/, as draw_usd.py writes them: dataset, draw, flavour, the base
    entry, the stage file and its sha256 ("a" or "b" * 64 for draw 0, "c" or "d" * 64 for the others), the draw's
    scene_draw (its sun SUN and its seeds) and path_value (PANEL's 1 and PROP's 935). Returns the base manifest's
    path."""
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx"))
    base = write_json(tmp_path / "base" / "manifest.json", {
        "scene_id": P.SCENE_ID, "path_value": base_values or {ELEMENT: 1, "/World/Ground": 0}})
    for n, draw in enumerate(draws):
        for flavour, letter in (("inset", "ac"[min(n, 1)]), ("flat", "bd"[min(n, 1)])):
            folder = os.path.dirname(manifest_path(draw, flavour))
            write_json(manifest_path(draw, flavour), {
                "dataset": DATASET, "draw": draw, "flavour": flavour,
                "base": {"manifest": posix(base), "manifest_sha256": file_sha(base), "usd": "C:/base/scene.usdc",
                         "usd_sha256": "e" * 64},
                "usd": posix(os.path.join(folder, "stage.usdc")), "usd_sha256": letter * 64,
                "scene_draw": {"seeds": {"geometry": n, "plywood": 1, "clutter": 2}, **SUN},
                "path_value": {PANEL: 1, PROP: 935}})
    return base


def raw_folder(key):
    return os.path.join(P.ISX_OUT, "m3", "carryover", "raw", DATASET, key)


def encoded_folder(key):
    return os.path.join(P.ISX_OUT, "m3", "carryover", "encoded", DATASET, key)


def fake_raw_frame(key, draw=DRAW, defect=None, instance=None):
    """The raw folder ISX_OUT/m3/carryover/raw/synth/<key> of the passes of render_frames at 4 x 6 pixels, made with its
    parents; returns it as a string. The inset pass writes raw.npz (rgba, sem, inst and depth), hdr.npy (float16 HDR
    of the colour HDR on every pixel), labels.json and last meta.json {"key", "draw", "pose" (POSE), "exposure"
    (EXPOSURE), "sun" (SUN), "usd_sha256" and "manifest_sha256" (those of the draw's inset stage and manifest on disk),
    "hdr_sha256" (hdr.npy's)}; the flat pass writes depth_flat.npy and last flat.json (the same for the flat stage,
    without the pose, exposure, sun and hdr.npy). The REGIONS lie on background (ids 0, depth inf). raw.npz's depth is
    0.1 m less than the flat pass's, so a depth.png taken from it shows, and rgba is (R 200, G 100, B 50, A 255).
    instance replaces labels.json's instance map. The defect "no_meta" or "no_flat" leaves out meta.json or flat.json;
    "usd", "manifest", "usd_flat" and "manifest_flat" write another sha256 into meta.json or flat.json; "hdr" another
    hdr_sha256 into meta.json; "sun" another sun, "exposure" no exposure and "pose" no pose."""
    folder = raw_folder(key)
    os.makedirs(folder)
    sem, inst = np.zeros((4, 6), np.uint32), np.zeros((4, 6), np.uint32)
    depth = np.full((4, 6), np.inf, np.float32)
    for region, sem_id, inst_id, _, _, d in REGIONS.values():
        sem[region], inst[region], depth[region] = sem_id, inst_id, d
    rgba = np.empty((4, 6, 4), np.uint8)
    rgba[...] = (200, 100, 50, 255)
    np.savez_compressed(os.path.join(folder, "raw.npz"), rgba=rgba, sem=sem, inst=inst,
                        depth=(depth - np.float32(0.1)).astype(np.float32))
    hdr = np.empty((4, 6, 4), np.float16)
    hdr[...] = HDR
    np.save(os.path.join(folder, "hdr.npy"), hdr)
    semantic = {"0": {"class": "BACKGROUND"}, "1": {"class": "UNLABELLED"}}
    semantic.update({str(sem_id): {"class": name} for name, (_, sem_id, *_rest) in REGIONS.items()})
    default = {"0": "BACKGROUND", "1": "UNLABELLED", **{str(r[2]): r[3] for r in REGIONS.values()}}
    write_json(os.path.join(folder, "labels.json"), {"semantic": semantic,
                                                    "instance": default if instance is None else instance})
    for name, flavour in (("meta.json", "inset"), ("flat.json", "flat")):
        if defect == f"no_{name[:4]}":
            continue
        manifest = manifest_path(draw, flavour)
        record = {"key": key, "draw": draw, "usd_sha256": read_json(manifest)["usd_sha256"],
                  "manifest_sha256": file_sha(manifest), "code": {"render_frames.py": "1" * 16}}
        suffix = "" if flavour == "inset" else "_flat"
        if defect == "usd" + suffix:
            record["usd_sha256"] = "9" * 64
        if defect == "manifest" + suffix:
            record["manifest_sha256"] = "9" * 64
        if name == "meta.json":
            record = {"key": key, "draw": draw, "pose": dict(POSE), "exposure": EXPOSURE, "sun": dict(SUN),
                      **{k: v for k, v in record.items() if k not in ("key", "draw")},
                      "hdr_sha256": "9" * 64 if defect == "hdr" else file_sha(os.path.join(folder, "hdr.npy"))}
            if defect == "sun":
                record["sun"]["sun_elevation"] += 1.0
            if defect in ("exposure", "pose"):
                del record[defect]
        if name == "flat.json":
            np.save(os.path.join(folder, "depth_flat.npy"), depth)
        write_json(os.path.join(folder, name), record)
    if defect == "no_flat":
        np.save(os.path.join(folder, "depth_flat.npy"), depth)
    return folder


def frame_image(values: dict, fill, dtype):
    """A 4 x 6 image of dtype: values[name] on each region of REGIONS that values names, fill elsewhere."""
    image = np.full((4, 6), fill, dtype)
    for name, value in values.items():
        image[REGIONS[name][0]] = value
    return image


# the module and its encodings

def test_code_files_cover_the_imports():
    # enc.json hashes encode.py and every scripts/isaac module that it imports, directly or through another module:
    # since M2 Task 14 camera.py and look.py (with jsnum.py) too, for post_rgb
    assert len(E.CODE_FILES) == len(set(E.CODE_FILES)) and set(E.CODE_FILES) == import_closure("encode.py") == {
        "encode.py", "camera.py", "jsnum.py", "labels.py", "look.py", "paths.py"}
    assert E.RAW_FILES == RAW and E.ENCODED_FILES == WRITTEN
    assert E.SUN_FIELDS == ("sun_elevation", "sun_azimuth")


def test_encode_depth_rule():
    d = np.array([np.nan, np.inf, -np.inf, -1.0, 0.0, 0.0004, 1.0625, 1.1875, 65.5349, 65.535, 100.0])
    assert E.encode_depth(d).tolist() == [0, 0, 0, 0, 0, 1, 1062, 1188, 65534, 65535, 65535]
    assert E.encode_depth(np.array([1.2345], np.float32)).tolist() == [1235]       # server.py's own example


def test_encode_semantic_maps_codes_and_background():
    ids = np.array([[0, 1], [2, 3]], np.uint32)
    m = {"0": {"class": "BACKGROUND"}, "1": {"class": "UNLABELLED"}, "2": {"class": "column"}, 3: {"class": "ground"}}
    out = E.encode_semantic(ids, m)
    assert out.dtype == np.uint8 and out.tolist() == [[255, 255], [3, 0]]


@pytest.mark.parametrize("m", [{"0": {"class": "toaster"}}, {"0": {"class": "column,beam"}}, {}])
def test_encode_semantic_rejects_unknown(m):
    with pytest.raises(ValueError):
        E.encode_semantic(np.zeros((2, 2), np.uint32), m)


def test_encode_instance_maps_paths():
    ids = np.array([[0, 1], [5, 6]], np.uint32)
    m = {"0": "BACKGROUND", "1": "UNLABELLED", "5": "/World/Building/Storey_1/E9001", "6": "/World/Ground"}
    out = E.encode_instance(ids, m, {"/World/Building/Storey_1/E9001": 9002, "/World/Ground": 0})
    assert out.dtype == np.uint16 and out.tolist() == [[0, 0], [9002, 0]]


@pytest.mark.parametrize("m", [{"0": "INVALID"}, {"0": "/World/Nowhere"}, {}])
def test_encode_instance_rejects_unknown(m):
    with pytest.raises(ValueError):
        E.encode_instance(np.zeros((2, 2), np.uint32), m, {"/World/Ground": 0})


def test_every_map_entry_is_checked():
    ids = np.zeros((2, 2), np.uint32)                   # id 0 only: the bad entries below are not in view
    for m in ({"0": {"class": "BACKGROUND"}, "9": {"class": "column,beam"}}, {"0": "BACKGROUND"}):
        with pytest.raises(ValueError):                 # a joined label; an instance map given as a semantic one
            E.encode_semantic(ids, m)
    with pytest.raises(ValueError):
        E.encode_instance(ids, {"0": "BACKGROUND", "9": "INVALID"}, {"/World/Ground": 0})
    with pytest.raises(ValueError):                     # does not fit inst.png's uint16 (numpy would wrap it to 0)
        E.encode_instance(ids, {0: "/World/Ground"}, {"/World/Ground": np.int64(65536)})
    assert E.encode_instance(ids, {0: "/World/Ground"}, {"/World/Ground": 65535}).tolist() == [[65535, 65535]] * 2


def test_rgb_is_bgr():
    assert E.rgb_of(np.array([[[10, 20, 30, 255]]], np.uint8)).tolist() == [[[30, 20, 10]]]


# M2 Task 14: the browser's sky, fog and tone curve applied to Isaac Sim's linear HDR

def browser_direction(pose, row, col):
    """The direction from the camera at pose through the centre of the pixel (row, col) of the browser's 1920 x 1080
    image, by the browser's own pinhole model (croprule: camera rows right, down and forward, fx = fy = 976.9, the
    principal point (960, 540)), independent of camera.usd_camera_matrix."""
    R = croprule.cam_matrix(math.radians(pose["yaw_deg"]), math.radians(pose["pitch_deg"]),
                            math.radians(pose["roll_deg"]))
    return R.T @ np.array([(col + 0.5 - 960.0) / 976.9, (row + 0.5 - 540.0) / 976.9, 1.0])


def test_post_rgb():
    # a synthetic 4 x 4 frame, the top left corner of the camera's image: a sky pixel equals tone_map(sky_radiance)
    # of its direction, a pixel at 100 m carries 11.53 % fog colour, a pixel without depth none, and the exposure is
    # the frame's
    pose = {"x": 3.0, "y": -4.0, "z": 5.0, "yaw_deg": 30.0, "pitch_deg": -10.0, "roll_deg": 2.0}
    el, az, exposure = 35.0, 120.0, 0.8
    sem = np.full((4, 4), L.CODE["slab"], np.uint8)
    sem[0, 1] = L.SKY
    depth = np.full((4, 4), 10.0, np.float32)
    depth[2, 3], depth[1, 1], depth[0, 1] = 100.0, 0.0, 0.0
    hdr = np.empty((4, 4, 4), np.float16)
    hdr[...] = HDR
    hdr[0, 1] = np.inf                                  # a sky pixel's HDR is never used
    out = E.post_rgb(hdr, sem, depth, pose, el, az, exposure)
    assert out.dtype == np.uint8 and out.shape == (4, 4, 3)
    sun = look.sun_direction(el, az)
    assert out[0, 1].tolist() == look.tone_map(look.sky_radiance(browser_direction(pose, 0, 1), sun),
                                               exposure).tolist()
    colour, fog = np.array(HDR[:3]), np.array(look.fog_colour(el))
    share = look.fog_factor(100.0)
    assert round(float(share), 4) == 0.1153
    assert out[2, 3].tolist() == look.tone_map(colour * (1 - share) + fog * share, exposure).tolist()
    assert out[1, 1].tolist() == look.tone_map(colour, exposure).tolist()          # no depth: no fog
    near = look.fog_factor(10.0)
    assert out[3, 0].tolist() == look.tone_map(colour * (1 - near) + fog * near, exposure).tolist()
    brighter = E.post_rgb(hdr, sem, depth, pose, el, az, 1.6)                      # the frame's exposure is applied
    assert brighter[1, 1].tolist() == look.tone_map(colour, 1.6).tolist() != out[1, 1].tolist()
    assert brighter[0, 1].tolist() == look.tone_map(look.sky_radiance(browser_direction(pose, 0, 1), sun),
                                                    1.6).tolist()


def test_post_rgb_refusals():
    pose, sem = dict(POSE), np.full((4, 4), L.CODE["slab"], np.uint8)
    depth, hdr = np.zeros((4, 4), np.float32), np.zeros((4, 4, 4), np.float16)
    hdr[2, 2, 0] = np.nan                               # a pixel that is not sky holds a value that is not finite
    with pytest.raises(ValueError, match="not finite"):
        E.post_rgb(hdr, sem, depth, pose, 40.0, 200.0, 0.9)
    for bad_hdr, bad_sem, bad_depth in ((np.zeros((4, 4, 3), np.float16), sem, depth),
                                        (np.zeros((4, 5, 4), np.float16), sem, depth),
                                        (np.zeros((4, 4, 4), np.float16), sem, depth[:3])):
        with pytest.raises(ValueError, match="shape"):
            E.post_rgb(bad_hdr, bad_sem, bad_depth, pose, 40.0, 200.0, 0.9)


def test_pixel_directions_follow_the_camera():
    # the direction through a pixel's centre: camera.project_usd and the browser's projection both put the points
    # along it on that centre
    rows, cols = np.array([0, 539, 1079, 3, 700]), np.array([0, 959, 1919, 2, 100])
    d = E.pixel_directions(POSE, rows, cols)
    assert d.shape == (5, 3)
    points = np.array([POSE["x"], POSE["y"], POSE["z"]]) + 7.0 * d / np.linalg.norm(d, axis=1, keepdims=True)
    centres = np.column_stack([cols + 0.5, rows + 0.5])
    assert np.abs(C.project_usd(C.usd_camera_matrix(POSE), C.usd_lens(), points) - centres).max() < 1e-6
    assert np.abs(C.project_browser(POSE, points) - centres).max() < 1e-6
    for row, col, direction in zip(rows, cols, d):
        expected = browser_direction(POSE, row, col)
        assert np.allclose(direction / np.linalg.norm(direction), expected / np.linalg.norm(expected), atol=1e-12)


def test_write_png_is_gone_and_png_bytes_round_trip(tmp_path):
    # M2: no writer that replaces a file; png_bytes gives the bytes that paths.write_new then creates
    assert not hasattr(E, "write_png")
    for a in (np.arange(6, dtype=np.uint8).reshape(2, 3), np.array([[0, 65535, 1234]], np.uint16),
              np.arange(24, dtype=np.uint8).reshape(2, 3, 4)):
        path = str(tmp_path / f"{a.dtype}{a.ndim}.png")
        P.write_new(path, E.png_bytes(a))
        b = E.read_png(path)
        assert b.dtype == a.dtype and np.array_equal(a, b)
        assert np.array_equal(E.decode_png(E.png_bytes(a), "a.png"), a)


@pytest.mark.parametrize("a", [np.zeros((2, 3), np.int32), np.zeros((2, 3), np.float32),
                               np.zeros((2, 3, 1), np.uint8), np.zeros(3, np.uint8)])
def test_png_bytes_refuses_arrays_cv2_would_change(a):
    with pytest.raises(ValueError):                     # cv2 would write 8 bits, or read back another shape
        E.png_bytes(a)


def test_the_decoders_read_bytes_already_read():
    # encode reads each raw file once and hashes and decodes those same bytes with paths' decoders, each refusal naming
    # the file; encode keeps no copy of them (decode_png stays in encode, since paths does not import cv2)
    for name in ("decode_json", "decode_npy", "decode_npz", "_np_bytes", "_sha256", "PLAIN"):
        assert not hasattr(E, name), name
    record = {"key": "c000_f0000", "x": [1.5, None]}
    assert P.decode_json(json.dumps(record).encode("utf-8"), "a/meta.json") == record
    for bad in (b"{", b'{"k": "\xff"}'):
        with pytest.raises(ValueError, match=r"^a/meta.json: not valid JSON \("):
            P.decode_json(bad, "a/meta.json")
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    assert np.array_equal(P.decode_npy(P.npy_bytes(a), "d.npy"), a)
    arrays = P.decode_npz(P.npz_bytes(rgba=np.zeros((1, 1, 4), np.uint8), depth=a), "raw.npz")
    assert list(arrays) == ["rgba", "depth"] and np.array_equal(arrays["depth"], a)
    with pytest.raises(ValueError, match="d.npy"):
        P.decode_npy(P.npz_bytes(a=a), "d.npy")
    with pytest.raises(ValueError, match="raw.npz"):
        P.decode_npz(P.npy_bytes(a), "raw.npz")
    buf = io.BytesIO()
    np.save(buf, np.array([{"a": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(ValueError):                     # a pickle is never loaded
        P.decode_npy(buf.getvalue(), "objects.npy")
    for bad in (b"", b"not a png"):
        with pytest.raises(ValueError, match="x.png: cv2 cannot decode it"):
            E.decode_png(bad, "x.png")


# the draw's manifests

def test_load_draw(tmp_path, monkeypatch):
    base = setup(tmp_path, monkeypatch)
    draw = E.load_draw(DATASET, DRAW, "carryover")
    assert sorted(draw) == ["base", "draw", "flat", "inset", "path_value"] and draw["draw"] == DRAW
    for flavour in ("inset", "flat"):
        path = manifest_path(DRAW, flavour)
        assert draw[flavour] == {"path": f"{P.ISX_OUT}/m3/carryover/stages/{DATASET}/{DRAW}/{flavour}/manifest.json",
                                 "sha256": file_sha(path), "content": read_json(path)}
    assert draw["base"] == {"path": posix(base), "sha256": file_sha(base), "content": read_json(base)}
    # the union of the base's element and ground values and the inset stage's part values
    assert draw["path_value"] == {ELEMENT: 1, "/World/Ground": 0, PANEL: 1, PROP: 935}


def change_manifest(draw, flavour, change):
    path = manifest_path(draw, flavour)
    content = read_json(path)
    change(content)
    write_json(path, content)


@pytest.mark.parametrize("change,words", [
    ("no manifest", "no manifest of the flat stage of c000_d00"),
    ("another draw", "is not the inset stage of synth's draw c000_d00"),
    ("another flavour", "is not the flat stage of synth's draw c000_d00"),
    ("another base", "name other base manifests"),
    ("a changed base", "is not the sha256 that the stage manifests of c000_d00 name"),
    ("a base of another scene", "is not a base manifest of the scene e5127354c1703815"),
    ("a shared path", "both name /World/Building/Storey_1/E0000")])
def test_load_draw_refusals(tmp_path, monkeypatch, change, words):
    base = setup(tmp_path, monkeypatch)
    if change == "no manifest":
        os.remove(manifest_path(DRAW, "flat"))
    elif change == "another draw":
        change_manifest(DRAW, "inset", lambda m: m.update(draw=OTHER_DRAW))
    elif change == "another flavour":
        change_manifest(DRAW, "flat", lambda m: m.update(flavour="inset"))
    elif change == "another base":
        write_json(tmp_path / "base2" / "manifest.json", read_json(base))
        change_manifest(DRAW, "flat", lambda m: m["base"].update(manifest=posix(tmp_path / "base2" / "manifest.json")))
    elif change == "a changed base":
        write_json(base, dict(read_json(base), note="written again"))
    elif change == "a base of another scene":
        write_json(base, dict(read_json(base), scene_id="0123456789abcdef"))
        for flavour in ("inset", "flat"):
            change_manifest(DRAW, flavour, lambda m: m["base"].update(manifest_sha256=file_sha(base)))
    else:
        change_manifest(DRAW, "inset", lambda m: m["path_value"].update({ELEMENT: 1}))
    with pytest.raises(ValueError, match=words):
        E.load_draw(DATASET, DRAW, "carryover")


def test_load_draw_reads_the_base_through_the_read_guard(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch)
    outside = os.path.join(P.PROJECT, "docs", "no_such_folder", "manifest.json")     # it does not exist
    change_manifest(DRAW, "inset", lambda m: m["base"].update(manifest=outside))
    change_manifest(DRAW, "flat", lambda m: m["base"].update(manifest=outside))
    with pytest.raises(PermissionError):                # without the guard: a missing file
        E.load_draw(DATASET, DRAW, "carryover")


# encode_render and the records

def test_part_instances(tmp_path, monkeypatch, capsys):
    # a part prim maps to its host's id + 1 (the panel shares the column's value 1), a prop prim to 935 + i, through
    # the union of the base's and the inset stage's path_value; an unknown path is refused with the key named
    setup(tmp_path, monkeypatch)
    raw = fake_raw_frame("c000_f0000")
    out = encoded_folder("c000_f0000")
    E.encode_render(raw, E.load_draw(DATASET, DRAW, "carryover"), out)
    assert np.array_equal(E.read_png(os.path.join(out, "inst.png")),
                          frame_image({"column": 1, "panel": 1, "prop": 935}, 0, np.uint16))
    assert np.array_equal(E.read_png(os.path.join(out, "sem.png")), frame_image(CODE, 255, np.uint8))
    unknown = {"0": "BACKGROUND", "7": ELEMENT, "8": "/World/Parts/E0099/panel", "9": PROP}
    raw = fake_raw_frame("c000_f0001", instance=unknown)
    with pytest.raises(ValueError, match=r"^c000_f0001: .*'/World/Parts/E0099/panel' is not a prim path"):
        E.encode_render(raw, E.load_draw(DATASET, DRAW, "carryover"), encoded_folder("c000_f0001"))
    with pytest.raises(SystemExit) as stop:
        E.main(["--dataset", DATASET])
    assert str(stop.value).startswith("c000_f0001: ") and "/World/Parts/E0099/panel" in str(stop.value)
    assert not os.path.exists(encoded_folder("c000_f0001"))


def test_site_paths_encode(tmp_path, monkeypatch):
    # M3 Task 18: a site mesh's values come through the inset manifest's path_value, into which draw_usd.py copies
    # site.json's (M3 Task 12): a site mesh path maps to its item's id + 1, and a site path outside path_value is
    # refused with the key named, nothing of that key written
    setup(tmp_path, monkeypatch)
    site_mesh, other_mesh = "/World/Site/Added/cone/Item_01011/cone_orange_v0", "/World/Site/Added/cone/Item_01012/x_v0"
    path = manifest_path(DRAW, "inset")
    manifest = read_json(path)
    manifest["path_value"][site_mesh] = 1011 + 1
    write_json(path, manifest)
    raw = fake_raw_frame("c000_f0000", instance={"0": "BACKGROUND", "7": ELEMENT, "8": PANEL, "9": site_mesh})
    out = encoded_folder("c000_f0000")
    E.encode_render(raw, E.load_draw(DATASET, DRAW, "carryover"), out)
    assert np.array_equal(E.read_png(os.path.join(out, "inst.png")),
                          frame_image({"column": 1, "panel": 1, "prop": 1012}, 0, np.uint16))
    fake_raw_frame("c000_f0001", instance={"0": "BACKGROUND", "7": ELEMENT, "8": PANEL, "9": other_mesh})
    with pytest.raises(SystemExit) as stop:
        E.main(["--dataset", DATASET])
    assert str(stop.value).startswith("c000_f0001: ") and other_mesh in str(stop.value)
    assert not os.path.exists(encoded_folder("c000_f0001"))


@pytest.mark.parametrize("defect,named", [("usd", "meta.json"), ("manifest", "meta.json"), ("usd_flat", "flat.json"),
                                          ("manifest_flat", "flat.json")])
def test_encode_refuses_other_stage(tmp_path, monkeypatch, defect, named):
    # a raw folder whose meta.json or flat.json names another stage usd_sha256 or draw manifest sha256 than the
    # manifests on disk was rendered from another stage: refused, the key named, nothing written
    setup(tmp_path, monkeypatch)
    raw = fake_raw_frame("c000_f0000", defect=defect)
    with pytest.raises(ValueError, match=rf"^c000_f0000: {named} names .*another stage") as refusal:
        E.encode_render(raw, E.load_draw(DATASET, DRAW, "carryover"), encoded_folder("c000_f0000"))
    assert ("inset" if named == "meta.json" else "flat") in str(refusal.value)
    with pytest.raises(SystemExit, match=r"^c000_f0000: "):
        E.main(["--dataset", DATASET])
    assert not os.path.exists(os.path.join(P.ISX_OUT, "m3", "carryover", "encoded"))


def test_a_raw_folder_of_another_key_or_draw_is_refused(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch)
    raw = fake_raw_frame("c000_f0000")
    draw = E.load_draw(DATASET, DRAW, "carryover")
    with pytest.raises(ValueError, match="c052_d09"):                  # the records name draw 0, not draw 9
        E.encode_render(raw, E.load_draw(DATASET, OTHER_DRAW, "carryover"), encoded_folder("c000_f0000"))
    meta = read_json(os.path.join(raw, "meta.json"))
    write_json(os.path.join(raw, "meta.json"), dict(meta, key="c000_f0009"))
    with pytest.raises(ValueError, match="c000_f0009"):
        E.encode_render(raw, draw, encoded_folder("c000_f0000"))


def test_written_and_read_files_hashed(tmp_path, monkeypatch):
    # enc.json hashes every raw file read, hdr.npy among them, and records the exposure and the sun that rgb.png used
    base = setup(tmp_path, monkeypatch)
    raw = fake_raw_frame("c000_f0000")
    out = encoded_folder("c000_f0000")
    enc = E.encode_render(raw, E.load_draw(DATASET, DRAW, "carryover"), out)
    assert enc == {
        "key": "c000_f0000", "draw": DRAW, "exposure": EXPOSURE, "sun": SUN,
        "class_pixels": {"column": 4, "panel": 2, "prop": 2, "sky": 16},
        "raw": {name: file_sha(os.path.join(raw, name)) for name in RAW},
        "files": {name: file_sha(os.path.join(out, name)) for name in WRITTEN},
        "manifests": {"base": file_sha(base), "inset": file_sha(manifest_path(DRAW, "inset")),
                      "flat": file_sha(manifest_path(DRAW, "flat"))},
        "code": P.code_hashes("encode.py", "camera.py", "jsnum.py", "labels.py", "look.py", "paths.py"),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "cv2": cv2.__version__}}
    assert list(enc) == ["key", "draw", "exposure", "sun", "class_pixels", "raw", "files", "manifests", "code",
                         "versions"]
    assert read_json(os.path.join(out, "enc.json")) == enc
    assert sorted(os.listdir(out)) == sorted(WRITTEN + ("enc.json",))


def test_each_raw_file_is_read_once_and_hashed_as_read(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch)
    raw = fake_raw_frame("c000_f0000")
    draw = E.load_draw(DATASET, DRAW, "carryover")
    reads, read_bytes = [], P.read_bytes
    monkeypatch.setattr(P, "read_bytes", lambda path: reads.append(os.path.abspath(path)) or read_bytes(path))
    monkeypatch.setattr(P, "load_npy", lambda path: pytest.fail(f"{path} was read again"))
    monkeypatch.setattr(P, "load_npz", lambda path: pytest.fail(f"{path} was read again"))
    monkeypatch.setattr(P, "read_json", lambda path: pytest.fail(f"{path} was read again"))
    E.encode_render(raw, draw, encoded_folder("c000_f0000"))
    raw_reads = [path for path in reads if os.path.dirname(path) == os.path.abspath(raw)]
    assert sorted(raw_reads) == sorted(os.path.join(os.path.abspath(raw), name) for name in RAW)   # each one once


def test_encode_render_writes_the_browser_encodings(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch)
    out = encoded_folder("c000_f0000")
    E.encode_render(fake_raw_frame("c000_f0000"), E.load_draw(DATASET, DRAW, "carryover"), out)
    img = {name: E.read_png(os.path.join(out, name)) for name in ("sem.png", "inst.png", "depth.png", "rgb.png")}
    assert img["sem.png"].dtype == np.uint8 and img["inst.png"].dtype == np.uint16
    # depth.png and depth_m.npy come from the flat pass's depth_flat.npy, not from raw.npz's depth
    assert img["depth.png"].dtype == np.uint16 and np.array_equal(
        img["depth.png"], frame_image({"column": 2500, "panel": 2000, "prop": 3000}, 0, np.uint16))
    assert img["rgb.png"].dtype == np.uint8 and img["rgb.png"].shape == (4, 6, 3)
    depth_m = np.load(os.path.join(out, "depth_m.npy"))
    assert depth_m.dtype == np.float32 and np.array_equal(
        depth_m, frame_image({"column": 2.5, "panel": 2.0, "prop": 3.0}, 0.0, np.float32))
    # M2 Task 14: rgb.png holds, in BGR, the browser's colours of hdr.npy: the column's pixel at 2.5 m with its fog,
    # a sky pixel the sky colour of its direction, both at the frame's exposure with the draw's sun
    rgb, el, az = img["rgb.png"][..., ::-1], SUN["sun_elevation"], SUN["sun_azimuth"]
    share = look.fog_factor(2.5)
    assert rgb[1, 2].tolist() == look.tone_map(np.array(HDR[:3]) * (1 - share) + np.array(look.fog_colour(el)) * share,
                                               EXPOSURE).tolist()
    assert rgb[3, 0].tolist() == look.tone_map(look.sky_radiance(browser_direction(POSE, 3, 0),
                                                                 look.sun_direction(el, az)), EXPOSURE).tolist()


def test_rgb_png_is_post_rgb_of_the_frame(tmp_path, monkeypatch):
    # rgb.png is post_rgb of hdr.npy, the class codes of sem.png, the flat depth of depth_m.npy, and meta.json's pose,
    # sun and exposure, written in BGR
    setup(tmp_path, monkeypatch)
    calls, post_rgb = [], E.post_rgb
    monkeypatch.setattr(E, "post_rgb", lambda *args: calls.append(args) or post_rgb(*args))
    out = encoded_folder("c000_f0000")
    E.encode_render(fake_raw_frame("c000_f0000"), E.load_draw(DATASET, DRAW, "carryover"), out)
    (hdr, sem, depth, pose, el, az, exposure), = calls
    expected_hdr = np.empty((4, 6, 4), np.float16)
    expected_hdr[...] = HDR
    assert hdr.dtype == np.float16 and np.array_equal(hdr, expected_hdr)
    assert np.array_equal(sem, E.read_png(os.path.join(out, "sem.png")))
    assert np.array_equal(depth, np.load(os.path.join(out, "depth_m.npy")))
    assert (pose, el, az, exposure) == (POSE, SUN["sun_elevation"], SUN["sun_azimuth"], EXPOSURE)
    assert np.array_equal(E.read_png(os.path.join(out, "rgb.png")), post_rgb(*calls[0])[..., ::-1])


@pytest.mark.parametrize("defect,words", [
    ("hdr", "hdr.npy"), ("sun", "sun"), ("exposure", "exposure"), ("pose", "pose")])
def test_encode_refuses_other_look_inputs(tmp_path, monkeypatch, defect, words):
    # meta.json must name the hdr.npy beside it (its sha256), the sun of the draw's inset manifest on disk, a positive
    # exposure and a pose: otherwise the frame is refused, the key named, and nothing is written
    setup(tmp_path, monkeypatch)
    raw = fake_raw_frame("c000_f0000", defect=defect)
    with pytest.raises(ValueError, match=rf"^c000_f0000: meta.json .*{words}"):
        E.encode_render(raw, E.load_draw(DATASET, DRAW, "carryover"), encoded_folder("c000_f0000"))
    with pytest.raises(SystemExit, match=r"^c000_f0000: meta.json "):
        E.main(["--dataset", DATASET])
    assert not os.path.exists(os.path.join(P.ISX_OUT, "m3", "carryover", "encoded"))


def test_draw_sun(tmp_path, monkeypatch):
    # fix round 1 of M2 Task 14: a draw's sun is SUN_FIELDS of the scene_draw of its inset manifest on disk
    # (encode.draw_sun), the one helper that encode's look_inputs and compare's check of enc.json both use
    setup(tmp_path, monkeypatch)
    raw = fake_raw_frame("c000_f0000")
    draw = E.load_draw(DATASET, DRAW, "carryover")
    assert E.draw_sun(draw) == SUN
    change_manifest(OTHER_DRAW, "inset", lambda m: m["scene_draw"].pop("sun_azimuth"))
    assert E.draw_sun(E.load_draw(DATASET, OTHER_DRAW, "carryover")) == {"sun_elevation": 40.0, "sun_azimuth": None}
    change_manifest(OTHER_DRAW, "inset", lambda m: m.pop("scene_draw"))
    assert E.draw_sun(E.load_draw(DATASET, OTHER_DRAW, "carryover")) is None
    # look_inputs takes the sun from it: another sun there refuses meta.json's, and nothing is written
    monkeypatch.setattr(E, "draw_sun", lambda found: {"sun_elevation": 41.0, "sun_azimuth": 200.0})
    with pytest.raises(ValueError,
                       match=r"^c000_f0000: meta.json names the sun .* not the sun \{'sun_elevation': 41.0"):
        E.encode_render(raw, draw, encoded_folder("c000_f0000"))
    assert not os.path.exists(encoded_folder("c000_f0000"))


@pytest.mark.parametrize("defect", ["no_meta", "no_flat"])
def test_encode_render_refuses_an_unfinished_pass(tmp_path, monkeypatch, defect):
    setup(tmp_path, monkeypatch)
    raw = fake_raw_frame("c000_f0000", defect=defect)
    with pytest.raises(ValueError, match="its render pass has not finished"):
        E.encode_render(raw, E.load_draw(DATASET, DRAW, "carryover"), encoded_folder("c000_f0000"))
    assert not os.path.exists(encoded_folder("c000_f0000"))


def test_no_file_after_refusal(tmp_path, monkeypatch):
    # every file is built in memory before the first is written: a refusal leaves no file and no folder behind
    setup(tmp_path, monkeypatch)
    draw = E.load_draw(DATASET, DRAW, "carryover")
    refusals = [fake_raw_frame("c000_f0000", instance={"0": "BACKGROUND", "7": ELEMENT, "8": PANEL}),   # no id 9
                fake_raw_frame("c000_f0001", defect="manifest_flat")]
    raw = fake_raw_frame("c000_f0002")
    with open(os.path.join(raw, "depth_flat.npy"), "r+b") as f:        # a depth file numpy cannot decode
        f.truncate(20)
    for folder in refusals + [raw]:
        key = os.path.basename(folder)
        with pytest.raises(ValueError, match=f"^{key}: "):
            E.encode_render(folder, draw, encoded_folder(key))
        assert not os.path.exists(encoded_folder(key))
    with pytest.raises(SystemExit, match="^c000_f0000: "):
        E.main(["--dataset", DATASET])
    assert not os.path.exists(os.path.join(P.ISX_OUT, "m3", "carryover", "encoded"))


def test_enc_json_last(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch)
    written, write_new = [], P.write_new
    monkeypatch.setattr(P, "write_new", lambda path, data: written.append(os.path.basename(path))
                        or write_new(path, data))
    E.encode_render(fake_raw_frame("c000_f0000"), E.load_draw(DATASET, DRAW, "carryover"), encoded_folder("c000_f0000"))
    assert written == list(WRITTEN) + ["enc.json"]


def test_encode_render_never_overwrites(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch)
    raw, draw = fake_raw_frame("c000_f0000"), E.load_draw(DATASET, DRAW, "carryover")
    out = encoded_folder("c000_f0000")
    E.encode_render(raw, draw, out)
    before = files_in(out)
    with pytest.raises(FileExistsError):
        E.encode_render(raw, draw, out)
    assert files_in(out) == before
    other = tmp_path / "enc" / "c000_f0000"             # a folder holding a file of its own: nothing is added to it
    other.mkdir(parents=True)
    (other / "note.txt").write_text("x")
    with pytest.raises(FileExistsError):
        E.encode_render(raw, draw, str(other))
    assert os.listdir(other) == ["note.txt"]


def test_readers_pass_the_read_guard(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch)
    outside = os.path.join(P.PROJECT, "docs", "no_such_folder")     # no place this tool may read; it does not exist
    with pytest.raises(PermissionError):                # without the guard: FileNotFoundError
        E.read_png(os.path.join(outside, "a.png"))
    with pytest.raises(PermissionError):                # without the guard: ValueError, no meta.json
        E.encode_render(outside, E.load_draw(DATASET, DRAW, "carryover"), str(tmp_path / "enc"))
    assert not os.path.exists(tmp_path / "enc")


# main

def raw_dataset(tmp_path, monkeypatch):
    """setup, and the raw folders c000_f0000 and c052_f0045 (fake_raw_frame of draws 0 and 9) and c000_f0002
    (without flat.json)."""
    setup(tmp_path, monkeypatch)
    fake_raw_frame("c000_f0000")
    fake_raw_frame("c052_f0045", draw=OTHER_DRAW)
    fake_raw_frame("c000_f0002", defect="no_flat")      # its flat pass has not run


def test_main_encodes_complete_folders_then_skips_them(tmp_path, monkeypatch, capsys):
    raw_dataset(tmp_path, monkeypatch)
    E.main(["--dataset", DATASET])
    assert capsys.readouterr().out == "encoded 2 frames, 1 incomplete (no meta.json or flat.json)\n"
    out = os.path.join(P.ISX_OUT, "m3", "carryover", "encoded", DATASET)
    assert sorted(os.listdir(out)) == ["c000_f0000", "c052_f0045"]
    assert read_json(os.path.join(out, "c052_f0045", "enc.json"))["manifests"]["inset"] == file_sha(
        manifest_path(OTHER_DRAW, "inset"))                              # each key with its own draw's manifests
    before = {key: files_in(os.path.join(out, key)) for key in os.listdir(out)}
    E.main(["--dataset", DATASET])                     # the same inputs, files and code: both keys are skipped
    assert capsys.readouterr().out == "encoded 0 frames, 2 unchanged, 1 incomplete (no meta.json or flat.json)\n"
    assert {key: files_in(os.path.join(out, key)) for key in os.listdir(out)} == before


@pytest.mark.parametrize("change", ["raw.npz", "labels.json", "depth_flat.npy", "an encoded file", "code", "versions",
                                    "manifests", "no enc.json"])
def test_main_stops_on_an_encoded_folder_with_other_values(tmp_path, monkeypatch, change):
    raw_dataset(tmp_path, monkeypatch)
    E.main(["--dataset", DATASET])
    key = "c052_f0045"
    raw, out = raw_folder(key), encoded_folder(key)
    enc_path = os.path.join(out, "enc.json")
    if change == "raw.npz":                             # the inset pass rendered this key again
        with np.load(os.path.join(raw, "raw.npz")) as z:
            arrays = dict(z)
        arrays["rgba"][0, 0, 0] += 1
        np.savez_compressed(os.path.join(raw, "raw.npz"), **arrays)
    elif change == "labels.json":
        write_json(os.path.join(raw, "labels.json"), dict(read_json(os.path.join(raw, "labels.json")), note=1))
    elif change == "depth_flat.npy":                    # the flat pass rendered it again
        np.save(os.path.join(raw, "depth_flat.npy"), np.load(os.path.join(raw, "depth_flat.npy")) + np.float32(0.001))
    elif change == "an encoded file":                   # an encoded file changed after encoding
        with open(os.path.join(out, "sem.png"), "ab") as f:
            f.write(b"\0")
    elif change in ("code", "versions", "manifests"):   # encoded by another encode.py, other tools or manifests
        values = {"code": {"encode.py": "0" * 16}, "versions": {"python": "3.0"}, "manifests": {"base": "0" * 64}}
        write_json(enc_path, dict(read_json(enc_path), **{change: values[change]}))
    else:                                               # a new key whose output folder holds a file but no enc.json
        key = "c000_f0003"
        fake_raw_frame(key)
        out = encoded_folder(key)
        os.makedirs(out)
        with open(os.path.join(out, "sem.png"), "wb"):
            pass
    before = files_in(out)
    with pytest.raises(SystemExit) as stop:
        E.main(["--dataset", DATASET])
    assert str(stop.value).startswith(key + ": ")
    folder = f"{P.ISX_OUT}/m3/carryover/encoded/{DATASET}"        # the dataset's encoded folder, written literally
    assert str(stop.value).endswith(f"; rename {folder} to {folder}.<YYYYmmdd-HHMM> first")
    assert files_in(out) == before


def test_main_stops_without_raw_frames(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="no raw frames"):
        E.main(["--dataset", DATASET])
    with pytest.raises(SystemExit) as stop:             # argparse refuses a path as the dataset: exit status 2
        E.main(["--dataset", "a/b"])
    assert stop.value.code == 2
