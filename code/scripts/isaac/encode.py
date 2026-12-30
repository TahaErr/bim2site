"""The browser's encodings of Isaac's annotator arrays, and the encoder of M2's raw frame folders (render_frames.py).

A browser frame holds sem.png (uint8 class codes: labels.CODE, sky labels.SKY), inst.png (uint16 instance id + 1, 0 for
ground and sky), depth.png (uint16 millimetres along the optical axis by server.encode_frame's rule) and rgb.jpg, which
holds BGR as cv2 writes it (server.encode_frame). encode_semantic, encode_instance and encode_depth give the same
encodings of Isaac's semantic_segmentation ids, instance_segmentation ids and distance_to_image_plane depths (Isaac
gives +inf where nothing is hit, which becomes 0 as the browser's sky); rgb_of gives cv2's BGR order of the rgb
annotator's RGBA (M1's smoke check uses it). idToLabels keys may be str or int. Every entry of a map is checked, whether
its id is in view or not: a class name that is not one name of labels.CODE (several labels joined by commas, an unknown
name) and a prim path outside the path_value given (INVALID included) raise ValueError, and so does an id in the image
that the map lacks. Anything unknown stops the run.

post_rgb (M2 Task 14) gives the browser's 8-bit colours of a frame from Isaac Sim's linear HDR (the rgb product's
HdrColor, which the inset pass keeps as hdr.npy), as the browser's OutputPass would show that light: a pixel whose
class in the inset pass is sky takes look.sky_radiance of its direction (pixel_directions, the inverse of
camera.project_usd), every other pixel is mixed with look.fog_colour by look.fog_factor of its depth in the flat pass,
and all go through look.tone_map at the frame's exposure. The sun is the draw's (SUN_FIELDS of its scene_draw).

Each raw frame folder D:/isaac/out/m3/<variant>/raw/<dataset>/<key>/ belongs to a scene draw, which meta.json and
flat.json name. load_draw reads the manifests of the draw's two stages,
D:/isaac/out/m3/<variant>/stages/<dataset>/<draw>/<flavour>/manifest.json (draw_usd.py), and the base manifest that both
name in their base entry, whose sha256 they give; an instance value comes from the union of the base manifest's
path_value (element prims: id + 1, the ground 0) and the inset stage's (part prims: the host element's id + 1, a page
prop's 935 + i). A raw folder whose meta.json or flat.json names another stage usd_sha256 or draw manifest sha256 than
the manifests on disk was rendered from another stage and is refused.

encode_render encodes one raw frame folder: read_raw reads each of its RAW_FILES once through paths.read_bytes, and
encode_frame hashes those bytes (paths.sha256) and decodes the same bytes from memory (paths.decode_json,
paths.decode_npz and paths.decode_npy); it builds sem.png and inst.png from the inset pass (raw.npz, hdr.npy,
labels.json, meta.json written last), depth.png and depth_m.npy from the inset-free flat pass (depth_flat.npy,
flat.json written last) and rgb.png (post_rgb of hdr.npy, in BGR), all as bytes, before write_encoded creates them in
that order and enc.json last. post_rgb takes the pose, the exposure and the sun that meta.json records (look_inputs:
meta.json must name the sha256 of the hdr.npy beside it and the sun of the draw's inset manifest on disk). A refusal
names the key, and nothing is written before it. enc.json holds the exposure and the sun that rgb.png used, the sha256
of every raw file read and of every file written, the sha256 of the base manifest and of the draw's inset and flat
manifests, the code hashes of CODE_FILES (encode.py and every scripts/isaac module it imports) and the tool versions.
main() encodes every raw folder of a dataset that both passes have finished:

    PYTHONIOENCODING=utf-8 python -B scripts/isaac/encode.py --dataset gercekci-v2

into D:/isaac/out/m3/<variant>/encoded/<dataset>/<key>/. Outputs are never overwritten: write_encoded refuses an output
folder that holds files, and main skips a key only when its enc.json holds every hash, the code and the versions of
today's run and the folder holds exactly the files that enc.json hashes, with those sha256 values; any other output
folder of a key stops the run with the key and the instruction to rename the dataset's encoded folder
(paths.rename_text).

png_bytes gives the bytes of a PNG that cv2 writes with unchanged depth, which paths.write_new then creates; read_png
and decode_png read one back. Every reader here passes each path through paths.check_allowed before it opens it (read
through paths), and every writer through paths.check_writable (paths.write_new, paths.make_folder). The module imports
numpy, cv2, camera, labels, look and paths (no pxr: look imports it inside author_lights only), so the Isaac
environment can import it too.
"""
from __future__ import annotations

import argparse
import math
import os
import platform

import cv2
import numpy as np

import camera
import labels
import look
import paths

NO_LABEL = ("BACKGROUND", "UNLABELLED")        # idToLabels' names for pixels of no labelled prim: sky, inst 0
# the raw files that encode reads, each once, in the order the two passes write them (each pass's json last)
RAW_FILES = ("raw.npz", "hdr.npy", "labels.json", "meta.json", "depth_flat.npy", "flat.json")
# the encoded files, written in this order, enc.json last
ENCODED_FILES = ("sem.png", "inst.png", "depth.png", "depth_m.npy", "rgb.png")
FLAVOURS = ("inset", "flat")                   # a draw's two stages
# encode.py and every scripts/isaac module that it imports, directly or through another module
CODE_FILES = ("encode.py", "camera.py", "jsnum.py", "labels.py", "look.py", "paths.py")
# the fields of a draw's scene_draw that name its sun (degrees), which meta.json copies as its "sun"
SUN_FIELDS = ("sun_elevation", "sun_azimuth")
POSE_FIELDS = ("x", "y", "z", "yaw_deg", "pitch_deg", "roll_deg")    # the pose's numbers that the camera reads


def encode_depth(d) -> np.ndarray:
    """depth.png's uint16 millimetres of depths d in metres, by server.encode_frame's rule computed in float64: 0 where
    d is not finite or not above 0, 65535 from 65.535 m on, else round(d x 1000) (half to even) clipped to 1-65534."""
    d = np.asarray(d, np.float64)
    mm = np.zeros(d.shape, np.uint16)
    hit = np.isfinite(d) & (d > 0)
    mm[hit] = np.clip(np.round(d[hit] * 1000.0), 1, 65534).astype(np.uint16)
    mm[hit & (d >= 65.535)] = 65535
    return mm


def encode_semantic(ids, id_to_labels: dict) -> np.ndarray:
    """sem.png's uint8 class codes of a semantic id image: an entry {"class": name} gives labels.CODE[name], and
    BACKGROUND or UNLABELLED give labels.SKY. ValueError for an entry whose class is not one name of labels.CODE
    (several labels joined by commas, an unknown name, no "class") and for an id in the image that the map lacks."""
    codes = {}
    for key, value in id_to_labels.items():
        name = value.get("class") if isinstance(value, dict) else None
        if name in NO_LABEL:
            codes[int(key)] = labels.SKY
        elif isinstance(name, str) and name in labels.CODE:
            codes[int(key)] = labels.CODE[name]
        elif isinstance(name, str) and "," in name:
            raise ValueError(f"semantic id {key}: {name!r} joins several labels; a prim needs one class label")
        else:
            raise ValueError(f"semantic id {key}: {value!r} names no class of labels.CODE")
    return _per_pixel(ids, codes, np.uint8, "semantic")


def encode_instance(ids, id_to_labels: dict, path_value: dict[str, int]) -> np.ndarray:
    """inst.png's uint16 values of an instance id image: an entry's prim path gives path_value[path] (an element's or
    a part's host element's id + 1, a page prop's 935 + i, the ground 0), and BACKGROUND or UNLABELLED give 0.
    ValueError for a path missing from path_value (INVALID included), for a value that does not fit uint16 and for an
    id in the image that the map lacks."""
    values = {}
    for key, path in id_to_labels.items():
        if path in NO_LABEL:
            values[int(key)] = 0
        elif isinstance(path, str) and path in path_value:
            value = path_value[path]
            if not 0 <= value <= 65535:
                raise ValueError(f"instance id {key}: {path} has the value {value!r}, which does not fit uint16")
            values[int(key)] = value
        else:
            raise ValueError(f"instance id {key}: {path!r} is not a prim path of the manifest's path_value")
    return _per_pixel(ids, values, np.uint16, "instance")


def _per_pixel(ids, table: dict, dtype, kind: str) -> np.ndarray:
    """table[id] for each pixel of the id image, as dtype; ValueError naming the ids in the image that table lacks."""
    ids = np.asarray(ids)
    present, inverse = np.unique(ids, return_inverse=True)
    missing = [int(i) for i in present if int(i) not in table]
    if missing:
        raise ValueError(f"{len(missing)} {kind} ids in the image are not in idToLabels: {missing[:10]}")
    return np.array([table[int(i)] for i in present], dtype=dtype)[inverse].reshape(ids.shape)


def rgb_of(rgba) -> np.ndarray:
    """The rgb annotator's (H, W, 4) RGBA as (H, W, 3) BGR, rgba[..., 2::-1]: the order in which cv2 writes and reads
    colour, so rgb.png holds what the browser's rgb.jpg holds, channel for channel."""
    return np.ascontiguousarray(np.asarray(rgba)[..., 2::-1])


def pixel_directions(pose: dict, rows, cols) -> np.ndarray:
    """The directions (n, 3), in scene axes and not normalised, from the camera at pose through the centres of the
    pixels at the row indices rows and column indices cols (arrays of one shape (n,)) of camera.py's image (its
    INTRINSICS' width and height): the pixel in row j and column i looks through the point (i + 0.5, j + 0.5), where
    camera.project_usd, with the transform camera.usd_camera_matrix(pose) and the lens camera.usd_lens(), puts every
    world point along the direction. A smaller image is the top left part of camera.py's image."""
    lens, width, height = camera.usd_lens(), camera.INTRINSICS["width"], camera.INTRINSICS["height"]
    u, v = np.asarray(cols, np.float64) + 0.5, np.asarray(rows, np.float64) + 0.5
    local = np.stack([(u - width / 2) * lens["horizontalAperture"] / (lens["focalLength"] * width),
                      -(v - height / 2) * lens["verticalAperture"] / (lens["focalLength"] * height),
                      -np.ones(u.shape)], axis=-1)                     # project_usd's camera-local point at -z = 1
    return local @ camera.usd_camera_matrix(pose)[:3, :3]


def post_rgb(hdr, sem, depth_m, pose: dict, el: float, az: float, exposure: float) -> np.ndarray:
    """The browser's 8-bit colours, uint8 (H, W, 3) red, green and blue, of a frame from Isaac Sim's linear HDR hdr
    ((H, W, 4): red, green, blue and alpha, as HdrColor gives them), the class codes sem ((H, W), labels.SKY for sky)
    of the inset pass and the depths depth_m ((H, W), metres along the optical axis, 0 where nothing was hit) of the
    flat pass, for the camera at pose, the sun at elevation el and azimuth az (degrees) and the frame's exposure. A
    pixel whose class is sky takes look.sky_radiance of its direction (pixel_directions) with the sun
    look.sun_direction(el, az), as the browser draws its sky without fog; every other pixel's colour c becomes
    c (1 - f) + look.fog_colour(el) f with f = look.fog_factor of its depth, three's FogExp2 before tone mapping; then
    look.tone_map gives every pixel's 8-bit colour at the exposure. The alpha channel and a sky pixel's HDR are not
    used. An image smaller than camera.py's 1920 x 1080 is read as its top left part (pixel_directions), so its sky
    pixels take the directions of those pixels. ValueError when the shapes do not fit and when a pixel that is not
    sky holds an HDR value that is not finite."""
    hdr, sem, depth = np.asarray(hdr), np.asarray(sem), np.asarray(depth_m, np.float64)
    if not (hdr.ndim == 3 and hdr.shape[2] == 4 and sem.ndim == 2 and hdr.shape[:2] == sem.shape == depth.shape):
        raise ValueError(f"post_rgb needs an hdr of shape (H, W, 4) and sem and depth of shape (H, W); their shapes "
                         f"are {hdr.shape}, {sem.shape} and {depth.shape}")
    sky = sem == labels.SKY
    colour = hdr[~sky, :3].astype(np.float64)
    bad = int(np.count_nonzero(~np.isfinite(colour).all(axis=1)))
    if bad:
        raise ValueError(f"the HDR holds values that are not finite on {bad} pixels that are not sky")
    lit = np.empty(sem.shape + (3,))
    share = look.fog_factor(depth[~sky])[:, None]
    lit[~sky] = colour * (1.0 - share) + np.asarray(look.fog_colour(el)) * share
    rows, cols = np.nonzero(sky)
    lit[sky] = look.sky_radiance(pixel_directions(pose, rows, cols), look.sun_direction(el, az))
    return look.tone_map(lit, exposure)


def png_bytes(a) -> bytes:
    """a encoded as a PNG by cv2 with unchanged depth, the bytes that writers create new (paths.write_new). ValueError
    for anything but uint8 or uint16 of shape (H, W), (H, W, 3) or (H, W, 4): cv2 would write other types as 8 bits and
    read (H, W, 1) or 1-D arrays back in another shape."""
    a = np.ascontiguousarray(a)
    if a.dtype not in (np.uint8, np.uint16) or not (a.ndim == 2 or (a.ndim == 3 and a.shape[2] in (3, 4))):
        raise ValueError(f"a {a.dtype} array of shape {a.shape}: a PNG keeps uint8 or uint16 of shape (H, W), "
                         "(H, W, 3) or (H, W, 4) only")
    ok, buf = cv2.imencode(".png", a)
    if not ok:
        raise RuntimeError("cv2.imencode('.png') failed")
    return buf.tobytes()


def decode_png(data: bytes, name: str) -> np.ndarray:
    """The image that the bytes data of the file name hold, as cv2 decodes it from memory with IMREAD_UNCHANGED (depth
    and channels as stored); ValueError naming the file when cv2 cannot decode it."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED) if data else None
    if image is None:
        raise ValueError(f"{name}: cv2 cannot decode it as an image")
    return image


def read_png(path: str) -> np.ndarray:
    """The image at path, read with paths.read_bytes (after paths.check_allowed) and decoded by decode_png."""
    return decode_png(paths.read_bytes(path), path)


def versions() -> dict:
    """The tool versions of an encoding: python, numpy and cv2."""
    return {"python": platform.python_version(), "numpy": np.__version__, "cv2": cv2.__version__}


def _manifest(path: str, what: str) -> dict:
    """{"path", "sha256", "content"} of the JSON object at path, read once through paths.read_bytes; ValueError naming
    what when the file is missing, and naming the file when it is not valid JSON or not a JSON object."""
    try:
        data = paths.read_bytes(path)
    except FileNotFoundError:
        raise ValueError(f"no {what}: {path}") from None
    content = paths.decode_json(data, path)
    if not isinstance(content, dict):
        raise ValueError(f"{path}: not a JSON object")
    return {"path": path, "sha256": paths.sha256(data), "content": content}


def load_draw(dataset: str, draw: str, variant) -> dict:
    """The manifests of the draw's two stages and of their base: {"draw", "inset" and "flat" (each {"path", "sha256",
    "content"} of paths.run_folder("stages", dataset, variant)/<draw>/<flavour>/manifest.json), "base" (the same of the
    base manifest that both name, its path as they write it), "path_value" (the union of the base's and the inset
    manifest's)}. ValueError, naming the draw or the file, when the draw is not a plain folder name, when a manifest
    is missing, not valid JSON or not the stage of dataset's draw and flavour, when the two stages name other base
    manifests or other sha256 values for it, when the base manifest's sha256 is not the one they name or it is not a
    manifest of paths.SCENE_ID, and when the base and the inset manifest name one prim path both."""
    if not paths.is_plain(draw):
        raise ValueError(f"the draw {draw!r} is not a plain folder name")
    found = {"draw": draw}
    for flavour in FLAVOURS:
        path = f"{paths.run_folder('stages', dataset, variant)}/{draw}/{flavour}/manifest.json"
        found[flavour] = _manifest(path, f"manifest of the {flavour} stage of {draw}")
        content = found[flavour]["content"]
        if (content.get("dataset"), content.get("draw"), content.get("flavour")) != (dataset, draw, flavour):
            raise ValueError(f"{path} is not the {flavour} stage of {dataset}'s draw {draw}")
    entries = [found[flavour]["content"].get("base") for flavour in FLAVOURS]
    if not all(isinstance(entry, dict) and isinstance(entry.get("manifest"), str) for entry in entries):
        raise ValueError(f"the stage manifests of {draw} name no base manifest")
    inset, flat = entries
    if (os.path.normcase(os.path.abspath(inset["manifest"])) != os.path.normcase(os.path.abspath(flat["manifest"]))
            or inset.get("manifest_sha256") != flat.get("manifest_sha256")):
        raise ValueError(f"the inset and flat stages of {draw} name other base manifests: {inset['manifest']} "
                         f"({inset.get('manifest_sha256')}) and {flat['manifest']} ({flat.get('manifest_sha256')})")
    base = found["base"] = _manifest(inset["manifest"], f"base manifest of {draw}")
    if base["sha256"] != inset.get("manifest_sha256"):
        raise ValueError(f"{base['path']}: its sha256 {base['sha256']} is not the sha256 that the stage manifests of "
                         f"{draw} name ({inset.get('manifest_sha256')})")
    if base["content"].get("scene_id") != paths.SCENE_ID:
        raise ValueError(f"{base['path']} is not a base manifest of the scene {paths.SCENE_ID}")
    elements, parts = base["content"].get("path_value"), found["inset"]["content"].get("path_value")
    if not (isinstance(elements, dict) and isinstance(parts, dict)):
        raise ValueError(f"the base manifest or the inset stage's manifest of {draw} holds no path_value")
    shared = sorted(set(elements) & set(parts))
    if shared:
        raise ValueError(f"{draw}: the base manifest and the inset stage's manifest both name {', '.join(shared)}")
    found["path_value"] = {**elements, **parts}
    return found


def read_raw(raw_dir: str) -> dict[str, bytes]:
    """{file name: bytes} of the RAW_FILES of the raw frame folder raw_dir, each read once through paths.read_bytes
    (raw_dir passes paths.check_allowed first). ValueError when meta.json or flat.json is missing (its render pass has
    not finished this frame) or another raw file is missing."""
    raw_dir = paths.check_allowed(raw_dir)
    for name in ("meta.json", "flat.json"):
        if not os.path.isfile(os.path.join(raw_dir, name)):
            raise ValueError(f"{raw_dir}: no {name}; its render pass has not finished this frame")
    data = {}
    for name in RAW_FILES:
        try:
            data[name] = paths.read_bytes(os.path.join(raw_dir, name))
        except FileNotFoundError:
            raise ValueError(f"{raw_dir}: no {name}") from None
    return data


def _check_records(key: str, meta, flat, draw: dict) -> None:
    """ValueError unless meta.json and flat.json are JSON objects of the key and of the draw of draw (load_draw's), and
    each names the usd_sha256 of its stage (meta.json the inset stage's, flat.json the flat stage's) and the sha256 of
    that stage's manifest (manifest_sha256) as they are on disk; otherwise the frame was rendered from another stage."""
    for name, record, flavour in (("meta.json", meta, "inset"), ("flat.json", flat, "flat")):
        if not isinstance(record, dict):
            raise ValueError(f"{name} is not a JSON object")
        if record.get("key") != key:
            raise ValueError(f"{name} names the key {record.get('key')!r}; the folder holds another frame")
        if record.get("draw") != draw["draw"]:
            raise ValueError(f"{name} names the draw {record.get('draw')!r}, not {draw['draw']}")
        manifest = draw[flavour]
        if (record.get("usd_sha256"), record.get("manifest_sha256")) != (manifest["content"].get("usd_sha256"),
                                                                       manifest["sha256"]):
            raise ValueError(f"{name} names the stage usd_sha256 {record.get('usd_sha256')!r} and the manifest sha256 "
                             f"{record.get('manifest_sha256')!r}, not those of the {flavour} stage of {draw['draw']} "
                             f"on disk ({manifest['content'].get('usd_sha256')!r} and {manifest['sha256']!r}): it was "
                             "rendered from another stage")


def _number(value) -> bool:
    """True when value is a finite JSON number (int or float, not bool)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def draw_sun(draw: dict) -> dict | None:
    """The sun of a draw, {name: value} of the SUN_FIELDS of the scene_draw of the draw's inset manifest on disk (draw:
    load_draw's), a value None where that scene_draw lacks the field; None when the manifest holds no scene_draw
    object. look_inputs and compare.py take a draw's sun from it."""
    scene_draw = draw["inset"]["content"].get("scene_draw")
    return {name: scene_draw.get(name) for name in SUN_FIELDS} if isinstance(scene_draw, dict) else None


def look_inputs(meta: dict, hdr_bytes: bytes, draw: dict) -> dict:
    """What post_rgb takes from meta.json (meta, a JSON object that passed _check_records): {"pose", "exposure", "sun"
    ({SUN_FIELDS})}, once meta.json names the sha256 of hdr_bytes, the bytes of the hdr.npy beside it, as its
    hdr_sha256, holds an exposure that is a finite number above 0 and a pose with the numbers POSE_FIELDS, and names as
    its sun the draw's (draw_sun of draw, load_draw's), both numbers. ValueError naming meta.json otherwise."""
    digest = paths.sha256(hdr_bytes)
    if meta.get("hdr_sha256") != digest:
        raise ValueError(f"meta.json names the hdr.npy sha256 {meta.get('hdr_sha256')!r}, not that of the hdr.npy "
                         f"beside it ({digest}); the folder holds the HDR of another render")
    if not (_number(meta.get("exposure")) and meta["exposure"] > 0):
        raise ValueError(f"meta.json records the exposure {meta.get('exposure')!r}, not a finite number above 0")
    pose = meta.get("pose")
    if not (isinstance(pose, dict) and all(_number(pose.get(name)) for name in POSE_FIELDS)):
        raise ValueError(f"meta.json records no pose with the numbers {paths.joined(list(POSE_FIELDS))}")
    sun = draw_sun(draw)
    if sun is None or meta.get("sun") != sun or not all(_number(value) for value in sun.values()):
        raise ValueError(f"meta.json names the sun {meta.get('sun')!r}, not the sun {sun!r} of the scene_draw of the "
                         f"inset stage of {draw['draw']} on disk")
    return {"pose": pose, "exposure": meta["exposure"], "sun": sun}


def expected_enc(key: str, data: dict, draw: dict, inputs: dict) -> dict:
    """The values of enc.json that a key's encoding gives today, besides the files it writes and their class pixels:
    {"key", "draw", "exposure" and "sun" (inputs, look_inputs' of meta.json: those of rgb.png), "raw" (the sha256 of
    the raw files' bytes data), "manifests" ({"base", "inset", "flat"}: the sha256 of draw's manifests), "code"
    (today's code hashes of CODE_FILES), "versions"}."""
    return {"key": key, "draw": draw["draw"], "exposure": inputs["exposure"], "sun": inputs["sun"],
            "raw": {name: paths.sha256(data[name]) for name in RAW_FILES},
            "manifests": {name: draw[name]["sha256"] for name in ("base", "inset", "flat")},
            "code": paths.code_hashes(*CODE_FILES), "versions": versions()}


def encode_frame(raw_dir: str, data: dict, draw: dict) -> tuple[dict, dict]:
    """(the encoded files {name: bytes} in the order of ENCODED_FILES, enc.json's content) of the raw frame folder
    raw_dir from the bytes data of its RAW_FILES (read_raw's) and its draw's manifests draw (load_draw's), built in
    memory. meta.json and flat.json must pass _check_records and meta.json look_inputs; sem.png comes from raw.npz's
    semantic ids, inst.png from its instance ids through draw's path_value, depth.png (encode_depth) and depth_m.npy
    (float32 metres, 0 where the depth is not finite or not above 0) from depth_flat.npy, and rgb.png from hdr.npy
    (float16 (H, W, 4) of the frame's height and width): post_rgb of it, sem.png's classes, depth_m.npy's depths and
    meta.json's pose, sun and exposure, written in BGR. enc.json is expected_enc's values with "files" (the sha256 of
    each encoded file) and "class_pixels" (pixels per class name, "sky" for labels.SKY). ValueError for a refusal (the
    key is not named here)."""
    key = os.path.basename(os.path.normpath(raw_dir))
    meta = paths.decode_json(data["meta.json"], os.path.join(raw_dir, "meta.json"))
    flat = paths.decode_json(data["flat.json"], os.path.join(raw_dir, "flat.json"))
    _check_records(key, meta, flat, draw)
    inputs = look_inputs(meta, data["hdr.npy"], draw)
    id_maps = paths.decode_json(data["labels.json"], os.path.join(raw_dir, "labels.json"))
    if not (isinstance(id_maps, dict) and isinstance(id_maps.get("semantic"), dict)
            and isinstance(id_maps.get("instance"), dict)):
        raise ValueError("labels.json holds no semantic and instance idToLabels maps")
    raw = paths.decode_npz(data["raw.npz"], os.path.join(raw_dir, "raw.npz"))
    hdr = paths.decode_npy(data["hdr.npy"], os.path.join(raw_dir, "hdr.npy"))
    depth = paths.decode_npy(data["depth_flat.npy"], os.path.join(raw_dir, "depth_flat.npy"))
    sem = encode_semantic(raw["sem"], id_maps["semantic"])
    if not (hdr.dtype == np.float16 and hdr.ndim == 3 and hdr.shape[2] == 4 and hdr.shape[:2] == sem.shape):
        raise ValueError(f"hdr.npy is {hdr.dtype} of shape {hdr.shape}, not float16 (H, W, 4) of the frame's "
                         f"{sem.shape}")
    depth_m = np.where(np.isfinite(depth) & (depth > 0), depth, 0).astype(np.float32)
    rgb = post_rgb(hdr, sem, depth_m, inputs["pose"], *(inputs["sun"][name] for name in SUN_FIELDS),
                   inputs["exposure"])
    files = {"sem.png": png_bytes(sem),
             "inst.png": png_bytes(encode_instance(raw["inst"], id_maps["instance"], draw["path_value"])),
             "depth.png": png_bytes(encode_depth(depth)), "depth_m.npy": paths.npy_bytes(depth_m),
             "rgb.png": png_bytes(rgb[..., ::-1])}
    codes, counts = np.unique(sem, return_counts=True)
    enc = expected_enc(key, data, draw, inputs)
    enc = {"key": enc["key"], "draw": enc["draw"], "exposure": enc["exposure"], "sun": enc["sun"],
           "class_pixels": {("sky" if code == labels.SKY else labels.CLASSES[code]): int(count)
                            for code, count in zip(codes.tolist(), counts)},
           "raw": enc["raw"], "files": {name: paths.sha256(files[name]) for name in ENCODED_FILES},
           "manifests": enc["manifests"], "code": enc["code"], "versions": enc["versions"]}
    return files, enc


def write_encoded(out_dir: str, files: dict, enc: dict) -> None:
    """Create the files (name: bytes) in out_dir, made by paths.make_folder, in their order with paths.write_new, and
    enc.json (paths.json_bytes of enc) last. FileExistsError, before anything is written, when out_dir already holds
    files: outputs are never overwritten."""
    out_dir = paths.check_allowed(out_dir)
    if os.path.isdir(out_dir) and os.listdir(paths.check_allowed(out_dir)):
        raise FileExistsError(f"{out_dir} already holds files; outputs are never overwritten")
    paths.make_folder(out_dir)
    for name, data in files.items():
        paths.write_new(os.path.join(out_dir, name), data)
    paths.write_new(os.path.join(out_dir, "enc.json"), paths.json_bytes(enc))


def encode_render(raw_dir: str, draw: dict, out_dir: str) -> dict:
    """Encode the raw frame folder raw_dir, of the draw whose manifests draw holds (load_draw's), into out_dir and
    return enc.json's content: read_raw, encode_frame and write_encoded. ValueError, its message starting with the key
    (raw_dir's name), for a refusal of read_raw or encode_frame, before anything is written; FileExistsError when
    out_dir already holds files."""
    key = os.path.basename(os.path.normpath(raw_dir))
    try:
        files, enc = encode_frame(raw_dir, read_raw(raw_dir), draw)
    except ValueError as e:
        raise ValueError(f"{key}: {e}") from e
    write_encoded(out_dir, files, enc)
    return enc


def encoded_state(out_dir: str, expected: dict) -> str:
    """The state of a key's output folder: "new" when out_dir is missing or empty; "same" when it holds exactly
    ENCODED_FILES and enc.json, enc.json holds every value of expected (expected_enc's) and the sha256 of each encoded
    file is the one that enc.json gives; else the reason the run stops."""
    out_dir = paths.check_allowed(out_dir)
    if not os.path.exists(out_dir) or (os.path.isdir(out_dir) and not os.listdir(paths.check_allowed(out_dir))):
        return "new"
    if not os.path.isfile(os.path.join(out_dir, "enc.json")):
        return "its encoded folder holds files but no enc.json"
    names = sorted(os.listdir(paths.check_allowed(out_dir)))
    if names != sorted(ENCODED_FILES + ("enc.json",)):
        return f"its encoded folder holds {', '.join(names)}, not the files of one encoded frame"
    try:
        enc = paths.read_json(os.path.join(out_dir, "enc.json"))
    except ValueError:
        return "its enc.json is not valid JSON"
    if not isinstance(enc, dict):
        return "its enc.json is not a JSON object"
    differ = [name for name, value in expected.items() if enc.get(name) != value]
    if enc.get("files") != {name: paths.sha256(paths.read_bytes(os.path.join(out_dir, name)))
                            for name in ENCODED_FILES}:
        differ.append("files (the encoded files differ from the sha256 that it gives)")
    if differ:
        return f"its enc.json holds other values of {', '.join(differ)}"
    return "same"


def main(argv: list[str] | None = None) -> None:
    """Encode each raw folder <key> of paths.run_folder("raw", dataset, variant) that has meta.json and flat.json
    into paths.run_folder("encoded", dataset, variant)/<key> (--variant, default carryover), in key order, skipping and
    stopping as the module docstring says; prints "encoded N frames" and the counts of unchanged keys and of incomplete
    raw folders. A refusal (of read_raw, load_draw, the records (_check_records and look_inputs), encoded_state or
    encode_frame) stops the run with SystemExit naming the key; nothing of that key is written."""
    ap = argparse.ArgumentParser(description="Encode the raw Isaac frames of a dataset "
                                             "(D:/isaac/out/m3/<variant>/raw/<dataset>) as the browser's sem.png, "
                                             "inst.png, depth.png and rgb.png, with depth_m.npy and enc.json, in "
                                             "D:/isaac/out/m3/<variant>/encoded/<dataset>.")
    ap.add_argument("--dataset", required=True, type=lambda text: paths.folder_name(text, "dataset"),
                    help="a dataset with raw frames in D:/isaac/out/m3/<variant>/raw/<dataset>, e.g. gercekci-v2")
    ap.add_argument("--variant", default=paths.VARIANTS[0], choices=paths.VARIANTS,
                    help="the render variant whose raw frames are encoded")
    args = ap.parse_args(argv)
    dataset, variant = args.dataset, args.variant
    raw_root = paths.run_folder("raw", dataset, variant)
    out_root = paths.run_folder("encoded", dataset, variant)
    rename = paths.rename_text(out_root)
    root = paths.check_allowed(raw_root)
    if not os.path.isdir(root):
        raise SystemExit(f"no raw frames of {dataset}: {raw_root} is not a folder")
    draws: dict[str, dict] = {}
    encoded = unchanged = incomplete = 0
    for key in sorted(os.listdir(paths.check_allowed(root))):
        raw_dir = os.path.join(root, key)
        if not os.path.isdir(raw_dir):
            continue
        if not all(os.path.isfile(os.path.join(raw_dir, name)) for name in ("meta.json", "flat.json")):
            incomplete += 1
            continue
        out_dir = os.path.join(out_root, key)
        try:
            data = read_raw(raw_dir)
            meta = paths.decode_json(data["meta.json"], os.path.join(raw_dir, "meta.json"))
            draw_key = meta.get("draw") if isinstance(meta, dict) else None
            if draw_key not in draws:
                draws[draw_key] = load_draw(dataset, draw_key, variant)
            draw = draws[draw_key]
            _check_records(key, meta, paths.decode_json(data["flat.json"], os.path.join(raw_dir, "flat.json")), draw)
            state = encoded_state(out_dir, expected_enc(key, data, draw, look_inputs(meta, data["hdr.npy"], draw)))
            if state == "new":
                files, enc = encode_frame(raw_dir, data, draw)
        except ValueError as e:
            raise SystemExit(f"{key}: {e}") from None
        if state == "same":
            unchanged += 1
        elif state == "new":
            write_encoded(out_dir, files, enc)
            encoded += 1
        else:
            raise SystemExit(f"{key}: {state}; {rename}")
    print(f"encoded {encoded} frames" + (f", {unchanged} unchanged" if unchanged else "")
          + (f", {incomplete} incomplete (no meta.json or flat.json)" if incomplete else ""))


if __name__ == "__main__":
    main()
