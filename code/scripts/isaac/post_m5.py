"""The post step of M5 (M5 Tasks 11 and 26): the encoded frames of a plan's colour sets from M5's raw captures.

    PYTHONIOENCODING=utf-8 python -B scripts/isaac/post_m5.py --plan proto1213 [--sets varied single even ...]

The colour sets (design 5.12). The light sets LIGHT_SETS, varied (the draw's sun with a drawn sky and variety), single
(one fixed sky and sun for every frame of every draw, single_light.py) and even (even white light without a sun), are
each rendered with site content and without it (VARIANTS); a no-site set is named by its light set and NOSITE
(varied_nosite, single_nosite and even_nosite). The six are COLOUR_SETS, the HLG sets and encode_plan's default; the
plain set of design 5.10 stays readable as a record (ALL_SETS) and leaves the default.

The raw captures. render_list.py writes the raw captures of a plan into m5_folder("raw", plan, pass or set, key). The
label passes hold labels.npz (sem and inst ids uint32, depth float32 metres along the optical axis, +inf where nothing
is hit), labels.json (the semantic and instance idToLabels) and pass.json, written last (LABEL_FILES). GROUP_PASSES
names the flat and the tie pass of each group: flat and tie label the sets with site content ("shared"), flat_nosite
and tie_nosite the no-site sets ("nosite"), plain_flat and plain_tie the plain set. The colour sets hold the files of
render_frames.frame_files("inset", ...) (COLOUR_FILES): raw.npz (the colour capture's own rgba, sem and inst ids and
depth), hdr.npy (its HdrColor, float16 (H, W, 4), captured with the black background at the fixed exposure),
labels.json and meta.json, written last, which names the plan's sha256 (plan_sha256), the set (set), the layers, the
code hashes and "light" ({"elevation", "azimuth"}, the sun that lit the capture: the draw's in the varied set, the
fixed one in the single set, null in the even set). encode_plan writes each frame of each set given into
m5_folder("encoded", plan, set, key): the files of ENCODED_FILES in their order, meta.json last, so that a folder
without it is unfinished. An HLG set writes planes.npz, sem.png, inst.png, depth.png and meta.json: its rgb.jpg is left
to scripts/samedata/hlg_cut.py (M5 Task 27, design 5.12 (5)), which cuts it from planes.npz with ffmpeg and the real
frames' command, so that meta.json's "files" holds planes.npz's sha256 and no rgb.jpg, as hlg_cut.cut_plan requires.
The plain set writes rgb.png.

Labels (labels). Each pass's ids become the browser's encodings through its own labels.json, encode.encode_semantic
and encode.encode_instance with its group's path_value; tie_rule.merge_image then takes the tie pass's class and
instance where both passes see a labelled surface within tie_rule.TIE_TOL_M and the flat pass's elsewhere. Depth always
comes from the flat pass (encode.encode_depth: uint16 millimetres, 0 where nothing is hit). A group's path_value is
m5_stages.path_value of the draw's build (m5_stages.load_built), joined in the shared group with the "path_value" of
the people layer's record, m5_folder("layers", "shared", draw)/people.json, and in the plain group with the plain
layer's, m5_folder("layers", "plain", draw)/plain.json; the no-site passes open no people layer and take the build's
path_value alone. A layer record that gives a prim of the build another value, or a value that is not an int from 0 to
65535, stops the run.

Colour. The sky pixels of a colour capture are those whose class in its own labels (raw.npz with its labels.json) is
labels.SKY, as M3's encoder and M4's exposure step take the colour frame's own sky. The HDR of every other pixel must be
finite (a float16 overflow shows as an infinity); otherwise the frame stops with its set and key named, and nothing of
the run is written. lit gives the linear BT.709 image of an HLG set: the HDR's red, green and blue; on the sky pixels
the set's sky, in the varied and the single set sky_var.sample_sky of the draw's rolled sky texture in each sky pixel's
direction (encode.pixel_directions at the frame's pose) times its radiance_scale, and in the even set
even_light.EVEN_SKY; on the other pixels, in the varied and the single set only, the browser's FogExp2 c (1 - f) + h f,
with f = look.fog_factor of the depth and h the sky's horizon colour (the record's horizon_rgb, already at the
radiance_scale). The varied set's sky is the record of its layer, m5_folder("layers", "varied", draw)/sky.json, that
sky_var.write_layer returns (format sky_var.LAYER_FORMAT), with the rolled texture sky.hdr beside it; the single set's
is m5_folder("layers", "single", draw)/single.json, single_light.write_layer's record (format
single_light.LAYER_FORMAT), with single.hdr beside it. Each record names its texture's path, sha256 and size and the
variety with roll, radiance_scale and horizon_rgb, and the single record its fixed sun (the variety's "draw"). A
no-site set takes its light set's sky. colour runs hlg_chain.chain on lit at the set's scale and keeps the chain's
10-bit planes as planes.npz (y, cb and cr); the chain's own JPEG (its step 5, by cv2) is not kept. The plain set's
colour is encode.post_rgb, the browser look of M3's encoder (look.sky_radiance on the sky pixels, look.fog_colour by
look.fog_factor, look.tone_map), at the plan frame's exposure with the draw's sun, written as rgb.png in cv2's BGR
order. encode_plan gives colour the plan frame's pose and, for the fog, the flat pass's depth of the set's own group,
as M3's encoder takes the flat pass's depth; colour called alone takes the pose that the raw meta.json records and the
colour capture's own depth.

Exposure. Each HLG set is metered by the S25 camera, per set and frame: s25_camera.meter_still of the linear image on
its pixels that are not sky, with an elevation as the meter's sunlit reference (REFERENCES): in the varied set the
draw's sun; in the single set its fixed light, the raw record's "light", which must be the single layer record's fixed
sun; in the even set, which has no sun, the single light's elevation, the single layer record's fixed sun (42.93
degrees, the sun of the prepared sky kloofendal_43d_clear_puresky), the same for every even frame. The user decided
on 13 December 2026 that the even set is metered as the varied set is, in place of the fixed even_light.EVEN_SCALE
(design 5.12 (3)), and the controller ruled its reference that day; the elevation sets only the meter's clamp range.
A dataset frame, a still, keeps its own reading. The samples of each tour are taken in time order, their times and
camera rate from the tour's trajectory (traj_read.camera_samples' t and the trajectory's sampling camera_hz; the
sample's pose must be the plan's, or the tour was built again after the plan), and s25_camera.meter_tour smooths each
set's readings, which it does only over consecutive camera samples. A no-site frame takes its with-site frame's
exposure, the scale of the frame in its light set, so that the pair differs in content only (design 5.12 (2)); its own
reading (metered) and its own smoothed scale (own_scale) are recorded. The light set's captures are read, checked and
metered for that also when the light set is not among the sets encoded. The plain set takes the plan frame's exposure.

Site content and the rules of design 5.12. Site content is the browser's site items, of the classes SITE_CLASSES
(material, 11, and worker, 12); a site instance value is a value of site.json's path_value (the draw's site meshes,
each at its item's id + 1). Before anything is written, every no-site frame must pass (a): its no-site renders, the
flat_nosite and the tie_nosite pass (whose pixels its labels take) and the colour capture of each no-site set read,
hold no pixel of a class of SITE_CLASSES and no site instance value; and (b): outside the pixels that site content
covers in its with-site frame (the frame's pixels of a class of SITE_CLASSES, those of its sem.png, as
scripts/samedata/compare.rule_b takes them, so that the rule can be checked again from the encoded frames alone), its
class, instance and depth (the values of sem.png, inst.png and depth.png) equal the with-site frame's exactly. A
pixel of a site mesh in the flat pass to which the tie rule gives another class is compared too: depth.png keeps the
site mesh's depth there, so a no-site frame that sees the surface behind it stops. Each no-site render records proof
of its variant: the pass.json of the no-site passes and the meta.json of a no-site colour capture name the draw's
no-site layer record, m5_folder("layers", "nosite", draw)/nosite.json (nosite.write_layer's, format nosite.FORMAT),
among their layers with the sha256 that it has now, and a raw record of a set with site content does not name it. A
failure stops the run with a ValueError naming the set, the key and the rule.

The run (encode_plan). The plan is read through m5_stages.read_plan (plan.read_plan, the design's call 7) and its
sha256 is recorded. Before anything is written, every output folder of the sets given must be missing
(FileExistsError with paths.rename_text of the set's folder: outputs are never overwritten), and a check pass over the
draws (in the plan's order, each with its frames in the plan's order) reads and checks every raw folder of the sets
given and of the light sets whose readings their no-site sets take, encodes the labels, checks rules (a) and (b),
builds the linear image and meters it (for the plain set the finite check alone); a refusal raises ValueError naming
the set and the key. Each set's tours are then smoothed, and a write pass encodes each frame again and writes its
files. A colour raw record must name the plan's sha256 and its folder's set, and in the single set its light; its key,
draw, pose (x, y, z, yaw_deg, pitch_deg and roll_deg), exposure, sun, light and hdr_sha256, the record_sha256 of a
layer record that this step reads where the record's layers name that record (record), and a pass.json's key, pass
and plan_sha256, are checked where the record holds them.

meta.json (FORMAT) holds the plan's name and sha256 (plan_sha256), the key, the set, its variant ("site" or
"nosite"), the draw, the frame's source, kind, camera storey and pose; "exposure" (the rule and the scale given to the
colour step; in an HLG set also its own metered value, the elevation and its reference, s25_camera.split's time, gain,
f-number and EV100 at the scale, the tour's samples, the profile and its assumptions, and in a no-site set own_scale
and with_site, its light set's metered value and scale); "sky" (the set's sky record: the layer record's and the
texture's path and sha256 with the variety and the fog, EVEN_SKY, or the browser's sun); "colour" (colour's record:
the scale or the exposure, the chain's record with its assumptions or post_rgb's look, the fog, the count of sky
pixels, the raw folder's sha256 per file with its record's plan sha256, layers and code, and in an HLG set rgb_jpg,
the cut that makes rgb.jpg); "labels" (the passes' folders and sha256 per file, the rule, its tolerance, the values,
the relabelled pixels and the pixels per class); in a no-site set "rules" (rules (a) and (b): the renders checked,
the site classes and codes, the count of site instance values, the pixels that site content covers in the with-site
frame and the pixels compared, and the with-site passes' folders and files); "layers" ({"raw": the raw record's
layers, "records": the path and sha256 of each layer record and texture read, the no-site layer record among them in
a no-site set}); "build" (the build's folder and the sha256 of build.json and its manifests); "files" (the sha256 of
each file written before it); "code" (paths.code_hashes of CODE_FILES, taken once per run), "versions" and "seconds".
encode_plan returns the run record (RUN_FORMAT); main writes it as
m5_folder("records", "encode")/<plan>_<YYYYmmdd-HHMMSS>.json, appends a LOG.md line through paths.log_line, prints the
count and returns 0, and ends with SystemExit naming a refusal.

Interface:
    LIGHT_SETS, VARIANTS, NOSITE, COLOUR_SETS, ALL_SETS, GROUP_PASSES, LABEL_PASSES, LABEL_FILES, COLOUR_FILES,
    HLG_FILES, ENCODED_FILES, LAYER_RECORDS, SKY_TEXTURE, SINGLE_TEXTURE, SITE_CLASSES, SITE_CODES, REFERENCES,
    FORMAT, RUN_FORMAT, CODE_FILES (this module and every scripts/isaac module that it imports).
    check_sets(sets) -> tuple: a selection of ALL_SETS, at least one and none twice (ValueError otherwise).
    light_of(set_name) -> str: the light set of set_name ("plain" for the plain set); variant_of(set_name) -> str.
    merge_values(build, extra, draw_key, what) -> dict: a build's path_value with a layer record's added.
    labels(flat_dir, tie_dir, path_value) -> {"sem" uint8, "inst" uint16, "depth_mm" uint16, "relabelled" bool,
        "depth_m" float32 (the flat depth, 0 where nothing is hit), "passes" {pass: {"folder", "files", "record",
        "sem", "inst"}} (each pass's own class codes and instance values)}.
    site_rules(nosite_labels, site_labels, site_values) -> dict: rules (a) and (b) of a no-site frame's labels.
    lit(hdr, sem, depth_m, pose, sky) -> float64 (H, W, 3): the linear BT.709 image of an HLG set.
    sky_of(set_name, draw_key, scene_draw) -> dict: the set's sky ("kind": varied, single, even or browser).
    read_colour(raw_dir, set_name) -> dict: a colour raw folder, read once and checked.
    colour(raw_dir, set_name, sky, scale, *, pose=None, depth_m=None) -> {"bgr" uint8 (H, W, 3), "record", "files"
        ({name: bytes}: planes.npz, or rgb.png)}.
    tour_times(frames) -> {key: {"stem", "index", "t", "camera_hz"}} of a plan's tour samples.
    encode_plan(plan_name, sets=None) -> dict: the run record (sets None means COLOUR_SETS).
    versions() -> dict: python, numpy and cv2; main(argv) -> int.
LIGHT_SETS and VARIANTS are the names that M5 Task 25 gives m5_paths as SETS and VARIANTS; a test pins them together.
Reads pass paths.check_allowed (paths.read_bytes) and writes paths.check_writable (paths.make_folder and
paths.write_new); nothing is deleted or overwritten. The module imports numpy, cv2 and scripts/isaac modules, and no
engine: usd-core's pxr comes in through m5_stages and nosite, and Isaac Sim loads only inside a session.
"""
from __future__ import annotations

import argparse
import math
import os
import platform
import re
import time

import cv2
import numpy as np

import encode
import even_light
import hlg_chain
import labels as classes
import look
import m5_paths
import m5_stages
import nosite
import paths
import render_frames
import s25_camera
import single_light
import sky_var
import tie_rule
import traj_read

# post_m5.py and every scripts/isaac module that it imports, directly or through another module
CODE_FILES = ("post_m5.py", "encode.py", "even_light.py", "hlg_chain.py", "labels.py", "look.py", "m5_paths.py",
              "m5_stages.py", "nosite.py", "paths.py", "render_frames.py", "s25_camera.py", "single_light.py",
              "sky_var.py", "tie_rule.py", "traj_read.py", "auto_exposure.py", "camera.py", "clutter.py",
              "draw_usd.py", "figures.py", "frame_ref.py", "inset.py", "isaac_app.py", "jsnum.py", "lidar_model.py",
              "m4_paths.py", "meshes.py", "parts.py", "pbr.py", "scene_pkg.py", "scene_usd.py", "shapes.py",
              "site_extra.py", "site_models.py", "site_usd.py", "states.py")

LIGHT_SETS = ("varied", "single", "even")          # the light sets of design 5.12 (m5_paths.SETS from M5 Task 25)
VARIANTS = ("site", "nosite")                      # with and without site content (m5_paths.VARIANTS)
NOSITE = "_nosite"                                 # a no-site set: its light set's name and NOSITE
COLOUR_SETS = LIGHT_SETS + tuple(name + NOSITE for name in LIGHT_SETS)    # the HLG sets, encode_plan's default
ALL_SETS = COLOUR_SETS + ("plain",)                # the plain set stays readable as a record
GROUP_PASSES = {"shared": ("flat", "tie"), "nosite": ("flat_nosite", "tie_nosite"),
                "plain": ("plain_flat", "plain_tie")}     # (flat pass, tie pass) of each group of label passes
LABEL_PASSES = {**{name: GROUP_PASSES["shared"] for name in LIGHT_SETS},
                **{name + NOSITE: GROUP_PASSES["nosite"] for name in LIGHT_SETS},
                "plain": GROUP_PASSES["plain"]}    # (flat pass, tie pass) of each set
LABEL_FILES = ("labels.npz", "labels.json", "pass.json")  # a label pass's files, pass.json written last
COLOUR_FILES = render_frames.PASSES["inset"]      # raw.npz, hdr.npy, labels.json and meta.json, meta.json last
HLG_FILES = ("planes.npz", "sem.png", "inst.png", "depth.png", "meta.json")    # rgb.jpg is hlg_cut's (Task 27)
ENCODED_FILES = {**{name: HLG_FILES for name in COLOUR_SETS},
                 "plain": ("rgb.png", "sem.png", "inst.png", "depth.png", "meta.json")}
LAYER_RECORDS = {"people": ("shared", "people.json"), "plain": ("plain", "plain.json"), "sky": ("varied", "sky.json"),
                 "single": ("single", "single.json"),
                 "nosite": ("nosite", "nosite.json")}    # {name: (group, file)} under m5_folder("layers", group, draw)
SKY_TEXTURE = "sky.hdr"                            # the rolled sky texture beside sky.json
SINGLE_TEXTURE = single_light.TEXTURE_NAME         # the single set's rolled sky texture beside single.json
# the rolled skies: {light set: (its layer record, the record's format, its texture, its writer)}
ROLLED_SKIES = {"varied": ("sky", sky_var.LAYER_FORMAT, SKY_TEXTURE, "sky_var.write_layer"),
                "single": ("single", single_light.LAYER_FORMAT, SINGLE_TEXTURE, "single_light.write_layer")}
SKY_KINDS = {"varied": "varied", "single": "single", "even": "even",
             "plain": "browser"}                   # the sky that each light set's colour takes
SET_LAYERS = {"varied": ("people", "sky", "sky_texture"), "single": ("people", "single", "single_texture"),
              "even": ("people", "single"), "varied_nosite": ("nosite", "sky", "sky_texture"),
              "single_nosite": ("nosite", "single", "single_texture"), "even_nosite": ("nosite", "single"),
              "plain": ("plain",)}                 # the layer records and textures that each set's encoding reads
SITE_CLASSES = ("material", "worker")              # design 5.12: the classes of site content, 11 and 12
SITE_CODES = tuple(classes.CODE[name] for name in SITE_CLASSES)
LIGHT_FIELDS = ("elevation", "azimuth")            # a colour raw record's "light", the sun that lit the capture
REFERENCES = {"varied": "the draw's sun elevation",
              "single": "the single set's fixed light: the raw record's light, the single layer record's fixed sun",
              "even": "the single light's elevation, the single layer record's fixed sun, for every even frame: the "
                      "even set has no sun (the controller's ruling of 13 December 2026)"}   # the meter's reference
VALUES = {"shared": "m5_stages.path_value of the build with people.json's path_value",
          "nosite": "m5_stages.path_value of the build alone: the no-site passes open no people layer",
          "plain": "m5_stages.path_value of the build with plain.json's path_value"}
RGB_JPG = ("left to scripts/samedata/hlg_cut.py (M5 Task 27, design 5.12 (5)), which cuts it from planes.npz with "
           "ffmpeg and the real frames' command; the chain's own JPEG (its step 5, by cv2) is not kept")
FORMAT = "m5-encoded/2"
RUN_FORMAT = "m5-encode-run/2"
MAX_VALUE = 65535                                  # the largest value of inst.png
SHA256 = re.compile(r"[0-9a-f]{64}")


# ------------------------------------------------------------------------------------------------ small checks

def _number(value) -> bool:
    """True when value is a finite number (int or float, not bool)."""
    return (isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _positive(value, what: str) -> float:
    """value as a float once it is a finite number above 0; ValueError naming what otherwise."""
    if not (_number(value) and float(value) > 0.0):
        raise ValueError(f"{what} must be a finite number above 0, not {value!r}")
    return float(value)


def _set_name(set_name) -> str:
    if set_name not in ALL_SETS:
        raise ValueError(f"M5 has no render set {set_name!r} to encode; the sets are {paths.joined(list(ALL_SETS))}")
    return set_name


def light_of(set_name) -> str:
    """The light set of set_name (varied, single or even) and "plain" for the plain set; ValueError for a set that
    ALL_SETS lacks."""
    set_name = _set_name(set_name)
    return set_name[:-len(NOSITE)] if set_name.endswith(NOSITE) else set_name


def variant_of(set_name) -> str:
    """The variant of set_name: "nosite" for a no-site set, "site" for a set with site content (the plain set among
    them); ValueError for a set that ALL_SETS lacks."""
    return VARIANTS[1] if _set_name(set_name).endswith(NOSITE) else VARIANTS[0]


def _group(set_name: str) -> str:
    """The group of label passes (GROUP_PASSES) that labels set_name."""
    if set_name == "plain":
        return "plain"
    return "nosite" if variant_of(set_name) == VARIANTS[1] else "shared"


def check_sets(sets) -> tuple:
    """sets as a tuple once it is a list or tuple of names of ALL_SETS, at least one and none twice; ValueError
    otherwise."""
    if isinstance(sets, str) or not isinstance(sets, (list, tuple)):
        raise ValueError(f"the render sets are a list of names of {paths.joined(list(ALL_SETS))}, not {sets!r}")
    out = tuple(sets)
    if not out or len(set(out)) != len(out):
        raise ValueError(f"the render sets {list(out)!r} are empty or name a set twice")
    for set_name in out:
        _set_name(set_name)
    return out


def _same_file(a, b: str) -> bool:
    """True when a is a str that names the file b (os.path.normcase of both absolute paths)."""
    return isinstance(a, str) and os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _files(folder: str, names: tuple, what: str) -> dict:
    """{name: bytes} of the files names of folder, each read once through paths.read_bytes; ValueError naming the
    folder for a missing file."""
    data = {}
    for name in names:
        try:
            data[name] = paths.read_bytes(os.path.join(folder, name))
        except FileNotFoundError:
            raise ValueError(f"{paths.posix(folder)} holds no {name}: {what} has not finished this frame") from None
    return data


def _record(data: bytes, path: str) -> dict:
    """The JSON object of the bytes data of the file path; ValueError naming the file otherwise."""
    content = paths.decode_json(data, path)
    if not isinstance(content, dict):
        raise ValueError(f"{paths.posix(path)} is not a JSON object")
    return content


def _id_maps(data: bytes, path: str) -> dict:
    """labels.json's {"semantic", "instance"} idToLabels maps; ValueError naming the file otherwise."""
    maps = _record(data, path)
    if not (isinstance(maps.get("semantic"), dict) and isinstance(maps.get("instance"), dict)):
        raise ValueError(f"{paths.posix(path)} holds no semantic and instance idToLabels maps")
    return maps


def _hit_depth(depth) -> np.ndarray:
    """float32 metres of depths, 0 where a depth is not finite or not above 0 (M3's depth_m.npy)."""
    d = np.asarray(depth)
    return np.where(np.isfinite(d) & (d > 0), d, 0).astype(np.float32)


def versions() -> dict:
    """The tool versions of an encoding: python, numpy and cv2."""
    return {"python": platform.python_version(), "numpy": np.__version__, "cv2": cv2.__version__}


# ------------------------------------------------------------------------------------------------ labels

def _label_pass(folder: str) -> dict:
    """One frame's label pass in folder, m5_folder("raw", plan, pass, key): {"folder", "pass", "key", "sem", "inst",
    "depth", "maps", "record", "files" (the sha256 of each file read)}. ValueError for a missing file, arrays that
    are missing or of other shapes or types, maps that are not idToLabels and a pass.json that is not a JSON object
    or names another key or pass than its folder."""
    folder = paths.check_allowed(folder)
    key, name = os.path.basename(folder), os.path.basename(os.path.dirname(folder))
    data = _files(folder, LABEL_FILES, f"the {name} pass")
    record = _record(data["pass.json"], os.path.join(folder, "pass.json"))
    for field, want in (("key", key), ("pass", name)):
        if field in record and record[field] != want:
            raise ValueError(f"{paths.posix(folder)}/pass.json names the {field} {record[field]!r}, not {want!r}")
    arrays = paths.decode_npz(data["labels.npz"], os.path.join(folder, "labels.npz"))
    missing = [k for k in ("sem", "inst", "depth") if k not in arrays]
    if missing:
        raise ValueError(f"{paths.posix(folder)}/labels.npz holds no {paths.joined(missing)}")
    sem, inst, depth = arrays["sem"], arrays["inst"], arrays["depth"]
    if not (sem.ndim == 2 and sem.shape == inst.shape == depth.shape and np.issubdtype(sem.dtype, np.integer)
            and np.issubdtype(inst.dtype, np.integer) and np.issubdtype(depth.dtype, np.floating)):
        raise ValueError(f"{paths.posix(folder)}/labels.npz holds sem {sem.dtype} {sem.shape}, inst {inst.dtype} "
                         f"{inst.shape} and depth {depth.dtype} {depth.shape}, not integer ids and float depths of "
                         "one shape (H, W)")
    return {"folder": paths.posix(folder), "pass": name, "key": key, "sem": sem, "inst": inst, "depth": depth,
            "maps": _id_maps(data["labels.json"], os.path.join(folder, "labels.json")), "record": record,
            "files": {n: paths.sha256(data[n]) for n in LABEL_FILES}}


def labels(flat_dir: str, tie_dir: str, path_value: dict) -> dict:
    """The labels of one frame from its flat pass in flat_dir and its tie pass in tie_dir (module docstring):
    {"sem": uint8 class codes, "inst": uint16 instance values, "depth_mm": uint16 millimetres of the flat pass,
    "relabelled": bool where the tie rule changed the flat pass's labels, "depth_m": float32 metres of the flat pass
    (0 where nothing is hit), "passes": {pass: {"folder", "files", "record", "sem", "inst"}}, with each pass's own
    class codes and instance values, which rule (a) reads}. ValueError for two folders of other frames or one
    folder twice, images of other shapes and what _label_pass, encode_semantic and encode_instance refuse (an id that
    its map lacks, a class that is not one name of labels.CODE, a prim path outside path_value)."""
    flat, tie = _label_pass(flat_dir), _label_pass(tie_dir)
    if flat["folder"] == tie["folder"] or flat["key"] != tie["key"] or flat["pass"] == tie["pass"]:
        raise ValueError(f"the flat pass {flat['folder']} and the tie pass {tie['folder']} are not two passes of "
                         "one frame")
    if flat["sem"].shape != tie["sem"].shape:
        raise ValueError(f"the flat pass's images are {flat['sem'].shape}, the tie pass's {tie['sem'].shape}")
    sem_f = encode.encode_semantic(flat["sem"], flat["maps"]["semantic"])
    inst_f = encode.encode_instance(flat["inst"], flat["maps"]["instance"], path_value)
    sem_t = encode.encode_semantic(tie["sem"], tie["maps"]["semantic"])
    inst_t = encode.encode_instance(tie["inst"], tie["maps"]["instance"], path_value)
    merged = tie_rule.merge_image(sem_f, inst_f, flat["depth"], sem_t, inst_t, tie["depth"])
    return {"sem": merged["cls"], "inst": merged["inst"], "depth_mm": encode.encode_depth(flat["depth"]),
            "relabelled": merged["relabelled"], "depth_m": _hit_depth(flat["depth"]),
            "passes": {p["pass"]: {"folder": p["folder"], "files": p["files"], "record": p["record"], "sem": sem,
                                   "inst": inst}
                       for p, sem, inst in ((flat, sem_f, inst_f), (tie, sem_t, inst_t))}}


def merge_values(build: dict, extra, draw_key: str, what: str) -> dict:
    """build's {prim path: value} with the entries of the layer record's path_value extra (named what) added;
    ValueError naming the draw when extra is not a dict, holds a value that is not an int from 0 to MAX_VALUE or
    gives a prim of build another value."""
    if not isinstance(extra, dict):
        raise ValueError(f"draw {draw_key}: {what} holds no path_value")
    out = dict(build)
    for path, value in extra.items():
        if not isinstance(path, str) or type(value) is not int or not 0 <= value <= MAX_VALUE:
            raise ValueError(f"draw {draw_key}: {what} gives {path!r} the value {value!r}, not an int from 0 to "
                             f"{MAX_VALUE}")
        if out.get(path, value) != value:
            raise ValueError(f"draw {draw_key}: {what} gives {path} the value {value}, the build {out[path]}")
        out[path] = value
    return out


def _class_pixels(sem) -> dict:
    """Pixels per class name ("sky" for labels.SKY) of class codes sem."""
    codes, counts = np.unique(sem, return_counts=True)
    return {("sky" if code == classes.SKY else classes.CLASSES[code]): int(count)
            for code, count in zip(codes.tolist(), counts)}


# ------------------------------------------------------------------------------------------------ the rules

def _rule_a(sem, inst, site_values, what: str) -> None:
    """Rule (a) for one no-site render (module docstring): ValueError naming what unless its class codes sem hold no
    class of SITE_CLASSES and its instance values inst none of site_values."""
    found = (int(np.count_nonzero(np.isin(sem, SITE_CODES))), int(np.count_nonzero(np.isin(inst, site_values))))
    if any(found):
        raise ValueError(f"rule (a): {what} holds {found[0]} pixels of the classes {paths.joined(list(SITE_CLASSES))} "
                         f"and {found[1]} pixels of a site instance value; a no-site render holds none")


RULE_B_CLASS_SHARE = 1e-4        # rule (b)'s class tolerance, a share of the frame's pixels (14 Dec 2026)


def site_rules(nosite_labels: dict, site_labels: dict, site_values) -> dict:
    """Rules (a) and (b) of design 5.12 (module docstring) for a no-site frame whose labels (labels') are
    nosite_labels, from its no-site passes, against its with-site frame's site_labels, with the draw's site instance
    values site_values: rule (a) on each no-site pass, then rule (b) on the merged labels and the depth outside the
    with-site frame's pixels of a class of SITE_CLASSES (the merged labels that sem.png holds, the cover of
    scripts/samedata/compare.rule_b). Returns the record {"a", "b", "with_site"} of meta.json's "rules"; ValueError
    naming the rule, the render and the pixels otherwise. The colour captures' rule (a) is the check pass's."""
    found = np.asarray(sorted({int(v) for v in site_values}), np.int64)
    for name, entry in nosite_labels["passes"].items():
        _rule_a(entry["sem"], entry["inst"], found, f"the {name} pass")
    if nosite_labels["sem"].shape != site_labels["sem"].shape:
        raise ValueError(f"rule (b): the no-site labels are {nosite_labels['sem'].shape}, the with-site labels "
                         f"{site_labels['sem'].shape}")
    cover = np.isin(site_labels["sem"], SITE_CODES)
    outside = ~cover
    differ = {what: int(np.count_nonzero((nosite_labels[field] != site_labels[field]) & outside))
              for what, field in (("class", "sem"), ("instance", "inst"), ("depth", "depth_mm"))}
    class_tol = int(RULE_B_CLASS_SHARE * outside.size)   # the user's decision of 14 Dec 2026: 0.01 % of the frame
    if differ["class"] > class_tol or differ["depth"]:   # depth decides exactly, class within class_tol;
        raise ValueError(f"rule (b): outside the {int(cover.sum())} pixels that site content covers in the with-site "
                         f"frame, {differ['class']} pixels differ in class, {differ['instance']} in instance and "
                         f"{differ['depth']} in depth; there a no-site frame equals its with-site frame in class and "
                         f"depth exactly (class within {class_tol} pixels)")   # instances: recorded in "differ"
    return {"a": {"renders": [*nosite_labels["passes"], "the colour capture of each no-site set read"],
                  "classes": list(SITE_CLASSES), "codes": list(SITE_CODES), "site_values": int(found.size)},
            "b": {"cover_pixels": int(cover.sum()), "compared_pixels": int(outside.sum()), "differ": differ,
                  "decides": "depth exactly and class within 0.01 % of the frame (the user's decisions of 14 Dec "
                             "2026); instance differences are reported",
                  "class_tolerance_pixels": class_tol,
                  "compared": "sem.png's, inst.png's and depth.png's values outside the with-site frame's pixels of a "
                              "class of SITE_CLASSES (its sem.png's), as scripts/samedata/compare.rule_b compares "
                              "them"},
            "with_site": {name: {"folder": entry["folder"], "files": entry["files"]}
                          for name, entry in site_labels["passes"].items()}}


# ------------------------------------------------------------------------------------------------ the sky and lit

def _layer_path(name: str, draw_key: str) -> str:
    """m5_folder("layers", group, draw_key)/<file> of the layer record name (LAYER_RECORDS), absolute, with forward
    slashes."""
    group, file_name = LAYER_RECORDS[name]
    return paths.posix(os.path.join(m5_paths.m5_folder("layers", group, draw_key), file_name))


def _layer_record(name: str, draw_key: str) -> dict:
    """{"path", "sha256", "content"} of the layer record name (LAYER_RECORDS) of draw_key, read once through
    paths.read_bytes; ValueError naming the draw when it is missing or not a JSON object."""
    path = _layer_path(name, draw_key)
    try:
        data = paths.read_bytes(path)
    except FileNotFoundError:
        raise ValueError(f"draw {draw_key}: no {os.path.basename(path)} at {path}; the draw's layers and their records "
                         "come first") from None
    return {"path": path, "sha256": paths.sha256(data), "content": _record(data, path)}


def _sun(scene_draw, what: str) -> dict:
    """{"sun_elevation", "sun_azimuth"} of a scene_draw, both finite numbers; ValueError naming what otherwise."""
    sun = {name: scene_draw.get(name) if isinstance(scene_draw, dict) else None for name in encode.SUN_FIELDS}
    if not all(_number(value) for value in sun.values()):
        raise ValueError(f"{what}: its scene_draw names no sun elevation and azimuth as numbers ({sun!r})")
    return {name: float(value) for name, value in sun.items()}


def _single_light(draw_key: str, layer: dict) -> dict:
    """{"elevation", "azimuth"} of the fixed sun of the single layer record layer (_layer_record's): its variety's
    "draw" (single_light.variety()'s), both finite numbers; ValueError naming the draw for a record that is not
    single_light.write_layer's or names no fixed sun."""
    content = layer["content"]
    variety = content.get("variety")
    if content.get("format") != single_light.LAYER_FORMAT or not isinstance(variety, dict):
        raise ValueError(f"draw {draw_key}: {layer['path']} is not the record of single_light.write_layer "
                         f"({single_light.LAYER_FORMAT})")
    sun = variety.get("draw")
    light = {name: sun.get(name) if isinstance(sun, dict) else None for name in LIGHT_FIELDS}
    if not all(_number(value) for value in light.values()):
        raise ValueError(f"draw {draw_key}: {layer['path']} names no fixed sun elevation and azimuth ({light!r})")
    return {name: float(value) for name, value in light.items()}


def _rolled_sky(light: str, draw_key: str, layer: dict) -> dict:
    """The rolled sky of the light set light (varied or single, ROLLED_SKIES) of the draw draw_key from its layer
    record layer (_layer_record's) and the texture beside it (sky_of)."""
    _, form, texture_name, writer = ROLLED_SKIES[light]
    content = layer["content"]
    variety, texture = content.get("variety"), content.get("texture")
    if content.get("format") != form or not isinstance(variety, dict) or not isinstance(texture, dict):
        raise ValueError(f"draw {draw_key}: {layer['path']} is not the record of {writer} ({form})")
    path = os.path.join(os.path.dirname(layer["path"]), texture_name)
    if not _same_file(texture.get("path"), path):
        raise ValueError(f"draw {draw_key}: {layer['path']} names the texture {texture.get('path')!r}, not the "
                         f"{texture_name} beside it")
    try:
        data = paths.read_bytes(path)
    except FileNotFoundError:
        raise ValueError(f"draw {draw_key}: no {texture_name} at {paths.posix(path)}") from None
    digest = paths.sha256(data)
    if digest != texture.get("sha256"):
        raise ValueError(f"draw {draw_key}: {paths.posix(path)} has the sha256 {digest}, not the "
                         f"{texture.get('sha256')!r} that {layer['path']} records")
    image = sky_var.decode_hdr(data, path)
    if image.shape[:2] != (texture.get("height"), texture.get("width")):
        raise ValueError(f"draw {draw_key}: {paths.posix(path)} is {image.shape[1]} x {image.shape[0]}, not the "
                         f"{texture.get('width')!r} x {texture.get('height')!r} that its record names")
    scale = _positive(variety.get("radiance_scale"), f"draw {draw_key}: the sky's radiance_scale")
    horizon = variety.get("horizon_rgb")
    if not (isinstance(horizon, list) and len(horizon) == 3 and all(_number(v) and v >= 0 for v in horizon)):
        raise ValueError(f"draw {draw_key}: the sky's horizon_rgb {horizon!r} is not three finite values of at "
                         "least 0")
    horizon = [float(v) for v in horizon]
    record = {"kind": light, "layer_record": {"path": layer["path"], "sha256": layer["sha256"]},
              "texture": {"path": paths.posix(path), "sha256": digest, "width": int(image.shape[1]),
                          "height": int(image.shape[0]), "roll": variety.get("roll")},
              "radiance_scale": scale, "horizon_rgb": horizon,
              "fog": {"density": look.FOG_DENSITY, "colour": horizon}, "variety": variety}
    sky = {"kind": light, "image": image, "radiance_scale": scale, "horizon_rgb": horizon, "record": record}
    if light == "single":
        sky["light"] = record["light"] = _single_light(draw_key, layer)
    return sky


def sky_of(set_name: str, draw_key: str, scene_draw: dict) -> dict:
    """The sky of set_name for the draw draw_key whose scene_draw names its sun (module docstring), a no-site set
    taking its light set's, with "record", the meta.json form: varied and single {"kind", "image" (the rolled
    texture, float32 RGB), "radiance_scale", "horizon_rgb"} from the layer record and the texture beside it, the
    single sky also with "light" (its fixed sun); even {"kind": "even", "value": EVEN_SKY}; plain {"kind":
    "browser", "sun_elevation", "sun_azimuth"}. ValueError naming the draw for a record that is not its writer's
    (ROLLED_SKIES), a texture that is not the one beside it with the recorded sha256 and size, a radiance_scale that is
    not finite and above 0, a horizon colour that is not three finite values of at least 0, a single record without
    its fixed sun, and a scene_draw without its sun."""
    light = light_of(set_name)
    if light == "even":
        return {"kind": "even", "value": even_light.EVEN_SKY,
                "record": {"kind": "even", "value": even_light.EVEN_SKY, "fog": None,
                           "source": "even_light.EVEN_SKY, the white dome's value that a white plate reads"}}
    if light == "plain":
        sun = _sun(scene_draw, f"draw {draw_key}")
        return {"kind": "browser", **sun,
                "record": {"kind": "browser", "sun": sun, "look": "encode.post_rgb: look.sky_radiance of the draw's "
                                                                  "sun, look.fog_colour by look.fog_factor"}}
    return _rolled_sky(light, draw_key, _layer_record(ROLLED_SKIES[light][0], draw_key))


def _check_finite(hdr, sky) -> None:
    """ValueError unless the red, green and blue of hdr are finite on every pixel where sky is False."""
    bad = int(np.count_nonzero(~np.isfinite(np.asarray(hdr)[~sky, :3]).all(axis=1)))
    if bad:
        raise ValueError(f"the HDR holds values that are not finite on {bad} pixels that are not sky (a float16 "
                         "overflow shows as an infinity)")


def lit(hdr, sem, depth_m, pose: dict, sky: dict) -> np.ndarray:
    """The linear BT.709 image, float64 (H, W, 3), of a colour capture of an HLG set (module docstring) from its HDR
    hdr ((H, W, 4) or (H, W, 3); the alpha is not used), its own class codes sem ((H, W), labels.SKY on sky pixels),
    the depths depth_m ((H, W) metres, 0 where nothing is hit) for the fog, the camera's pose and the set's sky
    (sky_of). ValueError for shapes that do not fit, a sky that is not the varied, the single or the even set's and an
    HDR value that is not finite on a pixel that is not sky."""
    hdr, sem, depth = np.asarray(hdr), np.asarray(sem), np.asarray(depth_m, np.float64)
    if not (hdr.ndim == 3 and hdr.shape[2] in (3, 4) and sem.ndim == 2 and hdr.shape[:2] == sem.shape == depth.shape):
        raise ValueError(f"lit needs an hdr of shape (H, W, 4) or (H, W, 3) and sem and depth of shape (H, W); their "
                         f"shapes are {hdr.shape}, {sem.shape} and {depth.shape}")
    kind = sky.get("kind") if isinstance(sky, dict) else None
    if kind not in ("varied", "single", "even"):
        raise ValueError(f"lit takes the varied, the single or the even set's sky, not the sky {kind!r}")
    mask = sem == classes.SKY
    _check_finite(hdr, mask)
    out = np.empty(sem.shape + (3,))
    colour = hdr[~mask, :3].astype(np.float64)
    if kind == "even":
        out[~mask] = colour
        out[mask] = even_light.EVEN_SKY
        return out
    scale = _positive(sky.get("radiance_scale"), "the sky's radiance_scale")
    horizon = np.asarray(sky.get("horizon_rgb"), np.float64)
    if horizon.shape != (3,) or not np.all(np.isfinite(horizon)):
        raise ValueError(f"the sky's horizon colour {sky.get('horizon_rgb')!r} is not three finite values")
    share = np.asarray(look.fog_factor(depth[~mask]), np.float64)[:, None]
    out[~mask] = colour * (1.0 - share) + horizon * share
    rows, cols = np.nonzero(mask)
    if rows.size:
        out[mask] = sky_var.sample_sky(sky.get("image"), encode.pixel_directions(pose, rows, cols)) * scale
    return out


# ------------------------------------------------------------------------------------------------ colour

def read_colour(raw_dir: str, set_name: str) -> dict:
    """The colour capture of one frame of set_name in raw_dir, m5_folder("raw", plan, set, key), each file read once:
    {"key", "set", "folder", "meta" (meta.json), "hdr" (float16 (H, W, 4)), "sem" (its own class codes), "inst_ids"
    (its own instance ids), "maps" (its labels.json), "depth_m" (its own depths, 0 where nothing is hit), "files" (the
    sha256 of each file)}. ValueError for a missing file, a meta.json that is not a JSON object, names another set or
    no plan sha256, or names another key or another hdr.npy sha256 than its folder holds, maps that are not
    idToLabels, what encode_semantic refuses, and arrays that are missing or of other shapes or types."""
    set_name = _set_name(set_name)
    folder = paths.check_allowed(raw_dir)
    key = os.path.basename(folder)
    data = _files(folder, COLOUR_FILES, f"the {set_name} colour pass")
    meta_path = os.path.join(folder, "meta.json")
    meta = _record(data["meta.json"], meta_path)
    shown = paths.posix(meta_path)
    if meta.get("set") != set_name:
        raise ValueError(f"{shown} names the set {meta.get('set')!r}, not its folder's {set_name!r}")
    if not (isinstance(meta.get("plan_sha256"), str) and SHA256.fullmatch(meta["plan_sha256"])):
        raise ValueError(f"{shown} names no plan sha256 (plan_sha256)")
    if "key" in meta and meta["key"] != key:
        raise ValueError(f"{shown} names the key {meta['key']!r}; the folder holds {key}")
    digest = paths.sha256(data["hdr.npy"])
    if "hdr_sha256" in meta and meta["hdr_sha256"] != digest:
        raise ValueError(f"{shown} names the hdr.npy sha256 {meta['hdr_sha256']!r}, not that of the hdr.npy beside "
                         f"it ({digest})")
    maps = _id_maps(data["labels.json"], os.path.join(folder, "labels.json"))
    raw = paths.decode_npz(data["raw.npz"], os.path.join(folder, "raw.npz"))
    if any(name not in raw for name in ("sem", "inst", "depth")):
        raise ValueError(f"{paths.posix(folder)}/raw.npz holds no sem and inst ids and depth")
    sem = encode.encode_semantic(raw["sem"], maps["semantic"])
    hdr = paths.decode_npy(data["hdr.npy"], os.path.join(folder, "hdr.npy"))
    depth, inst = np.asarray(raw["depth"]), np.asarray(raw["inst"])
    if not (hdr.dtype == np.float16 and hdr.ndim == 3 and hdr.shape[2] == 4 and hdr.shape[:2] == sem.shape
            and sem.ndim == 2 and depth.shape == inst.shape == sem.shape):
        raise ValueError(f"{paths.posix(folder)}: hdr.npy is {hdr.dtype} of shape {hdr.shape} and raw.npz's sem, inst "
                         f"and depth have the shapes {sem.shape}, {inst.shape} and {depth.shape}, not float16 (H, W, "
                         "4) and (H, W)")
    return {"key": key, "set": set_name, "folder": paths.posix(folder), "meta": meta, "hdr": hdr, "sem": sem,
            "inst_ids": inst, "maps": maps, "depth_m": _hit_depth(depth),
            "files": {name: paths.sha256(data[name]) for name in COLOUR_FILES}}


def _pose(meta: dict, given) -> dict:
    """The pose of a colour capture: given, which the pose that meta.json records (when it records one) must equal in
    x, y, z, yaw_deg, pitch_deg and roll_deg, or else meta.json's own; ValueError for a pose without those numbers,
    for a recorded pose that differs and for no pose at all."""
    recorded = meta.get("pose")
    if given is None:
        if recorded is None:
            raise ValueError("meta.json records no pose; give the plan frame's pose")
        given = recorded
    elif recorded is not None and not (isinstance(recorded, dict) and isinstance(given, dict) and all(
            recorded.get(name) == given.get(name) for name in encode.POSE_FIELDS)):
        raise ValueError(f"meta.json records the pose {recorded!r}, not the plan frame's {given!r}")
    if not (isinstance(given, dict) and all(_number(given.get(name)) for name in encode.POSE_FIELDS)):
        raise ValueError(f"the pose {given!r} lacks the numbers {paths.joined(list(encode.POSE_FIELDS))}")
    return given


def colour(raw_dir: str, set_name: str, sky: dict, scale, *, pose=None, depth_m=None) -> dict:
    """The colour of the colour capture in raw_dir (read_colour) for set_name with the set's sky (sky_of) at scale:
    {"bgr": uint8 (H, W, 3), "record", "files"}. An HLG set gives hlg_chain.chain of lit at scale, files
    {"planes.npz": its planes y, cb and cr}, and bgr the chain's decode of its own JPEG, which is not kept (the frame's
    rgb.jpg is hlg_cut's); the plain set gives encode.post_rgb at the exposure scale with the sky's sun, files
    {"rgb.png"}, and bgr that image as cv2 reads the file. pose (default: the pose that meta.json records) is the
    camera's and depth_m (default: the capture's own depths) the depths of the fog. ValueError for what read_colour,
    lit, post_rgb or the chain refuse, a sky of another light set, a scale that is not finite and above 0, depths of
    another shape and a pose that differs from the recorded one."""
    raw = read_colour(raw_dir, set_name)
    want = SKY_KINDS[light_of(set_name)]
    kind = sky.get("kind") if isinstance(sky, dict) else None
    if kind != want:
        raise ValueError(f"the {set_name} set takes the {want} sky, not the sky {kind!r}")
    pose = _pose(raw["meta"], pose)
    depth = raw["depth_m"] if depth_m is None else np.asarray(depth_m)
    if depth.shape != raw["sem"].shape:
        raise ValueError(f"the fog's depths have the shape {depth.shape}, the capture {raw['sem'].shape}")
    s = _positive(scale, f"the {set_name} set's exposure scale")
    meta = raw["meta"]
    record = {"set": set_name, "key": raw["key"], "sky_pixels": int(np.count_nonzero(raw["sem"] == classes.SKY)),
              "fog_depth": ("the capture's own depth" if depth_m is None else
                            "the depth given (encode_plan gives the flat pass's)"),
              "raw": {"folder": raw["folder"], "files": raw["files"], "plan_sha256": meta["plan_sha256"],
                      "layers": meta.get("layers"), "code": meta.get("code")}}
    if set_name == "plain":
        rgb = encode.post_rgb(raw["hdr"], raw["sem"], depth, pose, sky["sun_elevation"], sky["sun_azimuth"], s)
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        record.update({"exposure": s, "look": "encode.post_rgb (look.sky_radiance, look.fog_colour by "
                                              "look.fog_factor, look.tone_map), written in BGR"})
        return {"bgr": bgr, "record": record, "files": {"rgb.png": encode.png_bytes(bgr)}}
    out = hlg_chain.chain(lit(raw["hdr"], raw["sem"], depth, pose, sky), s)
    record.update({"scale": s, "chain": out["record"],
                   "fog": sky["record"]["fog"] if isinstance(sky.get("record"), dict) else None, "rgb_jpg": RGB_JPG})
    return {"bgr": out["bgr"], "record": record, "files": {"planes.npz": paths.npz_bytes(**out["planes"])}}


# ------------------------------------------------------------------------------------------------ exposure

def tour_times(frames: list) -> dict:
    """{key: {"stem", "index", "t", "camera_hz"}} of the tour samples among a plan's frames: each tour's trajectory
    is read once (traj_read.read), t is traj_read.camera_samples' time of the sample and camera_hz the trajectory's
    sampling rate. ValueError for a key that is not <tour>-<index>, a sample the tour lacks, a camera_hz that is not
    finite and above 0, and a sample whose pose is not the plan frame's."""
    by_stem: dict[str, list] = {}
    for frame in frames:
        if frame.get("source") == "tour":
            stem, sep, digits = frame["key"].rpartition("-")
            if not (sep and stem and digits.isdigit()):
                raise ValueError(f"{frame['key']} is not a tour sample key <tour>-<index>")
            by_stem.setdefault(stem, []).append((int(digits), frame))
    out = {}
    for stem, items in by_stem.items():
        content = traj_read.read(stem)
        sampling = content["meta"].get("sampling")
        hz = _positive(sampling.get("camera_hz") if isinstance(sampling, dict) else None,
                       f"tour {stem}: the trajectory's camera_hz")
        samples = traj_read.camera_samples(content)
        for index, frame in items:
            if index >= len(samples):
                raise ValueError(f"{frame['key']}: tour {stem} has {len(samples)} camera samples")
            sample = samples[index]
            if {k: sample["pose"].get(k) for k in traj_read.POSE_KEYS} != {
                    k: frame["pose"].get(k) for k in traj_read.POSE_KEYS}:
                raise ValueError(f"{frame['key']}: the camera sample of tour {stem} is not at the plan's pose; the "
                                 "tour was built again after the plan")
            out[frame["key"]] = {"stem": stem, "index": index, "t": float(sample["t"]), "camera_hz": hz}
    return out


def _tour_scales(metered: dict, tours: dict) -> dict:
    """{key: {"metered", "scale", "tour"}} of one set's frames from their readings metered: a still keeps its reading;
    the samples of each tour, in time order, get s25_camera.meter_tour of their readings."""
    out = {key: {"metered": m, "scale": m, "tour": None} for key, m in metered.items() if key not in tours}
    by_stem: dict[str, list] = {}
    for key in metered:
        if key in tours:
            by_stem.setdefault(tours[key]["stem"], []).append(key)
    for stem, keys in by_stem.items():
        keys.sort(key=lambda k: tours[k]["t"])
        try:
            smoothed = s25_camera.meter_tour([metered[k] for k in keys], [tours[k]["t"] for k in keys],
                                             tours[keys[0]]["camera_hz"])
        except ValueError as e:
            raise ValueError(f"tour {stem}: {e}") from e
        for key, scale in zip(keys, smoothed):
            out[key] = {"metered": metered[key], "scale": scale, "tour": {**tours[key], "samples": keys}}
    return out


def _elevation(set_name: str, meta: dict, ctx: dict) -> float:
    """The meter's elevation for a capture of set_name with the raw record meta (REFERENCES): the draw's sun in the
    varied set, the raw record's light in the single set (which _check_raw finds equal to the single layer record's
    fixed sun), the single light's elevation in the even set."""
    light = light_of(set_name)
    if light == "single":
        return float(meta["light"]["elevation"])
    return ctx["elevations"][light]


def _scale(set_name: str, frame: dict, scales: dict) -> float:
    """The scale that colour takes for a frame of set_name: the plan frame's exposure in the plain set, else the S25
    exposure of the frame in the set's light set (scales, {set: _tour_scales'}), which a no-site set takes from its
    with-site frame."""
    if set_name == "plain":
        return float(frame["exposure"])
    return scales[light_of(set_name)][frame["key"]]["scale"]


def _exposure(set_name: str, frame: dict, scales: dict, readings: dict) -> dict:
    """The exposure record of a frame in set_name (module docstring); its "scale" is what colour takes (_scale)."""
    if set_name == "plain":
        return {"rule": "the plan frame's exposure, given to encode.post_rgb", "scale": _scale(set_name, frame, scales),
                "metered": None}
    key, light = frame["key"], light_of(set_name)
    own, base, el = scales[set_name][key], scales[light][key], readings[set_name][key]["elevation_deg"]
    rule = ("s25_camera.meter_still on the linear image's pixels that are not sky" if own["tour"] is None else
            "s25_camera.meter_still of each sample, then s25_camera.meter_tour over the tour's samples in time order")
    record = {"rule": rule, "scale": base["scale"], "metered": own["metered"], "elevation_deg": el,
              "reference": REFERENCES[light], "split": s25_camera.split(base["scale"], el), "tour": own["tour"],
              "profile": dict(s25_camera.PROFILE), "assumptions": sorted(s25_camera.ASSUMPTIONS)}
    if set_name != light:
        record.update(rule=f"the with-site frame's exposure, the {light} set's scale (design 5.12 (2)); the frame's "
                           f"own reading, recorded as metered and own_scale: {rule}",
                      own_scale=own["scale"], with_site={"set": light, "metered": base["metered"],
                                                         "scale": base["scale"]})
    return record


# ------------------------------------------------------------------------------------------------ the run

def _draw_groups(plan: dict) -> list:
    """[(draw index, [frame positions in the plan's order])] in the order of the plan's draws."""
    groups: dict[int, list] = {}
    for position, frame in enumerate(plan["frames"]):
        groups.setdefault(frame["draw"], []).append(position)
    return sorted(groups.items())


def _read_sets(sets: tuple) -> tuple:
    """sets and, after them, the light set of each no-site set among them that sets lacks: the sets whose raw
    captures a run reads, since a no-site frame takes its with-site frame's reading."""
    out = list(sets)
    for set_name in sets:
        light = light_of(set_name)
        if light != set_name and light not in out:
            out.append(light)
    return tuple(out)


def _draw_context(plan: dict, index: int, sets: tuple) -> dict:
    """What the frames of the plan's draw index need for the sets read (_read_sets'): {"key", "sun", "build",
    "values" ({group: path_value} of the groups of label passes that the sets need), "records" ({name: {"path",
    "sha256"}} of the layer records and textures read), "skies" ({light set: sky_of}), "lights" ({light set: the
    light that its raw records name}), "elevations" ({light set: the meter's elevation}), "site_values" (the sorted
    site instance values when a no-site set is read) and "nosite_path" (the no-site layer record's path)}. ValueError
    naming the draw for what load_built, path_value, merge_values, sky_of or a layer record refuse."""
    plan_draw = plan["draws"][index]
    key, scene_draw = plan_draw["key"], plan_draw["scene_draw"]
    sun = _sun(scene_draw, f"draw {key}")
    built = m5_stages.load_built(plan["dataset"], plan_draw)
    base = m5_stages.path_value(built)
    groups, lights = {_group(name) for name in sets}, {light_of(name) for name in sets}
    values, records, skies = {}, {}, {}
    ctx = {"key": key, "sun": sun, "values": values, "records": records, "skies": skies,
           "lights": {"varied": {"elevation": sun["sun_elevation"], "azimuth": sun["sun_azimuth"]}, "even": None},
           "elevations": {"varied": sun["sun_elevation"]}, "site_values": [],
           "nosite_path": _layer_path("nosite", key)}
    for group, name in (("shared", "people"), ("plain", "plain")):
        if group in groups:
            layer = _layer_record(name, key)
            values[group] = merge_values(base, layer["content"].get("path_value"), key, layer["path"])
            records[name] = {"path": layer["path"], "sha256": layer["sha256"]}
    if "nosite" in groups:
        values["nosite"] = dict(base)
        layer = _layer_record("nosite", key)
        if layer["content"].get("format") != nosite.FORMAT:
            raise ValueError(f"draw {key}: {layer['path']} is not the record of nosite.write_layer ({nosite.FORMAT})")
        records["nosite"] = {"path": layer["path"], "sha256": layer["sha256"]}
        site = built.get("site")
        site = site.get("content") if isinstance(site, dict) else None
        site = site.get("path_value") if isinstance(site, dict) else None
        if not (isinstance(site, dict) and all(type(v) is int and 0 <= v <= MAX_VALUE for v in site.values())):
            raise ValueError(f"draw {key}: its site.json holds no path_value of int values from 0 to {MAX_VALUE}, "
                             "the site instance values of rules (a) and (b)")
        ctx["site_values"] = sorted(set(site.values()))
    if "varied" in lights:
        skies["varied"] = _rolled_sky("varied", key, _layer_record("sky", key))
        records["sky"] = dict(skies["varied"]["record"]["layer_record"])
        records["sky_texture"] = {name: skies["varied"]["record"]["texture"][name] for name in ("path", "sha256")}
    if lights & {"single", "even"}:
        layer = _layer_record("single", key)
        light = _single_light(key, layer)
        records["single"] = {"path": layer["path"], "sha256": layer["sha256"]}
        ctx["lights"]["single"] = light
        ctx["elevations"]["single"] = ctx["elevations"]["even"] = light["elevation"]
        if "single" in lights:
            skies["single"] = _rolled_sky("single", key, layer)
            records["single_texture"] = {name: skies["single"]["record"]["texture"][name] for name in ("path",
                                                                                                         "sha256")}
    for light in ("even", "plain"):
        if light in lights:
            skies[light] = sky_of(light, key, scene_draw)
    ctx["build"] = {"folder": built.get("folder"),
                    "sha256": {name: built[name]["sha256"] for name in ("build", "base", "site", "inset", "flat")}}
    return ctx


def _check_variant(layers, variant: str, ctx: dict, shown: str) -> None:
    """ValueError unless the layers that a raw record names fit its variant (module docstring): a no-site record
    names the draw's no-site layer record with the sha256 that it has now, the proof of its variant, and a record with
    site content does not name it."""
    path = ctx["nosite_path"]
    named = [entry for entry in (layers if isinstance(layers, list) else ())
             if isinstance(entry, dict) and _same_file(entry.get("record"), path)]
    if variant == VARIANTS[0]:
        if named:
            raise ValueError(f"{shown} names the no-site layer record {path}, but its set has site content")
        return
    if not named:
        raise ValueError(f"{shown} does not name the no-site layer record {path} among its layers: no proof of its "
                         "variant")
    sha = ctx["records"]["nosite"]["sha256"]
    for entry in named:
        if entry.get("record_sha256") != sha:
            raise ValueError(f"{shown}: the frame was rendered with {path} of the sha256 "
                             f"{entry.get('record_sha256')!r}, not the {sha} that it has now")


def _frame_labels(plan_name: str, sha: str, ctx: dict, key: str, group: str, cache: dict) -> dict:
    """labels of key from the passes of group (GROUP_PASSES), once per frame and group (cache); ValueError for a
    pass.json that names another plan sha256 or layers that do not fit the group's variant (_check_variant)."""
    if group not in cache:
        flat, tie = (m5_paths.m5_folder("raw", plan_name, name, key) for name in GROUP_PASSES[group])
        out = labels(flat, tie, ctx["values"][group])
        for entry in out["passes"].values():
            recorded = entry["record"].get("plan_sha256")
            if recorded is not None and recorded != sha:
                raise ValueError(f"{entry['folder']}/pass.json names the plan sha256 {recorded!r}, not the plan's "
                                 f"{sha}")
            _check_variant(entry["record"].get("layers"), VARIANTS[1] if group == "nosite" else VARIANTS[0], ctx,
                           f"{entry['folder']}/pass.json")
        cache[group] = out
    return cache[group]


def _frame_rules(plan_name: str, sha: str, ctx: dict, key: str, cache: dict) -> dict:
    """site_rules of the frame key, its no-site passes against its passes with site content, once per frame
    (cache)."""
    if "rules" not in cache:
        cache["rules"] = site_rules(_frame_labels(plan_name, sha, ctx, key, "nosite", cache),
                                    _frame_labels(plan_name, sha, ctx, key, "shared", cache), ctx["site_values"])
    return cache["rules"]


def _check_raw(raw: dict, sha: str, frame: dict, ctx: dict) -> None:
    """ValueError unless the colour raw record names the plan's sha256, in the single set its light, and, where it
    records them, the frame's draw, pose and exposure, the draw's sun, the light that lights its set (ctx's lights),
    layers that fit its variant (_check_variant), and for each layer record that this step reads (its path among the
    "record" entries of the record's layers) that record's sha256 as record_sha256, so that the frame is encoded with
    the records it was rendered with."""
    meta, shown = raw["meta"], f"{raw['folder']}/meta.json"
    if meta["plan_sha256"] != sha:
        raise ValueError(f"{shown} names the plan sha256 {meta['plan_sha256']}, not the plan's {sha}")
    if "draw" in meta and meta["draw"] != ctx["key"]:
        raise ValueError(f"{shown} names the draw {meta['draw']!r}, not the plan's {ctx['key']}")
    if "exposure" in meta and meta["exposure"] != frame["exposure"]:
        raise ValueError(f"{shown} names the exposure {meta['exposure']!r}, not the plan's {frame['exposure']!r}")
    if "sun" in meta and meta["sun"] != ctx["sun"]:
        raise ValueError(f"{shown} names the sun {meta['sun']!r}, not the draw's {ctx['sun']!r}")
    _pose(meta, frame["pose"])
    light = light_of(raw["set"])
    if light in ctx["lights"]:
        want = ctx["lights"][light]
        if light == "single" and not isinstance(meta.get("light"), dict):
            raise ValueError(f"{shown} names no light; the single set is metered with the fixed light that its raw "
                             "record names")
        if "light" in meta and meta["light"] != want:
            raise ValueError(f"{shown} names the light {meta['light']!r}, not the {want!r} that lights the {light} "
                             "set")
    layers = meta.get("layers")
    _check_variant(layers, variant_of(raw["set"]), ctx, shown)
    for entry in layers if isinstance(layers, list) else ():
        if not (isinstance(entry, dict) and isinstance(entry.get("record"), str)):
            continue
        for name in SET_LAYERS[raw["set"]]:
            read = ctx["records"].get(name)
            if read is not None and _same_file(entry["record"], read["path"]) and entry.get(
                    "record_sha256") != read["sha256"]:
                raise ValueError(f"{shown}: the frame was rendered with {entry['record']} of the sha256 "
                                 f"{entry.get('record_sha256')!r}, not the {read['sha256']} that it has now")


def _check_frame(plan_name: str, sha: str, ctx: dict, frame: dict, sets: tuple, readings: dict) -> None:
    """The check pass of one frame in every set read: its labels, in a no-site set rules (a) and (b), its colour
    capture and record, its linear image (the plain set: the finite check) and, in an HLG set, its S25 reading into
    readings ({set: {key: {"metered", "elevation_deg"}}}); ValueError naming the set and the key."""
    key, cache = frame["key"], {}
    for set_name in sets:
        try:
            group = _group(set_name)
            lab = _frame_labels(plan_name, sha, ctx, key, group, cache)
            if group == "nosite":
                _frame_rules(plan_name, sha, ctx, key, cache)
            raw = read_colour(m5_paths.m5_folder("raw", plan_name, set_name, key), set_name)
            _check_raw(raw, sha, frame, ctx)
            if raw["sem"].shape != lab["sem"].shape:
                raise ValueError(f"the colour capture is {raw['sem'].shape}, the labels {lab['sem'].shape}")
            sky = raw["sem"] == classes.SKY
            if set_name == "plain":
                _check_finite(raw["hdr"], sky)
                _positive(frame["exposure"], "the plan frame's exposure")
                continue
            if raw["sem"].shape[0] % 2 or raw["sem"].shape[1] % 2:
                raise ValueError(f"the HLG chain's 4:2:0 planes need an even height and width, not {raw['sem'].shape}")
            if group == "nosite":
                own = encode.encode_instance(raw["inst_ids"], raw["maps"]["instance"], ctx["values"]["nosite"])
                _rule_a(raw["sem"], own, ctx["site_values"], "its colour capture")
            light = lit(raw["hdr"], raw["sem"], lab["depth_m"], frame["pose"], ctx["skies"][light_of(set_name)])
            el = _elevation(set_name, raw["meta"], ctx)
            readings[set_name][key] = {"metered": _positive(s25_camera.meter_still(light, sky, el),
                                                            "the S25 meter's scale"), "elevation_deg": el}
        except ValueError as e:
            raise ValueError(f"{set_name} {key}: {e}") from e


def _write_frame(plan_name: str, sha: str, ctx: dict, frame: dict, sets: tuple, scales: dict, readings: dict,
                 code: dict, relabelled: dict) -> None:
    """The write pass of one frame: each set's files built in memory, then written into its new encoded folder in
    ENCODED_FILES' order, meta.json last; relabelled sums the tie rule's relabelled pixels per group of passes."""
    key, cache, label_files = frame["key"], {}, {}
    for set_name in sets:
        began = time.time()
        group = _group(set_name)
        try:
            lab = _frame_labels(plan_name, sha, ctx, key, group, cache)
            rules = _frame_rules(plan_name, sha, ctx, key, cache) if group == "nosite" else None
            exposure = _exposure(set_name, frame, scales, readings)
            made = colour(m5_paths.m5_folder("raw", plan_name, set_name, key), set_name,
                          ctx["skies"][light_of(set_name)], exposure["scale"], pose=frame["pose"],
                          depth_m=lab["depth_m"])
            if made["record"]["raw"]["plan_sha256"] != sha:
                raise ValueError(f"the raw record names the plan sha256 {made['record']['raw']['plan_sha256']}, not "
                                 f"the plan's {sha}")
        except ValueError as e:
            raise ValueError(f"{set_name} {key}: {e}") from e
        if group not in label_files:
            label_files[group] = {"sem.png": encode.png_bytes(lab["sem"]), "inst.png": encode.png_bytes(lab["inst"]),
                                  "depth.png": encode.png_bytes(lab["depth_mm"])}
            relabelled[group] = relabelled.get(group, 0) + int(np.count_nonzero(lab["relabelled"]))
        files = {**made["files"], **label_files[group]}
        flat_pass, tie_pass = GROUP_PASSES[group]
        meta = {"format": FORMAT, "plan": plan_name, "plan_sha256": sha, "key": key, "set": set_name,
                "variant": variant_of(set_name), "draw": ctx["key"], "source": frame["source"], "kind": frame["kind"],
                "camera_storey": frame.get("camera_storey"), "pose": frame["pose"], "exposure": exposure,
                "sky": ctx["skies"][light_of(set_name)]["record"], "colour": made["record"],
                "labels": {"passes": {name: {"folder": entry["folder"], "files": entry["files"]}
                                      for name, entry in lab["passes"].items()},
                           "rule": f"tie_rule.merge_image of the {flat_pass} and the {tie_pass} pass; depth from the "
                                   f"{flat_pass} pass",
                           "tie_tol_m": tie_rule.TIE_TOL_M, "values": VALUES[group],
                           "relabelled_pixels": int(np.count_nonzero(lab["relabelled"])),
                           "class_pixels": _class_pixels(lab["sem"])},
                **({"rules": rules} if rules is not None else {}),
                "layers": {"raw": made["record"]["raw"]["layers"],
                           "records": {name: ctx["records"][name] for name in SET_LAYERS[set_name]}},
                "build": ctx["build"],
                "files": {name: paths.sha256(files[name]) for name in ENCODED_FILES[set_name] if name != "meta.json"},
                "code": code, "versions": versions(), "seconds": round(time.time() - began, 3)}
        files["meta.json"] = m5_paths.record_bytes(meta)
        out = m5_paths.m5_folder("encoded", plan_name, set_name, key)
        paths.make_folder(out)
        for name in ENCODED_FILES[set_name]:
            paths.write_new(os.path.join(out, name), files[name])


def encode_plan(plan_name: str, sets=None, skip_draws=()) -> dict:
    """Encode every frame of the plan plan_name in each colour set of sets (None: COLOUR_SETS) into
    m5_folder("encoded", plan, set, key) (module docstring) and return the run record: {"format", "plan",
    "plan_sha256", "sets", "read_sets" (the sets whose raw captures were read: sets and the light sets whose
    readings their no-site sets take), "frames", "draws", "keys", "folders" ({set: its encoded folder}), "exposure"
    ({set: {key: scale}}), "relabelled_pixels" ({group: pixels} of the groups of label passes encoded), "code",
    "versions", "seconds" ({"check", "write", "total"})}. FileExistsError with the rename instruction for an existing
    output folder and ValueError naming the set and the key for a refusal of the check pass, both before anything is
    written. skip_draws: draws whose frames are left out (m5_paths.without_draws; the run record's "skipped_draws"
    and "skipped_frames"), the user's decision of 17 Dec 2026."""
    began = time.time()
    sets = check_sets(COLOUR_SETS if sets is None else sets)
    plan, sha = m5_stages.read_plan(plan_name)
    plan, skipped = m5_paths.without_draws(plan, skip_draws)
    frames = plan["frames"]
    for set_name in sets:
        root = paths.posix(m5_paths.m5_folder("encoded", plan_name, set_name))
        for frame in frames:
            out = m5_paths.m5_folder("encoded", plan_name, set_name, frame["key"])
            if os.path.lexists(out):
                raise FileExistsError(f"{paths.posix(out)} exists; outputs are never overwritten: "
                                      f"{paths.rename_text(root)}")
    code = paths.code_hashes(*CODE_FILES)
    groups = _draw_groups(plan)
    read = _read_sets(sets)
    metered = [name for name in read if name != "plain"]
    tours = tour_times(frames) if metered else {}
    readings: dict[str, dict] = {name: {} for name in metered}
    for index, positions in groups:
        ctx = _draw_context(plan, index, read)
        for position in positions:
            _check_frame(plan_name, sha, ctx, frames[position], read, readings)
    scales = {}
    for name in metered:
        try:
            scales[name] = _tour_scales({key: entry["metered"] for key, entry in readings[name].items()}, tours)
        except ValueError as e:
            raise ValueError(f"{name}: {e}") from e
    checked = time.time()
    relabelled: dict[str, int] = {}
    for index, positions in groups:
        ctx = _draw_context(plan, index, read)
        for position in positions:
            _write_frame(plan_name, sha, ctx, frames[position], sets, scales, readings, code, relabelled)
    done = time.time()
    exposures = {set_name: {frame["key"]: _scale(set_name, frame, scales) for frame in frames} for set_name in sets}
    return {"format": RUN_FORMAT, "plan": plan_name, "plan_sha256": sha, "sets": list(sets), "read_sets": list(read),
            "frames": len(frames), "draws": len(groups), "keys": [frame["key"] for frame in frames],
            "skipped_draws": list(skip_draws), "skipped_frames": skipped,
            "folders": {set_name: paths.posix(m5_paths.m5_folder("encoded", plan_name, set_name)) for set_name in sets},
            "exposure": exposures, "relabelled_pixels": relabelled, "code": code, "versions": versions(),
            "seconds": {"check": round(checked - began, 3), "write": round(done - checked, 3),
                        "total": round(done - began, 3)}}


# ------------------------------------------------------------------------------------------------ the command line

def _name(text: str) -> str:
    """--plan: a name that m5_paths.check_name accepts (argparse.ArgumentTypeError otherwise)."""
    try:
        return m5_paths.check_name(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _record_path(folder: str, stem: str) -> str:
    """folder/<stem>.json, or folder/<stem>-<n>.json with the first n from 1 whose file does not exist yet."""
    path, n = os.path.join(folder, stem + ".json"), 0
    while os.path.lexists(path):
        n += 1
        path = os.path.join(folder, f"{stem}-{n}.json")
    return path


def main(argv: list[str] | None = None) -> int:
    """Encode --plan's frames in --sets (default COLOUR_SETS) with encode_plan, write the run record into
    m5_folder("records", "encode"), append a LOG.md line and print the count; SystemExit naming a refusal."""
    parser = argparse.ArgumentParser(description="Encode the raw M5 captures of a plan (D:/isaac/out/m5/raw/<plan>) as "
                                                 "D:/isaac/out/m5/encoded/<plan>/<set>/<key>/ (post_m5.py, Tasks 11 and "
                                                 "26); the HLG sets' rgb.jpg is cut afterwards by "
                                                 "scripts/samedata/hlg_cut.py.")
    parser.add_argument("--plan", required=True, type=_name, help="a plan of work/out/samedata/plans")
    parser.add_argument("--sets", nargs="+", choices=ALL_SETS, default=None,
                        help="the colour sets to encode (default: the six colour sets; plain is a record)")
    parser.add_argument("--skip-draws", nargs="+", type=_name, default=[],
                        help="draws whose frames are left out (the run record names them and their frames)")
    args = parser.parse_args(argv)
    try:
        run = encode_plan(args.plan, args.sets, args.skip_draws)
    except (ValueError, FileExistsError) as e:
        raise SystemExit(f"STOP: {e}") from None
    folder = paths.make_folder(m5_paths.m5_folder("records", "encode"))
    path = _record_path(folder, f"{args.plan}_{time.strftime('%Y%m%d-%H%M%S')}")
    paths.write_new(path, m5_paths.record_bytes(run))
    encoded = run["frames"] * len(run["sets"])
    paths.log_line(f"The M5 post step (post_m5.py, Tasks 11 and 26) encoded {run['frames']} frames of plan {args.plan} "
                   f"in the sets {paths.joined(run['sets'])} ({encoded} folders) into "
                   f"{paths.posix(m5_paths.m5_folder('encoded', args.plan))}/<set>/<key>/, the HLG sets' rgb.jpg left "
                   f"to scripts/samedata/hlg_cut.py"
                   + (f", the draws {paths.joined(run['skipped_draws'])} left out "
                      f"({len(run['skipped_frames'])} frames)" if run["skipped_draws"] else "")
                   + f"; run record {paths.shown(path)}.")
    print(f"encoded {run['frames']} frames of plan {args.plan} in {paths.joined(run['sets'])} ({encoded} folders) in "
          f"{run['seconds']['total']:.1f} s; run record {paths.posix(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
