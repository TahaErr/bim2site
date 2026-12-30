"""M5 Tasks 11 and 26: encoding of labels and colour (post_m5.py), for the six colour sets of design 5.12.

The tests run on synthetic raw folders in the layout of render_list.py, m5_folder("raw", plan, pass or set, key): the
label passes flat, tie, flat_nosite, tie_nosite, plain_flat and plain_tie hold labels.npz (sem and inst ids uint32,
depth float32 metres, +inf where nothing is hit), labels.json (the semantic and instance idToLabels) and pass.json,
which in the no-site passes names the no-site layer record; the colour sets varied, single and even, their no-site
twins varied_nosite, single_nosite and even_nosite, and plain hold render_frames.frame_files("inset", ...)'s raw.npz,
hdr.npy (HdrColor, float16 (H, W, 4), black on sky pixels), labels.json and meta.json, which names the plan sha256, the
set, the layers, the code hashes and the light that lit the capture. In the passes with site content a worker (class
12, the people layer's value 13) stands in front of a wall; in the no-site passes and captures its pixels show the wall
behind it, BEHIND metres further, and nothing else changes. The plan, the built draw (site.json's path_value among it)
and the trajectory of the tour samples are synthetic too (m5_stages.read_plan, m5_stages.load_built,
m5_stages.path_value and traj_read.read are replaced), and the layer records lie at m5_folder("layers", group, draw):
people.json (shared) and plain.json (plain) with their path_value; sky.json with the rolled sky.hdr (varied) as
sky_var.write_layer writes and returns them; single.json with single.hdr (single) as single_light.write_layer writes
them from a synthetic prepared sky of single_light.SKY's name whose sun stands 42.93 degrees high; and nosite.json
(nosite) in nosite.FORMAT.

The expected values come from the brief's rules and from the functions that it names (labels.CODE, look.fog_factor,
encode.pixel_directions, sky_var.sample_sky, s25_camera.meter_still and meter_tour, auto_exposure.sunlit_scale for the
meter's clamp, hlg_chain.chain, encode.post_rgb, even_light.EVEN_SKY, tie_rule's 1 cm); the colour planes are checked
as hlg_chain.chain's planes of the linear image that lit gives, and lit itself against the rule. A capture HOT times
brighter meets the meter's lower clamp, sunlit_scale(el) / 4, so that its reading shows the elevation that the meter
took.

Beyond the brief: CODE_FILES is the module's import closure and importing the module loads no engine; the sets are a
selection of the six and plain, the six by default, and the light sets and variants are m5_paths' once M5 Task 25 gives
them; the plain set is encode.post_rgb at the plan frame's exposure with its own label passes and plain.json's values,
and the shared passes take people.json's; an existing output, a raw record of another plan, set or key, a capture lit
by another light than its set's and a raw record without proof of its variant stop the run before anything is
written; rule (b)'s cover is the with-site frame's pixels of class 11 or 12, as scripts/samedata/compare.rule_b takes
them (Task 26's review, finding 1); colour reads its raw folder alone; main writes a run record and a LOG.md line.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os

import cv2
import numpy as np
import pytest

import auto_exposure
import encode
import even_light
import hlg_chain
import labels as L
import look
import m5_paths
import m5_stages
import nosite
import paths as P
import post_m5 as M
import s25_camera
import single_light
import sky_var
import tie_rule
import traj_read
from conftest import import_closure, loaded_on_import

PLAN, SHA, DATASET, DRAW = "tplan", "5e" * 32, "ds", "c001_d00"
H, W = 6, 8                                    # even, as the HLG chain's 4:2:0 needs
SKY_ROWS = 2                                   # the top rows are sky in every pass
WORKER = (slice(SKY_ROWS, None), slice(6, None))   # the worker's pixels in the passes with site content
BEHIND = 2.5                                   # metres from the worker to the wall behind it
SUN = {"sun_elevation": 40.0, "sun_azimuth": 120.0}
SCENE_DRAW = {"seeds": {"geometry": 7}, **SUN, "clutter_density": 1.0}
DRAW_LIGHT = {"elevation": 40.0, "azimuth": 120.0}    # the varied set's light, the draw's sun
SINGLE_EL, SINGLE_SKY_AZ = 42.93, -36.16       # the prepared single sky's sun (kloofendal_43d_clear_puresky's)
ELEVATION = {"varied": 40.0, "single": SINGLE_EL, "even": SINGLE_EL}   # each light set's meter elevation
STILL, TOUR, EARLY, LATE = "c001_f0010", "trip", "trip-0006", "trip-0007"
KEYS = (STILL, LATE, EARLY)                    # the plan's order: LATE before EARLY, which comes first in time
HZ = 2.0                                       # the tour's camera_hz; samples k / HZ, so 6 and 7 are consecutive
BRIGHT = {STILL: 1.0, EARLY: 0.4, LATE: 0.15}  # each frame's light, inside the meter's range
HOT = 8.0                                      # a capture this many times brighter meets the meter's lower clamp
EXPOSURES = {STILL: 0.8, EARLY: 0.9, LATE: 0.9}
POSES = {STILL: {"x": 1.0, "y": 2.0, "z": 1.6, "h": 1.6, "yaw_deg": 30.0, "pitch_deg": -10.0, "roll_deg": 0.0},
         EARLY: {"x": 2.0, "y": 2.5, "z": 1.1, "h": 1.1, "yaw_deg": 60.0, "pitch_deg": -5.0, "roll_deg": 0.0},
         LATE: {"x": 2.4, "y": 2.9, "z": 1.1, "h": 1.1, "yaw_deg": 75.0, "pitch_deg": -5.0, "roll_deg": 0.0}}
FIGURE = "/World/Site/Browser/worker/Item_00012/figure_v0"    # M3's figure of the worker item, a site mesh
STACK = "/World/Site/Browser/material/Item_00009/stack_v0"    # a material stack's mesh, a site mesh
SITE_VALUES = {FIGURE: 13, STACK: 10}          # site.json's path_value: each site mesh at its item's id + 1
BUILD_VALUES = {"/World/Ground": 0, "/World/Elements/A": 5, "/World/Elements/B": 7, "/World/Elements/C": 9,
                **SITE_VALUES}
PERSON, PART = "/World/Site/item_3/worker_model", "/World/Site/item_3/part_0"
PEOPLE_VALUES, PLAIN_VALUES = {PERSON: 13}, {PART: 14}
SEMANTIC = {"0": {"class": "BACKGROUND"}, "1": {"class": "column"}, "2": {"class": "wall"}, "3": {"class": "worker"},
            "4": {"class": "material"}, "5": {"class": "column"}, "6": {"class": "wall"}}
INSTANCE = {"shared": {"0": "BACKGROUND", "1": "/World/Elements/A", "2": "/World/Elements/B", "3": PERSON},
            "nosite": {"0": "BACKGROUND", "1": "/World/Elements/A", "2": "/World/Elements/B"},
            "plain": {"0": "BACKGROUND", "1": "/World/Elements/A", "2": "/World/Elements/B", "3": PART}}
OWN_OFFSET = 300.0                             # metres between a colour capture's own depth and the flat pass's
TEX_W, RADIANCE, HORIZON = 64, 0.37, [0.21, 0.24, 0.3]
SKY_AZ = 30.0                                  # the prepared varied sky's sun azimuth, rolled onto the draw's 120
LIGHTS = ("varied", "single", "even")
COLOUR = ("varied", "single", "even", "varied_nosite", "single_nosite", "even_nosite")
SETS = COLOUR + ("plain",)
GROUP = {**{name: "shared" for name in LIGHTS}, **{name + "_nosite": "nosite" for name in LIGHTS}, "plain": "plain"}
PASSES = {"shared": ["flat", "tie"], "nosite": ["flat_nosite", "tie_nosite"], "plain": ["plain_flat", "plain_tie"]}
HLG = ["depth.png", "inst.png", "meta.json", "planes.npz", "sem.png"]     # sorted, and no rgb.jpg: Task 27 cuts it
ENCODED = {**{name: HLG for name in COLOUR}, "plain": ["depth.png", "inst.png", "meta.json", "rgb.png", "sem.png"]}
DROP = object()                                # a meta_over value that leaves the field out


# ------------------------------------------------------------------------------------------------ synthetic world

def put(path, data: bytes) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "xb") as f:
        f.write(data)
    return str(path)


def read(path) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def sha_of(path) -> str:
    return hashlib.sha256(read(path)).hexdigest()


def light_of(set_name) -> str:
    return set_name[:-len("_nosite")] if set_name.endswith("_nosite") else set_name


def ids_flat():
    """The flat pass's ids: sky on the top rows, then column (1), wall (2) and the worker or plain part (3)."""
    ids = np.zeros((H, W), np.uint32)
    ids[SKY_ROWS:, :3], ids[SKY_ROWS:, 3:6], ids[SKY_ROWS:, 6:] = 1, 2, 3
    return ids


def ids_tie():
    """The tie pass's ids: wall where the flat pass sees column on rows 2 to 5, columns 0 to 2."""
    ids = ids_flat()
    ids[SKY_ROWS:, :3] = 2
    return ids


def no_site(ids):
    """A no-site render's ids: the wall (2) where the render with site content sees the worker (3)."""
    out = np.array(ids)
    out[out == 3] = 2
    return out


def depth_flat(offset=0.0):
    d = 4.0 + 7.0 * np.arange(W)[None, :] + 1.5 * np.arange(H)[:, None] + offset
    d = d.astype(np.float32)
    d[:SKY_ROWS] = np.inf
    return d


def depth_tie(offset=0.0):
    """The flat depth 0.004 m further on rows 2 and 3 (the tie labels win) and 0.02 m on rows 4 and 5 (the flat
    labels stay)."""
    d = depth_flat(offset)
    d[2:4] += np.float32(0.004)
    d[4:] += np.float32(0.02)
    return d


def behind(depth):
    """A no-site render's depth: the wall BEHIND metres beyond the worker's pixels."""
    d = np.array(depth, np.float32)
    d[WORKER] += np.float32(BEHIND)
    return d


def hdr_of(set_name, key):
    """HdrColor of a colour capture: float16 (H, W, 4), black on the sky rows, each frame at its own light."""
    rng = np.random.default_rng(int(hashlib.sha256(f"{set_name} {key}".encode()).hexdigest()[:8], 16))
    rgb = rng.uniform(0.05, 1.2, (H, W, 3)) * BRIGHT[key]
    rgb[:SKY_ROWS] = 0.0
    return np.concatenate([rgb, np.ones((H, W, 1))], axis=-1).astype(np.float16)


def hot(set_name, key):
    """hdr_of's capture HOT times brighter: its reading meets the meter's lower clamp, which the elevation sets."""
    hdr = hdr_of(set_name, key).astype(np.float32)
    hdr[..., :3] *= HOT
    return hdr.astype(np.float16)


def label_passes() -> dict:
    """{pass: (ids, depth, group)} of each label pass of a frame."""
    return {"flat": (ids_flat(), depth_flat(), "shared"), "tie": (ids_tie(), depth_tie(), "shared"),
            "flat_nosite": (no_site(ids_flat()), behind(depth_flat()), "nosite"),
            "tie_nosite": (no_site(ids_tie()), behind(depth_tie()), "nosite"),
            "plain_flat": (ids_flat(), depth_flat(0.5), "plain"), "plain_tie": (ids_tie(), depth_tie(0.5), "plain")}


def label_pass(pass_name, key, ids, depth, group, instance=None, layers=None):
    """A label pass's files; its pass.json names layers when they are given."""
    folder = m5_paths.m5_folder("raw", PLAN, pass_name, key)
    put(os.path.join(folder, "labels.npz"), P.npz_bytes(sem=ids, inst=ids, depth=depth))
    put(os.path.join(folder, "labels.json"), P.json_bytes({"semantic": SEMANTIC, "instance": (
        INSTANCE[group] if instance is None else instance)}))
    record = {"key": key, "pass": pass_name, "plan_sha256": SHA}
    if layers is not None:
        record["layers"] = layers
    put(os.path.join(folder, "pass.json"), P.json_bytes(record))
    return folder


def raw_layers(set_name, proof) -> list:
    """A colour capture's layers as its meta.json names them; a no-site capture names the no-site layer with its
    record (the proof of its variant) in place of the people layer."""
    third = proof if GROUP[set_name] == "nosite" else "people.usda"
    return [f"{light_of(set_name)}-layer.usda", "material.usda", third, "inset/stage.usdc"]


def colour_pass(set_name, key, hdr, layers, light=DROP, meta_over=None, ids=None, instance=None):
    """The colour capture of key in set_name; its own depth lies OWN_OFFSET beyond the flat pass's, so that a fog
    from it differs clearly from a fog from the flat depth, and a no-site capture sees the wall behind the worker."""
    folder = m5_paths.m5_folder("raw", PLAN, set_name, key)
    group = GROUP[set_name]
    if ids is None:
        ids = no_site(ids_flat()) if group == "nosite" else ids_flat()
    depth = behind(depth_flat(OWN_OFFSET)) if group == "nosite" else depth_flat(OWN_OFFSET)
    hdr_bytes = P.npy_bytes(hdr)
    put(os.path.join(folder, "raw.npz"), P.npz_bytes(rgba=np.zeros((H, W, 4), np.uint8), sem=ids, inst=ids,
                                                     depth=depth))
    put(os.path.join(folder, "hdr.npy"), hdr_bytes)
    put(os.path.join(folder, "labels.json"), P.json_bytes({"semantic": SEMANTIC, "instance": (
        INSTANCE[group] if instance is None else instance)}))
    meta = {"key": key, "plan": PLAN, "plan_sha256": SHA, "set": set_name, "draw": DRAW, "layers": layers,
            "code": {"render_list.py": "0" * 16}, "hdr_sha256": hashlib.sha256(hdr_bytes).hexdigest(),
            "pose": POSES[key], "exposure": EXPOSURES[key]}
    if light is not DROP:
        meta["light"] = light
    for field, value in (meta_over or {}).items():
        if value is DROP:
            meta.pop(field, None)
        else:
            meta[field] = value
    put(os.path.join(folder, "meta.json"), P.json_bytes(meta))
    return folder


def write_sky_layer():
    """A prepared clear sky (a column gradient) under assets, and the draw's sky layer written by sky_var.write_layer
    into m5_folder("layers", "varied", DRAW), its record kept as sky.json; returns (the rolled texture, the record)."""
    rows, cols = np.meshgrid(np.arange(TEX_W // 2), np.arange(TEX_W), indexing="ij")
    tex = np.stack([0.2 + 0.01 * cols, 0.3 + 0.02 * rows, 0.5 + 0.005 * cols], axis=-1).astype(np.float32)
    data = sky_var.hdr_bytes(tex)
    src = put(os.path.join(m5_paths.m5_folder("assets", "skies", "tsky"), "sky.hdr"), data)
    roll = sky_var.roll_columns(SKY_AZ, SUN["sun_azimuth"], TEX_W)
    variety = {"sky": "tsky", "weather": "clear", "sky_kind": "clear",
               "sky_image": {"path": P.posix(src), "sha256": hashlib.sha256(data).hexdigest(), "width": TEX_W,
                             "height": TEX_W // 2},
               "sky_azimuth": SKY_AZ, "sky_elevation": 41.0, "roll": roll,
               "draw": {"scene_seed": 7, "elevation": SUN["sun_elevation"], "azimuth": SUN["sun_azimuth"]},
               "radiance_scale": RADIANCE, "horizon_rgb": HORIZON, "dome_intensity": 0.4, "sun_intensity": 3.1,
               "sun_colour": [1.0, 0.98, 0.95]}
    folder = m5_paths.m5_folder("layers", "varied", DRAW)
    record = sky_var.write_layer(os.path.join(folder, "sky.usda"), variety)
    put(os.path.join(folder, "sky.json"), m5_paths.record_bytes(record))
    with open(os.path.join(folder, "sky.hdr"), "rb") as f:
        rolled = cv2.cvtColor(cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_UNCHANGED),
                              cv2.COLOR_BGR2RGB)
    decoded = cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB)
    assert roll != 0 and np.array_equal(rolled, np.roll(decoded, roll, axis=1))
    return rolled, record


def write_single_layer():
    """A prepared clear sky of single_light.SKY's name (a column gradient whose sun sky_var.prepare would record at
    SINGLE_EL and SINGLE_SKY_AZ) under assets, and the draw's single layer written by single_light.write_layer from
    single_light.variety() into m5_folder("layers", "single", DRAW), its record kept as single.json; returns (the
    rolled texture single.hdr, the record)."""
    rows, cols = np.meshgrid(np.arange(TEX_W // 2), np.arange(TEX_W), indexing="ij")
    tex = np.stack([0.3 + 0.004 * cols, 0.25 + 0.01 * rows, 0.6 - 0.003 * cols], axis=-1).astype(np.float32)
    data = sky_var.hdr_bytes(tex)
    folder = m5_paths.m5_folder("assets", "skies", single_light.SKY)
    src = put(os.path.join(folder, "sky.hdr"), data)
    decoded = sky_var.decode_hdr(data, "sky.hdr")
    prepared = {"format": sky_var.FORMAT, "name": single_light.SKY, "kind": "clear",
                "sun": {"el_deg": SINGLE_EL, "az_deg": SINGLE_SKY_AZ},
                "image": {"path": P.posix(src), "sha256": hashlib.sha256(data).hexdigest(), "width": TEX_W,
                          "height": TEX_W // 2},
                "mean_radiance": sky_var.mean_radiance(decoded), "horizon_rgb": sky_var.horizon_rgb(decoded)}
    put(os.path.join(folder, "sky.json"), m5_paths.record_bytes(prepared))
    layers = m5_paths.m5_folder("layers", "single", DRAW)
    record = single_light.write_layer(os.path.join(layers, "single.usda"), single_light.variety())
    put(os.path.join(layers, "single.json"), m5_paths.record_bytes(record))
    rolled = sky_var.decode_hdr(read(os.path.join(layers, single_light.TEXTURE_NAME)), "single.hdr")
    assert record["texture"]["roll"] == 3 * TEX_W // 4      # a quarter turn, as 3072 of 4096 columns
    assert np.array_equal(rolled, np.roll(decoded, record["texture"]["roll"], axis=1))
    return rolled, record


def nosite_record() -> dict:
    """The draw's no-site layer record in nosite.write_layer's format (its format, layer and the hidden scopes)."""
    layer = os.path.join(m5_paths.m5_folder("layers", "nosite", DRAW), "nosite.usda")
    return {"format": nosite.FORMAT, "dataset": DATASET, "draw": DRAW,
            "layer": {"path": P.posix(layer), "sha256": "ab" * 32, "bytes": 512},
            "hidden": ["/World/Site/Browser/material", "/World/Site/Browser/worker"], "kinds": ["material", "worker"]}


def nosite_json(root) -> str:
    """The no-site layer record's path under the temporary ISX_OUT of root."""
    return P.posix(os.path.join(str(root), "isx", "m5", "layers", "nosite", DRAW, "nosite.json"))


def make_world(tmp_path, monkeypatch, hdr_over=None, meta_over=None, label_over=None, colour_over=None):
    """Every raw folder, layer record and replaced reader of the synthetic plan PLAN. hdr_over {(set, key): hdr} and
    meta_over {(set, key): fields} change single colour captures and colour_over {(set, key): {"ids", "instance"}}
    their own labels; label_over {(pass, key): {"ids", "depth", "instance", "layers"}} changes single label passes.
    Returns a dict of what was written."""
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx"))
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "out"))
    plan = {"format": "samedata-plan/1", "name": PLAN, "scene_id": P.SCENE_ID, "dataset": DATASET,
            "config_sha256": "0" * 64, "draws": [{"key": DRAW, "scene_draw": SCENE_DRAW, "storeys": []}],
            "frames": [{"key": key, "draw": 0, "source": "tour" if key.startswith(TOUR) else "dataset",
                        "kind": "robot" if key.startswith(TOUR) else "target", "camera_storey": 0,
                        "pose": POSES[key], "exposure": EXPOSURES[key]} for key in KEYS]}
    built = {"dataset": DATASET, "draw": DRAW, "folder": "D:/isaac/out/m5/stages/ds/c001_d00",
             **{name: {"sha256": f"{i:02d}" * 32} for i, name in enumerate(("build", "base", "site", "inset",
                                                                              "flat"))}}
    built["site"]["content"] = {"path_value": dict(SITE_VALUES)}

    def read_plan(name):
        assert name == PLAN
        return copy.deepcopy(plan), SHA

    def load_built(dataset, plan_draw, out_root=None):
        assert (dataset, plan_draw["key"], out_root) == (DATASET, DRAW, None)
        return copy.deepcopy(built)

    def read_tour(stem):
        assert stem == TOUR
        poses = np.zeros((10, 7))
        for key in (EARLY, LATE):
            poses[int(key[-4:])] = [POSES[key][k] for k in traj_read.POSE_KEYS]
        return {"meta": {"format": traj_read.FORMAT, "sampling": {"camera_hz": HZ, "lidar_window_s": 30.0}},
                "arrays": {"cam_sample_t": np.arange(10) / HZ, "cam_sample_pose": poses}}

    monkeypatch.setattr(m5_stages, "read_plan", read_plan)
    monkeypatch.setattr(m5_stages, "load_built", load_built)
    monkeypatch.setattr(m5_stages, "path_value", lambda b: dict(BUILD_VALUES))
    monkeypatch.setattr(traj_read, "read", read_tour)
    records = {"people": put(os.path.join(m5_paths.m5_folder("layers", "shared", DRAW), "people.json"),
                             m5_paths.record_bytes({"format": "test-people", "path_value": PEOPLE_VALUES})),
               "plain": put(os.path.join(m5_paths.m5_folder("layers", "plain", DRAW), "plain.json"),
                            m5_paths.record_bytes({"format": "test-plain", "path_value": PLAIN_VALUES}))}
    rolled, sky_record = write_sky_layer()
    records["sky"] = os.path.join(m5_paths.m5_folder("layers", "varied", DRAW), "sky.json")
    records["sky_texture"] = os.path.join(m5_paths.m5_folder("layers", "varied", DRAW), "sky.hdr")
    single_rolled, single_record = write_single_layer()
    records["single"] = os.path.join(m5_paths.m5_folder("layers", "single", DRAW), "single.json")
    records["single_texture"] = os.path.join(m5_paths.m5_folder("layers", "single", DRAW), "single.hdr")
    records["nosite"] = put(os.path.join(m5_paths.m5_folder("layers", "nosite", DRAW), "nosite.json"),
                            m5_paths.record_bytes(nosite_record()))
    fixed = single_record["variety"]["draw"]
    lights = {"varied": dict(DRAW_LIGHT), "single": {"elevation": fixed["elevation"], "azimuth": fixed["azimuth"]},
              "even": None}
    proof = {"name": "nosite", "path": nosite_record()["layer"]["path"], "sha256": "ab" * 32,
             "record": P.posix(records["nosite"]), "record_sha256": sha_of(records["nosite"])}
    hdr = {}
    for key in KEYS:
        for pass_name, (ids, depth, group) in label_passes().items():
            over = (label_over or {}).get((pass_name, key), {})
            label_pass(pass_name, key, over.get("ids", ids), over.get("depth", depth), group, over.get("instance"),
                       over.get("layers", [proof] if group == "nosite" else None))
        for set_name in SETS:
            hdr[set_name, key] = (hdr_over or {}).get((set_name, key), hdr_of(set_name, key))
            over = (colour_over or {}).get((set_name, key), {})
            colour_pass(set_name, key, hdr[set_name, key], raw_layers(set_name, proof),
                        DROP if set_name == "plain" else lights[light_of(set_name)],
                        (meta_over or {}).get((set_name, key)), over.get("ids"), over.get("instance"))
    return {"plan": plan, "hdr": hdr, "rolled": rolled, "sky_record": sky_record, "single_rolled": single_rolled,
            "single_record": single_record, "records": records, "lights": lights, "proof": proof}


@pytest.fixture
def world(tmp_path, monkeypatch):
    return make_world(tmp_path, monkeypatch)


def codes(ids):
    """The class codes of an id image by labels.CODE, BACKGROUND as labels.SKY."""
    table = {int(k): (L.SKY if v["class"] == "BACKGROUND" else L.CODE[v["class"]]) for k, v in SEMANTIC.items()}
    return np.vectorize(table.get)(ids).astype(np.uint8)


def values(ids, group):
    """The instance values of an id image: the build's path_value with the group's layer record's (none in the
    no-site group)."""
    extra = {"shared": PEOPLE_VALUES, "nosite": {}, "plain": PLAIN_VALUES}[group]
    lookup = {**BUILD_VALUES, **extra, "BACKGROUND": 0}
    return np.vectorize(lambda i: lookup[INSTANCE[group][str(int(i))]])(ids).astype(np.uint16)


def depth_m(d):
    return np.where(np.isfinite(d) & (d > 0), d, 0).astype(np.float32)


def sky_mask():
    return codes(ids_flat()) == L.SKY


def sky_for(world, light):
    """The sky of a light set by the rule: its rolled texture with its radiance scale and horizon colour (varied,
    single), or None (even)."""
    if light == "varied":
        return {"image": world["rolled"], "radiance": RADIANCE, "horizon": HORIZON}
    if light == "single":
        variety = world["single_record"]["variety"]
        return {"image": world["single_rolled"], "radiance": variety["radiance_scale"],
                "horizon": variety["horizon_rgb"]}
    return None


def expected_light(light, hdr, pose, depth, sky=None):
    """The linear image by the brief's rule: HdrColor RGB; on sky pixels EVEN_SKY (even) or sample_sky of the rolled
    texture x its radiance scale (varied, single); fog by look.fog_factor with the horizon colour in the varied and the
    single set only."""
    mask = sky_mask()
    rgb = np.asarray(hdr, np.float64)[..., :3]
    out = np.empty((H, W, 3))
    if light == "even":
        out[~mask], out[mask] = rgb[~mask], even_light.EVEN_SKY
        return out
    f = np.asarray(look.fog_factor(np.asarray(depth, np.float64)[~mask]))[:, None]
    out[~mask] = rgb[~mask] * (1.0 - f) + np.asarray(sky["horizon"]) * f
    rows, cols = np.nonzero(mask)
    out[mask] = sky_var.sample_sky(sky["image"], encode.pixel_directions(pose, rows, cols)) * sky["radiance"]
    return out


def readings(world, set_name) -> dict:
    """{key: the S25 meter's reading} of set_name's captures by the rule: meter_still of the linear image (its fog from
    the flat depth of the set's own label passes) at its light set's elevation."""
    light = light_of(set_name)
    depth = depth_m(behind(depth_flat()) if GROUP[set_name] == "nosite" else depth_flat())
    return {key: s25_camera.meter_still(expected_light(light, world["hdr"][set_name, key], POSES[key], depth,
                                                       sky_for(world, light)), sky_mask(), ELEVATION[light])
            for key in KEYS}


def smoothed(metered) -> dict:
    """The scales of the frames' readings: the still keeps its own, the tour's samples follow meter_tour."""
    early, late = s25_camera.meter_tour([metered[EARLY], metered[LATE]], [6 / HZ, 7 / HZ], HZ)
    return {STILL: metered[STILL], EARLY: early, LATE: late}


def clamp(el) -> float:
    """The meter's lower clamp at the elevation el: sunlit_scale(el) 2^-stops_below."""
    return auto_exposure.sunlit_scale(el) * 2.0 ** -s25_camera.PROFILE["stops_below"]


def encoded(set_name, key, name) -> bytes:
    return read(os.path.join(m5_paths.m5_folder("encoded", PLAN, set_name, key), name))


def meta_of(set_name, key) -> dict:
    return json.loads(encoded(set_name, key, "meta.json"))


def planes_of(set_name, key) -> dict:
    return P.decode_npz(encoded(set_name, key, "planes.npz"), "planes.npz")


def same_planes(planes, chain) -> bool:
    return sorted(planes) == ["cb", "cr", "y"] and all(np.array_equal(planes[k], chain["planes"][k]) for k in planes)


def written(tmp_path) -> list:
    """Every file under the encoded root of the temporary ISX_OUT."""
    root = tmp_path / "isx" / "m5" / "encoded"
    return [os.path.join(d, n) for d, _, names in os.walk(root) for n in names]


# ------------------------------------------------------------------------------------------------ the brief's tests

def test_labels_follow_the_tie_rule(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx"))
    flat = label_pass("flat", STILL, ids_flat(), depth_flat(), "shared")
    tie = label_pass("tie", STILL, ids_tie(), depth_tie(), "shared")
    out = M.labels(flat, tie, {**BUILD_VALUES, **PEOPLE_VALUES})
    column, wall, worker = L.CODE["column"], L.CODE["wall"], L.CODE["worker"]
    sem = np.full((H, W), L.SKY, np.uint8)
    sem[SKY_ROWS:, :3], sem[SKY_ROWS:, 3:6], sem[SKY_ROWS:, 6:] = column, wall, worker
    inst = np.zeros((H, W), np.uint16)
    inst[SKY_ROWS:, :3], inst[SKY_ROWS:, 3:6], inst[SKY_ROWS:, 6:] = 5, 7, 13
    sem[2:4, :3], inst[2:4, :3] = wall, 7       # 0.004 m apart: the tie pass's labels
    assert out["sem"].dtype == np.uint8 and np.array_equal(out["sem"], sem)
    assert out["inst"].dtype == np.uint16 and np.array_equal(out["inst"], inst)
    assert np.array_equal(out["sem"][4:, :3], np.full((2, 3), column))     # 0.02 m apart: the flat pass's labels
    relabelled = np.zeros((H, W), bool)
    relabelled[2:4, :3] = True
    assert np.array_equal(out["relabelled"], relabelled)
    mm = np.round(depth_flat().astype(np.float64) * 1000.0)
    mm[:SKY_ROWS] = 0
    assert out["depth_mm"].dtype == np.uint16 and np.array_equal(out["depth_mm"], mm.astype(np.uint16))
    assert not np.array_equal(out["depth_mm"], encode.encode_depth(depth_tie()))       # never the tie pass's depth
    assert np.array_equal(out["depth_m"], depth_m(depth_flat()))
    assert tie_rule.TIE_TOL_M == 0.01
    for name, ids in (("flat", ids_flat()), ("tie", ids_tie())):     # each pass's own encodings, for the rules
        assert np.array_equal(out["passes"][name]["sem"], codes(ids))
        assert np.array_equal(out["passes"][name]["inst"], values(ids, "shared"))


def test_varied_scale_from_the_s25_meter(world):
    run = M.encode_plan(PLAN, ("varied",))
    el = SUN["sun_elevation"]
    metered = readings(world, "varied")
    assert len({round(m, 9) for m in metered.values()}) == 3                  # each frame its own meter reading
    scales = smoothed(metered)
    assert abs(scales[LATE] - metered[LATE]) > 0.05 * metered[LATE]           # consecutive samples: smoothed
    sky = M.sky_of("varied", DRAW, SCENE_DRAW)
    for key in KEYS:
        exposure = meta_of("varied", key)["exposure"]
        assert exposure["scale"] == pytest.approx(scales[key], rel=1e-9)
        assert exposure["metered"] == pytest.approx(metered[key], rel=1e-9)
        assert exposure["elevation_deg"] == el and exposure["split"] == s25_camera.split(exposure["scale"], el)
        assert exposure["scale"] == run["exposure"]["varied"][key]
        light = M.lit(world["hdr"]["varied", key], codes(ids_flat()), depth_m(depth_flat()), POSES[key], sky)
        assert same_planes(planes_of("varied", key), hlg_chain.chain(light, exposure["scale"]))    # the chain's planes
    assert meta_of("varied", EARLY)["exposure"]["tour"]["samples"] == [EARLY, LATE]
    assert meta_of("varied", STILL)["exposure"]["tour"] is None


def test_even_is_metered_per_frame(tmp_path, monkeypatch):
    # the user's decision of 13 Dec 2026 (design 5.12 (3)): the even set is metered per frame by the S25 meter as the
    # varied set is, in place of the fixed EVEN_SCALE; it has no sun, so the meter's sunlit reference is the single
    # light's elevation (the controller's ruling), which STILL's bright capture shows through the meter's clamp
    world = make_world(tmp_path, monkeypatch, hdr_over={("even", STILL): hot("even", STILL)})
    run = M.encode_plan(PLAN, ("even",))
    el = world["lights"]["single"]["elevation"]
    assert el == SINGLE_EL != SUN["sun_elevation"]
    metered = readings(world, "even")
    assert metered[STILL] == pytest.approx(clamp(SINGLE_EL), rel=1e-12)
    assert abs(metered[STILL] - clamp(SUN["sun_elevation"])) > 1e-3 * metered[STILL]     # not the draw's sun
    assert len({round(m, 9) for m in metered.values()}) == 3                  # each frame its own meter reading
    scales = smoothed(metered)
    record = {"path": P.posix(world["records"]["single"]), "sha256": sha_of(world["records"]["single"])}
    for key in KEYS:
        meta = meta_of("even", key)
        exposure = meta["exposure"]
        assert exposure["scale"] == pytest.approx(scales[key], rel=1e-12)
        assert exposure["metered"] == pytest.approx(metered[key], rel=1e-12)
        assert exposure["scale"] != even_light.EVEN_SCALE
        assert exposure["elevation_deg"] == el and exposure["split"] == s25_camera.split(exposure["scale"], el)
        assert "single light" in exposure["reference"] and meta["layers"]["records"]["single"] == record
        assert exposure["scale"] == run["exposure"]["even"][key]
        light = expected_light("even", world["hdr"]["even", key], POSES[key], depth_m(depth_flat()))
        assert same_planes(planes_of("even", key), hlg_chain.chain(light, exposure["scale"]))
    assert meta_of("even", EARLY)["exposure"]["tour"]["samples"] == [EARLY, LATE]
    assert meta_of("even", STILL)["exposure"]["tour"] is None
    assert "the single light's elevation" in " ".join(M.__doc__.split())     # the reference that it states
    again = tmp_path / "lit"                   # an even capture names no sun: a light other than null is refused
    make_world(again, monkeypatch, meta_over={("even", LATE): {"light": dict(DRAW_LIGHT)}})
    with pytest.raises(ValueError, match=f"even {LATE}: .*light"):
        M.encode_plan(PLAN, ("even",))
    assert written(again) == []


def test_single_meters_with_the_fixed_light(tmp_path, monkeypatch):
    world = make_world(tmp_path, monkeypatch, hdr_over={("single", STILL): hot("single", STILL)})
    run = M.encode_plan(PLAN, ("single",))
    light = world["lights"]["single"]
    assert light["elevation"] == SINGLE_EL and light["azimuth"] == pytest.approx(SINGLE_SKY_AZ + 90.0)
    metered = readings(world, "single")
    assert metered[STILL] == pytest.approx(clamp(SINGLE_EL), rel=1e-12)       # the fixed light's, not the draw's sun
    assert abs(metered[STILL] - clamp(SUN["sun_elevation"])) > 1e-3 * metered[STILL]
    scales = smoothed(metered)
    sky = M.sky_of("single", DRAW, SCENE_DRAW)
    assert sky["kind"] == "single" and sky["light"] == light and np.array_equal(sky["image"], world["single_rolled"])
    for key in KEYS:
        meta = meta_of("single", key)
        exposure = meta["exposure"]
        assert exposure["scale"] == pytest.approx(scales[key], rel=1e-12)
        assert exposure["metered"] == pytest.approx(metered[key], rel=1e-12)
        assert exposure["elevation_deg"] == SINGLE_EL
        assert exposure["split"] == s25_camera.split(exposure["scale"], SINGLE_EL)
        assert exposure["scale"] == run["exposure"]["single"][key]
        image = M.lit(world["hdr"]["single", key], codes(ids_flat()), depth_m(depth_flat()), POSES[key], sky)
        assert np.allclose(image, expected_light("single", world["hdr"]["single", key], POSES[key],
                                                 depth_m(depth_flat()), sky_for(world, "single")), rtol=1e-12,
                           atol=1e-15)
        assert same_planes(planes_of("single", key), hlg_chain.chain(image, exposure["scale"]))
        assert meta["sky"]["texture"]["path"] == P.posix(world["records"]["single_texture"])
        assert meta["layers"]["records"]["single"] == {"path": P.posix(world["records"]["single"]),
                                                       "sha256": sha_of(world["records"]["single"])}
    # a capture that names no light, or a light other than the single layer's fixed sun, is refused
    for n, value in enumerate((DROP, None, dict(DRAW_LIGHT), {**light, "azimuth": light["azimuth"] + 1.0})):
        again = tmp_path / f"again_{n}"
        make_world(again, monkeypatch, meta_over={("single", LATE): {"light": value}})
        with pytest.raises(ValueError, match=f"single {LATE}: .*light"):
            M.encode_plan(PLAN, ("single",))
        assert written(again) == []


def test_nosite_takes_the_with_site_reading(world, tmp_path, monkeypatch):
    # the ruling of 13 Dec 2026 (design 5.12 (2)): a no-site frame takes its with-site frame's exposure, so that a pair
    # differs in content only, and its own reading is recorded
    run = M.encode_plan(PLAN, COLOUR)
    for light in LIGHTS:
        name = light + "_nosite"
        site, own = readings(world, light), readings(world, name)
        assert all(abs(own[key] - site[key]) > 1e-6 * site[key] for key in KEYS)      # each capture its own reading
        site_scale, own_scale = smoothed(site), smoothed(own)
        sky = M.sky_of(name, DRAW, SCENE_DRAW)
        for key in KEYS:
            ns, ws = meta_of(name, key)["exposure"], meta_of(light, key)["exposure"]
            assert ns["scale"] == ws["scale"] == run["exposure"][name][key] == run["exposure"][light][key]
            assert ns["scale"] == pytest.approx(site_scale[key], rel=1e-12)
            assert ns["metered"] == pytest.approx(own[key], rel=1e-12)
            assert ns["own_scale"] == pytest.approx(own_scale[key], rel=1e-12)
            assert ns["with_site"] == {"set": light, "metered": ws["metered"], "scale": ws["scale"]}
            assert ns["elevation_deg"] == ws["elevation_deg"] == ELEVATION[light] and ns["split"] == ws["split"]
            image = M.lit(world["hdr"][name, key], codes(no_site(ids_flat())), depth_m(behind(depth_flat())),
                          POSES[key], sky)
            assert same_planes(planes_of(name, key), hlg_chain.chain(image, ws["scale"]))
    # alone, a no-site set still takes the with-site reading: its light set's captures are read and metered, and
    # nothing of the light set is written
    again = tmp_path / "alone"
    alone = make_world(again, monkeypatch)
    run = M.encode_plan(PLAN, ("even_nosite",))
    assert run["sets"] == ["even_nosite"] and run["read_sets"] == ["even_nosite", "even"]
    assert sorted(os.listdir(m5_paths.m5_folder("encoded", PLAN))) == ["even_nosite"]
    site_scale = smoothed(readings(alone, "even"))
    for key in KEYS:
        assert run["exposure"]["even_nosite"][key] == pytest.approx(site_scale[key], rel=1e-12)
        assert meta_of("even_nosite", key)["exposure"]["with_site"]["set"] == "even"


def test_nosite_labels_from_the_nosite_passes(world, tmp_path, monkeypatch):
    M.encode_plan(PLAN, COLOUR)
    flat, tie = no_site(ids_flat()), no_site(ids_tie())
    free = tie_rule.merge_image(codes(flat), values(flat, "nosite"), behind(depth_flat()), codes(tie),
                                values(tie, "nosite"), behind(depth_tie()))
    site = tie_rule.merge_image(codes(ids_flat()), values(ids_flat(), "shared"), depth_flat(), codes(ids_tie()),
                                values(ids_tie(), "shared"), depth_tie())
    depth_mm = encode.encode_depth(behind(depth_flat()))
    record = {"path": P.posix(world["records"]["nosite"]), "sha256": sha_of(world["records"]["nosite"])}
    for light in LIGHTS:
        name = light + "_nosite"
        for key in KEYS:
            assert np.array_equal(encode.decode_png(encoded(name, key, "sem.png"), "sem"), free["cls"])
            assert np.array_equal(encode.decode_png(encoded(name, key, "inst.png"), "inst"), free["inst"])
            assert np.array_equal(encode.decode_png(encoded(name, key, "depth.png"), "depth"), depth_mm)
            assert np.array_equal(encode.decode_png(encoded(light, key, "inst.png"), "inst"), site["inst"])
            meta, other = meta_of(name, key), meta_of(light, key)
            assert sorted(meta["labels"]["passes"]) == ["flat_nosite", "tie_nosite"]
            assert (meta["variant"], other["variant"]) == ("nosite", "site")     # the proof of the variant
            assert meta["layers"]["records"]["nosite"] == record and "people" not in meta["layers"]["records"]
            assert "nosite" not in other["layers"]["records"]
            assert meta["rules"]["b"]["cover_pixels"] == 8
            assert meta["rules"]["b"]["differ"] == {"class": 0, "instance": 0, "depth": 0}
    worker = np.zeros((H, W), bool)
    worker[WORKER] = True
    assert np.array_equal(free["cls"] != site["cls"], worker)                  # only the worker's pixels change,
    assert np.array_equal(depth_mm != encode.encode_depth(depth_flat()), worker)    # in class and in depth
    assert np.all(free["cls"][WORKER] == L.CODE["wall"])                      # the wall behind the worker shows
    assert 13 in site["inst"] and 13 not in free["inst"]                     # the people layer's value is gone
    # the no-site passes take the build's path_value alone: a people prim in their maps is refused
    again = tmp_path / "people"
    make_world(again, monkeypatch, label_over={("tie_nosite", EARLY): {"instance": {**INSTANCE["nosite"],
                                                                                  "3": PERSON}}})
    with pytest.raises(ValueError, match=f"varied_nosite {EARLY}: .*path_value"):
        M.encode_plan(PLAN, COLOUR)
    assert written(again) == []


def rule_a_case(case) -> tuple:
    """(make_world's changes, the render named) of a no-site frame that breaks rule (a) in LATE."""
    if case == "flat_nosite":                  # the worker's figure stays in sight in the no-site flat pass
        return {"label_over": {("flat_nosite", LATE): {"ids": ids_flat(), "depth": depth_flat(),
                                                       "instance": {**INSTANCE["nosite"], "3": FIGURE}}}}, case
    if case == "tie_nosite":                   # a site mesh's value under another class, where the flat labels stay
        ids = no_site(ids_tie())
        ids[5, 0] = 6
        return {"label_over": {("tie_nosite", LATE): {"ids": ids,
                                                      "instance": {**INSTANCE["nosite"], "6": STACK}}}}, case
    ids = no_site(ids_flat())                  # the varied_nosite colour capture shows a material stack
    ids[3, 1] = 4
    return {"colour_over": {("varied_nosite", LATE): {"ids": ids,
                                                      "instance": {**INSTANCE["nosite"], "4": STACK}}}}, "colour"


@pytest.mark.parametrize("case,what,found", [
    ("flat_nosite", "the flat_nosite pass", "8 pixels of the classes material and worker and 8 pixels"),
    ("tie_nosite", "the tie_nosite pass", "0 pixels of the classes material and worker and 1 pixels"),
    ("colour", "its colour capture", "1 pixels of the classes material and worker and 1 pixels")])
def test_nosite_rule_a_stops_the_frame(tmp_path, monkeypatch, case, what, found):
    # design 5.12 (a): a no-site render holds no class 11 or 12 pixel and no site instance value; the tie pass's site
    # value lies where the merged labels keep the flat pass's, so that only a check of each render finds it
    over, _ = rule_a_case(case)
    make_world(tmp_path, monkeypatch, **over)
    with pytest.raises(ValueError, match=f"varied_nosite {LATE}: rule \\(a\\): {what} holds {found}"):
        M.encode_plan(PLAN, COLOUR)
    assert written(tmp_path) == []
    assert L.CODE["material"] == 11 and L.CODE["worker"] == 12 and M.SITE_CODES == (11, 12)


def rule_b_case(case) -> tuple:
    """(the flat_nosite pass of LATE that breaks rule (b) outside the worker's pixels, the differences named)."""
    ids, depth, instance = no_site(ids_flat()), behind(depth_flat()), dict(INSTANCE["nosite"])
    if case == "class":                        # a column pixel whose flat labels the merge keeps shows the wall
        ids[5, 1] = 2
        found = "1 pixels differ in class, 1 in instance and 0 in depth"
    elif case == "instance":                   # another column, of the same class
        ids[4, 0] = 5
        instance["5"] = "/World/Elements/C"
        found = "0 pixels differ in class, 1 in instance and 0 in depth"
    else:                                      # a wall pixel 2 mm further, whose tie labels stay the same
        depth[3, 4] += np.float32(0.002)
        found = "0 pixels differ in class, 0 in instance and 1 in depth"
    return {("flat_nosite", LATE): {"ids": ids, "depth": depth, "instance": instance}}, found


@pytest.mark.parametrize("case", ["class", "depth"])
def test_nosite_rule_b_stops_the_frame(tmp_path, monkeypatch, case):
    # design 5.12 (b), as the user decided on 14 Dec 2026: outside the pixels that site
    # content covers in its with-site frame (the worker's 8), a no-site frame's class and depth equal that frame's
    # exactly; instance differences are reported, not stopped (test_nosite_rule_b_reports_instance_differences)
    over, found = rule_b_case(case)
    make_world(tmp_path, monkeypatch, label_over=over)
    with pytest.raises(ValueError, match=f"varied_nosite {LATE}: rule \\(b\\): outside the 8 pixels that site "
                                         f"content covers in the with-site frame, {found}"):
        M.encode_plan(PLAN, COLOUR)
    assert written(tmp_path) == []


def test_nosite_rule_b_reports_instance_differences(tmp_path, monkeypatch):
    # the user's decision of 14 Dec 2026: an instance-only difference outside site content passes rule (b) and is
    # recorded in meta.json's rules b differ
    over, _ = rule_b_case("instance")
    make_world(tmp_path, monkeypatch, label_over=over)
    M.encode_plan(PLAN, COLOUR)
    meta = json.loads(encoded("varied_nosite", LATE, "meta.json").decode("utf-8"))
    assert meta["rules"]["b"]["differ"] == {"class": 0, "instance": 1, "depth": 0}


def test_rule_b_cover_is_the_with_site_frames_site_classes(tmp_path, monkeypatch):
    # review finding 1 (fix round 1): the pixels that site content covers in the with-site frame are its pixels of
    # class 11 or 12, those of its sem.png, as scripts/samedata/compare.rule_b takes them, so that rule (b) is one rule
    # in both places and can be checked again from the encoded frames alone. A pixel where only the tie pass shows
    # site content, beyond tie_rule's 1 cm, keeps the flat pass's label and is compared (proto1213's stored passes
    # hold 144 such pixels in 31 frames, task-26-fix1-check.log)
    ids = ids_tie()
    ids[4, 5] = 3                              # the tie pass sees the worker 2 cm beyond the wall; the wall stays
    make_world(tmp_path, monkeypatch, label_over={("tie", LATE): {"ids": ids}})
    M.encode_plan(PLAN, ("varied", "varied_nosite"))
    site, free = ({name: encode.decode_png(encoded(set_name, LATE, f"{name}.png"), name)
                   for name in ("sem", "inst", "depth")} for set_name in ("varied", "varied_nosite"))
    assert site["sem"][4, 5] == free["sem"][4, 5] == L.CODE["wall"]
    outside = ~np.isin(site["sem"], (L.CODE["material"], L.CODE["worker"]))
    b = meta_of("varied_nosite", LATE)["rules"]["b"]
    assert (b["cover_pixels"], b["compared_pixels"]) == (8, H * W - 8)
    assert (b["cover_pixels"], b["compared_pixels"]) == (int(np.count_nonzero(~outside)),
                                                         int(np.count_nonzero(outside)))
    recomputed = {what: int(np.count_nonzero((site[name].astype(np.int64) != free[name].astype(np.int64)) & outside))
                  for what, name in (("class", "sem"), ("instance", "inst"), ("depth", "depth"))}
    assert b["differ"] == recomputed == {"class": 0, "instance": 0, "depth": 0}


def test_rule_b_cover_leaves_out_a_site_value_under_another_class(tmp_path, monkeypatch):
    # review finding 1 (fix round 1): the cover holds classes only, as compare.rule_b's does. A with-site pixel that
    # holds a site instance value under another class is compared; since the user's decision of 14 Dec 2026 an
    # instance-only difference is reported in meta.json, not stopped
    ids = ids_flat()
    ids[5, 4] = 6                              # a wall pixel with the figure's value; the flat labels stay on row 5
    make_world(tmp_path, monkeypatch, label_over={("flat", LATE): {"ids": ids, "instance": {**INSTANCE["shared"],
                                                                                            "6": FIGURE}}})
    M.encode_plan(PLAN, ("varied", "varied_nosite"))
    meta = json.loads(encoded("varied_nosite", LATE, "meta.json").decode("utf-8"))
    assert meta["rules"]["b"]["differ"] == {"class": 0, "instance": 1, "depth": 0}
    assert SEMANTIC["6"]["class"] == "wall" and SITE_VALUES[FIGURE] == 13


def test_rule_b_stops_where_the_tie_rule_relabels_site_content(tmp_path, monkeypatch):
    # review finding 1 (fix round 1): at a worker's edge 4 mm before a wall the tie rule gives the pixel the wall,
    # while depth.png keeps the flat pass's depth, the worker's. The with-site frame shows no site content there, so
    # the pixel is compared, and the no-site frame, which sees the wall, differs in depth: the run stops for the
    # user's decision, as compare.rule_b reports such a frame (met false, depth_differs 1). The case never occurs in
    # proto1213's stored passes (task-26-fix1-check.log)
    ids = ids_flat()
    ids[2, 5] = 3                              # the worker's edge in the flat pass; the tie pass sees the wall 4 mm on
    free = behind(depth_flat())
    free[2, 5] += np.float32(0.004)            # the no-site flat pass sees that wall
    make_world(tmp_path, monkeypatch, label_over={("flat", LATE): {"ids": ids},
                                                  ("flat_nosite", LATE): {"depth": free}})
    with pytest.raises(ValueError, match=f"varied_nosite {LATE}: rule \\(b\\): outside the 8 pixels that site "
                                         "content covers in the with-site frame, 0 pixels differ in class, 0 in "
                                         "instance and 1 in depth"):
        M.encode_plan(PLAN, ("varied", "varied_nosite"))
    assert written(tmp_path) == []


def test_rgb_jpg_left_to_the_cut(world):
    # design 5.12 (5): ffmpeg cuts the HLG sets' rgb.jpg from planes.npz (scripts/samedata/hlg_cut.py, Task 27), whose
    # cut_plan needs meta.json to name the plan sha256, the key and the folder's set, and files with planes.npz's
    # sha256 and no rgb.jpg
    M.encode_plan(PLAN)
    assert M.ENCODED_FILES["varied"] == ("planes.npz", "sem.png", "inst.png", "depth.png", "meta.json")
    for set_name in COLOUR:
        light = light_of(set_name)
        depth = behind(depth_flat()) if GROUP[set_name] == "nosite" else depth_flat()
        ids = no_site(ids_flat()) if GROUP[set_name] == "nosite" else ids_flat()
        for key in KEYS:
            folder = m5_paths.m5_folder("encoded", PLAN, set_name, key)
            assert sorted(os.listdir(folder)) == HLG and not os.path.exists(os.path.join(folder, "rgb.jpg"))
            meta = meta_of(set_name, key)
            assert (meta["plan_sha256"], meta["key"], meta["set"]) == (SHA, key, set_name)
            assert list(meta["files"]) == ["planes.npz", "sem.png", "inst.png", "depth.png"]
            assert meta["files"]["planes.npz"] == sha_of(os.path.join(folder, "planes.npz"))
            assert "hlg_cut" in meta["colour"]["rgb_jpg"]
            image = M.lit(world["hdr"][set_name, key], codes(ids), depth_m(depth), POSES[key],
                          M.sky_of(set_name, DRAW, SCENE_DRAW))
            assert same_planes(planes_of(set_name, key), hlg_chain.chain(image, meta["exposure"]["scale"]))


@pytest.mark.parametrize("set_name", SETS)
def test_non_finite_pixel_stops_the_frame(tmp_path, monkeypatch, set_name):
    hdr = hdr_of(set_name, LATE)
    with np.errstate(over="ignore"):
        hdr[4, 5, 1] = np.float16(70000.0)      # a float16 overflow: an infinity in a pixel that is not sky
    assert not sky_mask()[4, 5] and np.isinf(hdr[4, 5, 1])
    make_world(tmp_path, monkeypatch, hdr_over={(set_name, LATE): hdr})
    with pytest.raises(ValueError, match=f"{set_name} {LATE}: .*not finite"):
        M.encode_plan(PLAN, SETS)
    assert written(tmp_path) == []


def test_non_finite_sky_pixel_is_not_used(tmp_path, monkeypatch):
    hdr = hdr_of("varied", LATE)
    hdr[0, 1, 0] = np.inf                       # a sky pixel: the set's sky replaces its HDR
    assert sky_mask()[0, 1]
    make_world(tmp_path, monkeypatch, hdr_over={("varied", LATE): hdr})
    M.encode_plan(PLAN, ("varied",))
    assert sorted(os.listdir(m5_paths.m5_folder("encoded", PLAN, "varied", LATE))) == ENCODED["varied"]


def test_sky_pixels_take_the_set_sky(world, monkeypatch):
    hdr, sem, sky = world["hdr"]["varied", STILL], codes(ids_flat()), sky_mask()
    depth, pose = depth_m(depth_flat()), POSES[STILL]
    even = M.lit(hdr, sem, depth, pose, M.sky_of("even", DRAW, SCENE_DRAW))
    assert np.all(even[sky] == even_light.EVEN_SKY) and even_light.EVEN_SKY == 1.0
    assert np.array_equal(even[~sky], hdr[~sky, :3].astype(np.float64))      # no fog in the even set
    calls, real = [], sky_var.sample_sky

    def spy(img, dirs):
        calls.append((np.array(img), np.array(dirs)))
        return real(img, dirs)

    monkeypatch.setattr(sky_var, "sample_sky", spy)
    varied = M.lit(hdr, sem, depth, pose, M.sky_of("varied", DRAW, SCENE_DRAW))
    rows, cols = np.nonzero(sky)
    dirs = encode.pixel_directions(pose, rows, cols)
    assert len(calls) == 1 and np.array_equal(calls[0][0], world["rolled"])
    assert np.allclose(calls[0][1], dirs, rtol=0, atol=1e-12)
    assert np.allclose(varied[sky], real(world["rolled"], dirs) * RADIANCE, rtol=1e-12, atol=0)
    assert np.allclose(varied, expected_light("varied", hdr, pose, depth, sky_for(world, "varied")), rtol=1e-12,
                       atol=1e-15)
    assert not np.allclose(varied[~sky], hdr[~sky, :3].astype(np.float64), rtol=1e-6, atol=0)    # the fog
    before = len(calls)                        # expected_light sampled the sky through the spy as well
    single = M.lit(hdr, sem, depth, pose, M.sky_of("single", DRAW, SCENE_DRAW))     # single.hdr, its own fog
    assert len(calls) == before + 1 and np.array_equal(calls[-1][0], world["single_rolled"])
    assert np.allclose(single, expected_light("single", hdr, pose, depth, sky_for(world, "single")), rtol=1e-12,
                       atol=1e-15)
    for light in LIGHTS:                       # a no-site set takes its light set's sky
        assert M.sky_of(light + "_nosite", DRAW, SCENE_DRAW)["record"] == M.sky_of(light, DRAW, SCENE_DRAW)["record"]


def test_meta_names_plan_set_layers_and_exposure(world):
    M.encode_plan(PLAN, SETS)
    layers = {"varied": ("people", "sky", "sky_texture"), "single": ("people", "single", "single_texture"),
              "even": ("people", "single"), "varied_nosite": ("nosite", "sky", "sky_texture"),
              "single_nosite": ("nosite", "single", "single_texture"), "even_nosite": ("nosite", "single"),
              "plain": ("plain",)}
    for set_name in SETS:
        light, group = light_of(set_name), GROUP[set_name]
        for key in KEYS:
            folder = m5_paths.m5_folder("encoded", PLAN, set_name, key)
            assert sorted(os.listdir(folder)) == ENCODED[set_name]
            meta = meta_of(set_name, key)
            assert (meta["format"], meta["plan"], meta["plan_sha256"], meta["key"], meta["set"], meta["draw"]) == (
                M.FORMAT, PLAN, SHA, key, set_name, DRAW)
            assert meta["variant"] == ("nosite" if group == "nosite" else "site")
            assert meta["files"] == {name: sha_of(os.path.join(folder, name)) for name in ENCODED[set_name]
                                     if name != "meta.json"}
            assert meta["layers"]["raw"] == raw_layers(set_name, world["proof"])
            assert meta["layers"]["records"] == {name: {"path": P.posix(world["records"][name]),
                                                        "sha256": sha_of(world["records"][name])}
                                                 for name in layers[set_name]}
            assert sorted(meta["labels"]["passes"]) == PASSES[group]
            assert meta["labels"]["relabelled_pixels"] == 6
            assert ("rules" in meta) == (group == "nosite")
            exposure = meta["exposure"]
            if set_name == "plain":
                assert exposure["scale"] == EXPOSURES[key] and meta["sky"]["sun"] == SUN
            else:
                assert exposure["metered"] > 0 and exposure["scale"] > 0
                assert exposure["elevation_deg"] == ELEVATION[light] and exposure["profile"] == s25_camera.PROFILE
            if light == "varied":
                assert meta["sky"]["variety"] == world["sky_record"]["variety"]
            elif light == "single":
                assert meta["sky"]["variety"] == json.loads(json.dumps(world["single_record"]["variety"]))
            elif light == "even":
                assert meta["sky"]["value"] == even_light.EVEN_SKY
            assert meta["code"] == P.code_hashes(*M.CODE_FILES)
            for name, kind in (("sem.png", (np.uint8, 2)), ("inst.png", (np.uint16, 2)),
                               ("depth.png", (np.uint16, 2))):
                img = encode.decode_png(encoded(set_name, key, name), name)
                assert (img.dtype, img.ndim, img.shape[:2]) == (kind[0], kind[1], (H, W))


# ------------------------------------------------------------------------------------------------ beyond the brief

def test_code_files_are_the_import_closure():
    assert M.CODE_FILES[0] == "post_m5.py" and len(M.CODE_FILES) == len(set(M.CODE_FILES))
    assert set(M.CODE_FILES) == import_closure("post_m5.py")


def test_imports_no_engine():
    assert loaded_on_import("post_m5", ("isaacsim", "omni", "carb")) == []


def test_sets_are_a_selection_and_the_six_by_default(world):
    assert (M.LIGHT_SETS, M.VARIANTS, M.COLOUR_SETS, M.ALL_SETS) == (LIGHTS, ("site", "nosite"), COLOUR, SETS)
    assert {name: M.LABEL_PASSES[name] for name in SETS} == {name: tuple(PASSES[GROUP[name]]) for name in SETS}
    for bad in ((), ("varied", "varied"), ("flat",), ("flat_nosite",), ("plain_nosite",), ("real",), "varied"):
        with pytest.raises(ValueError):
            M.encode_plan(PLAN, bad)
    run = M.encode_plan(PLAN)                   # None: the six colour sets; the plain set stays a record
    assert run["sets"] == list(COLOUR) and run["read_sets"] == list(COLOUR)
    for set_name in SETS:
        assert os.path.isdir(m5_paths.m5_folder("encoded", PLAN, set_name)) == (set_name != "plain")


@pytest.mark.skipif(not hasattr(m5_paths, "VARIANTS"),
                    reason="m5_paths takes the SETS and VARIANTS of design 5.12 in M5 Task 25, of the same wave")
def test_light_sets_and_variants_are_m5_paths():
    assert M.LIGHT_SETS == tuple(m5_paths.SETS) and M.VARIANTS == tuple(m5_paths.VARIANTS)


def test_plain_set_is_the_browser_look(world):
    M.encode_plan(PLAN, ("plain",))
    for key in KEYS:
        rgb = encode.decode_png(encoded("plain", key, "rgb.png"), "rgb.png")
        expect = encode.post_rgb(world["hdr"]["plain", key], codes(ids_flat()), depth_m(depth_flat(0.5)), POSES[key],
                                 SUN["sun_elevation"], SUN["sun_azimuth"], EXPOSURES[key])
        assert np.array_equal(rgb, expect[..., ::-1])
        merged = tie_rule.merge_image(codes(ids_flat()), values(ids_flat(), "plain"), depth_flat(0.5),
                                      codes(ids_tie()), values(ids_tie(), "plain"), depth_tie(0.5))
        assert np.array_equal(encode.decode_png(encoded("plain", key, "sem.png"), "sem"), merged["cls"])
        assert np.array_equal(encode.decode_png(encoded("plain", key, "inst.png"), "inst"), merged["inst"])
        assert 14 in merged["inst"] and 13 not in merged["inst"]        # plain.json's value, not the person's
        assert np.array_equal(encode.decode_png(encoded("plain", key, "depth.png"), "depth"),
                              encode.encode_depth(depth_flat(0.5)))
    for set_name in COLOUR:
        assert not os.path.exists(m5_paths.m5_folder("encoded", PLAN, set_name))


def test_shared_labels_take_the_people_values(world):
    M.encode_plan(PLAN, LIGHTS)
    merged = tie_rule.merge_image(codes(ids_flat()), values(ids_flat(), "shared"), depth_flat(),
                                  codes(ids_tie()), values(ids_tie(), "shared"), depth_tie())
    for set_name in LIGHTS:
        for key in KEYS:
            assert np.array_equal(encode.decode_png(encoded(set_name, key, "sem.png"), "sem"), merged["cls"])
            assert np.array_equal(encode.decode_png(encoded(set_name, key, "inst.png"), "inst"), merged["inst"])
            assert np.array_equal(encode.decode_png(encoded(set_name, key, "depth.png"), "depth"),
                                  encode.encode_depth(depth_flat()))
    assert 13 in merged["inst"]


def test_an_existing_output_is_refused(world, tmp_path):
    os.makedirs(m5_paths.m5_folder("encoded", PLAN, "even", EARLY))
    with pytest.raises(FileExistsError, match="rename"):
        M.encode_plan(PLAN, ("varied", "even"))
    assert written(tmp_path) == []


@pytest.mark.parametrize("field,value", [("plan_sha256", "0" * 64), ("set", "even"), ("key", EARLY)])
def test_a_raw_record_of_another_frame_is_refused(tmp_path, monkeypatch, field, value):
    make_world(tmp_path, monkeypatch, meta_over={("varied", STILL): {field: value}})
    with pytest.raises(ValueError, match=f"varied {STILL}: "):
        M.encode_plan(PLAN, ("even", "varied"))
    assert written(tmp_path) == []


@pytest.mark.parametrize("case", ["capture without", "capture of another record", "pass without", "site capture"])
def test_nosite_records_proof_of_its_variant(tmp_path, monkeypatch, case):
    # design 5.12 (a): a no-site render records proof of its variant, the no-site layer record with its sha256 among
    # its layers; a capture with site content names that record not
    record = nosite_json(tmp_path)
    if case == "capture without":
        over = {"meta_over": {("varied_nosite", LATE): {"layers": ["varied-layer.usda", "material.usda"]}}}
        want = f"varied_nosite {LATE}: .*meta.json does not name the no-site layer record .*no proof of its variant"
    elif case == "capture of another record":
        layers = [{"name": "nosite", "record": record, "record_sha256": "0" * 64}]
        over = {"meta_over": {("varied_nosite", LATE): {"layers": layers}}}
        want = f"varied_nosite {LATE}: .*rendered with"
    elif case == "pass without":
        over = {"label_over": {("tie_nosite", LATE): {"layers": None}}}
        want = f"varied_nosite {LATE}: .*tie_nosite/{LATE}/pass.json does not name the no-site layer record"
    else:
        layers = [{"name": "nosite", "record": record, "record_sha256": "0" * 64}]
        over = {"meta_over": {("even", LATE): {"layers": layers}}}
        want = f"even {LATE}: .*names the no-site layer record .*has site content"
    make_world(tmp_path, monkeypatch, **over)
    with pytest.raises(ValueError, match=want):
        M.encode_plan(PLAN, COLOUR)
    assert written(tmp_path) == []


def rewrite_meta(set_name, key, **fields):
    """Change fields of a colour capture's raw meta.json in place (the test's own write; hdr.npy stays as it is)."""
    path = os.path.join(m5_paths.m5_folder("raw", PLAN, set_name, key), "meta.json")
    with open(path, "rb") as f:
        meta = json.loads(f.read())
    with open(path, "wb") as f:
        f.write(P.json_bytes({**meta, **fields}))


def test_the_layer_records_are_those_of_the_render(world, tmp_path, monkeypatch):
    sky_json = P.posix(world["records"]["sky"])
    rewrite_meta("varied", EARLY, layers=[{"name": "sky", "record": sky_json, "record_sha256": "0" * 64}])
    with pytest.raises(ValueError, match=f"varied {EARLY}: .*rendered with"):
        M.encode_plan(PLAN, ("varied",))
    assert written(tmp_path) == []
    fresh = [{"name": "sky", "record": sky_json, "record_sha256": sha_of(sky_json)}]
    rewrite_meta("varied", EARLY, layers=fresh, sun=SUN)
    M.encode_plan(PLAN, ("varied",))
    assert meta_of("varied", EARLY)["layers"]["raw"] == fresh
    for field, value in (("sun", {**SUN, "sun_azimuth": 121.0}), ("draw", "c001_d01"), ("exposure", 0.5),
                         ("light", {**DRAW_LIGHT, "elevation": 41.0})):
        again = tmp_path / f"again_{field}"
        make_world(again, monkeypatch, meta_over={("varied", EARLY): {field: value}})
        with pytest.raises(ValueError, match=f"varied {EARLY}: .*{field}"):
            M.encode_plan(PLAN, ("varied",))
        assert written(again) == []


def test_colour_reads_its_raw_folder(world):
    raw = m5_paths.m5_folder("raw", PLAN, "varied", STILL)
    sky = M.sky_of("varied", DRAW, SCENE_DRAW)
    alone = M.colour(raw, "varied", sky, 0.5)           # the pose of meta.json, the capture's own depth
    own = depth_m(depth_flat(OWN_OFFSET))
    light = expected_light("varied", world["hdr"]["varied", STILL], POSES[STILL], own, sky_for(world, "varied"))
    image = M.lit(world["hdr"]["varied", STILL], codes(ids_flat()), own, POSES[STILL], sky)
    assert np.allclose(image, light, rtol=1e-12, atol=1e-15)
    chain = hlg_chain.chain(image, 0.5)
    assert sorted(alone["files"]) == ["planes.npz"]     # rgb.jpg is the cut's (Task 27)
    assert same_planes(P.decode_npz(alone["files"]["planes.npz"], "planes.npz"), chain)
    assert np.array_equal(alone["bgr"], chain["bgr"])
    assert alone["record"]["scale"] == 0.5 and alone["record"]["raw"]["plan_sha256"] == SHA
    given = M.colour(raw, "varied", sky, 0.5, pose=POSES[STILL], depth_m=depth_m(depth_flat()))
    assert given["files"]["planes.npz"] != alone["files"]["planes.npz"]    # the fog follows the depth given
    other = dict(POSES[STILL], yaw_deg=31.0)
    with pytest.raises(ValueError, match="pose"):
        M.colour(raw, "varied", sky, 0.5, pose=other)
    with pytest.raises(ValueError, match="sky"):
        M.colour(raw, "varied", M.sky_of("even", DRAW, SCENE_DRAW), 0.5)
    with pytest.raises(ValueError, match="sky"):
        M.colour(raw, "varied", M.sky_of("single", DRAW, SCENE_DRAW), 0.5)


def test_main_writes_a_run_record(world, tmp_path, capsys):
    assert M.main(["--plan", PLAN, "--sets", "even", "plain"]) == 0
    folder = m5_paths.m5_folder("records", "encode")
    names = os.listdir(folder)
    assert len(names) == 1 and names[0].startswith(PLAN + "_") and names[0].endswith(".json")
    with open(os.path.join(folder, names[0]), "rb") as f:
        run = json.loads(f.read())
    assert (run["format"], run["plan"], run["plan_sha256"], run["sets"], run["frames"]) == (
        M.RUN_FORMAT, PLAN, SHA, ["even", "plain"], 3)
    assert run["exposure"]["even"] == {key: meta_of("even", key)["exposure"]["scale"] for key in KEYS}
    assert all(scale != even_light.EVEN_SCALE for scale in run["exposure"]["even"].values())
    assert run["exposure"]["plain"] == EXPOSURES
    with open(os.path.join(P.OUT_DIR, "LOG.md"), encoding="utf-8") as f:
        assert "post_m5.py" in f.read()
    assert "encoded 3 frames" in capsys.readouterr().out


def test_encode_plan_records_no_skipped_draw_by_default(world):
    run = M.encode_plan(PLAN, ("varied",))
    assert run["skipped_draws"] == [] and run["skipped_frames"] == []


@pytest.mark.parametrize("draws, text", [(("c999_d00",), "c999_d00"), ((DRAW,), "no frame")])
def test_encode_plan_refuses_a_skip_of_an_unknown_draw_or_of_every_draw(world, draws, text):
    with pytest.raises(ValueError, match=text):
        M.encode_plan(PLAN, ("varied",), skip_draws=draws)
