"""M5's frame-list renderer (M5 Task 10, design 5.3): every frame of a samedata plan rendered in Isaac Sim 6.2 from
M5's stage of its draw, under the overlay layers of each pass (the passes of design 5.12 since M5 Task 25).

    PYTHONIOENCODING=utf-8 python -B scripts/isaac/render_list.py --plan proto1213 [--sets varied single even]
        [--variants site nosite] [--draws c040_d02 ...] --dry-run
    PYTHONIOENCODING=utf-8 D:/isaac/env/python.exe -B scripts/isaac/render_list.py --plan proto1213 [--sets ...]
        [--variants ...] [--draws ...]

The job (load_job). The plan is read through scripts/samedata's plan.read_plan (scripts/samedata appended to sys.path;
its guard admits only the plans folder) and its sha256 recorded. The base dataset is confirmed through
frame_ref.confirm_base_dataset, and sha256(paths.json_bytes(config)) must be the plan's config_sha256. The frames are
grouped by draw with render_frames.group_by_draw once the draw indices are mapped to keys; check_frames is not used,
since a draw's frames need not be adjacent in a plan. Each frame keeps its key, pose, exposure, source and kind, and t:
None for a dataset frame, and for a tour sample "<stem>-<index>" the time of traj_read.camera_samples(traj_read.read(
stem))[index], whose pose must still be the plan's (else the tour was written again after the plan). Each draw's M5
build is m5_stages.load_built of the plan's draw record, which refuses a build whose scene_draw or storey records are
not the plan draw's (Review Focus 1). m5_stages imports pxr and labels, so it is imported inside load_job only; the
checks with which load_built begins, Review Focus 1 among them, are m5_paths.read_build's, which needs no pxr, and main
makes them before start() (check_builds).

The passes (passes, design 5.12 and the ledger rulings). --sets names render sets of RENDER_SETS (m5_paths.SETS:
varied, single and even, by default) and --variants variants of m5_paths.VARIANTS (site and nosite, by default), each
in the order given. Per draw, in this order: the label passes of each variant given (VARIANT_LABEL_PASSES), flat
(root layer [people, flat stage]) and tie ([people, inset stage]) with site content, flat_nosite ([nosite, flat
stage]) and tie_nosite ([nosite, inset stage]) without it; plain_flat ([plain, flat stage]) and plain_tie ([plain,
inset stage]) when the plain set is among the sets; then per render set in the order given its colour pass in each
variant given (colour_sets, m5_paths.variant_name), on the inset stage: varied ([sky, material, people]) and
varied_nosite ([sky, material, nosite]), single ([single, material, people]) and single_nosite ([single, material,
nosite]), even ([even, material, people]) and even_nosite ([even, material, nosite]); the defaults give design 5.12's
ten passes. The sets with site content take their labels from flat and tie, the no-site sets from flat_nosite and
tie_nosite (post_m5). The plain set (design 5.10) is a record since 13 Dec 2026: no default names it, and it stays
selectable by name with the variant site alone, since it has no no-site twin; its colour pass is plain ([plain, inset
stage]). The layers are listed strongest first, and a pass opens at most one of the light layers sky, single and even
(LIGHTS); the overlay layers lie at layer_paths(draw), each with its writer's record beside it as <name>.json
(layer_record), and hold no sublayers, so that the root layer alone orders the stack. A pass's root layer is
m5_folder("layers", "roots", plan, draw)/<pass>.usda (root_layer: written new, through paths.check_writable, with the
stage layer's own metadata, upAxis, metersPerUnit and defaultPrim among them, since a stage takes those from its root
layer only). Its frames go to m5_folder("raw", plan, pass, key): a label pass writes labels.npz (sem and inst ids
uint32, depth float32), labels.json (the semantic and instance idToLabels) and pass.json last; a colour pass writes
render_frames.frame_files("inset", ...)'s raw.npz, hdr.npy, labels.json and meta.json last. pass.json and meta.json
name the plan and its sha256, the key, the pass or the set, the root layer with its sublayers, each overlay layer and
record with their sha256, the stage, the read-back and the code hashes (CODE_FILES); meta.json adds the draw's sun,
beside it the light that its captures were lit by ("light", pass_light: {"elevation", "azimuth"} of the draw's sun
under the sky layer and without a light layer, of the single record's fixed sun under the single layer, None under the
even layer), the stage's calibration, the rgb product, hdr.npy's sha256 and the HDR repeat record. Light and materials
change no label, so the labels come from the label passes once per draw and variant (post_m5, Task 11, merges flat and
tie by M4's tie rule).

The session (run, inside isaac_app.run_session). Before the first open, every draw's overlay records are read
(overlay_records: a record that names its layer must name that file with its sha256) and every pass is checked
(check_pass: its overlays hold no sublayers, its expectations can be made, a colour pass's light can be named and the
textures its records name exist), so that a defective record stops the session before any stage is opened; main makes
those of these checks that need no pxr before start() too (check_overlays), while the sublayer check opens the layers
with pxr's Sdf and stays in the session. Then per pass: the root layer is written, the earlier rgb product released
(while its stage is open), the root layer opened with render_frames.open_draw (which releases the earlier label
product), the open stage read back against M5's expectations (expectations: render_frames.site_expect of the stage's
look and site.json, its bindings updated by the material record's and its visibility by the Xforms and scopes that the
people, plain and nosite records list as hidden, and what each overlay record says its layer authors, the single
record's sun xformOp:rotateXYZ among it, so that every open of a single pass proves the fixed sun's direction), and in
a colour pass the rgb product attached (render_frames.attach_rgb). Per frame: render_frames.pose_camera,
render_frames.SETTLE_CAPTURES settle captures (both products in a colour pass, the label product in a label pass) and
two render_frames.checked_capture calls; the two must be equal as render_frames.repeat_difference finds for the inset
pass (ids, maps and depth, in every pass, as M4's tour runs compare them), and in a colour pass their HDR close
(render_frames.hdr_difference); a frame whose pose differs from the previous frame's (the previous capture of the
session, whatever its pass) must not repeat its depth (render_frames.is_stale) nor, between captures with HDR, its HDR
(render_frames.hdr_stale). A failed check raises isaac_app.Refusal naming the frame, or for a stage's open its first
frame. The files are written through render_frames.write_frame. The run record, with the timings of every pass and
frame, goes to m5_folder("records", "render_list")/<plan>_<YYYYmmdd-HHMMSS>.json, also when a check stops the run
(its "stop" names the key and the reason), and one LOG.md line through paths.log_line.

main. The dry run (project environment) prints dry_run's lines, then each overlay layer or record that is missing or
refused and each output that exists already, and returns 1 unless there is none. The run (Isaac's environment) checks
before start(), with SystemExit or the errors named: the rgb product (render_frames.rgb_choice), the sets and variants
(check_selection), the plan, the dataset, the tours and the draws (ValueError), each draw's build record against the
plan's draw record (check_builds: ValueError naming the draw, Review Focus 1), the overlay layers and records
(FileNotFoundError; check_overlays: FileNotFoundError or ValueError naming the draw), the root layers and raw folders
(FileExistsError with the rename instruction: outputs are never overwritten) and the isaacsim version
(render_frames.isaac_release); load_job runs again inside the session, after start(), where pxr is Kit's (ruling R3),
and a refusal there stops the session before any stage is opened. Reads pass paths.check_allowed and writes
paths.check_writable; nothing is deleted and no stage or layer is saved.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import sys
import time

import numpy as np

import frame_ref
import isaac_app
import look
import m5_paths
import paths
import render_frames
import traj_read

# render_list.py and every scripts/isaac module that it imports, directly or through another module (m5_stages inside
# load_job)
CODE_FILES = ("render_list.py", "camera.py", "clutter.py", "draw_usd.py", "figures.py", "frame_ref.py", "inset.py",
              "isaac_app.py", "jsnum.py", "labels.py", "look.py", "m4_paths.py", "m5_paths.py", "m5_stages.py",
              "meshes.py", "parts.py", "paths.py", "pbr.py", "render_frames.py", "scene_pkg.py", "scene_usd.py",
              "shapes.py", "site_extra.py", "site_models.py", "site_usd.py", "states.py", "traj_read.py")
PLAIN = "plain"                                # the plain set (design 5.10): a record since 13 Dec 2026, in no default
RENDER_SETS = m5_paths.SETS + (PLAIN,)         # the render sets that --sets may name (m5_paths.SETS by default)
PLAIN_PASSES = ("plain_flat", "plain_tie")     # the plain set's label passes (ledger ruling)
# the label passes of each variant of m5_paths.VARIANTS (design 5.12)
VARIANT_LABEL_PASSES = {"site": m5_paths.LABEL_PASSES, "nosite": m5_paths.NOSITE_LABEL_PASSES}
COLOUR_SETS = m5_paths.COLOUR_SETS + (PLAIN,)  # the colour passes: each render set in each variant, and plain
# the overlay layers of a draw: {name: (the group folder of m5_folder("layers", group, draw), the layer's file name)}
LAYERS = {"sky": ("varied", "sky.usda"), "single": ("single", "single.usda"), "even": ("even", "even.usda"),
          "material": ("shared", "material.usda"), "people": ("shared", "people.usda"),
          "nosite": ("nosite", "nosite.usda"), "plain": ("plain", "plain.usda")}
LIGHTS = ("sky", "single", "even")             # the overlay layers that light the stage: one at most per pass
# each pass: (its overlay layers, strongest first, and the flavour of the stage under them), design 5.12's lists
PASS_LAYERS = {"flat": (("people",), "flat"), "tie": (("people",), "inset"),
               "flat_nosite": (("nosite",), "flat"), "tie_nosite": (("nosite",), "inset"),
               "plain_flat": (("plain",), "flat"), "plain_tie": (("plain",), "inset"),
               "varied": (("sky", "material", "people"), "inset"),
               "varied_nosite": (("sky", "material", "nosite"), "inset"),
               "single": (("single", "material", "people"), "inset"),
               "single_nosite": (("single", "material", "nosite"), "inset"),
               "even": (("even", "material", "people"), "inset"),
               "even_nosite": (("even", "material", "nosite"), "inset"),
               "plain": (("plain",), "inset")}
ROOTS = "roots"                                # m5_folder("layers", ROOTS, plan, draw): the passes' root layers
ROOT_SUFFIX = ".usda"
LABEL_FILES = ("labels.npz", "labels.json", "pass.json")   # a label pass's files in the order written
COLOUR_FILES = render_frames.PASSES["inset"]                # a colour pass's: raw.npz, hdr.npy, labels.json, meta.json
FRAME_KEYS = ("key", "pose", "exposure", "source", "kind", "t")
# what a stage takes from its root layer only, as draw_usd writes its stages; the read-back checks it on the open stage
STAGE_METADATA = {"upAxis": "Z", "metersPerUnit": 1.0, "defaultPrim": "World"}
RECORDS = "render_list"                        # m5_folder("records", RECORDS): the run records
RAW_FORMAT, RUN_FORMAT = "m5-raw/1", "m5-render-run/1"
TIMING_FIELDS = ("release_s", "open_s", "attach_s", "warm_up_s", "rgb_attach_s", "rgb_warm_up_s")
# design 5.3's costs from M3 and M4 records, in seconds: a stage open with its warm-ups, a label frame, a colour frame
ESTIMATE_S = {"open": (5.0, 7.0), "label": (0.0, 1.0), "colour": (4.5, 6.0)}
SAMEDATA_DIR = os.path.join(paths.PROJECT, "scripts", "samedata")


# ------------------------------------------------------------------------------------------------ names and places

def check_sets(sets) -> tuple:
    """sets as a tuple when it names one or more of RENDER_SETS, each once; ValueError otherwise."""
    found = tuple(sets) if isinstance(sets, (tuple, list)) else None
    if not found or len(set(found)) != len(found) or any(name not in RENDER_SETS for name in found):
        raise ValueError(f"the render sets are one or more of {paths.joined(list(RENDER_SETS))}, each once, not "
                         f"{sets!r}")
    return found


def check_variants(variants) -> tuple:
    """variants as a tuple when it names one or more of m5_paths.VARIANTS, each once; ValueError otherwise."""
    found = tuple(variants) if isinstance(variants, (tuple, list)) else None
    if not found or len(set(found)) != len(found) or any(name not in m5_paths.VARIANTS for name in found):
        raise ValueError(f"the variants are one or more of {paths.joined(list(m5_paths.VARIANTS))}, each once, not "
                         f"{variants!r}")
    return found


def check_selection(sets, variants) -> tuple[tuple, tuple]:
    """(sets, variants) as check_sets and check_variants give them; ValueError for theirs and for the plain set with
    the nosite variant, since the plain set, a record since 13 Dec 2026, has no no-site twin."""
    sets, variants = check_sets(sets), check_variants(variants)
    if PLAIN in sets and "nosite" in variants:
        raise ValueError(f"the plain set has no no-site variant (it is a record since 13 Dec 2026, design 5.12 (1)); "
                         f"select it with the variant site alone, not with {paths.joined(list(variants))}")
    return sets, variants


def colour_sets(sets, variants=m5_paths.VARIANTS) -> tuple:
    """The colour passes of sets in variants (check_selection's refusals): per set in the order given its name in each
    variant in the order given (m5_paths.variant_name: varied, varied_nosite, ...), the plain set as itself."""
    sets, variants = check_selection(sets, variants)
    return tuple(PLAIN if name == PLAIN else m5_paths.variant_name(name, variant)
                 for name in sets for variant in variants)


def pass_plan(sets, variants=m5_paths.VARIANTS) -> list[tuple]:
    """[(pass, its overlay layers, its stage's flavour)] of one draw in the session's order (design 5.12): the label
    passes of each variant in the order given (VARIANT_LABEL_PASSES: flat and tie, flat_nosite and tie_nosite),
    PLAIN_PASSES when the plain set is among sets, then colour_sets(sets, variants) (PASS_LAYERS). ValueError for a
    selection that check_selection refuses."""
    sets, variants = check_selection(sets, variants)
    names = [name for variant in variants for name in VARIANT_LABEL_PASSES[variant]]
    names += list(PLAIN_PASSES) if PLAIN in sets else []
    names += list(colour_sets(sets, variants))
    return [(name, *PASS_LAYERS[name]) for name in names]


def layer_paths(draw: str) -> dict:
    """{"sky", "single", "even", "material", "people", "nosite", "plain"}: the paths of the draw's overlay layers
    (absolute, forward slashes): m5_folder("layers", group, draw)/<file> for each entry (group, file) of LAYERS (the
    groups varied, single, even, shared and nosite of design 5.12, and plain). ValueError for a draw that
    m5_paths.check_name refuses."""
    return {name: paths.posix(os.path.join(m5_paths.m5_folder("layers", group, draw), file))
            for name, (group, file) in LAYERS.items()}


def layer_record(layer: str) -> str:
    """The record of the overlay layer at layer: the JSON file of the same name beside it (sky.usda: sky.json)."""
    return os.path.splitext(layer)[0] + ".json"


def root_path(plan: str, draw: str, name: str) -> str:
    """The root layer of the pass or set name of the plan's draw: m5_folder("layers", ROOTS, plan, draw)/<name>.usda
    (absolute, forward slashes); ValueError for a name that m5_paths.check_name refuses."""
    return paths.posix(os.path.join(m5_paths.m5_folder("layers", ROOTS, plan, draw),
                                    m5_paths.check_name(name) + ROOT_SUFFIX))


def raw_path(plan: str, name: str, key: str) -> str:
    """The raw folder of a frame of the plan in the pass or set name: m5_folder("raw", plan, name, key) (absolute,
    forward slashes)."""
    return paths.posix(m5_paths.m5_folder("raw", plan, name, key))


# ------------------------------------------------------------------------------------------------ the job

def read_plan(name: str) -> tuple[dict, str]:
    """(the plan name, the sha256 of its bytes) through scripts/samedata's plan.read_plan, the one reader of plans (it
    checks the .sha256 file, the bytes' form and check_plan), with scripts/samedata appended to sys.path when absent.
    ValueError for a name that m5_paths.check_name refuses or a plan whose own name is another."""
    m5_paths.check_name(name)
    if SAMEDATA_DIR not in sys.path:
        sys.path.append(SAMEDATA_DIR)
    import plan as plan_module                 # scripts/samedata/plan.py, not a scripts/isaac module
    plan = plan_module.read_plan(name)
    if plan["name"] != name:
        raise ValueError(f"the plan file {name}.json holds the plan {plan['name']!r}")
    return plan, plan_module.sha256(plan_module.plan_bytes(plan))   # read_plan found these bytes equal to the file's


def _tour_time(frame: dict, draw: str, dataset: str, tours: dict):
    """t of a plan frame: None for a dataset frame; for a tour sample "<stem>-<index>" the time of camera sample index
    of the tour stem (traj_read, read once per stem into tours), whose meta must name the plan's dataset and the
    frame's draw and whose pose must be the plan frame's. ValueError naming the frame otherwise."""
    if frame["source"] != "tour":
        return None
    key = frame["key"]
    stem, _, index = key.rpartition("-")
    if stem not in tours:
        content = traj_read.read(stem)
        tours[stem] = (content["meta"], traj_read.camera_samples(content))
    meta, samples = tours[stem]
    if meta.get("dataset") != dataset or meta.get("draw") != draw:
        raise ValueError(f"{key}: tour {stem} names the dataset {meta.get('dataset')!r} and the draw "
                         f"{meta.get('draw')!r}, not {dataset!r} and {draw!r}")
    i = int(index)
    if not 0 <= i < len(samples):
        raise ValueError(f"{key}: tour {stem} has no camera sample {i} (it has {len(samples)})")
    pose = {name: samples[i]["pose"][name] for name in traj_read.POSE_KEYS}
    if pose != frame["pose"]:
        raise ValueError(f"{key}: camera sample {i} of tour {stem} has the pose {pose}, not the plan's "
                         f"{frame['pose']}; the tour was written again after the plan was made")
    return samples[i]["t"]


def _head(plan_name: str, sets, draws=None, variants=m5_paths.VARIANTS) -> tuple[dict, dict]:
    """(the plan, the job without the builds): every check of load_job that needs no pxr, so that main can make it
    before start() in Isaac's environment; the selection of sets and variants is checked first."""
    sets, variants = check_selection(sets, variants)
    plan, plan_sha256 = read_plan(plan_name)
    dataset = plan["dataset"]
    config = frame_ref.confirm_base_dataset(os.path.join(paths.DATASETS_DIR, dataset))
    digest = paths.sha256(paths.json_bytes(config))
    if digest != plan["config_sha256"]:
        raise ValueError(f"plan {plan_name}: the config.json of {dataset} gives the sha256 {digest}, not the plan's "
                         f"config_sha256 {plan['config_sha256']}; the plan was made from another config.json")
    keys = [d["key"] for d in plan["draws"]]
    tours: dict = {}
    records = [{"key": f["key"], "draw": keys[f["draw"]], "pose": copy.deepcopy(f["pose"]), "exposure": f["exposure"],
                "source": f["source"], "kind": f["kind"], "t": _tour_time(f, keys[f["draw"]], dataset, tours)}
               for f in plan["frames"]]
    groups = render_frames.group_by_draw(records)
    if draws is not None:
        wanted = list(dict.fromkeys(draws))
        unknown = [key for key in wanted if key not in keys]
        if unknown or not wanted:
            raise ValueError(f"plan {plan_name} has no draw {paths.joined(unknown) if unknown else '(none named)'}")
        groups = [(draw, group) for draw, group in groups if draw in wanted]
    job = {"plan": plan_name, "plan_sha256": plan_sha256, "dataset": dataset, "sets": sets, "variants": variants,
           "draws": [{"draw": draw, "frames": [{name: r[name] for name in FRAME_KEYS} for r in group]}
                     for draw, group in groups]}
    return plan, job


def load_job(plan_name: str, sets: tuple = m5_paths.SETS, draws: list | None = None,
             variants: tuple = m5_paths.VARIANTS) -> dict:
    """The job of the plan plan_name (module docstring): {"plan", "plan_sha256", "dataset", "sets", "variants" (both
    check_selection's), "draws": [{"draw", "frames": [{key, pose, exposure, source, kind, t}], "built"
    (m5_stages.load_built's)}]}, the draws in the order of their first frame in the plan, or only those of draws.
    ValueError for sets other than one or more of RENDER_SETS, variants other than one or more of m5_paths.VARIANTS,
    the plain set with the nosite variant, a plan whose config_sha256 is not its dataset's, a tour sample that is not
    its tour's, a draw the plan lacks and a build that load_built refuses; PermissionError and FileNotFoundError from
    the guards and readers. Nothing is written."""
    plan, job = _head(plan_name, sets, draws, variants)
    import m5_stages                           # pxr and labels: after start() in Isaac's environment (ruling R3)
    records = {d["key"]: d for d in plan["draws"]}
    for entry in job["draws"]:
        entry["built"] = m5_stages.load_built(job["dataset"], records[entry["draw"]])
    return job


def passes(job: dict) -> list[dict]:
    """The session's passes in order (pass_plan of job["sets"] and job["variants"] for each draw of job): {"draw",
    "pass", "colour" (a colour pass, of COLOUR_SETS), "flavour", "overlays" ([(name, layer path)], strongest first),
    "stage" (the built stage of the flavour), "root" (root_path), "sublayers" (the overlays' paths, then the stage),
    "frames", "built"}."""
    plan = pass_plan(job["sets"], job["variants"])
    found = []
    for entry in job["draws"]:
        draw, built = entry["draw"], entry["built"]
        layers = layer_paths(draw)
        for name, overlays, flavour in plan:
            stage = paths.posix(built[flavour]["usd"])
            named = [(overlay, layers[overlay]) for overlay in overlays]
            found.append({"draw": draw, "pass": name, "colour": name in COLOUR_SETS, "flavour": flavour,
                          "overlays": named, "stage": stage, "root": root_path(job["plan"], draw, name),
                          "sublayers": [path for _, path in named] + [stage], "frames": entry["frames"],
                          "built": built})
    return found


def dry_run(job: dict) -> list[str]:
    """The session's passes and stage opens in order, as lines, without Isaac and without reading or writing a file:
    "plan <name> sha256 <sha256> dataset <dataset> sets <set> ... variants <variant> ...", then per draw "draw <key>
    frames <n>" and per pass "pass <name> draw <key> flavour <flat|inset> frames <n>", "open <root layer>", one
    "sublayer <path>" per layer of the root layer, strongest first, and one "raw <folder>" per frame; then "total ..."
    and "estimate ..." (design 5.3's costs)."""
    items = passes(job)
    lines = [f"plan {job['plan']} sha256 {job['plan_sha256']} dataset {job['dataset']} sets {' '.join(job['sets'])} "
             f"variants {' '.join(job['variants'])}"]
    for entry in job["draws"]:
        lines.append(f"draw {entry['draw']} frames {len(entry['frames'])}")
        for item in (item for item in items if item["draw"] == entry["draw"]):
            lines.append(f"pass {item['pass']} draw {item['draw']} flavour {item['flavour']} "
                         f"frames {len(item['frames'])}")
            lines.append(f"open {item['root']}")
            lines += [f"sublayer {path}" for path in item["sublayers"]]
            lines += [f"raw {raw_path(job['plan'], item['pass'], frame['key'])}" for frame in item["frames"]]
    colour = sum(len(item["frames"]) for item in items if item["colour"])
    label = sum(len(item["frames"]) for item in items if not item["colour"])
    frames = sum(len(entry["frames"]) for entry in job["draws"])
    lines.append(f"total {len(job['draws'])} draws {frames} frames {len(items)} passes {len(items)} stage opens "
                 f"{label} label captures {colour} colour captures")
    low, high = (sum(ESTIMATE_S[kind][end] * n for kind, n in (("open", len(items)), ("label", label),
                                                               ("colour", colour))) / 60 for end in (0, 1))
    lines.append(f"estimate {low:.0f} to {high:.0f} min (design 5.3: a stage open {ESTIMATE_S['open'][0]:g} to "
                 f"{ESTIMATE_S['open'][1]:g} s, a label frame under {ESTIMATE_S['label'][1]:g} s, a colour frame "
                 f"{ESTIMATE_S['colour'][0]:g} to {ESTIMATE_S['colour'][1]:g} s)")
    return lines


# ------------------------------------------------------------------------------------------------ layers

def sublayers_of(layer: str) -> list[str]:
    """The sublayer paths of the USD layer at layer, as authored (Sdf.Layer.FindOrOpen through paths.check_allowed);
    FileNotFoundError naming it when it is missing or no USD layer. pxr is imported here."""
    from pxr import Sdf
    shown = paths.posix(layer)
    if not os.path.isfile(paths.check_allowed(shown)):
        raise FileNotFoundError(f"no layer file {shown}")
    found = Sdf.Layer.FindOrOpen(paths.check_allowed(shown))
    if found is None:
        raise FileNotFoundError(f"{shown} is not a USD layer that pxr can open")
    return [str(path) for path in found.subLayerPaths]


def root_layer(out_path: str, stage_path: str, overlays: list[str]) -> str:
    """Write the root layer of a pass as the new file out_path (an .usda) and return its path (absolute, forward
    slashes): its sublayers are the overlays, strongest first, then stage_path, each by its absolute path with forward
    slashes, and its layer metadata (upAxis, metersPerUnit, defaultPrim and the rest but the sublayers) are those of
    the stage's layer, since a stage takes them from its root layer only. The layer is made anonymous and exported
    through paths.check_writable into the file, which is created exclusively first; it is never saved. Before anything
    is written: ValueError for an out_path that is not an .usda, an overlay that holds sublayers of its own (the root
    layer alone orders the stack) and a layer named twice; PermissionError from the guards; FileExistsError with the
    rename instruction when out_path exists; FileNotFoundError naming a missing overlay or stage. pxr is imported
    here."""
    from pxr import Sdf
    out = paths.posix(out_path)
    if not out.endswith(ROOT_SUFFIX):
        raise ValueError(f"{out}: a root layer is written as an {ROOT_SUFFIX}")
    paths.check_writable(out)
    if os.path.lexists(out):
        raise FileExistsError(f"{out} exists; {paths.rename_text(out)}")
    stage = paths.posix(stage_path)
    named = [paths.posix(path) for path in overlays]
    if len({os.path.normcase(path) for path in named + [stage]}) != len(named) + 1:
        raise ValueError(f"{out}: a layer is named twice among {named + [stage]}")
    for path in named:
        nested = sublayers_of(path)
        if nested:
            raise ValueError(f"{path} holds the sublayers {paths.joined(nested)}; an overlay layer holds none, so that "
                             "the root layer alone orders the stack")
    if not os.path.isfile(paths.check_allowed(stage)):
        raise FileNotFoundError(f"no stage file {stage}")
    source = Sdf.Layer.FindOrOpen(paths.check_allowed(stage))
    if source is None:
        raise FileNotFoundError(f"{stage} is not a USD layer that pxr can open")
    layer = Sdf.Layer.CreateAnonymous(ROOT_SUFFIX)
    for key in source.pseudoRoot.ListInfoKeys():
        if key not in ("subLayers", "subLayerOffsets"):
            layer.pseudoRoot.SetInfo(key, source.pseudoRoot.GetInfo(key))
    layer.subLayerPaths = named + [stage]
    paths.make_folder(os.path.dirname(out))
    with open(paths.check_writable(out), "xb"):
        pass
    if not layer.Export(paths.check_writable(out)):
        raise OSError(f"{out}: the USD export failed")
    return out


def _recorded_layer(record: dict) -> tuple:
    """(the path, the sha256) that an overlay record gives its layer file: record["layer"]'s "path" and "sha256" (the
    form of sky_var's record) or record["layer"] and record["sha256"] (even_light's); (None, None) for a record that
    names its layer in neither form."""
    layer = record.get("layer")
    if isinstance(layer, dict):
        return layer.get("path"), layer.get("sha256")
    if isinstance(layer, str):
        return layer, record.get("sha256")
    return None, None


def overlay_records(draw: str, names) -> dict:
    """{name: {"name", "path", "sha256", "record", "record_sha256", "content"}} of the draw's overlay layers names:
    each layer file (layer_paths) and its record (layer_record) read once through paths.read_bytes, the record a JSON
    object. A record that names its layer (_recorded_layer) must name this file with its sha256. FileNotFoundError
    naming a missing file; ValueError for a record that is not a JSON object or names another layer or sha256."""
    layers, found = layer_paths(draw), {}
    for name in names:
        layer = layers[name]
        record = layer_record(layer)
        for path in (layer, record):
            if not os.path.isfile(paths.check_allowed(path)):
                raise FileNotFoundError(f"draw {draw}: no {name} layer file {path}; the overlay layers and their "
                                        "records are written by m5_layers.py (M5 Task 20)")
        data = paths.read_bytes(record)
        content = paths.decode_json(data, record)
        if not isinstance(content, dict):
            raise ValueError(f"draw {draw}: {record} is not a JSON object")
        digest = paths.sha256(paths.read_bytes(layer))
        named, recorded = _recorded_layer(content)
        if named is not None and (not isinstance(named, str) or os.path.normcase(paths.posix(named))
                                  != os.path.normcase(layer) or recorded != digest):
            raise ValueError(f"draw {draw}: {record} records the layer {named!r} with the sha256 {recorded!r}, not "
                             f"{layer} with its sha256 {digest}; the record is not this layer's")
        found[name] = {"name": name, "path": layer, "sha256": digest, "record": record,
                       "record_sha256": paths.sha256(data), "content": content}
    return found


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and bool(np.isfinite(value))


def _value(value) -> bool:
    """True for a value that an overlay record may say its layer authors: a finite number, a str, a bool or a
    non-empty list of finite numbers."""
    return (_number(value) or isinstance(value, (str, bool))
            or (isinstance(value, list) and bool(value) and all(_number(v) for v in value)))


def _sky_authored(record: dict, name: str = "sky") -> dict:
    """The record's "authored" ({prim: {attribute: value}}, sky_var.write_layer's form, which the single record keeps)
    as a copy; ValueError naming the layer name when it holds none."""
    authored = record.get("authored")
    if not (isinstance(authored, dict) and authored and all(
            isinstance(prim, str) and isinstance(attrs, dict) and attrs
            and all(isinstance(attr, str) and _value(v) for attr, v in attrs.items())
            for prim, attrs in authored.items())):
        raise ValueError(f"the {name} layer's record holds no authored {{prim: {{attribute: value}}}}")
    return copy.deepcopy(authored)


def single_sun(record: dict) -> dict:
    """{"elevation", "azimuth"} (degrees) of the fixed sun that the single layer's record (single_light.write_layer's)
    names, its variety's draw (single_light.variety()'s), once its "authored" (_sky_authored's form) holds the sun's
    xformOp:rotateXYZ at look.SUN_PATH as three numbers equal in float32 to look.sun_rotate_xyz of that sun, the
    direction that the layer authors and the read-back of every opened single pass checks. ValueError otherwise."""
    authored = _sky_authored(record, "single")
    rotate = authored.get(look.SUN_PATH, {}).get("xformOp:rotateXYZ")
    if not (isinstance(rotate, list) and len(rotate) == 3):
        raise ValueError(f"the single layer's record authors no xformOp:rotateXYZ of {look.SUN_PATH} (three numbers), "
                         "the fixed sun's direction that the read-back of every opened stage must prove")
    variety = record.get("variety")
    draw = variety.get("draw") if isinstance(variety, dict) else None
    sun = tuple(draw.get(name) if isinstance(draw, dict) else None for name in ("elevation", "azimuth"))
    if not all(_number(value) for value in sun):
        raise ValueError(f"the single layer's record names no fixed sun (its variety's draw elevation and azimuth as "
                         f"finite numbers, single_light.variety()'s), but {sun!r}")
    wanted = look.sun_rotate_xyz(*sun)
    if any(np.float32(found) != np.float32(want) for found, want in zip(rotate, wanted)):
        raise ValueError(f"the single layer's record authors the xformOp:rotateXYZ {rotate} at {look.SUN_PATH}, not "
                         f"{list(wanted)} of its fixed sun at elevation {sun[0]} and azimuth {sun[1]}")
    return {"elevation": sun[0], "azimuth": sun[1]}


def _single_authored(record: dict) -> dict:
    """The single record's "authored", once single_sun finds it with the fixed sun's direction."""
    single_sun(record)
    return _sky_authored(record, "single")


def _even_authored(record: dict) -> dict:
    for name, ok in (("sun_path", str), ("sky_path", str), ("white_file", str)):
        if not isinstance(record.get(name), ok):
            raise ValueError(f"the even layer's record holds no {name}")
    for name in ("sun_intensity", "dome_intensity"):
        if not _number(record.get(name)):
            raise ValueError(f"the even layer's record holds no {name} that is a finite number")
    return {record["sun_path"]: {"inputs:intensity": record["sun_intensity"]},
            record["sky_path"]: {"inputs:texture:file": record["white_file"],
                                 "inputs:intensity": record["dome_intensity"]}}


def _material_bindings(record: dict) -> dict:
    expect = record.get("expect")
    bindings = expect.get("bindings") if isinstance(expect, dict) else None
    if not (isinstance(bindings, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in bindings.items())):
        raise ValueError("the material layer's record holds no expect with bindings {mesh path: material path} "
                         "(mat_var.expect's)")
    return dict(bindings)


def _record_paths(name: str, record: dict) -> list:
    values = record.get("path_value")
    if not (isinstance(values, dict) and all(isinstance(path, str) for path in values)):
        raise ValueError(f"the {name} layer's record holds no path_value {{mesh path: value}}")
    return list(values)


def _record_hidden(name: str, record: dict) -> list:
    """The Xforms that a people or plain record says its layer hides ("hidden", as plain_site's record lists the
    models it hides); [] for a record without the field."""
    hidden = record.get("hidden", [])
    if not (isinstance(hidden, list) and all(isinstance(path, str) for path in hidden)):
        raise ValueError(f"the {name} layer's record holds a hidden that is not a list of prim paths")
    return list(hidden)


def _nosite_hidden(record: dict) -> list:
    """The kind scopes that the nosite layer's record says its layer hides ("hidden", nosite.write_layer's list of
    the browser's kind scopes; [] for a draw without site items); ValueError for a record without that list, since
    the record names no path_value and its hidden scopes are what the read-back proves."""
    hidden = record.get("hidden")
    if not (isinstance(hidden, list) and all(isinstance(path, str) for path in hidden)):
        raise ValueError("the nosite layer's record holds no hidden list of the scope paths that its layer hides "
                         "(nosite.write_layer's)")
    return list(hidden)


def record_expect(records: dict) -> dict:
    """What the overlay records of a pass (records: {overlay name: its record}) say of their layers, without the
    stage: "authored" ({prim: {attribute: value}}: the sky record's "authored", the single record's (which holds the
    fixed sun's xformOp:rotateXYZ, single_sun), or the even record's sun at sun_intensity and its dome reading
    white_file at dome_intensity), "bindings" (the material record's expect bindings, mat_var.expect's), "prims" (the
    sorted mesh paths of the people and plain records' path_value) and "hidden" (the Xforms and scopes that the
    people, plain and nosite records list as hidden, in that order; the nosite record names no path_value). Pure and
    pxr-free, so that main makes it before start(); ValueError naming the overlay for an unknown overlay name, two of
    the light layers sky, single and even together (LIGHTS) and a record without its fields."""
    unknown = sorted(name for name in records if name not in LAYERS)
    if unknown:
        raise ValueError(f"no overlay layer is named {paths.joined(unknown)}; the overlays are "
                         f"{paths.joined(list(LAYERS))}")
    lights = [name for name in LIGHTS if name in records]
    if len(lights) > 1:
        raise ValueError(f"a pass opens the {' and '.join(lights)} layers together, but they light the stage in turn")
    for name, record in records.items():
        if not isinstance(record, dict):
            raise ValueError(f"the {name} layer's record is not a JSON object")
    authored, bindings, prims, hidden = {}, {}, set(), []
    if "sky" in records:
        authored.update(_sky_authored(records["sky"]))
    if "single" in records:
        authored.update(_single_authored(records["single"]))
    if "even" in records:
        authored.update(_even_authored(records["even"]))
    if "material" in records:
        bindings.update(_material_bindings(records["material"]))
    for name in ("people", "plain"):
        if name in records:
            prims.update(_record_paths(name, records[name]))
            hidden += _record_hidden(name, records[name])
    if "nosite" in records:
        hidden += _nosite_hidden(records["nosite"])
    return {"authored": authored, "bindings": bindings, "prims": sorted(prims), "hidden": hidden}


def pass_light(records: dict, scene_draw: dict) -> dict | None:
    """The light that a colour pass's captures are lit by, which its raw meta names as "light" beside the draw's sun:
    {"elevation", "azimuth"} (degrees) from its overlays' records (records: {overlay name: its record}) and the plan
    draw's scene_draw: under the single layer its record's fixed sun (single_sun, whose direction the layer authors);
    under the even layer None, since its sun is off; otherwise the draw's sun (scene_draw's sun_elevation and
    sun_azimuth, which the stage's own DistantLight holds), as under the sky layer, which leaves the sun's direction to
    the stage, and without a light layer (the plain set). ValueError for a single record that single_sun refuses and a
    scene_draw without its sun as finite numbers."""
    if "even" in records:
        return None
    if "single" in records:
        return single_sun(records["single"])
    sun = tuple(scene_draw.get(name) if isinstance(scene_draw, dict) else None for name in render_frames.SUN_FIELDS)
    if not all(_number(value) for value in sun):
        raise ValueError(f"the plan draw's scene_draw names no sun elevation and azimuth as finite numbers ({sun!r})")
    return {"elevation": sun[0], "azimuth": sun[1]}


def expectations(built: dict, records: dict) -> dict:
    """What the read-back of a pass's open stage must find: the stage's own expectations as M3 checks them
    (render_frames.site_expect of the inset manifest's look and of site.json: "looks", "look", "visibility",
    "bindings"), the bindings updated by the material record's expect (mat_var.expect's "bindings") and the visibility
    by the Xforms and scopes that the people, plain and nosite records list as hidden ("invisible": the nosite layer's
    kind scopes, which site.json gives as inherited), and from the other records of records ({overlay name: its
    record}, the pass's overlays): "authored" ({prim: {attribute: value}}: the sky or single record's "authored", the
    single one with the fixed sun's xformOp:rotateXYZ, or the even record's sun at sun_intensity and its dome reading
    white_file at dome_intensity), "prims" (the sorted mesh paths of the people and plain records' path_value, which
    the open stage must hold) and "stage" (STAGE_METADATA). The records' part is record_expect's. Pure; ValueError
    naming the overlay for an unknown overlay name, two light layers together and a record without its fields, and
    site_expect's for a site.json without its own."""
    own = record_expect(records)
    expect = render_frames.site_expect(built["inset"]["content"].get("look"), built["site"]["content"])
    visibility, bindings = dict(expect["visibility"]), dict(expect["bindings"])
    bindings.update(own["bindings"])
    visibility.update((path, "invisible") for path in own["hidden"])
    return {**expect, "visibility": visibility, "bindings": bindings, "authored": own["authored"],
            "prims": own["prims"], "stage": dict(STAGE_METADATA)}


def _plain_value(value):
    """value read from a stage as plain Python: an Sdf.AssetPath as its authored path, a vector (Gf.Vec3f) as a list
    of floats, a number, str or bool as it is, None as None."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    path = getattr(value, "path", None)
    if isinstance(path, str):
        return path
    try:
        return [float(part) for part in value]
    except TypeError:
        return str(value)


def _same(found, wanted) -> bool:
    """True when the value read found is the value wanted: numbers equal once both are rounded to float32 (the layers
    author float attributes), lists element by element, a str equal or naming the same file."""
    if isinstance(wanted, bool) or isinstance(found, bool):
        return found is wanted
    if _number(wanted):
        return _number(found) and np.float32(found) == np.float32(wanted)
    if isinstance(wanted, list):
        return isinstance(found, list) and len(found) == len(wanted) and all(map(_same, found, wanted))
    if isinstance(wanted, str) and isinstance(found, str):
        return found == wanted or (os.path.isabs(wanted) and os.path.isabs(found) and os.path.normcase(
            os.path.normpath(found)) == os.path.normcase(os.path.normpath(wanted)))
    return False


def read_overlays(stage, expect: dict) -> dict:
    """The overlay read-back of an open stage against expectations' expect: {"authored": {prim: {attribute: the
    value read as plain Python, None when the prim or the attribute is missing or has no value}}, "prims": {path:
    whether the stage holds a defined prim there}, "stage": {key of expect["stage"]: the stage's metadata}}. Nothing is
    written into the stage or its layers; pxr's objects come from the stage given."""
    authored = {}
    for prim_path, attributes in expect["authored"].items():
        prim = stage.GetPrimAtPath(prim_path)
        values = {}
        for name in attributes:
            attr = prim.GetAttribute(name) if prim.IsValid() else None
            values[name] = _plain_value(attr.Get()) if attr is not None and attr.IsValid() and attr.HasValue() else None
        authored[prim_path] = values
    prims = {}
    for path in expect["prims"]:
        prim = stage.GetPrimAtPath(path)
        prims[path] = bool(prim.IsValid() and prim.IsDefined())
    return {"authored": authored, "prims": prims,
            "stage": {key: _plain_value(stage.GetMetadata(key)) for key in expect["stage"]}}


def overlay_difference(found: dict, expect: dict) -> str | None:
    """None when the overlay read-back found (read_overlays') is what expect asks; otherwise "the open stage's overlays
    read back other values than their records say: " and each difference (the first 20, then how many more): an
    attribute that reads another value, a prim that is missing, stage metadata that reads another value."""
    differ = []
    for prim_path, attributes in expect["authored"].items():
        for name, wanted in attributes.items():
            got = found["authored"].get(prim_path, {}).get(name)
            if not _same(got, wanted):
                differ.append(f"{prim_path} {name} reads {got!r}, not {wanted!r}")
    differ += [f"{path} is missing" for path in expect["prims"] if not found["prims"].get(path)]
    for key, wanted in expect["stage"].items():
        got = found["stage"].get(key)
        if not _same(got, wanted):
            differ.append(f"the stage's {key} reads {got!r}, not {wanted!r}")
    if not differ:
        return None
    more = f"; and {len(differ) - 20} more" if len(differ) > 20 else ""
    return "the open stage's overlays read back other values than their records say: " + "; ".join(differ[:20]) + more


def texture_files(expect: dict) -> list[str]:
    """The files that the overlays of expect (expectations') author as textures: the str values of the authored
    attributes whose name ends in ":file" (the dome's inputs:texture:file)."""
    return [value for attributes in expect["authored"].values() for name, value in attributes.items()
            if name.endswith(":file") and isinstance(value, str)]


def check_pass(item: dict, loaded: dict) -> tuple[list, dict, dict | None]:
    """(the overlay records of the pass item, in its order, its expectations and, in a colour pass, its light
    (pass_light; None in a label pass)), checked before the session's first open: the records come from loaded
    (overlay_records' of the item's draw), the overlay layers hold no sublayers (sublayers_of) and the textures that
    the records name are files. isaac_app.Refusal with the pass's first key for any refusal of these steps."""
    try:
        info = [loaded[name] for name, _ in item["overlays"]]
        for one in info:
            nested = sublayers_of(one["path"])
            if nested:
                raise ValueError(f"{one['path']} holds the sublayers {paths.joined(nested)}; an overlay layer holds "
                                 "none, so that the root layer alone orders the stack")
        records = {one["name"]: one["content"] for one in info}
        expect = expectations(item["built"], records)
        light = pass_light(records, item["built"]["plan_draw"]["scene_draw"]) if item["colour"] else None
        missing = [path for path in texture_files(expect) if not os.path.isfile(paths.check_allowed(path))]
        if missing:
            raise FileNotFoundError(f"its overlays name the texture files {paths.joined(missing)}, which are missing")
    except (ValueError, OSError) as error:
        key = item["frames"][0]["key"]
        raise isaac_app.Refusal(f"the {item['pass']} pass of {item['draw']}: {error}", key) from error
    return info, expect, light


def check_open(stage, expect: dict, sublayers: list, key: str) -> dict:
    """The read-back of a pass's open stage: render_frames.read_back against expect, the overlay read-back
    (read_overlays) and the root layer's sublayers as authored, joined into one record; isaac_app.Refusal with key (the
    pass's first frame) naming every difference (render_frames.read_back_difference, overlay_difference, sublayers
    other than sublayers)."""
    found = render_frames.read_back(stage, expect)
    overlays = read_overlays(stage, expect)
    stack = [str(path) for path in stage.GetRootLayer().subLayerPaths]
    differ = [text for text in (render_frames.read_back_difference(found, expect), overlay_difference(overlays, expect))
              if text is not None]
    if stack != list(sublayers):
        differ.append(f"the root layer's sublayers read {stack}, not {list(sublayers)}")
    if differ:
        raise isaac_app.Refusal("; ".join(differ), key)
    return {**found, **overlays, "sublayers": stack}


# ------------------------------------------------------------------------------------------------ inputs and outputs

def check_builds(plan: dict, job: dict) -> dict:
    """{draw: m5_paths.read_build's} of every draw of job, the job of the plan plan (_head's), made before start()
    (pxr-free): each draw's build.json exists and records the plan's draw record (Review Focus 1). These are the
    checks with which m5_stages.load_built begins, through the same function; load_built makes them again with the
    rest of its checks inside the session. ValueError naming the draw and the reason; nothing is written."""
    records = {d["key"]: d for d in plan["draws"]}
    return {entry["draw"]: m5_paths.read_build(job["dataset"], records[entry["draw"]]) for entry in job["draws"]}


def check_overlays(job: dict) -> dict:
    """{draw: overlay_records' of its overlay layers} of every draw of job, made before start() with the checks of the
    session's check_pass that need no pxr: each record is a JSON object and names its own layer with its sha256
    (overlay_records), and per pass its records give their part of the expectations (record_expect, the single
    record's fixed sun among it) and the texture files that they name are files. The sublayer check (sublayers_of)
    opens the layers with pxr's Sdf, which Isaac's python loads only after start(), so it stays in the session.
    FileNotFoundError or ValueError naming the draw (and the pass), PermissionError from the read guard; nothing is
    written."""
    plan = pass_plan(job["sets"], job["variants"])
    names = [name for name in LAYERS if any(name in overlays for _, overlays, _ in plan)]
    loaded = {}
    for entry in job["draws"]:
        draw = entry["draw"]
        loaded[draw] = overlay_records(draw, names)
        for name, overlays, _ in plan:
            try:
                own = record_expect({overlay: loaded[draw][overlay]["content"] for overlay in overlays})
            except ValueError as error:
                raise ValueError(f"the {name} pass of {draw}: {error}") from error
            missing = [path for path in texture_files(own) if not os.path.isfile(paths.check_allowed(path))]
            if missing:
                raise FileNotFoundError(f"the {name} pass of {draw}: its overlays name the texture files "
                                        f"{paths.joined(missing)}, which are missing")
    return loaded


def missing_layers(job: dict) -> list[str]:
    """"missing <path>" for each overlay layer or record of the job's passes that is not a file (pxr-free)."""
    plan = pass_plan(job["sets"], job["variants"])
    names = [name for name in LAYERS if any(name in overlays for _, overlays, _ in plan)]
    found = []
    for entry in job["draws"]:
        layers = layer_paths(entry["draw"])
        for name in names:
            found += [f"missing {path}" for path in (layers[name], layer_record(layers[name]))
                      if not os.path.isfile(paths.check_allowed(path))]
    return found


def existing_outputs(job: dict) -> list[str]:
    """"exists <path>" for each root layer and raw folder of the job that exists already (pxr-free): outputs are never
    overwritten."""
    found = []
    for entry in job["draws"]:
        for name, _, _ in pass_plan(job["sets"], job["variants"]):
            root = root_path(job["plan"], entry["draw"], name)
            found += [f"exists {root}"] if os.path.lexists(paths.check_allowed(root)) else []
            found += [f"exists {path}" for path in (raw_path(job["plan"], name, f["key"]) for f in entry["frames"])
                      if os.path.lexists(paths.check_allowed(path))]
    return found


def layer_problems(job: dict) -> list[str]:
    """"refused <what>: <why>" for each overlay layer of the job's passes that holds sublayers or cannot be opened,
    each record that is not a JSON object, each pass whose expectations (or, in a colour pass, whose light) its records
    cannot give and each texture file that they name and that is missing; missing layers and records are left to
    missing_layers. Needs pxr and the builds (the dry run, in the project environment)."""
    plan = pass_plan(job["sets"], job["variants"])
    names = [name for name in LAYERS if any(name in overlays for _, overlays, _ in plan)]
    found = []
    for entry in job["draws"]:
        draw, layers = entry["draw"], layer_paths(entry["draw"])
        records = {}
        for name in names:
            files = (layers[name], layer_record(layers[name]))
            if not all(os.path.isfile(paths.check_allowed(path)) for path in files):
                continue
            try:
                nested = sublayers_of(layers[name])
                if nested:
                    found.append(f"refused {layers[name]}: it holds the sublayers {paths.joined(nested)}")
                records[name] = overlay_records(draw, [name])[name]["content"]
            except (ValueError, FileNotFoundError) as error:
                found.append(f"refused {layers[name]}: {error}")
        for name, overlays, _ in plan:
            if all(overlay in records for overlay in overlays):
                try:
                    own = {overlay: records[overlay] for overlay in overlays}
                    expect = expectations(entry["built"], own)
                    if name in COLOUR_SETS:
                        pass_light(own, entry["built"]["plan_draw"]["scene_draw"])
                except ValueError as error:
                    found.append(f"refused the {name} pass of {draw}: {error}")
                    continue
                found += [f"refused the {name} pass of {draw}: its overlays name the missing texture file {path}"
                          for path in texture_files(expect) if not os.path.isfile(paths.check_allowed(path))]
    return found


# ------------------------------------------------------------------------------------------------ the session

def label_files(kept: dict, record: dict) -> dict:
    """{file name: bytes} of a label pass's frame (LABEL_FILES, in the order written): labels.npz (sem and inst ids
    uint32, depth float32), labels.json ({"semantic", "instance"} idToLabels) and pass.json (record) last. ValueError
    naming the array for another dtype."""
    arrays = {"sem": kept["sem"][0], "inst": kept["inst"][0], "depth": kept["depth"]}
    for name, kind in (("sem", np.uint32), ("inst", np.uint32), ("depth", np.float32)):
        if np.asarray(arrays[name]).dtype != kind:
            raise ValueError(f"{record.get('key')}: the {name} array is {np.asarray(arrays[name]).dtype}, not "
                             f"{np.dtype(kind)}")
    return {"labels.npz": paths.npz_bytes(**arrays),
            "labels.json": paths.json_bytes({"semantic": kept["sem"][1], "instance": kept["inst"][1]}),
            "pass.json": m5_paths.record_bytes(record)}


def nonfinite_pixels(hdr) -> int:
    """The number of pixels of an HDR capture whose red, green or blue is not a finite number."""
    return int(np.count_nonzero(~np.isfinite(np.asarray(hdr)[..., :3].astype(np.float32)).all(axis=-1)))


def capture_frame(opened: dict, record: dict, colour: bool, rgb: dict | None, previous: dict | None) -> dict:
    """One frame of a pass in the open stage opened (render_frames.open_draw's, with attach_rgb's rgb product in a
    colour pass): render_frames.pose_camera, SETTLE_CAPTURES settle captures (render_frames.capture_both in a colour
    pass, isaac_app.capture of the label product in a label pass), two render_frames.checked_capture calls, then the
    repeat rule (render_frames.repeat_difference of the inset pass, and in a colour pass render_frames.hdr_difference)
    and, when the pose differs from previous's ({"pose", "kept"} of the session's previous frame, None for the first),
    the stale rules (render_frames.is_stale and, when both captures hold HDR, render_frames.hdr_stale).
    isaac_app.Refusal with the frame's key when a rule fails. Returns {"kept", "readings", "settle" ({"captures",
    "labels"}: render_frames.settle_labels), "seconds" (from the pose to the end of the kept capture)} and in a colour
    pass "hdr_repeat" (render_frames.hdr_repeat)."""
    key = record["key"]
    usd = "inset" if colour else "flat"            # render_frames' pass names the products: both, or the label one
    step = time.perf_counter()
    render_frames.pose_camera(opened["camera"], record)
    settle = [render_frames.capture_both(opened, rgb) if colour else isaac_app.capture(opened["annotators"])
              for _ in range(render_frames.SETTLE_CAPTURES)]
    first, _ = render_frames.checked_capture(opened, rgb if colour else None, key, usd)
    kept, readings = render_frames.checked_capture(opened, rgb if colour else None, key, usd)
    seconds = isaac_app.seconds(step)
    difference = render_frames.repeat_difference(first, kept, "inset")
    if difference is None and colour:
        difference = render_frames.hdr_difference(first["hdr"], kept["hdr"])
    if difference is not None:
        raise isaac_app.Refusal(difference, key)
    if previous is not None and previous["pose"] != record["pose"]:
        if render_frames.is_stale(previous["kept"]["depth"], kept["depth"]):
            raise isaac_app.Refusal(render_frames.STALE, key)
        if colour and "hdr" in previous["kept"] and render_frames.hdr_stale(previous["kept"]["hdr"], kept["hdr"]):
            raise isaac_app.Refusal(render_frames.STALE_RGB, key)
    labels = render_frames.settle_labels(settle[0], kept, None if previous is None else previous["kept"])
    result = {"kept": kept, "readings": readings, "seconds": seconds,
              "settle": {"captures": render_frames.SETTLE_CAPTURES, "labels": labels}}
    if colour:
        result["hdr_repeat"] = render_frames.hdr_repeat(first["hdr"], kept["hdr"])
    return result


def _record_path(folder: str, stem: str) -> str:
    """folder/<stem>.json, or folder/<stem>-<n>.json with the first n from 1 whose file does not exist yet."""
    path, n = os.path.join(folder, f"{stem}.json"), 0
    while os.path.lexists(path):
        n += 1
        path = os.path.join(folder, f"{stem}-{n}.json")
    return path


def _finish(record: dict, began: float, frame_s: list) -> str:
    """Write the run record (m5_folder("records", RECORDS)/<plan>_<YYYYmmdd-HHMMSS>.json, never overwritten) with the
    frame and run seconds, append its LOG.md line and return its path."""
    record.update(frame_s=render_frames.frame_stats(frame_s) if frame_s else None, total_s=isaac_app.seconds(began))
    folder = m5_paths.m5_folder("records", RECORDS)
    paths.make_folder(folder)
    path = _record_path(folder, f"{record['plan']['name']}_{time.strftime('%Y%m%d-%H%M%S')}")
    paths.write_new(path, m5_paths.record_bytes(record))
    plan = f"plan {record['plan']['name']} (sha256 {record['plan']['sha256'][:16]}) of {record['dataset']}"
    raw = paths.posix(m5_paths.m5_folder("raw", record["plan"]["name"]))
    if record["stop"] is None:
        text = (f"M5's frame-list renderer (render_list.py) rendered {plan}: {len(record['draws'])} draws in "
                f"{len(record['passes'])} passes (sets {', '.join(record['sets'])}; variants "
                f"{', '.join(record['variants'])}), {record['frames']} frames written under {raw} in "
                f"{record['total_s']} s.")
    else:
        text = (f"M5's frame-list renderer (render_list.py) stopped on {plan} at {record['stop']['key']}: "
                f"{record['stop']['reason']}; {record['frames']} frames had been written under {raw}.")
    paths.log_line(f"{text} Run record {paths.shown(path)}.")
    return path


def run(app, job: dict) -> None:
    """Everything after start() (module docstring): every draw's overlay records (overlay_records) and every pass
    (check_pass) checked first; then the passes of job (passes(job)) in order, each from its root layer (root_layer,
    render_frames.open_draw) read back against its expectations (check_open), with the rgb product in a colour pass,
    and each frame captured (capture_frame) and written (label_files or render_frames.frame_files, through
    render_frames.write_frame), a colour frame's meta naming its pass's light (check_pass's) beside the sun; then the
    run record, its LOG.md line, the TIMINGS line and the summary. A failed check raises isaac_app.Refusal; the run
    record is written first, naming the stop. job is load_job's, with "began" (the time.perf_counter() before start)
    when main gives it."""
    began = time.perf_counter()
    rgb = render_frames.rgb_choice()
    isaac = render_frames.isaac_release()
    code = paths.code_hashes(*CODE_FILES)
    tools = render_frames.versions(isaac)
    launch = isaac_app.launch_config()
    items = passes(job)
    needed = [name for name in LAYERS if any(name in dict(item["overlays"]) for item in items)]
    record = {"format": RUN_FORMAT, "plan": {"name": job["plan"], "sha256": job["plan_sha256"]},
              "dataset": job["dataset"], "sets": list(job["sets"]), "variants": list(job["variants"]),
              "draws": [entry["draw"] for entry in job["draws"]],
              "start_s": isaac_app.seconds(job["began"]) if "began" in job else None, "passes": [], "frames": 0,
              "isaac": isaac, "rgb_product": rgb, "launch": launch, "code": code, "versions": tools, "stop": None}
    current, previous, frame_s = None, None, []
    try:
        loaded = {}                    # every draw's overlay records and every pass's expectations before any open
        for entry in job["draws"]:
            try:
                loaded[entry["draw"]] = overlay_records(entry["draw"], needed)
            except (ValueError, OSError) as error:
                raise isaac_app.Refusal(str(error), entry["frames"][0]["key"]) from error
        checked = [check_pass(item, loaded[item["draw"]]) for item in items]
        for item, (info, expect, light) in zip(items, checked):
            draw, built, first = item["draw"], item["built"], item["frames"][0]
            try:
                root = root_layer(item["root"], item["stage"], [one["path"] for one in info])
            except (ValueError, OSError) as error:
                raise isaac_app.Refusal(f"the {item['pass']} pass of {draw}: {error}", first["key"]) from error
            row = {"draw": draw, "pass": item["pass"]}
            record["passes"].append(row)
            if current is not None and "rgb" in current:   # released while its stage is open, as the label product
                row["rgb_release_s"] = render_frames.release(current["rgb"], {"hdr": current["hdr_annotator"]})
            current = render_frames.open_draw(app, root, built["scene_id"], first, {}, current)
            found = check_open(current["stage"], expect, item["sublayers"], first["key"])
            if item["colour"]:
                render_frames.attach_rgb(current, rgb, first)
            row.update({name: current[name] for name in TIMING_FIELDS if name in current})
            stage = built[item["flavour"]]
            shared = {"format": RAW_FORMAT, "plan": job["plan"], "plan_sha256": job["plan_sha256"],
                      "dataset": job["dataset"], "draw": draw, ("set" if item["colour"] else "pass"): item["pass"],
                      "flavour": item["flavour"],
                      "root": {"path": root, "sha256": paths.sha256(paths.read_bytes(root)),
                               "sublayers": item["sublayers"]},
                      "layers": [{field: one[field] for field in ("name", "path", "sha256", "record", "record_sha256")}
                                 for one in info],
                      "stage": {"usd": item["stage"], "usd_sha256": stage["usd_sha256"], "manifest": stage["path"],
                                "manifest_sha256": stage["sha256"]},
                      "build": {"path": built["build"]["path"], "sha256": built["build"]["sha256"]},
                      "read_back": found, "isaac": isaac["version"], "isaac_build": isaac["build"],
                      "instance_annotator": isaac_app.INSTANCE_ANNOTATOR, "code": code, "versions": tools}
            if item["colour"]:
                scene_draw = built["plan_draw"]["scene_draw"]
                shared.update(sun={name: scene_draw[name] for name in render_frames.SUN_FIELDS}, light=light,
                              calibration=built["inset"]["content"].get("calibration"))
            seconds = []
            for frame in item["frames"]:
                result = capture_frame(current, frame, item["colour"], rgb, previous)
                fields = {"key": frame["key"], **shared,
                          **{name: frame[name] for name in ("source", "kind", "t", "pose", "exposure")},
                          "settings": {"launch": launch, "after_reset": current["after_reset"], **result["readings"]},
                          "settle": result["settle"], "repeat_equal": True, "seconds": result["seconds"]}
                if item["colour"]:
                    hdr_npy = paths.npy_bytes(result["kept"]["hdr"])
                    fields.update(rgb_product=rgb, products=current["products"], hdr_sha256=paths.sha256(hdr_npy),
                                  hdr_repeat=result["hdr_repeat"],
                                  hdr_nonfinite=nonfinite_pixels(result["kept"]["hdr"]))
                    files = render_frames.frame_files("inset", result["kept"], fields, hdr_npy)
                else:
                    files = label_files(result["kept"], fields)
                render_frames.write_frame(raw_path(job["plan"], item["pass"], frame["key"]), files)
                previous = {"pose": frame["pose"], "kept": result["kept"]}
                seconds.append(result["seconds"])
                record["frames"] += 1
            row.update(frames=len(seconds), frame_s=render_frames.frame_stats(seconds))
            frame_s += seconds
    except BaseException as error:
        record["stop"] = {"key": getattr(error, "key", None),
                          "reason": getattr(error, "reason", None) or f"{type(error).__name__}: {error}"}
        _finish(record, began, frame_s)
        raise
    path = _finish(record, began, frame_s)
    isaac_app.say("TIMINGS " + json.dumps({"passes": record["passes"], "frames": record["frames"],
                                           "frame_s": record["frame_s"], "total_s": record["total_s"]}))
    isaac_app.say(f"rendered {record['frames']} frames in {len(record['passes'])} passes ({record['frames']} "
                  f"repeat-equal); run record {paths.shown(path)}")


# ------------------------------------------------------------------------------------------------ the command line

def _name(text: str) -> str:
    """--plan and --draws: a name that m5_paths.check_name accepts (argparse.ArgumentTypeError otherwise)."""
    try:
        return m5_paths.check_name(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """--plan NAME (required), --sets S [S ...] (of RENDER_SETS; m5_paths.SETS when not given), --variants V [V ...]
    (of m5_paths.VARIANTS; all of them when not given), --draws K [K ...] (the plan's draws to render, all by default)
    and --dry-run."""
    ap = argparse.ArgumentParser(description="Render the frames of a samedata plan in Isaac Sim 6.2 from M5's stages "
                                             "(the label passes of each variant and one colour pass per render set "
                                             "and variant) into D:/isaac/out/m5/raw/<plan>/<pass or set>/<key>/.")
    ap.add_argument("--plan", required=True, type=_name, help="a plan of work/out/samedata/plans, e.g. proto1213")
    ap.add_argument("--sets", nargs="+", choices=RENDER_SETS,
                    help="the render sets, in order (default m5_paths.SETS: varied single even; plain, a record, only "
                         "when named, with --variants site)")
    ap.add_argument("--variants", nargs="+", choices=m5_paths.VARIANTS,
                    help="with and without site content, in order (default m5_paths.VARIANTS: site nosite); the label "
                         "passes follow the variants")
    ap.add_argument("--draws", nargs="+", type=_name, help="only these draws of the plan, e.g. c040_d02")
    ap.add_argument("--dry-run", action="store_true", help="list the passes and check the inputs and outputs, in the "
                                                           "project environment, without Isaac Sim")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """The exit code (module docstring): the dry run's 0 or 1, or the session's (isaac_app.run_session: 0 only when run
    completes). sys.argv is cut to the script's name, since SimulationApp hands sys.argv to Kit. Under Kit's fast
    shutdown the session's finish() ends the process, so main returns the session's code only with a stand-in."""
    args = parse_args(argv)
    sys.argv = sys.argv[:1]
    sets = tuple(args.sets) if args.sets else m5_paths.SETS
    variants = tuple(args.variants) if args.variants else m5_paths.VARIANTS
    check_selection(sets, variants)            # before anything is read: the plain set has no no-site variant
    if args.dry_run:
        if importlib.util.find_spec("pxr") is None:        # found, not imported
            raise SystemExit("the dry run reads the builds and layers with usd-core: run it with the project's "
                             "python, not Isaac's (whose pxr loads only after start())")
        job = load_job(args.plan, sets, args.draws, variants)
        lines = dry_run(job)
        problems = missing_layers(job) + layer_problems(job) + existing_outputs(job)
        for line in lines + problems:
            print(line, flush=True)
        print(f"dry run of {args.plan}: " + (f"{len(problems)} problems" if problems else "ready"), flush=True)
        return 1 if problems else 0
    render_frames.rgb_choice()
    plan, head = _head(args.plan, sets, args.draws, variants)
    check_builds(plan, head)                   # Review Focus 1 before start(), as load_built begins
    missing = missing_layers(head)
    if missing:
        raise FileNotFoundError(f"{len(missing)} overlay layers or records are missing, the first {missing[0][8:]}; "
                                "m5_layers.py (M5 Task 20) writes them")
    check_overlays(head)                       # check_pass's checks that need no pxr
    existing = existing_outputs(head)
    if existing:
        raise FileExistsError(f"{len(existing)} outputs of the job exist, the first {existing[0][7:]}; "
                              f"{paths.rename_text(paths.posix(m5_paths.m5_folder('raw', args.plan)))} and "
                              f"{paths.rename_text(paths.posix(m5_paths.m5_folder('layers', ROOTS, args.plan)))}")
    render_frames.isaac_release()
    order = [(entry["draw"], [frame["key"] for frame in entry["frames"]]) for entry in head["draws"]]
    began = time.perf_counter()

    def session(app) -> None:
        isaac_app.say(f"STARTED after {isaac_app.seconds(began)} s")
        try:
            job = load_job(args.plan, sets, args.draws, variants)
        except (ValueError, OSError) as error:
            raise isaac_app.Refusal(f"the job of plan {args.plan}: {error}") from error
        if [(entry["draw"], [frame["key"] for frame in entry["frames"]]) for entry in job["draws"]] != order:
            raise isaac_app.Refusal(f"plan {args.plan}'s frames changed while Isaac Sim started")
        job["began"] = began
        run(app, job)

    return isaac_app.run_session(session, isaac_app.launch_config())


if __name__ == "__main__":
    sys.exit(main())
