"""Render the reference frames of a dataset in Isaac Sim 6.2, each from the stage of its scene draw: the raw frame
folders that encode.py reads.

    PYTHONIOENCODING=utf-8 D:/isaac/env/python.exe -B scripts/isaac/render_frames.py [--dataset gercekci-v2]
        [--usd inset|flat] [--variant carryover|full] [--draws c000_d00,c052_d09] [--keys c000_f0003,c052_f0048]
        [--limit N]

The records are those of work/out/isaac/m3/<dataset>/frames.json (paths.frames_json, frame_ref.py), in its order;
--draws keeps the records of the draws it names, --keys the records it names, and --limit N then keeps the first N. Each
record belongs to a scene draw, and each draw has a stage per flavour in
D:/isaac/out/m3/<variant>/stages/<dataset>/<draw>/<flavour>/ (draw_usd.py: stage.usdc, in the inset flavour dome.hdr, and
manifest.json, whose base entry names the base scene's manifest and USD file). The inset pass (--usd inset, the default)
renders the inset stages, which carry the draw's sun and sky, and writes
D:/isaac/out/m3/<variant>/raw/<dataset>/<key>/raw.npz (rgba, sem, inst and depth of the label product's kept capture),
hdr.npy (the rgb product's HdrColor of the same kept capture, float16 (H, W, 4)), labels.json ({"semantic", "instance"}:
the idToLabels maps of that capture) and meta.json last, which copies the frame's exposure from frames.json, the draw's
sun (SUN_FIELDS of its scene_draw) and the calibration from the draw manifest, and records the sha256 of hdr.npy, the
paths of both render products, the rgb product's settings read back, how the settle capture's labels compared (settle),
how the two compared HDR captures differed with the rule they were held to (hdr_repeat) and the stage's read-back
(read_back, M3 Task 18) (meta_record). The flat pass (--usd flat) renders the flat
stages, which have no tie inset, no panel inset and no light, and writes depth_flat.npy and flat.json last, which
records the stage's read-back too. Each pass
owns its files and ignores the other pass's; encode.py encodes a key once both passes have finished it. Every file is
built as bytes (paths.npz_bytes, paths.npy_bytes and paths.json_bytes) and created new with paths.write_new in the key
folder, which paths.make_folder makes; nothing else is written under the dataset's raw folder, because encode counts
every sub-folder there.

Before start() the script checks, and stops with SystemExit on: the arguments, after which sys.argv is cut to the
script's name, since SimulationApp hands sys.argv to Kit; in the inset pass isaac_app.RGB_PRODUCT (rgb_choice: an
option of isaac_app.RGB_OPTIONS with one of its subframe counts); frames.json (its dataset and scene, every key and
draw a plain folder name, each key once, the records of a draw next to each other, each record's exposure a finite
number above 0); the dataset (frame_ref.confirm_base_dataset: a base dataset of the scene without a replay) and the
sha256 of its config.json, which must be frames.json's config_sha256; the stage of the pass's flavour of each selected
draw (load_stage): its manifest names the dataset, the draw and the flavour and the stage file of its folder, its
scene_draw holds the sun as numbers, and the stage is stale, which stops the run with the draw and the instruction to
rename the draw's stage folder (paths.rename_text), unless (_stale) the stage file has the manifest's usd_sha256, the
manifest's code hashes equal today's files, the manifest records a calibration, its scene_draw equals that of every
frames.json record of the draw, its base entry names a base manifest of the scene with the given sha256 whose code
hashes equal today's files too and the base USD file of the flavour that this base manifest names with the given
sha256, the textures.json that the draw manifest and the base manifest each record still has the recorded sha256, and,
in the inset flavour, the draw manifest's dome texture is the dome.hdr beside its stage file with the recorded sha256
(draw_usd.py, M2 Task 13), and from M3 (Task 18, _site_stale) the manifest's look is one of LOOKS, its site entry
names the site manifest (site.json) and the site layer (site.usdc) with the sha256 that both files still have,
site.json names today's code hashes and the manifest's look in its settings, and the pbr.json that the base manifest
and site.json name is one file with that sha256 whose code hashes are today's files; site.json holds what the read-back
needs (site_expect); the installed isaacsim version; and the state of every selected key's folder (key_state). A
change of look.CALIBRATION changes look.py, whose hash both manifests record, so the script never imports look. A key
is new when none of the pass's files exists and skipped when all of them exist and the pass's json holds the key, the
draw, the stage's usd_sha256, the draw manifest's sha256 (manifest_sha256) and today's code hashes (CODE_FILES);
anything else stops the run with the key and the instruction to rename the dataset's raw folder. When no key is new,
the script prints the summary and exits 0 without starting Isaac Sim. Before start() it imports only standard modules,
numpy, paths, isaac_app and frame_ref (ruling R3).

The session (render) runs in isaac_app.run_session, which sets TMP and TEMP to D:/isaac/tmp before start(). The draws
with new keys are rendered in frames.json's order, each from its own stage through open_draw, the sequence that
probe_states.py shares: it first releases the earlier draw's render product (release: its annotators are detached and
the product destroyed), then opens the stage with isaacsim's open_stage on Kit's USD context (open_scene: its root layer
must be at the stage file and /World's cmp:sceneId the base manifest's), makes one app.update() and
app.reset_render_settings() and stops unless /rtx/post/aa/op then reads 0, defines the camera /World/Cam posed at the
draw's first new record, calls isaac_app.attach_annotators, which makes a new render product and turns post
anti-aliasing off on it, and makes three warm-up captures. The inset pass adds the rgb product of M2 Task 14, as the
look probe (probe_look.py) does: the earlier draw's rgb product is released before open_draw, and after it attach_rgb
makes the rgb product of rgb_choice's option on the same camera (isaac_app.attach_rgb_product, beside the label
product), fixes the camera's exposure (isaac_app.set_fixed_exposure) and makes three warm-up captures of both
products. After each open_draw, render() reads the open stage back (read_back, M3 Task 18): the composed selection of
the look variant set of /World/Looks, the computed visibility of the site's group and kind scopes and the material bound
to each slab mesh of site.json's dirt record; a reading that is not the manifest's look and site.json's settings
(site_expect, read_back_difference) stops the run with the draw's first new key, and meta.json and flat.json record it.
Then, per new record of the draw: the pose, whose world transform must equal camera.usd_camera_matrix within
MATRIX_TOL; in the inset pass SETTLE_CAPTURES settle captures of both products (capture_both, without a read-back),
which are neither kept nor compared, because from the second draw of an inset session on the label product's first
capture after a camera move shows the previous pose while the rgb product shows the new one (M2 Task 14's diagnosis,
D:/isaac/out/m2/settle_probe_run_1.log; the flat pass, without the rgb product, takes none); and two compared captures
(checked_capture), each immediately after isaac_app.require_render_settings and, in the inset pass,
isaac_app.require_rgb_settings. A capture of the flat pass is isaac_app.capture of the label product; a capture of the
inset pass is isaac_app.capture_products of both products at rgb_choice's subframe count, with its option's reset of
the DLSS history and of the renderers' accumulation before the step (capture_both), so that the rgb product's light
does not build on the frames before. The two compared captures must be equal as bytes (inset pass: semantic ids,
instance ids and depth, and both idToLabels maps; flat pass: depth), and in the inset pass their HDR must be close
(hdr_difference). The HDR of one pose repeats only within a tolerance on the draw stages, numpy.isclose's HDR_RTOL and
HDR_ATOL over red, green and blue, and the path tracer leaves rare outlier pixels beyond it, so two HDR captures are
close when at most HDR_OUTLIER_SHARE of the image's pixels lie outside that tolerance (hdr_close), while a lag, which
shows another view, changes a large share of them; a difference that is not a finite number stops the run whatever the
share. meta.json records how the first settle capture's labels compared (settle, settle_labels: "kept", "previous" or
"other"; no value stops the run) and, of the two compared HDR captures, the pixels that differ, the largest absolute
difference and the pixels outside the tolerance (hdr_repeat). The kept (second) capture's depth must differ from the
previous record's as bytes, and in the inset pass its HDR must not be close to the previous record's by the same rule
(hdr_stale), or the frame is stale. The kept capture gives the record's labels, depth and HDR. The script
authors no light: the stages carry the scene as draw_usd.py wrote it, the inset stages with their sun and sky. The
camera goes into the open stage's root layer. The session layer holds the render products, which Replicator defines
there, and their settings: the label product's post anti-aliasing (op "none" and limitedOps False,
isaac_app.attach_annotators) and the rgb product's option (isaac_app.attach_rgb_product), with the camera's fixed
exposure (isaac_app.set_fixed_exposure); the script writes nothing else into it. The stages and their layers are never
saved: Kit writes render product settings into the open stage's root layer.

Printed lines, through isaac_app.say: "STARTED after <s> s", "TIMINGS {json}" (per draw the seconds of the release, the
open, the attach and the warm-ups, in the inset pass also those of the rgb product's release, attach and warm-ups) and
the summary "rendered N frames (N repeat-equal)", with ", K skipped" when K keys were skipped. A failed check after
start() raises isaac_app.Refusal, which prints "STOP <key>: <reason>" and finishes with exit code 1. The key is the
record that the check belongs to: the record being rendered, and for the checks of a stage's open (the anti-aliasing
setting after the reset, the warm-up pose, the read-back and the rgb product's path) the first new record of the draw,
so that the first STOP line of a run names a key too. Only a stage that open_stage cannot open, or that is not the
stage file or not of the base scene, prints "STOP: <reason>", whose reason names the stage file. Any other Python
exception, a RuntimeError of pxr included, prints its traceback and finishes with exit code 1; only a complete run
finishes with 0. SystemExit is never raised after start(), because Kit's fast shutdown would swallow its message and
exit with status 0.

The isaacsim package's VERSION file is read with open(): it lies in the Isaac environment, outside the places of
paths.check_allowed, and holds no project data. Every other file is read and written through the guards of paths.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import sys
import time

import numpy as np

import frame_ref
import isaac_app
import paths

ISAAC_VERSION = "6.2.0.0"
# render_frames.py and every scripts/isaac module that it imports, directly or through another module
CODE_FILES = ("render_frames.py", "isaac_app.py", "frame_ref.py", "camera.py", "paths.py")
# each pass (named by the flavour of its stages): its files in the order written, the json, which encode and key_state
# read, last
PASSES = {"inset": ("raw.npz", "hdr.npy", "labels.json", "meta.json"), "flat": ("depth_flat.npy", "flat.json")}
FILES = PASSES["inset"] + PASSES["flat"]       # the six names a key folder may hold
STAGE_NAME, MANIFEST_NAME, DOME_NAME = "stage.usdc", "manifest.json", "dome.hdr"
# the base manifest's keys of each flavour's base USD file and of its sha256 (draw_usd.py sublayers the inset stage on
# the base's scene.usdc and the flat stage on its scene_flat.usdc)
BASE_USD = {"inset": ("usd", "usd_sha256"), "flat": ("usd_flat", "usd_flat_sha256")}
# the fields of a draw manifest's scene_draw that name the draw's sun, which meta.json copies (encode.SUN_FIELDS)
SUN_FIELDS = ("sun_elevation", "sun_azimuth")
WORLD_PATH, CAMERA_PATH = "/World", "/World/Cam"
RESOLUTION = (1920, 1080)
WARM_UP_CAPTURES = 3                           # per draw, of the label product and, in the inset pass, of both products
# per record of the inset pass, the captures of both products after the pose that are neither kept nor compared: from
# the second draw of an inset session on, the label product's first capture after a camera move shows the previous
# pose (M2 Task 14's diagnosis, D:/isaac/out/m2/settle_probe_run_1.log), while the rgb product shows the new one
SETTLE_CAPTURES = 1
# how the first settle capture's labels compared (meta.json's settle.labels, settle_labels): with the kept capture's,
# with the previous record's kept capture in this run, or neither (compare.SETTLE_LABELS)
SETTLE_LABELS = ("kept", "previous", "other")
# numpy.isclose's tolerances for two HDR captures, over red, green and blue: on the draw stages the HDR of one pose
# repeats within 0.000732, not bit for bit (the same diagnosis)
HDR_RTOL, HDR_ATOL = 0.01, 0.002
# the share of an image's pixels that may lie outside that tolerance in two HDR captures that are close (hdr_close;
# 207 of 1920 x 1080): the path tracer leaves rare outlier pixels beyond it in two captures of one pose (the full run
# of D:/isaac/out/m2/render_run_3.log stopped on 1 of 2073600 pixels, by 0.0164), while a lag shows another view and
# changes a large share of the pixels
HDR_OUTLIER_SHARE = 0.0001
MATRIX_TOL = 1e-9                              # the camera's world transform against camera.usd_camera_matrix
# scene_usd.LOOKS: the values of the look variant set of /World/Looks, one of which a stage manifest's "look" names (M3)
LOOKS = ("browser", "realistic")
STALE = "the frame equals the previous one"
STALE_RGB = "the rgb product's HDR is close to the previous frame's"


def frames_path(dataset: str, milestone: str = paths.MILESTONE) -> str:
    """The milestone's frame list of the dataset, paths.frames_json(dataset, milestone) (OUT_DIR/<milestone>/<dataset>/
    frames.json, read at call time)."""
    return paths.frames_json(dataset, milestone)


def raw_folder(dataset: str, variant, milestone: str = paths.MILESTONE) -> str:
    """The dataset's raw frame folder of the variant, paths.run_folder("raw", dataset, variant, milestone) (read at call
    time): one sub-folder per key."""
    return paths.run_folder("raw", dataset, variant, milestone)


def stage_folder(dataset: str, draw: str, flavour: str | None = None, variant=None,
                 milestone: str = paths.MILESTONE) -> str:
    """The folder of a draw's stages, paths.run_folder("stages", dataset, variant, milestone)/<draw>, or of its stage
    of flavour (a variant is needed from M3 on, paths.run_folder)."""
    folder = f"{paths.run_folder('stages', dataset, variant, milestone)}/{draw}"
    return folder if flavour is None else f"{folder}/{flavour}"


def summary(rendered: int, skipped: int) -> str:
    """The summary line: "rendered N frames (N repeat-equal)", and ", K skipped" when K is not 0."""
    return f"rendered {rendered} frames ({rendered} repeat-equal)" + (f", {skipped} skipped" if skipped else "")


def frame_stats(seconds: list) -> dict:
    """{"min", "mean", "max"} of the seconds per frame, the mean rounded to 0.01."""
    return {"min": min(seconds), "mean": round(sum(seconds) / len(seconds), 2), "max": max(seconds)}


def _limit(text: str) -> int:
    """--limit's value: a whole number of at least 1; argparse.ArgumentTypeError otherwise."""
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if n < 1:
        raise argparse.ArgumentTypeError(f"{n} is less than 1")
    return n


def _number(value) -> bool:
    """True when value is a finite JSON number (int or float, not bool)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def rgb_choice() -> dict:
    """The rgb product that the inset pass renders, {"option": name, "rt_subframes": n, "settings":
    isaac_app.RGB_OPTIONS[name]}, of isaac_app.RGB_PRODUCT; SystemExit when it is unset or names no option of
    isaac_app.RGB_OPTIONS or a subframe count that its option does not have."""
    chosen = isaac_app.RGB_PRODUCT
    option = isaac_app.RGB_OPTIONS.get(chosen.get("option")) if isinstance(chosen, dict) else None
    if option is None or chosen.get("rt_subframes") not in option["rt_subframes"]:
        raise SystemExit(f"isaac_app.RGB_PRODUCT {chosen!r} names no option of isaac_app.RGB_OPTIONS with one of its "
                         "subframe counts; the inset pass renders its rgb product with it")
    return {"option": chosen["option"], "rt_subframes": chosen["rt_subframes"], "settings": option}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The options --dataset (default gercekci-v2, through paths.folder_name), --variant (paths.VARIANTS, default
    carryover), --usd inset|flat (default inset), --draws and --keys (comma separated) and --limit N (N >= 1);
    argparse stops with exit status 2 on a refused value."""
    ap = argparse.ArgumentParser(description="Render the reference frames of a dataset in Isaac Sim 6.2, each from "
                                             "the stage of its scene draw, as the raw frame folders "
                                             "D:/isaac/out/m3/<variant>/raw/<dataset>/<key>/ that encode.py reads.")
    ap.add_argument("--dataset", default="gercekci-v2", type=lambda text: paths.folder_name(text, "dataset"),
                    help="the dataset of work/out/isaac/m3/<dataset>/frames.json, e.g. gercekci-v2")
    ap.add_argument("--variant", default=paths.VARIANTS[0], choices=paths.VARIANTS,
                    help="the render variant whose stages are read and whose raw folders are written")
    ap.add_argument("--usd", default="inset", choices=tuple(PASSES),
                    help="inset: labels, rgb and depth from the inset stages; flat: depth from the flat stages")
    ap.add_argument("--draws", help="render only the records of these draws, comma separated, e.g. c000_d00,c052_d09")
    ap.add_argument("--keys", help="render only these keys of frames.json, comma separated, e.g. c000_f0003,c052_f0048")
    ap.add_argument("--limit", type=_limit, help="render only the first N selected records (N >= 1)")
    return ap.parse_args(argv)


def check_frames(frames, dataset: str) -> None:
    """SystemExit unless frames.json's content is a dict with a list "frames" of records, each with a str "key", a str
    "draw", a dict "pose", a dict "scene_draw" and an "exposure" that is a finite number above 0 (meta.json copies it),
    names the dataset dataset and the scene paths.SCENE_ID, and its keys and draws are plain folder names
    (paths.is_plain: "../x", a path or "" would leave the raw or stage folder), each key named once, with the records of
    a draw next to each other."""
    if not isinstance(frames, dict) or not isinstance(frames.get("frames"), list):
        raise SystemExit("frames.json holds no list of frames")
    if frames.get("dataset") != dataset:
        raise SystemExit(f"frames.json names the dataset {frames.get('dataset')!r}, not {dataset!r}")
    if frames.get("scene") != paths.SCENE_ID:
        raise SystemExit(f"frames.json names the scene {frames.get('scene')!r}, not {paths.SCENE_ID!r}")
    records = frames["frames"]
    if not all(isinstance(r, dict) and isinstance(r.get("key"), str) and isinstance(r.get("draw"), str)
               and isinstance(r.get("pose"), dict) and isinstance(r.get("scene_draw"), dict) for r in records):
        raise SystemExit("frames.json holds a record without a key, a draw, a pose or a scene_draw")
    if not all(_number(r.get("exposure")) and r["exposure"] > 0 for r in records):
        raise SystemExit("frames.json holds a record without an exposure that is a finite number above 0")
    names = list(dict.fromkeys(name for r in records for name in (r["key"], r["draw"])))
    bad = [name for name in names if not paths.is_plain(name)]
    if bad:
        raise SystemExit("frames.json names keys or draws that are not plain folder names: "
                         + ", ".join(map(repr, bad)))
    keys = [r["key"] for r in records]
    if len(set(keys)) != len(keys):
        raise SystemExit("frames.json names a key twice")
    runs = [draw for i, draw in enumerate(r["draw"] for r in records) if i == 0 or records[i - 1]["draw"] != draw]
    apart = sorted({draw for draw in runs if runs.count(draw) > 1})
    if apart:
        raise SystemExit(f"frames.json lists the records of the draws {', '.join(apart)} apart")


def load_frames(dataset: str) -> tuple[dict, str]:
    """(frames.json of the dataset (frames_path), the sha256 of the bytes it was decoded from), after check_frames,
    once frame_ref.confirm_base_dataset has accepted the dataset (a replay dataset, the twin scene or another scene
    stops the run) and the sha256 of its config.json is frames.json's config_sha256. frames.json is read once
    (paths.read_bytes), so that the sha256 that meta.json and flat.json record is that of the list the run used (M3
    Task 16, pipeline-1). SystemExit for each refusal, and for a missing or invalid frames.json or config.json."""
    path = frames_path(dataset)
    try:
        listed = paths.read_bytes(path)
        frames = paths.decode_json(listed, paths.shown(path))
    except FileNotFoundError:
        raise SystemExit(f"no frames.json: {paths.shown(path)}") from None
    except ValueError as error:
        raise SystemExit(str(error)) from None
    check_frames(frames, dataset)
    folder = os.path.join(paths.DATASETS_DIR, dataset)
    config = os.path.join(folder, "config.json")
    try:
        frame_ref.confirm_base_dataset(folder)
        data = paths.read_bytes(config)
    except FileNotFoundError:
        raise SystemExit(f"no config.json of the dataset {dataset}: {paths.shown(config)}") from None
    except (PermissionError, ValueError) as error:
        raise SystemExit(str(error)) from None
    digest = paths.sha256(data)
    if digest != frames.get("config_sha256"):
        raise SystemExit(f"{dataset}: config.json has the sha256 {digest}, not frames.json's config_sha256 "
                         f"{frames.get('config_sha256')!r}; the list was made from another config.json")
    return frames, paths.sha256(listed)


def select_records(records: list, draws: str | None, keys: str | None, limit: int | None) -> list:
    """The records to render, in frames.json's order: those of the draws that --draws names and those whose key --keys
    names (comma separated; all records when None), then the first limit of them (all when limit is None). SystemExit
    naming each draw or key of the options that frames.json lacks (an empty name or one with spaces included), when
    the options select no record and for a limit under 1."""
    if limit is not None and limit < 1:
        raise SystemExit(f"--limit {limit}: N must be at least 1")
    chosen = list(records)
    for option, field, given in (("--draws", "draw", draws), ("--keys", "key", keys)):
        if given is None:
            continue
        wanted = given.split(",")
        known = {r[field] for r in records}
        unknown = [name for name in wanted if name not in known]
        if unknown:
            raise SystemExit(f"{option} names {field}s that frames.json lacks: {', '.join(map(repr, unknown))}")
        chosen = [r for r in chosen if r[field] in wanted]
    if not chosen:
        raise SystemExit(f"no record of frames.json is selected (--draws {draws}, --keys {keys})")
    return chosen if limit is None else chosen[:limit]


def group_by_draw(records: list) -> list[tuple[str, list]]:
    """[(draw, its records)] in the order of the records' first appearance, each draw's records in their order;
    check_frames keeps the records of a draw next to each other, so the groups follow frames.json's order."""
    groups: dict[str, list] = {}
    for record in records:
        groups.setdefault(record["draw"], []).append(record)
    return list(groups.items())


def _same_file(a, b: str) -> bool:
    """True when a is a str that names the file b (os.path.normcase of both absolute paths)."""
    return isinstance(a, str) and os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _sha256_of(path: str) -> str | None:
    """The hex sha256 of the file's bytes, read through paths.read_bytes; None when the file is missing."""
    try:
        return paths.sha256(paths.read_bytes(path))
    except FileNotFoundError:
        return None


def _base(path: str, bases: dict) -> dict:
    """The base manifest at path, read once per run into bases (keyed by its normalised path): {"sha256" (None when
    the file is missing), "content" (None when missing or not a JSON object), "usd": {} (the sha256 of its USD
    files, filled by _stale)}."""
    key = os.path.normcase(os.path.abspath(path))
    if key not in bases:
        try:
            data = paths.read_bytes(path)
        except FileNotFoundError:
            bases[key] = {"sha256": None, "content": None, "usd": {}}
        else:
            try:
                content = paths.decode_json(data, path)
            except ValueError:                 # not valid JSON
                content = None
            bases[key] = {"sha256": paths.sha256(data), "content": content if isinstance(content, dict) else None,
                          "usd": {}}
    return bases[key]


def _other_code(code) -> str | None:
    """Why a manifest's code entry code is not today's, or None when it is: no code hashes, or the names whose hash
    differs from today's file (paths.code_hashes), each with both hashes."""
    if not (isinstance(code, dict) and code):
        return "records no code hashes"
    try:
        today = paths.code_hashes(*code)
    except FileNotFoundError:
        today = {}
    changed = [name for name in code if today.get(name) != code[name]]
    if changed:
        return "names other code than today's: " + ", ".join(
            f"{name} {code[name]} (today {today.get(name)})" for name in changed)
    return None


def _other_file(entry, what: str, path: str | None = None) -> str | None:
    """Why a manifest's entry {"path", "sha256"} of the file what is not current, or None when it is: no such entry,
    another file than path (when path is given, compared after normalising), or a file that is missing or has another
    sha256 now."""
    if not (isinstance(entry, dict) and isinstance(entry.get("path"), str) and isinstance(entry.get("sha256"), str)):
        return f"records no {what} with its sha256"
    if path is not None and not _same_file(entry["path"], path):
        return f"names the {what} {entry['path']}, not {path}"
    found = _sha256_of(entry["path"])
    if found != entry["sha256"]:
        return (f"names the {what} {entry['path']} with the sha256 {entry['sha256']}, but the file "
                + ("is missing" if found is None else f"has the sha256 {found}"))
    return None


def _stale(manifest: dict, stage: str, flavour: str, records: list, bases: dict) -> str | None:
    """Why the stage of manifest (a draw manifest of flavour, its stage file at stage) is stale, or None when it is
    current: the stage file's sha256, the manifest's code hashes against today's files (_other_code), its recorded
    calibration, its scene_draw against that of each frames.json record of the draw (records), its base entry (the base
    manifest's sha256 and scene, its code hashes against today's files, and the base USD file of the flavour: the base
    manifest's own path for it, compared after normalising, and its sha256), the textures.json of the draw manifest
    and of the base manifest (_other_file), and in the inset flavour the dome texture, which must be the dome.hdr
    beside the stage file."""
    found = _sha256_of(stage)
    if found is None:
        return f"its stage file {stage} is missing"
    if found != manifest.get("usd_sha256"):
        return f"its stage file has the sha256 {found}, not the manifest's usd_sha256 {manifest.get('usd_sha256')!r}"
    reason = _other_code(manifest.get("code"))
    if reason is not None:
        return f"its manifest {reason}"
    if not isinstance(manifest.get("calibration"), dict):
        return "its manifest records no calibration"
    if any(record["scene_draw"] != manifest.get("scene_draw") for record in records):
        return "its manifest's scene_draw is not that of the draw's records in frames.json"
    entry = manifest.get("base")
    if not (isinstance(entry, dict) and all(isinstance(entry.get(k), str) for k in
                                            ("manifest", "manifest_sha256", "usd", "usd_sha256"))):
        return "its manifest names no base manifest and base USD file with their sha256"
    base = _base(entry["manifest"], bases)
    if base["sha256"] != entry["manifest_sha256"]:
        return (f"its base manifest {entry['manifest']} has the sha256 {base['sha256']}, not the "
                f"{entry['manifest_sha256']} that the stage was written over")
    content = base["content"]
    if content is None or content.get("scene_id") != paths.SCENE_ID:
        return f"its base manifest {entry['manifest']} is not a manifest of the scene {paths.SCENE_ID}"
    reason = _other_code(content.get("code"))
    if reason is not None:
        return f"its base manifest {entry['manifest']} {reason}"
    usd_key, sha_key = BASE_USD[flavour]
    if not _same_file(content.get(usd_key), entry["usd"]) or content.get(sha_key) != entry["usd_sha256"]:
        return (f"its base USD file {entry['usd']} with the sha256 {entry['usd_sha256']} is not the base manifest's "
                f"{usd_key} {content.get(usd_key)!r} with the sha256 {content.get(sha_key)!r}")
    if entry["usd"] not in base["usd"]:
        base["usd"][entry["usd"]] = _sha256_of(entry["usd"])
    if base["usd"][entry["usd"]] != entry["usd_sha256"]:
        return f"its base USD file {entry['usd']} has the sha256 {base['usd'][entry['usd']]}, not {entry['usd_sha256']}"
    for owner, record in (("its manifest", manifest), (f"its base manifest {entry['manifest']}", content)):
        reason = _other_file(record.get("textures"), "textures.json")
        if reason is not None:
            return f"{owner} {reason}"
    if flavour == "inset":
        reason = _other_file(manifest.get("dome"), "dome texture", f"{os.path.dirname(stage)}/{DOME_NAME}")
        if reason is not None:
            return f"its manifest {reason}"
    return _site_stale(manifest, entry["manifest"], content, bases)


def _site_stale(manifest: dict, base_path: str, base: dict, bases: dict) -> str | None:
    """Why the site content of the stage of manifest (a draw manifest) is stale, or None when it is current (M3 Task
    18): the manifest's look is one of LOOKS; its site entry names site.json (the site manifest, read once per run into
    bases, as _base reads a base manifest) and site.usdc (the site layer) with the sha256 that both files still have;
    site.json is a JSON object that names today's code hashes (_other_code) and, in its settings, the manifest's look;
    and the pbr.json of the realistic look, which the base manifest at base_path (its content base) and site.json each
    name with its sha256 (_other_file), is one file whose code hashes are today's files."""
    look = manifest.get("look")
    if look not in LOOKS:
        return f"its manifest names the look {look!r}, which is not a look of the stages ({paths.joined(list(LOOKS))})"
    entry = manifest.get("site")
    if not (isinstance(entry, dict) and all(isinstance(entry.get(k), str) for k in
                                            ("manifest", "manifest_sha256", "usd", "usd_sha256"))):
        return "its manifest names no site manifest and site layer with their sha256"
    site = _base(entry["manifest"], bases)
    if site["sha256"] != entry["manifest_sha256"]:
        return (f"its site manifest {entry['manifest']} has the sha256 {site['sha256']}, not the "
                f"{entry['manifest_sha256']} that the stage was written over")
    content = site["content"]
    if content is None:
        return f"its site manifest {entry['manifest']} is not a JSON object"
    reason = _other_file({"path": entry["usd"], "sha256": entry["usd_sha256"]}, "site layer")
    if reason is not None:
        return f"its manifest {reason}"
    reason = _other_code(content.get("code"))
    if reason is not None:
        return f"its site manifest {entry['manifest']} {reason}"
    settings = content.get("settings")
    found = settings.get("look") if isinstance(settings, dict) else None
    if found != look:
        return (f"its site manifest {entry['manifest']} names the look {found!r} in its settings, not the manifest's "
                f"{look!r}")
    pbr = []
    owners = ((f"its base manifest {base_path}", base), (f"its site manifest {entry['manifest']}", content))
    for owner, record in owners:
        reason = _other_file(record.get("pbr"), "pbr.json")
        if reason is not None:
            return f"{owner} {reason}"
        pbr.append(record["pbr"])
    if not _same_file(pbr[1]["path"], pbr[0]["path"]) or pbr[1]["sha256"] != pbr[0]["sha256"]:
        return (f"its site manifest {entry['manifest']} names the pbr.json {pbr[1]['path']} with the sha256 "
                f"{pbr[1]['sha256']}, not its base manifest's {pbr[0]['path']} with the sha256 {pbr[0]['sha256']}")
    table = _base(pbr[0]["path"], bases)["content"]
    reason = _other_code(table.get("code") if table is not None else None)
    if reason is not None:
        return f"its pbr.json {pbr[0]['path']} {reason}"
    return None


def site_expect(look: str, site) -> dict:
    """What the read-back of a stage must find (M3 Task 18), from its manifest's look and its site.json site:
    {"looks": {"path", "set"} (site.json's looks: the prim and the variant set), "look", "visibility": {scope path:
    "inherited" or "invisible"}, "bindings": {slab mesh path: material path}}. A kind scope with a path (a kind with
    items) must compute "inherited" when its group and the kind are on, else "invisible"; a group that is on and has a
    kind with items must compute "inherited", while a group that is off carries no rule of its own (site_usd.py never
    hides a group scope; it hides the group's kinds); each slab mesh of the dirt record must bind its "on" material when
    the settings lay the dirt, else its "off" material. ValueError when site does not hold these fields in site_usd.py's
    form."""
    if not isinstance(site, dict):
        raise ValueError("it is not a JSON object")
    looks, groups, dirt, settings = site.get("looks"), site.get("groups"), site.get("dirt"), site.get("settings")
    meshes = dirt.get("meshes") if isinstance(dirt, dict) else None
    laid = settings.get("dirt") if isinstance(settings, dict) else None
    if not (isinstance(looks, dict) and isinstance(looks.get("path"), str) and isinstance(looks.get("set"), str)):
        raise ValueError("it names no looks prim and variant set")
    if not (isinstance(meshes, dict) and all(
            isinstance(entry, dict) and isinstance(entry.get("off"), str) and isinstance(entry.get("on"), str)
            for entry in meshes.values())):
        raise ValueError("its dirt record names no slab meshes with their off and on materials")
    if not isinstance(laid, bool):
        raise ValueError("its settings hold no dirt flag")

    def kind_ok(kind) -> bool:
        return (isinstance(kind, dict) and (kind.get("path") is None or isinstance(kind.get("path"), str))
                and isinstance(kind.get("on"), bool))

    if not (isinstance(groups, dict) and all(
            isinstance(group, dict) and isinstance(group.get("path"), str) and isinstance(group.get("on"), bool)
            and isinstance(group.get("kinds"), dict) and all(kind_ok(kind) for kind in group["kinds"].values())
            for group in groups.values())):
        raise ValueError("its groups hold no path, on flag and kinds (each with a path or none and an on flag)")
    visibility = {}
    for group in groups.values():
        kinds = [kind for kind in group["kinds"].values() if kind["path"] is not None]
        if kinds and group["on"]:
            visibility[group["path"]] = "inherited"
        for kind in kinds:
            visibility[kind["path"]] = "inherited" if group["on"] and kind["on"] else "invisible"
    return {"looks": {"path": looks["path"], "set": looks["set"]}, "look": look, "visibility": visibility,
            "bindings": {mesh: entry["on" if laid else "off"] for mesh, entry in meshes.items()}}


def read_back(stage, expect: dict) -> dict:
    """The read-back of an open stage, which meta.json and flat.json record (M3 Task 18): {"look": the composed
    selection of the variant set expect["looks"]["set"] on the prim expect["looks"]["path"] (None when the prim or
    the selection is missing), "visibility": {each scope path of expect["visibility"]: UsdGeom.Imageable's
    ComputeVisibility() as text, None when the prim is missing}, "bindings": {each mesh path of expect["bindings"]: the
    path of the material that UsdShade.MaterialBindingAPI's ComputeBoundMaterial() gives, None when the prim or the
    material is missing}}. pxr is imported here, after start(); nothing is written into the stage or its layers."""
    from pxr import UsdGeom, UsdShade
    looks = stage.GetPrimAtPath(expect["looks"]["path"])
    look = looks.GetVariantSets().GetVariantSelection(expect["looks"]["set"]) if looks.IsValid() else ""
    visibility = {}
    for path in expect["visibility"]:
        prim = stage.GetPrimAtPath(path)
        visibility[path] = str(UsdGeom.Imageable(prim).ComputeVisibility()) if prim.IsValid() else None
    bindings = {}
    for path in expect["bindings"]:
        prim = stage.GetPrimAtPath(path)
        material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0] if prim.IsValid() else None
        bindings[path] = str(material.GetPath()) if material else None
    return {"look": look or None, "visibility": visibility, "bindings": bindings}


def read_back_difference(found: dict, expect: dict) -> str | None:
    """None when the read-back found (read_back's) is what expect (site_expect's) asks; otherwise "the stage's
    read-back differs from its manifest and site.json: " and each difference, joined by "; ": the look variant's
    reading against the manifest's look, a scope that is missing or computes another visibility, a mesh that binds
    another material (or none)."""
    differ = []
    if found["look"] != expect["look"]:
        differ.append(f"the look variant reads {found['look']!r}, not the manifest's {expect['look']!r}")
    for path, wanted in expect["visibility"].items():
        got = found["visibility"].get(path)
        if got is None:
            differ.append(f"{path} is missing")
        elif got != wanted:
            differ.append(f"{path} computes {got!r}, not {wanted!r}")
    for path, wanted in expect["bindings"].items():
        got = found["bindings"].get(path)
        if got != wanted:
            differ.append(f"{path} binds {got!r}, not {wanted!r}")
    return None if not differ else "the stage's read-back differs from its manifest and site.json: " + "; ".join(differ)


def load_stage(dataset: str, draw: str, flavour: str, records: list, bases: dict | None = None,
               variant: str = paths.VARIANTS[0]) -> dict:
    """The stage of flavour of the draw, from its manifest stage_folder(dataset, draw, flavour, variant)/manifest.json,
    checked before start() (records: every frames.json record of the draw; bases: the base manifests, site manifests and
    pbr.json read so far (M3 Task 18), shared by the draws of a run). SystemExit when the manifest is missing or not a
    JSON object, when it is not the stage of dataset's draw and flavour or names another stage file than the folder's
    stage.usdc, with the draw and the instruction to rename the draw's stage folder when the stage is stale (_stale),
    and when its scene_draw (that of the draw's records) does not hold the SUN_FIELDS as numbers. Returns {"draw",
    "path" (the stage file), "usd_sha256" (its sha256), "manifest_sha256" (the draw manifest's), "scene_id" (the
    base's), "calibration" (the draw manifest's), "sun" ({SUN_FIELDS} of its scene_draw), which meta.json copies, and
    "expect" (site_expect of the manifest's look and its site.json, what the read-back after the stage's open must find;
    SystemExit naming the site manifest when site.json does not hold it, M3 Task 18)}."""
    bases = {} if bases is None else bases
    folder = stage_folder(dataset, draw, flavour, variant)
    path, stage = f"{folder}/{MANIFEST_NAME}", f"{folder}/{STAGE_NAME}"
    try:
        data = paths.read_bytes(path)
    except FileNotFoundError:
        raise SystemExit(f"no manifest of the {flavour} stage of {draw}: {path}") from None
    try:
        manifest = paths.decode_json(data, path)
    except ValueError as error:                # "<path>: not valid JSON (...)"
        raise SystemExit(str(error)) from None
    if not isinstance(manifest, dict) or (manifest.get("dataset"), manifest.get("draw"), manifest.get("flavour")) != (
            dataset, draw, flavour):
        raise SystemExit(f"{path} is not the {flavour} stage of {dataset}'s draw {draw}")
    if not _same_file(manifest.get("usd"), stage):
        raise SystemExit(f"{path} names the stage file {manifest.get('usd')!r}, not {stage}")
    reason = _stale(manifest, stage, flavour, records, bases)
    if reason is not None:
        raise SystemExit(f"{draw}: its {flavour} stage is stale: {reason}; "
                         + paths.rename_text(stage_folder(dataset, draw, None, variant)))
    scene_draw = manifest["scene_draw"]                # a dict: _stale found it equal to the records' scene_draw
    missing = [name for name in SUN_FIELDS if not _number(scene_draw.get(name))]
    if missing:
        raise SystemExit(f"{path}: its scene_draw holds no number {paths.joined(missing)}, the draw's sun that "
                         "meta.json copies")
    try:
        expect = site_expect(manifest["look"], _base(manifest["site"]["manifest"], bases)["content"])
    except ValueError as error:
        raise SystemExit(f"{path}: its site manifest {manifest['site']['manifest']}: {error}") from None
    return {"draw": draw, "path": stage, "usd_sha256": manifest["usd_sha256"], "manifest_sha256": paths.sha256(data),
            "scene_id": _base(manifest["base"]["manifest"], bases)["content"]["scene_id"],
            "calibration": manifest["calibration"], "sun": {name: scene_draw[name] for name in SUN_FIELDS},
            "expect": expect}


def isaac_release() -> dict:
    """{"version": importlib.metadata.version("isaacsim"), "build": the stripped text of the installed isaacsim
    package's VERSION file}; SystemExit when isaacsim is not installed or its version is not ISAAC_VERSION. isaacsim
    is found, not imported."""
    try:
        version = importlib.metadata.version("isaacsim")
    except importlib.metadata.PackageNotFoundError:
        raise SystemExit("isaacsim is not installed in this environment; run render_frames.py with "
                         "D:/isaac/env/python.exe") from None
    if version != ISAAC_VERSION:
        raise SystemExit(f"isaacsim {version} is installed, not {ISAAC_VERSION}; Isaac Sim was not started")
    folder = list(importlib.util.find_spec("isaacsim").submodule_search_locations)[0]
    with open(os.path.join(folder, "VERSION"), encoding="utf-8") as f:     # outside check_allowed's places
        return {"version": version, "build": f.read().strip()}


def key_state(folder: str, usd: str, expected: dict) -> str:
    """The state of a selected key's folder for the pass usd, listed through paths.check_allowed: "new" when none of
    the pass's files exists (the other pass's files are ignored); "skip" when all of them exist and the pass's json,
    read with paths.read_json, holds every value of expected (the key, the draw, the stage's usd_sha256, the draw
    manifest's manifest_sha256 and the code hashes); otherwise the reason the run stops, for example an entry that is
    not a file of either pass, or "its <json> holds another <field>" naming each value that differs."""
    own = PASSES[usd]
    last = own[-1]
    folder = paths.check_allowed(folder)
    if not os.path.lexists(folder):
        return "new"
    if not os.path.isdir(folder):
        return "its path is not a folder"
    names = os.listdir(paths.check_allowed(folder))
    stray = sorted(name for name in names if name not in FILES or not os.path.isfile(os.path.join(folder, name)))
    if stray:
        return f"its folder holds {', '.join(stray)}, which is not a file of either pass"
    present = [name for name in own if name in names]
    if not present:
        return "new"
    if last not in present:
        return f"its folder holds {', '.join(present)} of the {usd} pass without {last}"
    if len(present) < len(own):
        return f"its folder holds {last} without {', '.join(name for name in own if name not in names)}"
    try:
        record = paths.read_json(os.path.join(folder, last))
    except ValueError:
        return f"its {last} is not valid JSON"
    if not isinstance(record, dict):
        return f"its {last} is not a JSON object"
    differ = [name for name, value in expected.items() if record.get(name) != value]
    return "skip" if not differ else f"its {last} holds another {paths.joined(differ)}"


def classify_keys(groups: list, stages: dict, dataset: str, usd: str, code: dict,
                  variant: str = paths.VARIANTS[0]) -> tuple[list, int]:
    """(the draws to render: for each group of group_by_draw with a new record, its stage of stages (load_stage's, by
    draw) with "new", its new records in order; the number of skipped keys) by key_state of each record's folder
    raw_folder(dataset, variant)/<key>. SystemExit f"{key}: {reason}; " + the rename instruction at the first key that
    stops the run, and with the rename instruction when the dataset's raw folder exists but is not a folder; the
    instruction is paths.rename_text of the dataset's raw folder written literally, raw_folder(dataset, variant)."""
    rename = paths.rename_text(raw_folder(dataset, variant))
    root = paths.check_allowed(raw_folder(dataset, variant))
    if os.path.lexists(root) and not os.path.isdir(root):
        raise SystemExit(f"{dataset}: its raw folder is not a folder; " + rename)
    draws, skipped = [], 0
    for draw, records in groups:
        stage, new = stages[draw], []
        for record in records:
            expected = {"key": record["key"], "draw": draw, "usd_sha256": stage["usd_sha256"],
                        "manifest_sha256": stage["manifest_sha256"], "code": code}
            state = key_state(os.path.join(root, record["key"]), usd, expected)
            if state == "new":
                new.append(record)
            elif state == "skip":
                skipped += 1
            else:
                raise SystemExit(f"{record['key']}: {state}; " + rename)
        if new:
            draws.append(dict(stage, new=new))
    return draws, skipped


def _difference(name: str, a, b) -> str | None:
    """None when the arrays a and b are equal as bytes: the same shape and dtype and a.tobytes() == b.tobytes(), so a
    NaN equals a NaN of the same bits and 0.0 differs from -0.0. Otherwise name and what differs: the shapes and
    dtypes, or the number of values whose bytes differ."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return f"{name} (shape {a.shape} {a.dtype} against {b.shape} {b.dtype})"
    left, right = a.tobytes(), b.tobytes()
    if left == right:
        return None
    rows = (len(left) // a.itemsize, a.itemsize)
    differ = np.frombuffer(left, np.uint8).reshape(rows) != np.frombuffer(right, np.uint8).reshape(rows)
    return f"{name} ({int(differ.any(axis=1).sum())} of {a.size} values)"


def repeat_difference(first: dict, second: dict, usd: str) -> str | None:
    """None when two captures of one record are equal as the pass requires: in the inset pass the semantic ids, the
    instance ids and the depth as bytes, and the semantic and instance idToLabels maps; in the flat pass the depth as
    bytes. rgba is never compared. Otherwise "the two captures differ in ..." naming each part that differs."""
    arrays = [("depth", first["depth"], second["depth"])]
    maps = []
    if usd == "inset":
        arrays = [("semantic ids", first["sem"][0], second["sem"][0]),
                  ("instance ids", first["inst"][0], second["inst"][0])] + arrays
        maps = [("the semantic idToLabels", first["sem"][1], second["sem"][1]),
                ("the instance idToLabels", first["inst"][1], second["inst"][1])]
    found = [text for text in (_difference(*part) for part in arrays) if text is not None]
    found += [name for name, a, b in maps if a != b]
    return "the two captures differ in " + ", ".join(found) if found else None


def is_stale(previous, array) -> bool:
    """True when array, a record's kept depth, equals the previous record's byte for byte; previous is None for the
    first record."""
    return previous is not None and _difference("array", previous, array) is None


def _colour(hdr) -> np.ndarray:
    """Red, green and blue of an HDR capture ((H, W, 4) float16, as HdrColor gives it), the float16 values as
    float32; alpha is left out."""
    return np.asarray(hdr)[..., :3].astype(np.float32)


def _pixels_close(hdr, reference) -> np.ndarray:
    """(H, W) bool: True at the pixels where red, green and blue of hdr are each numpy.isclose(hdr, reference,
    HDR_RTOL, HDR_ATOL), so within HDR_ATOL + HDR_RTOL x |reference|, the per-pixel tolerance; a value that is not a
    number is never close."""
    return np.isclose(_colour(hdr), _colour(reference), rtol=HDR_RTOL, atol=HDR_ATOL).all(axis=-1)


def _hdr_sizes(first, second) -> tuple[np.ndarray, np.ndarray]:
    """(differ, size) of two HDR captures over red, green and blue, each (H, W, 3), the float16 values as float32:
    where second's value differs from first's, and the absolute difference (0.0 where two values are equal, equal
    infinities included; not a finite number where either value is not a number or an infinity meets another
    value)."""
    a, b = _colour(first), _colour(second)
    differ = a != b
    with np.errstate(invalid="ignore"):               # inf - inf, where differ is false and the value unused
        return differ, np.where(differ, np.abs(b - a), np.float32(0))


def hdr_outside(hdr, reference) -> int:
    """The number of pixels where red, green or blue of hdr lies outside the per-pixel tolerance of reference
    (_pixels_close: numpy.isclose(hdr, reference, HDR_RTOL, HDR_ATOL))."""
    return int(np.count_nonzero(~_pixels_close(hdr, reference)))


def hdr_allowed(pixels: int) -> int:
    """The number of pixels outside the per-pixel tolerance that HDR_OUTLIER_SHARE allows in an image of pixels
    pixels, as a stop names it: the largest whole number not above HDR_OUTLIER_SHARE x pixels, the bound of hdr_close
    (207 of 1920 x 1080 = 2073600, none of 24)."""
    return math.floor(HDR_OUTLIER_SHARE * pixels)


def hdr_close(hdr, reference) -> bool:
    """True when two HDR captures of an image, hdr and reference, are close: hdr_outside(hdr, reference), the pixels
    outside the per-pixel tolerance, is at most HDR_OUTLIER_SHARE times the image's pixels. The path tracer leaves rare
    outlier pixels beyond the tolerance in two captures of one pose, while a lag, which shows another view, changes a
    large share of the pixels."""
    rows, cols = np.asarray(reference).shape[:2]
    return hdr_outside(hdr, reference) <= HDR_OUTLIER_SHARE * (rows * cols)


def hdr_repeat(first, second) -> dict:
    """meta.json's hdr_repeat of a record's two compared HDR captures, over red, green and blue, the float16 values as
    float32: {"pixels": the number of pixels where red, green or blue of second differs from first's, "max_abs": the
    largest absolute difference (0.0 where two values are equal, equal infinities included), "outside": the number of
    pixels outside the per-pixel tolerance, hdr_outside(second, first), and from M3 Task 18 (minor 245) "share_outside":
    outside over the image's pixels, with the rule that hdr_close applies, "rtol" HDR_RTOL, "atol" HDR_ATOL and
    "allowed_share" HDR_OUTLIER_SHARE, so that compare's report.md takes the rule from the records}."""
    differ, size = _hdr_sizes(first, second)
    outside = hdr_outside(second, first)
    total = differ.shape[0] * differ.shape[1]
    return {"pixels": int(np.count_nonzero(differ.any(axis=-1))), "max_abs": float(size.max()) if size.size else 0.0,
            "outside": outside, "share_outside": outside / total if total else 0.0, "rtol": HDR_RTOL, "atol": HDR_ATOL,
            "allowed_share": HDR_OUTLIER_SHARE}


def hdr_difference(first, second) -> str | None:
    """None when a record's two compared HDR captures are close (hdr_close(second, first)) and differ by a finite
    number in every value. Otherwise "the two captures differ in the HDR by a value that is not a finite number on N
    of M pixels" when a value is not a number or an infinity meets another value, whatever the share, since no noise
    of the path tracer explains it and hdr_repeat's max_abs could not record it (paths.json_bytes refuses it); else
    "the two captures differ in the HDR on N of M pixels beyond ..., more than the A allowed (...), by at most D", N
    the pixels outside the per-pixel tolerance, A hdr_allowed's number and D hdr_repeat's max_abs."""
    _, size = _hdr_sizes(first, second)
    pixels = size.shape[0] * size.shape[1]
    broken = int(np.count_nonzero(~np.isfinite(size).all(axis=-1)))
    if broken:
        return (f"the two captures differ in the HDR by a value that is not a finite number on {broken} of {pixels} "
                "pixels")
    if hdr_close(second, first):
        return None
    return (f"the two captures differ in the HDR on {hdr_outside(second, first)} of {pixels} pixels beyond rtol "
            f"{HDR_RTOL} and atol {HDR_ATOL}, more than the {hdr_allowed(pixels)} allowed (a share of "
            f"{HDR_OUTLIER_SHARE}), by at most {float(size.max())}")


def hdr_stale(previous, hdr) -> bool:
    """True when hdr, a record's kept HDR, is close to the previous record's kept HDR by the rule of the compared
    captures (hdr_close(hdr, previous)), so that the rgb product still shows the previous view, a few noisy pixels
    apart; previous is None for the first record."""
    return previous is not None and hdr_close(hdr, previous)


def settle_labels(settle: dict, kept: dict, previous: dict | None) -> str:
    """meta.json's settle.labels of a record of the inset pass, one of SETTLE_LABELS: "kept" when the settle capture's
    labels (repeat_difference's parts of the inset pass: semantic and instance ids and maps, depth) equal the kept
    capture's, "previous" when they equal the previous record's kept capture in this run (previous, None for the run's
    first record), and "other" otherwise. No value stops the run."""
    if repeat_difference(settle, kept, "inset") is None:
        return "kept"
    if previous is not None and repeat_difference(settle, previous, "inset") is None:
        return "previous"
    return "other"


def versions(isaac: dict) -> dict:
    """The tool versions of a render run: python, numpy, USD (pxr.Usd.GetVersion(), imported here, after start()) and
    the isaacsim version and build (isaac, isaac_release's)."""
    from pxr import Usd
    return {"python": platform.python_version(), "numpy": np.__version__,
            "usd": ".".join(str(part) for part in Usd.GetVersion()), "isaacsim": isaac["version"],
            "isaac_build": isaac["build"]}


def meta_record(stage: dict, record: dict, isaac: dict, settings: dict, rgb: dict, settle: dict, code: dict,
                tools: dict, seconds: float, *, frames_json_sha256: str, variant, read_back: dict) -> dict:
    """meta.json, the inset pass's record: the key, the draw, the variant and the sha256 of the frames.json that the
    run read (M3 Task 16, pipeline-1: compare refuses a raw record of another frame list), the pose and the exposure
    exactly as the frames.json
    record holds them, the draw's sun, the stage's usd_sha256, the draw manifest's sha256 (manifest_sha256) and its
    recorded calibration (these four from stage, load_stage's), the stage's read-back (read_back's, M3 Task 18), the
    isaacsim version and build (isaac_release), the
    render settings (the launch, the reading after the reset and the readings of both products before the kept
    capture), the instance annotator, the rgb product (rgb: "rgb_product", rgb_choice's option; "products", the paths
    of both render products; "hdr_sha256", hdr.npy's; "hdr_repeat", hdr_repeat of the record's two compared HDR
    captures), the settle record (settle: {"captures": SETTLE_CAPTURES, "labels": settle_labels'}), the code hashes,
    the tool versions (tools) and the seconds from the pose to the end of the kept capture."""
    return {"key": record["key"], "draw": stage["draw"], "variant": variant, "frames_json_sha256": frames_json_sha256,
            "pose": record["pose"], "exposure": record["exposure"],
            "sun": stage["sun"], "usd_sha256": stage["usd_sha256"], "manifest_sha256": stage["manifest_sha256"],
            "calibration": stage["calibration"], "read_back": read_back, "isaac": isaac["version"],
            "isaac_build": isaac["build"],
            "settings": settings, "instance_annotator": isaac_app.INSTANCE_ANNOTATOR,
            "rgb_product": rgb["rgb_product"], "products": rgb["products"], "hdr_sha256": rgb["hdr_sha256"],
            "repeat_equal": True, "settle": settle, "hdr_repeat": rgb["hdr_repeat"], "code": code, "versions": tools,
            "seconds": seconds}


def flat_record(key: str, stage: dict, code: dict, tools: dict, settings: dict, seconds: float, *,
                frames_json_sha256: str, variant, read_back: dict) -> dict:
    """flat.json, the flat pass's record, with meta_record's meanings for the flat stage."""
    return {"key": key, "draw": stage["draw"], "variant": variant, "frames_json_sha256": frames_json_sha256,
            "usd_sha256": stage["usd_sha256"], "manifest_sha256": stage["manifest_sha256"], "read_back": read_back,
            "code": code, "versions": tools, "repeat_equal": True, "settings": settings, "seconds": seconds}


def frame_files(usd: str, cap: dict, record: dict, hdr_npy: bytes | None = None) -> dict:
    """{file name: bytes} of a record's kept capture cap in the order the pass writes them, its json record last:
    inset: raw.npz (rgba, sem ids, inst ids and depth, paths.npz_bytes), hdr.npy (hdr_npy, paths.npy_bytes of
    cap["hdr"], whose sha256 record holds), labels.json ({"semantic", "instance"} idToLabels) and meta.json; flat:
    depth_flat.npy (paths.npy_bytes) and flat.json; the json files by paths.json_bytes. ValueError, before any file is
    built, when the inset pass gives no hdr_npy, so that write_frame never makes a key folder without hdr.npy."""
    if usd == "inset":
        if hdr_npy is None:
            raise ValueError("frame_files of the inset pass needs the bytes of hdr.npy (hdr_npy)")
        return {"raw.npz": paths.npz_bytes(rgba=cap["rgba"], sem=cap["sem"][0], inst=cap["inst"][0],
                                           depth=cap["depth"]),
                "hdr.npy": hdr_npy,
                "labels.json": paths.json_bytes({"semantic": cap["sem"][1], "instance": cap["inst"][1]}),
                "meta.json": paths.json_bytes(record)}
    return {"depth_flat.npy": paths.npy_bytes(cap["depth"]), "flat.json": paths.json_bytes(record)}


def write_frame(folder: str, files: dict) -> None:
    """Create each file of files in folder (made when missing, by paths.make_folder) in order, with paths.write_new,
    which never overwrites."""
    paths.make_folder(folder)
    for name, data in files.items():
        paths.write_new(os.path.join(folder, name), data)


def open_scene(path: str, scene_id: str):
    """The stage that isaacsim's open_stage opens on Kit's USD context, given path after paths.check_allowed. Refusal
    naming the path when open_stage fails, when the stage's root layer is not at path (os.path.normcase of its realPath
    and of path differ) and when /World's cmp:sceneId is not scene_id; another path form is not tried. The caller keeps
    the stage referenced while it is open and never saves or exports it or its layers."""
    import isaacsim.core.experimental.utils.stage as stage_utils
    ok, stage = stage_utils.open_stage(paths.check_allowed(path))
    if not ok or stage is None:
        raise isaac_app.Refusal(f"open_stage could not open {path}")
    real = stage.GetRootLayer().realPath
    if os.path.normcase(real) != os.path.normcase(path):
        raise isaac_app.Refusal(f"open_stage opened {real!r}, not {path}")
    world = stage.GetPrimAtPath(WORLD_PATH)
    attr = world.GetAttribute("cmp:sceneId") if world.IsValid() else None
    found = attr.Get() if attr is not None and attr.IsValid() else None
    if found != scene_id:
        raise isaac_app.Refusal(f"{WORLD_PATH} cmp:sceneId of {path} reads {found!r}, not the manifest's {scene_id!r}")
    return stage


def pose_camera(cam, record: dict) -> None:
    """isaac_app.set_camera_pose with the record's pose, passed unchanged; Refusal with the record's key unless the
    camera's world transform then equals camera.usd_camera_matrix(pose) within MATRIX_TOL."""
    from pxr import Usd, UsdGeom
    import camera
    isaac_app.set_camera_pose(cam.GetPrim(), record["pose"])
    world = np.array(UsdGeom.Xformable(cam.GetPrim()).ComputeLocalToWorldTransform(Usd.TimeCode.Default()),
                     dtype=np.float64)
    error = float(np.max(np.abs(world - camera.usd_camera_matrix(record["pose"]))))
    if not error <= MATRIX_TOL:
        raise isaac_app.Refusal(f"the camera's world transform differs from camera.usd_camera_matrix(pose) by "
                                f"{error!r}", record["key"])


def checked_settings(render_product, key: str) -> dict:
    """isaac_app.require_render_settings(render_product), whose Refusal (post anti-aliasing is on) is raised again
    with the record's key. Nothing else is caught: any other error, a RuntimeError of pxr included, gives a
    traceback."""
    try:
        return isaac_app.require_render_settings(render_product)
    except isaac_app.Refusal as refusal:
        raise isaac_app.Refusal(refusal.reason, key) from refusal


def checked_rgb_settings(render_product, option: dict, key: str) -> dict:
    """isaac_app.require_rgb_settings(render_product, option), whose Refusal (a setting of the rgb product or of its
    camera's exposure does not read option's value) is raised again with the record's key, as checked_settings does."""
    try:
        return isaac_app.require_rgb_settings(render_product, option)
    except isaac_app.Refusal as refusal:
        raise isaac_app.Refusal(refusal.reason, key) from refusal


def capture_both(opened: dict, rgb: dict) -> dict:
    """One capture of both products of opened (isaac_app.capture_products: the label annotators and the rgb product's
    HdrColor annotator) at rgb's subframe count, with the reset of its option before the step (rgb: rgb_choice's)."""
    return isaac_app.capture_products(opened["annotators"], opened["hdr_annotator"], rgb["rt_subframes"],
                                      rgb["settings"]["dlss_reset"])


def checked_capture(opened: dict, rgb: dict | None, key: str, usd: str) -> tuple[dict, dict]:
    """One compared capture of a record of the pass usd, right after the read-back of the settings that it depends on:
    (the capture, {"before_capture": checked_settings of the label product, and in the inset pass
    "rgb_before_capture": checked_rgb_settings of the rgb product}). The flat pass captures the label product
    (isaac_app.capture), the inset pass both products (capture_both, with rgb, rgb_choice's)."""
    readings = {"before_capture": checked_settings(opened["render_product"], key)}
    if usd == "inset":
        readings["rgb_before_capture"] = checked_rgb_settings(opened["rgb"], rgb["settings"], key)
        return capture_both(opened, rgb), readings
    return isaac_app.capture(opened["annotators"]), readings


def release(render_product, annotators: dict) -> float:
    """The seconds taken to detach each annotator of annotators from render_product and then destroy the product
    (Replicator's HydraTexture.destroy, which removes its prim and resets its SyntheticData graphs), while the stage of
    the product is still open."""
    step = time.perf_counter()
    for annotator in annotators.values():
        annotator.detach([render_product])
    render_product.destroy()
    return isaac_app.seconds(step)


def open_draw(app, path: str, scene_id: str, first: dict, opened: dict, previous: dict | None = None) -> dict:
    """One stage's open in a session, the sequence that render() and probe_states.py share, filled into opened as its
    steps finish, so that a caller still has what was done when a Refusal stops it; returns opened.

    previous, the open before this one (an earlier opened), is released first (release of its render product and
    annotators), the seconds in opened["release_s"]. Then: open_scene(path, scene_id), whose stage is
    opened["stage"] (held by the caller while the stage is open, never saved); one app.update(),
    app.reset_render_settings() and isaac_app.effective_render_settings() (opened["after_reset"]), opened["open_s"]
    the seconds from the open to that reading; a Refusal with first's key unless /rtx/post/aa/op then reads 0; the
    camera CAMERA_PATH (isaac_app.make_camera, opened["camera"]) posed at the record first (pose_camera, a Refusal
    with first's key when the pose is not reached); isaac_app.attach_annotators(CAMERA_PATH, RESOLUTION), whose new
    render product and annotators are opened["render_product"] and opened["annotators"], opened["attach_s"] the
    seconds from the camera to the attach; and WARM_UP_CAPTURES warm-up captures, their seconds in
    opened["warm_up_s"]."""
    if previous is not None:
        opened["release_s"] = release(previous["render_product"], previous["annotators"])
    step = time.perf_counter()
    opened["stage"] = open_scene(path, scene_id)
    app.update()
    app.reset_render_settings()
    opened["after_reset"] = isaac_app.effective_render_settings()
    opened["open_s"] = isaac_app.seconds(step)
    op = opened["after_reset"].get("/rtx/post/aa/op")
    if op != 0:
        raise isaac_app.Refusal(f"/rtx/post/aa/op reads {op!r} after reset_render_settings(), not 0", first["key"])
    step = time.perf_counter()
    opened["camera"] = isaac_app.make_camera(opened["stage"], CAMERA_PATH)
    pose_camera(opened["camera"], first)                     # the warm-ups see the first record's view
    opened["render_product"], opened["annotators"] = isaac_app.attach_annotators(CAMERA_PATH, RESOLUTION)
    opened["attach_s"] = isaac_app.seconds(step)
    opened["warm_up_s"] = []
    for _ in range(WARM_UP_CAPTURES):
        step = time.perf_counter()
        isaac_app.capture(opened["annotators"])
        opened["warm_up_s"].append(isaac_app.seconds(step))
    return opened


def attach_rgb(opened: dict, rgb: dict, first: dict) -> dict:
    """The inset pass's rgb product on the camera of opened (open_draw's), filled into opened as its steps finish;
    returns opened. isaac_app.attach_rgb_product(CAMERA_PATH, rgb["settings"], the label product) gives opened["rgb"],
    opened["hdr_annotator"] and opened["products"] (the paths of the label product and the rgb product); its Refusal
    (the rgb product was made on the label product's path) is raised again with first's key, the draw's first new
    record. isaac_app.set_fixed_exposure then fixes the camera's exposure; opened["rgb_attach_s"] is the seconds of
    both. Then WARM_UP_CAPTURES warm-up captures of both products (capture_both), their seconds in
    opened["rgb_warm_up_s"]. rgb is rgb_choice's."""
    step = time.perf_counter()
    try:
        opened["rgb"], opened["hdr_annotator"], opened["products"] = isaac_app.attach_rgb_product(
            CAMERA_PATH, rgb["settings"], opened["render_product"])
    except isaac_app.Refusal as refusal:
        raise isaac_app.Refusal(refusal.reason, first["key"]) from refusal
    isaac_app.set_fixed_exposure(opened["camera"].GetPrim())
    opened["rgb_attach_s"] = isaac_app.seconds(step)
    opened["rgb_warm_up_s"] = []
    for _ in range(WARM_UP_CAPTURES):
        step = time.perf_counter()
        capture_both(opened, rgb)
        opened["rgb_warm_up_s"].append(isaac_app.seconds(step))
    return opened


def render(app, plan: dict, timings: dict, began: float) -> None:
    """Everything after start(), in the order of the module docstring: renders plan's new records draw by draw, each
    draw from its stage (open_draw), read back after its open against the draw's expect (read_back and
    read_back_difference, M3 Task 18) and, in the inset pass, with its rgb product (attach_rgb, the earlier draw's rgb
    product released first), writes their files and prints the TIMINGS line and the summary. The pass is plan["usd"]:
    in the inset pass SETTLE_CAPTURES settle captures of both products follow each pose before the two compared
    captures. isaac_app.Refusal for a failed check."""
    tools = versions(plan["isaac"])
    timings["draws"] = []
    usd = plan["usd"]
    rgb = plan["rgb"]                                       # rgb_choice's in the inset pass, None in the flat pass
    current, previous, frame_s = None, None, []            # previous: the previous record's kept capture
    for draw in plan["draws"]:                              # load_stage's entry of the draw, with its new records
        records = draw["new"]
        row = {"draw": draw["draw"]}
        if current is not None and "rgb" in current:       # released while its stage is open, as the label product
            row["rgb_release_s"] = release(current["rgb"], {"hdr": current["hdr_annotator"]})
        current = open_draw(app, draw["path"], draw["scene_id"], records[0], {}, current)
        found = read_back(current["stage"], draw["expect"])
        difference = read_back_difference(found, draw["expect"])
        if difference is not None:
            raise isaac_app.Refusal(difference, records[0]["key"])
        if usd == "inset":
            attach_rgb(current, rgb, records[0])
        row.update({name: current[name] for name in ("release_s", "open_s", "attach_s", "warm_up_s", "rgb_attach_s",
                                                     "rgb_warm_up_s") if name in current})
        timings["draws"].append(row)
        for record in records:
            key = record["key"]
            step = time.perf_counter()
            pose_camera(current["camera"], record)
            settle = [capture_both(current, rgb) for _ in range(SETTLE_CAPTURES)] if usd == "inset" else []
            first, _ = checked_capture(current, rgb, key, usd)
            kept, readings = checked_capture(current, rgb, key, usd)
            seconds = isaac_app.seconds(step)
            difference = repeat_difference(first, kept, usd)
            if difference is None and usd == "inset":
                difference = hdr_difference(first["hdr"], kept["hdr"])
            if difference is not None:
                raise isaac_app.Refusal(difference, key)
            if is_stale(None if previous is None else previous["depth"], kept["depth"]):
                raise isaac_app.Refusal(STALE, key)
            settings = {"launch": isaac_app.launch_config(), "after_reset": current["after_reset"], **readings}
            if usd == "inset":
                if hdr_stale(None if previous is None else previous["hdr"], kept["hdr"]):
                    raise isaac_app.Refusal(STALE_RGB, key)
                hdr_npy = paths.npy_bytes(kept["hdr"])
                rgb_fields = {"rgb_product": rgb, "products": current["products"],
                              "hdr_sha256": paths.sha256(hdr_npy), "hdr_repeat": hdr_repeat(first["hdr"], kept["hdr"])}
                settled = {"captures": SETTLE_CAPTURES, "labels": settle_labels(settle[0], kept, previous)}
                files = frame_files("inset", kept, meta_record(
                    draw, record, plan["isaac"], settings, rgb_fields, settled, plan["code"], tools, seconds,
                    frames_json_sha256=plan["frames_json_sha256"], variant=plan["variant"], read_back=found), hdr_npy)
            else:
                files = frame_files("flat", kept, flat_record(
                    key, draw, plan["code"], tools, settings, seconds,
                    frames_json_sha256=plan["frames_json_sha256"], variant=plan["variant"], read_back=found))
            write_frame(os.path.join(raw_folder(plan["dataset"], plan["variant"]), key), files)
            previous = kept
            frame_s.append(seconds)
        row["frames"] = len(records)
    timings.update(frames=len(frame_s), frame_s=frame_stats(frame_s), total_s=isaac_app.seconds(began))
    isaac_app.say("TIMINGS " + json.dumps(timings))
    isaac_app.say(summary(len(frame_s), plan["skipped"]))


def prepare(args: argparse.Namespace) -> dict:
    """Every check that needs no Isaac, in this order: in the inset pass the rgb product (rgb_choice), frames.json and
    the dataset (load_frames), the selected records, the stage of each draw that holds one (load_stage, in
    frames.json's order), the isaacsim version and the state of every selected key. Returns the plan: {"dataset",
    "variant", "frames_json_sha256" (load_frames'), "usd", "rgb" (rgb_choice() in the inset pass, None in the flat
    pass), "isaac" (isaac_release()), "code"
    (the code hashes of CODE_FILES), "draws" (classify_keys' draws to render, each with its stage and its new records),
    "skipped" (the number of skipped keys)}."""
    rgb = rgb_choice() if args.usd == "inset" else None
    frames, frames_sha = load_frames(args.dataset)
    groups = group_by_draw(select_records(frames["frames"], args.draws, args.keys, args.limit))
    every = dict(group_by_draw(frames["frames"]))
    bases: dict = {}
    stages = {draw: load_stage(args.dataset, draw, args.usd, every[draw], bases, args.variant) for draw, _ in groups}
    isaac = isaac_release()
    code = paths.code_hashes(*CODE_FILES)
    draws, skipped = classify_keys(groups, stages, args.dataset, args.usd, code, args.variant)
    return {"dataset": args.dataset, "variant": args.variant, "frames_json_sha256": frames_sha, "usd": args.usd,
            "rgb": rgb, "isaac": isaac, "code": code, "draws": draws, "skipped": skipped}


def main(argv: list[str] | None = None) -> int:
    """The exit code. parse_args, then sys.argv is cut to the script's name (SimulationApp passes sys.argv on to Kit),
    then prepare(); without a new key, the summary and 0 without Isaac Sim. Otherwise the session runs in
    isaac_app.run_session: "STARTED after <s> s" and render(), finished with exit code 0 only when render() completes;
    a Refusal prints its STOP line and any other exception its traceback before finish() with exit code 1. Under Kit's
    fast shutdown the session's finish() ends the process, so main returns its exit code only with a stand-in
    finish."""
    args = parse_args(argv)
    sys.argv = sys.argv[:1]
    plan = prepare(args)
    if not plan["draws"]:
        isaac_app.say(summary(0, plan["skipped"]))
        return 0
    began = time.perf_counter()

    def run(app) -> None:
        timings = {"start_s": isaac_app.seconds(began)}
        isaac_app.say(f"STARTED after {timings['start_s']} s")
        render(app, plan, timings, began)

    return isaac_app.run_session(run)


if __name__ == "__main__":
    main()
