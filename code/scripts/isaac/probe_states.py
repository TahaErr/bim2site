"""Isaac probe of stage switching (M2 Task 8): one Isaac Sim session opens Task 7's inset draw stages one after another
and checks that each open renders its own draw, in labels and depth.

    PYTHONIOENCODING=utf-8 D:/isaac/env/python.exe -B scripts/isaac/probe_states.py

The probe opens three stages in the order of SEQUENCE: the inset stage of the draw c000_d00 (the base scene with no
part and no hidden body) with the camera at the frame c000_f0000, then the inset stage of the draw c052_d09 (formwork
parts and props, and hidden bodies) at the frame c052_f0048, then c000_d00 again at c000_f0000. The poses come from
Task 5's work/out/isaac/m2/gercekci-v2/frames.json, the stages and their manifests from
D:/isaac/out/m2/stages/gercekci-v2/<draw>/inset/. Each open runs render_frames.open_draw, the sequence that the renders
of render_frames.py run for each draw, after the sha256 of the stage file, of the base USD file and of the base manifest
are taken: render_frames.release detaches the four annotators of the earlier open and destroys its render product, so
that every open gets a render product of its own (Replicator itself also destroys its render products when a stage
closes); render_frames.open_scene opens the stage on Kit's USD context (its root layer at the stage file, /World's
cmp:sceneId the base scene's); one app.update(), app.reset_render_settings() and a stop unless /rtx/post/aa/op then
reads 0; the camera render_frames.CAMERA_PATH posed at the frame by render_frames.pose_camera;
isaac_app.attach_annotators, which turns post anti-aliasing off on its new render product; and
render_frames.WARM_UP_CAPTURES warm-up captures. Then the probe makes one checked capture right after
render_frames.checked_settings (isaac_app.require_render_settings). The stage is never saved.

The checks, each printed as "CHECK <n> PASS|FAIL <title>: <detail>" and written to report.json, FAIL results included:
1. open (check_open): each of the three opens took place; the stage file, the base USD file and the base manifest have
   the sha256 that the draw manifest gives; the stage opened, its root layer sublayers the manifest's base USD file and
   nothing else; /rtx/post/aa/op read 0 after the reset; the render product was new; and the render product read
   "none" and False before the checked capture.
2. parts (check_parts): the c052_f0048 capture holds panel and prop pixels, and the first c000_f0000 capture holds none
   of the part classes 6 to 10.
3. hidden (check_hidden): no instance idToLabels path of the c052_f0048 capture is the base's body prim path of an
   element that the draw manifest lists as hidden, and every pixel whose value is a hidden element's id + 1 belongs to
   a prim under /World/Parts.
4. switch (check_switch): the c000_f0000 capture after the switch equals the first one in class codes, instance values
   and depth. Raw ids are not compared, since nothing ties an id to a prim across stage opens (M1 saw instance ids
   change between runs): the codes come from encode.encode_semantic through idToLabels and the values from
   encode.encode_instance through idToLabels and the union of the base's and the draw's path_value.
5. paths (check_paths): every instance idToLabels path of the first c000_f0000 capture and of the c052_f0048 capture
   is a key of the union of the base's and its draw's path_value.
6. timing (check_timing): the seconds of each stage open and of its first capture, recorded with no limit.
7. folders (smoke_cube.check_places): Kit's cache, data and log folders, and the sizes of Kit's places from
   smoke_cube.place_sizes before start() and after the captures; it passes when Kit's cache or data folder lies in the
   portable root D:/isaac/kit, as in M0.

A refusal after start() (a stage that does not open, the anti-aliasing settings, the camera pose) stops the probe at
that open: it fails check 1 there, the checks whose captures were not taken fail as not reached, report.json is
written, and the refusal then ends the session with its STOP line and exit code 1. When every check passes the probe
prints PROBE PASS and exits 0; otherwise a refusal naming the failed checks ends it with exit code 1. A Python error
gives a traceback and exit code 1 without a report.

The report goes to D:/isaac/out/m2/probe/states_run_<n>/report.json, where n is one above the highest n of the run
folders there (run_folder), so that an existing run folder is never reused. Besides the checks it holds the record of
each open (sha256 values, the root layer's sublayers, the render settings after the reset and before the capture, the
render product, the timings, the release of the earlier open's render product included, and a summary of the
capture), the inputs with their sha256, the code hashes of CODE_FILES and the tool versions.

Before start() the probe reads and checks its inputs (load_plan) and stops with SystemExit on a problem; it imports
only standard modules, numpy, paths, isaac_app, render_frames (with frame_ref) and smoke_cube there. encode and labels
load inside the functions that use them, and pxr, carb, omni and isaacsim inside the Isaac calls, after start(). Files
are read through paths.check_allowed and written through paths.check_writable; the size walk of check 7 only stats
Kit's folders (smoke_cube.place_sizes).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import time

import numpy as np

import isaac_app
import paths
import render_frames
import smoke_cube

DATASET = "gercekci-v2"
FLAVOUR = "inset"
FRAMES_JSON = os.path.join(paths.OUT_DIR, "m2", DATASET, "frames.json")
STAGES_DIR = f"{paths.ISX_OUT}/m2/stages/{DATASET}"   # <draw>/<flavour>/ holds stage.usdc and manifest.json
PROBE_DIR = f"{paths.ISX_OUT}/m2/probe"               # the runs: states_run_<n>/report.json
RUN_PREFIX = "states_run_"
EMPTY = ("c000_f0000", "c000_d00")                    # (frame, draw): the base scene, no part and no hidden body
PARTS = ("c052_f0048", "c052_d09")                    # formwork parts, props and hidden bodies
SEQUENCE = (EMPTY, PARTS, EMPTY)                      # the opens in order; the third opens the first draw again
PARTS_PATH = "/World/Parts"
# probe_states.py and every scripts/isaac module that it imports, directly or through another module
CODE_FILES = ("probe_states.py", "isaac_app.py", "camera.py", "paths.py", "render_frames.py", "frame_ref.py",
              "smoke_cube.py", "encode.py", "labels.py", "scene_usd.py", "inset.py", "scene_pkg.py", "look.py",
              "jsnum.py")
TITLES = {1: "open", 2: "parts", 3: "hidden", 4: "switch", 5: "paths", 6: "timing", 7: "folders"}
NOT_REACHED = {"reached": False}               # the detail of a check whose captures were not taken


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """No options: argparse prints the usage for --help and stops with exit status 2 on any argument."""
    ap = argparse.ArgumentParser(description="Isaac probe of stage switching: opens two inset draw stages of "
                                             "gercekci-v2 one after another and the first one again, and writes "
                                             "D:/isaac/out/m2/probe/states_run_<n>/report.json.")
    return ap.parse_args(argv)


def run_folder(root: str = PROBE_DIR) -> str:
    """root/states_run_<n>, with n one above the highest n among the entries of root named states_run_<n>, alone or
    followed by a dot (a renamed run), and 1 when there is none or root does not exist; root is listed through
    paths.check_allowed. A gap is never filled, so an existing run folder is never reused."""
    names = os.listdir(paths.check_allowed(root)) if os.path.isdir(root) else []
    found = [int(match.group(1)) for match in (re.match(rf"{RUN_PREFIX}(\d+)(?:\.|$)", name) for name in names)
             if match]
    return f"{root}/{RUN_PREFIX}{max(found, default=0) + 1}"


def _read(path: str, what: str) -> tuple:
    """(the JSON content of the file at path, the sha256 of its bytes), read once through paths.read_bytes; SystemExit
    naming what when the file is missing, and naming the file when it is not valid JSON."""
    try:
        raw = paths.read_bytes(path)
    except FileNotFoundError:
        raise SystemExit(f"no {what}: {paths.shown(path)}") from None
    try:
        return json.loads(raw), hashlib.sha256(raw).hexdigest()
    except ValueError as error:                # json.JSONDecodeError, UnicodeDecodeError
        raise SystemExit(f"{paths.shown(path)}: not valid JSON ({error})") from None


def load_plan(frames_path: str = FRAMES_JSON, stages_dir: str = STAGES_DIR, probe_dir: str = PROBE_DIR) -> dict:
    """Everything that the session needs, read and checked before start(). SystemExit names the first problem:
    frames_path is not the frame list of DATASET on paths.SCENE_ID, it has no record of a frame of EMPTY or PARTS, the
    record belongs to another draw or has no pose; the draw's manifest stages_dir/<draw>/inset/manifest.json is
    missing, is not the inset stage of DATASET's draw or holds another scene_draw than the record; the base manifest
    that it names is not of paths.SCENE_ID or shares a prim path with the draw's path_value; the stage file or the base
    USD file is missing. Returns {"records": {frame: its record}, "draws": {draw: {"manifest", "base" (the base
    manifest that the draw manifest names), "path_value" (the union of the base's and the draw's)}}, "inputs": {
    "frames.json": {"path", "sha256"}, "draw_manifests": {draw: {"path", "sha256"}}, "base_manifests": {path: sha256}},
    "folder" (run_folder(probe_dir)), "code" (paths.code_hashes of CODE_FILES), "isaac" (render_frames.isaac_release(),
    which stops unless isaacsim 6.2.0.0 is installed)}."""
    frames, frames_sha256 = _read(frames_path, "frames.json")
    if not (isinstance(frames, dict) and (frames.get("dataset"), frames.get("scene")) == (DATASET, paths.SCENE_ID)
            and isinstance(frames.get("frames"), list)):
        raise SystemExit(f"{paths.shown(frames_path)}: not the frame list of {DATASET} on the scene {paths.SCENE_ID}")
    listed = {record.get("key"): record for record in frames["frames"] if isinstance(record, dict)}
    records, draws, bases = {}, {}, {}
    inputs = {"frames.json": {"path": frames_path, "sha256": frames_sha256}, "draw_manifests": {},
              "base_manifests": {}}
    for key, draw in (EMPTY, PARTS):
        record = listed.get(key)
        if record is None:
            raise SystemExit(f"frames.json has no record {key}")
        if record.get("draw") != draw:
            raise SystemExit(f"{key} belongs to the draw {record.get('draw')!r}, not {draw!r}")
        if not isinstance(record.get("pose"), dict):
            raise SystemExit(f"{key} has no pose in frames.json")
        path = f"{stages_dir}/{draw}/{FLAVOUR}/manifest.json"
        manifest, manifest_sha256 = _read(path, f"draw manifest of {draw}")
        if (manifest.get("dataset"), manifest.get("draw"), manifest.get("flavour")) != (DATASET, draw, FLAVOUR):
            raise SystemExit(f"{paths.shown(path)} is not the {FLAVOUR} stage of {DATASET}'s draw {draw}")
        if manifest.get("scene_draw") != record.get("scene_draw"):
            raise SystemExit(f"{draw}: the manifest's scene_draw differs from frames.json's")
        base_path = manifest["base"]["manifest"]
        if base_path not in bases:
            bases[base_path] = _read(base_path, f"base manifest of {draw}")
        base, base_sha256 = bases[base_path]
        if base.get("scene_id") != paths.SCENE_ID:
            raise SystemExit(f"{paths.shown(base_path)} is not a base manifest of the scene {paths.SCENE_ID}")
        shared = sorted(set(base["path_value"]) & set(manifest["path_value"]))
        if shared:
            raise SystemExit(f"{draw}: the base manifest and the draw manifest both name {', '.join(shared)}")
        for what, usd in (("stage file", manifest["usd"]), ("base USD file", manifest["base"]["usd"])):
            if not os.path.isfile(paths.check_allowed(usd)):
                raise SystemExit(f"{draw}: no {what} {usd}")
        records[key] = record
        draws[draw] = {"manifest": manifest, "base": base,
                       "path_value": {**base["path_value"], **manifest["path_value"]}}
        inputs["draw_manifests"][draw] = {"path": path, "sha256": manifest_sha256}
        inputs["base_manifests"][base_path] = base_sha256
    return {"records": records, "draws": draws, "inputs": inputs, "folder": run_folder(probe_dir),
            "code": paths.code_hashes(*CODE_FILES), "isaac": render_frames.isaac_release()}


def new_record(plan: dict, key: str, draw: str) -> dict:
    """The record of one open before its stage opens: the frame and the draw, the stage file and the base USD file that
    the draw manifest names, the sha256 of the stage file, the base USD file and the base manifest read now ("sha256",
    through paths.read_bytes) and those that the draw manifest gives ("manifest_sha256"), "opened" False and "refusal"
    None."""
    manifest = plan["draws"][draw]["manifest"]
    base = manifest["base"]
    files = {"stage": manifest["usd"], "base_usd": base["usd"], "base_manifest": base["manifest"]}
    return {"key": key, "draw": draw, "stage": manifest["usd"], "base_usd": base["usd"],
            "sha256": {name: hashlib.sha256(paths.read_bytes(path)).hexdigest() for name, path in files.items()},
            "manifest_sha256": {"stage": manifest["usd_sha256"], "base_usd": base["usd_sha256"],
                                "base_manifest": base["manifest_sha256"]},
            "opened": False, "refusal": None}


def open_draw(app, plan: dict, record: dict, products: list, previous: dict | None = None) -> tuple:
    """One open of SEQUENCE: render_frames.open_draw of the stage at the frame (the release of previous, the earlier
    open's session, first), then one checked capture. record (new_record's) gets, whether the sequence finished or a
    Refusal stopped it, what render_frames.open_draw did: "release_s" (the release of the earlier open's render
    product), "opened" and "sublayers" (the root layer's), "after_reset" (isaac_app.effective_render_settings),
    "open_s" (open_scene to the reset), "attach_s" (camera, pose and attach), "render_product" (its path),
    "new_render_product" (it is none of products, the earlier opens' products, to which it is then added), "warm_up_s"
    and "first_capture_s" (the first warm-up); then "before_capture" (render_frames.checked_settings) and "capture_s".
    Returns (this open's session, render_frames.open_draw's, the checked capture). isaac_app.Refusal from open_scene
    (no key), and with the frame's key when /rtx/post/aa/op does not read 0 after the reset, from pose_camera and from
    checked_settings."""
    key = record["key"]
    session: dict = {}
    try:
        render_frames.open_draw(app, record["stage"], paths.SCENE_ID, plan["records"][key], session, previous)
    finally:
        _record_open(record, session, products)
    record["before_capture"] = render_frames.checked_settings(session["render_product"], key)
    step = time.perf_counter()
    cap = isaac_app.capture(session["annotators"])
    record["capture_s"] = isaac_app.seconds(step)
    return session, cap


def _record_open(record: dict, session: dict, products: list) -> None:
    """Copy into the open record what render_frames.open_draw put into session, as open_draw's docstring names it;
    the stage itself, the camera and the annotators stay in session."""
    if "stage" in session:                     # held by session during this open, never saved
        record.update(opened=True, sublayers=[str(path) for path in session["stage"].GetRootLayer().subLayerPaths])
    record.update({name: session[name] for name in ("release_s", "after_reset", "open_s", "attach_s", "warm_up_s")
                   if name in session})
    if "render_product" in session:
        product = session["render_product"]
        record["render_product"] = str(product.path)
        record["new_render_product"] = all(product is not earlier for earlier in products)
        products.append(product)
    if session.get("warm_up_s"):
        record["first_capture_s"] = session["warm_up_s"][0]


def _norm(path: str) -> str:
    """os.path.normcase of the absolute path: the form in which two names of one file compare equal."""
    return os.path.normcase(os.path.abspath(path))


def open_failures(record: dict) -> list[str]:
    """The conditions of check 1 that an open record (open_draw's) does not meet, as sentences, in this order: the
    probe stopped at this open (its refusal), a sha256 that differs from the draw manifest's, the stage did not open
    (nothing more is checked then), sublayers other than the manifest's base USD file alone, /rtx/post/aa/op not 0
    after the reset, no new render product, and a render product that did not read "none" and False (or no reading)
    before the capture."""
    failures = [] if record.get("refusal") is None else [f"the probe stopped here: {record['refusal']}"]
    expected = record.get("manifest_sha256", {})
    failures += [f"{name} sha256 {found} is not the manifest's {expected.get(name)}"
                 for name, found in record.get("sha256", {}).items() if found != expected.get(name)]
    if not record.get("opened"):
        return failures + ["the stage did not open"]
    sublayers = record.get("sublayers", [])
    if [_norm(path) for path in sublayers] != [_norm(record["base_usd"])]:
        failures.append(f"the stage's sublayers {sublayers} are not the manifest's base {record['base_usd']}")
    op = record.get("after_reset", {}).get("/rtx/post/aa/op")
    if op != 0:
        failures.append(f"/rtx/post/aa/op read {op!r} after reset_render_settings(), not 0")
    made = record.get("new_render_product")
    if made is None:
        failures.append("no render product was made")
    elif not made:
        failures.append("the render product of an earlier open was used again")
    reading = record.get("before_capture")
    if reading is None:
        failures.append("no render settings were read before the capture")
    else:
        product = reading["render_product"]
        op, limited = product.get(isaac_app.AA_ATTR), product.get(isaac_app.AA_LIMITED_OPS)
        if op != isaac_app.AA_OFF or limited is not False:
            failures.append(f"the render product read {op!r} and {limited!r} before the capture, not "
                            f"{isaac_app.AA_OFF!r} and False")
    return failures


def check_open(opens: list, expected: int = len(SEQUENCE)) -> tuple[bool, dict]:
    """Check 1: every one of the expected opens took place and meets each condition of open_failures. detail: the
    number of opens and the number expected, and the failures of each open."""
    failures = [open_failures(record) for record in opens]
    return (len(opens) == expected and not any(failures),
            {"opens": len(opens), "expected": expected, "failures": failures})


def check_parts(parts: tuple, empty: tuple) -> tuple[bool, dict]:
    """Check 2 from smoke_cube.classes of the PARTS capture (parts) and of the first EMPTY capture (empty), each (class
    codes, None) or (None, encode_semantic's refusal): the first holds panel and prop pixels, and the second none of
    the part classes (the classes of labels.PART_CLASS, codes 6 to 10). detail: "parts_capture" and "empty_capture",
    the pixels of each part class, or "parts_refusal" and "empty_refusal" in their place."""
    import labels
    names = sorted(set(labels.PART_CLASS.values()), key=labels.CODE.__getitem__)
    detail = {}
    for name, (codes, refusal) in (("parts", parts), ("empty", empty)):
        if codes is None:
            detail[f"{name}_refusal"] = refusal
        else:
            detail[f"{name}_capture"] = {part: int(np.count_nonzero(codes == labels.CODE[part])) for part in names}
    found, none = detail.get("parts_capture"), detail.get("empty_capture")
    passed = (found is not None and none is not None and found["panel"] > 0 and found["prop"] > 0
              and sum(none.values()) == 0)
    return passed, detail


def _named_paths(cap: dict) -> set:
    """The prim paths that the capture's instance idToLabels names: its values but BACKGROUND and UNLABELLED."""
    import encode
    return {path for path in cap["inst"][1].values() if path not in encode.NO_LABEL}


def check_hidden(cap: dict, base: dict, manifest: dict, path_value: dict) -> tuple[bool, dict]:
    """Check 3 on the PARTS capture cap, with its draw's base manifest, its draw manifest and their union of path_value:
    no prim path of the instance idToLabels is the body prim path (the base's elements) of an element that the draw
    manifest lists as hidden, and every pixel whose instance value (its id's path through path_value) is a hidden
    element's id + 1 belongs to a prim under PARTS_PATH. detail: the number of hidden bodies, the hidden bodies that
    idToLabels names, the pixels of the hidden elements' values, and those of them outside PARTS_PATH with their
    paths."""
    hidden = set(manifest["hidden"])
    bodies = {element["path"] for element in base["elements"] if element["id"] in hidden}
    ids, id_to_labels = cap["inst"]
    present, counts = np.unique(np.asarray(ids), return_counts=True)
    seen = elsewhere = 0
    outside = set()
    for i, n in zip(present.tolist(), counts.tolist()):
        path = smoke_cube.entry(id_to_labels, i)
        value = path_value.get(path) if isinstance(path, str) else None
        if value is None or value - 1 not in hidden:
            continue
        seen += n
        if not path.startswith(PARTS_PATH + "/"):
            elsewhere += n
            outside.add(path)
    listed = sorted(_named_paths(cap) & bodies)
    return (not listed and elsewhere == 0,
            {"hidden_bodies": len(bodies), "listed_bodies": listed, "hidden_value_pixels": seen,
             "elsewhere_pixels": elsewhere, "elsewhere_paths": sorted(outside)})


def _differing(a, b) -> int | None:
    """The number of values of a and b whose bytes differ (a NaN equals a NaN of the same bits, 0.0 differs from
    -0.0); None when their shapes or dtypes differ."""
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return None
    rows = (a.size, a.itemsize)
    return int(np.count_nonzero((a.view(np.uint8).reshape(rows) != b.view(np.uint8).reshape(rows)).any(axis=1)))


def _largest_change(a, b) -> float | None:
    """The largest absolute difference in metres between the depths a and b over the pixels finite in both; None when
    their shapes differ or no pixel is finite in both."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape:
        return None
    both = np.isfinite(a) & np.isfinite(b)
    return float(np.max(np.abs(a[both] - b[both]))) if both.any() else None


def check_switch(first: dict, again: dict, path_value: dict) -> tuple[bool, dict]:
    """Check 4: the EMPTY capture after the switch (again) equals the first one (first) in its class codes
    (encode.encode_semantic through idToLabels), its instance values (encode.encode_instance through idToLabels and
    path_value) and its depth (as bytes); the raw ids are not compared, since nothing ties an id to a prim across
    stage opens. detail: the pixels that differ in each of the three, the largest depth change in metres (None when no
    pixel is finite in both), and the pixels whose raw instance id differs; or encode's refusal."""
    import encode
    try:
        sem = [encode.encode_semantic(*cap["sem"]) for cap in (first, again)]
        inst = [encode.encode_instance(*cap["inst"], path_value) for cap in (first, again)]
    except ValueError as refusal:
        return False, {"refusal": str(refusal)}
    detail = {"sem_differ": _differing(*sem), "inst_differ": _differing(*inst),
              "depth_differ": _differing(first["depth"], again["depth"]),
              "max_depth_change_m": _largest_change(first["depth"], again["depth"]),
              "raw_inst_differ": _differing(first["inst"][0], again["inst"][0])}
    return all(detail[name] == 0 for name in ("sem_differ", "inst_differ", "depth_differ")), detail


def check_paths(captures: list) -> tuple[bool, dict]:
    """Check 5 on (name, capture, path_value) triples: every prim path that a capture's instance idToLabels names
    (BACKGROUND and UNLABELLED left out) is a key of its path_value. detail per name: the number of paths and the
    sorted paths missing from path_value."""
    detail = {}
    for name, cap, path_value in captures:
        named = _named_paths(cap)
        detail[name] = {"paths": len(named), "missing": sorted(path for path in named if path not in path_value)}
    return all(not entry["missing"] for entry in detail.values()), detail


def check_timing(opens: list, expected: int = len(SEQUENCE)) -> tuple[bool, dict]:
    """Check 6, recorded with no limit: the seconds of each stage open (open_scene to the reset of the render settings)
    and of its first capture. It passes when every one of the expected opens has both. detail: {"opens": [{"key",
    "draw", "open_s", "first_capture_s"}]}, None for a value not reached."""
    rows = [{"key": record["key"], "draw": record["draw"], "open_s": record.get("open_s"),
             "first_capture_s": record.get("first_capture_s")} for record in opens]
    return (len(rows) == expected and all(row["open_s"] is not None and row["first_capture_s"] is not None
                                          for row in rows),
            {"opens": rows})


def capture_summary(cap: dict, classes: tuple) -> dict:
    """A checked capture in report.json, from it and smoke_cube.classes of it: {"class_pixels": {class name, or "sky":
    pixels} (None when encode_semantic refused the map), "refusal": that refusal or None, "instance_paths": the number
    of prim paths that its instance idToLabels names, "part_paths": those of them under PARTS_PATH}."""
    codes, refusal = classes
    named = _named_paths(cap)
    pixels = None
    if codes is not None:
        found, counts = np.unique(codes, return_counts=True)
        pixels = {smoke_cube.class_name(int(code)): int(n) for code, n in zip(found, counts)}
    return {"class_pixels": pixels, "refusal": refusal, "instance_paths": len(named),
            "part_paths": sum(1 for path in named if str(path).startswith(PARTS_PATH + "/"))}


def evaluate(plan: dict, opens: list, caps: list) -> dict:
    """Checks 1 to 6 as {n: (passed, detail)} from the open records and the checked captures in the order of SEQUENCE
    (fewer when the probe stopped); a check whose captures were not taken fails with the detail NOT_REACHED. Each open
    record that has a capture gets its capture_summary under "capture"."""
    first, parts, again = (list(caps) + [None] * len(SEQUENCE))[:len(SEQUENCE)]
    classes = [smoke_cube.classes(cap) for cap in caps]
    for record, cap, found in zip(opens, caps, classes):
        record["capture"] = capture_summary(cap, found)
    empty, switched = plan["draws"][EMPTY[1]], plan["draws"][PARTS[1]]
    checks = {1: check_open(opens)}
    if first is not None and parts is not None:
        checks[2] = check_parts(classes[1], classes[0])
    if parts is not None:
        checks[3] = check_hidden(parts, switched["base"], switched["manifest"], switched["path_value"])
    if first is not None and again is not None:
        checks[4] = check_switch(first, again, empty["path_value"])
    if first is not None and parts is not None:
        checks[5] = check_paths([(EMPTY[0], first, empty["path_value"]), (PARTS[0], parts, switched["path_value"])])
    checks[6] = check_timing(opens)
    return {n: checks.get(n, (False, dict(NOT_REACHED))) for n in range(1, 7)}


def say_check(n: int, passed: bool, detail: dict) -> None:
    """Print "CHECK <n> PASS|FAIL <title>: <detail as JSON>"."""
    isaac_app.say(f"CHECK {n} {'PASS' if passed else 'FAIL'} {TITLES[n]}: {json.dumps(detail)}")


def versions(isaac: dict) -> dict:
    """The tool versions of the run: python, numpy, cv2 (encode's), USD (pxr.Usd.GetVersion()) and the isaacsim
    version and build (isaac, render_frames.isaac_release's)."""
    import cv2
    from pxr import Usd
    return {"python": platform.python_version(), "numpy": np.__version__, "cv2": cv2.__version__,
            "usd": ".".join(str(part) for part in Usd.GetVersion()), "isaacsim": isaac["version"],
            "isaac_build": isaac["build"]}


def write_report(folder: str, report: dict) -> str:
    """Make folder (paths.make_folder) and create report.json in it (paths.write_new of paths.json_bytes); returns the
    file's path. FileExistsError with the rename instruction, before anything is made, when folder exists: a run
    folder is never reused."""
    if os.path.lexists(paths.check_writable(folder)):
        raise FileExistsError(f"{folder} exists already; {paths.rename_text(folder)}")
    paths.make_folder(folder)
    path = f"{folder}/report.json"
    paths.write_new(path, paths.json_bytes(report))
    return path


def run(app, plan: dict, places_before: dict, began: float) -> None:
    """Everything after start(): the opens of SEQUENCE (new_record and open_draw, which releases the earlier open's
    render product first), the checks (evaluate, and smoke_cube.check_places with places_before for check 7), their
    CHECK lines, report.json (write_report) and the end: PROBE PASS when every check passed; otherwise
    isaac_app.Refusal, the one that stopped the opens or one naming the failed checks, raised after the report is
    written."""
    timings = {"start_s": isaac_app.seconds(began)}
    isaac_app.say(f"STARTED after {timings['start_s']} s")
    opens, caps, products, current, stopped = [], [], [], None, None
    try:
        for key, draw in SEQUENCE:
            record = new_record(plan, key, draw)
            opens.append(record)
            current, cap = open_draw(app, plan, record, products, current)
            caps.append(cap)
            isaac_app.say(f"opened {draw} at {key}: open {record['open_s']} s, first capture "
                          f"{record['first_capture_s']} s")
    except isaac_app.Refusal as refusal:
        opens[-1]["refusal"] = refusal.reason
        stopped = refusal
    checks = evaluate(plan, opens, caps)
    checks[7] = smoke_cube.check_places(places_before)
    timings["total_s"] = isaac_app.seconds(began)
    for n, (passed, detail) in checks.items():
        say_check(n, passed, detail)
    failed = [str(n) for n, (passed, _) in checks.items() if not passed]
    report = {"probe": "stage switching", "dataset": DATASET, "pass": not failed,
              "checks": {str(n): {"title": TITLES[n], "pass": passed, **detail}
                         for n, (passed, detail) in checks.items()},
              "sequence": [{"key": key, "draw": draw} for key, draw in SEQUENCE], "opens": opens,
              "stopped": None if stopped is None else {"key": stopped.key, "reason": stopped.reason},
              "inputs": plan["inputs"], "timings_s": timings, "settings": {"launch": isaac_app.launch_config()},
              "instance_annotator": isaac_app.INSTANCE_ANNOTATOR, "code": plan["code"],
              "versions": versions(plan["isaac"])}
    path = write_report(plan["folder"], report)
    isaac_app.say(f"wrote {path}")
    if stopped is not None:
        raise stopped
    if failed:
        raise isaac_app.Refusal(f"check{'s' if len(failed) > 1 else ''} {', '.join(failed)} failed; the checks are "
                                f"in {path}")
    isaac_app.say("PROBE PASS")


def main(argv: list[str] | None = None) -> int:
    """The exit code. parse_args, load_plan and smoke_cube.place_sizes() before start(); then run() in
    isaac_app.run_session, which finishes with exit code 0 when every check passed and 1 after a refusal, a failed
    check or a Python error. Under Kit's fast shutdown the session's finish() ends the process, so main returns only
    with a stand-in finish."""
    parse_args(argv)
    plan = load_plan()
    isaac_app.say(f"the report goes to {plan['folder']}/report.json")
    places_before = smoke_cube.place_sizes()
    began = time.perf_counter()
    return isaac_app.run_session(lambda app: run(app, plan, places_before, began))


if __name__ == "__main__":
    main()
