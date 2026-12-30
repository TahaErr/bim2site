"""Isaac probe of the site content (M3 Task 13): Task 12's draw stages with their site layers, the switches of the
added kinds, the look and the floor dirt, the realistic materials on the plates of site_probe_stage.py, the cost of
the heaviest stage and the carry-over against M2, measured in one Isaac Sim 6.2 session.

    PYTHONIOENCODING=utf-8 D:/isaac/env/python.exe -B scripts/isaac/probe_site.py [--without-live-look]
    PYTHONIOENCODING=utf-8 D:/isaac/env/python.exe -B scripts/isaac/probe_site.py --report-from <run folder>

The session follows SEQUENCE: the carryover stages, the plates, then the full stages, with the floor dirt's binding
switches last. The draw stages are the inset stages of OPENS from STAGES (D:/isaac/out/m3/<variant>/stages/gercekci-v2/
<draw>/inset/), each at the poses of its frames in FRAMES_JSON (OUT_DIR/m3/gercekci-v2/frames.json). Each stage opens
as the inset pass opens a draw: the earlier open's rgb product released, render_frames.open_draw (the earlier label
product released, the stage, the reset of the render settings, the camera at the first frame, the label and depth
product, its warm-ups) and render_frames.attach_rgb (the rgb product of render_frames.rgb_choice, the fixed exposure,
its warm-ups). Every capture that a check compares is a shot, taken as the inset pass takes a frame: SETTLE_CAPTURES
settle captures of both products after the pose or the session-layer switch, then two captures, each right after the
read-back of both products' settings (render_frames.checked_capture), that must repeat (render_frames.repeat_difference
of the inset pass, then render_frames.hdr_difference); a shot that does not repeat fails the checks that use it. Labels
are compared as encoded classes and values (encode.encode_semantic, and encode.encode_instance through the union of
the base manifest's and the draw manifest's path_value, which holds the site layer's), never as raw ids. Every switch
is an edit of the session layer: a kind's visibility, the look's variant selection, the floor dirt's bindings; each is
read back after the edit and cleared again after its shot. The stages and their layers are never saved.

The checks, each printed as "CHECK <n> PASS|FAIL <title>: <detail as JSON>" and written to report.json, FAIL results
included:
1. open (check_open): the four stages of OPENS opened; the stage file, the base USD file and manifest and the site
   layer and its record have their manifests' sha256; the root layer sublayers the site layer and the base, in that
   order; /rtx/post/aa/op read 0 after the reset; each open made a new render product.
2. instances (check_instances): at every pose of every stage, each path that the instance idToLabels names lies in
   the union of path_value, each site path is a mesh that an item lists and maps to its item's value (and every item's
   meshes map to its value in both manifests), and each pixel of a site item has its item's class.
3. switches (check_switches): on SWITCH_DRAW, each added kind with items, made invisible in turn, removes exactly the
   values of its items that the pose showed, and every pixel that showed none of them keeps its class, value and
   depth (switch_findings); a kind with no pixel at any pose is reported as not tested, and at least one kind must be
   tested.
4. look (check_look): on LOOK_DRAW, the look switched to "realistic" and back leaves classes, values and depth
   bit-equal, while the HDR under "realistic" is not close to the HDR under "browser" (render_frames.hdr_close), at
   every pose; the seconds of each switch are recorded. With --without-live-look the live switch is left out and the
   check fails with LIVE_LOOK_CRASH as its reason (the switch back crashed the GPU in run 1 and in a diagnostic run).
   Either way its detail carries look_by_open, which decides nothing: at each frame, DIRT_DRAW's base shot (the
   realistic look selected at open, the floor dirt on) against LOOK_DRAW's (the browser look selected at open), over
   the pixels where the full stage shows no added kind's item.
5. dirt (check_dirt): on DIRT_DRAW, the dirt switched off (each dirt slab's mesh, whole, bound to its "off" material
   in the session layer, M3 Task 13's late round) leaves
   classes, values and depth bit-equal, and the HDR over the slab-top pixels (slab_top_mask: a dirt slab's floor-top
   pixels seen from above, their normal from the depth) changes at every pose that shows any, and at least one pose
   shows some; every idToLabels path lies in the union of path_value.
6. materials (check_materials): on the probe stage (site_probe_stage.py's manifest PROBE_MANIFEST, its own scene id),
   each twin takes a settled reading (probe_look's: captures until two readings in a row agree within SETTLE_TOL,
   after at least SETTLE_MIN) of its plate's pixels (probe_look.plate_reading) and reads plate_prediction of its
   colour map's mean within PLATE_TOL per channel (plate_ok, a channel below plate_floor judged within that absolute
   amount); the realistic plate's settled reading, its surface_prediction, their ratio and the specular share are
   recorded and decide nothing.
7. cost (check_cost): nvidia-smi's GPU memory and this process's memory before the open, after the open and after
   the shots of the heaviest full stage (the most site triangles), the memory left free, and the seconds per capture;
   recorded with no limit, passing when the three readings were taken.
8. carry-over (check_carry): on CARRY_DRAW, at each of its frames, the encoded classes and values equal M2's sem.png
   and inst.png of the key (M2_ENCODED/<key>/, each checked against its enc.json sha256) and the depth equals the
   depth of M2's raw.npz (M2_RAW/<key>/), on every pixel where the M3 shot shows no site item (carry_findings); where
   they differ, difference_detail records which classes and values, whether on the dirt slabs' floor tops, and by how
   much.

A process that dies (a GPU crash) leaves the progress files that save_progress writes after each frame and after the
plates; --report-from writes the run's report.json from the last of them (report_from_progress) without Isaac.
A refusal after start() (a stage that does not open, the anti-aliasing or rgb settings, a pose) stops the probe there:
the checks whose shots were not taken fail with the detail NOT_REACHED, the report is written and the refusal ends the
session with its STOP line and exit code 1. Any other error does the same, with its type and text in the report's
"error". When every check passes the probe prints PROBE PASS and exits 0; otherwise a refusal naming the failed checks
ends it with exit code 1 after the report is written.

The report goes to D:/isaac/out/m3/probe/site_run_<n>/report.json, n one above the highest of the run folders there
(run_folder); the folder is made before start() (make_run_folder). Before start() the probe reads and checks its
inputs (load_plan) and stops with SystemExit on a problem. Engine-free parts, tested in the project environment:
plate_prediction(albedo, el) -> tuple, plate_floor(el) -> float, plate_ok(reading, prediction, el) -> bool,
surface_prediction(albedo, roughness, ior, el, view_deg) -> dict, encoded(cap, path_value) -> dict,
differ_counts(a, b, keep) -> dict, switch_findings(base, off, kind_values) -> dict, slab_top_mask(inst, depth, pose,
values) -> ndarray and below_camera (the same arguments), hdr_changed(hdr, reference, mask) -> dict,
carry_findings(m3, m2, site_values) -> dict, difference_detail(m3, m2, keep, slab_values, top) -> dict,
instance_findings(cap, enc, entry) -> dict, parse_smi(gpu_text, apps_text, pid) -> dict, gpu_memory() -> dict,
run_folder(root) -> str, save_progress(plan, state, step, label), late_reading(opened, rgb, key, state, reference_hdr)
-> dict (with stand-ins for the captures), look_by_open(full, carry, added_values) -> dict, session(app, plan, state)
and run(app, plan, began) with stand-ins, report_from_progress(plan, folder) -> str, parse_args(argv), build_report
and the check functions of CHECKS, each (plan, state) -> (passed, detail). After each frame, and after the plates,
save_progress writes the state so far beside the report (progress_<step>_<label>.json), so that a session that dies
leaves what it measured; checks 4 and 5 also take a late reading after their material switch (LATE_CAPTURES more
captures, record only). At module level the probe imports only standard modules, numpy, isaac_app, paths and
render_frames; encode, labels, look, pbr and probe_look load inside the functions that use them, and pxr and Isaac's
modules inside the Isaac calls, after start(). Files are read through paths.check_allowed and written through
paths.check_writable; nvidia-smi runs as a subprocess.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time

import numpy as np

import isaac_app
import paths
import render_frames

DATASET = "gercekci-v2"
FLAVOUR = "inset"
FRAMES_JSON = os.path.join(paths.OUT_DIR, "m3", DATASET, "frames.json")
STAGES = {variant: f"{paths.ISX_OUT}/m3/{variant}/stages/{DATASET}" for variant in ("carryover", "full")}
PROBE_MANIFEST = f"{paths.ISX_OUT}/m3/probe/site_stage/manifest.json"
PROBE_DIR = f"{paths.ISX_OUT}/m3/probe"               # the runs: site_run_<n>/report.json
RUN_PREFIX = "site_run_"
M2_ENCODED = f"{paths.ISX_OUT}/m2/encoded/{DATASET}"  # <key>/enc.json, sem.png, inst.png
M2_RAW = f"{paths.ISX_OUT}/m2/raw/{DATASET}"          # <key>/raw.npz
OPENS = ("carryover/c052_d09", "carryover/c000_d06", "full/c000_d06", "full/c040_d02")   # <variant>/<draw>
SWITCH_DRAW = "full/c040_d02"                         # check 3
LOOK_DRAW = "carryover/c000_d06"                      # check 4
DIRT_DRAW = "full/c000_d06"                           # check 5
CARRY_DRAW = "carryover/c000_d06"                     # check 8
PROBE = "probe"                                       # check 6's name in state["reached"]
# the session's order: the carryover stages, the plates, then the full stages, the floor dirt's binding switches last
SEQUENCE = ("carryover/c052_d09", "carryover/c000_d06", PROBE, "full/c040_d02", "full/c000_d06")
# why --without-live-look leaves check 4's live switch out (LOG.md, 8 Dec 2026, 20:20 and 20:25)
LIVE_LOOK_CRASH = ("the live switch from the realistic look back to the browser look crashed the GPU (a page fault, "
                   "Vulkan ERROR_DEVICE_LOST) in the probe's run 1 and again in the diagnostic run of the look switch")
SITE_PATH = "/World/Site"
BINDING = "material:binding"
PLATE_TOL = 0.05                                      # check 6: a twin's reading within 5 % of its prediction
FLOOR_NZ = 0.9                                        # a floor top's normals have z above this (the floor_top rule)
LATE_CAPTURES = 5                                     # record only: captures before a material switch's late reading
FLOOR_SHARE = 0.005                                   # x sun_intensity / pi: the absolute floor of a dark channel
SMI_GPU = ("nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits")
SMI_APPS = ("nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits")
TITLES = {1: "open", 2: "instances", 3: "switches", 4: "look", 5: "dirt", 6: "materials", 7: "cost", 8: "carry-over"}
NOT_REACHED = {"reached": False}               # the detail of a check whose shots were not taken
# probe_site.py and every scripts/isaac module that it imports, directly or through another module
CODE_FILES = ("probe_site.py", "isaac_app.py", "camera.py", "paths.py", "render_frames.py", "frame_ref.py",
              "probe_look.py", "look.py", "jsnum.py", "encode.py", "labels.py", "pbr.py", "clutter.py", "parts.py",
              "states.py", "site_extra.py")


# --- the predictions of check 6 ---------------------------------------------------------------------------------------

def plate_prediction(albedo, el) -> tuple:
    """The HDR reading of a specular-free plate of linear albedo (r, g, b) with the sun of elevation el (degrees) on
    its normal: look.sun_intensity(el) x look.sun_colour(el) x albedo / pi per channel."""
    import look
    e = look.sun_intensity(el)
    return tuple(e * c * a / math.pi for c, a in zip(look.sun_colour(el), albedo))


def plate_floor(el) -> float:
    """The absolute tolerance of a channel whose prediction lies below it: FLOOR_SHARE x look.sun_intensity(el) / pi."""
    import look
    return FLOOR_SHARE * look.sun_intensity(el) / math.pi


def plate_ok(reading, prediction, el) -> bool:
    """True when each channel of reading lies within PLATE_TOL of prediction's, or, for a channel whose prediction
    lies below plate_floor(el), within plate_floor(el) of it."""
    floor = plate_floor(el)
    return all(abs(r - p) <= (floor if p < floor else PLATE_TOL * p) for r, p in zip(reading, prediction))


def surface_prediction(albedo, roughness, ior, el, view_deg) -> dict:
    """RTX's UsdPreviewSurface (metallic 0, no clearcoat) of linear albedo, roughness and ior with the sun of elevation
    el on the plate's normal and the camera view_deg off it, per channel: {"diffuse": E x (1 - F) x albedo / pi,
    "specular": E x F D G / (4 cos view), "total": their sum}, E = look.sun_intensity(el) x look.sun_colour(el), F the
    exponent-5 curve from pbr.f0(ior) to 1 at the half vector (view_deg / 2 off the normal), D the GGX lobe and G the
    camera's Smith term with alpha = roughness^2 (the light's term is 1 on the normal)."""
    import look
    import pbr
    e = [look.sun_intensity(el) * c for c in look.sun_colour(el)]
    f0 = pbr.f0(ior)
    ch = math.cos(math.radians(view_deg / 2))
    f = f0 + (1 - f0) * (1 - ch) ** 5
    a2 = roughness ** 4
    d = a2 / (math.pi * (ch * ch * (a2 - 1) + 1) ** 2)
    cv = math.cos(math.radians(view_deg))
    g = 2 * cv / (cv + math.sqrt(a2 + (1 - a2) * cv * cv))
    spec = f * d * g / (4 * cv)
    diffuse = [e[k] * (1 - f) * albedo[k] / math.pi for k in range(3)]
    specular = [e[k] * spec for k in range(3)]
    return {"diffuse": diffuse, "specular": specular, "total": [a + b for a, b in zip(diffuse, specular)]}


# --- the comparisons --------------------------------------------------------------------------------------------------

def encoded(cap: dict, path_value: dict) -> dict:
    """A shot's capture as checks 3 to 5 and 8 compare it: {"sem": encode.encode_semantic's class codes, "inst":
    encode.encode_instance's values through path_value, "depth": its depth}; {"refusal": encode's ValueError text}
    when a map cannot be encoded (a path outside path_value, a joined label)."""
    import encode
    try:
        return {"sem": encode.encode_semantic(*cap["sem"]), "inst": encode.encode_instance(*cap["inst"], path_value),
                "depth": cap["depth"]}
    except ValueError as refusal:
        return {"refusal": str(refusal)}


def _differ_mask(a, b):
    """(H, W) bool: the values whose bytes differ between a and b (a NaN equals a NaN of the same bits, 0.0 differs
    from -0.0); None when their shapes or dtypes differ."""
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return None
    rows = (a.size, a.itemsize)
    return (a.view(np.uint8).reshape(rows) != b.view(np.uint8).reshape(rows)).any(axis=1).reshape(a.shape)


def _differ(a, b, keep) -> int:
    """The number of values (of keep, a bool mask of their shape, or all when None) whose bytes differ between a and
    b (_differ_mask); -1 when their shapes or dtypes differ."""
    differ = _differ_mask(a, b)
    if differ is None:
        return -1
    return int(np.count_nonzero(differ if keep is None else differ & keep))


def differ_counts(a: dict, b: dict, keep=None) -> dict:
    """{"sem_differ", "inst_differ", "depth_differ"}: the pixels of keep (all when None) whose class, value or depth
    bytes differ between the encoded shots a and b (encoded's); -1 for a part whose shapes or dtypes differ."""
    return {f"{part}_differ": _differ(a[part], b[part], keep) for part in ("sem", "inst", "depth")}


def switch_findings(base: dict, off: dict, kind_values) -> dict:
    """Check 3 at one pose, from the encoded shots with every kind shown (base) and with one kind off (off) and the
    values of that kind's items: {"shown": the kind's values in base, "removed": the values in base that off lacks,
    "left": the kind's values still in off, "pixels": base's pixels of the kind, the differ_counts over every other
    pixel, "tested": whether base showed the kind, "pass": removed equals shown, nothing is left and no other pixel
    changed}."""
    kind = {int(v) for v in kind_values}
    shown_mask = np.isin(base["inst"], sorted(kind))
    in_base, in_off = set(np.unique(base["inst"]).tolist()), set(np.unique(off["inst"]).tolist())
    shown, removed, left = sorted(in_base & kind), sorted(in_base - in_off), sorted(in_off & kind)
    counts = differ_counts(base, off, ~shown_mask)
    return {"shown": shown, "removed": removed, "left": left, "pixels": int(np.count_nonzero(shown_mask)), **counts,
            "tested": bool(shown), "pass": removed == shown and not left and all(v == 0 for v in counts.values())}


def _surface(inst, depth, pose: dict, values) -> tuple:
    """(hit, points): hit the (H, W) pixels whose instance value is one of values and whose depth is finite and
    positive; points (H, W, 3) their surface points less the camera's position, the depth along the optical axis
    (distance_to_image_plane) times the pixel's direction (encode.pixel_directions), 0 elsewhere."""
    import encode
    inst, depth = np.asarray(inst), np.asarray(depth, np.float64)
    hit = np.isin(inst, sorted(int(v) for v in values)) & np.isfinite(depth) & (depth > 0)
    rows, cols = np.nonzero(hit)
    points = np.zeros(inst.shape + (3,))
    points[rows, cols] = encode.pixel_directions(pose, rows, cols) * depth[rows, cols, None]
    return hit, points


def below_camera(inst, depth, pose: dict, values) -> np.ndarray:
    """(H, W) bool: the pixels of _surface's hit whose surface point lies below the camera."""
    hit, points = _surface(inst, depth, pose, values)
    return hit & (points[..., 2] < 0)


def slab_top_mask(inst, depth, pose: dict, values) -> np.ndarray:
    """(H, W) bool: the pixels of a floor top of a slab whose instance value is one of values, seen from above: the
    pixel, its right neighbour and its lower neighbour hold the same value and finite positive depths (_surface), the
    normal of the three surface points has a z component above FLOOR_NZ of its length (the rule of the former
    floor_top subsets) and the point lies below the camera; a soffit (above the camera) and a slab's side faces are
    not, nor are the last row and column. Check 5's positive control: since the late round whole slabs, soffits and
    edges included, take the floor dirt, but a top is where it must show."""
    inst = np.asarray(inst)
    hit, points = _surface(inst, depth, pose, values)
    top = np.zeros(inst.shape, bool)
    here = points[:-1, :-1]
    normal = np.cross(points[:-1, 1:] - here, points[1:, :-1] - here)
    length = np.linalg.norm(normal, axis=-1)
    same = (hit[:-1, :-1] & hit[:-1, 1:] & hit[1:, :-1] & (inst[:-1, :-1] == inst[:-1, 1:])
            & (inst[:-1, :-1] == inst[1:, :-1]))
    top[:-1, :-1] = same & (length > 0) & (np.abs(normal[..., 2]) > FLOOR_NZ * length) & (here[..., 2] < 0)
    return top


def hdr_changed(hdr, reference, mask) -> dict:
    """{"pixels": mask's pixels, "outside": those of them outside render_frames' per-pixel tolerance, "changed": hdr
    over mask is not close to reference over mask (render_frames.hdr_close), None when mask holds no pixel}."""
    n = int(np.count_nonzero(mask))
    if not n:
        return {"pixels": 0, "outside": 0, "changed": None}
    a, b = np.asarray(hdr)[mask][None], np.asarray(reference)[mask][None]
    return {"pixels": n, "outside": render_frames.hdr_outside(a, b), "changed": not render_frames.hdr_close(a, b)}


def carry_findings(m3: dict, m2: dict, site_values) -> dict:
    """Check 8 at one frame, from the encoded M3 shot and M2's encoded sem and inst and raw depth (the same keys):
    {"site_pixels": the pixels where m3 shows a site item (an instance value of site_values), "compared": the others,
    their differ_counts, "pass": none differs}."""
    site = np.isin(m3["inst"], sorted(int(v) for v in site_values))
    counts = differ_counts(m3, m2, ~site)
    return {"site_pixels": int(np.count_nonzero(site)), "compared": int(np.count_nonzero(~site)), **counts,
            "pass": all(v == 0 for v in counts.values())}


def _pairs(before, after, mask) -> list:
    """The ten most frequent (before, after) value pairs over mask, as [before, after, count], most frequent first."""
    if not mask.any():
        return []
    found, counts = np.unique(np.stack([before[mask], after[mask]], axis=1), axis=0, return_counts=True)
    order = np.argsort(-counts, kind="stable")[:10]
    return [[int(found[i][0]), int(found[i][1]), int(counts[i])] for i in order]


def difference_detail(m3: dict, m2: dict, keep, slab_values, top) -> dict:
    """Check 8's record of where an encoded M3 shot differs from M2's over the pixels of keep (all when None); it
    decides nothing: {"pixels": the pixels whose class, value or depth bytes differ, "sem_pairs" and "inst_pairs": the
    ten most frequent (M2, M3) class and value pairs among the class and value differences, "on_slabs": differing
    pixels whose M2 value is one of slab_values, "on_slab_tops": those of them in top (slab_top_mask's),
    "depth_max_abs": the largest absolute depth difference where both depths are finite (None without one),
    "depth_not_finite": differing depths with one side not finite}; {"comparable": False} when shapes or dtypes
    differ."""
    masks = {part: _differ_mask(m3[part], m2[part]) for part in ("sem", "inst", "depth")}
    if any(mask is None for mask in masks.values()):
        return {"comparable": False}
    keep = np.ones(np.shape(m3["inst"]), bool) if keep is None else np.asarray(keep, bool)
    sem, inst, depth = (masks[part] & keep for part in ("sem", "inst", "depth"))
    differ = sem | inst | depth
    a, b = np.asarray(m3["depth"], np.float64), np.asarray(m2["depth"], np.float64)
    finite = np.isfinite(a) & np.isfinite(b)
    on_slabs = differ & np.isin(m2["inst"], sorted(int(v) for v in slab_values))
    both = depth & finite
    return {"pixels": int(np.count_nonzero(differ)), "sem_pairs": _pairs(m2["sem"], m3["sem"], sem),
            "inst_pairs": _pairs(m2["inst"], m3["inst"], inst), "on_slabs": int(np.count_nonzero(on_slabs)),
            "on_slab_tops": int(np.count_nonzero(on_slabs & top)),
            "depth_max_abs": float(np.max(np.abs(a[both] - b[both]))) if both.any() else None,
            "depth_not_finite": int(np.count_nonzero(depth & ~finite))}


def instance_findings(cap: dict, enc: dict, entry: dict) -> dict:
    """Check 2 at one shot, from its capture, its encoding (encoded's) and its stage's entry of the plan ("path_value",
    "mesh_value" {site mesh path: its item's value} and "site_class" {item value: class name}): {"paths": the number of
    prim paths that the instance idToLabels names, "missing": those not in path_value, "site_paths": the number under
    SITE_PATH, "unlisted": site paths that no item lists, "wrong_value": site paths whose path_value is not their
    item's value, "class_mismatch": the pixels of a site item whose class is not its item's (None without an
    encoding), "refusal": encode's refusal or None}."""
    import encode
    import labels
    named = sorted({path for path in cap["inst"][1].values() if path not in encode.NO_LABEL})
    site = [path for path in named if isinstance(path, str) and path.startswith(SITE_PATH + "/")]
    mismatch = None
    if "refusal" not in enc:
        mismatch = 0
        present = np.unique(enc["inst"])
        for value in (int(v) for v in present if int(v) in entry["site_class"]):
            codes = enc["sem"][enc["inst"] == value]
            mismatch += int(np.count_nonzero(codes != labels.CODE[entry["site_class"][value]]))
    return {"paths": len(named), "missing": [path for path in named if path not in entry["path_value"]],
            "site_paths": len(site), "unlisted": [path for path in site if path not in entry["mesh_value"]],
            "wrong_value": [path for path in site if path in entry["mesh_value"]
                            and entry["path_value"].get(path) != entry["mesh_value"][path]],
            "class_mismatch": mismatch, "refusal": enc.get("refusal")}


def _mib(text: str):
    """A whole number of MiB from nvidia-smi's text, None for "[N/A]" or anything else that is no number."""
    try:
        return int(float(text.strip()))
    except (ValueError, OverflowError):
        return None


def parse_smi(gpu_text: str, apps_text: str, pid: int) -> dict:
    """{"used_mib", "total_mib", "free_mib", "process_mib"} from nvidia-smi's csv (noheader, nounits) of the first
    GPU's memory.used and memory.total and of the compute apps' pid, process_name and used_memory: process_mib is the
    used_memory of the app with pid, None when it is not listed or nvidia-smi gives no number ([N/A] under WDDM)."""
    first = (gpu_text.strip().splitlines() or [","])[0].split(",")
    used, total = _mib(first[0]), _mib(first[1]) if len(first) > 1 else None
    process = None
    for line in apps_text.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 3 and parts[0] == str(pid):
            process = _mib(parts[-1])
    return {"used_mib": used, "total_mib": total, "free_mib": None if None in (used, total) else total - used,
            "process_mib": process}


def gpu_memory() -> dict:
    """nvidia-smi's reading now (parse_smi of SMI_GPU and SMI_APPS with this process's pid, their text decoded with
    errors="replace"), with "at_s" (the time.perf_counter() value); {"error": its text} whatever goes wrong (no
    program, a timeout, output lost by its reader, a parse error), so that a reading that is recorded only never stops
    the session."""
    try:
        gpu, apps = (subprocess.run(list(command), capture_output=True, text=True, errors="replace", timeout=60,
                                    check=True).stdout for command in (SMI_GPU, SMI_APPS))
        if gpu is None or apps is None:
            raise ValueError("nvidia-smi gave no output")
        return {**parse_smi(gpu, apps, os.getpid()), "at_s": round(time.perf_counter(), 2)}
    except Exception as error:                  # recorded only: never a reason to stop the session
        return {"error": f"{type(error).__name__}: {error}"}


# --- the plan, before start() -----------------------------------------------------------------------------------------

def run_folder(root: str = PROBE_DIR) -> str:
    """root/site_run_<n>, with n one above the highest n among the entries of root named site_run_<n>, alone or
    followed by a dot (a renamed run), and 1 when there is none or root does not exist; root is listed through
    paths.check_allowed. A gap is never filled, so an existing run folder is never reused."""
    names = os.listdir(paths.check_allowed(root)) if os.path.isdir(root) else []
    found = [int(match.group(1)) for match in (re.match(rf"{RUN_PREFIX}(\d+)(?:\.|$)", name) for name in names)
             if match]
    return f"{root}/{RUN_PREFIX}{max(found, default=0) + 1}"


def make_run_folder(folder: str) -> None:
    """probe_look.make_run_folder: the run's folder made before Isaac Sim starts; FileExistsError with the rename
    instruction when it exists."""
    import probe_look
    probe_look.make_run_folder(folder)


def _read(path: str, what: str) -> tuple:
    """(the JSON content of the file at path, the sha256 of its bytes), read once through paths.read_bytes; SystemExit
    naming what when the file is missing, and naming the file when it is not valid JSON."""
    try:
        raw = paths.read_bytes(path)
    except FileNotFoundError:
        raise SystemExit(f"no {what}: {paths.shown(path)}") from None
    try:
        return json.loads(raw), paths.sha256(raw)
    except ValueError as error:                # json.JSONDecodeError, UnicodeDecodeError
        raise SystemExit(f"{paths.shown(path)}: not valid JSON ({error})") from None


def _entry(name: str, records: list, stages: dict, bases: dict, inputs: dict) -> dict:
    """The plan's entry of one stage of OPENS (load_plan)."""
    variant, draw = name.split("/")
    path = f"{stages[variant]}/{draw}/{FLAVOUR}/manifest.json"
    manifest, manifest_sha256 = _read(path, f"the {variant} {FLAVOUR} manifest of {draw}")
    if (manifest.get("dataset"), manifest.get("draw"), manifest.get("flavour")) != (DATASET, draw, FLAVOUR):
        raise SystemExit(f"{paths.shown(path)} is not the {FLAVOUR} stage of {DATASET}'s draw {draw}")
    if manifest.get("scene_draw") != records[0].get("scene_draw"):
        raise SystemExit(f"{name}: the manifest's scene_draw differs from frames.json's")
    if not isinstance(manifest.get("site"), dict):
        raise SystemExit(f"{paths.shown(path)} names no site layer")
    site, site_sha256 = _read(manifest["site"]["manifest"], f"the site record of {name}")
    if (site.get("dataset"), site.get("draw"), site.get("variant")) != (DATASET, draw, variant):
        raise SystemExit(f"{paths.shown(manifest['site']['manifest'])} is not the {variant} site of {draw}")
    base_path = manifest["base"]["manifest"]
    if base_path not in bases:
        bases[base_path] = _read(base_path, f"the base manifest of {name}")
    base, base_sha256 = bases[base_path]
    if base.get("scene_id") != paths.SCENE_ID:
        raise SystemExit(f"{paths.shown(base_path)} is not a base manifest of the scene {paths.SCENE_ID}")
    shared = sorted(set(base["path_value"]) & set(manifest["path_value"]))
    if shared:
        raise SystemExit(f"{name}: the base manifest and the draw manifest both name {', '.join(shared[:5])}")
    for what, usd in (("stage file", manifest["usd"]), ("base USD file", manifest["base"]["usd"]),
                      ("site layer", manifest["site"]["usd"])):
        if not os.path.isfile(paths.check_allowed(usd)):
            raise SystemExit(f"{name}: no {what} {usd}")
    items = site["items"]
    mesh_value = {mesh: item["id"] + 1 for item in items for mesh in item["meshes"]}
    static = [f"{mesh}: {where} gives {table.get(mesh)!r}, its item {value}" for mesh, value in mesh_value.items()
              for where, table in (("site.json", site["path_value"]), ("the draw manifest", manifest["path_value"]))
              if table.get(mesh) != value]
    kinds = {kind: [item["id"] + 1 for item in items if item["group"] == "added" and item["kind"] == kind]
             for kind, entry in site["groups"]["added"]["kinds"].items() if entry["path"] is not None}
    inputs["manifests"][name] = {"stage": {"path": path, "sha256": manifest_sha256},
                                 "site": {"path": manifest["site"]["manifest"], "sha256": site_sha256},
                                 "base": {"path": base_path, "sha256": base_sha256}}
    return {"name": name, "variant": variant, "draw": draw, "frames": records, "manifest": manifest,
            "path_value": {**base["path_value"], **manifest["path_value"]}, "mesh_value": mesh_value,
            "site_class": {item["id"] + 1: item["cls"] for item in items}, "site_values": sorted(mesh_value.values()),
            "kinds": kinds, "kind_paths": {kind: site["groups"]["added"]["kinds"][kind]["path"] for kind in kinds},
            "dirt": site["dirt"], "looks": site["looks"], "settings": site["settings"],
            "triangles": site["counts"]["triangles"], "static": static}


def load_plan(frames_path: str = FRAMES_JSON, stages: dict | None = None, probe_manifest: str = PROBE_MANIFEST,
              probe_dir: str = PROBE_DIR, m2_encoded: str = M2_ENCODED, m2_raw: str = M2_RAW) -> dict:
    """Everything that the session needs, read and checked before start(); SystemExit names the first problem:
    frames.json is not DATASET's on paths.SCENE_ID or holds no frame with a pose for a draw of OPENS; a stage's
    manifest, its site record or its base manifest is missing, not of its draw, variant or scene, or the base and the
    draw manifest share a path; a stage, base or site file is missing; M2's enc.json, sem.png, inst.png or raw.npz of
    a frame of CARRY_DRAW is missing; the probe stage's manifest is missing, its stage file does not have its sha256,
    its pbr.json is no longer the one it was written from, or a plate has no colour mean. Returns {"draws": {name: its
    entry: "frames", "manifest", "path_value" (the union), "mesh_value", "site_class", "site_values", "kinds" {kind:
    values}, "kind_paths", "dirt", "looks", "settings", "triangles", "static" (manifest mismatches of check 2)},
    "heaviest" (the full stage with the most site triangles), "probe" (the probe stage's manifest), "m2" {"encoded",
    "raw"}, "inputs" (paths and sha256), "folder" (run_folder(probe_dir)), "code" (paths.code_hashes of CODE_FILES),
    "isaac" (render_frames.isaac_release()), "rgb" (render_frames.rgb_choice())}."""
    stages = STAGES if stages is None else stages
    frames, frames_sha256 = _read(frames_path, "frames.json")
    if not (isinstance(frames, dict) and (frames.get("dataset"), frames.get("scene")) == (DATASET, paths.SCENE_ID)
            and isinstance(frames.get("frames"), list)):
        raise SystemExit(f"{paths.shown(frames_path)}: not the frame list of {DATASET} on the scene {paths.SCENE_ID}")
    inputs = {"frames.json": {"path": paths.posix(frames_path), "sha256": frames_sha256}, "manifests": {}}
    draws, bases = {}, {}
    for name in OPENS:
        draw = name.split("/")[1]
        records = sorted((r for r in frames["frames"] if isinstance(r, dict) and r.get("draw") == draw),
                         key=lambda r: r.get("key", ""))
        if not records or any(not isinstance(r.get("pose"), dict) for r in records):
            raise SystemExit(f"frames.json holds no frame with a pose of the draw {draw}")
        draws[name] = _entry(name, records, stages, bases, inputs)
    for record in draws[CARRY_DRAW]["frames"]:
        for folder, file in ((m2_encoded, "enc.json"), (m2_encoded, "sem.png"), (m2_encoded, "inst.png"),
                             (m2_raw, "raw.npz")):
            if not os.path.isfile(paths.check_allowed(f"{folder}/{record['key']}/{file}")):
                raise SystemExit(f"no M2 {file} of {record['key']} in {folder}")
    probe, probe_sha256 = _read(probe_manifest, "probe stage manifest (site_probe_stage.py)")
    if paths.sha256(paths.read_bytes(probe["usd"])) != probe["usd_sha256"]:
        raise SystemExit(f"{probe['usd']} does not have the sha256 that {paths.shown(probe_manifest)} records")
    if paths.sha256(paths.read_bytes(probe["pbr"]["path"])) != probe["pbr"]["sha256"]:
        raise SystemExit(f"{probe['pbr']['path']} changed since the probe stage was written; write it again")
    if any(not (isinstance(p.get("colour_mean"), list) and len(p["colour_mean"]) == 3) for p in probe["plates"]):
        raise SystemExit(f"{paths.shown(probe_manifest)}: a plate has no colour mean")
    inputs["probe"] = {"path": paths.posix(probe_manifest), "sha256": probe_sha256, "usd": probe["usd"]}
    full = [name for name in OPENS if name.startswith("full/")]
    return {"draws": draws, "heaviest": max(full, key=lambda name: draws[name]["triangles"]), "probe": probe,
            "m2": {"encoded": m2_encoded, "raw": m2_raw}, "inputs": inputs, "folder": run_folder(probe_dir),
            "code": paths.code_hashes(*CODE_FILES), "isaac": render_frames.isaac_release(),
            "rgb": render_frames.rgb_choice()}


# --- the session, after start() ---------------------------------------------------------------------------------------

def new_state() -> dict:
    """The record that the session fills as it goes and the checks read: "opens" (check 1), "probe_open", "products"
    (the render products made), "log" (the label product's readings before each capture), "reached" (the names of the
    stages whose shots all were taken, and PROBE), "instances", "switches", "looks", "dirt", "carry", "plates", "cost",
    "shots" (every shot's name, key, what, repeat and seconds), "look_by_open" (record only: the full stage of the
    floor dirt against the carryover stage of the same draw, frame by frame) and "look_skipped" (why check 4's live
    switch was left out, or None)."""
    return {"opens": [], "probe_open": None, "products": [], "log": [], "reached": set(), "instances": [],
            "switches": [], "looks": [], "dirt": [], "carry": [], "plates": [], "cost": {}, "shots": [],
            "look_by_open": [], "look_skipped": None}


def new_open(entry: dict) -> dict:
    """The record of one stage's open before it opens: its name, the stage file, the sublayers expected (the site
    layer, then the base), the sha256 values that the manifests give ("manifest_sha256") and "opened" False; open_hashes
    adds the sha256 of the files' bytes once the record is in state["opens"]."""
    m = entry["manifest"]
    return {"name": entry["name"], "stage": m["usd"], "sublayers_expected": [m["site"]["usd"], m["base"]["usd"]],
            "manifest_sha256": {"stage": m["usd_sha256"], "base_usd": m["base"]["usd_sha256"],
                                "base_manifest": m["base"]["manifest_sha256"], "site_usd": m["site"]["usd_sha256"],
                                "site_manifest": m["site"]["manifest_sha256"]},
            "opened": False}


def open_hashes(entry: dict) -> dict:
    """The sha256 of the bytes now of the stage file, the base USD file and manifest and the site layer and record that
    the stage's manifest names (paths.read_bytes), keyed as new_open's manifest_sha256."""
    m = entry["manifest"]
    files = {"stage": m["usd"], "base_usd": m["base"]["usd"], "base_manifest": m["base"]["manifest"],
             "site_usd": m["site"]["usd"], "site_manifest": m["site"]["manifest"]}
    return {key: paths.sha256(paths.read_bytes(path)) for key, path in files.items()}


def open_and_attach(app, usd: str, scene_id: str, first: dict, record: dict, previous: dict | None, rgb: dict,
                    products: list) -> dict:
    """One stage's open as the inset pass opens a draw: previous's rgb product released, render_frames.open_draw (which
    releases previous's label product) and render_frames.attach_rgb. record gets, whether the open finished or a
    Refusal stopped it, "opened" and "sublayers", the timings of open_draw and attach_rgb, "render_product" and
    "new_render_product" (none of products, to which it is added), and the rgb product's paths; "open_done" True once
    the whole sequence finished, so that a later stop is not this open's (run). Returns the open's session (open_draw's,
    with attach_rgb's)."""
    opened: dict = {}
    try:
        if previous is not None and previous.get("rgb") is not None:
            record["rgb_release_s"] = render_frames.release(previous["rgb"], {"hdr": previous["hdr_annotator"]})
        render_frames.open_draw(app, usd, scene_id, first, opened, previous)
        render_frames.attach_rgb(opened, rgb, first)
    finally:
        if "stage" in opened:
            record.update(opened=True, sublayers=[str(p) for p in opened["stage"].GetRootLayer().subLayerPaths])
        record.update({key: opened[key] for key in ("release_s", "after_reset", "open_s", "attach_s", "warm_up_s",
                                                    "rgb_attach_s", "rgb_warm_up_s", "products") if key in opened})
        if "render_product" in opened:
            product = opened["render_product"]
            record["render_product"] = str(product.path)
            record["new_render_product"] = all(product is not earlier for earlier in products)
            products.append(product)
    record["open_done"] = True
    return opened


def shot(opened: dict, rgb: dict, key: str, state: dict, name: str, what: str) -> dict:
    """One compared capture at the camera's pose (module docstring): SETTLE_CAPTURES settle captures of both products,
    then two captures, each right after render_frames.checked_capture's read-backs (the label product's reading goes
    into state["log"]). Returns {"cap": the second capture, "repeat": None when the two repeat, else what differs,
    "settle_s", "capture_s"}; state["shots"] gets {"name", "key", "what", "repeat", "settle_s", "capture_s"}."""
    settle_s, capture_s, caps = [], [], []
    for _ in range(render_frames.SETTLE_CAPTURES):
        step = time.perf_counter()
        render_frames.capture_both(opened, rgb)
        settle_s.append(isaac_app.seconds(step))
    for _ in range(2):
        step = time.perf_counter()
        cap, readings = render_frames.checked_capture(opened, rgb, key, FLAVOUR)
        capture_s.append(isaac_app.seconds(step))
        state["log"].append(readings["before_capture"]["render_product"])
        caps.append(cap)
    repeat = (render_frames.repeat_difference(caps[0], caps[1], FLAVOUR)
              or render_frames.hdr_difference(caps[0]["hdr"], caps[1]["hdr"]))
    state["shots"].append({"name": name, "key": key, "what": what, "repeat": repeat, "settle_s": settle_s,
                           "capture_s": capture_s})
    return {"cap": caps[1], "repeat": repeat, "settle_s": settle_s, "capture_s": capture_s}


def settle(opened: dict, rgb: dict) -> None:
    """SETTLE_CAPTURES settle captures of both products (render_frames.capture_both), as the brief's capture rule asks
    after every pose and every session-layer switch, the restores included (Task 13's ledger: it did not cure the
    labels' lag after a restore, which the record keeps)."""
    for _ in range(render_frames.SETTLE_CAPTURES):
        render_frames.capture_both(opened, rgb)


def _session_layer(stage):
    """A pxr Usd.EditContext of stage's session layer."""
    from pxr import Usd
    return Usd.EditContext(stage, stage.GetSessionLayer())


def set_visibility(stage, path: str, visible: bool) -> str:
    """Author the prim at path's visibility in the session layer, "inherited" when visible and "invisible" otherwise,
    an explicit value both ways; returns its computed visibility afterwards. A kind is never shown again by clearing
    the opinion: a cleared opinion left the restored kind out of Isaac's label annotators, its depth back, until the
    next edit, while an explicit value reached them at the next capture (task-13-check/restore_probe.py)."""
    from pxr import UsdGeom
    image = UsdGeom.Imageable(stage.GetPrimAtPath(path))
    with _session_layer(stage):
        image.CreateVisibilityAttr().Set(UsdGeom.Tokens.inherited if visible else UsdGeom.Tokens.invisible)
    return str(image.ComputeVisibility())


def set_look(stage, looks: dict, value: str | None) -> str:
    """Select the look value in the session layer on the variant set of looks ({"path", "set"}, site.json's), or
    clear that selection again (None); returns the composed selection afterwards."""
    vset = stage.GetPrimAtPath(looks["path"]).GetVariantSets().GetVariantSet(looks["set"])
    with _session_layer(stage):
        if value is None:
            vset.ClearVariantSelection()
        else:
            vset.SetVariantSelection(value)
    return vset.GetVariantSelection()


def set_dirt(stage, meshes: dict, on: bool) -> bool:
    """Bind each slab mesh of meshes ({path: {"off", "on"}}, site.json's dirt record) to its "off" material, or to
    its "on" one, by an explicit target in the session layer, never by removing the opinion (as set_visibility; the
    whole-mesh rebinding that kept its labels in task-13-check/control_probe.py); returns whether every mesh then
    binds its "off" (or, on, its "on") material."""
    from pxr import Sdf
    want = "on" if on else "off"
    with _session_layer(stage):
        for path, pair in meshes.items():
            stage.GetPrimAtPath(path).GetRelationship(BINDING).SetTargets([Sdf.Path(pair[want])])
    return all([str(t) for t in stage.GetPrimAtPath(path).GetRelationship(BINDING).GetTargets()] == [pair[want]]
               for path, pair in meshes.items())


def late_reading(opened: dict, rgb: dict, key: str, state: dict, reference_hdr) -> dict:
    """Record only (it decides nothing): LATE_CAPTURES more captures of both products after a material switch's shot,
    then one capture right after render_frames.checked_capture's read-backs (the label product's reading goes into
    state["log"]), and how its HDR compares with the shot's (reference_hdr): {"captures": LATE_CAPTURES + 1,
    "hdr_close": render_frames.hdr_close, "outside": render_frames.hdr_outside}. A material or a texture that was still
    loading when the shot was taken shows here."""
    for _ in range(LATE_CAPTURES):
        render_frames.capture_both(opened, rgb)
    cap, readings = render_frames.checked_capture(opened, rgb, key, FLAVOUR)
    state["log"].append(readings["before_capture"]["render_product"])
    return {"captures": LATE_CAPTURES + 1, "hdr_close": render_frames.hdr_close(cap["hdr"], reference_hdr),
            "outside": render_frames.hdr_outside(cap["hdr"], reference_hdr)}


def save_progress(plan: dict, state: dict, step: int, label: str) -> None:
    """Write the state so far, every row but the render products and the label readings (counted as
    "label_readings"), with "reached" as a sorted list, to plan["folder"]/progress_<step>_<label>.json (paths.write_new
    of probe_look.json_safe), so that a session that dies leaves what it measured; report.json stays the record. A
    write that fails (an existing file included) prints one line and the session goes on."""
    import probe_look
    snapshot = {key: sorted(value) if isinstance(value, set) else value for key, value in state.items()
                if key not in ("products", "log")}
    snapshot["label_readings"] = len(state["log"])
    try:
        paths.write_new(f"{plan['folder']}/progress_{step}_{label}.json",
                        paths.json_bytes(probe_look.json_safe(snapshot)))
    except Exception as error:                  # recorded only: never a reason to stop the session
        isaac_app.say(f"progress {step} not written: {type(error).__name__}: {error}")


def dirt_slabs(entry: dict) -> set:
    """The values of the slabs whose meshes the stage's site record lists for the floor dirt (through the union
    path_value)."""
    return {entry["path_value"][path] for path in entry["dirt"]["meshes"] if path in entry["path_value"]}


def m2_frame(plan: dict, key: str) -> dict:
    """M2's encoded sem and inst (encode.decode_png of sem.png and inst.png) and raw depth (raw.npz's "depth") of key,
    each file read once through paths.read_bytes and checked against its enc.json sha256: {"files": {file: sha256
    equal}, "sem", "inst", "depth"}."""
    import encode
    folder, raw_folder = f"{plan['m2']['encoded']}/{key}", f"{plan['m2']['raw']}/{key}"
    enc = paths.read_json(f"{folder}/enc.json")
    data = {name: paths.read_bytes(f"{where}/{name}") for name, where in
            (("sem.png", folder), ("inst.png", folder), ("raw.npz", raw_folder))}
    files = {name: paths.sha256(raw) == (enc["raw"] if name == "raw.npz" else enc["files"]).get(name)
             for name, raw in data.items()}
    return {"files": files, "sem": encode.decode_png(data["sem.png"], "sem.png"),
            "inst": encode.decode_png(data["inst.png"], "inst.png"),
            "depth": paths.decode_npz(data["raw.npz"], "raw.npz")["depth"]}


def look_switch(opened: dict, rgb: dict, frame: dict, base: dict, enc: dict, entry: dict, state: dict) -> None:
    """Check 4 at one pose: the look to "realistic" in the session layer, a shot (and late_reading, record only), the
    selection cleared again, a shot; state["looks"] gets each shot's differ_counts against base (encoded), whether its
    HDR is close to base's, its repeat, the selection read back and the seconds of each edit and its settle capture."""
    row = {"key": frame["key"], "base_repeat": base["repeat"], "refusal": enc.get("refusal")}
    for name, value in (("realistic", "realistic"), ("back", None)):
        step = time.perf_counter()
        selection = set_look(opened["stage"], entry["looks"], value)
        edit_s = isaac_app.seconds(step)
        taken = shot(opened, rgb, frame["key"], state, entry["name"], f"look:{name}")
        found = encoded(taken["cap"], entry["path_value"])
        row[name] = {"selection": selection, "edit_s": edit_s, "settle_s": taken["settle_s"],
                     "capture_s": taken["capture_s"], "repeat": taken["repeat"], "refusal": found.get("refusal"),
                     "hdr_close": render_frames.hdr_close(taken["cap"]["hdr"], base["cap"]["hdr"]),
                     **({} if "refusal" in found or "refusal" in enc else differ_counts(enc, found))}
        if name == "realistic":
            row[name]["late"] = late_reading(opened, rgb, frame["key"], state, taken["cap"]["hdr"])
    state["looks"].append(row)


def dirt_switch(opened: dict, rgb: dict, frame: dict, base: dict, enc: dict, entry: dict, state: dict) -> None:
    """Check 5 at one pose: the dirt off in the session layer (set_dirt), a shot (and late_reading, record only), the
    dirt on again and settle captures (settle); state["dirt"] gets the shot's differ_counts against base (dirt on),
    hdr_changed over base's floor-top pixels of the dirt slabs (slab_top_mask), the number of the dirt slabs' pixels
    below the camera (below_camera, side faces included; record only), the repeats and the bindings read back."""
    meshes, slabs = entry["dirt"]["meshes"], dirt_slabs(entry)
    readback = set_dirt(opened["stage"], meshes, on=False)
    taken = shot(opened, rgb, frame["key"], state, entry["name"], "dirt:off")
    late = late_reading(opened, rgb, frame["key"], state, taken["cap"]["hdr"])
    restored = set_dirt(opened["stage"], meshes, on=True)
    settle(opened, rgb)
    found = encoded(taken["cap"], entry["path_value"])
    row = {"key": frame["key"], "base_repeat": base["repeat"], "repeat": taken["repeat"], "readback": readback,
           "restored": restored, "refusal": enc.get("refusal") or found.get("refusal"), "late": late}
    if row["refusal"] is None:
        row.update(differ_counts(enc, found))
        row["top"] = hdr_changed(taken["cap"]["hdr"], base["cap"]["hdr"],
                                 slab_top_mask(enc["inst"], enc["depth"], frame["pose"], slabs))
        row["slab_below"] = int(np.count_nonzero(below_camera(enc["inst"], enc["depth"], frame["pose"], slabs)))
    state["dirt"].append(row)


def kind_switches(opened: dict, rgb: dict, frame: dict, base: dict, enc: dict, entry: dict, state: dict) -> None:
    """Check 3 at one pose: each added kind with items made invisible in the session layer in turn, a shot, the
    opinion cleared again and settle captures (settle); state["switches"] gets per kind the switch_findings against
    base, the repeats and the visibility read back after the edit and after it was cleared."""
    for kind, values in entry["kinds"].items():
        readback = set_visibility(opened["stage"], entry["kind_paths"][kind], visible=False)
        taken = shot(opened, rgb, frame["key"], state, entry["name"], f"off:{kind}")
        restored = set_visibility(opened["stage"], entry["kind_paths"][kind], visible=True)
        settle(opened, rgb)
        found = encoded(taken["cap"], entry["path_value"])
        refusal = enc.get("refusal") or found.get("refusal")
        state["switches"].append({"key": frame["key"], "kind": kind, "base_repeat": base["repeat"],
                                  "repeat": taken["repeat"], "readback": readback, "restored": restored,
                                  "refusal": refusal,
                                  "findings": {"tested": False, "pass": False} if refusal is not None
                                  else switch_findings(enc, found, values)})


def carry_frame(plan: dict, frame: dict, base: dict, enc: dict, entry: dict, state: dict) -> None:
    """Check 8 at one frame: M2's files of the key (m2_frame) against the encoded shot (carry_findings), with the
    record that decides nothing: difference_detail over the compared pixels, the dirt slabs' floor tops by
    slab_top_mask."""
    m2 = m2_frame(plan, frame["key"])
    row = {"key": frame["key"], "files": m2["files"], "base_repeat": base["repeat"], "refusal": enc.get("refusal")}
    if row["refusal"] is None:
        row.update(carry_findings(enc, m2, entry["site_values"]))
        slabs = dirt_slabs(entry)
        row["detail"] = difference_detail(enc, m2, ~np.isin(enc["inst"], entry["site_values"]), slabs,
                                          slab_top_mask(enc["inst"], enc["depth"], frame["pose"], slabs))
    state["carry"].append(row)


def settled_reading(opened: dict, rgb: dict, record: dict, path: str, state: dict) -> dict:
    """Check 6's settled reading of the plate at path with the camera at record's pose ({"key", "pose"}): captures,
    each right after render_frames.checked_capture's read-backs, until two readings in a row agree (probe_look.stable)
    after at least probe_look.SETTLE_MIN and at most probe_look.SETTLE_MAX; {"reading": the last
    probe_look.plate_reading, "captures", "settled", "means"}."""
    import probe_look
    render_frames.pose_camera(opened["camera"], record)
    readings = []
    for n in range(1, probe_look.SETTLE_MAX + 1):
        cap, found = render_frames.checked_capture(opened, rgb, record["key"], FLAVOUR)
        state["log"].append(found["before_capture"]["render_product"])
        readings.append(probe_look.plate_reading(cap, path))
        if n >= probe_look.SETTLE_MIN and probe_look.stable(readings[-2] if n > 1 else None, readings[-1]):
            break
    return {"reading": readings[-1], "captures": len(readings),
            "settled": len(readings) > 1 and probe_look.stable(readings[-2], readings[-1]),
            "means": [None if r is None else r["mean"] for r in readings]}


def plate_findings(plate: dict, twin: dict, real: dict, el: float) -> dict:
    """Check 6 of one plate from its twin's and its realistic plate's settled readings: the prediction of its colour
    mean (plate_prediction), the twin's verdict ("pass": settled and plate_ok), and, recorded only, the realistic
    plate's surface_prediction, the ratio of its reading to that prediction's total and the specular share (its
    reading less (1 - pbr.f0(ior)) times the twin's), per channel."""
    import pbr
    prediction = plate_prediction(plate["colour_mean"], el)
    twin_rgb = None if twin["reading"] is None else twin["reading"]["rgb"]
    real_rgb = None if real["reading"] is None else real["reading"]["rgb"]
    surface = surface_prediction(plate["colour_mean"], plate["roughness"], plate["ior"], el,
                                 plate["view"]["off_mirror_deg"])
    keep = 1 - pbr.f0(plate["ior"])
    return {"record": plate["record"], "prediction": list(prediction), "floor": plate_floor(el), "twin": twin,
            "real": real, "surface": surface,
            "ratio": None if real_rgb is None else [r / t if t else None for r, t in zip(real_rgb, surface["total"])],
            "specular_share": (None if None in (real_rgb, twin_rgb)
                               else [r - keep * t for r, t in zip(real_rgb, twin_rgb)]),
            "pass": bool(twin["settled"] and twin_rgb is not None and plate_ok(twin_rgb, prediction, el))}


def materials(app, plan: dict, state: dict, previous: dict | None) -> dict:
    """Check 6's open of the probe stage (open_and_attach with its manifest's scene id, the camera first at the first
    twin's view) and the settled readings of each twin and each realistic plate; returns the open's session."""
    probe, rgb = plan["probe"], plan["rgb"]
    record = {"name": PROBE, "stage": probe["usd"], "opened": False}
    state["probe_open"] = record
    first = {"key": f"twin:{probe['plates'][0]['record']}", "pose": probe["plates"][0]["view"]["twin_pose"]}
    opened = open_and_attach(app, probe["usd"], probe["scene_id"], first, record, previous, rgb, state["products"])
    for plate in probe["plates"]:
        twin = settled_reading(opened, rgb, {"key": f"twin:{plate['record']}", "pose": plate["view"]["twin_pose"]},
                               plate["twin_path"], state)
        real = settled_reading(opened, rgb, {"key": f"plate:{plate['record']}", "pose": plate["view"]["pose"]},
                               plate["path"], state)
        state["plates"].append(plate_findings(plate, twin, real, probe["sun"][0]))
    state["reached"].add(PROBE)
    return opened


def look_by_open(full: dict, carry: dict, added_values) -> dict:
    """Record only (it decides nothing): the encoded base shot of a frame on the full stage of a draw against the
    carryover stage's of the same frame, which select the look at open (realistic and browser) and differ only in the
    look, the floor dirt and the added kinds shown: carry_findings over the pixels where the full shot shows no added
    kind's item; {"refusal": ...} when either shot was not encoded."""
    refusal = full.get("refusal") or carry.get("refusal")
    return {"refusal": refusal} if refusal is not None else carry_findings(full, carry, added_values)


def session(app, plan: dict, state: dict) -> None:
    """Everything that Isaac Sim renders, in the order of SEQUENCE: each draw stage opened (new_open, open_and_attach)
    and, at each of its frames, a shot with every switch off (the base shot, encoded once) and the shots of the checks
    that use the stage (carry_frame, look_switch unless plan["live_look"] is False, kind_switches; instance_findings
    of every base shot; at DIRT_DRAW also look_by_open against LOOK_DRAW's base shot of the frame, kept from that
    stage), then save_progress; at DIRT_DRAW, once every base shot is taken (with the floor_top subsets a switch of
    the floor dirt left the dirt slabs without labels for the rest of the session, and a switch must not reach a base
    shot), each frame again with the camera at its pose, settle captures and dirt_switch against its base shot, then
    save_progress; the heaviest full
    stage's GPU memory before its open, after it and after its shots; at PROBE check 6 (materials) and save_progress.
    state is filled as the session goes, so that a refusal leaves what was done."""
    rgb, current, saved = plan["rgb"], None, 0
    kept = {}                                   # LOOK_DRAW's encoded base shots, by frame key, for look_by_open
    later = []                                  # DIRT_DRAW's frames with their base shots, for the dirt switches
    live_look = plan.get("live_look", True)
    if not live_look:
        state["look_skipped"] = LIVE_LOOK_CRASH
    added = sorted({v for name in OPENS for values in plan["draws"][name].get("kinds", {}).values() for v in values})
    for name in SEQUENCE:
        if name == PROBE:
            current = materials(app, plan, state, current)
            saved += 1
            save_progress(plan, state, saved, PROBE)
            isaac_app.say("probed the material plates")
            continue
        entry = plan["draws"][name]
        record = new_open(entry)
        state["opens"].append(record)
        record["sha256"] = open_hashes(entry)
        heavy = name == plan["heaviest"]
        if heavy:
            state["cost"] = {"stage": name, "before_open": gpu_memory()}
        current = open_and_attach(app, entry["manifest"]["usd"], paths.SCENE_ID, entry["frames"][0], record, current,
                                  rgb, state["products"])
        if heavy:
            state["cost"]["after_open"] = gpu_memory()
        for frame in entry["frames"]:
            render_frames.pose_camera(current["camera"], frame)
            base = shot(current, rgb, frame["key"], state, name, "base")
            enc = encoded(base["cap"], entry["path_value"])
            state["instances"].append({"name": name, "key": frame["key"], "repeat": base["repeat"],
                                       **instance_findings(base["cap"], enc, entry)})
            if name == CARRY_DRAW:
                carry_frame(plan, frame, base, enc, entry, state)
            if name == LOOK_DRAW:
                kept[frame["key"]] = enc
                if live_look:
                    look_switch(current, rgb, frame, base, enc, entry, state)
            if name == SWITCH_DRAW:
                kind_switches(current, rgb, frame, base, enc, entry, state)
            if name == DIRT_DRAW:
                if frame["key"] in kept:
                    state["look_by_open"].append({"key": frame["key"],
                                                  **look_by_open(enc, kept[frame["key"]], added)})
                later.append((frame, base, enc))
            saved += 1
            save_progress(plan, state, saved, f"{name.replace('/', '-')}-{frame['key']}")
        for frame, base, enc in later:          # DIRT_DRAW's switches, once every base shot of the stage is taken
            render_frames.pose_camera(current["camera"], frame)
            settle(current, rgb)
            dirt_switch(current, rgb, frame, base, enc, entry, state)
            saved += 1
            save_progress(plan, state, saved, f"{name.replace('/', '-')}-{frame['key']}-dirt")
        later.clear()
        state["reached"].add(name)
        if heavy:
            state["cost"]["after_captures"] = gpu_memory()
            seconds = [s for row in state["shots"] if row["name"] == name for s in row["capture_s"]]
            state["cost"]["capture_s"] = {"n": len(seconds), "mean": round(sum(seconds) / len(seconds), 3),
                                          "max": max(seconds)}
        isaac_app.say(f"probed {name}: {len(entry['frames'])} frames")


# --- the checks -------------------------------------------------------------------------------------------------------

def _norm(path: str) -> str:
    """os.path.normcase of the absolute path: the form in which two names of one file compare equal."""
    return os.path.normcase(os.path.abspath(path))


def open_failures(record: dict) -> list[str]:
    """The conditions of check 1 that an open record does not meet, as sentences: the probe stopped at this open, a
    sha256 that differs from its manifest's, the stage did not open (nothing more is checked then), sublayers other
    than the site layer and the base in that order, /rtx/post/aa/op not 0 after the reset, no new render product."""
    failures = [f"the probe stopped here: {record[key]}" for key in ("refusal", "error") if record.get(key)]
    expected = record.get("manifest_sha256", {})
    failures += [f"{name} sha256 {found} is not the manifest's {expected.get(name)}"
                 for name, found in record.get("sha256", {}).items() if found != expected.get(name)]
    if not record.get("opened"):
        return failures + ["the stage did not open"]
    if [_norm(p) for p in record.get("sublayers", [])] != [_norm(p) for p in record["sublayers_expected"]]:
        failures.append(f"the stage's sublayers {record.get('sublayers')} are not the site layer and the base "
                        f"{record['sublayers_expected']}")
    op = record.get("after_reset", {}).get("/rtx/post/aa/op")
    if op != 0:
        failures.append(f"/rtx/post/aa/op read {op!r} after reset_render_settings(), not 0")
    if record.get("new_render_product") is not True:
        failures.append("no new render product was made")
    return failures


def check_open(plan: dict, state: dict) -> tuple[bool, dict]:
    """Check 1: every stage of OPENS opened and meets each condition of open_failures. detail: the opens, the number
    expected, each open's failures and the number of label product readings before a capture."""
    failures = {record["name"]: open_failures(record) for record in state["opens"]}
    return (len(state["opens"]) == len(OPENS) and not any(failures.values()),
            {"opens": len(state["opens"]), "expected": len(OPENS), "failures": failures,
             "label_readings": len(state["log"])})


def _not_reached(names, state: dict, detail: dict) -> dict | None:
    """NOT_REACHED with detail when a stage of names (or PROBE) is not in state["reached"], else None."""
    return None if all(name in state["reached"] for name in names) else {**NOT_REACHED, **detail}


def check_instances(plan: dict, state: dict) -> tuple[bool, dict]:
    """Check 2 over every base shot (instance_findings) and every stage's manifests ("static"): passes when every
    stage was reached and no row has a missing, unlisted or wrong path, a class mismatch, an encoding refusal or a
    shot that did not repeat, and no manifest mismatch exists."""
    rows = state["instances"]
    static = {name: plan["draws"][name]["static"] for name in OPENS if name in plan.get("draws", {})}
    detail = {"shots": rows, "static": static}
    missing = _not_reached(OPENS, state, detail)
    if missing is not None:
        return False, missing
    bad = [row["key"] for row in rows if row["missing"] or row["unlisted"] or row["wrong_value"]
           or row["class_mismatch"] != 0 or row["refusal"] is not None or row["repeat"] is not None]
    return not bad and not any(static.values()), {**detail, "failed": bad}


def check_switches(plan: dict, state: dict) -> tuple[bool, dict]:
    """Check 3: every added kind of SWITCH_DRAW with items was switched at every pose; it passes when every row passed
    (switch_findings, its shots repeated, its visibility read "invisible" after the edit and "inherited" after it was
    cleared, no encoding refusal) and at least one kind was tested; the kinds with no pixel at any pose are listed as
    not tested."""
    rows = state["switches"]
    missing = _not_reached([SWITCH_DRAW], state, {"rows": rows})
    if missing is not None:
        return False, missing
    kinds = plan["draws"][SWITCH_DRAW]["kinds"]
    detail, ok = {"kinds": {}}, True
    for kind in kinds:
        mine = [row for row in rows if row["kind"] == kind]
        passed = bool(mine) and all(row["findings"]["pass"] and row["repeat"] is None and row["base_repeat"] is None
                                    and row["readback"] == "invisible" and row["restored"] == "inherited"
                                    and row.get("refusal") is None for row in mine)
        detail["kinds"][kind] = {"tested": any(row["findings"]["tested"] for row in mine), "pass": passed,
                                 "poses": mine}
        ok = ok and passed
    detail["not_tested"] = [kind for kind, found in detail["kinds"].items() if not found["tested"]]
    return ok and len(detail["not_tested"]) < len(kinds), detail


def check_look(plan: dict, state: dict) -> tuple[bool, dict]:
    """Check 4: at every pose of LOOK_DRAW the shots under "realistic" and back under "browser" have equal classes,
    values and depth with the base shot, the selection read back "realistic" and then the root layer's "browser", the
    HDR under "realistic" is not close to the base's, and every shot repeated; the seconds are in the rows. A FAIL
    with the reason when the session left the live switch out (state["look_skipped"]); the look_by_open record rides
    along and decides nothing."""
    rows, extra = state["looks"], {"look_by_open": state.get("look_by_open", [])}
    if state.get("look_skipped"):
        return False, {"live_switch": "not run", "reason": state["look_skipped"], **extra}
    missing = _not_reached([LOOK_DRAW], state, {"rows": rows, **extra})
    if missing is not None:
        return False, missing

    def good(row) -> bool:
        parts = [row[name] for name in ("realistic", "back")]
        return (row["refusal"] is None and row["base_repeat"] is None
                and all(p["refusal"] is None and p["repeat"] is None and p.get("sem_differ") == 0
                        and p.get("inst_differ") == 0 and p.get("depth_differ") == 0 for p in parts)
                and parts[0]["selection"] == "realistic" and parts[1]["selection"] == "browser"
                and parts[0]["hdr_close"] is False)
    return bool(rows) and all(good(row) for row in rows), {"rows": rows, **extra}


def check_dirt(plan: dict, state: dict) -> tuple[bool, dict]:
    """Check 5: at every pose of DIRT_DRAW the dirt-off shot has equal classes, values and depth with the base shot,
    the bindings read back off and then on, every shot repeated and every path encoded; the HDR over the slab-top
    pixels changed at every pose that shows any, and at least one pose shows some."""
    rows = state["dirt"]
    missing = _not_reached([DIRT_DRAW], state, {"rows": rows})
    if missing is not None:
        return False, missing
    labels_ok = all(row["refusal"] is None and row["repeat"] is None and row["base_repeat"] is None
                    and row["readback"] and row["restored"] and row.get("sem_differ") == 0
                    and row.get("inst_differ") == 0 and row.get("depth_differ") == 0 for row in rows)
    shown = [row for row in rows if row.get("top", {}).get("pixels")]
    return (bool(rows) and labels_ok and bool(shown) and all(row["top"]["changed"] for row in shown),
            {"rows": rows, "poses_with_top": len(shown)})


def check_materials(plan: dict, state: dict) -> tuple[bool, dict]:
    """Check 6: every plate's twin passed (plate_findings); the probe stage's open is in the detail."""
    rows = state["plates"]
    detail = {"open": state["probe_open"], "plates": rows, "tolerance": PLATE_TOL}
    missing = _not_reached([PROBE], state, detail)
    if missing is not None:
        return False, missing
    return len(rows) == len(plan["probe"]["plates"]) and all(row["pass"] for row in rows), detail


def check_cost(plan: dict, state: dict) -> tuple[bool, dict]:
    """Check 7, recorded with no limit: the heaviest full stage's three nvidia-smi readings and its seconds per
    capture; it passes when the three readings were taken without an error."""
    cost = state["cost"]
    taken = [cost.get(name) for name in ("before_open", "after_open", "after_captures")]
    detail = {"heaviest": plan.get("heaviest"), **cost}
    if None in taken:
        return False, {**NOT_REACHED, **detail}
    return all("error" not in reading for reading in taken), detail


def check_carry(plan: dict, state: dict) -> tuple[bool, dict]:
    """Check 8: every frame of CARRY_DRAW was compared, each of M2's files had its enc.json sha256, the base shot
    repeated and encoded, and carry_findings passed."""
    rows = state["carry"]
    missing = _not_reached([CARRY_DRAW], state, {"rows": rows})
    if missing is not None:
        return False, missing
    return (len(rows) == len(plan["draws"][CARRY_DRAW]["frames"])
            and all(all(row["files"].values()) and row["refusal"] is None and row["base_repeat"] is None
                    and row.get("pass") is True for row in rows), {"rows": rows})


CHECKS = {1: check_open, 2: check_instances, 3: check_switches, 4: check_look, 5: check_dirt, 6: check_materials,
          7: check_cost, 8: check_carry}


def evaluate(plan: dict, state: dict) -> dict:
    """{n: (passed, detail)} of every check of CHECKS; a check function that raises fails with the error's text."""
    checks = {}
    for n in TITLES:
        try:
            checks[n] = CHECKS[n](plan, state)
        except Exception as error:             # a check that cannot be evaluated is a FAIL with its reason
            checks[n] = (False, {"error": f"{type(error).__name__}: {error}"})
    return checks


def say_check(n: int, passed: bool, detail: dict) -> None:
    """Print "CHECK <n> PASS|FAIL <title>: <detail as JSON>", the detail cut to 2000 characters."""
    import probe_look
    text = json.dumps(probe_look.json_safe(detail), default=str)
    isaac_app.say(f"CHECK {n} {'PASS' if passed else 'FAIL'} {TITLES[n]}: {text[:2000]}")


def build_report(plan: dict, state: dict, checks: dict, stopped, failure, timings: dict, versions: dict,
                 readings: tuple) -> dict:
    """report.json's record: the checks with their titles, the opens, the shots, the label readings (readings: their
    number and whether each read "none" and False, None when unknown), the stop and the error, the inputs, the
    timings, the settings, the code hashes and the versions."""
    failed = [n for n, (passed, _) in checks.items() if not passed]
    return {"probe": "site content", "dataset": DATASET, "pass": not failed,
            "checks": {str(n): {"title": TITLES[n], "pass": passed, **detail}
                       for n, (passed, detail) in checks.items()},
            "opens": state["opens"], "shots": state["shots"], "label_readings": readings[0],
            "label_readings_ok": readings[1], "stopped": stopped, "error": failure,
            "live_look": state.get("look_skipped") is None, "rgb_product": plan["rgb"],
            "heaviest": plan.get("heaviest"),
            "inputs": plan["inputs"], "timings_s": timings,
            "settings": {"launch": isaac_app.launch_config(), "exposure": isaac_app.FIXED_EXPOSURE,
                         "settle_captures": render_frames.SETTLE_CAPTURES, "sequence": list(SEQUENCE)},
            "code": plan["code"], "versions": versions}


def run(app, plan: dict, began: float) -> None:
    """Everything after start(): session(), the checks (evaluate), their CHECK lines, report.json (build_report,
    written by probe_look's write_report of probe_look.json_safe) and the end: PROBE PASS when every check passed;
    otherwise, raised after the report is written, the isaac_app.Refusal that stopped the session, any other error
    that stopped it (its type and text in the report's "error"), or an isaac_app.Refusal naming the failed checks."""
    import probe_look
    timings = {"start_s": isaac_app.seconds(began)}
    isaac_app.say(f"STARTED after {timings['start_s']} s")
    state = new_state()
    stopped, failure = None, None
    try:
        session(app, plan, state)
    except isaac_app.Refusal as refusal:
        stopped = refusal
    except Exception as error:                  # not a refusal: the report is written and the error passes on
        failure = error
    last = state["probe_open"] or (state["opens"][-1] if state["opens"] else None)
    if last is not None and (stopped or failure):      # an open's own stop fails check 1; a later one is recorded
        key = ("refusal" if stopped else "error") + ("_after_open" if last.get("open_done") else "")
        last[key] = stopped.reason if stopped else f"{type(failure).__name__}: {failure}"
    checks = evaluate(plan, state)
    timings["total_s"] = isaac_app.seconds(began)
    for n, (passed, detail) in checks.items():
        say_check(n, passed, detail)
    failed = [str(n) for n, (passed, _) in checks.items() if not passed]
    readings = (len(state["log"]), all(r.get(isaac_app.AA_ATTR) == isaac_app.AA_OFF
                                       and r.get(isaac_app.AA_LIMITED_OPS) is False for r in state["log"]))
    report = build_report(plan, state, checks,
                          None if stopped is None else {"key": stopped.key, "reason": stopped.reason},
                          None if failure is None else {"type": type(failure).__name__, "text": str(failure)},
                          timings, render_frames.versions(plan["isaac"]), readings)
    path = probe_look.write_report(plan["folder"], probe_look.json_safe(report))
    isaac_app.say(f"wrote {path}")
    if stopped is not None:
        raise stopped
    if failure is not None:
        raise failure
    if failed:
        raise isaac_app.Refusal(f"check{'s' if len(failed) > 1 else ''} {', '.join(failed)} failed; the checks are "
                                f"in {path}")
    isaac_app.say("PROBE PASS")


def report_from_progress(plan: dict, folder: str) -> str:
    """After a session that ended without a report (a GPU crash ends the process), write folder/report.json from the
    progress file there with the highest step: its rows and reached stages as the state, the stop named as the
    reason, the checks evaluated and printed as run() does, the versions without pxr's (no Isaac starts); returns its
    path. SystemExit when folder holds no progress file; FileExistsError when report.json exists."""
    import probe_look
    import platform
    names = [n for n in os.listdir(paths.check_allowed(folder)) if re.fullmatch(r"progress_\d+_.+\.json", n)]
    if not names:
        raise SystemExit(f"no progress file in {folder}")
    last = max(names, key=lambda n: int(re.match(r"progress_(\d+)_", n).group(1)))
    source = f"{paths.posix(folder)}/{last}"
    saved = paths.read_json(source)
    state = new_state()
    state.update({key: value for key, value in saved.items() if key in state})
    state["reached"] = set(saved.get("reached", []))
    checks = evaluate(plan, state)
    for n, (passed, detail) in checks.items():
        say_check(n, passed, detail)
    versions = {"python": platform.python_version(), "numpy": np.__version__,
                "isaacsim": plan["isaac"]["version"], "isaac_build": plan["isaac"]["build"]}
    stopped = {"key": None, "reason": f"the Isaac process ended without a report; the checks read the rows of {last}"}
    report = build_report(plan, state, checks, stopped, None, {"from_progress": True}, versions,
                          (saved.get("label_readings"), None))
    report["from_progress"] = source
    return probe_look.write_report(paths.posix(folder), probe_look.json_safe(report))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """--without-live-look leaves check 4's live switch out (LIVE_LOOK_CRASH; check 4 then fails with that reason);
    --report-from FOLDER writes the report of a run that ended without one (report_from_progress) and starts no
    Isaac."""
    ap = argparse.ArgumentParser(description="Isaac probe of the site content: writes "
                                             "D:/isaac/out/m3/probe/site_run_<n>/report.json.")
    ap.add_argument("--without-live-look", action="store_true",
                    help="leave out check 4's live switch of the look, which crashed the GPU")
    ap.add_argument("--report-from", default=None, metavar="FOLDER",
                    help="write report.json of the run folder FOLDER from its last progress file; Isaac does not start")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """The exit code. parse_args, then sys.argv is cut to the script's name (SimulationApp passes sys.argv on to Kit)
    and load_plan runs; with --report-from, report_from_progress writes that run's report and main returns 0 without
    Isaac; otherwise make_run_folder before start(), then run() in isaac_app.run_session (plan["live_look"] False
    with --without-live-look), which finishes with exit code 0 when every check passed and 1 after a refusal, a
    failed check or a Python error. Under Kit's fast shutdown the session's finish() ends the process, so main returns
    only with a stand-in finish."""
    args = parse_args(argv)
    sys.argv = sys.argv[:1]
    plan = load_plan()
    if args.report_from is not None:
        isaac_app.say(f"wrote {report_from_progress(plan, args.report_from)}")
        return 0
    plan["live_look"] = not args.without_live_look
    make_run_folder(plan["folder"])
    isaac_app.say(f"the report goes to {plan['folder']}/report.json")
    began = time.perf_counter()
    return isaac_app.run_session(lambda app: run(app, plan, began))


if __name__ == "__main__":
    main()
