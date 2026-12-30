"""Isaac probe of the look (M2 Task 12): the rgb product, the light units, the dome's orientation, the ground, the
texture conventions and the sun's direction, measured in Isaac Sim 6.2 on the stages of look_probe_stage.py.

    PYTHONIOENCODING=utf-8 D:/isaac/env/python.exe -B scripts/isaac/probe_look.py --checks 1
    PYTHONIOENCODING=utf-8 D:/isaac/env/python.exe -B scripts/isaac/probe_look.py --checks 2-8

The stages, their textures and the views come from look_probe_stage.py's manifest (MANIFEST). Each stage opens through
render_frames.open_draw, the per-open sequence of the renders (the release of the earlier open's label product, the
stage, the reset of the render settings, the camera at the first view, the label and depth product of
isaac_app.attach_annotators, its warm-up captures). Then the rgb product of an option (isaac_app.attach_rgb_product) is
added on the same camera, the camera's exposure fixed (isaac_app.set_fixed_exposure) and WARM_UP captures made. Every
capture of both products is isaac_app.capture_products, right after isaac_app.require_render_settings on the label
product and isaac_app.require_rgb_settings on the rgb product. A reading of a plate is the mean HdrColor (red, green,
blue) over the pixels of its prim in the label product's instance image that lie at least EDGE_PX from the prim's edge;
a settled reading repeats the capture until two readings in a row agree within SETTLE_TOL, after at least SETTLE_MIN
captures (DOME_SETTLE after a change of the dome). The probe changes lights in the session layer only: the sun's
intensity and its existing xformOp:rotateXYZ (look.sun_rotate_xyz), the sky's intensity (0 turns it off), and for a
dome candidate the type of /World/Lights/Sky (a DomeLight, or a DomeLight_1 with poleAxis Z), its rotateXYZ and its
texture file. The stages and their layers are never saved.

--checks 1 runs check 1 on the look stage's textured view:
1. rgb options. First the label and depth product alone at rt_subframes 1 (M1's capture) gives the label reference.
   Then, for each option of isaac_app.RGB_OPTIONS in turn, its rgb product: the real-time product with M1's settings
   first gives the converged reference, the mean HdrColor of REFERENCE_CAPTURES captures at 1 subframe; then for each
   of the option's subframe counts GRAIN_CAPTURES captures give the grain (the mean absolute difference of
   look.tone_map(hdr, EXPOSURE) from the tone-mapped reference over the concrete plate), the seconds per capture, and
   whether the label product's sem, inst and depth equal the label reference (labels compared through idToLabels, depth
   as bytes). Path tracing counts only when its product reads PathTracing back and its seconds per capture at its
   samples exceed those at PT_LOW_SPP samples at least PT_RATIO times; otherwise it is unavailable, as is any option
   whose product (or path tracing's product at PT_LOW_SPP samples) cannot be made or read back; a product made before
   such a failure is released. Any other refusal, that of the label product's anti-aliasing included, stops the probe
   as everywhere. The choice is the option and subframe count with the lowest grain among those whose label arrays
   stayed equal and that took at most MAX_CAPTURE_S per capture; the check passes when there is one.
--checks 2-8 refuses to run while isaac_app.RGB_PRODUCT is unset, and records the option it used:
2. hdr: HdrColor is float16 (H, W, 4), and the background pixels (no depth in the label product) at least EDGE_PX from
   any other pixel read 0 in red, green and blue. The detail adds the maximum over all background pixels and, from
   diagnostic captures of the same pose that do not change the verdict (hdr_diagnostics), the maximum and mean of red,
   green and blue over both sets of background pixels with the dome's intensity at 0, with path tracing's denoiser
   off and with the real-time option at 1 subframe; the chosen option's product is then made again and read back.
3. sun units: the white plate under the sun at the zenith (on its normal) with the sky off reads SUN x k_sun / pi at
   intensity SUN, and at HALF the reading halves within HALVING_TOL; k_sun = the reading at SUN x pi / SUN.
4. dome: the candidates of dome_candidates in order, each under the two-colour texture (the up-facing plate gives
   k_dome; the down-facing one must read k_dome x 0.25 within DOME_TOL) and, if it passes that, under the azimuth code
   (or the code with reversed columns for a flipped candidate), where the four vertical plates must read k_dome x the
   manifest's predictions within DOME_TOL. The first passing candidate gives the dome's type, rotation, flip and k_dome.
   A reading depends only on what is authored, so the two-colour readings of a type and rotation serve both of its
   flips, and a candidate met again is not measured again. The three dome textures are loaded once before the search.
5. ground: on each ground stage in GROUND order, with check 4's dome and the two-colour texture, the down-facing plate
   should read k_dome x 0.25 and the vertical plate k_dome x 0.625 within GROUND_TOL, each times the stages' dome
   intensity (as in check 4); the first ground setting that passes is recorded; when none does, "as_is" is recorded
   with every reading and the check fails. When check 4 found no candidate, check 5 runs with the first candidate
   that passed the two-colour test and its result is marked "provisional": true; when none passed it, check 5 is not
   reached.
6. texture: with the sun at the zenith, the concrete plate reads, per channel, ALBEDO x SUN x k_sun / pi within
   ALBEDO_TOL; the test map's red mark lies nearest to where three's convention (row 0 of the image at v = 1) puts it
   among the four corner positions of the map; and with the sun at RAMP_ELEVATION above the ramp plate's +v direction,
   the half of the ramp whose normals lean towards +v under the OpenGL convention (green = +v) is the brighter.
7. sun direction: for each sun of SHADOW_SUNS the far corner of the box's shadow, measured as the meeting point of
   lines fitted to the shadow's two edges there, lies within CORNER_TOL_PX of its projection along look.sun_direction.
8. anti-aliasing: the label and depth product read "none" and False before every capture.
Each check prints "CHECK <n> PASS|FAIL <title>: <detail as JSON>"; report.json, written inside run(app), holds every
check with its detail, FAIL results included. A refusal after start() (an anti-aliasing setting, a pose, the chosen
rgb product's settings) stops the probe: the checks not reached fail with the detail NOT_REACHED, the report is
written and the refusal ends the session with its STOP line and exit code 1. Any other error after start() does the
same, with its type and text in the report's "error", and ends the session with its traceback and exit code 1. When
every check of the run passed, the probe prints PROBE PASS and exits 0; otherwise a refusal naming the failed checks
ends it with exit code 1.

The report goes to D:/isaac/out/m2/probe/look_run_<n>/report.json, n one above the highest of the run folders there
(run_folder); the folder is made before start() (make_run_folder), so that a failed run keeps it. Before start() the
probe reads the manifest and checks the sha256 of every stage and texture file that the run opens (load_plan), and
stops with SystemExit on a problem. At module level it imports only standard modules, numpy, camera, isaac_app,
paths and render_frames; look and pxr load inside the functions that use them, and Isaac's modules inside the Isaac
calls, after start(). Files are read through paths.check_allowed and written through paths.check_writable.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import sys
import time

import numpy as np

import camera
import isaac_app
import paths
import render_frames

STAGE_DIR = f"{paths.ISX_OUT}/m2/probe/look_stage"
MANIFEST = f"{STAGE_DIR}/manifest.json"
PROBE_DIR = f"{paths.ISX_OUT}/m2/probe"               # the runs: look_run_<n>/report.json
RUN_PREFIX = "look_run_"
SCENE_ID = "look_probe"                               # /World's cmp:sceneId of the probe's stages (look_probe_stage)
# probe_look.py and every scripts/isaac module that it imports, directly or through another module
CODE_FILES = ("probe_look.py", "isaac_app.py", "camera.py", "paths.py", "render_frames.py", "frame_ref.py", "look.py",
              "jsnum.py")
TITLES = {1: "rgb options", 2: "hdr", 3: "sun units", 4: "dome", 5: "ground", 6: "texture", 7: "sun direction",
          8: "anti-aliasing"}
NOT_REACHED = {"reached": False}               # the detail of a check whose captures were not taken
WARM_UP = 3                                    # captures after the rgb product is attached
EXPOSURE = 0.9                                 # tone_map's exposure of the grain
REFERENCE_CAPTURES = 64                        # the converged reference: real-time captures at 1 subframe
GRAIN_CAPTURES = 4                             # captures per option and subframe count
MAX_CAPTURE_S = 30.0                           # the longest capture an option may take
PT_LOW_SPP, PT_RATIO = 16, 1.5                 # path tracing must take PT_RATIO times longer at its samples than here
EDGE_PX = 2                                    # a plate's pixels lie at least this far from its label edge
# a settled reading takes at least SETTLE_MIN captures, and DOME_SETTLE after a change of the dome: path tracing
# renders a pose and its lights the same every time, so two equal readings in a row would not show a change that
# reaches the renderer late; probe run 1 gave four identical path-traced captures
SETTLE_MIN, SETTLE_MAX, SETTLE_TOL = 3, 10, 0.005
DOME_SETTLE = 5
DIAG_CAPTURES = 4                              # captures of each diagnostic of check 2; the last is kept in full
SUN, HALF = 3.4, 1.7                           # the sun's intensities of check 3
HALVING_TOL = 0.02
TWO_COLOUR = (1.0, 0.25)                       # the two-colour dome's upper and lower halves (look_probe_stage)
DOME_TOL = 0.05
DOME_TYPES = ("DomeLight", "DomeLight_1")
GROUND_EXPECTED = {"ground_down": 0.25, "ground_side": 0.625}   # x k_dome: the unshadowed hemisphere's share
GROUND_TOL = 0.05
ALBEDO = (0.2611, 0.2522, 0.2269)              # the concrete map's mean linear albedo
ALBEDO_TOL = 0.05
RAMP_ELEVATION = 20.0
SHADOW_SUNS = ((30.0, 0.0), (45.0, 90.0))      # (elevation, azimuth) of check 7
CORNER_TOL_PX = 3.0
EDGE_SPAN = (0.25, 0.75)                       # the part of a shadow edge whose points are fitted
EDGE_WINDOW_PX, EDGE_STEP_PX, EDGE_MIN_POINTS = 12.0, 2.0, 5


class RgbRefusal(isaac_app.Refusal):
    """isaac_app.require_rgb_settings' refusal, raised again as its own class: check 1 records the option as
    unavailable; anywhere else it stops the probe as any refusal does."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """--checks 1 or --checks 2-8 (required); argparse stops with exit status 2 on anything else."""
    ap = argparse.ArgumentParser(description="Isaac probe of the look: the rgb product (--checks 1) and the light "
                                             "units, dome, ground, textures, sun direction and anti-aliasing (--checks "
                                             "2-8), written to D:/isaac/out/m2/probe/look_run_<n>/report.json.")
    ap.add_argument("--checks", required=True, choices=("1", "2-8"), help="1: the rgb options; 2-8: the other checks "
                                                                          "with isaac_app.RGB_PRODUCT")
    return ap.parse_args(argv)


def run_folder(root: str = PROBE_DIR) -> str:
    """root/look_run_<n>, with n one above the highest n among the entries of root named look_run_<n>, alone or
    followed by a dot (a renamed run), and 1 when there is none or root does not exist; root is listed through
    paths.check_allowed. A gap is never filled, so an existing run folder is never reused."""
    names = os.listdir(paths.check_allowed(root)) if os.path.isdir(paths.check_allowed(root)) else []
    found = [int(match.group(1)) for match in (re.match(rf"{RUN_PREFIX}(\d+)(?:\.|$)", name) for name in names)
             if match]
    return f"{root}/{RUN_PREFIX}{max(found, default=0) + 1}"


def chosen_rgb() -> dict:
    """{"option": name, "rt_subframes": n, "settings": isaac_app.RGB_OPTIONS[name]} of isaac_app.RGB_PRODUCT;
    SystemExit when it is unset or names no option or a subframe count that its option does not try."""
    chosen = isaac_app.RGB_PRODUCT
    if chosen is None:
        raise SystemExit("isaac_app.RGB_PRODUCT is not set: run probe_look.py --checks 1 and set it first")
    option = isaac_app.RGB_OPTIONS.get(chosen.get("option")) if isinstance(chosen, dict) else None
    if option is None or chosen.get("rt_subframes") not in option["rt_subframes"]:
        raise SystemExit(f"isaac_app.RGB_PRODUCT {chosen!r} names no option of isaac_app.RGB_OPTIONS with one of its "
                         "subframe counts")
    return {"option": chosen["option"], "rt_subframes": chosen["rt_subframes"], "settings": dict(option)}


def load_plan(checks: str, manifest_path: str = MANIFEST, probe_dir: str = PROBE_DIR) -> dict:
    """Everything the session needs, read and checked before start(). SystemExit names the first problem: for "2-8"
    an unset or unknown isaac_app.RGB_PRODUCT (chosen_rgb); a missing or invalid manifest, or one of another scene id;
    a stage file that the run opens (the look stage for "1", every stage for "2-8"), or a texture or map that the
    manifest lists, whose sha256 differs from the manifest's. Returns {"checks", "manifest", "inputs" ({"manifest":
    {"path", "sha256"}, "files": {path: sha256}}), "rgb" (chosen_rgb() for "2-8", else None), "folder"
    (run_folder(probe_dir)), "code" (paths.code_hashes of CODE_FILES), "isaac" (render_frames.isaac_release())}."""
    rgb = chosen_rgb() if checks == "2-8" else None
    try:
        data = paths.read_bytes(manifest_path)
    except FileNotFoundError:
        raise SystemExit(f"no manifest of the look probe's stages: {manifest_path}; run look_probe_stage.py") from None
    try:
        manifest = paths.decode_json(data, manifest_path)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    if not isinstance(manifest, dict) or manifest.get("scene_id") != SCENE_ID:
        raise SystemExit(f"{manifest_path} is not a manifest of the look probe's stages")
    stages = ["look"] if checks == "1" else list(manifest["stages"])
    files = {manifest["stages"][name]["usd"]: manifest["stages"][name]["sha256"] for name in stages}
    files.update({entry["path"]: entry["sha256"] for entry in manifest["textures"].values()})
    files.update({entry["png"]: entry["sha256"] for entry in manifest["maps"].values()})
    for path, expected in files.items():
        try:
            found = hashlib.sha256(paths.read_bytes(path)).hexdigest()
        except FileNotFoundError:
            raise SystemExit(f"no file {path}, which the manifest lists") from None
        if found != expected:
            raise SystemExit(f"{path} has the sha256 {found}, not the manifest's {expected}; rewrite the stages "
                             f"(look_probe_stage.py) after renaming {STAGE_DIR}")
    return {"checks": checks, "manifest": manifest, "rgb": rgb,
            "inputs": {"manifest": {"path": manifest_path, "sha256": hashlib.sha256(data).hexdigest()},
                       "files": files},
            "folder": run_folder(probe_dir), "code": paths.code_hashes(*CODE_FILES),
            "isaac": render_frames.isaac_release()}


# Isaac-free parts: masks, readings, comparisons, geometry and the rules of the checks

def erode(mask: np.ndarray, margin: int) -> np.ndarray:
    """The pixels of mask whose (2 margin + 1)-pixel square around them lies in mask; pixels beyond the image count as
    outside it."""
    if margin <= 0:
        return mask.copy()
    h, w = mask.shape
    padded = np.pad(mask, margin, constant_values=False)
    out = np.ones_like(mask)
    for dy in range(2 * margin + 1):
        for dx in range(2 * margin + 1):
            out &= padded[dy:dy + h, dx:dx + w]
    return out


def dilate(mask: np.ndarray, margin: int) -> np.ndarray:
    """The pixels whose (2 margin + 1)-pixel square around them holds a pixel of mask."""
    if margin <= 0:
        return mask.copy()
    h, w = mask.shape
    padded = np.pad(mask, margin, constant_values=False)
    out = np.zeros_like(mask)
    for dy in range(2 * margin + 1):
        for dx in range(2 * margin + 1):
            out |= padded[dy:dy + h, dx:dx + w]
    return out


def prim_mask(inst: tuple, path: str, margin: int = EDGE_PX) -> np.ndarray:
    """The pixels of the prim at path in an instance image (ids, idToLabels) that lie at least margin from its
    edge."""
    ids, id_to_labels = inst
    wanted = [int(key) for key, value in id_to_labels.items() if value == path]
    return erode(np.isin(ids, wanted), margin)


def plate_reading(cap: dict, path: str) -> dict | None:
    """{"rgb": the mean HdrColor red, green and blue over prim_mask of path, "mean": their mean, "pixels": the number
    of pixels}; None when the prim has no such pixel."""
    mask = prim_mask(cap["inst"], path)
    if not mask.any():
        return None
    rgb = cap["hdr"][..., :3][mask].astype(np.float64).mean(axis=0)
    return {"rgb": [float(value) for value in rgb], "mean": float(rgb.mean()), "pixels": int(mask.sum())}


def stable(a: dict | None, b: dict | None) -> bool:
    """True when two readings in a row agree: both exist and their means differ by at most SETTLE_TOL of the larger
    (or by at most 1e-6)."""
    return (a is not None and b is not None
            and abs(b["mean"] - a["mean"]) <= SETTLE_TOL * max(abs(a["mean"]), abs(b["mean"])) + 1e-6)


def labels_of(image: tuple) -> dict:
    """{id: the JSON text of its idToLabels entry (whose key may be the id or its string)} for every id in an image
    (ids, idToLabels)."""
    ids, id_to_labels = image
    return {int(i): json.dumps(id_to_labels.get(int(i), id_to_labels.get(str(int(i)))), sort_keys=True)
            for i in np.unique(ids)}


def label_differences(a: tuple, b: tuple) -> int:
    """The number of pixels whose idToLabels entries differ between the images a and b, each (ids, idToLabels), so
    that two captures compare by what their pixels show whatever ids they got; -1 when their shapes differ."""
    if np.shape(a[0]) != np.shape(b[0]):
        return -1
    names_a, names_b = labels_of(a), labels_of(b)
    vocabulary = {name: k for k, name in enumerate(sorted(set(names_a.values()) | set(names_b.values())))}
    codes = []
    for ids, names in ((a[0], names_a), (b[0], names_b)):
        keys = np.array(sorted(names))
        values = np.array([vocabulary[names[key]] for key in keys])
        codes.append(values[np.searchsorted(keys, np.asarray(ids).astype(np.int64))])
    return int(np.count_nonzero(codes[0] != codes[1]))


def differing(a, b) -> int:
    """The number of values of a and b whose bytes differ (a NaN equals a NaN of the same bits); -1 when their shapes
    or dtypes differ."""
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return -1
    rows = (a.size, a.itemsize)
    return int(np.count_nonzero((a.view(np.uint8).reshape(rows) != b.view(np.uint8).reshape(rows)).any(axis=1)))


def labels_equal(cap: dict, reference: dict) -> dict:
    """{"sem_differ", "inst_differ", "depth_differ": the pixels of cap's label arrays that differ from reference's
    (labels through idToLabels, depth as bytes), "equal": all three 0}."""
    found = {"sem_differ": label_differences(cap["sem"], reference["sem"]),
             "inst_differ": label_differences(cap["inst"], reference["inst"]),
             "depth_differ": differing(cap["depth"], reference["depth"])}
    return {**found, "equal": all(value == 0 for value in found.values())}


def grain(hdr: np.ndarray, reference_mapped: np.ndarray, mask: np.ndarray) -> float:
    """The mean absolute difference, in 8-bit levels over mask's pixels and the three channels, of look.tone_map(hdr,
    EXPOSURE) from reference_mapped (the tone-mapped reference's pixels of mask, (n, 3) uint8)."""
    import look
    mapped = look.tone_map(hdr[..., :3][mask].astype(np.float64), EXPOSURE)
    return float(np.abs(mapped.astype(np.int16) - reference_mapped.astype(np.int16)).mean())


def choose(results: dict) -> dict | None:
    """The rule of check 1: among the measured settings of the available options whose label arrays stayed equal and
    whose seconds per capture are at most MAX_CAPTURE_S, the one with the lowest grain, as {"option", "rt_subframes",
    "grain", "seconds"}; None when there is none."""
    candidates = [(setting["grain"], name, setting["rt_subframes"], setting["seconds"])
                  for name, result in results.items() if result.get("available")
                  for setting in result["settings"]
                  if setting["labels_equal"] and setting["seconds"] <= MAX_CAPTURE_S]
    if not candidates:
        return None
    best = min(candidates)
    return {"option": best[1], "rt_subframes": best[2], "grain": best[0], "seconds": best[3]}


def check_options(results: dict, reference: dict | None) -> tuple[bool, dict]:
    """Check 1 from the measurements of each option (run_check_1's) and the reference's record (None when the
    real-time product could not make it): it passes when the reference was made and the rule (choose) finds an
    option."""
    choice = choose(results) if reference is not None else None
    return choice is not None, {"reference": reference, "options": results, "choice": choice}


def background_stats(cap: dict) -> dict:
    """{"interior": ..., "background": ...} of one capture: for the background pixels (depth not finite in the label
    product) at least EDGE_PX from any other pixel, and for all of them, {"pixels": their number, "max" and "mean":
    HdrColor's maximum and mean of red, green and blue over them (None without pixels)}."""
    background = ~np.isfinite(cap["depth"])
    stats = {}
    for name, mask in (("interior", erode(background, EDGE_PX)), ("background", background)):
        values = cap["hdr"][mask][:, :3]                 # in HdrColor's own type; the mean sums in float64
        stats[name] = {"pixels": int(mask.sum()),
                       "max": [float(v) for v in values.max(axis=0)] if values.size else None,
                       "mean": [float(v) for v in values.mean(axis=0, dtype=np.float64)] if values.size else None}
    return stats


def check_hdr(cap: dict) -> tuple[bool, dict]:
    """Check 2 on one capture: HdrColor is float16 (H, W, 4), and the background pixels (depth not finite in the label
    product) at least EDGE_PX from any other pixel read 0 in red, green and blue. The detail also gives the maximum
    over all background pixels ("background_max") and background_stats ("stats"); the pixels nearer to geometry do not
    count in the verdict."""
    hdr = cap["hdr"]
    shape_ok = hdr.dtype == np.float16 and hdr.ndim == 3 and hdr.shape[2] == 4
    background = ~np.isfinite(cap["depth"])
    interior = erode(background, EDGE_PX)
    rgb = hdr[..., :3].astype(np.float64)
    values = rgb[interior]
    detail = {"dtype": str(hdr.dtype), "shape": list(hdr.shape), "background_pixels": int(background.sum()),
              "interior_pixels": int(interior.sum()),
              "interior_max": float(values.max()) if values.size else None,
              "interior_nonzero": int(np.count_nonzero(values.max(axis=1))) if values.size else 0,
              "background_max": float(rgb[background].max()) if background.any() else None,
              "stats": background_stats(cap)}
    return bool(shape_ok and values.size and detail["interior_max"] == 0.0), detail


def check_sun_units(full: dict | None, half: dict | None) -> tuple[bool, dict]:
    """Check 3 from the white plate's readings at SUN and at HALF: k_sun = the reading at SUN x pi / SUN (per channel
    and for the mean); it passes when the reading at HALF is half that at SUN within HALVING_TOL."""
    if full is None or half is None or full["mean"] <= 0:
        return False, {"full": full, "half": half, "k_sun": None}
    ratio = half["mean"] / full["mean"]
    return abs(ratio / 0.5 - 1.0) <= HALVING_TOL, {
        "full": full, "half": half, "k_sun": full["mean"] * math.pi / SUN,
        "k_sun_rgb": [value * math.pi / SUN for value in full["rgb"]], "ratio": ratio}


def rotate_xyz(angles_deg) -> np.ndarray:
    """The 3 x 3 matrix, for column vectors, of USD's xformOp:rotateXYZ by the angles (degrees) about x, y and z: Rz Ry
    Rx."""
    x, y, z = np.radians(angles_deg)
    rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    return rz @ ry @ rx


def rotations_24() -> list[tuple]:
    """The 24 rotations by multiples of 90 degrees about x, y and z, each as the first rotateXYZ (rx, ry, rz) in
    {0, 90, 180, 270}^3, in lexicographic order, that gives it."""
    found, matrices = [], []
    for angles in itertools.product((0.0, 90.0, 180.0, 270.0), repeat=3):
        matrix = np.rint(rotate_xyz(angles)).astype(int)
        if not any(np.array_equal(matrix, seen) for seen in matrices):
            matrices.append(matrix)
            found.append(angles)
    return found


def dome_candidates() -> list[tuple]:
    """Check 4's candidates in order, (type, rotateXYZ, flip): a DomeLight turned (90, 0, 0), a DomeLight_1 (pole along
    Z) unturned, then each type turned by each of rotations_24(); each without and then with reversed columns."""
    turned = [(kind, rotation) for kind in DOME_TYPES for rotation in rotations_24()]
    return [(kind, rotation, flip) for kind, rotation in [("DomeLight", (90.0, 0.0, 0.0)),
                                                          ("DomeLight_1", (0.0, 0.0, 0.0))] + turned
            for flip in (False, True)]


def within(found: float, expected: float, tolerance: float) -> bool:
    """True when found lies within tolerance (a share) of expected, which is positive."""
    return expected > 0 and abs(found / expected - 1.0) <= tolerance


def two_colour_test(up: dict | None, down: dict | None, dome_intensity: float) -> tuple[bool, float | None]:
    """(passes, k_dome) under the two-colour dome: k_dome = the up-facing plate's mean / (TWO_COLOUR[0] x the stage's
    dome intensity); it passes when the down-facing plate reads k_dome x TWO_COLOUR[1] x the intensity within
    DOME_TOL."""
    if up is None or down is None or up["mean"] <= 0:
        return False, None
    k = up["mean"] / (TWO_COLOUR[0] * dome_intensity)
    return within(down["mean"], k * TWO_COLOUR[1] * dome_intensity, DOME_TOL), k


def code_test(readings: dict, predictions: dict, k: float, dome_intensity: float) -> tuple[bool, dict]:
    """(passes, {facing: the reading's share of its prediction}) under the azimuth code: each vertical plate must read
    k x its prediction (the mean of the manifest's) x the dome intensity within DOME_TOL."""
    shares = {}
    for facing, reading in readings.items():
        expected = k * float(np.mean(predictions[facing])) * dome_intensity
        shares[facing] = None if reading is None or expected <= 0 else reading["mean"] / expected
    return all(share is not None and abs(share - 1.0) <= DOME_TOL for share in shares.values()), shares


def check_ground(readings: dict, k_dome: float, dome_intensity: float, order) -> tuple[bool, dict]:
    """Check 5 from {setting: {"ground_down": reading, "ground_side": reading}}, in order: the first setting whose
    plates read k_dome x GROUND_EXPECTED x the ground stages' dome intensity within GROUND_TOL is recorded and the
    check passes; otherwise "as_is" is recorded and the check fails. k_dome is the reading per unit of the dome's
    intensity, as two_colour_test gives it. detail: "setting", "k_dome", "dome_intensity", "shares" (each reading's
    share of its expectation) and "readings"."""
    shares = {setting: {view: (None if readings[setting][view] is None
                               else readings[setting][view]["mean"]
                               / (k_dome * GROUND_EXPECTED[view] * dome_intensity))
                        for view in GROUND_EXPECTED} for setting in order if setting in readings}
    passing = [setting for setting in shares
               if all(share is not None and abs(share - 1.0) <= GROUND_TOL for share in shares[setting].values())]
    setting = passing[0] if passing else "as_is"
    return bool(passing), {"setting": setting, "k_dome": k_dome, "dome_intensity": dome_intensity, "shares": shares,
                           "readings": readings}


def check_albedo(reading: dict | None, k_sun: float | None) -> tuple[bool, dict]:
    """The albedo part of check 6: the concrete plate's reading / (k_sun x SUN / pi), per channel, within ALBEDO_TOL of
    ALBEDO."""
    if reading is None or not k_sun:
        return False, {"reading": reading, "albedo": None}
    albedo = [value / (k_sun * SUN / math.pi) for value in reading["rgb"]]
    return all(within(found, want, ALBEDO_TOL) for found, want in zip(albedo, ALBEDO)), {
        "reading": reading, "albedo": albedo, "expected": list(ALBEDO)}


def project(pose: dict, points) -> np.ndarray:
    """Pixel positions (n, 2) of world points through the camera at pose (camera.project_usd with usd_lens)."""
    return camera.project_usd(camera.usd_camera_matrix(pose), camera.usd_lens(), np.asarray(points, dtype=np.float64))


def plate_point(plate: dict, u: float, v: float) -> np.ndarray:
    """The world point of a plate (the manifest's record) at its st coordinates (u, v), each from 0 to 1."""
    corner = np.asarray(plate["corners"][0], dtype=np.float64)
    along_u = np.asarray(plate["corners"][1], dtype=np.float64) - corner
    along_v = np.asarray(plate["corners"][3], dtype=np.float64) - corner
    return corner + u * along_u + v * along_v


def convex_mask(shape: tuple, polygon) -> np.ndarray:
    """The pixels of an image of shape (H, W) whose centres (i + 0.5, j + 0.5) lie inside or on the convex polygon
    (k, 2) of pixel positions, given in either turning order."""
    h, w = shape
    ys, xs = np.mgrid[0:h, 0:w]
    px, py = xs + 0.5, ys + 0.5
    poly = np.asarray(polygon, dtype=np.float64)
    area = np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])
    inside = np.ones(shape, bool)
    for (x0, y0), (x1, y1) in zip(poly, np.roll(poly, -1, axis=0)):
        inside &= ((x1 - x0) * (py - y0) - (y1 - y0) * (px - x0)) * np.sign(area) >= 0
    return inside


def mark_test(cap: dict, plate: dict, pose: dict, mark_share: float) -> tuple[bool, dict]:
    """The mark part of check 6: the centroid of the plate's red pixels (red over twice green and twice blue) and the
    image positions of the mark's centre under four conventions of the map: three's (row 0 of the image at v = 1),
    rows at v = 0, columns mirrored, and both. It passes when three's position is the nearest. mark_share is the
    mark's side as a share of the map's."""
    mask = prim_mask(cap["inst"], plate["path"])
    rgb = cap["hdr"][..., :3].astype(np.float64)
    red = mask & (rgb[..., 0] > 2 * rgb[..., 1]) & (rgb[..., 0] > 2 * rgb[..., 2]) & (rgb[..., 0] > 0)
    a, b = mark_share / 2, 1 - mark_share / 2
    conventions = {"three": (a, b), "rows_at_v0": (a, a), "columns_mirrored": (b, b), "both": (b, a)}
    expected = {name: project(pose, [plate_point(plate, u, v)])[0] for name, (u, v) in conventions.items()}
    if not red.any():
        return False, {"red_pixels": 0, "expected": {k: v.tolist() for k, v in expected.items()}}
    rows, cols = np.nonzero(red)
    centroid = np.array([cols.mean() + 0.5, rows.mean() + 0.5])
    distances = {name: float(np.linalg.norm(centroid - point)) for name, point in expected.items()}
    nearest = min(distances, key=distances.get)
    return nearest == "three", {"red_pixels": int(red.sum()), "centroid": centroid.tolist(), "nearest": nearest,
                                "distances_px": distances}


def ramp_test(cap: dict, plate: dict, pose: dict) -> tuple[bool, dict]:
    """The ramp part of check 6: the mean HdrColor (of red, green and blue) of the plate's half with u below 0.5 and of
    its half with u above 0.5 (the projected halves within the plate's pixels). Under the OpenGL convention the second
    half, whose normals lean towards +v, faces the sun on the +v side; it passes when that half is the brighter."""
    mask = prim_mask(cap["inst"], plate["path"])
    luminance = cap["hdr"][..., :3].astype(np.float64).mean(axis=2)
    means = {}
    for name, (u0, u1) in (("low_u", (0.0, 0.5)), ("high_u", (0.5, 1.0))):
        polygon = project(pose, [plate_point(plate, u, v) for u, v in ((u0, 0), (u1, 0), (u1, 1), (u0, 1))])
        half = mask & erode(convex_mask(mask.shape, polygon), EDGE_PX)
        means[name] = float(luminance[half].mean()) if half.any() else None
    if None in means.values():
        return False, {"means": means, "brighter": None, "predicted": "high_u"}
    brighter = max(means, key=means.get)
    return brighter == "high_u", {"means": means, "brighter": brighter, "predicted": "high_u"}


def convex_hull(points) -> np.ndarray:
    """The indices of the convex hull of plan points (n, 2), counter-clockwise from the lowest-x point (Andrew's
    monotone chain; collinear points left out)."""
    pts = np.asarray(points, dtype=np.float64)
    order = sorted(range(len(pts)), key=lambda i: (pts[i, 0], pts[i, 1]))

    def cross(o, a, b):
        return (pts[a, 0] - pts[o, 0]) * (pts[b, 1] - pts[o, 1]) - (pts[a, 1] - pts[o, 1]) * (pts[b, 0] - pts[o, 0])

    lower, upper = [], []
    for i in order:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], i) <= 1e-12:
            lower.pop()
        lower.append(i)
    for i in reversed(order):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], i) <= 1e-12:
            upper.pop()
        upper.append(i)
    return np.array(lower[:-1] + upper[:-1])


def shadow_outline(box_corners, el: float, az: float, plane_z: float) -> tuple[np.ndarray, int]:
    """(the corners (k, 3) of the box's shadow on the plane z = plane_z, counter-clockwise from above; the index among
    them of the far corner): the convex hull of the box corners on the plane and of the others moved along
    -look.sun_direction(el, az) onto it, and the hull corner farthest along the shadow's direction (away from the
    sun)."""
    import look
    d = look.sun_direction(el, az)
    points = np.array(box_corners, dtype=np.float64)
    high = points[:, 2] > plane_z + 1e-9
    points[high] -= d * ((points[high, 2] - plane_z) / d[2])[:, None]
    points[:, 2] = plane_z
    hull = points[convex_hull(points[:, :2])]
    away = -np.asarray(d[:2]) / np.linalg.norm(d[:2])
    return hull, int(np.argmax(hull[:, :2] @ away))


def bilinear(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    """image (H, W) at pixel positions points (n, 2) (x right, y down, the pixel in column i and row j centred at (i +
    0.5, j + 0.5)), bilinear; NaN outside the image or where a neighbour is NaN."""
    x, y = points[:, 0] - 0.5, points[:, 1] - 0.5
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    h, w = image.shape
    ok = (x0 >= 0) & (y0 >= 0) & (x0 + 1 < w) & (y0 + 1 < h)
    out = np.full(len(points), np.nan)
    xi, yi, fxo, fyo = x0[ok], y0[ok], fx[ok], fy[ok]
    top = image[yi, xi] * (1 - fxo) + image[yi, xi + 1] * fxo
    bottom = image[yi + 1, xi] * (1 - fxo) + image[yi + 1, xi + 1] * fxo
    out[ok] = top * (1 - fyo) + bottom * fyo
    return out


def fit_line(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """(a point, the unit direction, the RMS distance of the points) of the total least-squares line through
    points (n, 2)."""
    centre = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centre)
    direction = vt[0]
    normal = np.array([-direction[1], direction[0]])
    return centre, direction, float(np.sqrt(np.mean(((points - centre) @ normal) ** 2)))


def edge_points(luminance: np.ndarray, start: np.ndarray, end: np.ndarray, outward: np.ndarray,
                level: float) -> np.ndarray:
    """The points (k, 2) where luminance (NaN off the plate) rises through level along outward, the edge's normal
    pointing out of the shadow, at every EDGE_STEP_PX along the EDGE_SPAN part of the edge from start to end: each
    profile runs EDGE_WINDOW_PX each way in steps of 0.25 px, a profile with a NaN is left out, and of its crossings
    from below level to level or above the one nearest the edge is taken, interpolated linearly."""
    length = float(np.linalg.norm(end - start))
    offsets = np.arange(-EDGE_WINDOW_PX, EDGE_WINDOW_PX + 0.125, 0.25)
    found = []
    for t in np.arange(EDGE_SPAN[0], EDGE_SPAN[1] + 1e-9, EDGE_STEP_PX / max(length, 1e-9)):
        q = start + t * (end - start)
        profile = bilinear(luminance, q + offsets[:, None] * outward)
        if np.isnan(profile).any():
            continue
        rises = np.nonzero((profile[:-1] < level) & (profile[1:] >= level))[0]
        if not rises.size:
            continue
        i = rises[np.argmin(np.abs(offsets[rises]))]
        s = offsets[i] + 0.25 * (level - profile[i]) / (profile[i + 1] - profile[i])
        found.append(q + s * outward)
    return np.array(found).reshape(-1, 2)


def shadow_corner(luminance: np.ndarray, plate_mask: np.ndarray, outline_px: np.ndarray,
                  far: int) -> tuple[np.ndarray | None, dict]:
    """(the measured far corner (2,) in pixels, or None; detail) of a shadow whose expected outline in the image is
    outline_px (k, 2) with the far corner at index far: the lit level is the median luminance of the plate's pixels
    outside the outline (grown by 10 px), the dark level the median of those inside it (shrunk by 10 px); along each of
    the two outline edges at the far corner, edge_points at their mean level; a line fitted to each edge's points
    (at least EDGE_MIN_POINTS); the corner is where the two lines meet."""
    region = convex_mask(plate_mask.shape, outline_px)
    lit_pixels, dark_pixels = plate_mask & ~dilate(region, 10), plate_mask & erode(region, 10)
    detail = {"expected_px": outline_px[far].tolist()}
    if not lit_pixels.any() or not dark_pixels.any():
        return None, {**detail, "reason": "no lit or no dark plate pixels"}
    lit, dark = float(np.median(luminance[lit_pixels])), float(np.median(luminance[dark_pixels]))
    level = (lit + dark) / 2
    masked = np.where(plate_mask, luminance, np.nan)
    centre = outline_px.mean(axis=0)
    corner = outline_px[far]
    lines, fits = [], []
    for neighbour in (outline_px[far - 1], outline_px[(far + 1) % len(outline_px)]):
        tangent = (neighbour - corner) / np.linalg.norm(neighbour - corner)
        outward = np.array([-tangent[1], tangent[0]])
        if np.dot(outward, (corner + neighbour) / 2 - centre) < 0:
            outward = -outward
        points = edge_points(masked, corner, neighbour, outward, level)
        fits.append(len(points))
        if len(points) < EDGE_MIN_POINTS:
            return None, {**detail, "lit": lit, "dark": dark, "points": fits, "reason": "too few edge points"}
        lines.append(fit_line(points))
    (p1, d1, rms1), (p2, d2, rms2) = lines
    matrix = np.column_stack([d1, -d2])
    if abs(np.linalg.det(matrix)) < 1e-9:
        return None, {**detail, "lit": lit, "dark": dark, "points": fits, "reason": "the edges are parallel"}
    a, _ = np.linalg.solve(matrix, p2 - p1)
    measured = p1 + a * d1
    return measured, {**detail, "lit": lit, "dark": dark, "points": fits, "rms_px": [rms1, rms2],
                      "measured_px": measured.tolist(),
                      "distance_px": float(np.linalg.norm(measured - outline_px[far]))}


def check_shadows(results: dict) -> tuple[bool, dict]:
    """Check 7 from {"<el>,<az>": shadow_corner's detail}: it passes when every far corner was measured within
    CORNER_TOL_PX of its projection."""
    return all(entry.get("distance_px") is not None and entry["distance_px"] <= CORNER_TOL_PX
               for entry in results.values()) and bool(results), results


def check_aa(readings: list, stopped: BaseException | None) -> tuple[bool, dict]:
    """Check 8 from the label product's readings before each capture (isaac_app.render_settings' "render_product"
    part): it passes when there was at least one and every one read "none" and False, and no refusal or other error
    (stopped) stopped the probe."""
    found: dict = {}
    for reading in readings:
        key = f"{reading.get(isaac_app.AA_ATTR)!r}/{reading.get(isaac_app.AA_LIMITED_OPS)!r}"
        found[key] = found.get(key, 0) + 1
    passed = bool(readings) and set(found) == {f"{isaac_app.AA_OFF!r}/False"} and stopped is None
    return passed, {"captures": len(readings), "readings": found}


# the Isaac session

def session_set(stage, path: str, values: dict) -> None:
    """Set values ({attribute: value}) on the prim at path in the stage's session layer; RuntimeError naming the path
    and each attribute whose Set returned False, or the path when no prim is there."""
    from pxr import Usd
    prim = stage.GetPrimAtPath(path)
    if not prim.IsValid():
        raise RuntimeError(f"no prim at {path}")
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        refused = [name for name, value in values.items() if not prim.GetAttribute(name).Set(value)]
    if refused:
        raise RuntimeError(f"{path}: {', '.join(refused)} could not be set")


def set_sun(stage, el: float, az: float, intensity: float) -> None:
    """The sun at elevation el and azimuth az with intensity, through its existing xformOp:rotateXYZ
    (look.sun_rotate_xyz) and inputs:intensity, in the session layer."""
    import look
    from pxr import Gf
    session_set(stage, look.SUN_PATH, {"inputs:intensity": float(intensity),
                                       "xformOp:rotateXYZ": Gf.Vec3f(*look.sun_rotate_xyz(el, az))})


def set_dome(stage, kind: str, rotate_xyz, texture: str) -> None:
    """The dome candidate in the session layer: the sky prim defined as kind ("DomeLight", or "DomeLight_1" with
    poleAxis "Z"; for a DomeLight a poleAxis of the session layer is removed again), its xformOp:rotateXYZ and its
    texture file."""
    import look
    from pxr import Gf, Sdf, Usd, UsdLux
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        prim = stage.DefinePrim(look.SKY_PATH, kind)
        if kind == "DomeLight_1":
            UsdLux.DomeLight_1(prim).CreatePoleAxisAttr().Set("Z")
        else:
            prim.RemoveProperty("poleAxis")
    session_set(stage, look.SKY_PATH, {"xformOp:rotateXYZ": Gf.Vec3f(*rotate_xyz),
                                       "inputs:texture:file": Sdf.AssetPath(texture)})


def open_look_stage(app, plan: dict, name: str, view: str, option: dict | None, previous: dict | None,
                    opens: list) -> dict:
    """One stage's open: the release of previous's rgb product, render_frames.open_draw of the stage (which releases
    previous's label product) with the camera at view, then, when option is given, its rgb product
    (isaac_app.attach_rgb_product), the camera's fixed exposure and WARM_UP captures at the option's first subframe
    count. The record of the open, filled whether it finished or a refusal stopped it, is appended to opens. Returns
    the open's session (open_draw's, with "rgb", "hdr_annotator", "option", "view")."""
    record = {"stage": name, "view": view}
    opens.append(record)
    opened: dict = {"name": name, "option": option}
    try:
        if previous is not None and previous.get("rgb") is not None:
            record["rgb_release_s"] = render_frames.release(previous["rgb"], {"hdr": previous["hdr_annotator"]})
        first = {"key": f"{name}:{view}", "pose": plan["manifest"]["views"][view]["pose"]}
        render_frames.open_draw(app, plan["manifest"]["stages"][name]["usd"], SCENE_ID, first, opened, previous)
        opened["view"] = view
        record["label_render_mode"] = attribute(opened["stage"], opened["render_product"].path,
                                                isaac_app.RENDER_MODE_ATTR)
        if option is not None:
            step = time.perf_counter()
            opened["rgb"], opened["hdr_annotator"], record["products"] = isaac_app.attach_rgb_product(
                render_frames.CAMERA_PATH, option, opened["render_product"])
            isaac_app.set_fixed_exposure(opened["camera"].GetPrim())
            record["rgb_attach_s"] = isaac_app.seconds(step)
            record["rgb_warm_up_s"] = []
            for _ in range(WARM_UP):
                step = time.perf_counter()
                isaac_app.capture_products(opened["annotators"], opened["hdr_annotator"], option["rt_subframes"][0],
                                           option["dlss_reset"])
                record["rgb_warm_up_s"].append(isaac_app.seconds(step))
    finally:
        record.update({key: opened[key] for key in ("release_s", "after_reset", "open_s", "attach_s", "warm_up_s")
                       if key in opened})
    return opened


def attribute(stage, path: str, name: str):
    """The value of the attribute name of the prim at path, as plain Python; None when missing."""
    prim = stage.GetPrimAtPath(str(path))
    value = prim.GetAttribute(name).Get() if prim.IsValid() else None
    return value if value is None or isinstance(value, (bool, int, float, str)) else str(value)


def pose(opened: dict, plan: dict, view: str) -> None:
    """Put the camera at the view's pose (render_frames.pose_camera, which refuses a pose that is not reached)."""
    render_frames.pose_camera(opened["camera"], {"key": f"{opened['name']}:{view}",
                                                 "pose": plan["manifest"]["views"][view]["pose"]})
    opened["view"] = view


def shoot(opened: dict, rt_subframes: int, log: list) -> dict:
    """One capture of both products of opened (isaac_app.capture_products with the option's DLSS reset), right after
    isaac_app.require_render_settings on the label product (its reading goes into log, check 8) and
    isaac_app.require_rgb_settings on the rgb product (whose Refusal is raised again as RgbRefusal). The capture gets
    "seconds", the time of the capture itself, and "rgb_reading"."""
    log.append(isaac_app.require_render_settings(opened["render_product"])["render_product"])
    try:
        rgb_reading = isaac_app.require_rgb_settings(opened["rgb"], opened["option"])
    except isaac_app.Refusal as refusal:
        raise RgbRefusal(refusal.reason, refusal.key) from refusal
    step = time.perf_counter()
    cap = isaac_app.capture_products(opened["annotators"], opened["hdr_annotator"], rt_subframes,
                                     opened["option"]["dlss_reset"])
    cap["seconds"] = isaac_app.seconds(step)
    cap["rgb_reading"] = rgb_reading
    return cap


def diagnose(opened: dict, rt_subframes: int, log: list) -> dict:
    """DIAG_CAPTURES captures of opened's products at the camera's pose (shoot): {"interior_max_each" and
    "background_max_each": each capture's largest HdrColor red, green or blue over the background pixels at least
    EDGE_PX from geometry and over all of them, "last": background_stats of the last capture}."""
    each = [background_stats(shoot(opened, rt_subframes, log)) for _ in range(DIAG_CAPTURES)]
    maxima = {f"{name}_max_each": [None if stats[name]["max"] is None else max(stats[name]["max"]) for stats in each]
              for name in ("interior", "background")}
    return {**maxima, "last": each[-1]}


def attach_option(opened: dict, option: dict) -> dict:
    """opened's rgb product made for option (isaac_app.attach_rgb_product, opened["rgb"], ["hdr_annotator"] and
    ["option"]) with the camera's fixed exposure authored again (isaac_app.set_fixed_exposure); returns the two
    products' paths."""
    opened["rgb"], opened["hdr_annotator"], products = isaac_app.attach_rgb_product(render_frames.CAMERA_PATH, option,
                                                                                    opened["render_product"])
    opened["option"] = option
    isaac_app.set_fixed_exposure(opened["camera"].GetPrim())
    return products


def hdr_diagnostics(opened: dict, rt_subframes: int, log: list) -> dict:
    """The diagnostics of check 2's background, taken right after its capture at the same pose and with the same
    lights; they do not change its verdict. Each is diagnose() of one change:
    - "dome_off": the chosen rgb product (opened's) with the sky's inputs:intensity set to 0 in the session layer; the
      intensity is then set back and read back ("sky_intensity", "sky_restored");
    - "denoiser_off": a product of the path-tracing option of isaac_app.RGB_OPTIONS (its samples) with "pt_denoiser"
      False, at its first subframe count;
    - "realtime": a product of the real-time option (M1's settings) at 1 subframe.
    The chosen product is released before the first new product, each new product after its captures (their paths in
    "products"), and then the chosen option's product is made again: WARM_UP captures read its settings back before
    each (shoot), and the last reading is "restored" (with the products' paths). Every capture of both products comes
    after the read-backs of shoot."""
    import look
    stage, chosen = opened["stage"], opened["option"]
    found: dict = {}
    sky = attribute(stage, look.SKY_PATH, "inputs:intensity")
    session_set(stage, look.SKY_PATH, {"inputs:intensity": 0.0})
    found["dome_off"] = {"option": "chosen", "rt_subframes": rt_subframes, **diagnose(opened, rt_subframes, log)}
    session_set(stage, look.SKY_PATH, {"inputs:intensity": sky})
    found["dome_off"].update(sky_intensity=sky, sky_restored=attribute(stage, look.SKY_PATH, "inputs:intensity"))
    found["release_chosen_s"] = release_rgb(opened)
    variants = {"denoiser_off": {**isaac_app.RGB_OPTIONS["pathtracing"], "pt_denoiser": False},
                "realtime": isaac_app.RGB_OPTIONS["realtime"]}
    for name, option in variants.items():
        subframes = 1 if name == "realtime" else option["rt_subframes"][0]
        products = attach_option(opened, option)
        found[name] = {"option": option, "rt_subframes": subframes, "products": products,
                       **diagnose(opened, subframes, log)}
        found[name]["release_s"] = release_rgb(opened)
    products = attach_option(opened, chosen)
    readings = [shoot(opened, rt_subframes, log)["rgb_reading"] for _ in range(WARM_UP)]
    found["restored"] = {"products": products, "rgb_reading": readings[-1]}
    return found


def settled(opened: dict, plan: dict, view: str, rt_subframes: int, log: list, minimum: int = SETTLE_MIN) -> tuple:
    """(the last capture, its reading of the view's plate, {"captures", "settled", "means": the mean of each capture's
    reading}): the camera at view, then captures until two readings in a row agree (stable), after at least minimum
    captures and at most SETTLE_MAX."""
    pose(opened, plan, view)
    path = plan["manifest"]["plates"][plan["manifest"]["views"][view]["plate"]]["path"]
    readings = []
    for n in range(1, SETTLE_MAX + 1):
        cap = shoot(opened, rt_subframes, log)
        readings.append(plate_reading(cap, path))
        if n >= minimum and stable(readings[-2] if n > 1 else None, readings[-1]):
            break
    means = [None if reading is None else reading["mean"] for reading in readings]
    return cap, readings[-1], {"captures": len(readings), "settled": stable(*readings[-2:]) if n > 1 else False,
                               "means": means}


def release_rgb(opened: dict) -> float:
    """render_frames.release of opened's rgb product and its HdrColor annotator; opened then holds none."""
    seconds = render_frames.release(opened.pop("rgb"), {"hdr": opened.pop("hdr_annotator")})
    return seconds


def measure_option(opened: dict, name: str, option: dict, reference_labels: dict, mask: np.ndarray,
                   reference: dict | None, log: list) -> tuple[dict, dict | None]:
    """Check 1's measurements of one option on the textured view: its rgb product attached, for the real-time option
    first the converged reference (REFERENCE_CAPTURES captures at 1 subframe; returned), then GRAIN_CAPTURES captures
    per subframe count; for path tracing also the seconds per capture of a product at PT_LOW_SPP samples
    (pt_low_timing). The rgb product's own failures make the option unavailable: an error of attach_rgb_product or
    set_fixed_exposure (the product could not be made; one made before the error is released) and a refused reading of
    the rgb product (RgbRefusal). Any other refusal, such as that of the label product's anti-aliasing before a
    capture, passes on and stops the probe. The rgb products are released afterwards. Returns (the option's result,
    the reference: {"mapped": the tone-mapped mean over mask, "record": its summary})."""
    result: dict = {"available": False}
    step = time.perf_counter()
    try:
        opened["rgb"], opened["hdr_annotator"], result["products"] = isaac_app.attach_rgb_product(
            render_frames.CAMERA_PATH, option, opened["render_product"])
        opened["option"] = option
        isaac_app.set_fixed_exposure(opened["camera"].GetPrim())
    except RuntimeError as error:                          # attach_rgb_product's refusal of the label path included
        result["reason"] = f"its rgb product could not be made: {error}"
        if "rgb" in opened:                                # made before the error: released, not left rendering
            result["release_s"] = release_rgb(opened)
        return result, reference
    result["attach_s"] = isaac_app.seconds(step)
    try:
        for _ in range(WARM_UP):
            shoot(opened, option["rt_subframes"][0], log)
        if reference is None and name == "realtime":
            total, plate_means = None, []
            for _ in range(REFERENCE_CAPTURES):
                cap = shoot(opened, 1, log)
                hdr = cap["hdr"][..., :3].astype(np.float64)
                total = hdr if total is None else total + hdr
                plate_means.append(hdr[mask].mean(axis=0))
            import look
            mean = total / REFERENCE_CAPTURES
            reference = {"mapped": look.tone_map(mean[mask], EXPOSURE),
                         "record": {"captures": REFERENCE_CAPTURES, "rt_subframes": 1, "plate_pixels": int(mask.sum()),
                                    "plate_mean": [float(v) for v in mean[mask].mean(axis=0)],
                                    "first_8_plate_mean": [float(v) for v in np.mean(plate_means[:8], axis=0)],
                                    "last_8_plate_mean": [float(v) for v in np.mean(plate_means[-8:], axis=0)]}}
        result["settings"] = []
        for n in option["rt_subframes"]:
            caps = [shoot(opened, n, log) for _ in range(GRAIN_CAPTURES)]
            result.setdefault("rgb_reading", caps[0]["rgb_reading"])
            compared = [labels_equal(cap, reference_labels) for cap in caps]
            grains = [grain(cap["hdr"], reference["mapped"], mask) for cap in caps] if reference else []
            result["settings"].append({
                "rt_subframes": n, "grain": float(np.mean(grains)) if grains else None, "grains": grains,
                "seconds": float(np.mean([cap["seconds"] for cap in caps])),
                "seconds_each": [cap["seconds"] for cap in caps],
                "labels_equal": all(entry["equal"] for entry in compared), "label_comparisons": compared,
                "plate_mean": [float(v) for v in np.mean([cap["hdr"][..., :3][mask].astype(np.float64).mean(axis=0)
                                                          for cap in caps], axis=0)]})
        result["available"] = reference is not None
    except RgbRefusal as refusal:
        result["reason"] = f"its rgb product read back other settings: {refusal.reason}"
    result["release_s"] = release_rgb(opened)
    if result["available"] and option["pt_spp"] is not None:
        result.update(pt_low_timing(opened, option, log))
    return result, reference


def pt_low_timing(opened: dict, option: dict, log: list) -> dict:
    """The seconds per capture of a product of option at PT_LOW_SPP samples (WARM_UP captures, then GRAIN_CAPTURES
    timed ones; the product is released afterwards): {"seconds_low", "reads": the render mode that the product read
    back before its last capture}. That product's own failures make path tracing unavailable, {"available": False,
    "reason"}: an error of attach_rgb_product (it could not be made) or a refused reading of it (RgbRefusal, after
    which it is released). Any other refusal, such as that of the label product's anti-aliasing before a capture,
    passes on and stops the probe."""
    low = {**option, "pt_spp": PT_LOW_SPP}
    try:
        opened["rgb"], opened["hdr_annotator"], _ = isaac_app.attach_rgb_product(render_frames.CAMERA_PATH, low,
                                                                                 opened["render_product"])
    except RuntimeError as error:                          # attach_rgb_product's refusal of the label path included
        return {"available": False, "reason": f"its product at {PT_LOW_SPP} samples could not be made: {error}"}
    opened["option"] = low
    try:
        for _ in range(WARM_UP):
            shoot(opened, low["rt_subframes"][0], log)
        caps = [shoot(opened, low["rt_subframes"][0], log) for _ in range(GRAIN_CAPTURES)]
    except RgbRefusal as refusal:
        release_rgb(opened)
        opened["option"] = option
        return {"available": False,
                "reason": f"its product at {PT_LOW_SPP} samples read back other settings: {refusal.reason}"}
    release_rgb(opened)
    opened["option"] = option
    return {"seconds_low": float(np.mean([cap["seconds"] for cap in caps])),
            "reads": caps[-1]["rgb_reading"]["render_product"][isaac_app.RENDER_MODE_ATTR]}


def pt_available(result: dict) -> dict:
    """result with "available" and "ratio" set by the path-tracing condition: it reads PathTracing back and its seconds
    per capture at its samples are at least PT_RATIO times those at PT_LOW_SPP."""
    if not result.get("available") or "seconds_low" not in result:
        return result
    ratio = result["settings"][0]["seconds"] / result["seconds_low"] if result["seconds_low"] > 0 else None
    ok = result.get("reads") == "PathTracing" and ratio is not None and ratio >= PT_RATIO
    return {**result, "ratio": ratio, "available": ok,
            **({} if ok else {"reason": f"it read {result.get('reads')!r} back and took {ratio} times the seconds "
                                        f"of {PT_LOW_SPP} samples"})}


def run_check_1(app, plan: dict, opens: list, log: list) -> tuple[bool, dict]:
    """Check 1 (module docstring) on the look stage's textured view."""
    opened = open_look_stage(app, plan, "look", "textured", None, None, opens)
    concrete = plan["manifest"]["plates"]["concrete"]["path"]
    labels = []
    for _ in range(2):
        log.append(isaac_app.require_render_settings(opened["render_product"])["render_product"])
        labels.append(isaac_app.capture(opened["annotators"]))
    reference_labels = labels[0]
    mask = prim_mask(reference_labels["inst"], concrete)
    results, reference = {}, None
    for name, option in isaac_app.RGB_OPTIONS.items():
        results[name], reference = measure_option(opened, name, option, reference_labels, mask, reference, log)
        if name == "pathtracing":
            results[name] = pt_available(results[name])
        summary = {key: value for key, value in results[name].items() if key in ("available", "reason", "ratio")}
        summary["settings"] = [{key: entry[key] for key in ("rt_subframes", "grain", "seconds", "labels_equal")}
                               for entry in results[name].get("settings", [])]
        isaac_app.say(f"option {name}: {json.dumps(json_safe(summary))}")
    passed, detail = check_options(results, reference["record"] if reference else None)
    detail["label_reference"] = {"repeat_equal": labels_equal(labels[1], labels[0])["equal"],
                                 "plate_pixels": int(mask.sum())}
    return passed, detail


def run_checks_2_to_8(app, plan: dict, checks: dict, opens: list, log: list) -> None:
    """Checks 2 to 7 in this order, filled into checks: the look stage (2 with its diagnostics, 3, 6, 7), the dome
    stage (4) and the ground stages (5); check 8 is evaluated by run from log. Check 5 runs with check 4's candidate,
    or, when check 4 found none, with the first candidate that passed the two-colour test, its result then marked
    "provisional": true; when no candidate passed that test either, check 5 is not reached."""
    import look
    manifest = plan["manifest"]
    option, n = plan["rgb"]["settings"], plan["rgb"]["rt_subframes"]
    opened = open_look_stage(app, plan, "look", "textured", option, None, opens)
    checks[2] = check_hdr(shoot(opened, n, log))
    checks[2][1]["diagnostics"] = hdr_diagnostics(opened, n, log)
    stage = opened["stage"]
    session_set(stage, look.SKY_PATH, {"inputs:intensity": 0.0})                # the sky off for checks 3, 6 and 7
    set_sun(stage, 90.0, 0.0, SUN)
    _, full, full_settle = settled(opened, plan, "white", n, log)
    set_sun(stage, 90.0, 0.0, HALF)
    _, half, half_settle = settled(opened, plan, "white", n, log)
    checks[3] = check_sun_units(full, half)
    checks[3][1].update(settle={"full": full_settle, "half": half_settle})
    k_sun = checks[3][1]["k_sun"]
    set_sun(stage, 90.0, 0.0, SUN)
    _, concrete, concrete_settle = settled(opened, plan, "concrete", n, log)
    albedo = check_albedo(concrete, k_sun)
    mark_cap, _, mark_settle = settled(opened, plan, "test_map", n, log)
    mark = mark_test(mark_cap, manifest["plates"]["test_map"], manifest["views"]["test_map"]["pose"],
                     manifest["test_map"]["mark_n"] / manifest["test_map"]["map_n"])
    ramp_plate = manifest["plates"]["ramp"]
    v = np.asarray(ramp_plate["v"], dtype=np.float64)
    set_sun(stage, RAMP_ELEVATION, math.degrees(math.atan2(v[0], -v[1])), SUN)    # above the plate's +v direction
    ramp_cap, _, ramp_settle = settled(opened, plan, "ramp", n, log)
    ramp = ramp_test(ramp_cap, ramp_plate, manifest["views"]["ramp"]["pose"])
    checks[6] = (albedo[0] and mark[0] and ramp[0],
                 {"albedo": albedo[1], "mark": mark[1], "ramp": ramp[1],
                  "settle": {"concrete": concrete_settle, "test_map": mark_settle, "ramp": ramp_settle}})
    shadows = {}
    box, shadow_plate = manifest["box"], manifest["plates"][manifest["box"]["plate"]]
    for el, az in SHADOW_SUNS:
        set_sun(stage, el, az, SUN)
        cap, _, settle = settled(opened, plan, "box", n, log)
        outline, far = shadow_outline(box["corners"], el, az, float(np.asarray(shadow_plate["corners"])[0, 2]))
        outline_px = project(manifest["views"]["box"]["pose"], outline)
        luminance = cap["hdr"][..., :3].astype(np.float64).mean(axis=2)
        _, detail = shadow_corner(luminance, prim_mask(cap["inst"], shadow_plate["path"]), outline_px, far)
        shadows[f"{el:g},{az:g}"] = {**detail, "settle": settle}
    checks[7] = check_shadows(shadows)
    opened = open_look_stage(app, plan, "dome", "up", option, opened, opens)
    checks[4], found = search_dome(opened, plan, n, log)
    dome = found if found is not None else checks[4][1]["first_two_colour_pass"]
    if dome is None:
        checks[5] = (False, {**NOT_REACHED, "reason": "check 4 found no dome candidate, and no candidate passed its "
                                                      "two-colour test"})
        return
    readings = {}
    for setting in manifest["ground"]["settings"]:
        opened = open_look_stage(app, plan, manifest["ground_stages"][setting], "ground_down", option, opened,
                                 opens)
        set_dome(opened["stage"], dome["type"], dome["rotate_xyz"], manifest["textures"]["two_colour"]["path"])
        _, down, down_settle = settled(opened, plan, "ground_down", n, log, DOME_SETTLE)
        _, side, side_settle = settled(opened, plan, "ground_side", n, log)
        readings[setting] = {"ground_down": down, "ground_side": side,
                             "settle": {"ground_down": down_settle, "ground_side": side_settle}}
    passed, detail = check_ground(readings, dome["k_dome"], float(manifest["calibration"]["dome"]),
                                  manifest["ground"]["settings"])
    checks[5] = (passed, {**detail, "dome": dome, "provisional": found is None})


def search_dome(opened: dict, plan: dict, n: int, log: list) -> tuple[tuple[bool, dict], dict | None]:
    """Check 4 (module docstring) on the open dome stage: ((passed, detail), the passing candidate {"type",
    "rotate_xyz", "flip", "k_dome"} or None). detail["first_two_colour_pass"] is the first candidate that passed the
    two-colour test, {"candidate": its number, "type", "rotate_xyz", "flip", "k_dome"}, or None."""
    manifest = plan["manifest"]
    stage = opened["stage"]
    intensity = float(manifest["calibration"]["dome"])
    textures = manifest["textures"]
    predictions = manifest["predictions"]["code"]
    facings = list(manifest["code"])
    two_cache, code_cache, tried, first = {}, {}, [], None
    for texture in ("code", "code_reversed", "two_colour"):    # each texture loaded once before the search
        set_dome(stage, "DomeLight", (90.0, 0.0, 0.0), textures[texture]["path"])
        settled(opened, plan, "up", n, log, DOME_SETTLE)
    for index, (kind, rotation, flip) in enumerate(dome_candidates(), start=1):
        if (kind, rotation) not in two_cache:
            set_dome(stage, kind, rotation, textures["two_colour"]["path"])
            _, up, up_settle = settled(opened, plan, "up", n, log, DOME_SETTLE)
            _, down, down_settle = settled(opened, plan, "down", n, log)
            two_cache[kind, rotation] = (up, down, {"up": up_settle, "down": down_settle})
        up, down, settle = two_cache[kind, rotation]
        two_passed, k = two_colour_test(up, down, intensity)
        record = {"candidate": index, "type": kind, "rotate_xyz": list(rotation), "flip": flip, "k_dome": k,
                  "up": up, "down": down, "two_colour_pass": two_passed, "settle": settle}
        if two_passed and first is None:
            first = {"candidate": index, "type": kind, "rotate_xyz": list(rotation), "flip": flip, "k_dome": k}
        if two_passed:
            if (kind, rotation, flip) not in code_cache:
                set_dome(stage, kind, rotation, textures["code_reversed" if flip else "code"]["path"])
                code_readings, code_settle = {}, {}
                for i, facing in enumerate(facings):
                    _, code_readings[facing], code_settle[facing] = settled(
                        opened, plan, facing, n, log, DOME_SETTLE if i == 0 else SETTLE_MIN)
                code_cache[kind, rotation, flip] = (code_readings, code_settle)
            code_readings, code_settle = code_cache[kind, rotation, flip]
            code_passed, shares = code_test(code_readings, predictions, k, intensity)
            record.update(code=code_readings, shares=shares, code_pass=code_passed, code_settle=code_settle)
        isaac_app.say(f"dome candidate {index} {kind} {list(rotation)} flip {flip}: two-colour "
                      f"{'PASS' if two_passed else 'FAIL'} (k_dome {k}, down {down and down['mean']})"
                      + (f", code {'PASS' if record['code_pass'] else 'FAIL'} {json.dumps(json_safe(record['shares']))}"
                         if two_passed else ""))
        tried.append(record)
        if record.get("code_pass"):
            found = {"type": kind, "rotate_xyz": list(rotation), "flip": flip, "k_dome": k}
            return (True, {"found": found, "candidates_tried": index, "first_two_colour_pass": first,
                           "tried": tried}), found
    return (False, {"found": None, "candidates_tried": len(tried), "first_two_colour_pass": first,
                    "tried": tried}), None


def json_safe(value):
    """value with every float that is not finite replaced by its text ("nan", "inf" or "-inf"), so that a reading of
    NaN or infinity stays in the report, which paths.json_bytes writes as strict JSON; tuples become lists."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def say_check(n: int, passed: bool, detail: dict) -> None:
    """Print "CHECK <n> PASS|FAIL <title>: <detail as JSON>"."""
    isaac_app.say(f"CHECK {n} {'PASS' if passed else 'FAIL'} {TITLES[n]}: {json.dumps(json_safe(detail))}")


def make_run_folder(folder: str) -> None:
    """Make the run's folder (paths.make_folder) before Isaac Sim starts, so that a run that fails keeps a folder
    beside its log and the next run takes the next number. FileExistsError with the rename instruction when folder
    exists: a run folder is never reused."""
    if os.path.lexists(paths.check_writable(folder)):
        raise FileExistsError(f"{folder} exists already; {paths.rename_text(folder)}")
    paths.make_folder(folder)


def write_report(folder: str, report: dict) -> str:
    """Create folder/report.json (paths.write_new of paths.json_bytes, never overwritten) and return its path."""
    path = f"{folder}/report.json"
    paths.write_new(path, paths.json_bytes(report))
    return path


def run(app, plan: dict, began: float) -> None:
    """Everything after start(): the checks of plan["checks"], their CHECK lines, report.json (write_report) and the
    end: PROBE PASS when every check passed; otherwise, raised after the report is written, the isaac_app.Refusal that
    stopped the probe, any other error that stopped it (its type and text in the report's "error"; run_session then
    prints its traceback), or an isaac_app.Refusal naming the failed checks."""
    timings = {"start_s": isaac_app.seconds(began)}
    isaac_app.say(f"STARTED after {timings['start_s']} s")
    numbers = [1] if plan["checks"] == "1" else list(range(2, 9))
    checks: dict = {}
    opens: list = []
    log: list = []
    stopped, failure = None, None
    try:
        if plan["checks"] == "1":
            checks[1] = run_check_1(app, plan, opens, log)
        else:
            run_checks_2_to_8(app, plan, checks, opens, log)
    except isaac_app.Refusal as refusal:
        stopped = refusal
        if opens:
            opens[-1]["refusal"] = refusal.reason
    except Exception as error:                  # not a refusal: the report is written and the error passes on
        failure = error
        if opens:
            opens[-1]["error"] = f"{type(error).__name__}: {error}"
    if plan["checks"] == "2-8":
        checks[8] = check_aa(log, stopped if stopped is not None else failure)
    checks = {n: checks.get(n, (False, dict(NOT_REACHED))) for n in numbers}
    timings["total_s"] = isaac_app.seconds(began)
    for n, (passed, detail) in checks.items():
        say_check(n, passed, detail)
    failed = [str(n) for n, (passed, _) in checks.items() if not passed]
    report = {"probe": "look", "checks_run": plan["checks"], "pass": not failed,
              "checks": {str(n): {"title": TITLES[n], "pass": passed, **detail}
                         for n, (passed, detail) in checks.items()},
              "rgb_product": plan["rgb"], "rgb_options": isaac_app.RGB_OPTIONS, "opens": opens,
              "label_checks": len(log),
              "stopped": None if stopped is None else {"key": stopped.key, "reason": stopped.reason},
              "error": None if failure is None else {"type": type(failure).__name__, "text": str(failure)},
              "inputs": plan["inputs"], "stage_calibration": plan["manifest"]["calibration"], "timings_s": timings,
              "settings": {"launch": isaac_app.launch_config(), "exposure": isaac_app.FIXED_EXPOSURE},
              "code": plan["code"], "versions": render_frames.versions(plan["isaac"])}
    path = write_report(plan["folder"], json_safe(report))
    isaac_app.say(f"wrote {path}")
    if stopped is not None:
        raise stopped
    if failure is not None:
        raise failure
    if failed:
        raise isaac_app.Refusal(f"check{'s' if len(failed) > 1 else ''} {', '.join(failed)} failed; the checks are "
                                f"in {path}")
    isaac_app.say("PROBE PASS")


def main(argv: list[str] | None = None) -> int:
    """The exit code. parse_args, then sys.argv is cut to the script's name (SimulationApp passes sys.argv on to Kit),
    load_plan and make_run_folder before start(), then run() in isaac_app.run_session, which finishes with exit code 0
    when every check passed and 1 after a refusal, a failed check or a Python error. Under Kit's fast shutdown the
    session's finish() ends the process, so main returns only with a stand-in finish."""
    args = parse_args(argv)
    sys.argv = sys.argv[:1]
    plan = load_plan(args.checks)
    make_run_folder(plan["folder"])
    isaac_app.say(f"the report goes to {plan['folder']}/report.json")
    began = time.perf_counter()
    return isaac_app.run_session(lambda app: run(app, plan, began))


if __name__ == "__main__":
    main()
