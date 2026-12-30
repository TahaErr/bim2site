"""Sensor outputs of the tour runs (M4 Task 19): the D455's error, the LiDARs' noise, drop-out and placement in the
scene, the point map, the read-outs and the auto exposure of the colour frames, beside each run of Task 18.

    PYTHONIOENCODING=utf-8 python -B scripts/isaac/sensor_out.py --run <variant>/<tour>/<pass>-<mode>

A run folder is m4_folder('tour_runs', variant, tour, '<pass>-<mode>') with replay.py's files and run.json (Task 18).
Its outputs go into <run folder>/out/, which must not exist (SystemExit with paths.rename_text), every file created new
(paths.write_new) and out.json last:

- camera/<i>.npz (flat runs, from the M4 addendum of 12 Dec 2026): the frame's labels by the tie rule (tie_rule): cls
  (uint8 class codes) and inst (uint16 instance values), the browser's encodings of the flat frame's labels decoded
  through its own labels.json, with the tie run's frame's labels where both see a labelled surface within
  tie_rule.TIE_TOL_M, and relabelled (bool) where they differ from the flat frame's; the depth stays the flat
  frame's labels.npz.
- d455/<i>.npz (flat runs with D455 frames): depth, the run's exact D455 depth with the stereo error
  (depth_cam.apply with depth_cam.rng(tour seed, i)), 0 where the pixel is not valid, and cls, inst and relabelled by
  the tie rule on the exact depths, as for the camera.
- lidar/<sensor>/<i>.npz (flat runs with sweeps): lidar_model.RETURN_ARRAYS of the stored sweep after
  lidar_model.add_noise with lidar_model.noise_rng(tour seed, sensor, i) (a return dropped at grazing incidence keeps
  its element and class, and dropped marks it), its element and class first taken by the tie rule from the tie run's
  sweep (tie_rule.merge_returns, which changes element and class alone, so that the noise and the drop-out stay the
  flat sweep's), points_scene (K, 3) float64, NaN for a miss, frame (K,) int32 and relabelled (K,) bool.
  Under run.json's placement 'frame_pose' or 'held_pose' each return is placed with frames.npz's pose of the render
  frame that fired its tick (lidar_frames: RTX fires whole ticks per frame, and a tick belongs to the frame that holds
  its middle, as task19-map/frame-of-return.md found on probe run 14 and the tour runs; under held_pose every frame of
  a sweep carries the sweep's first stored row); under 'per_return_pose' lidar_model.per_return_pose places it from
  the tour's sweep rows and frame is -1. Noise comes before placement, since add_noise moves a return along its beam.
- map.npz (flat runs with a 3D LiDAR): the point map (pointmap.PointMap, the page's 5 cm voxels and capacity) that the
  3D LiDAR's sweeps fill in their order through readouts.per_sweep, as the page fills it from the 3D scan only:
  points float32 (n, 3) and ids int32 (the returns' element ids after the tie rule, as readouts.per_sweep adds them).
- readouts.npz (flat runs): for every camera frame the crosshair (readouts.crosshair on the frame's labels by the tie
  rule, pre-flight M30 and M25, and its flat depth, with crosshair_ids, M26): camera_index,
  camera_element (-1 for none), camera_role and camera_state ('' for none), camera_distance_m (NaN for none) and
  camera_cls; for every sweep of each LiDAR, <sensor>_index, _returns, _map_size (-1 for a 2D LiDAR, which adds
  nothing to the map) , _nearest_m and _sector (readouts.per_sweep with the body's pose at the sweep's start, x, y and
  yaw from trajectory.evaluate, and the floor top of the robot's storey or of the drone's storey at that time).
- exposure/<i>.png and exposure.json (colour runs): the colour frame's HDR metered on the pixels that the paired flat
  frame's labels do not class as sky (auto_exposure.metered_scale with profiles.SENSORS['exposure']), the scales
  smoothed over the tour (auto_exposure.smooth with tau_s), split into time, ISO and aperture (auto_exposure.split),
  and the 8-bit image (auto_exposure.expose: the colour frame's own sky, as M3's encode.py takes it from the inset pass,
  and the flat depth for the fog, 0 where nothing was hit) written as a PNG in cv2's BGR order, as M3's rgb.png. The
  colour run's hdr.npy is the fixed-exposure image kept beside it (design 8.8). A colour run pairs with the flat run of
  its variant and tour (partner): flat-moving, flat-repeat or flat-static for its own mode when that run exists, else
  flat-hold; a colour frame without its flat frame, or with another camera sample (time or pose), is refused.
- out.json: the run, its run.json's sha256, the tour files it was made from (run.json's 'trajectory', the sha256 of
  <tour>.json and .npz), the partner, the tie run ('tie': its name and its run.json's sha256, None for a colour run)
  and the labels it changed ('relabelled': camera_pixels, d455_pixels and lidar_returns per LiDAR), the counts, every
  seed stream (root and seed list), the profiles used and the
  LiDAR profile files' sha256, the tour's script hash, the code hashes taken before the outputs (CODE_FILES) with the
  files whose hash changed meanwhile, the versions and the seconds.

When run() reads the tour itself, the run must have been made from the tour's present files: run.json's 'trajectory'
must equal tour_file_hashes(tour), else ValueError before anything is written (the final review of M4 found that a
tour rebuilt under the same name would otherwise give the old run's outputs the new tour's poses and seeds).

A flat run pairs with the tie run of its variant, tour and mode (tie_partner: tie-<mode>, the M4 addendum of 12 Dec
2026). Before anything is written, the tie run's run.json must name the flat run's tour, variant, mode, limit, dataset,
draw, counts of samples, D455 frames and sweeps, render frames, step, placement and tour files; each tie frame its flat
frame's camera sample (time and pose) and each tie D455 frame its flat D455 frame's; and each tie sweep its flat
sweep's beams in the same order (channel and column), else ValueError. A tie run has no outputs of its own: its labels
go into its flat run's (ValueError).

Every npz is written with fixed zip dates (npz_bytes), so that equal inputs give equal bytes. The CLI writes one LOG.md
line per run with its counts; run() writes no LOG.md line.

Interface: OUT, PAIR, PASSES, SENSOR_WORDS, CODE_FILES; run_of(folder) -> {variant, tour, pass, mode}; run_name(folder)
-> str; partner(variant, tour, mode) -> str; tie_partner(variant, tour, mode) -> str; tour_file_hashes(tour) ->
{'.json', '.npz': sha256} of the tour's present files;
lidar_frames(arrays, prof, sweep, step_hz) -> int64 (K,);
place_sweep(noisy, prof, sweep, placement, step_hz, poses, rows) -> (points_scene, frame); npz_bytes(arrays) -> bytes;
crosshair_ids(draw, scene_draw, package=None) -> dict; run(run_folder, content=None, draw=None, ids=None,
pose_at=None) -> dict (the out.json record); parse_args(argv), main(argv) -> int.

It reads the run folder, its paired flat run or tie run, the tour (traj_read.read), the draw's manifests
(encode.load_draw), the base scene package (scene_pkg.load_scene, for the crosshair's roles and states) and the LiDAR
profiles, all through the guards of paths, and writes only in <run folder>/out/ and LOG.md. It imports numpy,
auto_exposure, depth_cam, encode, jsnum, labels, lidar_model, m4_paths, paths, pointmap, profiles, readouts,
tie_rule, traj_read and trajectory, and scene_pkg and states inside crosshair_ids; no engine module.
"""
from __future__ import annotations

import argparse
import io
import math
import os
import platform
import sys
import time
import zipfile

import numpy as np

import auto_exposure
import depth_cam
import encode
import jsnum
import labels
import lidar_model
import m4_paths
import paths
import pointmap
import profiles
import readouts
import tie_rule
import traj_read
import trajectory

OUT = "out"
PAIR = {"moving": "moving", "repeat": "repeat", "static": "static"}
PASSES = ("flat", "colour", "tie")
MODES = ("moving", "static", "hold", "repeat")
TIE_FIELDS = ("tour", "variant", "mode", "limit", "dataset", "draw", "samples", "d455", "sweeps", "frames", "step_hz",
              "placement", "trajectory")             # the run.json fields that a tie run shares with its flat run
_ZIP_DATE = (1980, 1, 1, 0, 0, 0)
SENSOR_WORDS = {"vlp16": "the VLP-16", "lms111": "the LMS111", "os0_32": "the OS0-32",
                "ugv_3d": "the browser's 3D LiDAR", "ugv_2d": "the browser's 2D LiDAR",
                "drone_3d": "the browser's drone LiDAR"}
CODE_FILES = ("auto_exposure.py", "camera.py", "depth_cam.py", "drone_tour.py", "encode.py", "frozen.py",
              "ground_tour.py", "jsnum.py", "labels.py", "lidar_model.py", "look.py", "m4_paths.py", "paths.py",
              "pointmap.py", "profiles.py", "readouts.py", "scene_pkg.py", "sensor_out.py", "states.py",
              "tie_rule.py", "traj_read.py", "trajectory.py")


# ------------------------------------------------------------------------------------------------- names and files

def run_of(folder: str) -> dict:
    """{variant, tour, pass, mode} of a run folder m4_folder('tour_runs', variant, tour, '<pass>-<mode>'); ValueError
    for a folder outside it or a name that is not a run's."""
    root = os.path.normcase(os.path.abspath(m4_paths.m4_folder("tour_runs")))
    rel = os.path.relpath(os.path.normcase(os.path.abspath(folder)), root).replace("\\", "/").split("/")
    if len(rel) != 3 or rel[0] not in paths.VARIANTS or not paths.is_plain(rel[1]):
        raise ValueError(f"{folder} is not a run folder of {root}")
    pass_, sep, mode = rel[2].partition("-")
    if not sep or pass_ not in PASSES or mode not in MODES:
        raise ValueError(f"{folder}: '{rel[2]}' is not a pass and mode of a tour run")
    return {"variant": rel[0], "tour": rel[1], "pass": pass_, "mode": mode}


def run_name(folder: str) -> str:
    """'<variant>/<tour>/<pass>-<mode>' of a run folder."""
    r = run_of(folder)
    return f"{r['variant']}/{r['tour']}/{r['pass']}-{r['mode']}"


def partner(variant: str, tour: str, mode: str) -> str:
    """The flat run that a colour run of mode pairs with: flat-<mode> for moving, repeat and static when it has a
    run.json, else flat-hold; ValueError when neither exists."""
    for m in ([PAIR[mode]] if mode in PAIR else []) + ["hold"]:
        folder = m4_paths.m4_folder("tour_runs", variant, tour, f"flat-{m}")
        if os.path.isfile(os.path.join(folder, "run.json")):
            return folder
    raise ValueError(f"no flat run pairs with the colour run of the tour {tour} ({variant}, mode {mode})")


def tie_partner(variant: str, tour: str, mode: str) -> str:
    """The tie run that a flat run of mode pairs with (the M4 addendum of 12 Dec 2026): tie-<mode> of the same variant
    and tour, which must have a run.json; ValueError when it has none."""
    folder = m4_paths.m4_folder("tour_runs", variant, tour, f"tie-{mode}")
    if not os.path.isfile(os.path.join(folder, "run.json")):
        raise ValueError(f"no tie run pairs with the flat run of the tour {tour} ({variant}, mode {mode}): make it "
                         f"with replay.py --pass tie --mode {mode}")
    return folder


def npz_bytes(arrays: dict) -> bytes:
    """The arrays as the bytes of a compressed .npz archive whose members carry a fixed date, so that equal arrays give
    equal bytes."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, arr in arrays.items():
            info = zipfile.ZipInfo(name + ".npy", date_time=_ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            z.writestr(info, paths.npy_bytes(np.asarray(arr)))
    return buf.getvalue()


def _read_json(path: str):
    return paths.decode_json(paths.read_bytes(path), path)


# ------------------------------------------------------------------------------------------------------ the LiDARs

def lidar_frames(arrays: dict, prof: dict, sweep: int, step_hz: int) -> np.ndarray:
    """The render frame (int64 (K,)) that fired each return of stored sweep sweep: tick =
    lidar_model.tick_of_column(prof, column) (the file's rotation), k = ((2 tick + 1) step_hz) // (2 rate
    ticks_per_turn), the frame that holds
    the middle of the tick, and frame = sweep x frames per sweep + k. ValueError when the step does not divide the turn
    or a tick lies outside the sweep's frames."""
    rate = int(round(float(prof["rate_hz"])))
    ticks = int(round(360 / float(prof["h_res_deg"])))
    step = int(step_hz)
    if step % rate:
        raise ValueError(f"{rate} Hz does not divide the render step of 1/{step} s")
    n = step // rate
    tick = lidar_model.tick_of_column(prof, arrays["column"])
    k = ((2 * tick + 1) * step) // (2 * rate * ticks)
    if len(k) and (k.min() < 0 or k.max() >= n):
        raise ValueError(f"a tick of sweep {sweep} lies outside its {n} render frames")
    return int(sweep) * n + k


def _rotation(q) -> np.ndarray:
    """The rotation matrix of the quaternion w, x, y, z, by trajectory.py's formula."""
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def place_sweep(noisy: dict, prof: dict, sweep: int, placement: str, step_hz, poses, rows) -> tuple:
    """(points_scene (K, 3) float64 with NaN for a miss, frame (K,) int32) of a noisy sweep: under 'frame_pose' and
    'held_pose' each hit placed with poses[frame] (x, y, z, qw, qx, qy, qz, frames.npz's <sensor>_pose) of its
    lidar_frames frame, under 'per_return_pose' with lidar_model.per_return_pose on rows (the tour's sweep, frame -1).
    ValueError for another placement."""
    hit = np.asarray(noisy["hit"], bool)
    if placement in ("frame_pose", "held_pose"):
        frame = lidar_frames(noisy, prof, sweep, step_hz)
        pts = np.asarray(noisy["points"]).astype(np.float64)
        scene = np.full(pts.shape, np.nan)
        table = np.asarray(poses, np.float64)
        for f in np.unique(frame[hit]):
            sel = hit & (frame == f)
            p, q = table[f, :3], table[f, 3:7]
            scene[sel] = p + pts[sel] @ _rotation(q).T
        return scene, frame.astype(np.int32)
    if placement == "per_return_pose":
        out = lidar_model.per_return_pose(noisy, rows)
        return np.asarray(out["points_scene"], np.float64), np.full(len(hit), -1, np.int32)
    raise ValueError(f"the placement {placement!r} is not one that Task 19 places (frame_pose, held_pose, "
                     "per_return_pose)")


# --------------------------------------------------------------------------------------------- the crosshair's ids

def crosshair_ids(draw: dict, scene_draw: dict, package: str | None = None) -> dict:
    """{instance value: {element, role, state}} for readouts.crosshair (pre-flight M26): every value of the draw's
    path_value but the ground's 0 (the page's pick leaves the ground out); an element, and a part through its host,
    with the element's role and states.instance_state in the draw (states.effective_for_draw of the base scene
    package); a site item or page prop with its kind as role ('prop' outside the site's groups) and no state."""
    import scene_pkg
    import states
    pkg = scene_pkg.load_scene(package or os.path.join(paths.SCENES_DIR, paths.SCENE_ID))
    n = len(pkg.meta["storeys"])
    eff = states.effective_for_draw(pkg.elements, n, scene_draw["requested"], scene_draw["mixed"],
                                    scene_draw["seeds"]["geometry"])
    by_id = {el.id: el for el in pkg.elements}
    ids = {}
    for path, value in draw["path_value"].items():
        value = int(value)
        if value == 0 or value in ids:
            continue
        el = by_id.get(value - 1)
        if el is not None:
            ids[value] = {"element": value - 1, "role": el.role, "state": states.instance_state(el, eff)}
        else:
            parts = path.split("/")
            kind = parts[4] if path.startswith("/World/Site/") and len(parts) > 4 else "prop"
            ids[value] = {"element": value - 1, "role": kind, "state": None}
    return ids


# --------------------------------------------------------------------------------------------------------- the run

def _body_pose(row: dict, vehicle: str) -> dict:
    p = np.asarray(row["p"], np.float64)
    yaw = float(row["psi"]) if vehicle == "robot" else float(row["yaw"])
    return {"x": float(p[0]), "y": float(p[1]), "yaw": yaw}


def _floor_top(meta: dict, row: dict) -> float:
    tops = meta["floor_tops"]
    if meta.get("vehicle") == "robot":
        return float(tops[int(meta["storey"])])
    k = int(row.get("storey", -1))
    return float(tops[k] if 0 <= k < len(tops) else tops[0])


def _flat(folder: str, i: int, pass_: str = "flat") -> tuple:
    """(labels.npz, labels.json, <pass>.json) of camera frame i of a flat or tie run."""
    cam = os.path.join(folder, "camera", str(i))
    return (paths.load_npz(os.path.join(cam, "labels.npz")), _read_json(os.path.join(cam, "labels.json")),
            _read_json(os.path.join(cam, f"{pass_}.json")))


def _decoded(arr, maps: dict, path_value: dict) -> tuple:
    """(class codes, instance values) of a frame's sem and inst, decoded through its own idToLabels (pre-flight M30)."""
    return (encode.encode_semantic(arr["sem"], maps["semantic"]),
            encode.encode_instance(arr["inst"], maps["instance"], path_value))


def _check_tie(folder: str, rec: dict, tie: str, tie_rec: dict) -> None:
    """ValueError unless the tie run pairs with the flat run (module docstring): its run.json's TIE_FIELDS, each camera
    frame's and D455 frame's sample (time and pose) and each sweep's beams (channel and column, in order)."""
    names = run_name(folder), run_name(tie)
    differ = [k for k in TIE_FIELDS if rec.get(k) != tie_rec.get(k)]
    if tie_rec.get("pass") != "tie" or differ:
        raise ValueError(f"the tie run {names[1]} does not pair with the flat run {names[0]}: "
                         f"{paths.joined(differ) if differ else 'its pass'} differ")
    for i in range(int(rec["samples"])):
        a = _read_json(os.path.join(folder, "camera", str(i), "flat.json"))
        b = _read_json(os.path.join(tie, "camera", str(i), "tie.json"))
        if (a.get("t"), a.get("pose")) != (b.get("t"), b.get("pose")):
            raise ValueError(f"the flat frame {i} of {names[0]} and the tie frame of {names[1]} show other camera "
                             "samples")
    for i in range(int(rec.get("d455") or 0)):
        a = _read_json(os.path.join(folder, "d455", f"{i}.json"))
        b = _read_json(os.path.join(tie, "d455", f"{i}.json"))
        if (a.get("t"), a.get("pose")) != (b.get("t"), b.get("pose")):
            raise ValueError(f"the D455 frame {i} of {names[0]} and that of {names[1]} show other samples")
    for name, count in (rec.get("sweeps") or {}).items():
        for i in range(int(count)):
            a = paths.load_npz(os.path.join(folder, "lidar", name, f"{i}.npz"))
            b = paths.load_npz(os.path.join(tie, "lidar", name, f"{i}.npz"))
            if len(a["channel"]) != len(b["channel"]) or not (np.array_equal(a["channel"], b["channel"])
                                                                and np.array_equal(a["column"], b["column"])):
                raise ValueError(f"sweep {i} of {SENSOR_WORDS.get(name, name)} of {names[1]} does not hold the beams "
                                 f"of {names[0]}'s in the same order")


def _exposure(folder: str, run: dict, write) -> dict:
    """The colour run's exposure (module docstring); returns exposure.json's content."""
    r = run_of(folder)
    flat = partner(r["variant"], r["tour"], r["mode"])
    prof = profiles.SENSORS["exposure"]
    rows = []
    for i in range(int(run["samples"])):
        cam = os.path.join(folder, "camera", str(i))
        meta = _read_json(os.path.join(cam, "meta.json"))
        if not os.path.isfile(os.path.join(flat, "camera", str(i), "flat.json")):
            raise ValueError(f"the colour frame {i} of {run_name(folder)} has no flat frame in {run_name(flat)}")
        arr, maps, rec = _flat(flat, i)
        if (rec.get("t"), rec.get("pose")) != (meta.get("t"), meta.get("pose")):
            raise ValueError(f"the colour frame {i} of {run_name(folder)} and its flat frame in {run_name(flat)} show "
                             "other camera samples")
        hdr_bytes = paths.read_bytes(os.path.join(cam, "hdr.npy"))
        hdr = paths.decode_npy(hdr_bytes, "hdr.npy")
        flat_codes = encode.encode_semantic(arr["sem"], maps["semantic"])
        el = float(meta["sun"]["sun_elevation"])
        metered = auto_exposure.metered_scale(auto_exposure.luminance(hdr), flat_codes != labels.SKY, el, prof)
        rows.append({"index": i, "t": float(meta["t"]), "meta": meta, "hdr": hdr, "flat": arr, "el": el,
                     "metered": float(metered), "hdr_sha256": paths.sha256(hdr_bytes),
                     "flat_labels_sha256": paths.sha256(paths.read_bytes(os.path.join(flat, "camera", str(i),
                                                                                      "labels.npz")))})
    scales = auto_exposure.smooth([x["metered"] for x in rows], [x["t"] for x in rows], float(prof["tau_s"]))
    frames = []
    for x, scale in zip(rows, scales):
        cam = os.path.join(folder, "camera", str(x["index"]))
        raw = paths.load_npz(os.path.join(cam, "raw.npz"))
        own = encode.encode_semantic(raw["sem"], _read_json(os.path.join(cam, "labels.json"))["semantic"])
        depth = np.asarray(x["flat"]["depth"])
        depth_m = np.where(np.isfinite(depth) & (depth > 0), depth, 0).astype(np.float32)
        rgb = auto_exposure.expose(x["hdr"], own, depth_m, scale, x["meta"])
        png = encode.png_bytes(np.ascontiguousarray(rgb[..., ::-1]))
        write(os.path.join("exposure", f"{x['index']}.png"), png)
        frames.append({"index": x["index"], "t": x["t"], "metered_scale": x["metered"], "scale": float(scale),
                       **auto_exposure.split(scale, x["el"], prof), "hdr_sha256": x["hdr_sha256"],
                       "flat_labels_sha256": x["flat_labels_sha256"], "png_sha256": paths.sha256(png)})
    return {"partner": run_name(flat),
            "partner_run_json_sha256": paths.sha256(paths.read_bytes(os.path.join(flat, "run.json"))),
            "profile": dict(prof), "frames": frames}


def tour_file_hashes(tour: str) -> dict:
    """The sha256 of the tour's present <tour>.json and <tour>.npz, as replay.py records them in run.json's
    'trajectory'; ValueError for a name that is not plain or a file that is missing."""
    if not paths.is_plain(tour):
        raise ValueError(f"{tour!r} is not a plain tour name")
    stem = os.path.join(m4_paths.m4_folder("trajectories"), tour)
    out = {}
    for ext in (".json", ".npz"):
        if not os.path.isfile(stem + ext):
            raise ValueError(f"the tour {tour} has no file {paths.shown(stem + ext)}")
        out[ext] = paths.sha256(paths.read_bytes(stem + ext))
    return out


def run(run_folder: str, content=None, draw=None, ids=None, pose_at=None) -> dict:
    """The outputs of one run (module docstring) and out.json's record, returned. content is the tour
    (traj_read.read of run.json's tour by default), draw encode.load_draw's (by default for run.json's dataset and
    draw), ids crosshair_ids' (by default from draw and the tour's scene_draw), pose_at(t) the body's row at t
    (trajectory.evaluate, clamped to the tour, by default). SystemExit when out/ exists; ValueError for a tie run, for
    a refused pairing (a colour run's flat run, a flat run's tie run), placement or file, and, when the tour is read
    here, for a run made from other tour files than the present ones (module docstring)."""
    began = time.perf_counter()
    r = run_of(run_folder)
    if r["pass"] == "tie":
        raise ValueError(f"{run_name(run_folder)} is a tie run, which has no outputs of its own: its labels go into "
                         f"the outputs of its flat run (flat-{r['mode']})")
    run_bytes = paths.read_bytes(os.path.join(run_folder, "run.json"))
    rec = paths.decode_json(run_bytes, "run.json")
    out_dir = os.path.join(run_folder, OUT)
    if os.path.lexists(out_dir):
        raise SystemExit(f"{paths.shown(out_dir)} exists: {paths.rename_text(paths.shown(out_dir))}")
    code = paths.code_hashes(*CODE_FILES)
    if content is None:
        made_from = rec.get("trajectory")
        if not made_from:
            raise ValueError(f"{run_name(run_folder)}: its run.json names no tour files, so the tour it was made from "
                             f"cannot be checked")
        if dict(made_from) != tour_file_hashes(rec["tour"]):
            raise ValueError(f"{run_name(run_folder)} was made from other tour files than the present files of the "
                             f"tour {rec['tour']}: make the run again from the present tour, or restore its files")
        content = traj_read.read(rec["tour"])
    meta = content["meta"]
    seed = int(meta["seed"])

    def write(rel: str, data: bytes) -> None:
        path = os.path.join(out_dir, rel)
        paths.make_folder(os.path.dirname(path))
        paths.write_new(path, data)

    counts = {"d455": 0, "sweeps": {}, "camera": 0, "exposure": 0}
    seeds, used = {}, {}
    exposure = tie = tie_bytes = relabelled = None
    if r["pass"] == "colour":
        exposure = _exposure(run_folder, rec, write)
        counts["exposure"] = len(exposure["frames"])
        write("exposure.json", paths.json_bytes(exposure))
        used["exposure"] = dict(profiles.SENSORS["exposure"])
    else:
        tie = tie_partner(r["variant"], r["tour"], r["mode"])
        tie_bytes = paths.read_bytes(os.path.join(tie, "run.json"))
        _check_tie(run_folder, rec, tie, paths.decode_json(tie_bytes, "run.json"))
        relabelled = {"camera_pixels": 0, "d455_pixels": 0, "lidar_returns": {}}
        draw = draw if draw is not None else encode.load_draw(rec["dataset"], rec["draw"], r["variant"])
        if ids is None:
            ids = crosshair_ids(draw, meta["scene_draw"])
        if pose_at is None:
            end = float(meta["duration_s"])

            def pose_at(t):
                return trajectory.evaluate(content, min(max(float(t), 0.0), end))
        prof_d = profiles.SENSORS["d455"]
        for i in range(int(rec.get("d455") or 0)):
            a = paths.load_npz(os.path.join(run_folder, "d455", f"{i}.npz"))
            b = paths.load_npz(os.path.join(tie, "d455", f"{i}.npz"))
            ca, ia = _decoded(a, _read_json(os.path.join(run_folder, "d455", f"{i}.json")), draw["path_value"])
            cb, ib = _decoded(b, _read_json(os.path.join(tie, "d455", f"{i}.json")), draw["path_value"])
            m = tie_rule.merge_image(ca, ia, a["depth"], cb, ib, b["depth"])
            write(os.path.join("d455", f"{i}.npz"), npz_bytes({
                "depth": depth_cam.apply(a["depth"], prof_d, depth_cam.rng(seed, i)), "cls": m["cls"],
                "inst": m["inst"], "relabelled": m["relabelled"]}))
            relabelled["d455_pixels"] += int(m["relabelled"].sum())
            counts["d455"] += 1
        if counts["d455"]:
            seeds["d455"] = {"root": "d455", "seed": [jsnum.seed_for(seed, "d455")], "second": "index"}
            used["d455"] = dict(prof_d)
        cam = {"camera_index": [], "camera_element": [], "camera_role": [], "camera_state": [],
               "camera_distance_m": [], "camera_cls": []}
        for i in range(int(rec["samples"])):
            arr, maps, _ = _flat(run_folder, i)
            tarr, tmaps, _ = _flat(tie, i, "tie")
            sem, inst = _decoded(arr, maps, draw["path_value"])
            tsem, tinst = _decoded(tarr, tmaps, draw["path_value"])
            m = tie_rule.merge_image(sem, inst, arr["depth"], tsem, tinst, tarr["depth"])
            write(os.path.join("camera", f"{i}.npz"), npz_bytes(m))
            relabelled["camera_pixels"] += int(m["relabelled"].sum())
            got = readouts.crosshair(m["cls"], m["inst"], arr["depth"], ids)
            cam["camera_index"].append(i)
            cam["camera_element"].append(-1 if got["element"] is None else int(got["element"]))
            cam["camera_role"].append(got["role"] or "")
            cam["camera_state"].append(got["state"] or "")
            cam["camera_distance_m"].append(math.nan if got["distance_m"] is None else float(got["distance_m"]))
            cam["camera_cls"].append(int(got["cls"]))
        counts["camera"] = len(cam["camera_index"])
        tables = {"camera_index": np.array(cam["camera_index"], np.int32),
                  "camera_element": np.array(cam["camera_element"], np.int64),
                  "camera_role": np.array(cam["camera_role"], dtype=str),
                  "camera_state": np.array(cam["camera_state"], dtype=str),
                  "camera_distance_m": np.array(cam["camera_distance_m"], np.float64),
                  "camera_cls": np.array(cam["camera_cls"], np.int32)}
        sweeps = rec.get("sweeps") or {}
        pmap = None
        if sweeps:
            placement, step = rec["placement"], rec["step_hz"]
            frames = paths.load_npz(os.path.join(run_folder, "frames.npz")) if placement != "per_return_pose" else {}
            pmap = pointmap.PointMap()
            used["lidar"] = {}
            for name in sorted(sweeps):
                prof = lidar_model.load(name)
                used["lidar"][name] = prof
                three_d = len(lidar_model.beam_table(prof)["elevations_deg"]) > 1
                rate = float(prof["rate_hz"])
                rows_of = traj_read.sweep_poses(content, name) if placement == "per_return_pose" else None
                stats = {"index": [], "returns": [], "map_size": [], "nearest_m": [], "sector": []}
                relabelled["lidar_returns"][name] = 0
                for i in range(int(sweeps[name])):
                    stored = paths.load_npz(os.path.join(run_folder, "lidar", name, f"{i}.npz"))
                    merged, changed = tie_rule.merge_returns(stored, paths.load_npz(os.path.join(tie, "lidar", name,
                                                                                                f"{i}.npz")))
                    noisy = lidar_model.add_noise(merged, prof, lidar_model.noise_rng(seed, name, i))
                    scene, frame = place_sweep(noisy, prof, i, placement, step, frames.get(f"{name}_pose"),
                                               None if rows_of is None else rows_of[i])
                    out = {k: noisy[k] for k in lidar_model.RETURN_ARRAYS}
                    out.update(points_scene=scene, frame=frame,
                               dropped=np.asarray(stored["hit"], bool) & ~np.asarray(noisy["hit"], bool),
                               relabelled=changed)
                    relabelled["lidar_returns"][name] += int(changed.sum())
                    write(os.path.join("lidar", name, f"{i}.npz"), npz_bytes(out))
                    row = pose_at(i / rate)
                    got = readouts.per_sweep(out, _body_pose(row, meta["vehicle"]), _floor_top(meta, row),
                                             pmap if three_d else None, meta["profile"])
                    stats["index"].append(i)
                    stats["returns"].append(got["returns"])
                    stats["map_size"].append(-1 if got["map_size"] is None else got["map_size"])
                    stats["nearest_m"].append(float(got["nearest_m"]))
                    stats["sector"].append(int(got["sector"]))
                counts["sweeps"][name] = len(stats["index"])
                seeds[f"lidar_{name}"] = {"root": f"lidar_{name}", "seed": [jsnum.seed_for(seed, f"lidar_{name}")],
                                          "second": "sweep index"}
                tables.update({f"{name}_index": np.array(stats["index"], np.int32),
                               f"{name}_returns": np.array(stats["returns"], np.int32),
                               f"{name}_map_size": np.array(stats["map_size"], np.int64),
                               f"{name}_nearest_m": np.array(stats["nearest_m"], np.float64),
                               f"{name}_sector": np.array(stats["sector"], np.int32)})
            m = pmap.to_arrays()
            write("map.npz", npz_bytes({"points": m["points"], "ids": m["ids"]}))
        write("readouts.npz", npz_bytes(tables))
    now = paths.code_hashes(*CODE_FILES)
    names = sorted((used.get("lidar") or {}))
    record = {"run": run_name(run_folder), "run_json_sha256": paths.sha256(run_bytes), "tour": rec["tour"],
              "trajectory": rec.get("trajectory"),
              "variant": r["variant"], "pass": r["pass"], "mode": r["mode"], "placement": rec.get("placement"),
              "partner": None if exposure is None else exposure["partner"],
              "tie": None if tie is None else {"run": run_name(tie), "run_json_sha256": paths.sha256(tie_bytes)},
              "relabelled": relabelled, "counts": counts, "seeds": seeds,
              "profiles": used, "lidar_profiles_sha256": {
                  n: paths.sha256(paths.read_bytes(os.path.join(lidar_model.FOLDER, n + ".json"))) for n in names},
              "tour_script_sha256": meta.get("tour_script_sha256"), "code": code,
              "code_changed": sorted(n for n in CODE_FILES if now.get(n) != code.get(n)),
              "versions": {"python": platform.python_version(), "numpy": np.__version__},
              "seconds": round(time.perf_counter() - began, 3)}
    write("out.json", paths.json_bytes(record, allow_nan=True))
    return record


# ------------------------------------------------------------------------------------------------------- the CLI

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """--run <variant>/<tour>/<pass>-<mode>; argparse's SystemExit for anything else."""
    ap = argparse.ArgumentParser(description="The sensor outputs of a tour run (M4 Task 19).")
    ap.add_argument("--run", required=True, help="<variant>/<tour>/<pass>-<mode>")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """The exit code: the run's outputs (run) and one LOG.md line naming the tour in words with its counts."""
    args = parse_args(argv)
    parts = args.run.replace("\\", "/").split("/")
    if len(parts) != 3:
        raise SystemExit(f"--run {args.run!r} is not <variant>/<tour>/<pass>-<mode>")
    folder = m4_paths.m4_folder("tour_runs", *parts)
    try:
        r = run_of(folder)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    rec = run(folder)
    meta = traj_read.read(rec["tour"])["meta"]
    c = rec["counts"]
    items = [f"{c['camera']} crosshair read-outs"] if r["pass"] == "flat" else []
    if c["d455"]:
        items.append(f"{c['d455']} D455 frames with their error")
    items += [f"{count} sweeps of {SENSOR_WORDS.get(name, name)} with noise and placement"
              for name, count in c["sweeps"].items()]
    if c["exposure"]:
        items.append(f"{c['exposure']} exposed colour frames")
    if rec.get("relabelled") is not None:
        rel = rec["relabelled"]
        items.append(f"the labels on coplanar faces from its tie run ({rel['camera_pixels']} camera pixels, "
                     f"{rel['d455_pixels']} D455 pixels and {sum(rel['lidar_returns'].values())} LiDAR returns "
                     "relabelled)")
    paths.log_line(f"The sensor outputs of the tour run of the {meta['vehicle']}'s {meta['kind']} tour "
                   f"({r['pass']} pass, mode {r['mode']}, {r['variant']} variant) were written beside it: "
                   f"{paths.joined(items) if items else 'no output'}, in {rec['seconds']} s.")
    print(f"wrote {paths.shown(os.path.join(folder, OUT))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
